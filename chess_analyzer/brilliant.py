"""Ask OpenAI for sacrifice candidates and verify them with local chess analysis."""

from dataclasses import dataclass, field, replace
from http.client import HTTPException
import json
import socket
import ssl
from queue import SimpleQueue
from threading import Condition, Event, Thread
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import chess
import chess.engine

from .coach import MoveReview
from .engine import AnalysisInterrupted, Candidate, EngineSession
from .practice import sacrifice_acceptances
from .creative_search import plan_quality
from .sacrifice_verification import proven_sacrifice_mate, verify_sacrifice


ENDPOINT = "https://api.openai.com/v1/responses"
MAX_NOMINATIONS = 3
MAX_RESPONSE_BYTES = 65536
API_SOCKET_TIMEOUT = 65
INSTRUCTIONS = (
    "You are a chess analyst finding genuinely brilliant moves in an analysis board. "
    "Suggest up to three distinct legal UCI root moves that concretely offer a piece or an exchange "
    "and have sound compensation or a forced mate against the strongest defense. "
    "Look beyond the engine's first choice. Legal material offers are hints, not evidence of soundness. "
    "An ordinary best move, immediate recapture, simple giveaway, or pawn gambit alone is not sufficient. "
    "Return an empty moves array if you cannot see a credible candidate. "
    "The local verifier will construct the defense analysis and explanation."
)
FORMAT = {
    "type": "json_schema", "name": "brilliant_candidates", "strict": True,
    "schema": {
        "type": "object", "properties": {"moves": {"type": "array", "items": {"type": "string"}}},
        "required": ["moves"], "additionalProperties": False,
    },
}


class BrilliantError(RuntimeError):
    """A message safe to display without exposing the request or the API key."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True, slots=True)
class BrilliantResult:
    status: str
    message: str
    review: MoveReview | None = None


@dataclass(slots=True)
class BrilliantJob:
    request_id: int
    board: chess.Board
    key: str = field(repr=False)
    model: str
    baseline: tuple[Candidate, ...]
    scout: tuple[Candidate, ...] = ()
    allowed: frozenset[chess.Move] | None = None
    cancelled: Event = field(default_factory=Event, repr=False)


def _check_cancelled(cancelled):
    if cancelled.is_set():
        raise AnalysisInterrupted


def _offer_map(board, moves, cancelled):
    after = board.copy(stack=False)
    offers = {}
    for move in moves:
        _check_cancelled(cancelled)
        after.push(move)
        acceptances = sacrifice_acceptances(board, move, after, include_exchange=True, include_partial=True)
        after.pop()
        if acceptances:
            offers[move] = acceptances
    return offers


def _line_data(board, lines):
    return [{"uci": line.move.uci(), "score_for_side_to_move": str(line.score.pov(board.turn)),
             "pv_uci": [move.uci() for move in line.pv[:12]]} for line in lines[:5]]


def _input(job, offers):
    return {
        "fen": job.board.fen(),
        "allowed_uci": [m.uci() for m in job.board.legal_moves if job.allowed is None or m in job.allowed],
        "stockfish": _line_data(job.board, job.baseline),
        "berserk": _line_data(job.board, job.scout),
        "possible_piece_offers": [
            {"uci": move.uci(), "captures": [reply.uci() for reply in replies]}
            for move, replies in offers.items()
        ],
    }


def _api_error(status):
    if status == 401:
        return "کلید OpenAI پذیرفته نشد. کلید API را روی کامپیوتر بررسی کن."
    if status in (403, 404):
        return "مدل یا پروژهٔ OpenAI با این کلید در دسترس نیست."
    if status == 429:
        return "سقف درخواست یا اعتبار حساب OpenAI را بررسی کن."
    return "OpenAI این درخواست را کامل نکرد. کمی بعد دوباره تلاش کن."


def _parse_moves(response, legal):
    if not isinstance(response, dict) or response.get("status") != "completed":
        raise BrilliantError("پاسخ OpenAI کامل نشد. دوباره تلاش کن.")
    outputs = response.get("output")
    if not isinstance(outputs, list):
        raise BrilliantError("پاسخ OpenAI قابل خواندن نبود.")
    for item in outputs:
        if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "refusal":
                raise BrilliantError("OpenAI برای این موقعیت نامزدی برنگرداند.")
            if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                try:
                    decoded = json.loads(part["text"])
                    moves = decoded["moves"]
                    if not isinstance(moves, list) or not all(isinstance(m, str) for m in moves):
                        raise ValueError
                except (KeyError, TypeError, ValueError, RecursionError):
                    raise BrilliantError("قالب پاسخ OpenAI برای بررسی حرکت معتبر نبود.") from None
                unique = dict.fromkeys(legal[m] for m in moves if m in legal)
                return tuple(unique)[:MAX_NOMINATIONS]
    raise BrilliantError("OpenAI نتیجهٔ قابل بررسی برنگرداند.")


def request_moves(job, offers):
    _check_cancelled(job.cancelled)
    data = _input(job, offers)
    payload = {
        "model": job.model, "instructions": INSTRUCTIONS, "input": json.dumps(data),
        "store": False, "text": {"format": FORMAT}, "max_output_tokens": 2600,
    }
    request = Request(ENDPOINT, json.dumps(payload).encode("utf-8"), headers={
        "Authorization": f"Bearer {job.key}", "Content-Type": "application/json",
    }, method="POST")
    try:
        with build_opener(_NoRedirect()).open(request, timeout=API_SOCKET_TIMEOUT) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        error.close()
        raise BrilliantError(_api_error(error.code)) from None
    except (OSError, HTTPException) as error:
        cause = error.reason if isinstance(error, URLError) else error
        if isinstance(cause, TimeoutError):
            message = "زمان انتظار اتصال یا پاسخ OpenAI تمام شد. مهلت هر عملیات شبکه ۶۵ ثانیه است."
        elif isinstance(cause, ssl.SSLError):
            message = "برقراری ارتباط امن TLS با OpenAI ممکن نشد. گواهی شبکه یا تنظیمات پروکسی ویندوز را بررسی کن."
        elif isinstance(cause, socket.gaierror):
            message = "ویندوز نتوانست نشانی api.openai.com را پیدا کند."
        elif isinstance(cause, (ConnectionError, HTTPException)):
            message = "اتصال به OpenAI هنگام برقراری ارتباط یا دریافت پاسخ قطع شد."
        else:
            message = "ارتباط شبکه با OpenAI کامل نشد. تنظیمات اتصال و پروکسی کامپیوتر را بررسی کن."
        raise BrilliantError(message) from None
    _check_cancelled(job.cancelled)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise BrilliantError("حجم پاسخ OpenAI بیشتر از حد انتظار بود.")
    try:
        response = json.loads(raw)
    except (ValueError, RecursionError):
        raise BrilliantError("پاسخ OpenAI قابل خواندن نبود.") from None
    return _parse_moves(response, {uci: chess.Move.from_uci(uci) for uci in data["allowed_uci"]})


def verify_candidates(engine, job, proposed, offers):
    """Independently compare each root with the best reply available to the opponent."""
    board = job.board
    cancelled = job.cancelled
    allowed = tuple(move for move in dict.fromkeys(proposed) if move in offers and board.is_legal(move)
                    and (job.allowed is None or move in job.allowed))[:MAX_NOMINATIONS]
    if not allowed:
        return None
    broad = engine.analyse(board, depth=19, multipv=min(3, board.legal_moves.count()),
                           time_limit=1.6, cancel_event=cancelled)
    known = sorted(broad, key=lambda x: x.score.pov(board.turn), reverse=True)
    if len(known) < 2 or min(line.depth for line in known) < 13:
        return None
    baseline = max(job.baseline, key=lambda x: x.score.pov(board.turn), default=known[0])
    verified = []
    for move in allowed:
        _check_cancelled(cancelled)
        rival = next(line.move for line in known if line.move != move)
        pair = engine.analyse(board, depth=21, multipv=2, root_moves=(rival, move),
                              time_limit=2.2, cancel_event=cancelled)
        if {c.move for c in pair} != {rival, move} or len({c.depth for c in pair}) != 1 or pair[0].depth < 13:
            continue
        control = max(pair, key=lambda x: x.score.pov(board.turn))
        candidate = next(c for c in pair if c.move == move)
        score = candidate.score.pov(board.turn)
        if any(not plan_quality(board, ref.score.pov(board.turn), score, offer=True)
               for ref in (baseline, known[0], control)):
            continue
        review = proven_sacrifice_mate(board, control, candidate, cancelled)
        if review is None:
            option, _ = verify_sacrifice(engine, board, control, candidate, offers[move], cancelled, seconds=1.55,
                                        measure_reversal=False)
            if option:
                review = option.review
        if review and review.label == "Brilliant" and review.sacrifice and all(
            plan_quality(board, ref.score.pov(board.turn), review.score.pov(board.turn), offer=True)
            for ref in (baseline, known[0], control)
        ):
            verified.append(review)
    return max(verified, key=lambda r: (r.score.pov(board.turn), r.sacrifice.material_cost), default=None)


class BrilliantWorker:
    """Keep cloud requests and their local verification off the normal analysis pipeline."""

    def __init__(self, app_dir):
        self.engine = EngineSession(app_dir, background=True)
        self.results = SimpleQueue()
        self._condition = Condition()
        self._pending = None
        self._active = None
        self._closed = False
        self._thread = Thread(target=self._run, name="brilliant-analysis", daemon=True)
        self._thread.start()

    def submit(self, job):
        self.cancel()
        with self._condition:
            if not self._closed:
                self._pending = job
                self._condition.notify()

    def cancel(self):
        with self._condition:
            self._pending = None
            if self._active:
                self._active.cancelled.set()
                self.engine.interrupt()

    def close(self):
        self.cancel()
        with self._condition:
            self._closed = True
            self._condition.notify()
        self.engine.close()

    def _emit(self, job, status, message, review=None):
        if not job.cancelled.is_set():
            self.results.put((job.request_id, BrilliantResult(status, message, review)))

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                job, self._pending = self._pending, None
                self._active = job
            try:
                allowed = (m for m in job.board.legal_moves if job.allowed is None or m in job.allowed)
                offers = _offer_map(job.board, allowed, job.cancelled)
                proposed = request_moves(job, offers)
                review = None
                if proposed:
                    self._emit(job, "verifying", "در حال بررسی دفاع حریف با Stockfish…")
                    review = verify_candidates(self.engine, job, proposed, offers)
                if review:
                    self._emit(job, "found", f"{review.san} · Brilliant تأیید شد", review)
                else:
                    self._emit(job, "empty", "برای این موقعیت Brilliant تأیید نشد.")
            except AnalysisInterrupted:
                pass
            except BrilliantError as error:
                self._emit(job, "error", str(error))
            except (OSError, RuntimeError, chess.engine.EngineError, ValueError):
                self._emit(job, "error", "بررسی حرکت با Stockfish کامل نشد.")
            finally:
                with self._condition:
                    self._active = None
