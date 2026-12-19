"""Shared board session for the desktop and phone-only analysis host."""

from dataclasses import asdict, dataclass, replace
import re
from queue import Empty
from time import monotonic

import chess
import chess.engine

from .board import layout_arrows
from .brilliant import BrilliantJob, BrilliantResult, BrilliantWorker
from .check_pressure import (CHECK_PRESSURE, CREATIVE_PLANS, FREE_PLAN, INITIATIVE_PLAN, QUICK_MATE_PLAN,
                             PressureOption, PressureReport, keeps_quality, ordered_pressure, pressure_for_verified_offer,
                             pressure_quality)
from .coach import (DEFAULT_BAND, ELO_BANDS, MIN_REVIEW_DEPTH, MIN_SUGGESTIONS, MoveReview, SacrificeEvidence,
                    assess_position, chain_demand, drop_special_grade, review_played_move)
from .defense import DefenseOption, DrawClaim, draw_claims, needs_defense, ordered_defenses
from .engine import Candidate
from .initiative_book import BookLine, opening_priority
from .fair_play import GameContext, Mark
from .lan import DEFAULT_PORT, LanServer
from .mixed import ENGINE_SOURCE, MoveSource, compared_tactics
from .opening_mates import (ATTACK_EXAMPLES, MateExampleLine, attacking_examples, matching_examples,
                            mate_examples_for_phone, mating_examples)
from .phone import PhoneBridge
from .openai_settings import load_api_key, model_name
from .pgn_input import read_pgn_text, read_position
from .practice import move_demand
from .sacrifice_chains import describe_chain
from .sacrifice_plans import UNDERPROMOTION_COSTS, sacrifice_plan
from .style_search import PlanOption, plan_quality, preview_plan, recovery_options
from .training import (CREATIVE_STYLE, FREE_OPENING, OPENING_CHOICES, STYLE_CHOICES, WHITE_OPENING_CHOICES,
                       CreativeIdea, OpeningLesson, creative_idea, opening_lessons, practice_explanation, practice_themes)
from .worker import AnalysisWorker, Job


MUTED = "#B5B5B5"
GREEN = "#BEE19B"
CYAN = "#91E8FC"
BLUE = "#7C9EFF"
AMBER = "#F5D28F"
MATE_EXAMPLE_COLOR = "#D6A9FF"
RED = "#FFB2A1"
CARD_COUNT = 5
BRILLIANT_BUSY = frozenset(("requesting", "verifying"))
BRILLIANT_KEY_HINT = "کلید OpenAI را در بخش «کلید API» روی کامپیوتر تنظیم کن."
CHATGPT_SOURCE = MoveSource("chatgpt", "ChatGPT", "پیشنهاد ChatGPT با بررسی جداگانهٔ دفاع و پذیرش قربانی در Stockfish تأیید شد.")
PHONE_MATE_EXAMPLES = mate_examples_for_phone()


def _band_target_elo(band) -> int | None:
    label = getattr(band, "label", "") if band is not None else ""
    nums = [int(n) for n in re.findall(r"\d+", label)]
    if len(nums) >= 2:
        low, high = nums[0], nums[1]
        return (low + high) // 2 if high < 2400 else None
    if len(nums) == 1:
        return nums[0] if nums[0] < 2400 else None
    return None
MATE_PROOF_SOURCE = MoveSource("lesson", "مات روی صفحه", "تمام پاسخ‌های قانونی حریف در این ادامه بررسی شدند.")


def score_text(score):
    white_score = score.white()
    if white_score.is_mate():
        return f"M{white_score.mate():+d}"
    return f"{(white_score.score() or 0) / 100:+.2f}"


def grade_color(grade):
    if grade in ("Unconfirmed", "Historical", "Forced", "Book", "Example"):
        return MUTED
    if grade == "Brilliant":
        return CYAN
    if grade == "Great":
        return BLUE
    if grade == "Best":
        return "#8DE29D"
    if grade in ("Good", "Excellent"):
        return GREEN
    if grade in ("Inaccuracy", "Dubious", "Okay"):
        return AMBER
    return RED


def variation_tokens(board, moves):
    position = board.copy(stack=False)
    tokens = []
    for move in moves:
        if move not in position.legal_moves:
            break
        tokens.append(position.san(move))
        position.push(move)
    return tuple(tokens)


@dataclass(frozen=True, slots=True)
class DisplayMove:
    move: chess.Move
    review: MoveReview | None
    sources: tuple[MoveSource, ...]
    idea: CreativeIdea | None = None
    opening: OpeningLesson | None = None
    defense: DefenseOption | None = None
    mate_in: int | None = None
    mate_example: MateExampleLine | None = None
    pressure: PressureOption | None = None
    plan: PlanOption | None = None
    book_line: BookLine | None = None

    @property
    def scout_brilliant(self):
        return bool(self.review and self.review.label == "Brilliant" and self.review.sacrifice
                    and any(source.kind == "scout" for source in self.sources))


@dataclass(frozen=True, slots=True)
class RecordedMove:
    move: chess.Move
    input_channel: str


@dataclass(slots=True)
class _Preference:
    value: str

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class AnalysisSession:
    def __init__(self, app_dir, *, phone_only=False, screen_sync=None):
        self.phone_only = phone_only
        self.app_dir = app_dir
        self.worker = AnalysisWorker(app_dir)
        self.board = chess.Board()
        self.recorded_moves: list[RecordedMove] = []
        self.redo_moves: list[RecordedMove] = []
        self.claimable: tuple[DrawClaim, ...] = ()
        self.claimed_draw: DrawClaim | None = None
        self.redo_claim: DrawClaim | None = None
        self.revision = 0
        self.analysis_revision = 0
        self.analysis_style = None
        self.analysis_plan = None
        self.lines = []
        self.review = None
        self.assessment_cache = None
        self.played = None
        self.played_review = None
        self.played_status = "pending"
        self.analysis_status = "pending"
        self.comparison_available = False
        self.selected = None
        self.manual_selection = False
        self.engine_info = None
        self.closing = False
        self.band_by_label = {band.label: band for band in ELO_BANDS}
        self.phone_bridge = None
        self.phone_server = None
        self.phone_version = 0
        self.opening_options = ()
        self._active_opening = FREE_OPENING
        self.board_mates = ()
        self.attack_lines = ()
        self.mating_examples = ()
        self.mate_matches = ()
        self.local_moves = ()
        self.card_rows = []
        self.display_moves = ()
        self.tactical_status = "idle"
        self.tactical_result = None
        self.defense_result = None
        self.pressure_result = None
        self.plan_result = None
        self.plan_error = None
        self.fair_play_active = False
        self.fair_play_marks: dict[int, Mark] | None = None
        self.fair_play_error: str | None = None
        self.fair_play_context: GameContext | None = None
        self.fair_play_pending = False
        self.fair_play_in_progress = False
        self.live_pgn = None

        self.band_value = _Preference(DEFAULT_BAND.label)
        self.opening_value = _Preference(FREE_OPENING)
        self.white_opening_value = _Preference(FREE_OPENING)
        self.style_value = _Preference(CREATIVE_STYLE)
        self.creative_plan_value = _Preference(FREE_PLAN)
        self.turn_caption = ""
        self.analysis_label = ""
        self.opening_label = ""
        self.pressure_label = ""
        self.tactical_caption = ""
        self.played_caption = ""
        self.played_detail = ""
        self.played_input_text = ""
        self.engine_error = None
        self.api_key = load_api_key()
        self.api_worker = None
        self.api_request = 0
        self.api_result = BrilliantResult("idle", "")
        self.stop_at = None
        self.screen_sync = screen_sync
        self._screen_move = False
        self.screen_turn_pending = False

    def _render(self, *, position_changed=False, cards_changed=False):
        """The phone-only host publishes this model directly, without desktop widgets."""

    def start_phone(self, *, connected=None, host=None, port=DEFAULT_PORT):
        if self.phone_server is None:
            bridge = PhoneBridge()
            server = LanServer(bridge.snapshot, bridge.request, host=host, port=port, on_connect=connected)
            server.start()
            self.phone_bridge, self.phone_server = bridge, server
            self._publish_phone_state()
        return self.phone_server.urls

    def stop_phone(self):
        if self.phone_bridge is not None:
            self.phone_bridge.close()
            self.phone_bridge = None
        if self.phone_server is not None:
            self.phone_server.close()
            self.phone_server = None

    def close(self):
        if not self.closing:
            self.closing = True
            if self.screen_sync is not None:
                self.screen_sync.close()
            self.stop_phone()
            self.worker.close()
            if self.api_worker:
                self.api_worker.close()

    def _cancel_brilliant(self):
        self.api_request += 1
        if self.api_worker:
            self.api_worker.cancel()
        self.api_result = BrilliantResult("idle", "")

    def _allowed_brilliant_roots(self):
        if self.opening_options and self._active_opening != FREE_OPENING:
            return frozenset(option.move for option in self.opening_options)
        return None

    def _brilliant_message(self):
        if self.api_result.status == "found" and not any(CHATGPT_SOURCE in c.sources for c in self.display_moves):
            return "نامزد ChatGPT در مقایسهٔ فعلی به فهرست پیشنهادها راه پیدا نکرد."
        return self.api_result.message

    def _brilliant_ready(self):
        return bool(self.lines and not self.fair_play_active and not self._outcome()
                    and self.board.legal_moves.count() > 1)

    def search_brilliant(self):
        if not self.api_key:
            return BRILLIANT_KEY_HINT
        if not self._brilliant_ready():
            return "پس از آماده شدن تحلیل این موقعیت، دوباره تلاش کن."
        if self.api_result.status in BRILLIANT_BUSY:
            return None
        survey = self.plan_result.survey if self.plan_result else self.pressure_result.survey if self.pressure_result else None
        self.api_request += 1
        job = BrilliantJob(self.api_request, self.board.copy(), self.api_key, model_name(),
                           tuple(self.lines), survey.lines if survey else (), self._allowed_brilliant_roots())
        if self.api_worker is None:
            self.api_worker = BrilliantWorker(self.app_dir)
        self.api_result = BrilliantResult("requesting", "در حال یافتن نامزد Brilliant با ChatGPT…", self.api_result.review)
        self.api_worker.submit(job)
        self._render()
        self._publish_phone_state()
        return None

    def _stop_brilliant(self):
        if self.api_result.status in BRILLIANT_BUSY:
            kept = self.api_result.review
            self._cancel_brilliant()
            self.api_result = BrilliantResult("idle", "جست‌وجوی Brilliant متوقف شد.", kept)
            self._draw_lines()
            self._render(cards_changed=True)
            self._publish_phone_state()

    def _poll_brilliant(self):
        if not self.api_worker:
            return False
        changed = False
        while True:
            try:
                request, result = self.api_worker.results.get_nowait()
            except Empty:
                return changed
            if request == self.api_request:
                if result.status in ("verifying", "error"):
                    result = replace(result, review=self.api_result.review)
                self.api_result = result
                changed = True

    def _set_fair_play(self, active):
        self.claimed_draw = None
        self.redo_claim = None
        self.fair_play_active = active
        self.fair_play_marks = None
        self.fair_play_error = None
        self.fair_play_context = None
        self.fair_play_pending = False
        self.fair_play_in_progress = False

    def _outcome(self):
        if self.claimed_draw is not None:
            return chess.Outcome(self.claimed_draw.rule, None)
        return self.board.outcome()

    def _play(self, move, *, input_channel="صفحهٔ دسکتاپ"):
        if not self.fair_play_active and not self._outcome() and move in self.board.legal_moves:
            if self.redo_moves and self.redo_moves[-1].move == move:
                self.redo_moves.pop()
            else:
                self.redo_moves.clear()
                self.redo_claim = None
            verified = next((card.review for card in self.display_moves
                             if card.move == move and CHATGPT_SOURCE in card.sources), None)
            self.board.push(move)
            self.recorded_moves.append(RecordedMove(move, input_channel))
            self._position_changed(verified_played=verified)

    def _undo(self):
        if self.claimed_draw is not None:
            self.redo_claim, self.claimed_draw = self.claimed_draw, None
            self._position_changed()
        elif self.board.move_stack:
            self.board.pop()
            self.redo_moves.append(self.recorded_moves.pop())
            self._position_changed()

    def _redo(self):
        if self.redo_moves:
            recorded = self.redo_moves.pop()
            self.board.push(recorded.move)
            self.recorded_moves.append(recorded)
            self._position_changed()
        elif self.redo_claim is not None:
            self._claim_draw(self.redo_claim.move)

    def _claim_draw(self, move):
        claim = next((item for item in self.claimable if item.move == move), None)
        if claim is None:
            return False
        self.claimed_draw = claim
        self.redo_claim = None
        self.redo_moves.clear()
        self._position_changed()
        return True

    def _reset(self):
        self._set_fair_play(False)
        self.board = chess.Board()
        self.recorded_moves.clear()
        self.redo_moves.clear()
        self._position_changed()

    def _install_main_line(self, board, moves, input_channel, *, cursor=0):
        self._set_fair_play(False)
        self.board = board
        self.recorded_moves.clear()
        for move in moves[:cursor]:
            board.push(move)
            self.recorded_moves.append(RecordedMove(move, input_channel))
        self.redo_moves = [RecordedMove(move, input_channel) for move in reversed(moves[cursor:])]
        self._position_changed()

    def _load_mate_example(self, key, *, tactical_start=False):
        if self.fair_play_active or not isinstance(key, str) or key not in ATTACK_EXAMPLES:
            return False
        example = ATTACK_EXAMPLES[key]
        self._install_main_line(chess.Board(), example.moves, "بازی‌های نمونه",
                                cursor=example.setup if tactical_start else 0)
        return True

    def _submit_analysis(self, *, tactical=False, verified_played=None):
        if self.screen_turn_pending:
            return
        self.analysis_revision += 1
        self.plan_error = None
        self.analysis_style = self.style_value.get()
        self.analysis_plan = self._creative_plan()
        self.worker.submit(Job(self.analysis_revision, self.board.copy(), tactical=tactical,
                               creative=self.analysis_style == CREATIVE_STYLE,
                               check_pressure=self.analysis_plan == CHECK_PRESSURE,
                               berserk_tactics=self.analysis_plan in (CHECK_PRESSURE, INITIATIVE_PLAN),
                               white_opening=self.white_opening_value.get(), black_opening=self.opening_value.get(),
                               verified_played=verified_played, target_elo=self._target_elo()))

    def _set_tactical_status(self, status, text=""):
        self.tactical_status = status
        self.tactical_caption = text

    def _toggle_tactical_scan(self):
        self._set_tactical_scan(self.tactical_status != "running")

    def _set_tactical_scan(self, enabled):
        if (self.fair_play_active or self.screen_turn_pending or self._outcome()
                or enabled == (self.tactical_status == "running")):
            return
        if enabled:
            self._set_tactical_status("running", "در حال بررسی حرکت‌های بیشتر…")
            if self.lines:
                self.analysis_status = "refining"
        else:
            self._set_tactical_status("idle")
        self._submit_analysis(tactical=enabled)
        self._draw_lines()
        self._render(cards_changed=True)
        self._publish_phone_state()

    def _publish_phone_state(self):
        if self.phone_bridge is None:
            return
        self.phone_version += 1
        last_move = None
        if self.board.move_stack:
            previous = self.board.copy(stack=1)
            move = previous.pop()
            grade = self.played_review
            last_move = {
                "uci": move.uci(), "san": previous.san(move),
                "color": "white" if previous.turn else "black",
                "grade": grade.label if grade else None,
                "reason": grade.reason if grade else self.played_detail,
                "status": self.played_status, "best": bool(grade and grade.is_best),
                "input_label": self.played_input_text,
            }
            if self.fair_play_active:
                mark = self._fair_play_mark()
                last_move.update(fair_play_label=mark.label, fair_play_flagged=mark.flagged)
        self.phone_bridge.publish({
            "version": self.phone_version, "revision": self.revision,
            "phone_only": self.phone_only, "host_stopping": self.stop_at is not None,
            "chess960": self.board.chess960,
            "screen_sync": {
                "force_960": getattr(self.screen_sync, "force_960", False) is True,
                "mode": self.screen_sync.mode, "active": self.screen_sync.active,
                "message": self.screen_sync.message, "flipped": self.screen_sync.flipped,
                "pending_turn": self.screen_turn_pending,
            } if self.screen_sync is not None and not self.fair_play_active else None,
            "brilliant": {
                "configured": bool(self.api_key), "available": self._brilliant_ready(),
                "status": self.api_result.status, "message": self._brilliant_message(),
            },
            "board": {chess.square_name(square): piece.symbol() for square, piece in self.board.piece_map().items()},
            "turn": "white" if self.board.turn else "black", "turn_label": self.turn_caption,
            "fullmove_number": self.board.fullmove_number,
            "legal_moves": [] if self.fair_play_active or self.screen_turn_pending or self._outcome()
            else [move.uci() for move in self.board.legal_moves],
            "last_move": last_move, "candidates": self.card_rows, "band": self.band_value.get(),
            "bands": [] if self.fair_play_active else list(self.band_by_label),
            "opening": self.opening_value.get(), "openings": OPENING_CHOICES,
            "white_opening": self.white_opening_value.get(), "white_openings": WHITE_OPENING_CHOICES,
            "style": self.style_value.get(), "styles": STYLE_CHOICES,
            "creative_plan": self.creative_plan_value.get(),
            "creative_plans": CREATIVE_PLANS if self.style_value.get() == CREATIVE_STYLE and not self.fair_play_active else (),
            "pressure_status": self.pressure_label,
            "can_undo": bool(self.board.move_stack or self.claimed_draw),
            "can_redo": bool(self.redo_moves or self.redo_claim),
            "draw_claims": [
                {"uci": claim.move.uci() if claim.move else None,
                 "san": self.board.san(claim.move) if claim.move else None, "rule": claim.name}
                for claim in self.claimable
            ],
            "fair_play_active": self.fair_play_active,
            "analysis_status": self.analysis_status, "analysis_label": self.analysis_label,
            "engine_error": self.engine_error,
            "engine_name": self.engine_info.name if self.engine_info else None,
            "score": self._main_score(),
            "tactical_status": self.tactical_status, "tactical_label": self.tactical_caption,
            "opening_text": self.opening_label,
            "quick_mates": self.quick_mates,
            "mate_examples": PHONE_MATE_EXAMPLES if self.study_library_visible else (),
            "mate_matches": self.mate_matches,
            "opening_lessons": [
                {"name": option.name, "san": self.board.san(option.move), "reason": option.reason}
                for option in self.opening_options
            ],
        })

    def _apply_phone_action(self, payload):
        action = payload.get("action")
        previous_revision = payload.get("revision")
        if type(previous_revision) is not int or (
                previous_revision != self.revision and action not in ("screen_stop", "stop_host")):
            return 409, {"error": "موقعیت صفحه تغییر کرده است.", "state": self.phone_bridge.snapshot()}

        if self.stop_at is not None:
            return 503, {"error": "میزبان در حال توقف است."}
        if action == "stop_host" and self.phone_only:
            # Give the HTTP thread time to send the acknowledgement before closing its socket.
            if self.screen_sync is not None:
                self.screen_sync.stop()
            self.stop_at = monotonic() + 0.3
            self._publish_phone_state()
            return 200, {"state": self.phone_bridge.snapshot()}
        if self.fair_play_active and action not in ("undo", "redo", "reset"):
            return 422, {"error": "بازبینی در حال مرور حرکت‌های ثبت‌شده است."}
        if action in ("screen_start", "screen_stop"):
            if self.screen_sync is None:
                return 422, {"error": "اسکن خودکار صفحه در این نشست در دسترس نیست."}
            if action == "screen_start":
                force = payload.get("chess960", False)
                if type(force) is not bool:
                    return 422, {"error": "گزینهٔ Chess960 معتبر نیست."}
                if not self.screen_sync.active:
                    self.screen_sync.force_960 = force
                self.screen_sync.begin(unknown_turn=self.screen_turn_pending)
            else:
                self.screen_sync.stop()
            self._publish_phone_state()
        elif action == "screen_turn":
            side = payload.get("side")
            if self.screen_sync is None or not self.screen_turn_pending or side not in ("white", "black"):
                return 422, {"error": "نوبت در موقعیت فعلی نیاز به تعیین ندارد."}
            board = self.board.copy(stack=False)
            board.turn = side == "white"
            if not board.is_valid():
                return 422, {"error": "این نوبت با چیدمان مهره‌ها سازگار نیست."}
            self.screen_sync.resolve_turn()
            self._apply_screen_update(board, (), pending_turn=False)
        elif action == "move":
            uci = payload.get("uci")
            if not isinstance(uci, str) or len(uci) not in (4, 5):
                return 422, {"error": "حرکت معتبر نیست."}
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                return 422, {"error": "حرکت معتبر نیست."}
            if self.screen_turn_pending or self._outcome() or not self.board.is_legal(move):
                return 422, {"error": "این حرکت در موقعیت فعلی قانونی نیست."}
            self._play(move, input_channel="رابط گوشی")
        elif action == "claim_draw":
            uci = payload.get("uci")
            claim = next((item for item in self.claimable if (item.move.uci() if item.move else None) == uci), None)
            if claim is None or not self._claim_draw(claim.move):
                return 422, {"error": "در موقعیت فعلی امکان مطالبهٔ مساوی با این انتخاب وجود ندارد."}
        elif action == "undo":
            self._undo()
        elif action == "redo":
            self._redo()
        elif action == "reset":
            self._reset()
        elif action in ("load_fen", "load_pgn"):
            value = payload.get("position")
            limit = 160 if action == "load_fen" else 45000
            if not isinstance(value, str) or not 1 <= len(value) <= limit:
                return 422, {"error": "متن موقعیت خالی است یا از اندازهٔ مجاز بیشتر است."}
            try:
                if action == "load_fen":
                    board, moves = read_position(value), ()
                else:
                    game = read_pgn_text(value)
                    board, moves = game.board(), tuple(game.mainline_moves())
            except (ValueError, RecursionError, OverflowError):
                return 422, {"error": "موقعیت FEN یا بازی PGN معتبر نیست."}
            self._install_main_line(board, moves, "رابط گوشی")
        elif action == "brilliant":
            error = self.search_brilliant()
            if error:
                return 422, {"error": error, "state": self.phone_bridge.snapshot()}
        elif action == "cancel_brilliant":
            self._stop_brilliant()
        elif action == "band":
            band = payload.get("band")
            if not isinstance(band, str) or band not in self.band_by_label:
                return 422, {"error": "بازهٔ Elo معتبر نیست."}
            self.band_value.set(band)
            self._band_changed(None)
        elif action == "preferences":
            opening = payload.get("opening", self.opening_value.get())
            white = payload.get("white_opening", self.white_opening_value.get())
            style = payload.get("style", self.style_value.get())
            plan = payload.get("creative_plan", self.creative_plan_value.get())
            choices = {"opening", "white_opening", "style", "creative_plan"}
            if (not choices.intersection(payload) or opening not in OPENING_CHOICES or white not in WHITE_OPENING_CHOICES
                    or style not in STYLE_CHOICES or plan not in CREATIVE_PLANS
                    or ("creative_plan" in payload and style != CREATIVE_STYLE)):
                return 422, {"error": "گشایش یا سبک تحلیل معتبر نیست."}
            self.opening_value.set(opening)
            self.white_opening_value.set(white)
            self.style_value.set(style)
            self.creative_plan_value.set(plan)
            self._preferences_changed(None)
        elif action == "quick_mates":
            self._toggle_quick_mates()
        elif action == "mate_example":
            start = payload.get("tactical_start", False)
            if not isinstance(start, bool) or not self._load_mate_example(payload.get("id"), tactical_start=start):
                return 422, {"error": "این بازی نمونه در دسترس نیست."}
        elif action in ("scan", "cancel_scan"):
            self._set_tactical_scan(action == "scan")
        else:
            return 422, {"error": "درخواست شناخته نشد."}
        return 200, {"state": self.phone_bridge.snapshot()}

    def _position_changed(self, *, verified_played=None):
        if not self._screen_move:
            self.screen_turn_pending = False
        self.revision += 1
        self._cancel_brilliant()
        retained_grade = self.played_review if self.claimed_draw is not None else verified_played
        was_preview = self.played_status == "preview"
        self.lines = []
        self.local_moves = ()
        self.review = None
        self.played = None
        self.played_review = None
        self.played_status = "pending"
        self.selected = None
        self.manual_selection = False
        self.tactical_result = None
        self.defense_result = None
        self.pressure_result = None
        self.plan_result = None
        self.plan_error = None
        self._set_tactical_status("idle")
        last_move = self.board.peek() if self.board.move_stack else None
        outcome = None if self.screen_turn_pending else self._outcome()
        if self.screen_sync is not None and self.screen_sync.active and not self._screen_move:
            self.screen_sync.stop("اسکن صفحه متوقف شد.")
        interactive = outcome is None and not self.fair_play_active and not self.screen_turn_pending
        self.mate_matches = matching_examples(self.board) if interactive else ()
        self.attack_lines = attacking_examples(self.board) if interactive else ()
        self.mating_examples = mating_examples(self.board, lines=self.attack_lines) if interactive else ()
        self.board_mates = tuple(dict.fromkeys(line.moves for line in self.attack_lines
                                               if len(line.moves) == 1 and line.example.ends_in_mate))
        self.claimable = draw_claims(self.board) if interactive else ()
        self._update_opening_options()
        self.analysis_status = "screen_turn" if self.screen_turn_pending else "terminal" if outcome else "pending"
        self.comparison_available = False
        self.engine_error = None
        side = "سفید" if self.board.turn else "سیاه"
        if self.screen_turn_pending:
            self.turn_caption = "نوبت هنوز مشخص نیست"
        elif outcome:
            self.turn_caption = "مساوی" if outcome.winner is None else ("برد سفید" if outcome.winner else "برد سیاه")
        else:
            self.turn_caption = f"نوبت {side}" + ("  ·  کیش" if self.board.is_check() else "")
        if self.screen_turn_pending:
            self.analysis_label = "تحلیل پس از مشخص‌شدن نوبت شروع می‌شود."
        elif self.claimed_draw is not None:
            claim = self.claimed_draw
            intended = f" · با اعلام {self.board.san(claim.move)}" if claim.move else ""
            self.analysis_label = f"مساوی ثبت شد · {claim.name}{intended}"
        else:
            self.analysis_label = "پایان بازی" if outcome else "در حال تحلیل…"
        self.played_caption = ""
        self.played_input_text = ""
        if last_move:
            previous = self.board.copy(stack=1)
            previous.pop()
            self.played_caption = previous.san(last_move)
            if not self.fair_play_active:
                self.played_input_text = f"ورود به تحلیلگر از {self.recorded_moves[-1].input_channel} · اجراکننده نامشخص"
        if retained_grade:
            self._show_played_grade(retained_grade, provisional=was_preview and verified_played is None)
        elif self.claimed_draw:
            self.played_status = "unavailable"
            self.played_detail = "مطالبه در همین موقعیت ثبت شد."
        else:
            self.played_detail = "در حال ارزیابی…" if last_move else "پس از انجام یک حرکت، کیفیت آن اینجا نمایش داده می‌شود."
        if interactive and self._creative_plan() == INITIATIVE_PLAN:
            prepared = self.worker.forecast.lookup(self.board)
            if prepared:
                self.lines, self.plan_result = prepared
                self.analysis_status = "refining"
        self._draw_lines()
        if self.fair_play_active:
            self.analysis_status = "fair_play"
            self._draw_fair_play()
        elif self.claimed_draw is not None or self.screen_turn_pending:
            self.analysis_revision += 1
            self.worker.cancel()
        else:
            self._submit_analysis(verified_played=verified_played)
        self._render(position_changed=True, cards_changed=True)
        self._publish_phone_state()

    def _fair_play_mark(self):
        if self.fair_play_error:
            return Mark("بازبینی در دسترس نیست", self.fair_play_error)
        current = (self.fair_play_marks or {}).get(len(self.board.move_stack))
        if current is not None:
            return current
        if self.fair_play_pending:
            return Mark("در حال بازبینی", "در حال مقایسهٔ حرکت‌های ثبت‌شده با بازی‌های مرجع.")
        return Mark("شواهد ناکافی", "بازبینی آماری برای این نوبت در دسترس نیست.")

    def _draw_fair_play(self):
        if self.fair_play_error:
            status = "بازبینی در دسترس نیست"
        elif self.fair_play_pending:
            status = "در حال بازبینی حرکت‌های ثبت‌شده…"
        else:
            count = sum(mark.flagged for mark in (self.fair_play_marks or {}).values())
            status = f"{count} حرکت نیازمند بازبینی" if count else "بازبینی بازی ثبت‌شده"
        if self.live_pgn and self.fair_play_in_progress:
            status = f"پیگیری زندهٔ PGN · {status}"
        self.analysis_label = status
        self.tactical_caption = self._latest_mark_text() if self.live_pgn else ""
        if not self.board.move_stack:
            reason = ("در انتظار اولین حرکت ثبت‌شده در فایل PGN." if self.live_pgn and not self.redo_moves
                      else "برای دیدن نتیجهٔ هر حرکت، بازی ثبت‌شده را با «بعدی» مرور کن.")
            self.played_detail = reason
            return
        self.played_status = "fair_play"
        mark = self._fair_play_mark()
        before = self.board.copy(stack=1)
        move = before.pop()
        self.played_caption = f"{before.san(move)} · {mark.label}"
        self.played_detail = mark.detail

    def _latest_mark_text(self):
        ply = max((n for n, mark in (self.fair_play_marks or {}).items() if mark.flagged), default=0)
        if not ply or ply == len(self.recorded_moves) or self.fair_play_error:
            return ""
        moves = self.recorded_moves + self.redo_moves[::-1]
        position = self.board.root()
        for entry in moves[:ply - 1]:
            position.push(entry.move)
        number = f"{position.fullmove_number}{'.' if position.turn == chess.WHITE else '...'}"
        return f"آخرین حرکت علامت‌دار · {number} {position.san(moves[ply - 1].move)}"

    def _accept_plan(self, report, *, partial):
        previous = self.plan_result
        if partial and previous and report.plan == previous.plan == INITIATIVE_PLAN:
            updated = {opt.review.move for opt in report.options}
            carry = tuple(opt for opt in previous.options if opt.review.move not in updated | report.refuted)
            report = replace(report, options=(*report.options, *carry),
                             refuted=(previous.refuted | report.refuted) - updated,
                             survey=report.survey if report.survey.name else previous.survey)
        self.plan_result = report

    def _apply_screen_update(self, position, moves, *, pending_turn):
        # Validate the entire sequence before touching history, the current
        # analysis, or the side-to-move controls. A stale partial line is unsafe.
        if self.fair_play_active or (pending_turn and moves):
            return False
        root = position if position is not None else self.board
        candidate = root.copy()
        if not candidate.is_valid() or (position is None and self.claimed_draw and moves):
            return False
        for move in moves:
            if candidate.is_game_over() or not candidate.is_legal(move):
                return False
            candidate.push(move)
        if position is None and not moves and self.screen_turn_pending == pending_turn:
            return True

        channel = "خواندن صفحهٔ کامپیوتر"
        verified = None
        if position is None and len(moves) == 1:
            verified = next((card.review for card in self.display_moves
                             if card.move == moves[0] and CHATGPT_SOURCE in card.sources), None)
        self._screen_move = True
        try:
            if position is not None:
                self._set_fair_play(False)
                count = len(position.move_stack)
                if (position.chess960 == self.board.chess960
                        and position.root().fen() == self.board.root().fen()
                        and position.move_stack == self.board.move_stack[:count]):
                    self.recorded_moves = self.recorded_moves[:count]
                else:
                    self.recorded_moves = [RecordedMove(m, channel) for m in position.move_stack]
                self.redo_moves.clear()
            for move in moves:
                if self.redo_moves and self.redo_moves[-1].move == move:
                    self.redo_moves.pop()
                else:
                    self.redo_moves.clear()
                    self.redo_claim = None
                self.recorded_moves.append(RecordedMove(move, channel))
            self.board = candidate
            self.screen_turn_pending = pending_turn
            self._position_changed(verified_played=verified)
        finally:
            self._screen_move = False
        return True

    def _poll_screen(self):
        screen = self.screen_sync
        if screen is None or not screen.active:
            return False
        previous = screen.mode, screen.message, screen.flipped
        update = screen.poll(self.board)
        if update is not None:
            if not self._apply_screen_update(update.position, update.moves, pending_turn=update.pending_turn):
                screen.stop("حرکت با بازی فعلی سازگار نبود. موقعیت قبلی حفظ شد.")
                return True
            return False
        return previous != (screen.mode, screen.message, screen.flipped)

    def poll(self):
        if self.phone_bridge is not None:
            self.phone_bridge.process_actions(self._apply_phone_action)
        redraw_lines = self._poll_brilliant()
        changed = self._poll_screen() or redraw_lines
        while True:
            try:
                revision, kind, payload = self.worker.events.get_nowait()
            except Empty:
                break
            if revision != self.analysis_revision:
                continue
            changed = True
            if kind == "fair_play":
                self.fair_play_marks = payload
                self.fair_play_pending = False
                self._draw_fair_play()
            elif kind == "fair_play_error":
                self.fair_play_error = payload
                self.fair_play_pending = False
                self._draw_fair_play()
            elif kind == "engine":
                self.engine_info = payload
                self.engine_error = None
            elif kind in ("early_lines", "style_preview_lines", "lines"):
                if kind == "style_preview_lines":
                    payload, report = payload
                    self._accept_plan(report, partial=True)
                    redraw_lines = True
                if self.lines and payload and kind != "lines" and min(line.depth for line in payload) < min(
                        line.depth for line in self.lines):
                    continue
                if self.analysis_status == "ready" and self.lines == payload:
                    continue
                if payload:
                    self.lines = payload
                    self.analysis_status = "refining"
                elif not self._outcome():
                    self.analysis_status = "error"
                    self.analysis_label = "موتور نتیجهٔ تازه‌ای نداد" if self.lines else "نتیجه‌ای از موتور دریافت نشد"
                    if kind == "lines" and self.tactical_status == "running":
                        self._set_tactical_status("error", "کاوش کامل نشد")
                redraw_lines = True
            elif kind == "played":
                self.played = payload
                if payload is None:
                    self.played_status = "unavailable"
                    self.played_detail = "ارزیابی حرکت در دسترس نیست."
                else:
                    self._draw_played()
            elif kind == "played_confirmed":
                self.played = None
                self._show_played_grade(payload)
            elif kind == "played_preview":
                self._show_played_grade(payload, provisional=True)
            elif kind in ("compared_partial", "compared", "comparison_unavailable"):
                self.local_moves = payload
                self.comparison_available = kind == "compared"
                redraw_lines = True
            elif kind == "opening_mates":
                self.board_mates = payload
                if self.analysis_status == "pending":
                    self.analysis_label = "مات روی صفحه تأیید شد"
                redraw_lines = True
            elif kind == "analysis_done":
                self.analysis_status = "ready"
                redraw_lines = True
            elif kind in ("style_plan", "style_plan_partial"):
                self._accept_plan(payload, partial=kind == "style_plan_partial")
                redraw_lines = True
            elif kind == "style_plan_error":
                self.plan_error = payload or "بررسی قربانی کامل نشد"
                redraw_lines = True
            elif kind in ("check_pressure", "check_pressure_partial"):
                if kind == "check_pressure_partial" and self.pressure_result:
                    updated = {option.review.move for option in payload.options}
                    carry = tuple(opt for opt in self.pressure_result.options
                                  if opt.review.move not in updated | payload.refuted)
                    payload = replace(payload, options=(*payload.options, *carry))
                self.pressure_result = payload
                redraw_lines = True
            elif kind == "defense":
                self.defense_result = payload
                if self.tactical_status != "running":
                    self._set_tactical_status("ready", "دفاع برای مساوی")
                redraw_lines = True
            elif kind in ("tactics_partial", "tactics_auto", "tactics"):
                plan = self._creative_plan()
                if plan in (INITIATIVE_PLAN, CHECK_PRESSURE):
                    payload = payload.retain_verified_offers(self.board, self.tactical_result, include_all=True,
                                                             initiative=plan == INITIATIVE_PLAN)
                self.tactical_result = payload
                if kind == "tactics" or kind == "tactics_auto" and self.tactical_status != "running":
                    found = len(payload.special_moves)
                    mode = "کاوش عمیق" if kind == "tactics" else "کاوش خودکار"
                    status = f"{mode} · {found} یافتهٔ تأییدشده"
                    if self._creative_plan() in (INITIATIVE_PLAN, CHECK_PRESSURE):
                        status = f"{mode} پایان یافت"
                    self._set_tactical_status("ready", status)
                redraw_lines = True
            elif kind == "tactics_error":
                self._set_tactical_status("error", f"کاوش عمیق کامل نشد. {payload or ''}".strip())
                redraw_lines = True
            elif kind == "error":
                if self.tactical_status == "running":
                    self._set_tactical_status("error", "کاوش کامل نشد")
                self.engine_info = None
                self.analysis_status = "error"
                redraw_lines = True
                if self.played_review is None:
                    self.played_status = "unavailable"
                    self.played_detail = "ارزیابی تازهٔ حرکت در دسترس نیست."
                self.engine_error = payload
                short_err = str(payload).splitlines()[0][:80] if payload else ""
                self.analysis_label = ("کاوش متوقف شد · آخرین تحلیل همین موقعیت" if self.lines
                                       else f"موتور تحلیل آماده نیست · {short_err}" if short_err else "موتور تحلیل آماده نیست")
        if redraw_lines:
            self._draw_lines()
        if changed:
            self._render(cards_changed=redraw_lines)
            self._publish_phone_state()

    def _chosen_opening(self):
        return self.white_opening_value.get() if self.board.turn else self.opening_value.get()

    def _creative_plan(self):
        return self.creative_plan_value.get() if self.style_value.get() == CREATIVE_STYLE else FREE_PLAN

    @property
    def quick_mates(self):
        return not self.fair_play_active and self._creative_plan() == QUICK_MATE_PLAN

    @property
    def study_library_visible(self):
        return (not self.fair_play_active and self.style_value.get() == CREATIVE_STYLE
                and self._creative_plan() == FREE_PLAN)

    def _toggle_quick_mates(self):
        if self.fair_play_active:
            return
        plan = FREE_PLAN if self.quick_mates else QUICK_MATE_PLAN
        self.style_value.set(CREATIVE_STYLE)
        self.creative_plan_value.set(plan)
        self._preferences_changed(None)

    def _update_opening_options(self):
        choice = self._active_opening = self._chosen_opening()
        self.opening_options = () if self.fair_play_active or self._outcome() else opening_lessons(self.board, choice)
        text = ""
        if self.opening_options and choice == FREE_OPENING:
            if self._creative_plan() != INITIATIVE_PLAN:
                text = "   /   ".join(f"{option.name} · {self.board.san(option.move)}" for option in self.opening_options[:2])
        elif self.opening_options:
            text = f"رپرتوار فعال · {choice}"
        elif choice != FREE_OPENING and not self.fair_play_active and not self._outcome():
            text = "خارج از خطوط رپرتوار · تحلیل آزاد"
        self.opening_label = text

    def _preferences_changed(self, _event):
        self.manual_selection = False
        allowed = self._allowed_brilliant_roots()
        self._update_opening_options()
        if allowed != self._allowed_brilliant_roots():
            self._cancel_brilliant()
        plan = self._creative_plan()
        changed = self.analysis_style != self.style_value.get() or self.analysis_plan != plan
        if changed:
            self.tactical_result = None
            self.pressure_result = None
            self.plan_result = None
            self.defense_result = None
        if changed and not self.fair_play_active and not self._outcome():
            scanning = self.tactical_status == "running"
            if not scanning:
                self._set_tactical_status("idle")
            if self.lines:
                self.analysis_status = "refining"
            self._submit_analysis(tactical=scanning)
        else:
            self.analysis_plan = plan
            if plan == INITIATIVE_PLAN and not self.fair_play_active and not self._outcome():
                self.worker.forecast.prepare(self.board, self.white_opening_value.get(), self.opening_value.get())
        self._draw_lines()
        self._render(cards_changed=True)
        self._publish_phone_state()

    def _band_changed(self, _event):
        self.manual_selection = False
        if (self._creative_plan() == INITIATIVE_PLAN
                and not self.fair_play_active and not self._outcome()):
            current_elo = self._target_elo()
            if self.plan_result is None or self.plan_result.target_elo != current_elo:
                if self.plan_result is not None:
                    kept = tuple(opt for opt in self.plan_result.options if not opt.elo_matched)
                    self.plan_result = replace(self.plan_result, options=kept, target_elo=None)
                self._submit_analysis(tactical=self.tactical_status == "running")
        self._draw_lines()
        self._draw_played()
        self._render(cards_changed=True)
        self._publish_phone_state()

    def _draw_played(self):
        if self.played:
            board, best, forced, runner_up = self.played
            self._show_played_grade(review_played_move(board, best, forced, runner_up=runner_up))

    def _show_played_grade(self, grade, *, provisional=False):
        self.played_review = grade
        self.played_status = "preview" if provisional else "graded"
        suffix = " · اولیه" if provisional else ""
        self.played_caption = f"{grade.san}   ·   {grade.label}{suffix}"
        self.played_detail = grade.reason

    def _main_score(self):
        if self.board_mates:
            distance = (len(self.board_mates[0]) + 1) // 2
            return score_text(chess.engine.PovScore(chess.engine.Mate(distance), self.board.turn))
        score = self.defense_result.score if self.defense_result else self.lines[0].score if self.lines else None
        if self.tactical_result:
            proven = max((review.score for review in self.tactical_result.chains if review.chain.forced_mate_in),
                         key=lambda candidate: candidate.pov(self.board.turn), default=None)
            if proven is not None and (score is None or proven.pov(self.board.turn) > score.pov(self.board.turn)):
                score = proven
        if (score and score.pov(self.board.turn) < chess.engine.Cp(0)
                and self._creative_plan() == CHECK_PRESSURE and self.pressure_result
                and any(option.proven for option in self.pressure_result.options)):
            score = chess.engine.PovScore(chess.engine.Cp(0), self.board.turn)
        return score_text(score) if score else None

    def _book_candidates(self, local):
        reviews = {line.move: line for line in self.review.moves if line.depth >= MIN_REVIEW_DEPTH}
        if self.tactical_result:
            reviews.update((item.move, item) for item in self.tactical_result.special_moves)
        cards = []
        for opening in self.opening_options:
            item = local.get(opening.move)
            review = reviews.get(opening.move) or (item.review if item else None)
            source = MoveSource("lesson", opening.name, opening.reason)
            sources = [source]
            if review:
                sources.append(ENGINE_SOURCE)
            if item:
                sources.extend(item.sources)
            cards.append(DisplayMove(opening.move, review, tuple(dict.fromkeys(sources)), opening=opening))
        ranks = {move: rank for rank, move in enumerate(self.review.ranked)}
        cards.sort(key=lambda card: ranks.get(card.move, len(ranks)))
        return tuple(cards[:CARD_COUNT])

    def _mate_candidates(self):
        refinements = {review.move: review for review in self.review.moves if review.label in ("Great", "Brilliant")}
        if self.tactical_result:
            for move in self.tactical_result.ordinary_moves:
                refinements.pop(move, None)
            refinements.update((review.move, review) for review in self.tactical_result.special_moves)
        cards = []
        for pv in self.board_mates[:CARD_COUNT]:
            distance = (len(pv) + 1) // 2
            score = chess.engine.PovScore(chess.engine.Mate(distance), self.board.turn)
            line = Candidate(pv[0], score, pv, 0)
            report = refinements.get(pv[0]) or review_played_move(self.board, line, line)
            report = replace(report, score=score, pv=pv, is_best=not cards)
            chain = describe_chain(self.board, pv)
            if chain:
                chain = replace(chain, forced_mate_in=distance)
                first = chain.steps[0]
                evidence = SacrificeEvidence(first.piece, first.acceptance, first.cost) if not first.ply else report.sacrifice
                report = replace(report, chain=chain, reason=chain.explanation, sacrifice=evidence,
                                 label="Brilliant" if not first.ply else report.label)
            cards.append(DisplayMove(line.move, report, (MATE_PROOF_SOURCE,), mate_in=distance))
        return tuple(cards)

    def _candidate_moves(self, local):
        self.tactical_moves = set()
        if self.board_mates:
            return self._mate_candidates()
        if self.opening_options and self._chosen_opening() != FREE_OPENING:
            return self._book_candidates(local)
        if self.analysis_status not in ("refining", "ready"):
            return ()
        defense = getattr(self, "defense_result", None)
        if defense:
            return self._defense_moves(defense)
        best = self.review.best
        if best and self.analysis_status == "refining" and needs_defense(self.board, self.lines):
            preview = DefenseOption(best, "دفاع اولیه", "در حال بررسی راه‌های تساوی و پاسخ‌های حریف است.")
            return (DisplayMove(best.move, best, (ENGINE_SOURCE,), defense=preview),)
        chosen = self.review.practical
        eligible = self.review.eligible
        verified_moves = self.review.demands.keys()
        reviews = {item.move: item for item in self.review.moves}
        for move in verified_moves - reviews.keys():
            reviews[move] = local[move].review
        if chosen:
            reviews[chosen.move] = chosen

        if self.tactical_result:
            for move in self.tactical_result.ordinary_moves & reviews.keys():
                reviews[move] = drop_special_grade(reviews[move])
            for verified in self.tactical_result.special_moves:
                original = reviews.get(verified.move)
                reviews[verified.move] = replace(
                    verified, is_best=bool(best and verified.move == best.move),
                    is_practical=bool(chosen and verified.move == chosen.move),
                    practical_reason=original.practical_reason if original else "",
                )
        scan = self.tactical_result
        scout_moves = scan.scout_moves if scan else frozenset()
        scout_brilliants = {review.move for review in scan.scout_brilliants} if scan else set()
        featured = [review for review in reviews.values() if review.chain or review.label in ("Brilliant", "Great")]
        featured.sort(key=lambda review: (not bool(review.chain and review.chain.forced_mate_in),
                                          -(len(review.chain.steps) if review.chain else 0),
                                          review.label != "Brilliant", review.move not in scout_brilliants,
                                          review.sacrifice is None, review.loss, -review.depth, review.move.uci()))
        self.tactical_moves = {review.move for review in featured}
        featured_moves = [review.move for review in featured]
        ranked = list(self.review.ranked)
        ideas = {}
        discovered = frozenset()
        reference = (best.move,) if best and (best.depth >= MIN_REVIEW_DEPTH or best.move in eligible) else ()
        leading_count = MIN_SUGGESTIONS
        reserved = ()
        selected_opening = None
        if self.style_value.get() == CREATIVE_STYLE:
            if self.tactical_result:
                discovered = self.tactical_result.discovered
            for move in verified_moves | self.tactical_moves:
                idea = creative_idea(self.board, reviews[move], self.review.demands.get(move))
                if idea:
                    ideas[move] = idea
            active_ideas = {review.move for review in featured if review.chain}
            other_ideas = sorted(ideas.keys() - self.tactical_moves, key=lambda move: (
                move not in active_ideas, -ideas[move].priority, move not in discovered, move not in eligible,
                reviews[move].is_best, reviews[move].loss, move.uci(),
            ))
            featured_moves.extend(other_ideas)
            ranked.sort(key=lambda move: (
                move not in active_ideas, -ideas[move].priority, move not in discovered, reviews[move].is_best
            ) if move in ideas else (True, 0, False, False))
            leading = set((*ranked[:2], *reference))
            sacrifices = tuple(item.move for item in featured
                               if (item.chain or item.label == "Brilliant") and item.move not in leading)
            sacrifices = tuple(sorted(sacrifices, key=lambda move: move not in scout_brilliants))
            reserved = sacrifices[:2] or tuple(item.move for item in featured if item.move not in leading)[:1]
            discovery = next((move for move in featured_moves if move in discovered and move not in leading and move not in reserved), None)
            if discovery is not None and len(reserved) < 2:
                reserved = (*reserved, discovery)
            if self.board.turn and len(reserved) < 2:
                reserved_moves = set((*leading, *reserved))
                options = (lesson for lesson in self.opening_options
                           if lesson.distinctive and lesson.move in verified_moves
                           and lesson.move not in reserved_moves and lesson.move not in self.tactical_moves)
                selected_opening = max(options, key=lambda lesson: reviews[lesson.move].score.pov(self.board.turn), default=None)
                if selected_opening:
                    reserved = (*reserved, selected_opening.move)
            if reserved:
                leading_count = min(2, max(1, CARD_COUNT - len(reserved) - len(reference)))
        leaders = ranked[:leading_count] or reference
        ordered = dict.fromkeys((*leaders, *reserved, *reference, *ranked[leading_count:], *featured_moves))
        if len(ordered) < MIN_SUGGESTIONS:
            fallback = sorted((reviews[move] for move in verified_moves - ordered.keys()), key=lambda review: (
                review.score.pov(self.board.turn), review.depth, review.move.uci(),
            ), reverse=True)
            ordered.update(dict.fromkeys(review.move for review in fallback[:MIN_SUGGESTIONS - len(ordered)]))
        engine_moves = {item.move for item in self.lines} | self.tactical_moves
        cards = []
        for move in tuple(ordered)[:CARD_COUNT]:
            review = reviews[move]
            sources = local[move].sources if move in local else ()
            proven = review.chain and review.chain.forced_mate_in
            if proven:
                sources = (MATE_PROOF_SOURCE, *sources)
            elif move in engine_moves and ENGINE_SOURCE not in sources:
                sources = (ENGINE_SOURCE, *sources)
            if move in scout_moves and scan.scout_name:
                sources = (self._berserk_source(scan.scout_name, review), *sources)
            elif not proven and move in discovered and move in ideas:
                source = MoveSource("lesson", "کاوش خلاقانه", "این حرکت بیرون از خطوط اولیهٔ موتور شناسایی و در جست‌وجوی هم‌عمق بررسی شد.")
                sources = (source, *sources)
            book = selected_opening if selected_opening and move == selected_opening.move else None
            cards.append(DisplayMove(move, review, sources, ideas.get(move), opening=book))
        return tuple(cards)

    @staticmethod
    def _berserk_source(name, review):
        detail = "Berserk این حرکت را برای بررسی معرفی کرد و استاک‌فیش آن را کنار خطوط مرجع سنجید."
        if review.chain and review.chain.forced_mate_in:
            detail = "Berserk این حرکت را برای بررسی معرفی کرد. مات مقابل همهٔ دفاع‌ها روی صفحه تأیید شد."
        elif review.label == "Brilliant" and review.sacrifice:
            detail += " قوی‌ترین راهِ قبول قربانی جداگانه تحلیل شد."
        return MoveSource("scout", name, detail)

    def _defense_moves(self, defense):
        source = MoveSource("lesson", "کاوش دفاعی", "این حرکت برای حفظ شانس مساوی بررسی شده است.")
        options = ordered_defenses(self.board, defense, self.band_by_label[self.band_value.get()])
        cards = {item.review.move: DisplayMove(item.review.move, item.review, (source,), defense=item)
                 for item in options}
        mates = []
        additions = []
        scan = self.tactical_result
        if scan:
            for review in scan.chains:
                if review.chain.forced_mate_in:
                    sources = (MATE_PROOF_SOURCE,)
                    if review.move in scan.scout_moves and scan.scout_name:
                        sources = (self._berserk_source(scan.scout_name, review), *sources)
                    mates.append(DisplayMove(review.move, review, sources))
                    cards.pop(review.move, None)
                    self.tactical_moves.add(review.move)
        if scan and scan.scout_name:
            anchor = max(defense.score.pov(self.board.turn), chess.engine.Cp(-25))
            for review in scan.scout_brilliants:
                if review.chain and review.chain.forced_mate_in:
                    continue
                original = cards.get(review.move)
                if (not keeps_quality(anchor, review.score.pov(self.board.turn))
                        or original and original.defense.priority >= 4):
                    continue
                demand = move_demand(self.board, review, sacrifice=review.sacrifice.material_cost)
                option = DefenseOption(review, review.sacrifice.theme, review.reason, demand=demand)
                origin = self._berserk_source(scan.scout_name, review)
                if original:
                    cards[review.move] = replace(original, review=review, defense=option, sources=(origin, source))
                else:
                    additions.append(DisplayMove(review.move, review, (origin, ENGINE_SOURCE), defense=option))
                self.tactical_moves.add(review.move)
        ordered = tuple(cards.values())
        return (*mates, *ordered[:1], *additions, *ordered[1:])[:CARD_COUNT]

    def _check_pressure_moves(self, band):
        board = self.board
        allowed = {item.move for item in self.opening_options} if self._chosen_opening() != FREE_OPENING else set()
        mates = {card.move: card for card in self._mate_candidates()} if self.board_mates else {}
        report = self.pressure_result
        options = {opt.review.move: opt for opt in report.options} if report else {}
        scan = self.tactical_result
        refuted = (report.refuted if report else frozenset()) | (scan.refuted_offers if scan else frozenset())
        anchor = max((line.score.pov(board.turn) for line in self.lines), default=None)
        if scan:
            for review in scan.special_moves:
                move = review.move
                if move in refuted or not board.is_legal(move):
                    continue
                chain = review.chain
                if chain and chain.forced_mate_in:
                    mates[move] = DisplayMove(move, review, (ENGINE_SOURCE,), mate_in=chain.forced_mate_in)
                    continue
                if anchor is not None and not keeps_quality(anchor, review.score.pov(board.turn)):
                    continue
                previous = options.get(move)
                if (not previous or not (previous.proven or previous.review.sacrifice)) and (
                        offer := pressure_for_verified_offer(board, review)):
                    options[move] = replace(offer, nominated=move in scan.scout_moves)
        if mates:
            fastest = min(card.mate_in for card in mates.values())
            anchor = max(anchor or chess.engine.Mate(fastest), chess.engine.Mate(fastest))
        cards = [card for move, card in sorted(mates.items(), key=lambda item: item[1].mate_in)
                 if not allowed or move in allowed]
        for option in ordered_pressure(board, replace(report, options=tuple(options.values())) if report else
                                       PressureReport(tuple(options.values())), band):
            review = option.review
            move = review.move
            if (move in mates or allowed and move not in allowed or not board.is_legal(move)
                    or move in refuted and not option.proven and not review.sacrifice):
                continue
            if anchor is not None:
                if option.proven and anchor > chess.engine.Cp(50):
                    continue
                score_pov = review.score.pov(board.turn)
                cliff_ok = (option.cliff_cp >= 110 and not anchor.is_mate() and not score_pov.is_mate()
                            and anchor.score() - score_pov.score() <= 45 and score_pov.score() >= -45)
                if not option.proven and not cliff_ok and not pressure_quality(anchor, score_pov, bridge=option.bridge):
                    continue
            if option.proven:
                source = MoveSource("lesson", "اثبات روی صفحه", "همهٔ پاسخ‌های قانونی در شاخه‌های این کیش بررسی شدند.")
            elif option.nominated and (scout_name := (report.scout_name if report else None) or (scan.scout_name if scan else None)):
                source = self._berserk_source(scout_name, review)
            else:
                source = ENGINE_SOURCE
            if review.sacrifice and review.label == "Brilliant":
                self.tactical_moves.add(move)
            sources = (source,) if source == ENGINE_SOURCE or option.proven else (source, ENGINE_SOURCE)
            cards.append(DisplayMove(move, review, sources, pressure=option))
        return tuple(cards[:CARD_COUNT])

    def _target_elo(self) -> int | None:
        return _band_target_elo(self.band_by_label.get(self.band_value.get()))

    def _initiative_moves(self, moves, band):
        board = self.board
        report = self.plan_result if self.plan_result and self.plan_result.plan == INITIATIVE_PLAN else None
        scan = self.tactical_result
        refuted = (report.refuted if report else frozenset()) | (scan.refuted_offers if scan else frozenset())
        openings = {item.move: item for item in self.opening_options} if self._chosen_opening() != FREE_OPENING else {}
        scores = [line.score.pov(board.turn) for line in self.lines]
        if self.board_mates:
            scores.extend(chess.engine.Mate((len(pv) + 1) // 2) for pv in self.board_mates)
        if self.defense_result:
            scores.append(self.defense_result.score.pov(board.turn))
        if scan:
            scores.extend(chess.engine.Mate(review.chain.forced_mate_in) for review in scan.chains
                          if review.chain.forced_mate_in)
        if not scores:
            return ()
        anchor = max(scores)
        anchor_cp = anchor.score(mate_score=10000)
        live_depth = max((line.depth for line in self.lines), default=0)
        cards = {}

        def include(card, ply):
            move, review = card.move, card.review
            score = review.score.pov(board.turn)
            option = card.plan
            gambit = bool(ply == -1 and option and option.book_line and option.book_line.target_motif
                          and board.piece_type_at(move.from_square) == chess.PAWN)
            is_offer = bool(review.sacrifice or gambit)
            setup = ply == -1 or bool(option and option.conditional)
            proven = bool(review.chain and review.chain.forced_mate_in)
            control = option.control if option else None
            current = next((line for line in self.lines if line.move == move and line.depth >= review.depth), None)
            use_control = (control and not anchor.is_mate()
                           and control.depth + int(current is None) >= live_depth)
            quality_anchor = control.score.pov(board.turn) if use_control else anchor
            speculative = bool(option and option.speculative)
            elo_choice = bool(option and option.elo_matched and (
                report is None or report.target_elo is None or report.target_elo == _band_target_elo(band)))
            conditional_trap = bool(option and option.conditional)
            if (review.label == "Blunder" or (not speculative and not elo_choice and not conditional_trap and review.label == "Mistake")
                    or (move in refuted and not proven and not speculative)
                    or openings and move not in openings or not board.is_legal(move)
                    or (not speculative and not elo_choice and not plan_quality(board, quality_anchor, score, offer=is_offer, setup=setup))):
                return
            if (not speculative and not elo_choice and current and not use_control and not review.chain
                    and not plan_quality(board, quality_anchor, current.score.pov(board.turn), offer=is_offer, setup=setup)):
                return
            demand = option.demand if option else self.review.demands.get(move)
            mate = score.mate() or 0
            themed = opening_priority(board, option.book_line if option else None)
            activity = option.weight if option and ply == -1 else 0
            diff_cp = max(0, anchor_cp - score.score(mate_score=10000))
            safe_bucket = (-(diff_cp // 25) if anchor_cp < -50 else -(diff_cp // 50) if anchor_cp >= 350 else 0) if ply == -1 else 0
            direct_offer = ply == 0 and not speculative and (
                review.label == "Brilliant" or proven or bool(option and option.counterintuitive))
            tal_rank = option.weight if speculative else 0
            winning_conversion = bool(option and ply == -1 and option.tier >= 3)
            rank = ((mate == 1, mate > 0, direct_offer and mate > 0, -mate if mate > 0 else 0), proven, ply == 0,
                    ply != -1, winning_conversion, elo_choice,
                    not speculative, bool(option and option.counterintuitive), tal_rank,
                    not bool(option and option.conditional),
                    bool(option and option.sustained_replies > 1),
                    option.tier if option and ply == -1 else 0, safe_bucket, themed, activity,
                    bool(option and option.continuation), score,
                    bool(demand and band.learning_level.fits(demand)), option.weight if option else 0,
                    -ply if ply is not None else 0)
            sources = card.sources
            if move in cards:
                previous_rank, previous = cards[move]
                sources = tuple(dict.fromkeys((*sources, *previous.sources)))
                if previous_rank > rank:
                    rank, card = previous_rank, previous
            is_best = bool(self.review.best and self.review.best.move == move)
            cards[move] = rank, replace(card, sources=sources, review=replace(card.review, is_best=is_best))

        if report:
            for option in report.options:
                if option.elo_matched and report.target_elo is not None and report.target_elo != _band_target_elo(band):
                    continue
                if option.sacrifice_ply is None and not option.control:
                    continue
                review = option.review
                sources = (ENGINE_SOURCE,)
                if option.nominated and report.survey.name:
                    sources = (self._berserk_source(report.survey.name, review), *sources)
                if option.book_line:
                    sources = (MoveSource("archive", "دیتابیس گشایش", option.book_line.source), *sources)
                include(DisplayMove(review.move, review, sources, opening=openings.get(review.move),
                                    plan=option, book_line=option.book_line), option.sacrifice_ply)

        independent = list(moves)
        if scan:
            for review in scan.special_moves:
                sources = (ENGINE_SOURCE,)
                if review.move in scan.scout_moves and scan.scout_name:
                    sources = (self._berserk_source(scan.scout_name, review), *sources)
                independent.append(DisplayMove(review.move, review, sources))
        for card in independent:
            review = card.review
            if not review or not review.pv or review.pv[0] != card.move:
                continue
            proven_chain = review.chain and review.chain.forced_mate_in
            if not (proven_chain or review.sacrifice and review.label == "Brilliant"):
                continue
            underpromotion = bool(review.sacrifice and card.move.promotion in UNDERPROMOTION_COSTS)
            witness = sacrifice_plan(board, review.pv, verified_compensation=bool(review.sacrifice),
                                     verified_underpromotion=underpromotion)
            if not witness:
                continue
            if proven_chain and witness.ply == review.chain.steps[0].ply:
                include(card, witness.ply)
            elif witness.ply == 0 and review.sacrifice and review.label == "Brilliant":
                demand = move_demand(board, review, sacrifice=witness.cost)
                demand = replace(demand, idea=witness.reason, calculation_plies=witness.plies)
                role = "قربانی ترفیع · ترفیع تاکتیکی" if underpromotion else review.sacrifice.theme
                option = PlanOption(review, role, witness.reason, demand, 6, 0, sacrifice_ply=0)
                include(replace(card, plan=option), 0)

        # Reconstruct the payoff from the played moves and the current engine
        # frame. A board transposition alone cannot carry a previous offer.
        if not any(rank[1] for rank, _ in cards.values()):
            for option in recovery_options(board, self.lines, refuted):
                include(DisplayMove(option.review.move, option.review, (ENGINE_SOURCE,), plan=option), None)

        if not cards:
            fallback = preview_plan(board, self.lines, INITIATIVE_PLAN, refuted=refuted)
            for option in fallback.options:
                sources = (ENGINE_SOURCE,)
                if option.book_line:
                    sources = (MoveSource("archive", "دیتابیس گشایش", option.book_line.source), *sources)
                include(DisplayMove(option.review.move, option.review, sources, opening=openings.get(option.review.move),
                                    plan=option, book_line=option.book_line), option.sacrifice_ply)

        ordered = tuple(card for _, card in sorted(cards.values(), key=lambda item: item[0], reverse=True))
        if self.defense_result:
            defenses = tuple(option for option in ordered_defenses(board, self.defense_result, band)
                             if board.is_legal(option.review.move) and (not openings or option.review.move in openings))
            has_exact_save = anchor_cp <= 35 and any(option.priority >= 4 for option in defenses)
            deep_pressure = (anchor.mate() or 0) < 0 or anchor_cp <= -220
            has_forcing_attack = any(
                (card.review.score.pov(board.turn).mate() or 0) > 0
                or (card.plan and card.plan.sacrifice_ply in (0, None)
                    and not card.plan.speculative
                    and (not deep_pressure or card.review.score.pov(board.turn).score(mate_score=10000) >= -120))
                for card in ordered
            )
            has_tactical_counter = has_forcing_attack or any(
                card.plan and (card.plan.sacrifice_ply in (0, 2, None) or card.plan.tier >= 3)
                for card in ordered
            )
            has_practical_save = anchor_cp <= -150 and any(option.priority >= 2 for option in defenses)
            if defenses and (not ordered or has_exact_save or (deep_pressure and not has_forcing_attack)
                             or (has_practical_save and not has_tactical_counter)):
                return tuple(DisplayMove(option.review.move, option.review, (ENGINE_SOURCE,),
                                         defense=replace(option, role=f"بازگشت به دفاع فعال · {option.role}"))
                             for option in defenses[:CARD_COUNT])
        if not ordered and needs_defense(board, self.lines) and self.review.best and (
                not openings or self.review.best.move in openings):
            best = self.review.best
            preview = DefenseOption(best, "بازگشت به دفاع فعال · دفاع اولیه",
                                    "در حال بررسی دفاع‌های مقاوم و راه‌های تساوی است.")
            return (DisplayMove(best.move, best, (ENGINE_SOURCE,), defense=preview),)
        if any(rank[1] and not (card.plan and card.plan.speculative) for rank, card in cards.values()):
            ordered = tuple(card for card in ordered if not card.plan or card.plan.sacrifice_ply != -1 or card.plan.tier > 1)
        if any(card.review.chain and card.review.chain.forced_mate_in and card.review.chain.steps[0].ply == 0
               for card in ordered):
            ordered = tuple(card for card in ordered if (card.review.score.pov(board.turn).mate() or 0) <= 1
                            or card.review.chain and card.review.chain.forced_mate_in)
        if anchor < chess.engine.Cp(-35):
            def counterattack(card):
                option = card.plan
                if option is None or option.counterintuitive or option.speculative:
                    return card
                if option.sacrifice_ply is None:
                    role = "ضدحمله و بازگشت ابتکار"
                elif anchor < chess.engine.Cp(-50):
                    if option.sacrifice_ply >= 0:
                        role = "ضدحمله با قربانی"
                    elif option.tier == 1:
                        role = "ضدحمله و ایجاد پیچیدگی"
                    else:
                        return card
                else:
                    return card
                return replace(card, plan=replace(option, role=role))

            ordered = tuple(map(counterattack, ordered))
        self.tactical_moves.update(card.move for card in ordered if card.review.label == "Brilliant" or card.review.chain)
        return ordered[:CARD_COUNT]

    def _with_style_plan(self, moves, band):
        if self._creative_plan() == INITIATIVE_PLAN:
            return self._initiative_moves(moves, band)
        return moves

    def _with_mating_examples(self, moves, local):
        if not self.mating_examples:
            return moves

        refuted = self.tactical_result.refuted_offers if self.tactical_result else ()
        pending = {line.moves[0]: line for line in self.mating_examples
                   if line.example.group == "classic"
                   and line.moves[0] not in self.review.rejections
                   and line.moves[0] not in refuted}
        if self.opening_options and self._chosen_opening() != FREE_OPENING:
            allowed = {option.move for option in self.opening_options}
            pending = {move: line for move, line in pending.items() if move in allowed}

        def annotate(card, line):
            source = MoveSource("lesson", line.example.title, line.example.explanation)
            return replace(card, mate_example=line, sources=(*card.sources, source))

        cards = []
        for card in moves:
            line = pending.pop(card.move, None)
            if line and not (card.mate_in or card.scout_brilliant or card.plan or card.pressure or card.review and card.review.chain):
                card = annotate(card, line)
            cards.append(card)
        if not pending:
            return tuple(cards)

        protected = {card.move for card in cards if (card.mate_in or card.mate_example or card.scout_brilliant or card.plan or card.pressure
                                                      or card.review and card.review.chain)}
        capacity = CARD_COUNT
        reviews = {item.move: item for item in self.review.moves if item.depth >= MIN_REVIEW_DEPTH}
        extras = []
        for move, line in tuple(pending.items())[:capacity - len(protected)]:
            item = local.get(move)
            review = reviews.get(move) or (item.review if item else None)
            if review and self.tactical_result and move in self.tactical_result.ordinary_moves:
                review = drop_special_grade(review)
            sources = item.sources if item else ()
            if review and ENGINE_SOURCE not in sources:
                sources = (*sources, ENGINE_SOURCE)
            extras.append(annotate(DisplayMove(move, review, sources), line))

        # A recorded example shares the usual arrow set. Keep proven mates
        # and visible examples if the far end of the engine list needs room.
        for index in reversed(range(len(cards))):
            if len(cards) + len(extras) <= capacity:
                break
            if cards[index].move not in protected:
                del cards[index]
        return (*cards, *extras)

    def _with_sound_traps(self, moves, local, *, initiative=False):
        """Highlight sound or winning opening traps with the purple arrow in FREE and INITIATIVE modes."""
        if self.quick_mates or not self.attack_lines or self.board_mates or self.defense_result:
            return moves
        if not self.lines or max(line.depth for line in self.lines) < MIN_REVIEW_DEPTH:
            return moves
        allowed = None
        if self.opening_options and self._chosen_opening() != FREE_OPENING:
            allowed = {option.move for option in self.opening_options}
        board = self.board
        anchor = max(line.score.pov(board.turn) for line in self.lines)
        refuted = self.tactical_result.refuted_offers if self.tactical_result else frozenset()
        if initiative and self.plan_result and self.plan_result.plan == INITIATIVE_PLAN:
            refuted = refuted | self.plan_result.refuted
        reviews = {review.move: review for review in self.review.moves if review.depth >= MIN_REVIEW_DEPTH}
        cards = {card.move: card for card in moves}
        matched = {}
        for line in self.attack_lines:
            if line.example.group != "classic":
                continue
            move = line.moves[0]
            if move in matched or not board.is_legal(move):
                continue
            if allowed is not None and move not in allowed:
                continue
            if move in self.review.rejections or move in refuted:
                continue
            card = cards.get(move)
            if card is not None:
                if (card.mate_in or card.mate_example or card.scout_brilliant
                        or (card.review and (card.review.chain or card.review.label == "Brilliant"))):
                    continue
                if initiative and card.plan and (
                        card.plan.sacrifice_ply in (0, 1, 2)
                        or card.plan.speculative or card.plan.conditional or card.plan.counterintuitive):
                    continue
                review = card.review
            else:
                item = local.get(move)
                review = reviews.get(move) or (item.review if item else None)
                if review is None or review.depth < MIN_REVIEW_DEPTH:
                    continue
            if review is None or review.label in ("Mistake", "Blunder"):
                continue
            score_pov = review.score.pov(board.turn)
            if not (move in self.review.demands or plan_quality(board, anchor, score_pov, setup=True)):
                continue
            source = MoveSource("lesson", line.example.title, line.example.explanation)
            if card is None:
                item = local.get(move)
                sources = item.sources if item else ()
                if ENGINE_SOURCE not in sources:
                    sources = (*sources, ENGINE_SOURCE)
                card = DisplayMove(move, review, sources)
            matched[move] = replace(card, mate_example=line, sources=tuple(dict.fromkeys((*card.sources, source))))
        if not matched:
            return moves
        result = [matched.get(card.move, card) for card in moves]
        extras = [card for move, card in matched.items() if move not in cards]
        if extras:
            protected = {c.move for c in result if (c.mate_in or c.mate_example or c.scout_brilliant
                                                    or (c.review and (c.review.chain or c.review.label == "Brilliant")))}
            for idx in reversed(range(len(result))):
                if len(result) + len(extras) <= CARD_COUNT:
                    break
                if result[idx].move not in protected:
                    del result[idx]
            result.extend(extras[:max(0, CARD_COUNT - len(result))])
        return tuple(result[:CARD_COUNT])

    def _with_attack_examples(self, moves, local):
        if not self.attack_lines or not (self.quick_mates or self.study_library_visible):
            return moves
        if self.opening_options and self._chosen_opening() != FREE_OPENING:
            return moves

        cards = {card.move: card for card in moves}
        verified = self.review.demands
        refuted = self.tactical_result.refuted_offers if self.tactical_result else ()
        reviews = {review.move: review for review in self.review.moves}
        matched = {}
        for line in self.attack_lines:
            move = line.moves[0]
            if move in matched or (line.example.group == "classic" and not self.quick_mates):
                continue
            card = cards.get(move)
            proof = bool(card and (card.mate_in or card.review and card.review.chain
                                   and card.review.chain.forced_mate_in))
            if not proof:
                if self.board_mates or self.defense_result or move in self.review.rejections or move in refuted:
                    continue
                if move not in verified and (not self.quick_mates or needs_defense(self.board, self.lines)):
                    continue
            if card is None:
                item = local.get(move)
                review = reviews.get(move) or (item.review if item else None)
                sources = item.sources if item else ()
                card = DisplayMove(move, review if move in verified else None, sources)
            source = MoveSource("lesson", line.example.title, line.example.explanation)
            sources = (*card.sources, source)
            if card.review and move in verified and not proof:
                sources = (*sources, ENGINE_SOURCE)
            matched[move] = replace(card, mate_example=line, sources=tuple(dict.fromkeys(sources)))
        if not matched:
            return moves

        proven_mates = tuple(card.move for card in moves if card.mate_in or (
            card.review and card.review.chain and card.review.chain.forced_mate_in))
        protected = tuple(card.move for card in moves if card.scout_brilliant or CHATGPT_SOURCE in card.sources)
        guided = tuple(sorted(matched, key=lambda move: move not in verified))
        ordered = dict.fromkeys((*proven_mates, *guided, *protected, *cards))
        cards.update(matched)
        return tuple(cards[move] for move in tuple(ordered)[:CARD_COUNT])

    def _with_brilliant(self, moves):
        review = self.api_result.review
        if not review or not self.lines or self.fair_play_active:
            return moves
        if not self.board.is_legal(review.move):
            return moves
        plan = self._creative_plan()
        if plan == INITIATIVE_PLAN and not (review.sacrifice and review.label == "Brilliant"
                                            or review.chain and review.chain.forced_mate_in):
            return moves
        pressure = pressure_for_verified_offer(self.board, review) if plan == CHECK_PRESSURE else None
        if plan == CHECK_PRESSURE and not (pressure or self.board.gives_check(review.move)):
            return moves
        allowed = self._allowed_brilliant_roots()
        if allowed is not None and review.move not in allowed:
            return moves
        mover = self.board.turn
        if self.board_mates:
            anchor = chess.engine.Mate((len(self.board_mates[0]) + 1) // 2)
        elif self.defense_result:
            anchor = self.defense_result.score.pov(mover)
        else:
            anchor = self.lines[0].score.pov(mover)
        if not (review.chain and review.chain.forced_mate_in) and not plan_quality(
                self.board, anchor, review.score.pov(mover), offer=True):
            return moves
        if self.tactical_result and review.move in self.tactical_result.refuted_offers and not (
                review.chain and review.chain.forced_mate_in):
            return moves
        if plan == INITIATIVE_PLAN:
            moves = tuple(card for card in moves if not card.plan or card.plan.sacrifice_ply != -1)

        self.tactical_moves.add(review.move)
        best = self.review.best
        for index, card in enumerate(moves):
            if card.move != review.move:
                continue
            if card.review and card.review.label == "Brilliant" and card.review.sacrifice and not card.mate_example:
                annotated = replace(card, sources=tuple(dict.fromkeys((CHATGPT_SOURCE, *card.sources))))
            else:
                verified = replace(review, is_best=bool(best and best.move == review.move))
                if card.pressure and card.pressure.proven:
                    return moves
                annotated = replace(card, review=verified, pressure=pressure, plan=None, mate_example=None,
                                    sources=tuple(dict.fromkeys((CHATGPT_SOURCE, ENGINE_SOURCE, *card.sources))))
            return (*moves[:index], annotated, *moves[index + 1:])

        # Stay within the same numbered-card capacity. Preserve the lead,
        # exact mates and exact draws when a separately verified offer is added.
        if self.board_mates:
            return moves
        card = DisplayMove(review.move, replace(review, is_best=bool(best and best.move == review.move)),
                           (CHATGPT_SOURCE, ENGINE_SOURCE))
        if pressure:
            card = replace(card, pressure=pressure)
        if len(moves) >= CARD_COUNT:
            tail = [i for i in range(len(moves) - 1, 0, -1) if not (
                moves[i].mate_in or moves[i].scout_brilliant
                or moves[i].review and (moves[i].review.is_best or moves[i].review.chain)
                or moves[i].pressure and moves[i].pressure.proven
                or moves[i].defense and moves[i].defense.priority >= 4
            )]
            if not tail:
                return moves
            index = tail[0]
            moves = (*moves[:index], *moves[index + 1:])
        if self.defense_result and any(c.defense and c.defense.priority >= 4 for c in moves):
            return (*moves, card)
        return (*moves[:1], card, *moves[1:])

    def _candidate_row(self, card, band, arrow, preferred):
        review = card.review
        pressure = card.pressure
        chain = review.chain if review else None
        demand = pressure.demand if pressure else card.defense.demand if card.defense else self.review.demands.get(card.move)
        if card.plan:
            demand = card.plan.demand
        if chain:
            demand = chain_demand(chain)
        tactical = card.move in self.tactical_moves
        if card.mate_in:
            at_level = band.learning_level.calculation_plies >= 2 * card.mate_in - 1
        elif card.plan and card.plan.elo_matched:
            at_level = True
        elif pressure or card.defense or chain or card.plan:
            at_level = bool(demand and demand.clear_idea and band.learning_level.fits(demand))
        else:
            at_level = card.move in self.review.eligible
        primary = card.move == preferred and at_level
        example = card.mate_example
        plies = max(band.practice_plies, 7) if review and (review.sacrifice or card.mate_in) else band.practice_plies
        if review and review.sacrifice and any(source.kind in ("scout", "chatgpt") for source in card.sources):
            plies = max(plies, 11)
        if card.plan:
            plies = max(plies, min(15, len(review.pv)))
            if card.plan.sacrifice_ply is not None:
                plies = max(plies, card.plan.demand.calculation_plies)
        if pressure:
            plies = max(plies, pressure.sequence.turns * 2)
        if chain:
            plies = max(plies, chain.plies)
        line = variation_tokens(self.board, review.pv[:plies]) if review else ()
        if chain:
            assessment = "sacrifice_chain"
            role = f"{len(chain.steps)} قربانی"
            if chain.forced_mate_in:
                role += f" · مات قطعی در {chain.forced_mate_in}"
            elif chain.mate_move:
                role += " · شاخهٔ مات با وزیر" if chain.queen_mate else " · شاخهٔ مات"
            if chain.steps[0].ply:
                role = f"تدارک · {role}"
            if not at_level:
                role += " · فراتر از Elo"
            reason = explanation = review.reason
        elif card.mate_in:
            finish = self.board.fullmove_number + card.mate_in - 1
            assessment, role = "mate", f"مات قطعی در {card.mate_in}"
            reason = explanation = f"در برابر همهٔ پاسخ‌های قانونی، مات حداکثر در حرکت {finish} انجام می‌شود."
            if review.sacrifice:
                explanation += f" {review.sacrifice.theme} بخشی از این خط است."
        elif example:
            line = variation_tokens(self.board, example.moves)
            assessment = "mate_example"
            if example.example.ends_in_mate:
                role = f"دام مات · حرکت {example.finish}"
                reason = f"اگر حریف {example.reply} بزند و خط نمونه ادامه پیدا کند، مات در حرکت {example.finish} رخ می‌دهد."
            elif example.example.group == "classic":
                role = f"دام گشایشی · حرکت {example.finish}"
                reason = (f"اگر حریف {example.reply} بزند و خط دام ادامه پیدا کند، تا حرکت {example.finish} برتری قاطع به دست می‌آید."
                          if example.reply else f"این حرکت وارد خط دام گشایشی تا حرکت {example.finish} می‌شود.")
            else:
                role = "ادامهٔ ثبت‌شده"
                reason = f"این شاخه تا حرکت {example.finish} ثبت شده است."
            if card.move not in self.review.demands:
                reason += " این حرکت از خط نمونه آمده و ارزیابی آن هنوز تأیید نشده است."
            explanation = f"{reason} {example.example.explanation}"
            if review and review.sacrifice:
                explanation += f" {review.reason}"
        elif pressure:
            assessment, role = "pressure", pressure.role
            reason = explanation = pressure.reason
            if not at_level:
                role += " · فراتر از Elo"
            if review.sacrifice:
                explanation += f" {review.reason}"
        elif card.book_line:
            entry = card.book_line
            assessment, role = "initiative_book", card.plan.role
            reason = card.plan.reason
            explanation = f"{reason} ادامهٔ ثبت‌شده در «{entry.source}»."
            if entry.idea and entry.idea != reason:
                explanation += f" {entry.idea}"
        elif card.plan:
            assessment, role = "style_plan", card.plan.role
            reason = explanation = card.plan.reason
            if card.opening:
                role += f" · {card.opening.name}"
            if not at_level:
                role += " · فراتر از Elo"
        elif card.opening:
            locked = self._chosen_opening() == card.opening.name
            assessment = "book"
            role = "انتخاب رپرتوار" if locked else card.opening.name
            if at_level:
                role += " · هم‌سطح"
            reason = card.opening.reason
            explanation = f"{reason} {review.reason}" if review else reason
            if review and review.label in ("Inaccuracy", "Mistake", "Blunder"):
                role += " · ریسک بالا"
        elif card.defense:
            assessment, role = "defense", card.defense.role
            reason = explanation = card.defense.reason
            if demand and demand.clear_idea and demand.idea != reason:
                explanation += f" {demand.idea}"
        else:
            themes = practice_themes(self.board, review)
            reason = " ".join((review.reason, *themes[:1]))
            explanation = review.reason if review.sacrifice else practice_explanation(
                review, band, line, themes, demand.idea if demand else "")
            assessment, role = "reference", "خط مرجع موتور"
            if card.idea and not tactical:
                assessment = "creative"
                role = f"{'خلاقانهٔ هم‌سطح' if at_level else 'خلاقانه'} · {card.idea.theme}"
                explanation = card.idea.reason + (f" پاسخِ بررسی‌شده: {line[1]}." if len(line) > 1 else "")
            elif tactical:
                assessment, role = "tactical", card.idea.theme if card.idea else "یافتهٔ تاکتیکی"
                if at_level:
                    role = f"هم‌سطح · {role}"
            elif primary:
                assessment, role = "verified", "پیشنهاد هم‌سطح"
            elif at_level:
                assessment, role = "verified", "متناسب با Elo"
            elif demand and demand.clear_idea:
                assessment, role = "advanced", "سالم · فراتر از Elo"
                explanation = f"این خط نیاز به درکِ «{demand.theme}» دارد. {demand.idea}"
            elif demand and not review.is_best:
                assessment, role = "verified", "گزینهٔ سالم"
            if assessment in ("creative", "tactical") and demand and demand.clear_idea and not at_level:
                role = f"فراتر از Elo · {role}"
                explanation += f" درک حرکت به «{demand.theme}» نیاز دارد که از بازهٔ انتخابی بالاتر است."
            if review.is_best and assessment not in ("reference", "creative"):
                role = f"{role} · خط مرجع موتور"
        if card.plan and card.plan.continuation:
            role += " · ادامهٔ طرح"
            explanation += " هدف حمله از خط قبلی دنبال و در موقعیت تازه دوباره بررسی شد."
        return {
            "uci": card.move.uci(), "san": self.board.san(card.move),
            "grade": review.label if review else "Example" if example else "Book", "reason": reason, "lesson": explanation,
            "practical_reason": demand.idea if at_level and demand else "",
            "score": score_text(review.score) if review else None, "pv": "  ".join(line),
            "best": bool(review and review.is_best), "practical": primary, "elo_fit": at_level,
            "preferred": card.move == preferred,
            "tactical": tactical, "mate_in": card.mate_in,
            "mate_example": example.example.key if example else None,
            "pressure": {"checks": pressure.sequence.checks, "streak": pressure.sequence.streak, "proven": pressure.proven,
                         "bridges": pressure.sequence.bridges, "ends_in_mate": pressure.sequence.ends_in_mate} if pressure else None,
            "plan": card.plan.role if card.plan else None,
            "chain": asdict(chain) if chain else None,
            "sacrifice": asdict(review.sacrifice) if review and review.sacrifice else None,
            "sources": [asdict(source) for source in card.sources],
            "assessment": assessment, "role": role,
            "arrow": asdict(arrow),
        }

    def _update_analysis_status(self):
        depth = self.defense_result.depth if self.defense_result else min(line.depth for line in self.lines)
        suggestions = len(self.card_rows)
        matched = sum(row["elo_fit"] for row in self.card_rows)
        status = f"{suggestions} پیشنهاد"
        if matched:
            status += f" · {matched} هم‌سطح"
        status += f" · عمق {depth}"
        if self._creative_plan() in (INITIATIVE_PLAN, CHECK_PRESSURE):
            self.analysis_label = status
            return
        if self.board_mates:
            status += " · مات روی صفحه تأیید شد"
        elif self.analysis_status == "refining":
            status += " · در حال جست‌وجوی راه تساوی" if needs_defense(self.board, self.lines) else " · در حال تکمیل"
        elif self.opening_options and self._chosen_opening() != FREE_OPENING:
            status += " · رپرتوار فعال"
        elif any(card.pressure and card.pressure.proven for card in self.display_moves):
            status += " · راه کیش دائم تأیید شد"
        elif self.defense_result:
            status += f" · {self.defense_result.status}"
            if self.board.legal_moves.count() == 1:
                status += " · تنها حرکت قانونی"
        elif self.board.legal_moves.count() == 1:
            status += " · تنها حرکت قانونی"
        elif not self.review.eligible:
            status += (" · گزینهٔ سالمِ هم‌سطح پیدا نشد" if self.review.demands
                       else " · شواهد کافی برای پیشنهاد نیست")
        elif 0 < suggestions < MIN_SUGGESTIONS:
            status += " · گزینه‌های سالم محدودند"
        elif not self.comparison_available:
            status += " · مقایسهٔ تکمیلی در دسترس نیست"
        elif (self.tactical_result is not None and self.style_value.get() == CREATIVE_STYLE
              and not any(card.idea or card.pressure or card.plan for card in self.display_moves)):
            status += " · ایدهٔ خلاقانهٔ تأییدشده پیدا نشد"
        self.analysis_label = status

    def _assess_lines(self, has_analysis):
        state = (self.revision, has_analysis, self.lines, self.local_moves, self.tactical_result)
        if self.assessment_cache and self.assessment_cache[0] == state:
            return self.assessment_cache[1:]
        local = {item.move: item for item in self.local_moves if self.board.is_legal(item.move)}
        if self.tactical_result:
            for item in compared_tactics(self.board, self.lines, self.tactical_result.confirmed):
                original = local.get(item.move)
                if original and original.review and original.review.depth >= item.review.depth:
                    continue
                sources = (*original.sources, ENGINE_SOURCE) if original else item.sources
                local[item.move] = replace(item, sources=tuple(dict.fromkeys(sources)))
        comparisons = ((item.review, item.control) for item in local.values() if item.review and item.control)
        confirmed = self.tactical_result.special_moves if self.tactical_result else ()
        assessment = assess_position(self.board, self.lines, complete=has_analysis,
                                     local_comparisons=comparisons, confirmed=confirmed)
        self.assessment_cache = state, assessment, local
        return assessment, local

    def _survival_override_for_pressure(self, moves, band):
        if not self.defense_result:
            return moves
        board = self.board
        allowed = {item.move for item in self.opening_options} if self._chosen_opening() != FREE_OPENING else set()
        defenses = tuple(option for option in ordered_defenses(board, self.defense_result, band)
                         if board.is_legal(option.review.move) and (not allowed or option.review.move in allowed))
        if not defenses:
            return moves
        if any(card.mate_in or (card.review and (card.review.score.pov(board.turn).mate() or 0) > 0) for card in moves):
            return moves
        if any(card.pressure and card.pressure.proven for card in moves):
            return moves
        anchor = max((line.score.pov(board.turn) for line in self.lines),
                     default=self.defense_result.score.pov(board.turn))
        anchor_cp = anchor.score(mate_score=10000)
        has_exact_save = anchor_cp <= 35 and any(option.priority >= 4 for option in defenses)
        deep_pressure = (anchor.mate() or 0) < 0 or anchor_cp <= -220
        has_recovery = any(card.review and card.review.score.pov(board.turn).score(mate_score=10000) >= -120 for card in moves)
        has_check_wave = any(card.pressure and card.pressure.sequence.checks >= 2 for card in moves)
        has_practical_save = anchor_cp <= -160 and any(option.priority >= 2 for option in defenses)
        if not moves or has_exact_save or (deep_pressure and not has_recovery) or (has_practical_save and not has_check_wave):
            return tuple(DisplayMove(option.review.move, option.review, (ENGINE_SOURCE,),
                                     defense=replace(option, role=f"دفاع برای مساوی · {option.role}"))
                         for option in defenses[:CARD_COUNT])
        return moves

    def _draw_lines(self):
        if self.screen_turn_pending:
            self.display_moves = self.arrows = ()
            self.card_rows = []
            self.pressure_label = ""
            return
        band = self.band_by_label[self.band_value.get()]
        has_analysis = self.analysis_status in ("refining", "ready")
        assessment, local = self._assess_lines(has_analysis)
        self.review = assessment.for_band(band)
        plan = self._creative_plan()
        if plan == INITIATIVE_PLAN:
            self.tactical_moves = set()
            mates = self._mate_candidates() if self.board_mates else ()
            moves = self._with_brilliant(self._with_sound_traps(self._with_style_plan(mates, band), local, initiative=True))
        elif plan == CHECK_PRESSURE:
            self.tactical_moves = set()
            moves = self._with_brilliant(self._survival_override_for_pressure(self._check_pressure_moves(band), band))
        else:
            moves = self._candidate_moves(local)
            if not self.quick_mates:
                moves = self._with_sound_traps(self._with_mating_examples(moves, local), local)
            moves = self._with_attack_examples(self._with_brilliant(moves), local)
        self.display_moves = moves
        preferred = moves[0].move if moves else None
        colors = tuple(MATE_EXAMPLE_COLOR if card.mate_example else grade_color(card.review.label if card.review else "Book")
                       for card in moves)
        arrows = layout_arrows(tuple(card.move for card in moves), colors)
        self.card_rows = [self._candidate_row(card, band, arrow, preferred) for card, arrow in zip(moves, arrows, strict=True)]
        if not self.manual_selection or not any(move.move == self.selected for move in moves):
            self.selected = preferred
            self.manual_selection = False
        self.arrows = arrows
        if has_analysis and self.lines:
            self._update_analysis_status()
        self._draw_pressure_status()

    def _draw_pressure_status(self):
        status = ""
        plan = self._creative_plan()
        if self.quick_mates and self.analysis_status != "terminal":
            guided = next((card for card in self.display_moves if card.mate_example), None)
            if guided:
                status = f"{self.board.san(guided.move)} · {guided.mate_example.example.title}"
            elif self.board_mates:
                status = "مات قطعی در این موقعیت اولویت دارد"
            elif self.attack_lines:
                status = "تحلیل موقعیت · ادامهٔ نمونه در اولویت نیست"
            elif self.mate_matches:
                status = "نوبتِ دفاع است · بعد از پاسخ حریف دوباره بررسی می‌شود"
            else:
                status = "ادامه‌ای از نمونه‌ها برای این موقعیت پیدا نشد"
        elif (plan in (INITIATIVE_PLAN, CHECK_PRESSURE) and not self.fair_play_active
              and self.analysis_status in ("pending", "refining", "ready", "error")):
            first = self.display_moves[0] if self.display_moves else None
            if first and first.mate_in:
                status = f"مات قطعی در {first.mate_in} حرکت"
            elif first and first.pressure:
                pressure = first.pressure
                status = (pressure.role if pressure.proven or pressure.sequence.checks < 2 else
                          f"{pressure.role} · {pressure.sequence.checks} کیش در خط بررسی‌شده")
            elif first and first.plan:
                status = first.plan.role
            elif first and first.defense:
                status = first.defense.role
            elif first and first.review.sacrifice:
                status = first.review.sacrifice.theme
            elif first and first.review.chain:
                status = "زنجیرهٔ قربانی تأیید شد"
            elif self.analysis_status == "ready" and self.tactical_status != "running":
                if plan == INITIATIVE_PLAN:
                    lead = max((line.score.pov(self.board.turn) for line in self.lines), default=None)
                    if lead is not None and lead < chess.engine.Cp(-35):
                        side = "سیاه" if self.board.turn else "سفید"
                        status = f"کاوش کامل شد · برتری {side} · مسیر هم‌سطحی برای ضدحمله پیدا نشد."
                    else:
                        status = "کاوش کامل شد · مسیر سالمی برای قربانی Brilliant یا زمینه‌چینی آن پیدا نشد."
                else:
                    status = "در این موقعیت مسیر سالمی برای کیش‌های ممتد یا کیش دائم پیدا نشد."
            else:
                status = ("در حال بررسی تدارک قربانی و پاسخ‌های حریف…"
                          if plan == INITIATIVE_PLAN else "در حال سنجش مسیرهای کیش و پاسخ‌های حریف…")
            if self.plan_error or self.tactical_status == "error" or self.analysis_status == "error":
                status = ("تحلیل تکمیلی کامل نشد · پیشنهادهای موجود برای همین موقعیت"
                          if first else "تحلیل این موقعیت کامل نشد")
        self.pressure_label = status

    def _select(self, index):
        if index < len(self.display_moves):
            self.selected = self.display_moves[index].move
            self.manual_selection = True
            self._draw_lines()
        self._render(cards_changed=True)
