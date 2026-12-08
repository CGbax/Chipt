"""Review recorded moves against an independent, local reference of rated games."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Event
from urllib.parse import urlsplit

import chess

from .engine import AnalysisInterrupted, Candidate, EngineSession


REFERENCE_SCHEMA = "stockfish-studio-fair-play/1"
REFERENCE_ENGINE = "Stockfish 19"
DEPTH = 9
CHECKPOINTS = (8,)
# The reference also carries a legacy window that is too sparse to score.
_REFERENCE_WINDOWS = frozenset((*CHECKPOINTS, 14))
RATING_STEP = 400
_MAX_TAIL = 0.05 / 4  # Retain the previous per-comparison bound.
REFERENCE_FILE = Path(__file__).with_name("study_data") / "fair_play_reference.json"
REFERRED_SIDE = "این طرف برای بازبینی علامت دارد"
ReplaySearchCache = OrderedDict[tuple[int, str, tuple[chess.Move, ...]], tuple[Candidate, ...]]


@dataclass(frozen=True, slots=True)
class Player:
    key: str
    band: int


@dataclass(frozen=True, slots=True)
class GameContext:
    key: str
    speed: str
    players: tuple[Player | None, Player | None]

    def player(self, color: chess.Color) -> Player | None:
        return self.players[0 if color == chess.WHITE else 1]

    @classmethod
    def from_headers(cls, headers: Mapping[str, str]) -> GameContext | None:
        site = urlsplit(headers.get("Site", "?"))
        game_id = site.path.lstrip("/").split("/")[0]
        if site.netloc.casefold() not in ("lichess.org", "www.lichess.org") or not re.fullmatch("[a-zA-Z0-9]{8}", game_id):
            return None
        if "BOT" in (headers.get("WhiteTitle"), headers.get("BlackTitle")):
            return None
        clock = re.fullmatch(r"(\d{1,5})\+(\d{1,4})", headers.get("TimeControl", ""))
        if not clock:
            return None
        base, increment = (int(value) for value in clock.groups())
        expected = base + 40 * increment
        if not 180 <= expected < 1500:
            return None
        speed = "blitz" if expected < 480 else "rapid"

        def player(color: str) -> Player | None:
            name = headers.get(color, "").strip().casefold()
            rating = headers.get(f"{color}Elo", "")
            if not name or name == "?" or not re.fullmatch(r"\d{3,4}", rating):
                return None
            return Player(_key(name), int(rating) // RATING_STEP * RATING_STEP)

        return cls(_key(game_id), speed, (player("White"), player("Black")))


def _key(identifier: str) -> str:
    return sha256(identifier.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True, slots=True)
class Observation:
    ply: int
    color: chess.Color
    kind: str
    separation: int = 0
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Mark:
    label: str
    detail: str
    flagged: bool = False


def _recorded_lines(engine, board, depth, seconds, cancel, cache):
    if cancel.is_set():
        raise AnalysisInterrupted
    if cache is not None:
        key = depth, board.root().fen(), tuple(board.move_stack)
        if key in cache:
            cache.move_to_end(key)
            return cache[key]

    lines = engine.analyse(board, depth=depth, multipv=2, time_limit=seconds, cancel_event=cancel)
    if cache is not None and len(lines) == 2 and min(line.depth for line in lines) >= depth:
        cache[key] = tuple(lines)
        if len(cache) > 256:
            cache.popitem(last=False)
    return lines


def _observation(engine, board, move, ply, cancel, *, cache=None):
    if ply <= 12:
        return Observation(ply, board.turn, "context", detail="این نوبت در ابتدای گشایش بود.")
    if board.legal_moves.count() < 4 or board.is_check():
        return Observation(ply, board.turn, "context", detail="پاسخ‌های قانونی محدود بودند یا شاه در کیش بود.")
    lines = _recorded_lines(engine, board, DEPTH, 1.0, cancel, cache)
    if len(lines) != 2 or min(line.depth for line in lines) < DEPTH:
        return Observation(ply, board.turn, "missing")
    lead, other = (line.score.pov(board.turn).score() for line in lines)
    best = lines[0].move
    if lead is None or other is None or abs(lead) >= 350:
        return Observation(ply, board.turn, "context", detail="موتور مات یا برتری قاطع یک طرف را ارزیابی کرد.")
    if lead - other < 25:
        return Observation(ply, board.turn, "context", detail="ارزیابی دو خط برتر موتور به هم نزدیک بود.")
    if board.is_capture(best):
        recapture = board.move_stack and best.to_square == board.peek().to_square
        if recapture:
            return Observation(ply, board.turn, "context", detail="انتخاب اول موتور بازپس‌گیری فوری بود.")
    return Observation(ply, board.turn, "match" if move == best else "other", lead - other)


def observations(
    engine: EngineSession, root: chess.Board, moves: Iterable[chess.Move], cancel: Event,
    colors: frozenset[chess.Color] = frozenset((chess.WHITE, chess.BLACK)),
    *, cache: ReplaySearchCache | None = None,
) -> tuple[Observation, ...]:
    board = root.copy()
    seen = set()
    counts = {color: 0 for color in colors}
    records = []
    for ply, move in enumerate(moves, start=1):
        if cancel.is_set():
            raise AnalysisInterrupted
        if not board.is_legal(move) or board.is_game_over():
            raise ValueError("حرکت نامعتبر در بازی ثبت‌شده")
        key = board.epd(en_passant="legal")
        if key in seen:
            item = Observation(ply, board.turn, "context", detail="این موقعیت قبلاً در بازی تکرار شده بود.")
        elif board.turn not in colors or counts[board.turn] >= CHECKPOINTS[-1]:
            item = Observation(ply, board.turn, "context", detail="این نوبت خارج از نمونهٔ آماری این بازبینی بود.")
        else:
            item = _observation(engine, board, move, ply, cancel, cache=cache)
            if item.kind in ("match", "other"):
                counts[board.turn] += 1
        records.append(item)
        seen.add(key)
        board.push(move)
    return tuple(records)


def checkpoints(records: Iterable[Observation], color: chess.Color) -> dict[int, tuple[Observation, ...]]:
    samples = []
    windows = {}
    for row in records:
        if row.color != color:
            continue
        if row.kind == "missing":
            break
        if row.kind in ("match", "other"):
            samples.append(row)
            if len(samples) in CHECKPOINTS:
                windows[len(samples)] = tuple(samples)
    return windows


@dataclass(frozen=True, slots=True)
class ReferenceGame:
    key: str
    player: str
    windows: dict[int, int]


class Reference:
    def __init__(self, rows: dict[tuple[str, int, chess.Color], tuple[ReferenceGame, ...]]) -> None:
        self.rows = rows

    @classmethod
    def load(cls, path: Path = REFERENCE_FILE) -> Reference:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("schema") != REFERENCE_SCHEMA
                or data.get("engine") != REFERENCE_ENGINE or not isinstance(data.get("groups"), list)):
            raise ValueError("مرجع آماری با نسخهٔ تحلیل سازگار نیست")
        rows = {}
        for group in data["groups"]:
            speed, band, color = group["speed"], group["band"], group["white"]
            if speed not in ("blitz", "rapid") or type(band) is not int or band % RATING_STEP or type(color) is not bool:
                raise ValueError("گروه مرجع نامعتبر")
            entries = []
            for key, player, items in group["games"]:
                windows = {int(n): count for n, count in items.items()}
                if not windows or any(n not in _REFERENCE_WINDOWS or type(k) is not int or not 0 <= k <= n for n, k in windows.items()):
                    raise ValueError("نمونهٔ مرجع نامعتبر")
                if not re.fullmatch(r"[0-9a-f]{24}", key) or not re.fullmatch(r"[0-9a-f]{24}", player):
                    raise ValueError("شناسهٔ نمونهٔ مرجع نامعتبر")
                entries.append(ReferenceGame(key, player, windows))
            rows[speed, band, color] = tuple(entries)
        return cls(rows)

    def counts(self, game: GameContext, color: chess.Color, player: Player, n: int) -> list[int]:
        results = {}
        for sample in self.rows.get((game.speed, player.band, color), ()):
            if sample.key != game.key and sample.player != player.key and n in sample.windows:
                results.setdefault(sample.player, sample.windows[n])
        return list(results.values())


def _unusual(peers, hits):
    return (1 + sum(count >= hits for count in peers)) / (1 + len(peers)) <= _MAX_TAIL


def assess(records: tuple[Observation, ...], game: GameContext, reference: Reference, *, confirm_matches) -> dict[int, Mark]:
    marks = {}
    for color in (chess.WHITE, chess.BLACK):
        player = game.player(color)
        relevant = [row for row in records if row.color == color]
        if player is None:
            marks.update({row.ply: Mark("شواهد ناکافی", "ریتینگ ثبت‌شدهٔ این طرف در PGN در دسترس نیست.")
                          for row in relevant})
            continue

        strongest = {}
        default = Mark("شواهد ناکافی", "تعداد موقعیت‌های قابل‌مقایسه یا نمونه‌های مرجع کافی نیست.")
        for n, window in checkpoints(relevant, color).items():
            peers = reference.counts(game, color, player, n)
            if 1 / (len(peers) + 1) > _MAX_TAIL:
                continue
            default = Mark("نشانه‌ای برای ارجاع پیدا نشد",
                           f"الگوی این طرف با {len(peers)} بازیکن مرجع هم‌رده مقایسه شد.")
            matches = tuple(row for row in window if row.kind == "match")
            if not _unusual(peers, len(matches)):
                continue

            # A deeper search can only remove hits. Reapply the same reference
            # test to the confirmed count before any individual move is marked.
            confirmed = confirm_matches(frozenset(row.ply for row in matches))
            verified = [row for row in matches if row.ply in confirmed]
            if not _unusual(peers, len(verified)):
                default = Mark("شواهد ناکافی", "الگوی اولیه در بازسنجی عمیق شواهد کافی نداشت.")
                continue

            contributing = sorted(verified, key=lambda row: (-row.separation, row.ply))[:4]
            detail = (f"در {len(verified)} از {n} موقعیت، تطابق حرکت با انتخاب روشن موتور در بازسنجی عمیق تأیید شد. "
                      f"الگو در مقایسه با {len(peers)} بازیکن مرجع هم‌رده غیرمعمول بود.")
            strongest.update({row.ply: Mark("مشکوک به کمک موتور", detail, True) for row in contributing})
            default = Mark(REFERRED_SIDE, "نوبت‌هایی که در الگو سهم داشتند با نشان جدا مشخص‌اند.")
        for row in relevant:
            if row.ply in strongest:
                marks[row.ply] = strongest[row.ply]
            elif row.kind == "context":
                marks[row.ply] = Mark("این حرکت وارد مقایسه نشد", row.detail)
            elif row.kind == "missing":
                marks[row.ply] = Mark("شواهد ناکافی", "موتور دو خط قابل‌مقایسه برنگرداند.")
            else:
                marks[row.ply] = default
    return marks


def _confirm_matches(engine, board, plies, cancel, *, cache=None):
    position = board.root()
    confirmed = set()
    for ply, move in enumerate(board.move_stack, start=1):
        if cancel.is_set():
            raise AnalysisInterrupted
        if ply in plies:
            lines = _recorded_lines(engine, position, 13, 2.0, cancel, cache)
            scores = [line.score.pov(position.turn).score() for line in lines]
            if (len(lines) == 2 and min(line.depth for line in lines) >= 13 and lines[0].move == move
                    and all(score is not None for score in scores)
                    and abs(scores[0]) < 350 and scores[0] - scores[1] >= 25):
                confirmed.add(ply)
        position.push(move)
    return confirmed


def review_game(
    engine: EngineSession, board: chess.Board, context: GameContext | None, cancel: Event,
    *, cache: ReplaySearchCache | None = None,
) -> dict[int, Mark]:
    if not board.move_stack:
        return {}
    if context is None or board.root().fen() != chess.STARTING_FEN:
        return {ply: Mark("شواهد ناکافی", "برای این منبع، نوع بازی یا کنترل زمان مرجع منطبق در دسترس نیست.")
                for ply in range(1, len(board.move_stack) + 1)}
    reference = Reference.load()
    colors = frozenset(
        color for color in (chess.WHITE, chess.BLACK)
        if (player := context.player(color)) and (context.speed, player.band, color) in reference.rows
    )
    if colors and engine.start().name != REFERENCE_ENGINE:
        return {ply: Mark("موتور ناسازگار با مرجع", "این دادهٔ مرجع با Stockfish 19 تحلیل شده است.")
                for ply in range(1, len(board.move_stack) + 1)}
    records = observations(engine, board.root(), board.move_stack, cancel, colors, cache=cache)
    def confirm(plies):
        return _confirm_matches(engine, board, plies, cancel, cache=cache)

    results = assess(records, context, reference, confirm_matches=confirm)
    for row in records:
        if row.color not in colors and context.player(row.color):
            results[row.ply] = Mark("شواهد ناکافی", "برای بازهٔ ریتینگ و کنترل زمان این طرف مرجع منطبق در دسترس نیست.")
    return results
