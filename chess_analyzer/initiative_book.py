"""Position-indexed, engine-screened opening lines for the initiative style."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chess

from .check_pressure import keeps_quality
from .training import FREE_OPENING, opening_lessons


BOOK_MOVES = 14
BOOK_PATH = Path(__file__).with_name("study_data") / "initiative_openings.json"


@dataclass(frozen=True, slots=True)
class BookLine:
    moves: tuple[chess.Move, ...]
    source: str
    idea: str
    target_motif: str = ""
    target_window: tuple[int, int] = (6, 14)
    screened: bool = True
    priority: int = 1

    @property
    def move(self):
        return self.moves[0]


def opening_priority(board, entry):
    return entry.priority if board.fullmove_number <= 10 and entry and entry.target_motif else 0


@lru_cache(maxsize=1)
def _positions():
    try:
        with BOOK_PATH.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return {}


def playable_score(anchor, score):
    if anchor == score or keeps_quality(anchor, score):
        return True
    return not anchor.is_mate() and not score.is_mate() and anchor.score() - score.score() <= 25


def opening_lines(board: chess.Board) -> tuple[BookLine, ...]:
    if board.chess960 or board.fullmove_number > BOOK_MOVES or board.is_game_over():
        return ()
    positions = _positions()
    records = positions.get(board.epd(en_passant="legal")) or positions.get(board.epd(), ())
    lines = []
    for priority, (pv, source, idea, *theme) in enumerate(records):
        moves = tuple(chess.Move.from_uci(uci) for uci in pv.split())
        if moves and board.is_legal(moves[0]):
            motif = theme[0] if theme else ""
            window = tuple(theme[1]) if len(theme) > 1 else (6, 14)
            screened = theme[2] if len(theme) > 2 else True
            lines.append(BookLine(moves, source, idea, motif, window, screened, len(records) - priority))
    return tuple(lines)


def book_exit(board: chess.Board, white_opening, black_opening):
    """Follow playable book choices on both sides; keep the real root and move history."""
    position = board.copy()
    while choices := opening_lines(position):
        choices = tuple(item for item in choices if item.screened)
        repertoire = white_opening if position.turn else black_opening
        if repertoire != FREE_OPENING:
            allowed = {item.move for item in opening_lessons(position, repertoire)}
            if allowed:
                choices = tuple(item for item in choices if item.move in allowed)
        if not choices:
            break
        position.push(choices[0].move)
    if len(position.move_stack) > len(board.move_stack) and not position.is_game_over():
        return position
    return None
