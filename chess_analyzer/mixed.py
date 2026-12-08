"""Nominate moves independently and compare them in one Stockfish search."""

from dataclasses import dataclass, replace

import chess

from .coach import Candidate, MIN_REVIEW_DEPTH, MoveReview, review_played_move
from .lesson_moves import inspect_lessons, lesson_moves
from .training import opening_lessons


@dataclass(frozen=True, slots=True)
class MoveSource:
    kind: str
    label: str
    detail: str


ENGINE_SOURCE = MoveSource("engine", "استاک‌فیش", "این گزینه از تحلیل Stockfish به دست آمد.")


@dataclass(frozen=True, slots=True)
class LocalCandidate:
    move: chess.Move
    sources: tuple[MoveSource, ...]
    review: MoveReview | None = None
    control: Candidate | None = None

    @property
    def historical(self) -> bool:
        return any(source.kind == "archive" for source in self.sources)


def from_archive(records) -> tuple[LocalCandidate, ...]:
    candidates = []
    for record in records:
        titles = [f"{source.player} · {source.title}" for source in record.sources[:2]]
        if record.count > len(titles):
            titles.append(f"{record.count - len(titles)} بازی دیگر")
        source = MoveSource("archive", "آرشیو بازی‌ها", "؛ ".join(titles))
        candidates.append(LocalCandidate(record.move, (source,)))
    return tuple(candidates)


def _compared_moves(board, lines, controls, challengers):
    by_move = {line.move: line for line in lines}
    reference = by_move.get(controls[0])
    if not reference or reference.depth < MIN_REVIEW_DEPTH:
        return {}
    peers = {line.move: line for line in lines
             if line.depth >= MIN_REVIEW_DEPTH and abs(line.depth - reference.depth) <= 1}
    anchor = max((peers[move] for move in controls if move in peers), key=lambda line: line.score.pov(board.turn))
    return {move: (review_played_move(board, anchor, line), anchor) for move, line in peers.items()
            if move in challengers and abs(line.depth - anchor.depth) <= 1}


def compared_tactics(board, baseline, confirmed) -> tuple[LocalCandidate, ...]:
    """Reuse the tactical search for new alternatives rated alongside a broad-search leader."""
    if not baseline or not confirmed:
        return ()
    outside = {line.move for line in confirmed} - {line.move for line in baseline}
    controls = tuple(line.move for line in baseline[:2])
    results = _compared_moves(board, confirmed, controls, outside)
    return tuple(LocalCandidate(move, (ENGINE_SOURCE,), review, anchor) for move, (review, anchor) in results.items())


def compare_local(engine, board, baseline, archive, cancelled, *, on_progress=None) -> tuple[LocalCandidate, ...]:
    """Search local nominations alongside the top regular lines as controls."""
    if not baseline:
        return archive
    engine_moves = {line.move for line in baseline}
    nominated = {candidate.move: candidate for candidate in archive if board.is_legal(candidate.move)}
    book_moves = []

    for opening in opening_lessons(board):
        source = MoveSource("lesson", opening.name, opening.reason)
        if opening.move in nominated:
            entry = nominated[opening.move]
            nominated[opening.move] = replace(entry, sources=(*entry.sources, source))
        else:
            nominated[opening.move] = LocalCandidate(opening.move, (source,))
        book_moves.append(opening.move)
    challenges = [move for move in dict.fromkeys((*book_moves, *nominated)) if move not in engine_moves]

    lessons = inspect_lessons(board)
    for lesson in lesson_moves(board, set(), limit=4, catalogue=lessons):
        if lesson.move in engine_moves:
            source = MoveSource("lesson", lesson.name, lesson.reason)
            entry = nominated.get(lesson.move)
            if entry:
                nominated[lesson.move] = replace(entry, sources=(*entry.sources, source))
            else:
                nominated[lesson.move] = LocalCandidate(lesson.move, (source,))

    # Keep room to verify an instructional option when the archive fills the first batch.
    slots = max(1, 3 - len(challenges))
    for lesson in lesson_moves(board, engine_moves | nominated.keys(), limit=slots, include_basic=True, catalogue=lessons):
        source = MoveSource("lesson", lesson.name, lesson.reason)
        nominated[lesson.move] = LocalCandidate(lesson.move, (source,))
        challenges.append(lesson.move)

    controls = tuple(line.move for line in baseline[:2])
    # Include every off-list archive move while keeping each MultiPV search small.
    for start in range(0, len(challenges), 3):
        batch = challenges[start:start + 3]
        roots = (*controls, *batch)
        comparison = engine.analyse(board, depth=16, multipv=len(roots), root_moves=roots,
                                    time_limit=1.7, cancel_event=cancelled)
        compared = _compared_moves(board, comparison, controls, set(batch))
        for move, (review, anchor) in compared.items():
            nominated[move] = replace(nominated[move], review=review, control=anchor)
        if on_progress and compared and start + len(batch) < len(challenges):
            on_progress(tuple(nominated.values()))
    return tuple(nominated.values())
