"""Root comparisons and continuation hints shared by the attacking styles."""

from dataclasses import dataclass, replace

import chess
import chess.engine

from .coach import MIN_REVIEW_DEPTH
from .engine import AnalysisInterrupted
from .practice import king_flights


def keeps_quality(anchor, score):
    mate = score.mate()
    if (best_mate := anchor.mate()) is not None and best_mate > 0:
        return mate is not None and 0 < mate <= best_mate + int(best_mate > 1)
    if mate is not None:
        return mate > 0
    if anchor.is_mate():
        return True
    cp, best_cp = score.score(), anchor.score()
    if best_cp >= 125:
        allowance = min(170, max(45, best_cp // 5))
        return cp >= 100 and best_cp - cp <= allowance
    if best_cp >= -25:
        return cp >= -25 and best_cp - cp <= 35
    return best_cp - cp <= 25


def plan_quality(board, anchor, score, *, offer=False, setup=False):
    if anchor == score or keeps_quality(anchor, score):
        return True
    if anchor.is_mate() or score.is_mate():
        return (score.mate() or 0) < (anchor.mate() or 0) < 0
    best_cp, cp = anchor.score(), score.score()
    if offer and best_cp >= 300 and cp >= 250 and best_cp - cp <= min(180, max(100, best_cp // 4)):
        return True
    # An attacking setup may use part of an existing advantage. Concrete
    # sacrifices and moves in worse positions use the tighter comparison.
    if setup and best_cp >= 90 and cp >= 60 and best_cp - cp <= min(100, best_cp // 2 + 10):
        return True
    if setup and -25 <= best_cp < 90 and cp >= -25 and best_cp - cp <= 45:
        return True
    ply = 2 * (board.fullmove_number - 1)
    if setup and best_cp < -50:
        loss = anchor.wdl(ply=ply).expectation() - score.wdl(ply=ply).expectation()
        return best_cp - cp <= 45 or (best_cp - cp <= 75 and loss <= 0.03)
    balanced_offer = offer and -50 <= best_cp <= 85 and cp >= -35
    behind = best_cp < -35
    if not (balanced_offer or behind) or best_cp - cp > 65:
        return False
    limit = 0.05 if balanced_offer else 0.02
    return anchor.wdl(ply=ply).expectation() - score.wdl(ply=ply).expectation() <= limit


def complete_frame(lines, *, minimum=MIN_REVIEW_DEPTH, roots=None):
    return (bool(lines) and lines[0].depth >= minimum and all(line.depth == lines[0].depth for line in lines)
            and (roots is None or {line.move for line in lines} == set(roots)))


def searched(engine, board, moves, count, seconds, cancelled, depth=17):
    if cancelled.is_set():
        raise AnalysisInterrupted
    roots = tuple(moves) if moves is not None else None
    if roots == ():
        return ()
    limit = min(count, len(roots) if roots is not None else board.legal_moves.count())
    if not limit:
        return ()
    return tuple(engine.analyse(board, depth=depth, multipv=limit, root_moves=roots, time_limit=seconds,
                                cancel_event=cancelled))


def join_line(board, line, prefix, tail):
    """Keep the original root evaluation as an upper bound."""
    value = tail.score.pov(board.turn)
    mate = value.mate()
    if mate is not None:
        value = chess.engine.Mate((prefix + 1) // 2 + mate if mate > 0 else mate - prefix // 2)
    score = chess.engine.PovScore(min(line.score.pov(board.turn), value), board.turn)
    return replace(line, score=score, pv=(*line.pv[:prefix], *tail.pv), depth=min(line.depth, tail.depth))


def finish_mate_pv(engine, board, line, winner, cancelled):
    """Replay a reported mate and complete a truncated display variation."""
    mate = line.score.pov(winner).mate()
    if not mate or not 0 < mate <= 9 or not line.pv:
        return line
    position = board.copy()
    for move in line.pv:
        if not position.is_legal(move) or position.is_game_over():
            return line
        position.push(move)
    if position.is_game_over():
        return line
    tail = searched(engine, position, None, 1, 0.65, cancelled, depth=19)
    if not tail or not (tail[0].score.pov(winner).mate() or 0) > 0:
        return line
    for move in tail[0].pv:
        if not position.is_legal(move) or position.is_game_over():
            return line
        position.push(move)
    if position.is_checkmate():
        return replace(line, pv=(*line.pv, *tail[0].pv))
    return line


@dataclass(frozen=True, slots=True)
class ContinuationHint:
    exact_move: chess.Move | None = None
    target_squares: frozenset[chess.Square] = frozenset()
    attacking_pieces: frozenset[chess.Square] = frozenset()

    def rank(self, board, move):
        if move == self.exact_move:
            return 2
        if move.from_square not in self.attacking_pieces:
            return 0
        targets = chess.SquareSet(self.target_squares)
        if move.to_square in targets:
            return 1
        after = board.copy(stack=False)
        after.push(move)
        return int(bool(after.attacks(move.to_square) & (targets - board.attacks(move.from_square))))


def continuation_hint(parent, live, pv):
    if len(pv) < 3 or len(live.move_stack) < 2 or live.move_stack[-2] != pv[0]:
        return None
    if live.peek() == pv[1] and live.is_legal(pv[2]):
        return ContinuationHint(exact_move=pv[2])
    expected = parent.copy(stack=False)
    for move in pv[:2]:
        if not expected.is_legal(move):
            return None
        expected.push(move)
    color = live.turn
    old_king, king = expected.king(not color), live.king(not color)
    if king is None or old_king is None or king != old_king and chess.square_distance(king, old_king) > 1:
        return None
    origins = {sq: sq for sq in chess.scan_forward(expected.occupied_co[color])
               if live.piece_at(sq) == expected.piece_at(sq)}
    attackers, targets = set(), set()
    for move in pv[2:18]:
        if not expected.is_legal(move):
            break
        if expected.turn == color:
            origin = origins.pop(move.from_square, None)
            if origin is not None:
                origins[move.to_square] = origin
                gives_check = expected.gives_check(move) and (king == old_king or
                              chess.square_distance(king, move.to_square) <= 2)
                capture = expected.is_capture(move) and live.piece_at(move.to_square) == expected.piece_at(move.to_square)
                if gives_check or capture or move.promotion:
                    attackers.add(origin)
                    targets.add(move.to_square)
        else:
            origins.pop(move.to_square, None)
        expected.push(move)
    return ContinuationHint(target_squares=frozenset(targets), attacking_pieces=frozenset(attackers)) if targets else None
