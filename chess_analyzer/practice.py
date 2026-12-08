"""Chess concepts and the calculation needed to understand a sound move."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import chess

if TYPE_CHECKING:
    from .coach import Candidate


PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}
CENTER = chess.SquareSet((chess.D4, chess.E4, chess.D5, chess.E5))


def king_flights(board, color):
    king = board.king(color)
    if king is None:
        return 0
    position = board.copy(stack=False)
    position.turn = color
    if color != board.turn:
        position.ep_square = None
    return sum(chess.BB_SQUARES[move.to_square] for move in position.generate_legal_moves(
        from_mask=chess.BB_SQUARES[king], to_mask=chess.BB_KING_ATTACKS[king]))


class Skill(IntEnum):
    BASIC = 0
    FUNDAMENTALS = 1
    PATTERNS = 2
    CALCULATION = 3
    ADVANCED = 4
    EXPERT = 5


@dataclass(frozen=True, slots=True)
class MoveDemand:
    theme: str
    idea: str
    skill: Skill
    calculation_plies: int = 1
    clear_idea: bool = True


@dataclass(frozen=True, slots=True)
class PracticeLevel:
    skill: Skill
    calculation_plies: int
    clarity_weight: float

    def fits(self, demand: MoveDemand) -> bool:
        return demand.skill <= self.skill and demand.calculation_plies <= self.calculation_plies


# Educational defaults for the existing rating bands. A ply here is a step
# needed to see the point of a move, regardless of the display or search depth.
_LEVELS = (
    (700, PracticeLevel(Skill.BASIC, 2, 3.0)),
    (1000, PracticeLevel(Skill.FUNDAMENTALS, 3, 2.6)),
    (1400, PracticeLevel(Skill.PATTERNS, 5, 1.8)),
    (1800, PracticeLevel(Skill.CALCULATION, 7, 1.1)),
    (2200, PracticeLevel(Skill.ADVANCED, 9, 0.6)),
)
_EXPERT = PracticeLevel(Skill.EXPERT, 13, 0.25)


def practice_level(elo: int) -> PracticeLevel:
    return next((level for ceiling, level in _LEVELS if elo <= ceiling), _EXPERT)


def material(board: chess.Board, color: chess.Color) -> int:
    return sum(value * (len(board.pieces(piece, color)) - len(board.pieces(piece, not color)))
               for piece, value in PIECE_VALUES.items())


def passed_pawn(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    rank, file = chess.square_rank(square), chess.square_file(square)
    return not any(
        abs(chess.square_file(enemy) - file) <= 1
        and (chess.square_rank(enemy) > rank if color else chess.square_rank(enemy) < rank)
        for enemy in board.pieces(chess.PAWN, not color)
    )


def mate_in_two(board: chess.Board, move: chess.Move) -> bool:
    position = board.copy(stack=False)
    position.push(move)
    if position.is_stalemate():
        return False
    for defense in position.legal_moves:
        position.push(defense)
        for finish in position.legal_moves:
            if position.gives_check(finish):
                position.push(finish)
                mate = position.is_checkmate()
                position.pop()
                if mate:
                    break
        else:
            return False
        position.pop()
    return True


def discovered_check(board: chess.Board, move: chess.Move, after: chess.Board) -> bool:
    return not board.is_castling(move) and bool(after.checkers().mask & ~chess.BB_SQUARES[move.to_square])


def _capture_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return PIECE_VALUES[chess.PAWN]
    return PIECE_VALUES.get(board.piece_type_at(move.to_square), 0) if board.is_capture(move) else 0


def _promotion_gain(move: chess.Move) -> int:
    return PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN] if move.promotion else 0


def _exchange_gain(board: chess.Board, square: chess.Square, remaining: int = 4) -> int:
    """Bound the material exposed to legal captures and recaptures on one square."""
    best = 0
    if remaining == 0:
        return best
    for take in board.generate_legal_captures(to_mask=chess.BB_SQUARES[square]):
        gain = _capture_value(board, take) + _promotion_gain(take)
        if gain <= best:
            continue
        board.push(take)
        gain -= _exchange_gain(board, square, remaining - 1)
        board.pop()
        best = max(best, gain)
    return best


def sacrifice_acceptances(board: chess.Board, move: chess.Move, after: chess.Board, *,
                          include_exchange: bool = False, include_partial: bool = False) -> dict[chess.Move, int]:
    """Find real offers on the moved square or on a piece newly exposed by it."""
    immediate_gain = _capture_value(board, move) + _promotion_gain(move)
    targets = after.occupied_co[board.turn] & ~(after.pawns | after.kings)
    acceptances = {}
    for reply in tuple(after.generate_legal_captures(to_mask=targets)):
        square = reply.to_square
        if square != move.to_square and reply.from_square in board.attackers(after.turn, square):
            continue
        piece = after.piece_type_at(square)
        exchange_offer = (include_exchange and piece == chess.ROOK
                          and board.piece_type_at(move.to_square) in (chess.KNIGHT, chess.BISHOP)
                          and board.is_capture(move))
        minimum = 75 if exchange_offer or include_partial else 150
        exposure = PIECE_VALUES[piece] - immediate_gain + _promotion_gain(reply)
        if exposure < minimum:
            continue
        after.push(reply)
        cost = exposure - _exchange_gain(after, square)
        after.pop()
        if cost >= minimum:
            acceptances[reply] = cost
    return acceptances


def _fork_survives_defenses(board: chess.Board, source: chess.Square, targets: int) -> bool:
    for reply in board.legal_moves:
        board.push(reply)
        can_take = any(board.generate_legal_captures(from_mask=chess.BB_SQUARES[source], to_mask=targets))
        board.pop()
        if not can_take:
            return False
    return True


def _visible_plan(board, move, after, captured, exchange):
    color = board.turn
    piece = board.piece_type_at(move.from_square)
    square = move.to_square
    target = chess.square_name(square)

    if board.is_castling(move):
        return MoveDemand("قلعه‌رفتن", "قلعه‌رفتن شاه را ایمن‌تر می‌کند و رخ را وارد بازی می‌کند.", Skill.BASIC)
    if move.promotion:
        return MoveDemand("ترفیع به وزیر", f"پیاده در {target} به وزیر ترفیع می‌گیرد.", Skill.FUNDAMENTALS)
    if board.is_check():
        return MoveDemand("دفاع در برابر کیش", "اول شاه را از کیش خارج کن و پاسخ حریف را بررسی کن.", Skill.BASIC, 2)

    attacks = after.attacks(square) & after.pin(color, square)
    king = after.king(not color)
    heavy = after.pieces(chess.ROOK, not color) | after.pieces(chess.QUEEN, not color)
    targets = attacks & heavy
    takes_piece = captured > PIECE_VALUES[chess.PAWN]
    if not takes_piece and not exchange and targets and king is not None and king in attacks:
        simple = piece in (chess.PAWN, chess.KNIGHT, chess.BISHOP) and _fork_survives_defenses(after, square, int(targets))
        return MoveDemand("چنگال با کیش", "این حرکت هم‌زمان به شاه و مهرهٔ سنگین حریف حمله می‌کند.",
                          Skill.FUNDAMENTALS if simple else Skill.PATTERNS, 3)
    if not takes_piece and not exchange and len(targets) >= 2:
        return MoveDemand("حملهٔ دوگانه", "مهرهٔ جابه‌جاشده به دو مهرهٔ سنگین حریف حمله می‌کند.", Skill.PATTERNS, 3)
    if captured and not any(after.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
        return MoveDemand("گرفتنِ آزاد", f"مهرهٔ حریف در {target} گرفته می‌شود و بازپس‌گیری فوری ندارد.", Skill.BASIC)
    if captured and exchange <= captured and board.move_stack and board.peek().to_square == square:
        return MoveDemand("بازپس‌گیری مهره", f"با بازپس‌گیری در {target}، تعویض ادامه پیدا می‌کند.", Skill.BASIC, 2)
    if captured and exchange <= captured:
        return MoveDemand("تعویض مهره", "حریف امکان بازپس‌گیری دارد و تعویض روی همین خانه قابل محاسبه است.",
                          Skill.FUNDAMENTALS, 2)
    if not exchange and piece != chess.KING and board.attackers(not color, move.from_square):
        opponent = board.copy(stack=False)
        opponent.push(chess.Move.null())
        if _exchange_gain(opponent, move.from_square) >= 100:
            return MoveDemand("نجات مهرهٔ زیر حمله", f"مهره از تهدید گرفتن خارج می‌شود و به {target} می‌رود.",
                              Skill.FUNDAMENTALS, 2)

    opening = board.fullmove_number <= 14 and chess.popcount(board.pawns & board.occupied_co[color]) >= 5
    home_rank = 0 if color else 7
    if opening and piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) == home_rank:
        if attacks & CENTER or chess.square_file(square) in range(2, 6):
            return MoveDemand("گسترش مهره", f"مهرهٔ سبک به {target} می‌رود و زودتر وارد بازی می‌شود.", Skill.BASIC)
    if opening and piece == chess.PAWN and square in CENTER:
        return MoveDemand("اشغال مرکز", f"پیاده در {target} یکی از خانه‌های مرکز را می‌گیرد.", Skill.BASIC)
    if opening and piece == chess.PAWN and not exchange and chess.square_file(square) in (2, 3, 4) and attacks & CENTER:
        return MoveDemand("کنترل مرکز", f"پیاده از {target} یکی از خانه‌های مرکز را کنترل می‌کند.", Skill.BASIC)
    if not exchange and piece in (chess.KNIGHT, chess.BISHOP):
        previous = board.attacks(move.from_square) & board.pin(color, move.from_square)
        if len(attacks & CENTER) > len(previous & CENTER):
            return MoveDemand("فعال‌کردن مهرهٔ سبک", f"مهره از {target} خانه‌های بیشتری از مرکز را کنترل می‌کند.",
                              Skill.FUNDAMENTALS)
    if piece == chess.PAWN and passed_pawn(after, square, color):
        return MoveDemand("پیشروی پیادهٔ رونده", f"پیاده در {target} به ترفیع نزدیک‌تر می‌شود.", Skill.FUNDAMENTALS, 3)
    file = chess.square_file(square)
    if piece == chess.ROOK and file != chess.square_file(move.from_square) and not after.pawns & chess.BB_FILES[file]:
        return MoveDemand("رخ در ستون باز", f"رخ در ستون بازِ {chess.FILE_NAMES[file]} فعال می‌شود.", Skill.FUNDAMENTALS)
    if piece == chess.KING and not (board.queens or board.rooks):
        opposition_pawns = board.pieces(chess.PAWN, not color)
        if opposition_pawns:
            before = min(chess.square_distance(move.from_square, pawn) for pawn in opposition_pawns)
            nearer = min(chess.square_distance(square, pawn) for pawn in opposition_pawns)
            if nearer < before:
                return MoveDemand("فعال‌کردن شاه در آخر بازی", f"شاه از {target} به پیاده‌های حریف نزدیک‌تر می‌شود.",
                                  Skill.FUNDAMENTALS)
    return None


def _continuation(board, after, candidate):
    """Find material effects in the supplied line, using the same window at all levels."""
    mover = board.turn
    baseline = material(board, mover)
    position = after.copy(stack=False)
    balances = [material(position, mover) - baseline]
    forcing = [board.is_capture(candidate.move) or after.is_check()]
    continuation = candidate.pv[1:11] if candidate.pv[:1] == (candidate.move,) else ()
    for reply in continuation:
        if not position.is_legal(reply):
            break
        capture = position.is_capture(reply)
        position.push(reply)
        forcing.append(capture or position.is_check())
        balances.append(material(position, mover) - baseline)
    # Require a reply after the first gain before treating it as durable.
    payoff = next((index + 1 for index in range(0, len(balances) - 1, 2)
                   if min(balances[index:]) >= 150), 0)
    return payoff, forcing


def move_demand(board: chess.Board, candidate: Candidate, *, sacrifice: int = 0) -> MoveDemand:
    move = candidate.move
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return MoveDemand("مات در یک", "این حرکت روی خود صفحه مات می‌کند.", Skill.BASIC)
    if board.legal_moves.count() == 1:
        return MoveDemand("پاسخ اجباری", "این تنها پاسخ قانونی است.", Skill.BASIC)
    if move.promotion and move.promotion != chess.QUEEN:
        return MoveDemand("ترفیع به مهره‌ای غیر از وزیر", "کارکرد مهرهٔ ترفیع‌یافته را در ادامهٔ خط بررسی کن.",
                          Skill.ADVANCED, 3)

    captured = _capture_value(board, move)
    exchange = _exchange_gain(after, move.to_square)
    commitment = max(sacrifice, exchange - captured - _promotion_gain(move))
    payoff, forcing = _continuation(board, after, candidate)
    mate = candidate.score.pov(board.turn).mate()
    replies = after.legal_moves.count() if after.is_check() else 0
    if commitment >= 150:
        steps = max(3, min(13, 2 * mate - 1)) if mate and mate > 0 else max(5, payoff or 7)
        skill = Skill.CALCULATION if replies == 1 and steps <= 5 else Skill.ADVANCED
        if steps > 9:
            skill = Skill.EXPERT
        return MoveDemand("قربانی یا تعهد مادی",
                          "برای انتخاب این خط باید جبرانِ مادهٔ واگذارشده را پس از پاسخ حریف حساب کرد.",
                          skill, steps)
    if commitment >= 100:
        return MoveDemand("واگذاری پیاده", "اگر حریف پیاده را بگیرد، جبران این حرکت در ادامه روشن می‌شود.",
                          Skill.PATTERNS, max(3, payoff))
    if mate == 2 and mate_in_two(board, move):
        return MoveDemand("مات در دو", "پس از هر پاسخ قانونی حریف، ماتِ یک‌حرکتی پیدا می‌شود.",
                          Skill.FUNDAMENTALS if replies == 1 else Skill.PATTERNS, 3)

    plan = _visible_plan(board, move, after, captured, exchange)
    if mate and mate > 2 and (plan is None or (replies and plan.calculation_plies > 1)):
        return MoveDemand("شبکهٔ مات", "مات به چند پاسخ و ادامهٔ دقیق وابسته است.",
                          Skill.CALCULATION if mate <= 4 else Skill.ADVANCED if mate <= 5 else Skill.EXPERT,
                          min(13, 2 * mate - 1))
    if payoff >= 5 and (plan is None or sum(forcing[:payoff]) >= 3):
        return MoveDemand("تاکتیک چندمرحله‌ای", "سود مادی از چند کیش یا تعویض در ادامه به دست می‌آید.",
                          Skill.CALCULATION if payoff <= 7 else Skill.ADVANCED, payoff)
    if plan:
        return plan
    if discovered_check(board, move, after):
        return MoveDemand("کیش کشفی", "مهره با کناررفتن، مسیر کیش مهرهٔ دیگری را باز می‌کند.",
                          Skill.PATTERNS, 3)
    return MoveDemand("درک طرح موقعیت", "برای درک ایده، فعالیت مهره‌ها و پاسخ حریف را در ادامه بررسی کن.",
                      Skill.PATTERNS, 3, clear_idea=False)
