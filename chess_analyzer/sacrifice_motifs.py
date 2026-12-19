"""Geometric sacrifice archetype detector for Initiative & Sacrifice planning."""

from dataclasses import dataclass

import chess

from .practice import king_flights


@dataclass(frozen=True, slots=True)
class SacrificeMotif:
    code: str
    title: str
    reason: str
    score: int


def _wing_files(king_sq: chess.Square) -> int:
    kf = chess.square_file(king_sq)
    mask = 0
    for f in range(max(0, kf - 1), min(7, kf + 1) + 1):
        mask |= chess.BB_FILES[f]
    return mask


def detect_sacrifice_motif(
    board: chess.Board,
    move: chess.Move,
    after: chess.Board,
    offers: dict[chess.Move, int] | None = None,
) -> SacrificeMotif | None:
    """Identify a classic sacrificial attacking archetype on `move`, or None."""
    mover = board.turn
    enemy = not mover
    ek = after.king(enemy)
    if ek is None:
        return None
    piece = board.piece_type_at(move.from_square)
    if piece is None or piece == chess.KING:
        return None

    offers = offers or {}
    to_sq = move.to_square
    to_mask = chess.BB_SQUARES[to_sq]
    captured = board.piece_type_at(to_sq) if board.is_capture(move) and not board.is_en_passant(move) else None
    gives_check = after.is_check()
    best_offer = max(offers.values(), default=0)
    is_direct_offer = any(cap.to_square == to_sq for cap in offers)

    gg_sq = chess.H7 if mover == chess.WHITE else chess.H2
    gg_king = chess.G8 if mover == chess.WHITE else chess.G1
    knight_jump = chess.G5 if mover == chess.WHITE else chess.G4
    if (piece == chess.BISHOP and to_sq == gg_sq and captured == chess.PAWN
            and ek == gg_king and is_direct_offer):
        has_knight = any(knight_jump in after.attacks(n) for n in after.pieces(chess.KNIGHT, mover))
        has_queen = bool(after.pieces(chess.QUEEN, mover))
        if has_knight or has_queen:
            return SacrificeMotif(
                "greek_gift", "الگوی هدیهٔ یونانی",
                "قربانی کلاسیک فیل در خانهٔ پیادهٔ گوشه برای بیرون‌کشیدن شاه و یورش اسب و وزیر.", 4,
            )

    f_target = chess.F7 if mover == chess.WHITE else chess.F2
    if to_sq == f_target and piece in (chess.BISHOP, chess.KNIGHT, chess.ROOK) and best_offer >= 120:
        if gives_check or chess.square_distance(ek, f_target) <= 2:
            return SacrificeMotif(
                "f7_strike", "ضربهٔ قربانی به نقطهٔ f",
                "قربانی کلاسیک روی نقطهٔ حساس f7/f2 برای برهم‌زدن ایمنی شاه و گشودن خطوط حمله.", 3,
            )

    enemy_back = 7 if mover == chess.WHITE else 0
    if (gives_check and chess.square_rank(to_sq) == enemy_back and chess.square_rank(ek) == enemy_back
            and piece in (chess.QUEEN, chess.ROOK) and is_direct_offer and after.legal_moves.count() <= 3):
        return SacrificeMotif(
            "back_rank_sac", "قربانی عرض آخر و انحراف",
            "قربانی سوار سنگین در عرض آخر برای منحرف‌کردن مدافعان یا کشاندن شاه به شبکهٔ مات.", 4,
        )

    if piece == chess.ROOK and captured in (chess.KNIGHT, chess.BISHOP) and is_direct_offer:
        near_king = chess.square_distance(to_sq, ek) <= 3
        center_or_wing = bool(to_mask & (chess.BB_FILE_C | chess.BB_FILE_F | _wing_files(ek)))
        if near_king or center_or_wing:
            return SacrificeMotif(
                "exchange_sac", "قربانی کیفیت پویا",
                "قربانی کیفیت برای حذف مدافع کلیدی، تخریب ساختار پیاده‌ای و به دست گرفتن ابتکار.", 3,
            )

    wing = _wing_files(ek)
    if (captured == chess.PAWN and (to_mask & wing) and chess.square_distance(to_sq, ek) <= 2
            and piece in (chess.BISHOP, chess.KNIGHT, chess.ROOK, chess.QUEEN) and best_offer >= 135):
        if (after.occupied_co[mover] & (after.queens | after.rooks)).bit_count() >= 1:
            return SacrificeMotif(
                "shield_breaker", "قربانی شکستن سپر شاه",
                "قربانی سوار برای فروپاشی سپر پیاده‌ای شاه حریف و بازکردن ستون‌ها و قطرهای حمله.", 3,
            )

    if best_offer >= 120 and piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        king_zone = chess.BB_KING_ATTACKS[ek] | chess.BB_SQUARES[ek]
        sliders = after.occupied_co[mover] & (after.bishops | after.rooks | after.queens) & ~to_mask
        uncovered = any(
            (after.attacks_mask(sq) & ~board.attacks_mask(sq)) & king_zone
            for sq in chess.scan_forward(sliders)
        )
        flights_cut = king_flights(after, enemy).bit_count() < king_flights(board, enemy).bit_count()
        e_target = chess.E6 if mover == chess.WHITE else chess.E3
        central_breach = to_sq == e_target and captured == chess.PAWN and is_direct_offer and chess.square_distance(to_sq, ek) <= 2
        if uncovered or central_breach or (gives_check and after.legal_moves.count() <= 2) or (flights_cut and chess.square_distance(to_sq, ek) <= 2):
            return SacrificeMotif(
                "clearance_decoy", "قربانی گشودن مسیر و انحراف",
                "قربانی تاکتیکی برای شکستن سپر مرکزی یا خالی‌کردن مسیر سوارهای تهاجمی علیه شاه.", 3 if (uncovered or central_breach) else 2,
            )

    if piece == chess.PAWN and not board.is_capture(move):
        own_rank = chess.square_rank(to_sq) if mover == chess.WHITE else 7 - chess.square_rank(to_sq)
        if own_rank >= 4 and (to_mask & (wing | chess.BB_FILE_D | chess.BB_FILE_E)):
            if bool(after.attackers_mask(enemy, to_sq) & after.pawns) and chess.square_distance(to_sq, ek) <= 3:
                sliders = after.occupied_co[mover] & (after.bishops | after.rooks | after.queens)
                if any((after.attacks_mask(sq) & ~board.attacks_mask(sq)) & (chess.BB_KING_ATTACKS[ek] | wing)
                       for sq in chess.scan_forward(sliders)):
                    return SacrificeMotif(
                        "pawn_break_sac", "قربانی اهرم پیاده‌ای",
                        "واگذاری پیاده برای گشودن خطوط حمله به سوی شاه حریف و کسب تمپو.", 2,
                    )
    return None
