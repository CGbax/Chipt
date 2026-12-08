"""Nominate offline practice moves from observable features of the board."""

from dataclasses import dataclass

import chess

from .practice import PIECE_VALUES, mate_in_two, passed_pawn


_CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
_PIECE_NAMES = {
    chess.PAWN: "پیاده", chess.KNIGHT: "اسب", chess.BISHOP: "فیل",
    chess.ROOK: "رخ", chess.QUEEN: "وزیر", chess.KING: "شاه",
}


@dataclass(frozen=True, slots=True)
class LessonMove:
    move: chess.Move
    name: str
    reason: str
    complexity: int


def _inspect(board: chess.Board, move: chess.Move) -> tuple[int, LessonMove] | None:
    mover = board.turn
    piece = board.piece_type_at(move.from_square)
    captured = None
    if board.is_capture(move):
        captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    destination = chess.square_name(move.to_square)
    after = board.copy(stack=False)
    after.push(move)
    current_piece = move.promotion or piece
    gives_check = after.is_check()
    defenses = after.legal_moves.count() if gives_check else 0

    def lesson(priority: int, name: str, reason: str, complexity: int = 1) -> tuple[int, LessonMove]:
        return priority, LessonMove(move, name, reason, complexity)

    if gives_check:
        if defenses == 0:
            return lesson(100, "مات", f"با حرکت به {destination}، شاه حریف در کیش است و پاسخ قانونی ندارد.")
        if defenses <= 2 and mate_in_two(board, move):
            return lesson(94, "مات در دو", "بعد از این کیش، برای هر پاسخ قانونی یک ماتِ یک‌حرکتی وجود دارد.", 3)

    can_be_taken = any(after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))
    if can_be_taken and PIECE_VALUES.get(captured, 0) < PIECE_VALUES.get(current_piece, 0):
        return None
    if move.promotion:
        return lesson(78, "ترفیع پیاده", f"پیاده روی {destination} به {_PIECE_NAMES[move.promotion]} تبدیل می‌شود.", 2)

    attacks = after.attacks(move.to_square) & after.pin(mover, move.to_square)
    if not can_be_taken and current_piece in (chess.PAWN, chess.KNIGHT, chess.BISHOP):
        heavy = after.pieces(chess.ROOK, not mover) | after.pieces(chess.QUEEN, not mover)
        targets = attacks & heavy
        if targets and (len(targets) >= 2 or after.king(not mover) in attacks):
            locations = " و ".join(chess.square_name(square) for square in targets)
            if after.king(not mover) in attacks:
                return lesson(88, "چنگال با کیش", f"با کیش، مهره هم‌زمان به مهرهٔ سنگین در {locations} حمله می‌کند.", 2)
            return lesson(81, "حملهٔ دوگانه", f"از {destination} هم‌زمان به مهره‌های سنگین در {locations} حمله می‌کند.", 2)

    if captured is not None and not can_be_taken and captured != chess.PAWN:
        return lesson(70, "گرفتن مهره", f"{_PIECE_NAMES[captured]} روی {destination} گرفته می‌شود و بازپس‌گیری فوری وجود ندارد.")
    if board.is_castling(move):
        return lesson(68, "قلعه‌رفتن", f"شاه به {destination} می‌رود و رخ به سمت مرکز می‌آید.")
    if gives_check and defenses <= 2 and not can_be_taken:
        return lesson(62, "کیشِ محدودکننده", f"بعد از این کیش، حریف فقط {defenses} پاسخ قانونی دارد.", 2)

    file = chess.square_file(move.to_square)
    if (piece == chess.PAWN and board.fullmove_number > 8 and not can_be_taken
            and passed_pawn(after, move.to_square, mover)):
        return lesson(56, "پیادهٔ رونده", f"پیادهٔ آزاد تا {destination} پیش می‌رود و به ترفیع نزدیک‌تر می‌شود.", 2)

    if board.fullmove_number <= 14:
        back_rank = 0 if mover else 7
        central_attacks = attacks & _CENTER
        if piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) == back_rank and central_attacks:
            targets = " و ".join(chess.square_name(square) for square in central_attacks)
            return lesson(54, "گسترش مهره", f"{_PIECE_NAMES[piece]} به {destination} می‌رود و {targets} را در مرکز کنترل می‌کند.")
        if piece == chess.PAWN and chess.BB_SQUARES[move.to_square] & _CENTER:
            return lesson(52, "گرفتنِ مرکز", f"پیاده روی {destination} یکی از خانه‌های مرکز را اشغال می‌کند.")
        if piece == chess.PAWN and file in (2, 3, 4) and central_attacks:
            targets = " و ".join(chess.square_name(square) for square in central_attacks)
            return lesson(40, "فشار به مرکز", f"پیاده از {destination} خانهٔ {targets} در مرکز را کنترل می‌کند.")

    if piece == chess.ROOK and file != chess.square_file(move.from_square):
        pawns = after.pieces(chess.PAWN, chess.WHITE) | after.pieces(chess.PAWN, chess.BLACK)
        if not pawns & chess.BB_FILES[file]:
            return lesson(48, "رخ در ستون باز", f"رخ به {destination}، روی ستون باز {chess.FILE_NAMES[file]}، می‌رود.")
    if captured == chess.PAWN and not can_be_taken:
        return lesson(34, "گرفتن پیاده", f"یک پیاده گرفته می‌شود و مهره روی {destination} فوراً قابل گرفتن نیست.")
    return None


def inspect_lessons(board: chess.Board) -> tuple[LessonMove, ...]:
    """Evaluate each legal move for board-level teaching patterns once."""
    if board.outcome():
        return ()
    findings = (_inspect(board, move) for move in board.legal_moves)
    ordered = sorted((item for item in findings if item is not None),
                     key=lambda item: (-item[0], item[1].move.uci()))
    return tuple(candidate for _, candidate in ordered)


def lesson_moves(
    board: chess.Board, excluded: set[chess.Move], limit: int = 3, *, include_basic: bool = False,
    catalogue: tuple[LessonMove, ...] | None = None,
) -> tuple[LessonMove, ...]:
    """Return a small, diverse list for later engine verification."""
    limit = min(4, limit)
    if limit <= 0:
        return ()
    if catalogue is None:
        catalogue = inspect_lessons(board)
    candidates = [candidate for candidate in catalogue if candidate.move not in excluded]
    preferred = {}
    for candidate in candidates:
        preferred.setdefault(candidate.name, candidate)
    ordered = list(preferred.values())
    if len(ordered) < limit:
        ordered.extend(candidate for candidate in candidates if candidate != preferred[candidate.name])
    if include_basic and not any(candidate.complexity == 1 for candidate in ordered[:limit]):
        basic = next((candidate for candidate in ordered[limit:] if candidate.complexity == 1), None)
        if basic:
            ordered[limit - 1] = basic
    return tuple(ordered[:limit])
