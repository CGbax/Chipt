"""Offline opening lessons and observable chess motifs for practice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import chess

from .practice import PIECE_VALUES, discovered_check, passed_pawn, sacrifice_acceptances
from .white_repertoire import LINES as WHITE_LINES, REPERTOIRES as WHITE_REPERTOIRES, SIGNATURES

if TYPE_CHECKING:
    from .coach import Candidate, EloBand, MoveReview
    from .practice import MoveDemand


FREE_OPENING = "آزاد"
SCANDINAVIAN = "دفاع اسکاندیناوی"
SWEDISH = "تاراش · شاخهٔ سوئدی"
OPENING_CHOICES = (FREE_OPENING, SCANDINAVIAN, SWEDISH)
WHITE_OPENING_CHOICES = (FREE_OPENING, *WHITE_REPERTOIRES)
CREATIVE_STYLE = "خلاقانه"
STYLE_CHOICES = ("متوازن", CREATIVE_STYLE)


@dataclass(frozen=True, slots=True)
class OpeningLesson:
    name: str
    move: chess.Move
    reason: str
    distinctive: bool = False


@dataclass(frozen=True, slots=True)
class CreativeIdea:
    priority: int
    theme: str
    reason: str


# Move orders follow the Lichess opening catalogue. Each note describes the
# lesson on the current board, independent of the engine's ranking.
_REPERTOIRE = (
    ("سیسیلی · نایدورف", (
        ("e4", ""),
        ("c5", "با پیادهٔ ستون c به خانهٔ d4 فشار بیاور و به بازی نامتقارن وارد شو."),
        ("Nf3", "اسب را گسترش بده تا از پیشروی پیاده به d4 پشتیبانی کند."),
        ("d6", "خانهٔ e5 را کنترل کن و برای گسترش اسب و فیل آماده شو."),
        ("d4", "مرکز را به چالش بکش. این حرکت به سیسیلی باز می‌رسد."),
        ("cxd4", "پیادهٔ مرکزی سفید را بگیر. در ادامه استفاده از ستون نیمه‌باز c را تمرین کن."),
        ("Nxd4", "با بازپس‌گیری، اسب را در مرکز قرار بده."),
        ("Nf6", "اسب را با حمله به پیادهٔ e4 گسترش بده."),
        ("Nc3", "با رشد اسب دوم از e4 دفاع کن."),
        ("a6", "با کنترل b5 شاخهٔ نایدورف را آغاز کن."),
    )),
    (SCANDINAVIAN, (
        ("e4", ""),
        ("d5", "مرکز سفید را بلافاصله به چالش بکش."),
        ("exd5", "با گرفتن پیاده در d5 به خط اصلی دفاع اسکاندیناوی وارد شو."),
        ("Qxd5", "پیاده را پس بگیر و برای جابه‌جایی وزیر در پاسخ به Nc3 آماده باش."),
        ("Nc3", "با حمله به وزیر، اسب را با کسب تمپو گسترش بده."),
        ("Qa5", "وزیر را از حملهٔ اسب خارج کن. سپس گسترش و ایمنی شاه را در اولویت بگذار."),
        ("d4", "با پیادهٔ ستون d در مرکز فضا بگیر."),
        ("Nf6", "اسب را گسترش بده و روی e4 فشار بگذار."),
    )),
    (SWEDISH, (
        ("d4", ""),
        ("d5", "مرکز را اشغال کن. اگر سفید c4 بازی کرد، می‌توانی وارد گامبی وزیرِ ردشده شوی."),
        ("c4", "پیادهٔ d5 را به چالش بکش. این حرکت به گامبی وزیر وارد می‌شود."),
        ("e6", "از d5 دفاع کن و برای ضربهٔ c5 آماده شو."),
        ("Nc3", "اسب را به خانه‌ای گسترش بده که از e4 پشتیبانی کند و به d5 فشار بیاورد."),
        ("c5", "دفاع تاراش با ضدحمله به مرکز سفید آغاز می‌شود."),
        ("cxd5", "ساختار پیاده‌های مرکزی را با تعویض روی d5 تغییر بده."),
        ("exd5", "مرکز را با پیاده بازپس بگیر و گسترش سریع مهره‌ها را دنبال کن."),
        ("Nf3", "اسب را گسترش بده و برای فیلِ g2 آماده شو."),
        ("Nc6", "اسب را با فشار به d4 گسترش بده."),
        ("g3", "برای گذاشتن فیل در قطر بزرگ و فشار به d5 آماده شو."),
        ("c4", "شاخهٔ سوئدی اینجا شروع می‌شود. فضای جناح وزیر را بگیر و پاسخ مرکزی e4 را حساب کن."),
        ("Bg2", "فیل را به قطر بزرگ بیاور و به مرکز فشار وارد کن."),
        ("Bb4", "اسب c3 را به شاه میخکوب کن تا فشار سفید روی مرکز کمتر شود."),
        ("O-O", "با قلعه شاه را ایمن کن."),
        ("Nge7", "اسب جناح شاه را گسترش بده و راه قلعه را باز کن."),
    )),
)

# Branches are keyed by the full position, so equivalent move orders share them.
_OPENING_BRANCHES = (
    (SCANDINAVIAN, "e4 d5 e5", "c5", "قبل از اینکه سفید زنجیرهٔ پیاده‌اش را با d4 کامل کند، به آن خانه فشار بیاور."),
    (SCANDINAVIAN, "e4 d5 Nc3", "d4", "با پیشروی پیاده به اسب حمله کن و در مرکز فضا بگیر."),
    (SCANDINAVIAN, "e4 d5 Nf3", "dxe4", "گامبی تنیسون را بپذیر و حملهٔ احتمالی اسب از g5 به e4 و f7 را در نظر بگیر."),
    (SCANDINAVIAN, "e4 d5 Nf3 dxe4 Ng5", "Nf6", "با گسترش اسب از پیادهٔ e4 دفاع کن."),
    (SCANDINAVIAN, "e4 d5 exd5", "Nf6", "شاخهٔ مدرن. ابتدا اسب را گسترش بده و برای پس‌گرفتن d5 آماده شو."),
    (SCANDINAVIAN, "e4 d5 exd5 Nf6 d4", "Nxd5", "با اسب پیادهٔ d5 را پس بگیر و وزیر را در خانهٔ شروع نگه دار."),
    (SCANDINAVIAN, "e4 d5 exd5 Qxd5 Nc3", "Qd8", "شاخهٔ والنسیایی. وزیر را به d8 برگردان و گسترش را ادامه بده."),
    (SCANDINAVIAN, "e4 d5 exd5 Qxd5 Nc3", "Qd6", "شاخهٔ گوبینسکی–ملتس. وزیر را از حملهٔ اسب خارج کن و برای …c6 آماده شو."),
    (SCANDINAVIAN, "e4 d5 exd5 Qxd5 Nc3 Qd8 Nf3", "Nf6", "اسب را گسترش بده و خانهٔ e4 را کنترل کن."),
    (SCANDINAVIAN, "e4 d5 exd5 Qxd5 Nc3 Qd6 d4", "Nf6", "اسب را گسترش بده تا سیاه از مرکز و جناح شاه بازی بگیرد."),
    (SWEDISH, "d4 d5 c4 e6 Nf3", "c5", "با ضربهٔ c5 وارد دفاع تاراش شو. مسیر سوئدی به ادامهٔ سفید وابسته است."),
    (SWEDISH, "d4 d5 c4 e6 Nf3 c5 cxd5", "exd5", "با پیادهٔ e مرکز را بازپس بگیر تا جابه‌جایی ترتیب حرکت‌ها مسیر تاراش را قطع نکند."),
    (SWEDISH, "d4 d5 c4 e6 Nc3 c5 cxd5 exd5 Nf3 Nc6 g3 c4 e4", "dxe4", "ضربهٔ مرکزی سفید را بپذیر و تهدیدهای اسب در g5 را بررسی کن."),
    (SWEDISH, "d4 d5 c4 e6 Nc3 c5 cxd5 exd5 Nf3 Nc6 g3 c4 e4 dxe4 Ng5",
     "Qxd4", "از مرکز پیاده بگیر. در برابر Bf4 امکان گسترش اسب با Nf6 را بررسی کن."),
    (SWEDISH, "d4 d5 c4 e6 Nc3 c5 cxd5 exd5 Nf3 Nc6 g3 c4 Bg2 Bb4 O-O Nge7 e4",
     "O-O", "پیش از باز شدن مرکز، شاه را ایمن کن."),
    (SWEDISH, "d4 d5 c4 e6 Nc3 c5 cxd5 exd5 Nf3 Nc6 g3 c4 Bg2 Bb4 O-O Nge7 e4",
     "dxe4", "ساختار مرکز را با تعویض تغییر بده. سپس پس از Nxe4 مسیر قلعه باز است."),
)


def _position_key(board: chess.Board) -> str:
    return board.epd()


def _make_opening_index() -> dict[str, tuple[OpeningLesson, ...]]:
    index: dict[str, list[OpeningLesson]] = {}
    for name, line in _REPERTOIRE:
        board = chess.Board()
        for san, reason in line:
            move = board.parse_san(san)
            if reason:
                index.setdefault(_position_key(board), []).append(OpeningLesson(name, move, reason))
            board.push(move)
    for name, sequence, san, reason in (*_OPENING_BRANCHES, *WHITE_LINES):
        board = chess.Board()
        for token in sequence.split():
            board.push_san(token)
        move = board.parse_san(san)
        index.setdefault(_position_key(board), []).append(OpeningLesson(name, move, reason, (name, san) in SIGNATURES))
    return {position: tuple(lessons) for position, lessons in index.items()}


_OPENING_INDEX = _make_opening_index()


def opening_lessons(board: chess.Board, opening: str = FREE_OPENING) -> tuple[OpeningLesson, ...]:
    """Return explicitly curated repertoire moves for this exact position."""
    if board.chess960:
        return ()
    lessons = _OPENING_INDEX.get(_position_key(board), ())
    if not lessons or board.is_game_over():
        return ()
    if opening == FREE_OPENING:
        return lessons
    choices = WHITE_OPENING_CHOICES if board.turn == chess.WHITE else OPENING_CHOICES
    return tuple(lesson for lesson in lessons if lesson.name == opening) if opening in choices else ()


def quiet_tactical_idea(board: chess.Board, move: chess.Move, after: chess.Board) -> CreativeIdea | None:
    """Find a new double attack, pin or discovered attack attributable to the move."""
    if board.is_capture(move) or after.is_check():
        return None
    mover = board.turn
    enemy = not mover
    targets = board.occupied_co[enemy] & ~(board.pawns | board.kings)
    if not targets:
        return None
    attacks = after.attacks(move.to_square) & after.pin(mover, move.to_square) & targets
    new_targets = attacks & ~board.attacks(move.from_square)
    moved_value = PIECE_VALUES.get(board.piece_type_at(move.from_square), 0)
    pressured = [square for square in attacks if (PIECE_VALUES[after.piece_type_at(square)] > moved_value
                                                   or not after.attackers(enemy, square))]
    if len(pressured) >= 2 and any(square in new_targets for square in pressured):
        squares = " و ".join(chess.square_name(square) for square in pressured[:2])
        return CreativeIdea(3, "حملهٔ دوگانهٔ بی‌کیش", f"با این حرکت هم‌زمان به مهره‌های روی {squares} فشار وارد می‌شود.")
    pinned = next((square for square in new_targets
                   if after.is_pinned(enemy, square) and not board.is_pinned(enemy, square)), None)
    if pinned is not None:
        square = chess.square_name(pinned)
        return CreativeIdea(2, "میخکوب تازه", f"مهرهٔ حریف در {square} به شاه میخکوب می‌شود و آزادی حرکتش محدود است.")
    for target in after.pieces(chess.QUEEN, enemy) | after.pieces(chess.ROOK, enemy):
        revealed = (after.attackers(mover, target) - board.attackers(mover, target)) & (after.bishops | after.rooks | after.queens)
        for attacker in revealed - chess.SquareSet((move.to_square,)):
            if after.is_pinned(mover, attacker) and target not in after.pin(mover, attacker):
                continue
            if PIECE_VALUES[after.piece_type_at(attacker)] < PIECE_VALUES[after.piece_type_at(target)] or not after.attackers(enemy, target):
                square = chess.square_name(target)
                return CreativeIdea(3, "حملهٔ کشفی", f"با خالی‌شدن مسیر، مهرهٔ دیگری از {chess.square_name(attacker)} به {square} حمله می‌کند.")
    return None


def _gives_mate(board: chess.Board, move: chess.Move) -> bool:
    if not board.gives_check(move):
        return False
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate


def _quiet_mate_threat(board: chess.Board, move: chess.Move, after: chess.Board) -> CreativeIdea | None:
    king = after.king(after.turn)
    if (king is None or board.is_capture(move) or after.is_check()
            or not after.attacks(move.to_square).mask & chess.BB_KING_ATTACKS[king]
            or not any(after.legal_moves)):
        return None
    threat_board = after.copy(stack=False)
    threat_board.push(chess.Move.null())
    for threat in threat_board.legal_moves:
        if _gives_mate(threat_board, threat) and not (board.is_legal(threat) and _gives_mate(board, threat)):
            san = threat_board.san(threat)
            return CreativeIdea(4, "تهدید ماتِ بی‌کیش", f"این حرکت تهدید تازه‌ای می‌سازد. اگر حریف دفاع نکند، {san} مات است.")
    return None


def _positional_idea(board: chess.Board, move: chess.Move, after: chess.Board) -> CreativeIdea | None:
    if board.fullmove_number < 9 or board.is_capture(move) or after.is_check():
        return None
    mover, square = board.turn, move.to_square
    rank, file = chess.square_rank(square), chess.square_file(square)
    own_rank = rank if mover else 7 - rank
    enemy_pawns = after.pieces(chess.PAWN, not mover)
    piece = after.piece_type_at(square)
    if piece == chess.PAWN and 3 <= own_rank <= 5:
        targets = after.attacks(square) & enemy_pawns
        for target in targets:
            connected = after.attackers(not mover, target) & enemy_pawns
            if connected:
                return CreativeIdea(1, "شکستن زنجیرهٔ پیاده‌ها",
                                    f"پیاده از {chess.square_name(square)} به زنجیرهٔ حریف در {chess.square_name(target)} فشار می‌آورد.")
    if (piece == chess.KNIGHT and 3 <= own_rank <= 5 and 2 <= file <= 5
            and after.attackers(mover, square) & after.pieces(chess.PAWN, mover)):
        can_chase = any(abs(chess.square_file(pawn) - file) == 1
                        and (chess.square_rank(pawn) > rank if mover else chess.square_rank(pawn) < rank)
                        for pawn in enemy_pawns)
        if not can_chase:
            return CreativeIdea(1, "پایگاه اسب", f"اسب در {chess.square_name(square)} از پیادهٔ خودی پشتیبانی می‌گیرد و پیادهٔ حریف نمی‌تواند آن را براند.")
    return None


def board_tactical_idea(board: chess.Board, move: chess.Move, after: chess.Board) -> CreativeIdea | None:
    """Nominate a move from its board geometry before asking for an engine score."""
    if move.promotion and move.promotion != chess.QUEEN:
        queen = board.copy(stack=False)
        queen.push(chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN))
        if after.is_check() and not queen.is_check():
            return CreativeIdea(4, "ترفیع با هدف تاکتیکی", "مهرهٔ انتخاب‌شده کیش می‌دهد و ترفیع به وزیر این کیش را ندارد.")
        if queen.is_stalemate() and not after.is_stalemate():
            return CreativeIdea(4, "ترفیع برای جلوگیری از پات", "ترفیع به وزیر فوراً پات می‌شود. این انتخاب بازی را ادامه می‌دهد.")
    if discovered_check(board, move, after):
        return CreativeIdea(3, "کیش کشفی", "مهره با کناررفتن، مسیر کیش مهرهٔ دیگری را باز می‌کند.")
    return (quiet_tactical_idea(board, move, after) or _quiet_mate_threat(board, move, after)
            or _positional_idea(board, move, after))


def guarded_targets(board: chess.Board, move: chess.Move) -> chess.SquareSet:
    if not board.is_capture(move) or board.is_en_passant(move):
        return chess.SquareSet()
    return board.attacks(move.to_square) & board.occupied_co[not board.turn] & (board.queens | board.rooks)


def creative_idea(board: chess.Board, review: MoveReview, demand: MoveDemand | None) -> CreativeIdea | None:
    """Explain a verified line by what its first move accomplishes."""
    if review.chain:
        return CreativeIdea(7 if review.chain.forced_mate_in else 6, review.chain.theme, review.chain.explanation)
    if review.label == "Brilliant":
        return CreativeIdea(5, review.sacrifice.theme if review.sacrifice else "قربانی تأییدشده", review.reason)
    if review.label == "Great":
        return CreativeIdea(4, "حرکت تعیین‌کننده", review.reason)
    move = review.move
    if review.label == "Forced":
        return None
    after = board.copy(stack=False)
    after.push(move)
    geometric = board_tactical_idea(board, move, after)
    if review.score.pov(board.turn).mate() == 1:
        return geometric if move.promotion and move.promotion != chess.QUEEN else None
    if geometric:
        return geometric
    if demand and demand.theme == "قربانی یا تعهد مادی" and len(review.pv) >= 2:
        reply = review.pv[1]
        if reply in sacrifice_acceptances(board, move, after):
            return CreativeIdea(4, "ایدهٔ قربانی", f"در خط بررسی‌شده، حریف با {after.san(reply)} مهره را می‌گیرد و ادامه جبران دارد.")
    if len(review.pv) >= 3:
        reply, payoff = review.pv[1:3]
        victims = guarded_targets(board, move)
        if payoff.to_square in victims and reply.from_square != payoff.to_square and after.is_legal(reply):
            after.push(reply)
            if after.is_legal(payoff) and after.is_capture(payoff):
                return CreativeIdea(4, "حذف مدافع", f"گرفتن مدافع، راهِ {after.san(payoff)} را در ادامهٔ بررسی‌شده باز می‌کند.")
    if demand:
        if demand.theme in ("چنگال با کیش", "حملهٔ دوگانه", "مات در دو"):
            return CreativeIdea(3, demand.theme, demand.idea)
        # A later tactic alone does not prove the first, unrelated move was creative.
        if board.gives_check(move) and demand.theme in ("تاکتیک چندمرحله‌ای", "شبکهٔ مات"):
            return CreativeIdea(3, demand.theme, demand.idea)
    return None


def practice_themes(board: chess.Board, candidate: Candidate) -> tuple[str, ...]:
    """Describe visible training motifs without changing grades or choices."""
    move = candidate.move
    if not board.is_legal(move):
        return ()
    color = board.turn
    piece = board.piece_type_at(move.from_square)
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return ("مات در یک حرکت",)

    themes = []
    if board.is_castling(move):
        themes.append("ایمنی شاه و فعال‌کردن رخ")
    if board.fullmove_number <= 12:
        origin_rank = 0 if color else 7
        origin_file = chess.square_file(move.from_square)
        if chess.square_rank(move.from_square) == origin_rank and (
            (piece == chess.KNIGHT and origin_file in (1, 6))
            or (piece == chess.BISHOP and origin_file in (2, 5))
        ):
            themes.append("گسترش مهرهٔ سبک")
        if piece == chess.PAWN and move.to_square in (chess.D4, chess.E4, chess.D5, chess.E5):
            themes.append("حضور پیاده در مرکز")

    if move.promotion:
        themes.append("ترفیع پیاده")
    elif piece == chess.PAWN and passed_pawn(after, move.to_square, color):
        themes.append("پیشروی پیادهٔ آزاد")

    if piece == chess.KNIGHT and after.is_check():
        attacked = after.attacks(move.to_square)
        king = after.king(not color)
        heavy_pieces = after.pieces(chess.QUEEN, not color) | after.pieces(chess.ROOK, not color)
        if king is not None and king in attacked and attacked & heavy_pieces:
            themes.append("چنگال اسب به شاه و مهرهٔ سنگین")
    if after.is_check() and after.legal_moves.count() <= 2:
        themes.append("کیش با پاسخ‌های محدود")
    return tuple(themes)


def practice_explanation(
    move: MoveReview, band: EloBand, line: tuple[str, ...], themes: tuple[str, ...], idea: str = ""
) -> str:
    """Explain the chess idea used for the choice and point out the first reply."""
    if move.label == "Unconfirmed":
        return move.reason
    reason = move.reason if move.label in ("Great", "Brilliant") else (move.practical_reason or idea or move.reason)
    if move.label in {"Best", "Good", "Forced"} and not (move.practical_reason or idea) and themes:
        reason = f"ایدهٔ این حرکت {themes[0]} است. {reason}"
    if band.practice_plies <= 3 and len(line) >= 2:
        return f"{reason} یکی از پاسخ‌های حریف {line[1]} است."
    if len(line) >= 3:
        return f"{reason} بعد از {line[1]}، ادامهٔ {line[2]} را بررسی کن."
    return reason
