"""Identify a material investment, its payoff, and how the first move enables it."""

from dataclasses import dataclass

import chess

from .practice import PIECE_VALUES, king_flights, material, passed_pawn, sacrifice_acceptances


MAX_SETUP_PLIES = 16
PAYOFF_PLIES = 12
UNDERPROMOTION_COSTS = {chess.KNIGHT: 600, chess.BISHOP: 600, chess.ROOK: 400}


@dataclass(frozen=True, slots=True)
class SacrificePlan:
    ply: int
    cost: int
    piece: chess.PieceType
    offer: str
    acceptance: str
    reason: str
    plies: int
    recovery_ply: int | None = None


def _king_pressure(board, attacker):
    king = board.king(not attacker)
    if king is None:
        return 0
    ring = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    officers = board.occupied_co[attacker] & ~(board.pawns | board.kings)
    return sum((_attacks(board, source) & ring).bit_count() for source in chess.scan_forward(officers))


def tactical_acceptances(board, move, after):
    costs = sacrifice_acceptances(board, move, after, include_exchange=True, include_partial=True)
    # A forcing lever or a newly supported attack on the king can leave a
    # different piece en prise. The taking line still needs engine verification.
    rank = chess.square_rank(move.to_square)
    piece = board.piece_type_at(move.from_square)
    lever = piece == chess.PAWN and board.is_capture(move) and (rank if board.turn else 7 - rank) >= 4
    king = after.king(after.turn)
    supported_attack = False
    if king is not None and piece in (chess.BISHOP, chess.KNIGHT, chess.ROOK, chess.QUEEN):
        threats = _attacks(after, move.to_square) & ~_attacks(board, move.from_square) & chess.BB_KING_ATTACKS[king]
        supported_attack = any(
            (after.attackers_mask(board.turn, square) & ~chess.BB_SQUARES[move.to_square]
             & (after.queens | after.rooks | after.bishops | after.knights))
            for square in chess.scan_forward(threats & ~after.occupied_co[board.turn])
        )
    if not (lever or supported_attack or after.is_check()):
        return costs
    removed = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    gain = PIECE_VALUES.get(removed, 0)
    targets = after.occupied_co[board.turn] & ~(after.pawns | after.kings)
    for reply in after.generate_legal_captures(to_mask=targets):
        if (reply in costs or reply.to_square == move.to_square
                or reply.from_square not in board.attackers(after.turn, reply.to_square)):
            continue
        piece = after.piece_type_at(reply.to_square)
        cost = PIECE_VALUES[piece] - gain
        if cost < 150:
            continue
        if not lever:
            taken = after.copy(stack=False)
            taken.push(reply)
            if any(taken.generate_legal_captures(to_mask=chess.BB_SQUARES[reply.to_square])):
                cost -= PIECE_VALUES[after.piece_type_at(reply.from_square)]
        if cost >= 150:
            costs[reply] = cost
    return costs


def _payoff(positions, moves, ply, balances, verified_compensation=False):
    """Find the attacking turns which demonstrate compensation after acceptance."""
    end = min(len(moves), ply + PAYOFF_PLIES + 1)
    checks = []
    for index in range(ply + 2, end, 2):
        before, after = positions[index:index + 2]
        move = moves[index]
        san = before.san(move)
        if after.is_checkmate():
            return (*checks, index), index + 1, f"ادامهٔ این شاخه با {san} به مات می‌رسد.", None
        # A recapture on the next turn is an exchange. A later recovery
        # is evidence only once the opponent has had a chance to recapture.
        if (index >= ply + 4 and index + 2 < len(positions) and before.is_capture(move)
                and min(balances[index + 1:index + 3]) >= balances[ply]):
            # A forcing turn followed by recovery elsewhere is a temporary
            # offer. Keep the payoff square available to the verifier and UI.
            recovery = index if checks and move.to_square != moves[ply + 1].to_square else None
            reason = f"با {san} کسری مادی جبران می‌شود و پس از پاسخ حریف هم جبران باقی می‌ماند."
            return (*checks, index), index + 2, reason, recovery
        if (index + 2 < len(positions) and before.piece_type_at(move.from_square) == chess.PAWN
                and chess.square_rank(move.to_square) == (6 if before.turn else 1)
                and positions[index + 2].piece_at(move.to_square) == chess.Piece(chess.PAWN, before.turn)
                and passed_pawn(positions[index + 2], move.to_square, before.turn)):
            reason = f"با {san} پیادهٔ آزاد به یک قدمی ترفیع می‌رسد و پس از پاسخ حریف هم باقی می‌ماند."
            return (*checks, index), index + 2, reason, None
        if after.is_check():
            checks.append(index)
    if len(checks) >= 2:
        first, second = checks[:2]
        a, b = (positions[i].san(moves[i]) for i in (first, second))
        return (first, second), second + 1, f"پس از پذیرش، حمله با کیش‌های {a} و {b} ادامه دارد.", None
    if verified_compensation:
        color = positions[ply].turn
        pressure = _king_pressure(positions[ply], color)
        flights = king_flights(positions[ply], not color).bit_count()
        for index in range(ply + 2, end, 2):
            after = positions[index + 1]
            if (index in checks or _king_pressure(after, color) > pressure
                    or king_flights(after, not color).bit_count() < flights):
                return (index,), index + 1, "قربانی ابتکاری با جبران تأییدشده و افزایش فشار روی حریم شاه.", None
    return (), 0, "", None


def _attacks(board, square):
    color = board.color_at(square)
    return board.attacks_mask(square) & board.pin_mask(color, square)


def _staging_route(board, moves, events, last):
    """Follow a relocated piece through to its own sacrificial or forcing move."""
    first = moves[0]
    origin, square = first.from_square, first.to_square
    available = _attacks(board, origin) & ~board.occupied_co[board.turn]
    first_leg = None
    for index in range(1, last + 1):
        move = moves[index]
        if index % 2:
            if move.to_square == square:
                break
            continue
        if move.from_square != square:
            continue
        if move.to_square == origin:
            break
        if first_leg is None:
            first_leg = move.to_square
        if index in events and not chess.BB_SQUARES[first_leg] & available:
            return index
        square = move.to_square
    return None


def _structural_preparation(positions, moves, ply, events):
    board, placed = positions[:2]
    root = moves[0]
    color = board.turn
    targets = chess.BB_SQUARES[moves[ply].to_square] | chess.BB_KING_ATTACKS[positions[ply].king(not color)]
    sliders = (placed.bishops | placed.rooks | placed.queens) & placed.occupied_co[color]
    if any(_attacks(placed, square) & ~_attacks(board, square) & targets
           for square in chess.scan_forward(sliders & board.occupied_co[color])):
        return "این حرکت خط یکی از سوارها را به سمت شاه یا خانهٔ قربانی باز می‌کند."
    if board.is_castling(root):
        rook = placed.rooks & placed.occupied_co[color] & ~board.rooks
        if any(rook & chess.BB_SQUARES[moves[index].from_square] for index in events):
            return "قلعه رخ را وارد مسیر ترکیب می‌کند."
    piece = board.piece_type_at(root.from_square)
    if piece == chess.PAWN:
        files = chess.BB_FILES[chess.square_file(root.to_square)]
        if (_attacks(placed, root.to_square) & targets
                or chess.square_file(root.to_square) in (3, 4)
                and (board.is_capture(root) or chess.square_rank(root.to_square) in (3, 4))
                and any(files & chess.BB_SQUARES[moves[index].to_square] for index in events)):
            return "اهرم پیاده‌ای در امتداد خانه‌هایی است که در حمله به کار می‌روند."
    if piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(root.from_square) == (0 if color else 7):
        guarded = _attacks(placed, root.to_square) & targets
        if (guarded and positions[ply].piece_at(root.to_square) == placed.piece_at(root.to_square)
                and _attacks(positions[ply], root.to_square) & guarded):
            return "سوار سبک تا زمان ترکیب یکی از خانه‌های حمله را زیر نظر می‌گیرد."
    return ""


def _preparation(positions, moves, ply, payoff, *, underpromotion=False):
    board, placed = positions[:2]
    root = moves[0]
    san = board.san(root)
    events = (ply, *payoff)
    staged = _staging_route(board, moves, events, payoff[-1])
    if staged is not None:
        action = positions[staged].san(moves[staged])
        square = chess.square_name(root.to_square)
        return f"{san} مهره را به {square} می‌رساند تا در ادامه {action} را بازی کند."

    # Match the changed geometry to squares actually used for the offer,
    # check, or payoff. A generic increase in mobility is insufficient.
    for index in events:
        action = moves[index]
        targets = {action.to_square}
        if index == ply and not underpromotion:
            targets.add(moves[ply + 1].to_square)
        current = positions[index]
        if (current.piece_type_at(action.from_square) in (chess.BISHOP, chess.ROOK, chess.QUEEN)
                and chess.between(action.from_square, action.to_square) & chess.BB_SQUARES[root.from_square]):
            return f"{san} خانهٔ {chess.square_name(root.from_square)} را برای مسیر {current.san(action)} خالی می‌کند."
        for target in sorted(targets):
            mask = chess.BB_SQUARES[target]
            for source in placed.attackers(board.turn, target) & current.attackers(board.turn, target):
                piece = placed.piece_at(source)
                if piece != current.piece_at(source):
                    continue
                prior = root.from_square if source == root.to_square else source
                # Castling can bring a new rook onto this file.
                new_control = board.piece_at(prior) != piece or not _attacks(board, prior) & mask
                if new_control and _attacks(placed, source) & _attacks(current, source) & mask:
                    return (f"با {san} مهرهٔ {chess.square_name(source)} به خانهٔ "
                            f"{chess.square_name(target)} که در این ترکیب به کار می‌رود دسترسی پیدا می‌کند.")
            if (board.is_capture(root) and not board.is_en_passant(root)
                    and _attacks(board, root.to_square) & mask):
                return f"{san} یکی از مدافعان خانهٔ {chess.square_name(target)} را برمی‌دارد."
        checked = positions[index + 1]
        if (checked.is_check() and placed.piece_type_at(root.to_square) != chess.KING
                and all(root.to_square not in (m.from_square, m.to_square) for m in moves[1:index + 1])):
            king = checked.king(checked.turn)
            flights = chess.BB_KING_ATTACKS[king] & checked.attacks_mask(root.to_square) & ~_attacks(board, root.from_square)
            if flights:
                # The staged piece must actually deny an otherwise legal king
                # move in this check. Another guard of that square suffices
                # to invalidate this explanation.
                without_guard = checked.copy(stack=False)
                without_guard.remove_piece_at(root.to_square)
                for square in chess.scan_forward(flights):
                    if without_guard.is_legal(chess.Move(king, square)):
                        return (f"{san} راه فرار شاه به {chess.square_name(square)} را در برابر "
                                f"{current.san(action)} می‌بندد.")
    structure = _structural_preparation(positions, moves, ply, events) if ply >= 6 else ""
    return f"{san} در تدارک قربانی است. {structure}" if structure else ""


def sacrifice_plan(board: chess.Board, pv, verified_compensation=False, *, verified_underpromotion=False,
                   sacrifice_ply=None) -> SacrificePlan | None:
    """Describe one legal branch. The caller verifies engine quality and alternatives."""
    moves = tuple(pv[:MAX_SETUP_PLIES + PAYOFF_PLIES + 1])
    if not moves:
        return None
    position = board.copy()
    positions = [position.copy(stack=False)]
    for move in moves:
        if not position.is_legal(move) or position.is_game_over():
            return None
        position.push(move)
        positions.append(position.copy(stack=False))
    balances = [material(pos, board.turn) for pos in positions]
    for ply in range(0, min(len(moves), MAX_SETUP_PLIES + 1), 2):
        if sacrifice_ply is not None and ply != sacrifice_ply:
            continue
        before, offered = positions[ply:ply + 2]
        if verified_underpromotion and (cost := UNDERPROMOTION_COSTS.get(moves[ply].promotion)):
            offer = before.san(moves[ply])
            payoff, plies, outcome, _ = _payoff(positions, moves, ply, balances, True)
            setup = _preparation(positions, moves, ply, payoff or (ply,), underpromotion=True) if ply else ""
            if ply and not setup:
                continue
            reason = f"{offer} پس از مقایسه با ترفیع به وزیر جبران تاکتیکی بیشتری دارد."
            return SacrificePlan(ply, cost, moves[ply].promotion, offer, "ترفیع به‌جای وزیر",
                                 " ".join(filter(None, (setup, reason, outcome))), plies or min(len(moves), ply + 7))
        if ply + 2 >= len(moves):
            break
        take = moves[ply + 1]
        piece = offered.piece_type_at(take.to_square)
        if piece not in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) or not offered.is_capture(take):
            continue
        costs = tactical_acceptances(before, moves[ply], offered)
        if take not in costs:
            continue
        # Include the attacker's next move, which may recoup material on
        # a different square from the one measured in the exchange sequence.
        cost = min(costs[take], balances[ply] - max(balances[ply + 2:ply + 4]))
        if cost < (75 if piece == chess.ROOK else 100):
            continue
        payoff, plies, outcome, recovery = _payoff(positions, moves, ply, balances, verified_compensation)
        if not payoff:
            continue
        setup = _preparation(positions, moves, ply, payoff) if ply else ""
        if ply and not setup:
            continue
        offer, acceptance = before.san(moves[ply]), offered.san(take)
        reason = f"در این شاخه قربانیِ {offer} با {acceptance} پذیرفته می‌شود. {outcome}"
        if setup:
            reason = setup + " " + reason
        return SacrificePlan(ply, cost, piece, offer, acceptance, reason, plies, recovery)
    return None
