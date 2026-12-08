"""Replay costly offers and prove short tactical mates against all defenses."""

from dataclasses import dataclass, replace
from time import monotonic

import chess

from .engine import AnalysisInterrupted
from .practice import material, sacrifice_acceptances
from .sacrifice_plans import tactical_acceptances


MAX_CHAIN_PLIES = 23
_PIECES = {chess.QUEEN: "وزیر", chess.ROOK: "رخ", chess.BISHOP: "فیل", chess.KNIGHT: "اسب"}


@dataclass(frozen=True, slots=True)
class SacrificeStep:
    ply: int
    number: int
    piece: chess.PieceType
    offer: str
    acceptance: str
    square: chess.Square
    cost: int

    @property
    def name(self):
        return _PIECES[self.piece]


@dataclass(frozen=True, slots=True)
class SacrificeChain:
    steps: tuple[SacrificeStep, ...]
    plies: int
    deficit: int
    mate_move: str | None = None
    queen_mate: bool = False
    last_piece: bool = False
    forced_mate_in: int | None = None
    decoy_square: str | None = None

    @property
    def theme(self):
        if self.steps[0].ply:
            return "تدارک زنجیرهٔ قربانی"
        return "مات با وزیر پس از قربانی‌ها" if self.queen_mate else "زنجیرهٔ قربانی"

    @property
    def explanation(self):
        detail = "، ".join(f"{step.name} در حرکت {step.number} با {step.offer} و پاسخ {step.acceptance}"
                           for step in self.steps)
        reason = f"در این شاخه {len(self.steps)} مهره واگذار می‌شود. {detail}."
        if self.decoy_square:
            reason += f" شاه چند بار به {self.decoy_square} کشانده می‌شود و وزیر از همان ستون وارد می‌شود."
        if self.deficit:
            reason += f" بیشترین افتِ توازن مادی حدود {self.deficit / 100:g} پیاده است."
        if self.mate_move:
            if self.last_piece:
                reason += f" وزیر، آخرین مهرهٔ غیرپیادهٔ مهاجم به‌جز شاه، با {self.mate_move} مات می‌کند."
            else:
                reason += f" این شاخه با {self.mate_move} به مات می‌رسد."
        if self.forced_mate_in:
            reason += f" همهٔ دفاع‌ها بررسی شدند و مات حداکثر در {self.forced_mate_in} حرکت است."
        return reason


def describe_chain(board, pv) -> SacrificeChain | None:
    """Attribute each capture to its own offer, excluding prompt compensation."""
    position = board.copy()
    attacker = board.turn
    balance = [material(board, attacker)]
    offers = []
    last_move = None
    last_piece = None
    line = tuple(pv[:MAX_CHAIN_PLIES])
    for index, move in enumerate(line):
        if not position.is_legal(move) or position.is_game_over():
            return None
        last_move = position.san(move)
        last_piece = move.promotion or position.piece_type_at(move.from_square)
        before = None
        if index % 2 == 0 and index + 1 < len(line):
            before = position.copy(stack=False)
        position.push(move)
        balance.append(material(position, attacker))
        if before is None:
            continue
        reply = line[index + 1]
        victim = position.piece_type_at(reply.to_square)
        if victim not in _PIECES or position.color_at(reply.to_square) != attacker:
            continue
        cost = sacrifice_acceptances(before, move, position, include_exchange=True).get(reply)
        if not cost and position.is_check():
            cost = tactical_acceptances(before, move, position).get(reply)
        if cost:
            offers.append(SacrificeStep(index, before.fullmove_number, victim, last_move, position.san(reply),
                                        reply.to_square, cost))

    if len(offers) < 2:
        return None
    mate = position.turn != attacker and position.is_checkmate()
    offer_plies = {step.ply for step in offers}
    costly = []
    for step in offers:
        before, after = balance[step.ply], balance[step.ply + 2]
        if step.ply + 2 not in offer_plies and step.ply + 3 < len(balance):
            # A capture elsewhere can repay an apparent sacrifice immediately.
            after = max(after, balance[step.ply + 3])
        elif step.ply + 2 == len(line) and not mate:
            # A truncated PV has not shown what the attacker gives up.
            continue
        cost = min(step.cost, before - after)
        if cost >= (75 if step.cost < 150 else 150):
            costly.append(replace(step, cost=cost))
    if len(costly) < 2 or costly[0].ply > 4:
        return None
    # Distant exchanges after a recovered position belong to a different plan.
    for index, (first, second) in enumerate(zip(costly, costly[1:])):
        if second.ply - first.ply > 8 or max(balance[first.ply + 2:second.ply + 1]) >= balance[first.ply]:
            costly = costly[:index + 1]
            break
    if len(costly) < 2 or sum(step.cost for step in costly) < 300:
        return None
    deficit = balance[0] - min(balance)
    queen_mate = mate and last_piece == chess.QUEEN
    other_pieces = position.occupied_co[attacker] & ~(position.pawns | position.kings | position.queens)
    last_queen = queen_mate and not other_pieces and len(position.pieces(chess.QUEEN, attacker)) == 1
    target = costly[0].square
    repeated_decoy = (queen_mate and chess.square_file(target) == chess.square_file(line[-1].to_square)
                      and all(step.square == target and step.acceptance.startswith("Kx") for step in costly))
    return SacrificeChain(tuple(costly), len(line), deficit, last_move if mate else None, queen_mate,
                          last_queen, decoy_square=chess.square_name(target) if repeated_decoy else None)


def prove_mate(board, root, turns, cancelled, *, hint=(), seconds=0.11, nodes=1400):
    """Return a worst-case line only if every legal defending reply is covered."""
    if not board.is_legal(root) or turns < 1:
        return None
    position = board.copy()
    attacker = position.turn
    deadline = monotonic() + seconds
    hints = tuple(hint) if hint and hint[0] == root else ()

    def follow(move, remaining, preferred):
        rest = preferred[1:] if preferred and preferred[0] == move else ()
        position.push(move)
        try:
            result = search(remaining, rest)
            return (move, *result) if result is not None else None
        finally:
            position.pop()

    def search(remaining, preferred):
        nonlocal nodes
        if cancelled.is_set():
            raise AnalysisInterrupted
        if nodes <= 0 or monotonic() >= deadline:
            return None
        nodes -= 1
        our_turn = position.turn == attacker
        legal = tuple(position.legal_moves)
        if not legal:
            return () if not our_turn and position.is_check() else None
        if position.halfmove_clock >= 7 and len(position.move_stack) >= 7:
            repetition = position.is_fivefold_repetition() if our_turn else position.can_claim_threefold_repetition()
            if repetition:
                return None
        if (position.is_insufficient_material() or position.halfmove_clock >= 150
                or not our_turn and position.halfmove_clock >= 99 and position.can_claim_fifty_moves()):
            return None
        if our_turn:
            if remaining <= 0:
                return None
            checks = tuple(move for move in legal if position.gives_check(move))
            ordered = checks
            if preferred and preferred[0] in legal and (remaining > 1 or preferred[0] in checks):
                ordered = (preferred[0], *(move for move in checks if move != preferred[0]))
            for move in ordered:
                result = follow(move, remaining - 1, preferred)
                if result:
                    return result
            return None
        if remaining <= 0:
            return None
        longest = ()
        for reply in legal:
            result = follow(reply, remaining, preferred)
            if result is None:
                return None
            if len(result) > len(longest):
                longest = result
        return longest

    return follow(root, turns - 1, hints)


def checking_offers(board):
    """Order genuine checking offers by how tightly they restrict the defense."""
    roots = []
    after = board.copy(stack=False)
    for move in board.legal_moves:
        if not board.gives_check(move):
            continue
        after.push(move)
        replies = after.legal_moves.count()
        if 0 < replies <= 4:
            costs = sacrifice_acceptances(board, move, after, include_exchange=True)
            if costs:
                roots.append((replies, -max(costs.values()), move.uci(), move))
        after.pop()
    return tuple(entry[-1] for entry in sorted(roots))

