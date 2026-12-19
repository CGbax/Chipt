"""Verify an offer against taking and against the unrestricted defence."""

from dataclasses import dataclass, replace

import chess
import chess.engine

from .coach import (PRACTICE_GRADES, MoveReview, SacrificeEvidence, drop_special_grade,
                    review_accepted_sacrifice, review_played_move)
from .creative_search import complete_frame, finish_mate_pv, join_line, plan_quality, searched
from .practice import MoveDemand, Skill, material
from .sacrifice_chains import describe_chain, prove_mate
from .sacrifice_plans import PAYOFF_PLIES, UNDERPROMOTION_COSTS, _king_pressure, sacrifice_plan


@dataclass(frozen=True, slots=True)
class VerifiedOffer:
    review: MoveReview
    role: str
    reason: str
    demand: MoveDemand
    weight: int
    offer_verified: bool = False
    surprise_cp: int = 0
    counterintuitive: bool = False


def proven_sacrifice_mate(board, control, candidate, cancelled):
    mate = candidate.score.pov(board.turn).mate()
    if mate is None or not 2 <= mate <= 6:
        return None
    pv = prove_mate(board, candidate.move, mate, cancelled, hint=candidate.pv,
                    seconds=.95 if mate >= 4 else .24, nodes=30000 if mate >= 4 else 6000)
    if not pv:
        return None
    distance = (len(pv) + 1) // 2
    chain = describe_chain(board, pv)
    if chain is None:
        illustration = describe_chain(board, candidate.pv)
        if illustration and illustration.mate_move and illustration.plies <= len(pv):
            pv, chain = candidate.pv[:illustration.plies], illustration
    if not chain or chain.steps[0].ply != 0:
        return None
    chain = replace(chain, forced_mate_in=distance)
    step = chain.steps[0]
    review = review_played_move(board, control, candidate)
    return replace(review, label="Brilliant", reason=chain.explanation, pv=pv, chain=chain,
                   score=chess.engine.PovScore(chess.engine.Mate(distance), board.turn),
                   sacrifice=SacrificeEvidence(step.piece, step.acceptance, step.cost))


def _measure_depth_reversal(engine, board, control, line, cancelled, *, rival=None):
    """Measure a verified root offer against the same opponent at both depths."""
    if min(line.depth, control.depth) < 15:
        return 0, ""
    color = board.turn
    peer = control if control.move != line.move else rival
    if peer is None or peer.move == line.move:
        preview = searched(engine, board, None, 2, .12, cancelled, depth=7)
        shallow_peer = next((item for item in preview if item.move != line.move), None)
        if shallow_peer is None:
            return 0, ""
        roots = (shallow_peer.move, line.move)
        peer = shallow_peer
    else:
        roots = (peer.move, line.move)
    shallow = searched(engine, board, roots, 2, .12, cancelled, depth=7)
    if not complete_frame(shallow, minimum=7, roots=roots) or shallow[0].depth != 7:
        return 0, ""
    views = {item.move: item.score.pov(color) for item in shallow}
    old_control, old_offer = (views[move] for move in roots)
    shallow_gap = old_control.score(mate_score=10000) - old_offer.score(mate_score=10000)
    shallow_cp = old_offer.score(mate_score=10000)
    deep = line.score.pov(color)
    if shallow_gap < 120 and not (shallow_cp <= -80 and deep >= chess.engine.Cp(0)):
        return 0, ""
    depth = min(line.depth, peer.depth)
    if depth < 15 or abs(line.depth - peer.depth) > 1:
        frame = searched(engine, board, roots, 2, .80, cancelled, depth=min(20, max(17, line.depth)))
        if not complete_frame(frame, minimum=15, roots=roots):
            return 0, ""
        new = {item.move: item.score.pov(color) for item in frame}
        deep = min(deep, new[line.move])
        reference = new[peer.move]
        depth = frame[0].depth
    else:
        reference = peer.score.pov(color)
    gap = reference.score(mate_score=10000) - deep.score(mate_score=10000)
    rebound = shallow_gap - gap
    winning_mate = (deep.mate() or 0) > 0
    if not (rebound >= 120 or (old_offer.mate() or 0) <= 0 and winning_mate) or (gap > 70 and not winning_mate):
        return 0, ""
    first_look = (f"با افت حدود {shallow_gap / 100:.1f} پیاده"
                  if shallow_gap > 0 and not (old_control.is_mate() or old_offer.is_mate())
                  else "با توجه به ارزیابی ضعیف آن مرحله")
    reason = (f"این حرکت در عمق ۷ {first_look} اشتباه به نظر می‌رسید. "
              f"در عمق {depth} ارزیابی برگشت و قدرت قربانی تأیید شد.")
    return max(0, rebound), reason


def _queen_won(board, pv, *, with_check=False):
    position = board.copy(stack=False)
    held = len(position.pieces(chess.QUEEN, board.turn))
    for move in pv:
        if not position.is_legal(move):
            return False
        wins_queen = (position.turn == board.turn and position.piece_type_at(move.to_square) == chess.QUEEN
                      and position.is_capture(move) and (not with_check or position.gives_check(move)))
        position.push(move)
        if wins_queen and len(position.pieces(chess.QUEEN, board.turn)) >= held:
            if not any(position.piece_type_at(reply.to_square) == chess.QUEEN
                       for reply in position.generate_legal_captures()):
                return True
    return False


def _promotion_capture_line(engine, board, promoted, cancelled, seconds):
    """Search captures of the promoted piece for a tactical payoff."""
    move = promoted.move
    after = board.copy()
    after.push(move)
    takes = tuple(after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))
    takes = tuple(reply for reply in takes if reply not in promoted.pv[1:2])
    if not takes:
        return ()
    depth = min(19, promoted.depth)
    lines = searched(engine, after, takes, 2, max(1.0, seconds), cancelled, depth=depth)
    score = promoted.score.pov(board.turn)
    for line in lines:
        pv = (move, *line.pv)
        if (line.depth < 14 or line.move not in takes or not plan_quality(board, score, line.score.pov(board.turn))
                or not _queen_won(board, pv[:9])):
            continue
        # If the capture exposes the king to a check, compare its legal
        # responses for a forcing queen win. All moves come from live searches.
        fork = board.copy()
        for step in pv[:3]:
            fork.push(step)
        if fork.is_check() and 1 < fork.legal_moves.count() <= 4:
            replies = searched(engine, fork, None, 4, max(0.65, seconds), cancelled, depth=depth)
            for reply in replies:
                alternative = (*pv[:3], *reply.pv)
                if (reply.depth >= 13 and plan_quality(board, score, reply.score.pov(board.turn))
                        and _queen_won(board, alternative[:9], with_check=True)):
                    return alternative[:9]
        return pv[:9]
    return ()


def _verify_underpromotion(engine, board, control, line, cancelled, seconds, rival, measure_reversal):
    move = line.move
    queen = chess.Move(move.from_square, move.to_square, chess.QUEEN)
    if not board.is_legal(queen):
        return None, False
    roots = (move, queen)
    # Promotion roots warrant their own complete frame even if the opening
    # MultiPV search finished at a shallower iteration on this machine.
    frame = searched(engine, board, roots, 2, max(2.2, seconds), cancelled,
                     depth=max(16, min(line.depth, 20)))
    if not complete_frame(frame, minimum=14, roots=roots):
        return None, False
    compared = {item.move: item for item in frame}
    promoted, ordinary = compared[move], compared[queen]
    score, queen_score = (item.score.pov(board.turn) for item in (promoted, ordinary))
    anchor = control.score.pov(board.turn)
    if not plan_quality(board, anchor, score):
        return None, True
    mate = score.mate()
    decisive = ((mate or 0) > 0 and not (queen_score.mate() or 0) > 0
                or not score.is_mate() and not queen_score.is_mate() and score.score() - queen_score.score() >= 150
                or _queen_won(board, promoted.pv) and not _queen_won(board, ordinary.pv) and score > queen_score)
    if not decisive:
        return None, False
    witness = sacrifice_plan(board, promoted.pv, verified_compensation=True, verified_underpromotion=True,
                             sacrifice_ply=0)
    if not witness:
        return None, False
    role = "قربانی ترفیع · ترفیع تاکتیکی"
    difference = ("ترفیع به وزیر همین مات را ندارد." if (mate or 0) > 0 and not (queen_score.mate() or 0) > 0 else
                  f"در عمق {promoted.depth}، ارزیابی ترفیع به وزیر {queen_score} و ترفیع انتخابی {score} است.")
    reason = f"{witness.reason} {difference}"
    pv = promoted.pv
    if capture := _promotion_capture_line(engine, board, promoted, cancelled, seconds):
        after = board.copy()
        after.push(move)
        reason += (f" دفاع اصلی موتور از {board.variation_san(pv[:4])} می‌گذرد. "
                   f"روی کارت شاخهٔ پذیرش با {after.san(capture[1])} و گرفتن وزیر آمده است.")
        pv = capture
    proof = SacrificeEvidence(move.promotion, witness.acceptance, witness.cost)
    confirmed_score = chess.engine.PovScore(min(score, line.score.pov(board.turn)), board.turn)
    confirmed = replace(promoted, score=confirmed_score, depth=min(line.depth, promoted.depth))
    surprise, reversal = (0, "")
    if measure_reversal:
        surprise, reversal = _measure_depth_reversal(engine, board, control, confirmed, cancelled,
                                                     rival=rival or ordinary)
    if reversal:
        reason = f"{reversal} {reason}"
    review = replace(review_played_move(board, control, line), label="Brilliant", reason=reason,
                     score=confirmed_score, pv=pv, depth=confirmed.depth, sacrifice=proof)
    demand = MoveDemand(role, reason, Skill.CALCULATION, max(witness.plies, len(pv) if pv != promoted.pv else 0))
    return VerifiedOffer(review, role, reason, demand, 20, surprise_cp=surprise,
                         counterintuitive=bool(reversal)), False


def _center_control(board, color):
    pawns = board.pieces_mask(chess.PAWN, color)
    return sum(2 * bool(pawns & chess.BB_SQUARES[square])
               + bool(pawns & chess.BB_PAWN_ATTACKS[not color][square])
               for square in (chess.D4, chess.E4, chess.D5, chess.E5))


def verify_sacrifice(engine, board, control, line, offers, cancelled, *, seconds=0.85, depth=20, rival=None,
                     measure_reversal=True):
    """The root search supplies the unrestricted defence, including any refusal."""
    if line.move.promotion in UNDERPROMOTION_COSTS:
        return _verify_underpromotion(engine, board, control, line, cancelled, seconds, rival, measure_reversal)
    after = board.copy()
    after.push(line.move)
    replies = searched(engine, after, offers, 1, seconds, cancelled, depth=depth)
    if not replies or replies[0].move not in offers:
        return None, False
    defense = finish_mate_pv(engine, after, replies[0], board.turn, cancelled)
    depth = min(line.depth, defense.depth + 1, control.depth)
    score = join_line(board, line, 1, defense).score
    if depth < 13:
        return None, False
    # When verifying the #1 move itself, compare its refined acceptance score
    # against the best genuine alternative (rival) rather than its own older depth.
    ref_control = control
    if control.move == line.move:
        if rival is not None and rival.move != line.move:
            ref_pov = max(score.pov(board.turn), rival.score.pov(board.turn))
            ref_control = replace(control, score=chess.engine.PovScore(ref_pov, board.turn))
        else:
            ref_control = replace(control, score=score)
    if not plan_quality(board, ref_control.score.pov(board.turn), score.pov(board.turn), offer=True):
        return None, defense.depth + 1 >= line.depth
    take = defense.move
    taken = after.copy(stack=False)
    taken.push(take)
    acceptance_gives_check = taken.is_check()
    cost = offers[take]
    piece = chess.PAWN if after.is_en_passant(take) else after.piece_type_at(take.to_square)
    detail = after.san(take)
    evidence = None if piece == chess.PAWN else SacrificeEvidence(piece, detail, cost)
    brilliant = (review_accepted_sacrifice(board, ref_control, line, defense, cost, lasting_offer=True)
                 if evidence and board.legal_moves.count() > 1 else None)
    observed = after.copy(stack=False)
    initial = material(board, board.turn)
    balance, checks = [], []
    center_before = _center_control(board, board.turn)
    central_turns = 0
    attacked_retreat = False
    accepting_square = take.to_square
    king_moved = False
    for ply, move in enumerate(defense.pv[:PAYOFF_PLIES + 1], start=1):
        if not observed.is_legal(move):
            return None, False
        own_turn = observed.turn == board.turn
        if not own_turn and observed.piece_type_at(move.from_square) == chess.KING:
            king_moved = True
        if own_turn and observed.gives_check(move):
            checks.append(observed.san(move))
        if ply > 1 and accepting_square is not None:
            if own_turn and observed.is_capture(move) and move.to_square == accepting_square:
                accepting_square = None
            elif not own_turn and move.from_square == accepting_square:
                attacked_retreat |= bool(observed.attackers_mask(board.turn, accepting_square)
                                         & observed.pieces_mask(chess.PAWN, board.turn))
                accepting_square = move.to_square
        observed.push(move)
        if not own_turn and _center_control(observed, board.turn) > center_before:
            central_turns += 1
        balance.append(initial - material(observed, board.turn))
    if not balance:
        return None, False
    mate = defense.score.pov(board.turn).mate()
    lasting = min(balance[:3])
    pressure = _king_pressure(observed, board.turn) - _king_pressure(board, board.turn)
    sustained_edge = defense.score.pov(board.turn) >= chess.engine.Cp(250)
    winning_mate = (mate or 0) > 0
    min_cost = 75 if piece == chess.ROOK else 100
    winning_material = bool(evidence and (len(balance) >= 3 or observed.is_checkmate()) and lasting >= min_cost
                            and score.pov(board.turn) >= chess.engine.Cp(250) and sustained_edge)
    payoff = (mate is not None and mate > 0) or (len(balance) >= 5 and min(balance[4:]) <= 0)
    active_gambit = piece == chess.PAWN and attacked_retreat and central_turns >= 2
    pv = (line.move, *defense.pv)
    witness = sacrifice_plan(board, pv, verified_compensation=True, sacrifice_ply=0)
    if not brilliant and evidence and witness and witness.recovery_ply is not None and board.legal_moves.count() > 1:
        # A check between accepting and reclaiming the material distinguishes
        # a temporary sacrifice from an immediate exchange. Use the existing
        # grade for a separately verified offer with that measured cost.
        brilliant = review_accepted_sacrifice(board, control, line, defense, witness.cost)
    if not (brilliant or winning_material) and (len(balance) < 4 and not observed.is_checkmate()
                          or lasting < 75 and not observed.is_checkmate()
                          or not (checks or pressure > 0 or payoff or active_gambit or witness)):
        return None, False
    role = evidence.theme if evidence else "گامبی با جبران"
    # The acceptance can improve the position substantially. Use that search
    # to establish compensation and keep the conservative root score on the card.
    reliable = depth >= 15 or depth >= 13 and defense.depth >= 18 and sustained_edge
    temporary_combo = False
    if evidence and witness and witness.recovery_ply is not None and checks and defense.depth >= 13:
        recovery = witness.recovery_ply
        material_gain = -max(balance[recovery - 1:recovery + 1])
        lost_castling = board.has_castling_rights(after.turn) and not observed.has_castling_rights(after.turn)
        temporary_combo = (payoff or defense.score.pov(board.turn) >= chess.engine.Cp(100)) and (
            king_moved or lost_castling or material_gain >= 80)
    root_value = score.pov(board.turn)
    balanced_indirect_offer = (
        take.to_square != line.move.to_square and sustained_edge
        and control.score.pov(board.turn) <= chess.engine.Cp(35)
        and root_value.wdl(ply=board.ply()).expectation() >= .48
    )
    stripped_castling = board.has_castling_rights(after.turn) and not observed.has_castling_rights(after.turn)
    dynamic_king_sac = (evidence and cost >= min_cost and lasting >= min_cost and initial < 300
                        and (reliable or (depth >= 13 and defense.depth >= 15))
                        and bool(checks) and (stripped_castling or king_moved)
                        and root_value >= chess.engine.Cp(50) and not acceptance_gives_check)
    short_combo = (evidence and cost >= min_cost and lasting >= min_cost and board.legal_moves.count() > 1
                   and (temporary_combo or dynamic_king_sac
                        or (not (winning_material and initial >= 300) or winning_mate)
                        and reliable and (len(checks) >= 2 or winning_mate) and (payoff or sustained_edge)
                        and (root_value >= chess.engine.Cp(0) or balanced_indirect_offer)))
    surprise, reversal = (0, "")
    if measure_reversal and evidence and (brilliant or short_combo or winning_material):
        assessed = replace(line, score=score, depth=depth)
        surprise, reversal = _measure_depth_reversal(engine, board, control, assessed, cancelled, rival=rival)
    deep_gap = ref_control.score.pov(board.turn).score(mate_score=10000) - score.pov(board.turn).score(mate_score=10000)
    if acceptance_gives_check and not (winning_mate or deep_gap <= 80 and (brilliant or short_combo or reversal)):
        return None, True
    winning_offer = (winning_material and (winning_mate or len(checks) >= 2 or pressure >= 2 or bool(reversal))
                     and (not acceptance_gives_check or winning_mate))
    reason = f"پذیرش با {detail} جداگانه بررسی شد."
    if len(line.pv) > 1 and after.is_legal(line.pv[1]) and line.pv[1] != take:
        reason += f" بهترین دفاع موتور {after.san(line.pv[1])} است."
    if witness:
        reason += f" {witness.reason}"
    elif active_gambit:
        reason += " مهرهٔ گیرنده عقب می‌نشیند و کنترلِ پیاده‌ایِ مرکز افزایش می‌یابد."
    elif checks:
        reason += f" کیش‌های این شاخه شامل {'، '.join(checks[:4])} است."
    elif pressure > 0:
        reason += " در شاخهٔ پذیرش فشار بر حریم شاه بیشتر می‌شود."
    elif payoff and mate is None:
        reason += " در ادامهٔ پذیرش کسری مادی جبران می‌شود."
    if reversal:
        reason = f"{reversal} {reason}"
    if brilliant:
        review = replace(brilliant, score=score, reason=reason)
    else:
        ordinary = drop_special_grade(review_played_move(board, ref_control, line))
        review = replace(ordinary, label="Brilliant" if short_combo else ordinary.label,
                         score=score, pv=pv, depth=depth, reason=reason, sacrifice=evidence)
    if review.label in ("Mistake", "Blunder") or review.label == "Inaccuracy" and not (winning_mate or reversal):
        winning_offer = False
    if review.label not in PRACTICE_GRADES and not winning_offer:
        return None, False
    demand = MoveDemand(role, reason, Skill.CALCULATION if evidence else Skill.PATTERNS,
                        witness.plies if witness else 5 if evidence else 3)
    return VerifiedOffer(review, role, reason, demand, min(12, cost // 100) + min(4, len(checks)),
                         offer_verified=winning_offer, surprise_cp=surprise, counterintuitive=bool(reversal)), False
