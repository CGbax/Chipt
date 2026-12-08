"""Wizard of Riga (Dark Forest) sacrifice hunter for INITIATIVE_PLAN.

Discovers practical, intuitive sacrifices (Tal / Naroditsky / Bortnyk style)
that may sit outside Stockfish's top lines or carry a slight objective cost
against perfect computer defense, while creating severe opponent cliffs
(ply-1 and ply-3 narrow corridors) or devastating acceptance traps.
"""

from dataclasses import dataclass
from time import monotonic

import chess
import chess.engine

from .coach import MoveReview, SacrificeEvidence, review_played_move
from .creative_search import complete_frame, searched
from .engine import AnalysisInterrupted, Candidate
from .practice import PIECE_VALUES, MoveDemand, Skill, king_flights
from .sacrifice_plans import UNDERPROMOTION_COSTS, tactical_acceptances


_RING_TWO = tuple(
    sum(chess.BB_SQUARES[t] for t in chess.SQUARES if chess.square_distance(sq, t) == 2)
    for sq in chess.SQUARES
)
_CENTRAL_FILES = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
_HEAVY_OR_MINOR = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


@dataclass(frozen=True, slots=True)
class DarkForestOption:
    review: MoveReview
    role: str
    reason: str
    demand: MoveDemand
    tal_score: float
    cliff_cp: int
    accept_trap_cp: int
    king_heat: float
    desperado: bool = False


def _remaining(deadline):
    return max(0.0, deadline - monotonic()) if deadline is not None else 10.0


def _cp(score, color):
    return score.pov(color).score(mate_score=10000)


def _king_wing_files(king_sq):
    file = chess.square_file(king_sq)
    if file <= 2:
        return (0, 1, 2)
    if file >= 5:
        return (5, 6, 7)
    return (2, 3, 4, 5)


def _attacks_mask(board, square, color):
    return board.attacks_mask(square) & board.pin_mask(color, square)


def _hanging_own_pieces(board):
    """Find own non-pawn pieces currently under profitable enemy attack."""
    mover = board.turn
    enemy = not mover
    hanging = []
    targets = board.occupied_co[mover] & ~(board.pawns | board.kings)
    for sq in chess.scan_forward(targets):
        piece = board.piece_type_at(sq)
        attackers = board.attackers(enemy, sq)
        if not attackers:
            continue
        cheapest = min(PIECE_VALUES.get(board.piece_type_at(a), 1000) for a in attackers)
        defended = bool(board.attackers(mover, sq))
        if cheapest < PIECE_VALUES[piece] or not defended:
            hanging.append((sq, PIECE_VALUES[piece]))
    return tuple(hanging)


def _king_heat(board, move, after, offers, desperado):
    """Color-symmetric measure of attacking chaos around enemy king/queen."""
    mover = board.turn
    enemy = not mover
    enemy_king = after.king(enemy)
    if enemy_king is None:
        return 0.0
    ring1 = chess.BB_KING_ATTACKS[enemy_king]
    ring2 = _RING_TWO[enemy_king]
    wing_mask = sum(chess.BB_FILES[f] for f in _king_wing_files(enemy_king))

    heat = 0.0
    if after.is_check():
        replies = after.legal_moves.count()
        heat += 1.4 if replies <= 3 else 0.7

    to_mask = chess.BB_SQUARES[move.to_square]
    moved_piece = board.piece_type_at(move.from_square)
    new_attacks = _attacks_mask(after, move.to_square, mover)
    old_attacks = _attacks_mask(board, move.from_square, mover)

    # Direct landing or attack into king rings
    if to_mask & (ring1 | ring2):
        heat += 1.0
    r1_gain = (new_attacks & ring1).bit_count() - (old_attacks & ring1).bit_count()
    r2_gain = (new_attacks & ring2).bit_count() - (old_attacks & ring2).bit_count()
    if r1_gain > 0:
        heat += min(1.8, 0.8 * r1_gain)
    if r2_gain > 0:
        heat += min(1.0, 0.45 * r2_gain)

    # Opened slider lines toward enemy king zone
    sliders = after.occupied_co[mover] & (after.bishops | after.rooks | after.queens) & ~to_mask
    opened = 0
    for sq in chess.scan_forward(sliders & board.occupied_co[mover]):
        before_zone = _attacks_mask(board, sq, mover) & (ring1 | ring2)
        after_zone = _attacks_mask(after, sq, mover) & (ring1 | ring2)
        if after_zone & ~before_zone:
            opened += 1
    heat += min(2.0, 0.85 * opened)

    # Shield pawn disruption (capturing a wing pawn or forcing a wing/central pawn to take)
    if board.is_capture(move) and board.piece_type_at(move.to_square) == chess.PAWN and (to_mask & wing_mask):
        heat += 1.2
    for take in offers:
        if after.piece_type_at(take.from_square) == chess.PAWN:
            pawn_file = chess.square_file(take.from_square)
            if pawn_file in _king_wing_files(enemy_king):
                heat += 1.3
                break
            if chess.BB_SQUARES[take.from_square] & _CENTRAL_FILES:
                heat += 0.75
                break

    # Queen harassment & central outpost sacrifice (e.g. Nd5 / Nf5 / Nf4)
    enemy_queens = after.pieces_mask(chess.QUEEN, enemy)
    if new_attacks & enemy_queens & ~old_attacks:
        heat += 0.9
    rel_rank = chess.square_rank(move.to_square) if mover else 7 - chess.square_rank(move.to_square)
    if moved_piece in (chess.KNIGHT, chess.BISHOP) and 3 <= rel_rank <= 5 and (to_mask & (_CENTRAL_FILES | wing_mask)):
        heat += 0.65

    # King flight restriction
    if king_flights(after, enemy).bit_count() < king_flights(board, enemy).bit_count():
        heat += 0.6

    # Bortnyk-style desperado counter-lunge
    if desperado:
        heat += 0.45

    return round(heat, 2)


def _tal_candidates(board, intents, baseline, cancelled):
    """Nominate piece/exchange sacrifices and Bortnyk desperado counter-lunges."""
    hanging = _hanging_own_pieces(board)
    baseline_moves = {line.move for line in baseline}
    enemy_king = board.king(not board.turn)
    if enemy_king is None:
        return ()
    ring_zone = chess.BB_KING_ATTACKS[enemy_king] | _RING_TWO[enemy_king]
    enemy_queens = board.pieces_mask(chess.QUEEN, not board.turn)

    candidates = []
    after = board.copy(stack=False)
    for move, intent in intents.items():
        if cancelled.is_set():
            raise AnalysisInterrupted
        if intent.trade or move.promotion in UNDERPROMOTION_COSTS:
            continue
        after.push(move)
        offers = dict(intent.offers) if intent.offers else tactical_acceptances(board, move, after)
        desperado = False
        if hanging:
            for sq, val in hanging:
                if sq == move.from_square or after.piece_at(sq) is None:
                    continue
                takes = tuple(after.generate_legal_captures(to_mask=chess.BB_SQUARES[sq]))
                if takes:
                    moved_to = chess.BB_SQUARES[move.to_square]
                    attacks = _attacks_mask(after, move.to_square, board.turn)
                    aggressive = (after.is_check() or bool(moved_to & ring_zone)
                                  or bool(attacks & (ring_zone | enemy_queens)))
                    if aggressive:
                        desperado = True
                        for reply in takes:
                            offers.setdefault(reply, val)
        if not offers:
            after.pop()
            continue
        heat = _king_heat(board, move, after, offers, desperado)
        after.pop()
        if heat < 1.4:
            continue
        priority = (heat + 0.45 * intent.strike + (0.25 if desperado else 0.0)
                    + (0.3 if move not in baseline_moves else 0.0))
        candidates.append((priority, heat, desperado, offers, move))

    candidates.sort(key=lambda item: (item[0], item[4].uci()), reverse=True)
    return tuple(candidates[:18])


def _format_score(score, mover):
    pov = score.pov(mover)
    mate = pov.mate()
    if mate is not None:
        return f"مات در {abs(mate)}" if mate > 0 else f"مات حریف در {abs(mate)}"
    val = (pov.score() or 0) / 100
    return f"{val:+.2f}"


def _build_reason(board, after, replies, eval_deep_score, cliff_1, cliff_3, wide_cliff,
                  accept_reply, accept_score, accept_trap, desperado):
    mover = board.turn
    best_def = replies[0]
    best_def_san = after.san(best_def.move)
    parts = []
    if desperado:
        parts.append("حرکت یورشی با رها کردن مهرهٔ زیر حمله برای ایجاد آشوب در حریم شاه.")
    parts.append(
        f"با دفاعِ دقیقِ کامپیوتری ({best_def_san}) ارزیابی {_format_score(eval_deep_score, mover)} است."
    )
    if cliff_1 >= 140 and len(replies) >= 2:
        alt_san = after.san(replies[1].move)
        alt_text = _format_score(replies[1].score, mover)
        parts.append(
            f"اما اگر حریف این تک‌حرکت را نبیند و مثلاً {alt_san} بازی کند، ارزیابی به {alt_text} می‌پرد (پرتگاه {cliff_1 / 100:.1f} پیاده)."
        )
    elif cliff_3 >= 140:
        parts.append(
            f"حتی پس از {best_def_san}، در ادامهٔ حمله حریف دوباره روی پرتگاه دفاعیِ حدود {cliff_3 / 100:.1f} پیاده قرار می‌گیرد."
        )
    elif wide_cliff >= 120:
        parts.append(
            f"حریف در این حمله فقط مسیر دفاعی باریکی دارد و انحراف به شاخه‌های طبیعی حدود {wide_cliff / 100:.1f} پیاده افت دارد."
        )
    if accept_trap >= 170 and accept_reply is not None and accept_score is not None:
        acc_san = after.san(accept_reply)
        acc_text = _format_score(accept_score, mover)
        parts.append(f"پذیرش قربانی با {acc_san} در دام می‌افتد ({acc_text}).")
    return " ".join(parts)


def search_dark_forest(engine, scout, board, baseline, anchor, intents, cancelled, *,
                       detailed=False, deadline=None, survey=None, known_probes=None):
    """Hunt for Tal/Naroditsky/Bortnyk practical dark-forest sacrifices."""
    mover = board.turn
    anchor_pov = anchor.score.pov(mover)
    if (anchor_pov.mate() or 0) > 0:
        return ()
    anchor_cp = anchor_pov.score(mate_score=10000)
    if board.fullmove_number < 6 or not (-165 <= anchor_cp <= 320):
        return ()

    behind = anchor_cp < -50
    sub_deadline = monotonic() + (2.8 if detailed else 1.85)
    if deadline is not None:
        sub_deadline = min(deadline, sub_deadline)
    if _remaining(sub_deadline) < 0.35:
        return ()

    raw_candidates = _tal_candidates(board, intents, baseline, cancelled)
    if not raw_candidates:
        return ()

    meta = {move: (heat, desperado, offers) for _, heat, desperado, offers, move in raw_candidates}
    pool = {line.move: line for line in baseline}
    probed = dict(known_probes or {})
    missing = tuple(move for _, _, _, _, move in raw_candidates if move not in pool and move not in probed)
    probed_missing = set()
    probe_ok = False

    if missing and _remaining(sub_deadline) >= 0.30:
        probe_batch = missing[:14]
        probe_engine = scout if (survey and survey.name and scout is not None) else engine
        try:
            probe_lines = searched(probe_engine, board, probe_batch, min(10, len(probe_batch)),
                                   min(0.34, _remaining(sub_deadline)), cancelled, depth=10)
            if probe_lines:
                probe_ok = True
                probed_missing.update(probe_batch)
                probed.update((line.move, line) for line in probe_lines)
        except (OSError, chess.engine.EngineError):
            pass

    finalists = []
    min_hint = max(-290, anchor_cp - 160) if behind else -240
    max_hint_gap = 160 if behind else 280
    for priority, heat, desperado, offers, move in raw_candidates:
        hint_line = pool.get(move) or probed.get(move)
        if hint_line is None:
            if probe_ok and move in probed_missing:
                continue
            rank_score = -180.0 + 35.0 * priority
        else:
            hint_cp = _cp(hint_line.score, mover)
            if hint_cp < min_hint or (anchor_cp - hint_cp > max_hint_gap):
                continue
            rank_score = hint_cp + 55.0 * heat + (30.0 if desperado else 0.0)
        finalists.append((rank_score, move))
    finalists.sort(key=lambda x: (x[0], x[1].uci()), reverse=True)

    discovered = []
    max_checks = 5 if detailed else 4
    for _, move in finalists[:max_checks]:
        if _remaining(sub_deadline) < 0.25:
            break
        heat, desperado, offers = meta[move]
        after = board.copy(stack=False)
        after.push(move)
        if after.is_game_over():
            continue

        # Ply-1 MultiPV=3 for opponent to detect narrow defensive corridor
        replies = searched(engine, after, None, 3, min(0.32 if detailed else 0.26, _remaining(sub_deadline)),
                           cancelled, depth=15 if detailed else 14)
        if not complete_frame(replies, minimum=11):
            continue
        reply1 = replies[0]
        eval_1_pov = reply1.score.pov(mover)
        if (eval_1_pov.mate() or 0) < 0:
            continue
        eval_1 = eval_1_pov.score(mate_score=10000)
        min_eval_1 = max(-250, anchor_cp - 100) if behind else -180
        max_gap_1 = 100 if behind else 230
        if eval_1 < min_eval_1 or (anchor_cp - eval_1 > max_gap_1):
            continue
        if anchor_cp >= 220 and eval_1 < 110:
            continue

        # Reject giving opponent a free capturing check that leaves us worse
        taken_check = False
        if reply1.move in offers:
            after_take = after.copy(stack=False)
            after_take.push(reply1.move)
            taken_check = after_take.is_check()
        if taken_check and eval_1 < -40:
            continue

        eval_2 = _cp(replies[1].score, mover) if len(replies) >= 2 else eval_1
        eval_3 = _cp(replies[2].score, mover) if len(replies) >= 3 else eval_2
        cliff_1 = max(0, eval_2 - eval_1)
        wide_1 = max(0, eval_3 - eval_1)

        # Check acceptance trap if opponent's best defense declined the sacrifice
        accept_trap = 0
        accept_reply = None
        accept_score = None
        if reply1.move not in offers and offers and _remaining(sub_deadline) >= 0.20:
            acc_lines = searched(engine, after, tuple(offers), 1,
                                 min(0.20, _remaining(sub_deadline)), cancelled, depth=14)
            if acc_lines and acc_lines[0].depth >= 11:
                accept_reply = acc_lines[0].move
                accept_score = acc_lines[0].score
                accept_trap = max(0, _cp(accept_score, mover) - eval_1)

        # Ply-3 Dark Forest Check (2-ply narrow corridor after forced reply)
        cliff_3 = 0
        wide_3 = 0
        eval_deep = eval_1
        eval_deep_score = reply1.score
        pv = (move, *reply1.pv)
        if len(reply1.pv) >= 2 and _remaining(sub_deadline) >= 0.22:
            after_r1 = after.copy(stack=False)
            if after_r1.is_legal(reply1.move):
                after_r1.push(reply1.move)
                followup = reply1.pv[1]
                if not after_r1.is_game_over() and after_r1.is_legal(followup):
                    after_f = after_r1.copy(stack=False)
                    after_f.push(followup)
                    if not after_f.is_game_over():
                        r3 = searched(engine, after_f, None, 3,
                                      min(0.24 if detailed else 0.20, _remaining(sub_deadline)),
                                      cancelled, depth=14 if detailed else 13)
                        if complete_frame(r3, minimum=10):
                            e3_1 = _cp(r3[0].score, mover)
                            e3_2 = _cp(r3[1].score, mover) if len(r3) >= 2 else e3_1
                            e3_3 = _cp(r3[2].score, mover) if len(r3) >= 3 else e3_2
                            cliff_3 = max(0, e3_2 - e3_1)
                            wide_3 = max(0, e3_3 - e3_1)
                            if e3_1 < eval_deep:
                                eval_deep = e3_1
                                eval_deep_score = r3[0].score
                            pv = (move, reply1.move, followup, *r3[0].pv)

        # Dynamic cliff-backed Dark Forest qualification gates
        effective_cliff = max(cliff_1, cliff_3)
        wide_cliff = max(wide_1, wide_3)
        two_ply_hell = cliff_1 >= 75 and cliff_3 >= 75
        extreme_forest = effective_cliff >= 220 or two_ply_hell
        sound_storm = eval_deep >= -45 and (anchor_cp - eval_deep) <= 75 and heat >= 3.0 and (
            effective_cliff >= 80 or wide_cliff >= 120
        )

        if behind:
            min_eval = max(-240, anchor_cp - 70)
            max_gap = 70
        else:
            min_eval = -170 if extreme_forest else -135
            max_gap = 220 if extreme_forest else 180
        gap = anchor_cp - eval_deep
        if eval_deep < min_eval or gap > max_gap:
            continue
        if anchor_cp >= 220 and eval_deep < 120:
            continue

        poisonous = (
            effective_cliff >= 140
            or accept_trap >= 170
            or two_ply_hell
            or (wide_cliff >= 200 and heat >= 2.2)
            or sound_storm
        )
        if not poisonous:
            continue

        tal_score = (
            eval_deep
            + 0.55 * min(450, effective_cliff)
            + 0.35 * min(400, accept_trap)
            + 60.0 * heat
            + (120.0 if two_ply_hell else 0.0)
        )

        shown_acc = accept_reply if accept_reply is not None else (
            reply1.move if reply1.move in offers else next(iter(offers))
        )
        victim = after.piece_type_at(shown_acc.to_square)
        evidence = (SacrificeEvidence(victim, after.san(shown_acc), offers.get(shown_acc, 150))
                    if victim in _HEAVY_OR_MINOR else None)

        cand = chess.engine.PovScore(eval_deep_score.pov(mover), mover)
        measured = Candidate(move, cand, pv, max(13, reply1.depth + 1))
        base_review = review_played_move(board, anchor, measured)
        if eval_deep >= -30 and gap <= 70 and evidence is not None:
            label = "Brilliant"
        elif base_review.label in ("Mistake", "Blunder"):
            label = "Inaccuracy"
        else:
            label = base_review.label

        if desperado:
            role = "جادوی تال · یورش بی‌محابا"
        elif accept_trap >= 170 and accept_trap > effective_cliff:
            role = "جادوی تال · دام پذیرش"
        else:
            role = "جادوی تال · پرتگاه دفاعی"

        reason = _build_reason(
            board, after, replies, eval_deep_score, cliff_1, cliff_3, wide_cliff,
            accept_reply, accept_score, accept_trap, desperado,
        )
        review = MoveReview(
            move=move, san=board.san(move), label=label, reason=reason,
            score=cand, pv=pv, depth=measured.depth, loss=base_review.loss,
            is_best=move == anchor.move, sacrifice=evidence,
        )
        demand = MoveDemand(role, reason, Skill.ADVANCED, min(9, max(5, len(pv))))
        discovered.append(DarkForestOption(
            review=review, role=role, reason=reason, demand=demand,
            tal_score=round(tal_score, 1), cliff_cp=effective_cliff,
            accept_trap_cp=accept_trap, king_heat=heat, desperado=desperado,
        ))

    discovered.sort(key=lambda opt: (opt.tal_score, opt.cliff_cp, opt.accept_trap_cp), reverse=True)
    return tuple(discovered[:2])
