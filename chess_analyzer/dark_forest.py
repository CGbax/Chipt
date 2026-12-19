"""Wizard of Riga (Dark Forest) sacrifice hunter for INITIATIVE_PLAN.

Discovers practical, intuitive piece and exchange sacrifices (Tal / Naroditsky /
Bortnyk style) that may sit outside Stockfish's top lines or carry a slight
objective cost against cold computer defense, using five human-centered pillars:
1. Tal king-zone numerical superiority & stranded enemy spectator pieces
2. Tal counter-intuitive / quiet-move-only computer defense detection
3. Naroditsky exchange-sacrifice & pawn-shield structural compensation
4. Bortnyk desperado momentum & defender cliff asymmetry (ply-1 / ply-3)
5. Independent Berserk arbiter (engine-blindness & dynamic optimism signal)
"""

from dataclasses import dataclass
from time import monotonic

import chess
import chess.engine

from .coach import MIN_REVIEW_DEPTH, MoveReview, SacrificeEvidence, review_played_move
from .creative_search import complete_frame, searched
from .engine import AnalysisInterrupted, Candidate, EngineUnavailable
from .practice import PIECE_VALUES, MoveDemand, Skill, king_flights
from .sacrifice_motifs import detect_sacrifice_motif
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
    berserk_fooled: bool = False
    quiet_defense: bool = False
    structural_score: float = 0.0


def _remaining(deadline):
    return max(0.0, deadline - monotonic()) if deadline is not None else 10.0


def _cp(score, color):
    return score.pov(color).score(mate_score=10000)


def _king_wing_files(king_sq):
    kf = chess.square_file(king_sq)
    mask = 0
    for f in range(max(0, kf - 1), min(7, kf + 1) + 1):
        mask |= chess.BB_FILES[f]
    return mask


def _attacks_mask(board, square, color):
    return board.attackers_mask(color, square)


def _hanging_own_pieces(board):
    mover = board.turn
    enemy = not mover
    hanging = set()
    for ptype in _HEAVY_OR_MINOR:
        val = PIECE_VALUES[ptype]
        for sq in board.pieces(ptype, mover):
            attackers = _attacks_mask(board, sq, enemy)
            if not attackers:
                continue
            defenders = _attacks_mask(board, sq, mover)
            if not defenders:
                hanging.add(sq)
                continue
            min_att = min(PIECE_VALUES.get(board.piece_type_at(a), 1000) for a in chess.SquareSet(attackers))
            if min_att < val:
                hanging.add(sq)
    return hanging


def _desperado_offers(board, after, hanging_before, move):
    """Capture replies against a piece left hanging before `move` (Bortnyk desperado)."""
    if not hanging_before or move.from_square in hanging_before:
        return {}
    mover = board.turn
    offers = {}
    for cap in after.generate_legal_captures():
        sq = cap.to_square
        if sq not in hanging_before:
            continue
        victim = after.piece_at(sq)
        if not victim or victim.color != mover or victim.piece_type not in _HEAVY_OR_MINOR:
            continue
        victim_val = PIECE_VALUES[victim.piece_type]
        attacker_type = after.piece_type_at(cap.from_square)
        attacker_val = PIECE_VALUES.get(attacker_type, 1000)
        defended = bool(_attacks_mask(after, sq, mover))
        net = victim_val - attacker_val if defended else victim_val
        if net >= 135:
            offers[cap] = net
    return offers


def _king_zone_balance(board, after, mover):
    """Pillar 1 (Tal): local king-zone superiority and stranded enemy spectators."""
    enemy = not mover
    ek = after.king(enemy)
    if ek is None:
        return 0, 0, 0, 0.0
    ring1 = chess.BB_KING_ATTACKS[ek] | chess.BB_SQUARES[ek]
    ring2 = ring1 | _RING_TWO[ek]
    wing = _king_wing_files(ek)

    attackers = 0
    for ptype in _HEAVY_OR_MINOR:
        for sq in after.pieces(ptype, mover):
            if (after.attacks_mask(sq) & ring2) or chess.square_distance(sq, ek) <= 3:
                attackers += 2 if ptype == chess.QUEEN else 1

    defenders = 0
    spectators = 0
    for ptype in _HEAVY_OR_MINOR:
        for sq in after.pieces(ptype, enemy):
            if (after.attacks_mask(sq) & ring2) or chess.square_distance(sq, ek) <= 2:
                defenders += 2 if ptype == chess.QUEEN else 1
            elif chess.square_distance(sq, ek) >= 4:
                spectators += 1

    shield_rank = chess.square_rank(ek) + (-1 if enemy == chess.BLACK else 1)
    shield_pawns = 0
    if 0 <= shield_rank <= 7:
        for sq in chess.SquareSet(after.pawns & after.occupied_co[enemy] & wing):
            if abs(chess.square_rank(sq) - shield_rank) <= 1:
                shield_pawns += 1
    exposure = max(0.0, 2.5 - shield_pawns) * 0.55
    if chess.BB_SQUARES[ek] & _CENTRAL_FILES:
        exposure += 0.9
    if not after.has_castling_rights(enemy) and chess.square_file(ek) in (3, 4):
        exposure += 0.5
    return attackers, defenders, spectators, exposure


def _naroditsky_structure(board, move, after, offers, mover):
    """Pillar 3 (Naroditsky): exchange-sac compensation, shield shattering & outposts."""
    enemy = not mover
    ek = after.king(enemy)
    rook_for_minor = (
        board.piece_type_at(move.from_square) == chess.ROOK
        and board.piece_type_at(move.to_square) in (chess.KNIGHT, chess.BISHOP)
        and any(cap.to_square == move.to_square for cap in offers)
    )
    is_exchange = rook_for_minor or any(
        after.piece_type_at(cap.to_square) == chess.ROOK
        and after.piece_type_at(cap.from_square) in (chess.KNIGHT, chess.BISHOP)
        for cap in offers
    )
    score = 0.0
    if ek is None:
        return is_exchange, score

    wing = _king_wing_files(ek)
    before_shield = bin(board.pawns & board.occupied_co[enemy] & wing).count("1")
    after_shield = bin(after.pawns & after.occupied_co[enemy] & wing).count("1")
    if after_shield < before_shield:
        score += 1.35 * (before_shield - after_shield)

    heavy_sq = after.pieces(chess.ROOK, mover) | after.pieces(chess.QUEEN, mover)
    enemy_pawns = after.pawns & after.occupied_co[enemy]
    own_pawns = after.pawns & after.occupied_co[mover]
    open_king_files = 0
    for f in range(max(0, chess.square_file(ek) - 1), min(7, chess.square_file(ek) + 1) + 1):
        fmask = chess.BB_FILES[f]
        if not (own_pawns & fmask) and (heavy_sq & fmask):
            open_king_files += 1
        elif not (enemy_pawns & fmask) and not (own_pawns & fmask):
            open_king_files += 0.5
    score += min(2.0, open_king_files * 0.7)

    moved_type = after.piece_type_at(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    deep = (to_rank >= 4) if mover == chess.WHITE else (to_rank <= 3)
    if moved_type in (chess.KNIGHT, chess.BISHOP) and deep:
        if chess.square_distance(move.to_square, ek) <= 3:
            score += 0.9
        if not (board.pawns & board.occupied_co[enemy] & chess.BB_KING_ATTACKS[move.to_square]):
            score += 0.45

    if is_exchange:
        score += 0.65
    return is_exchange, round(score, 2)


def _is_quiet_computer_defense(position, reply_move, offers=None):
    """Pillar 2 (Tal): detect cold, non-capture, non-check engine-only defenses."""
    if reply_move is None or not position.is_legal(reply_move):
        return False
    if position.is_capture(reply_move) or position.gives_check(reply_move):
        return False
    if offers and reply_move in offers:
        return False
    return True


def _king_heat(board, move, after, offers, desperado):
    mover = board.turn
    enemy = not mover
    ek = after.king(enemy)
    if ek is None:
        return 0.0
    ring1 = chess.BB_KING_ATTACKS[ek]
    ring2 = _RING_TWO[ek]
    wing = _king_wing_files(ek)
    heat = 0.0

    if after.is_check():
        heat += 1.65
    dist = chess.square_distance(move.to_square, ek)
    if dist <= 1:
        heat += 1.5
    elif dist == 2:
        heat += 1.0
    elif dist == 3:
        heat += 0.45

    moved_attacks = after.attacks_mask(move.to_square)
    if moved_attacks & ring1:
        heat += 1.15
    elif moved_attacks & ring2:
        heat += 0.55

    if board.is_capture(move):
        cap_sq = move.to_square
        if board.piece_type_at(cap_sq) == chess.PAWN and (chess.BB_SQUARES[cap_sq] & wing):
            heat += 1.55
        elif chess.square_distance(cap_sq, ek) <= 2:
            heat += 1.05

    attackers, defenders, spectators, exposure = _king_zone_balance(board, after, mover)
    heat += min(2.4, attackers * 0.45)
    if attackers > defenders:
        heat += min(1.3, (attackers - defenders) * 0.4)
    if spectators >= 2:
        heat += 0.55
    heat += min(1.2, exposure * 0.6)

    flights_before = king_flights(board, enemy)
    flights_after = king_flights(after, enemy)
    if flights_after < flights_before:
        heat += 0.55

    if chess.BB_SQUARES[move.to_square] & (_CENTRAL_FILES | wing):
        if board.piece_type_at(move.from_square) in (chess.KNIGHT, chess.BISHOP, chess.QUEEN):
            heat += 0.35

    if desperado:
        heat += 0.45

    return round(heat, 2)


def _tal_candidates(board, intents, baseline, cancelled):
    """Strictly genuine piece and exchange sacrifices (plus desperado counter-lunges)."""
    if board.is_game_over():
        return ()
    baseline_moves = {line.move for line in baseline}
    hanging_before = _hanging_own_pieces(board)
    candidates = []

    for move, intent in intents.items():
        if cancelled.is_set():
            raise AnalysisInterrupted
        if not board.is_legal(move):
            continue
        piece = board.piece_type_at(move.from_square)
        if piece == chess.KING:
            continue

        after = board.copy(stack=False)
        after.push(move)
        offers = dict(intent.offers or tactical_acceptances(board, move, after))
        desp_offers = _desperado_offers(board, after, hanging_before, move)
        desperado = bool(desp_offers)
        if desp_offers:
            for k, v in desp_offers.items():
                offers.setdefault(k, v)
        if not offers:
            continue
        if max(offers.values()) < 135:
            continue

        motif = getattr(intent, "motif", None) or detect_sacrifice_motif(board, move, after, offers)
        if board.fullmove_number < 6 and (motif is None or motif.score < 3):
            continue
        heat = _king_heat(board, move, after, offers, desperado)
        is_exchange, struct_score = _naroditsky_structure(board, move, after, offers, board.turn)
        if desperado:
            if heat < 1.75:
                continue
        elif heat < 1.85 and not (is_exchange and struct_score >= 1.8) and not (motif and motif.score >= 3 and heat >= 1.45):
            continue

        priority = (
            heat
            + 0.45 * intent.strike
            + 0.35 * struct_score
            + (0.65 * motif.score if motif else 0.0)
            + (0.25 if desperado else 0.0)
            + (0.3 if move not in baseline_moves else 0.0)
        )
        candidates.append((priority, heat, desperado, offers, move))

    candidates.sort(key=lambda item: (item[0], item[4].uci()), reverse=True)
    return tuple(candidates[:14])


def _berserk_arbiter(scout, after, mover, sf_replies, offers, eval_deep, accept_trap_cp, remaining, cancelled,
                     *, engine=None):
    """Pillar 5: Ask Berserk independently and verify its reply directly against Stockfish."""
    if scout is None or remaining < 0.25 or after.is_game_over():
        return False, 0, "", None
    legal_count = after.legal_moves.count()
    if legal_count == 0:
        return False, 0, "", None
    try:
        b_lines = scout.analyse(
            after,
            depth=11,
            multipv=min(2, legal_count),
            time_limit=min(0.22, remaining),
            cancel_event=cancelled,
        )
    except (OSError, EngineUnavailable, chess.engine.EngineError, AttributeError):
        return False, 0, "", None
    if not b_lines:
        return False, 0, "", None

    b_best = b_lines[0]
    b_cp = _cp(b_best.score, mover)
    optimism = b_cp - eval_deep
    b_san = after.san(b_best.move) if after.is_legal(b_best.move) else ""

    sf_best = sf_replies[0].move
    sf_eval_1 = _cp(sf_replies[0].score, mover)
    sf_by_move = {r.move: _cp(r.score, mover) for r in sf_replies}
    fooled = False
    if b_best.move != sf_best and after.is_legal(b_best.move):
        if b_best.move in sf_by_move:
            fooled = (sf_by_move[b_best.move] - sf_eval_1) >= 85
        elif engine is not None and remaining >= 0.35:
            sf_depth = sf_replies[0].depth
            if sf_depth >= MIN_REVIEW_DEPTH:
                try:
                    checked = searched(
                        engine, after, (b_best.move,), 1,
                        min(0.24, remaining - 0.10), cancelled, depth=sf_depth,
                    )
                    if (checked and checked[0].depth >= MIN_REVIEW_DEPTH
                            and abs(checked[0].depth - sf_depth) <= 1):
                        fooled = (_cp(checked[0].score, mover) - sf_eval_1) >= 85
                except (OSError, EngineUnavailable, chess.engine.EngineError):
                    fooled = False

    return fooled, optimism, b_san, b_cp


def _format_pov_persian(cp_val):
    if abs(cp_val) >= 9000:
        return "مات به سود شما" if cp_val > 0 else "مات به سود حریف"
    if cp_val >= 30:
        return f"+{cp_val / 100:.2f} به سود شما"
    if cp_val <= -30:
        return f"{abs(cp_val) / 100:.2f} پیاده به سود حریف"
    return f"برابر ({cp_val / 100:+.2f})"


def _build_reason(
    board,
    after,
    replies,
    eval_deep_cp,
    cliff_1,
    cliff_3,
    wide_cliff,
    accept_trap_cp,
    accept_move,
    desperado,
    quiet_1,
    quiet_3,
    is_exchange,
    berserk_fooled,
    berserk_optimism,
    berserk_reply_san,
    berserk_nominated,
    spectators,
):
    mover = board.turn
    best_def = replies[0]
    best_san = after.san(best_def.move)
    parts = []

    if desperado:
        parts.append("یورش بی‌محابا (بورتنیک): مهرهٔ زیر ضرب رها می‌شود تا حریم شاه حریف در آشوب بیفتد.")
    elif is_exchange:
        parts.append("قربانی کیفیت (نارودیتسکی): تخریب ساختار و گشودن خطوط حیاتی علیه شاه حریف.")
    elif spectators >= 2:
        parts.append("برتری عددی تال در جناح شاه در حالی که مهره‌های حریف در جناح مقابل جا مانده‌اند.")

    if quiet_1:
        parts.append(f"ارزیابی عینی موتور (وابسته به تک‌دفاعِ آرامِ {best_san}): {_format_pov_persian(eval_deep_cp)}.")
    else:
        parts.append(f"ارزیابی عینی موتور با دفاعِ دقیق ({best_san}): {_format_pov_persian(eval_deep_cp)}.")

    if accept_trap_cp >= 115 and accept_move is not None and accept_move != best_def.move:
        acc_san = after.san(accept_move)
        parts.append(f"اگر حریف قربانی را بپذیرد ({acc_san})، افت {accept_trap_cp / 100:.1f} پیاده‌ای می‌خورد و حمله کوبنده می‌شود.")
    elif len(replies) >= 2 and cliff_1 >= 100:
        second = replies[1]
        sec_san = after.san(second.move)
        sec_cp = _cp(second.score, mover)
        parts.append(
            f"اگر حریف این تک‌دفاع را نبیند و مثلاً {sec_san} بازی کند، وضعیت به {_format_pov_persian(sec_cp)} می‌پرد (پرتگاه {cliff_1 / 100:.1f} پیاده)."
        )
    elif cliff_3 >= 110:
        suffix = " با یک دفاع آرام غیرشهودی" if quiet_3 else ""
        parts.append(f"در ادامهٔ خط (پلای ۳) حریف دوباره روی پرتگاه دفاعی {cliff_3 / 100:.1f} پیاده‌ای{suffix} گیر می‌افتد.")
    elif wide_cliff >= 150:
        parts.append(f"فقط یک راه دفاعی باریک وجود دارد و کوچک‌ترین لغزش حریف را در پرتگاه {wide_cliff / 100:.1f} پیاده‌ای می‌اندازد.")

    if berserk_fooled and berserk_reply_san:
        parts.append(f"تأیید برزرک: حتی موتور برزرک هم فریب خورد و {berserk_reply_san} بازی کرد.")
    elif berserk_optimism >= 65:
        parts.append(f"موتور برزرک جبران پویا را +{berserk_optimism / 100:.2f} پیاده بهتر از استاک‌فیش می‌بیند.")
    elif berserk_nominated:
        parts.append("موتور برزرک نیز این قربانی را در میان خط‌های برتر موقعیت پیشنهاد کرده است.")

    return " ".join(parts)


def search_dark_forest(
    engine,
    scout,
    board,
    baseline,
    anchor,
    intents,
    cancelled,
    *,
    detailed=False,
    deadline=None,
    survey=None,
    known_probes=None,
):
    """Search for practical Tal/Naroditsky/Bortnyk piece & exchange sacrifices."""
    if cancelled.is_set():
        raise AnalysisInterrupted
    if board.is_game_over() or not baseline:
        return ()

    mover = board.turn
    anchor_pov = anchor.score.pov(mover)
    if anchor_pov.is_mate():
        return ()
    anchor_cp = anchor_pov.score(mate_score=10000)
    if board.fullmove_number < 4 or not (-165 <= anchor_cp <= 320):
        return ()

    behind = anchor_cp < -50
    sub_deadline = monotonic() + (3.0 if detailed else 1.75)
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
    has_berserk = bool(scout is not None and survey and survey.name)
    survey_moves = {line.move for line in survey.lines} if survey and survey.name else set()

    if missing and _remaining(sub_deadline) >= 0.30:
        probe_batch = missing
        probe_engine = scout if has_berserk else engine
        try:
            probe_lines = searched(
                probe_engine,
                board,
                probe_batch,
                min(10, len(probe_batch)),
                min(0.36, _remaining(sub_deadline)),
                cancelled,
                depth=10,
            )
            if probe_lines:
                probe_ok = True
                probed_missing.update(probe_batch)
                probed.update((line.move, line) for line in probe_lines)
        except (OSError, EngineUnavailable, chess.engine.EngineError):
            pass

    finalists = []
    min_hint = max(-290, anchor_cp - 165) if behind else -265
    max_hint_gap = 165 if behind else 305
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
    # Several attacking moves may all leave the same piece en prise.
    # Check the strongest fresh sacrifice while there is still time for
    # a full reply search. The acceptance and score limits below are unchanged.
    for index, (_, move) in enumerate(finalists):
        _, desperado, offers = meta[move]
        if not desperado and any(capture.to_square == move.to_square for capture in offers):
            finalists.insert(0, finalists.pop(index))
            break

    results = []
    max_checks = 5 if detailed else 4
    for _, move in finalists[:max_checks]:
        if cancelled.is_set():
            raise AnalysisInterrupted
        if _remaining(sub_deadline) < 0.28:
            break

        heat, desperado, offers = meta[move]
        after = board.copy(stack=False)
        after.push(move)
        intent_obj = intents.get(move)
        motif = getattr(intent_obj, "motif", None) or detect_sacrifice_motif(board, move, after, offers)
        if after.is_game_over():
            continue

        legal_replies = after.legal_moves.count()
        if legal_replies == 0:
            continue

        try:
            replies = engine.analyse(
                after,
                depth=15 if detailed else 14,
                multipv=min(3, legal_replies),
                time_limit=min(0.55 if detailed else 0.42, _remaining(sub_deadline)),
                cancel_event=cancelled,
            )
        except (OSError, EngineUnavailable, chess.engine.EngineError):
            continue
        if not replies:
            continue

        eval_1_pov = replies[0].score.pov(mover)
        if eval_1_pov.is_mate() and (eval_1_pov.mate() or 0) < 0:
            continue
        eval_1 = eval_1_pov.score(mate_score=10000)
        min_eval_1 = max(-250, anchor_cp - 105) if behind else -220
        max_gap_1 = 105 if behind else 265
        if eval_1 < min_eval_1 or (anchor_cp - eval_1 > max_gap_1):
            continue

        eval_2 = _cp(replies[1].score, mover) if len(replies) >= 2 else eval_1
        eval_3 = _cp(replies[2].score, mover) if len(replies) >= 3 else eval_2
        cliff_1 = max(0, eval_2 - eval_1)
        wide_cliff = max(0, eval_3 - eval_1)

        accept_trap_cp = 0
        accept_move = None
        any_offer_in_replies = False
        for r in replies:
            if r.move in offers:
                any_offer_in_replies = True
                diff = _cp(r.score, mover) - eval_1
                if diff > accept_trap_cp:
                    accept_trap_cp = diff
                    accept_move = r.move
        if (not any_offer_in_replies and motif is not None and motif.score >= 3
                and cliff_1 < 125 and offers and _remaining(sub_deadline) >= 0.40):
            top_take = max(offers, key=lambda m: offers[m])
            try:
                taken_eval = searched(engine, after, (top_take,), 1, min(0.24, _remaining(sub_deadline)),
                                      cancelled, depth=13)
                if taken_eval:
                    diff = _cp(taken_eval[0].score, mover) - eval_1
                    if diff > accept_trap_cp:
                        accept_trap_cp = diff
                        accept_move = top_take
            except (OSError, EngineUnavailable, chess.engine.EngineError):
                pass

        attackers, defenders, spectators, exposure = _king_zone_balance(board, after, mover)
        king_superiority = max(0.0, float(attackers - defenders)) + (0.75 if spectators >= 2 else 0.0)
        is_exchange, struct_score = _naroditsky_structure(board, move, after, offers, mover)

        quiet_1 = _is_quiet_computer_defense(after, replies[0].move, offers) and (cliff_1 >= 95 or wide_cliff >= 140)
        quiet_3 = False

        cliff_3 = 0
        eval_deep = eval_1
        eval_deep_score = replies[0].score
        pv_tail = replies[0].pv
        if len(pv_tail) >= 2 and _remaining(sub_deadline) >= 0.25:
            after_def = after.copy(stack=False)
            if after_def.is_legal(pv_tail[0]):
                after_def.push(pv_tail[0])
                if after_def.is_legal(pv_tail[1]):
                    after_def.push(pv_tail[1])
                    if not after_def.is_game_over() and after_def.legal_moves.count() >= 2:
                        try:
                            r3 = engine.analyse(
                                after_def,
                                depth=14 if detailed else 13,
                                multipv=min(3, after_def.legal_moves.count()),
                                time_limit=min(0.42 if detailed else 0.30, _remaining(sub_deadline)),
                                cancel_event=cancelled,
                            )
                            if r3:
                                e3_1 = _cp(r3[0].score, mover)
                                e3_2 = _cp(r3[1].score, mover) if len(r3) >= 2 else e3_1
                                cliff_3 = max(0, e3_2 - e3_1)
                                eval_deep = min(eval_1, e3_1) if e3_1 < eval_1 else e3_1
                                if e3_1 < eval_1:
                                    eval_deep_score = r3[0].score
                                if _is_quiet_computer_defense(after_def, r3[0].move) and cliff_3 >= 95:
                                    quiet_3 = True
                        except (OSError, EngineUnavailable, chess.engine.EngineError):
                            pass

        quiet_defense = quiet_1 or quiet_3

        berserk_fooled, berserk_optimism, berserk_reply_san, berserk_cp = (False, 0, "", None)
        if has_berserk and _remaining(sub_deadline) >= 0.25:
            berserk_fooled, berserk_optimism, berserk_reply_san, berserk_cp = _berserk_arbiter(
                scout, after, mover, replies, offers, eval_deep, accept_trap_cp, _remaining(sub_deadline), cancelled,
                engine=engine,
            )

        if (
            berserk_cp is not None
            and not berserk_fooled
            and berserk_cp <= -210
            and cliff_1 < 110
            and cliff_3 < 110
            and accept_trap_cp < 110
        ):
            continue

        poisonous = (
            cliff_1 >= 125
            or (cliff_3 >= 115 and cliff_1 >= 75)
            or accept_trap_cp >= 115
            or (wide_cliff >= 165 and (quiet_defense or king_superiority >= 1.5))
            or (berserk_fooled and (cliff_1 >= 85 or accept_trap_cp >= 80))
            or (is_exchange and struct_score >= 2.0 and (cliff_1 >= 85 or wide_cliff >= 120 or berserk_optimism >= 60))
        )
        if not poisonous:
            continue

        extreme_forest = (
            cliff_1 >= 220
            or accept_trap_cp >= 220
            or (cliff_1 >= 140 and cliff_3 >= 120)
            or berserk_fooled
        )
        deep_tal_magic = berserk_fooled or (quiet_defense and cliff_1 >= 180 and king_superiority >= 1.5)
        if behind:
            max_gap = 95 if berserk_fooled else 75
            min_eval = max(-240, anchor_cp - max_gap)
        else:
            min_eval = -210 if deep_tal_magic else (-175 if extreme_forest else -140)
            max_gap = 255 if deep_tal_magic else (225 if extreme_forest else 185)
        gap = anchor_cp - eval_deep
        if eval_deep < min_eval or gap > max_gap:
            continue

        berserk_nominated = move in survey_moves
        tal_score = (
            0.85 * cliff_1
            + (35.0 if berserk_nominated else 0.0)
            + 0.55 * cliff_3
            + 0.45 * wide_cliff
            + 0.85 * accept_trap_cp
            + 28.0 * heat
            + 22.0 * king_superiority
            + 24.0 * struct_score
            + (40.0 * motif.score if motif else 0.0)
            + (65.0 if quiet_defense else 0.0)
            + (45.0 if desperado else 0.0)
            + (115.0 if berserk_fooled else 0.0)
            + (min(90.0, berserk_optimism * 0.65) if berserk_optimism >= 50 else 0.0)
            - 0.70 * max(0, gap)
        )

        full_pv = (move, *pv_tail)
        cand = Candidate(move, eval_deep_score, full_pv, max(14, replies[0].depth + 1))
        base_review = review_played_move(board, anchor, cand)
        if base_review.label == "Blunder":
            continue

        best_offer_move = max(offers, key=lambda m: offers[m])
        material_cost = offers[best_offer_move]
        piece_type = board.piece_type_at(move.from_square) or chess.KNIGHT
        evidence = SacrificeEvidence(piece_type, after.san(best_offer_move), material_cost)

        if berserk_fooled:
            role = "جادوی تال · برزرک هم فریب خورد"
        elif desperado:
            role = "جادوی تال · یورش بی‌محابا"
        elif is_exchange and struct_score >= 1.8:
            role = "جادوی تال · قربانی کیفیت پوزیسیونی"
        elif accept_trap_cp >= 150:
            role = "جادوی تال · تلهٔ پذیرش قربانی"
        else:
            role = "جادوی تال · پرتگاه دفاعی"

        reason = _build_reason(
            board,
            after,
            replies,
            eval_deep,
            cliff_1,
            cliff_3,
            wide_cliff,
            accept_trap_cp,
            accept_move,
            desperado,
            quiet_1,
            quiet_3,
            is_exchange,
            berserk_fooled,
            berserk_optimism,
            berserk_reply_san,
            berserk_nominated,
            spectators,
        )
        if motif and motif.title not in reason:
            reason = f"{motif.title}: {motif.reason} {reason}"
        # Preserve Stockfish's honest objective grade alongside the practical trap role.
        label = base_review.label
        review = MoveReview(
            move=move,
            san=board.san(move),
            label=label,
            reason=reason,
            score=eval_deep_score,
            pv=full_pv,
            depth=cand.depth,
            loss=base_review.loss,
            is_best=move == anchor.move,
            is_practical=False,
            practical_reason="",
            sacrifice=evidence,
            chain=None,
        )
        demand = MoveDemand(role, reason, Skill.ADVANCED, 5, True)
        results.append(
            DarkForestOption(
                review=review,
                role=role,
                reason=reason,
                demand=demand,
                tal_score=round(tal_score, 1),
                cliff_cp=max(cliff_1, cliff_3),
                accept_trap_cp=accept_trap_cp,
                king_heat=heat,
                desperado=desperado,
                berserk_fooled=berserk_fooled,
                quiet_defense=quiet_defense,
                structural_score=struct_score,
            )
        )

    results.sort(key=lambda item: item.tal_score, reverse=True)
    return tuple(results[:2])
