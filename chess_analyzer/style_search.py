"""Find and verify direct sacrifices, preparations and thematic opening moves."""

from dataclasses import dataclass, replace
from time import monotonic

import chess
import chess.engine

from .check_pressure import INITIATIVE_PLAN
from .coach import PRACTICE_GRADES, MoveReview, drop_special_grade, review_played_move
from .creative_search import (ContinuationHint, complete_frame, join_line as _join, plan_quality,
                             searched as _searched)
from .engine import AnalysisInterrupted, Candidate, EngineUnavailable, ScoutLines, scout_lines
from .initiative_book import BookLine, opening_lines, opening_priority
from .initiative_features import FeatureExtractor
from .initiative_model import initiative_scores
from .practice import MoveDemand, Skill, material, practice_level
from .sacrifice_motifs import SacrificeMotif, detect_sacrifice_motif
from .sacrifice_plans import UNDERPROMOTION_COSTS, sacrifice_plan, tactical_acceptances
from .dark_forest import search_dark_forest
from .sacrifice_verification import proven_sacrifice_mate, verify_sacrifice


@dataclass(frozen=True, slots=True)
class PlanOption:
    review: MoveReview
    role: str
    reason: str
    demand: MoveDemand
    tier: int
    weight: float
    nominated: bool = False
    continuation: bool = False
    tested_replies: int = 0
    sustained_replies: int = 0
    sacrifice_ply: int | None = None
    book_line: BookLine | None = None
    conditional: bool = False
    control: Candidate | None = None
    counterintuitive: bool = False
    surprise_cp: int = 0
    speculative: bool = False
    cliff_cp: int = 0
    accept_trap_cp: int = 0
    berserk_fooled: bool = False
    elo_matched: bool = False


@dataclass(frozen=True, slots=True)
class PlanReport:
    plan: str
    options: tuple[PlanOption, ...]
    survey: ScoutLines = ScoutLines()
    refuted: frozenset[chess.Move] = frozenset()
    detailed: bool = False
    target_elo: int | None = None

    @property
    def has_scout(self):
        return bool(self.survey.name)


_WINNING_TACTIC = 3
_STRIKE_SIGNALS = ("king_ring1_delta", "forcing_check_narrow", "exchange_sac_compensation", "pin_xray_king_queen")


@dataclass(frozen=True, slots=True)
class _Intent:
    offers: dict
    strike: float
    check: bool
    setup: float = 0
    sharp: bool = False
    trade: bool = False
    motif: SacrificeMotif | None = None


def _anchor_cp(board, line):
    return line.score.pov(board.turn).score(mate_score=10000)


def _intentions(board, cancelled, *, anchor_cp=0):
    extractor = FeatureExtractor(board)
    after = board.copy(stack=False)
    intentions = {}
    for move in board.legal_moves:
        if cancelled.is_set():
            raise AnalysisInterrupted
        features = extractor.features(move, anchor_cp=anchor_cp)
        setup, strike, _ = initiative_scores(features)
        after.push(move)
        offers = tactical_acceptances(board, move, after) if features["direct_offer_magnitude"] else {}
        motif = detect_sacrifice_motif(board, move, after, offers)
        intentions[move] = _Intent(
            offers,
            strike + (0.45 * motif.score if motif else 0.0),
            after.is_check(),
            setup + (0.20 * motif.score if motif else 0.0),
            any(features[name] > 0 for name in _STRIKE_SIGNALS) or (motif is not None and motif.score >= 3),
            bool(features["anti_queen_trade"] or features["anti_sterile_trade"]),
            motif,
        )
        after.pop()
    return intentions


def _direct_moves(intents):
    return tuple(sorted((move for move, intent in intents.items() if intent.offers or move.promotion in UNDERPROMOTION_COSTS),
                        key=lambda move: (move.promotion in UNDERPROMOTION_COSTS,
                                          intents[move].motif.score if intents[move].motif else 0,
                                          intents[move].strike,
                                          intents[move].check, max(intents[move].offers.values(), default=0)),
                        reverse=True))


def _quality(board, anchor, line, *, offer=False, setup=False):
    return plan_quality(board, anchor.score.pov(board.turn), line.score.pov(board.turn), offer=offer, setup=setup)


def _ordinary(board, control, line):
    review = review_played_move(board, control, line)
    return drop_special_grade(review) if review.label == "Brilliant" else review


def _has_attacking_potential(board):
    pieces = board.occupied_co[board.turn] & ~(board.pawns | board.kings)
    return bool(pieces & board.queens) or pieces.bit_count() >= 2


def _tactical_conversion(board, line, after, defended):
    score = line.score.pov(board.turn)
    mate = score.mate() or 0
    if after.is_checkmate() or mate > 0:
        reason = "این حرکت روی صفحه مات می‌کند." if after.is_checkmate() else (
            f"استاک‌فیش در ادامهٔ این حرکت مات در {mate} را پیدا کرده است.")
        return "ادامهٔ مات‌ساز", reason
    if score < chess.engine.Cp(150) or not board.is_capture(line.move):
        return None
    gain = material(defended, board.turn) - material(board, board.turn)
    recapture = any(after.generate_legal_captures(to_mask=chess.BB_SQUARES[line.move.to_square]))
    if gain >= 100 or not recapture:
        reason = (f"در خط بررسی‌شده، این زدن حدود {gain / 100:g} پیاده سود مادی پس از پاسخ حریف دارد."
                  if gain >= 100 else "مهرهٔ حریف گرفته می‌شود و بازپس‌گیری فوری روی همان خانه وجود ندارد.")
        return "ضربهٔ تاکتیکی · تبدیل برتری به حمله", reason
    return None


def _structural_sacrificial_setup(board, baseline, book, anchor, refuted=(), controls=None, survey=None):
    attacking = _has_attacking_potential(board)
    controls = controls or {}
    scout_ranks = {item.move: idx for idx, item in enumerate(survey.lines[:4])} if survey and survey.name else {}
    scout_cp = {item.move: item.score.pov(board.turn).score(mate_score=10000) for item in survey.lines} if survey and survey.name else {}
    extractor = FeatureExtractor(board)
    candidates = []
    for line in baseline:
        move = line.move
        if move in refuted or not board.is_legal(move):
            continue
        entry = book.get(move)
        control = controls.get(move, anchor)
        gambit = bool(entry and entry.target_motif and board.piece_type_at(move.from_square) == chess.PAWN)
        if not _quality(board, control, line, offer=gambit, setup=True):
            continue
        placed = board.copy(stack=False)
        placed.push(move)
        reply = line.pv[1] if len(line.pv) > 1 and placed.is_legal(line.pv[1]) else None
        defended = placed
        if reply is not None:
            defended = placed.copy(stack=False)
            defended.push(reply)
        cp = _anchor_cp(board, control)
        conversion = _tactical_conversion(board, line, placed, defended)
        if not attacking and not (placed.is_checkmate() or (line.score.pov(board.turn).mate() or 0) > 0):
            continue
        features = extractor.features(move, reply, anchor_cp=cp)
        weight, _, idea = initiative_scores(features, explain=True)
        pawn_lever = (board.fullmove_number <= 6 and board.piece_type_at(move.from_square) == chess.PAWN
                      and bool(placed.attacks_mask(move.to_square) & placed.pawns &
                               placed.occupied_co[not board.turn]))
        if pawn_lever:
            weight += 0.6
        role = "ضدحمله و ایجاد پیچیدگی" if _anchor_cp(board, anchor) < -50 else "ساختن حمله برای قربانی"
        reason = idea or "استاک‌فیش این ادامه را در میان حرکت‌های قابل بازیِ موقعیت ارزیابی کرده است."
        if pawn_lever:
            reason += " پیشروی پیاده، پیادهٔ حریف را زیر فشار می‌گذارد."
        tier = _WINNING_TACTIC if conversion else 1
        if conversion:
            role, reason = conversion
        if entry and entry.target_motif:
            first, last = entry.target_window
            window = str(first) if first == last else f"{first} تا {last}"
            reason += f" ایدهٔ رپرتوار «{entry.target_motif}» در حوالی حرکت {window} دنبال می‌شود."
        simplifying = bool(features["anti_queen_trade"] or features["anti_sterile_trade"])
        if move in scout_ranks and not simplifying:
            s_rank = scout_ranks[move]
            if s_rank == 0:
                weight += 0.55
                if anchor.move in scout_cp and scout_cp[move] - scout_cp[anchor.move] >= 25:
                    weight += 0.30
                reason += " موتور برزرک هم این ادامه را انتخاب اول تهاجمی می‌داند."
            elif s_rank == 1:
                weight += 0.25
        review = _ordinary(board, control, line)
        if review.label in ("Mistake", "Blunder"):
            continue
        demand = MoveDemand(role, reason, Skill.PATTERNS, 3)
        option = PlanOption(review, role, reason, demand, tier, weight, sacrifice_ply=-1, book_line=entry,
                            control=control)
        candidates.append((simplifying, option))

    anchor_cp = _anchor_cp(board, anchor)
    if (anchor_cp < -50 or anchor_cp >= 350) and any(
            option.review.label in ("Best", "Great", "Good") for _, option in candidates):
        candidates = [(trade, option) for trade, option in candidates if option.review.label != "Inaccuracy"]
    keep_trades = all(trade for trade, _ in candidates)
    options = (option for trade, option in candidates if keep_trades or not trade or option.tier == _WINNING_TACTIC)
    step = 25 if anchor_cp < -50 else 50 if anchor_cp >= 350 else 0
    return tuple(sorted(options, key=lambda x: (x.tier, -(max(0, anchor_cp -
                                                x.review.score.pov(board.turn).score(mate_score=10000)) // step) if step else 0,
                                                opening_priority(board, x.book_line),
                                                bool((x.review.score.pov(board.turn).mate() or 0) > 0), x.weight,
                                                x.review.score.pov(board.turn)), reverse=True)[:8])


def preview_plan(board, baseline, plan, cancelled=None, *, refuted=()):
    if cancelled and cancelled.is_set():
        raise AnalysisInterrupted
    if plan != INITIATIVE_PLAN or not complete_frame(baseline) or board.is_game_over():
        return PlanReport(plan, ())
    available = tuple(line for line in baseline if line.move not in refuted)
    if not available:
        return PlanReport(plan, ())
    anchor = max(available, key=lambda line: line.score.pov(board.turn))
    book = {entry.move: entry for entry in opening_lines(board)}
    options = recovery_options(board, available) or _structural_sacrificial_setup(
        board, available, book, anchor,
    )
    return PlanReport(plan, options)


def _recovery_paths(board, candidates):
    parent = board.copy()
    prefix = ()
    for played in range(2, min(len(board.move_stack), 6) + 1, 2):
        reply = parent.pop()
        offered = parent.copy(stack=False)
        offer = parent.pop()
        prefix = (offer, reply, *prefix)
        if not offered.is_capture(reply) or reply not in tactical_acceptances(parent, offer, offered):
            continue
        for line in candidates:
            path = (*prefix, *line.pv)
            proof = sacrifice_plan(parent, path, sacrifice_ply=0)
            if not proof or proof.cost < 150 or proof.recovery_ply is None or proof.recovery_ply < played:
                continue
            finishing = proof.recovery_ply == played
            if finishing or board.gives_check(line.move):
                yield line, proof, played


def recovery_options(board, baseline, refuted=()):
    """Keep forcing steps of an accepted sacrifice visible until its payoff."""
    if not board.move_stack or not complete_frame(baseline):
        return ()
    anchor = max(baseline, key=lambda line: line.score.pov(board.turn))
    candidates = tuple(line for line in baseline if line.move not in refuted and _quality(board, anchor, line))
    result = []
    accepted_at = None
    for line, proof, played in _recovery_paths(board, candidates):
        if result and played != accepted_at:
            break
        review = _ordinary(board, anchor, line)
        if review.label not in PRACTICE_GRADES:
            continue
        index = proof.recovery_ply - played
        if not index:
            role = "جبران مادهٔ قربانی"
            reason = f"{review.san} مادهٔ واگذارشده در {proof.offer} را جبران می‌کند. جبران پس از پاسخ حریف هم باقی می‌ماند."
        else:
            role = "کیش برای جبران قربانی"
            later = board.copy(stack=False)
            for step in line.pv[:index]:
                later.push(step)
            payoff = later.san(line.pv[index])
            reason = f"{review.san} ادامهٔ قربانی {proof.offer} است و در خط بررسی‌شده به جبران با {payoff} می‌رسد."
        demand = MoveDemand(role, reason, Skill.CALCULATION, proof.plies - played)
        result.append(PlanOption(review, role, reason, demand, 4, proof.cost, continuation=True,
                                 control=anchor))
        accepted_at = played
    return tuple(result)


def _recheck_recovery(engine, board, baseline, anchor, cancelled, *, deadline=None):
    if not board.move_stack or recovery_options(board, baseline):
        return ()
    seconds = min(1.2, max(0.0, deadline - monotonic())) if deadline is not None else 1.8
    if seconds < 0.15:
        return ()
    moves = tuple(dict.fromkeys(line.move for line, _, _ in _recovery_paths(board, baseline)
                               if line.move != anchor.move))[:2]
    if not moves:
        return ()
    roots = (anchor.move, *moves)
    frame = _searched(engine, board, roots, len(roots), seconds, cancelled, depth=max(17, min(21, anchor.depth + 2)))
    if complete_frame(frame, minimum=max(12, anchor.depth), roots=roots):
        return recovery_options(board, frame)
    return ()


def _direct_option(board, verified, *, counterattack=False):
    review = verified.review
    if not review.sacrifice or (review.label != "Brilliant" and not (counterattack or verified.offer_verified)):
        return None
    proof = sacrifice_plan(board, review.pv, verified_compensation=True,
                           verified_underpromotion=review.move.promotion in UNDERPROMOTION_COSTS, sacrifice_ply=0)
    if not proof and not verified.offer_verified:
        return None
    if verified.counterintuitive:
        role = ("قربانی ضدشهودی · Brilliant" if review.label == "Brilliant"
                else "قربانی ضدشهودی در حمله")
        reason = verified.reason
        demand = replace(verified.demand, theme=role, idea=reason)
    elif verified.offer_verified and review.label != "Brilliant":
        role = "قربانی کوبنده در حمله"
        reason = "پذیرش قربانی جداگانه بررسی شده و این ادامه برتری روشن را حفظ می‌کند. " + verified.reason
        demand = replace(verified.demand, theme=role, idea=reason)
    else:
        role, reason, demand = verified.role, verified.reason, verified.demand
    return PlanOption(review, role, reason, demand, 6, verified.weight + 10 * verified.counterintuitive,
                      sacrifice_ply=0, counterintuitive=verified.counterintuitive, surprise_cp=verified.surprise_cp)


def _future_sacrifice(engine, position, baseline, intents, cancelled, *, detailed, deadline=None):
    def budget(cap):
        return min(cap, max(0.0, deadline - monotonic())) if deadline is not None else cap

    if budget(1.0) < 0.15:
        return None
    anchor = baseline[0]
    direct = _direct_moves(intents)
    if not direct:
        return None
    candidates = [line for line in baseline if line.move in direct and _quality(position, anchor, line, offer=True)]
    if not candidates or not detailed and len(candidates) == 1 and candidates[0].move != anchor.move:
        missing = tuple(move for move in direct if move not in {line.move for line in baseline})
        if missing and budget(1.0) >= 0.15:
            found = _searched(engine, position, missing, 1, budget(0.21), cancelled, depth=16)
            if found:
                roots = (anchor.move, found[0].move)
                if budget(1.0) < 0.15:
                    return None
                frame = _searched(engine, position, roots, 2, budget(0.32 if detailed else 0.24), cancelled, depth=18)
                if complete_frame(frame, minimum=13, roots=roots):
                    control = frame[0]
                    candidates.extend(line for line in frame if line.move in direct and line.move not in
                                      {candidate.move for candidate in candidates} and _quality(position, control, line, offer=True))
                    anchor = control
    for line in candidates[:3 if detailed else 2]:
        if budget(1.0) < 0.15:
            break
        if not _quality(position, anchor, line, offer=True):
            continue
        rival = next((item for item in baseline if item.move != line.move), None)
        verified, _ = verify_sacrifice(engine, position, anchor, line, intents[line.move].offers, cancelled,
                                       seconds=budget(0.76 if detailed else 0.48), rival=rival)
        option = _direct_option(position, verified) if verified else None
        if option:
            return option.review
    return None


def _root_line(board, line, moves, tail):
    return _join(board, replace(line, pv=tuple(moves)), len(moves), tail)


def _guided_sacrifice_rollout(engine, board, anchor, line, defense, cancelled, *, detailed, intent_cache,
                             deadline=None):
    def budget(cap):
        return min(cap, max(0.0, deadline - monotonic())) if deadline is not None else cap

    prefix = [line.move]
    estimate = _root_line(board, line, prefix, defense)
    if not _quality(board, anchor, estimate, setup=True):
        return None
    prefix.append(defense.move)
    position = board.copy()
    for move in prefix:
        if not position.is_legal(move):
            return None
        position.push(move)
    horizon = 16 if detailed else 10
    for ply in range(2, horizon + 1, 2):
        if position.is_game_over() or budget(1.0) < 0.15:
            return None
        baseline = _searched(engine, position, None, 3, budget(0.32 if detailed else 0.17), cancelled,
                             depth=17 if detailed else 16)
        if not complete_frame(baseline, minimum=13):
            return None
        cp = _anchor_cp(position, baseline[0])
        intent_key = position.epd(), cp < -50, cp >= 300
        intents = intent_cache.get(intent_key)
        if intents is None:
            intents = intent_cache[intent_key] = _intentions(position, cancelled, anchor_cp=cp)
        verified = _future_sacrifice(engine, position, baseline, intents, cancelled, detailed=detailed,
                                    deadline=deadline)
        if verified:
            joined = _root_line(board, estimate, prefix, verified)
            witness = sacrifice_plan(board, joined.pv, verified_compensation=True,
                                     verified_underpromotion=verified.move.promotion in UNDERPROMOTION_COSTS,
                                     sacrifice_ply=ply)
            if witness and _quality(board, anchor, joined, setup=True):
                target = f"{position.fullmove_number}{'.' if position.turn else '...'}{witness.offer}"
                grade = " Brilliant" if verified.label == "Brilliant" else ""
                role = f"تدارک قربانی{grade} · حرکت {target}"
                demand = MoveDemand(role, witness.reason, Skill.CALCULATION, witness.plies)
                return PlanOption(_ordinary(board, anchor, joined), role, witness.reason, demand,
                                  5, min(12, witness.cost // 100) - ply, tested_replies=1,
                                  sustained_replies=1, sacrifice_ply=ply, control=anchor)
        if ply == horizon:
            break
        sound_steps = [item for item in baseline if _quality(position, baseline[0], item, setup=True)]
        active = [item for item in sound_steps if not intents[item.move].trade]
        step = max(active or sound_steps,
                   key=lambda item: (intents[item.move].strike + intents[item.move].setup, item.score.pov(position.turn)),
                   default=None)
        if not step:
            return None
        prefix.append(step.move)
        position.push(step.move)
        if budget(1.0) < 0.15:
            return None
        replies = _searched(engine, position, None, 1, budget(0.30 if detailed else 0.15), cancelled,
                            depth=17 if detailed else 16)
        if not complete_frame(replies, minimum=13):
            return None
        estimate = _root_line(board, estimate, prefix, replies[0])
        if not _quality(board, anchor, estimate, setup=True):
            return None
        prefix.append(replies[0].move)
        position.push(replies[0].move)
    return None


def _prepare_sacrifice(engine, board, anchor, line, cancelled, *, detailed, intent_cache, deadline=None):
    def budget(cap):
        return min(cap, max(0.0, deadline - monotonic())) if deadline is not None else cap

    if budget(1.0) < 0.15:
        return None, None, False
    after = board.copy()
    after.push(line.move)
    if after.is_game_over():
        return None, None, False
    replies = _searched(engine, after, None, 2 if detailed else 1, budget(0.72 if detailed else 0.33), cancelled,
                        depth=19 if detailed else 17)
    if not complete_frame(replies, minimum=13):
        return None, None, False
    defense = replies[0]
    defended = _root_line(board, line, (line.move,), defense)
    pawn_offer = (board.piece_type_at(line.move.from_square) == chess.PAWN and not board.is_capture(line.move)
                  and defense.move.to_square == line.move.to_square and after.is_capture(defense.move))
    comparison = None
    if defense.depth + 1 >= line.depth and not _quality(board, anchor, defended, offer=pawn_offer, setup=True):
        if anchor.move == line.move:
            line = anchor = replace(defended, depth=min(line.depth, defense.depth + 1))
        else:
            if budget(1.0) < 0.15:
                return None, None, False
            roots = (anchor.move, line.move)
            peers = _searched(engine, board, roots, 2, budget(1.1 if detailed else 0.9), cancelled, depth=20)
            if not complete_frame(peers, minimum=max(13, min(line.depth, anchor.depth) - 1), roots=roots):
                return None, None, False
            anchor = max(peers, key=lambda peer: peer.score.pov(board.turn))
            line = next(peer for peer in peers if peer.move == line.move)
            if not _quality(board, anchor, line, offer=pawn_offer, setup=True):
                return None, None, True
        comparison = line, anchor
    option = _guided_sacrifice_rollout(engine, board, anchor, line, defense, cancelled,
                                       detailed=detailed, intent_cache=intent_cache, deadline=deadline)
    if not option or len(replies) < 2 or not _quality(after, replies[0], replies[1]):
        return option, comparison, False
    alternate = _guided_sacrifice_rollout(engine, board, anchor, line, replies[1], cancelled,
                                          detailed=detailed, intent_cache=intent_cache, deadline=deadline)
    reply = after.san(replies[1].move)
    detail = (f" پس از دفاعِ دیگرِ {reply} هم تدارک قربانی بررسی و تأیید شد." if alternate else
              f" پس از دفاعِ دیگرِ {reply} در این کاوش قربانی تأیید نشد.")
    return replace(option, reason=option.reason + detail,
                   demand=replace(option.demand, idea=option.reason + detail),
                   tested_replies=2, sustained_replies=1 + bool(alternate)), comparison, False


def _chasing_replies(board, target, known):
    """Include natural attacks on the moved piece that may miss the MultiPV."""
    for reply in board.legal_moves:
        if reply in known or board.is_capture(reply):
            continue
        after = board.copy(stack=False)
        after.push(reply)
        if (chess.BB_SQUARES[reply.to_square] & after.attackers_mask(board.turn, target)
                and not tactical_acceptances(board, reply, after)):
            yield reply


def _king_pawns_under_bishop(board, bishop_square, attacker):
    king = board.king(not attacker)
    if king is None:
        return ()
    return tuple(square for square in chess.scan_forward(board.pawns & board.occupied_co[not attacker])
                 if chess.square_distance(square, king) <= 2 and
                 board.is_attacked_by(attacker, square) and
                 chess.BB_SQUARES[square] & board.attacks_mask(bishop_square))


def _trap_sacrifice_check(engine, board, anchor, line, cancelled, *, detailed, deadline=None):
    def budget(cap):
        return min(cap, max(0.0, deadline - monotonic())) if deadline is not None else cap

    if budget(1.0) < 0.15:
        return None
    after = board.copy()
    after.push(line.move)
    if after.is_game_over():
        return None
    replies = _searched(engine, after, None, 4, budget(0.48), cancelled, depth=12)
    if not complete_frame(replies, minimum=12):
        return None
    best = replies[0]
    defended = _root_line(board, line, (line.move,), best)
    if not _quality(board, anchor, defended, setup=True):
        return None
    defenses = [(reply, best) for reply in replies[1:3]]
    fragile = _king_pawns_under_bishop(after, line.move.to_square, board.turn)
    targets = tuple(_chasing_replies(after, line.move.to_square, {reply.move for reply in replies[:3]}))
    if fragile:
        def pressure(reply):
            placed = after.copy(stack=False)
            placed.push(reply)
            guards = sum(len(placed.attackers(after.turn, square)) for square in fragile)
            return guards, after.piece_type_at(reply.from_square) == chess.PAWN

        targets = tuple(sorted(targets, key=pressure))
    for target in targets[:3]:
        if budget(1.0) < 0.15:
            break
        roots = (best.move, target)
        challenged = _searched(engine, after, roots, 2, budget(0.48), cancelled, depth=13)
        control = next((reply for reply in challenged if reply.move == best.move), None)
        if control and complete_frame(challenged, minimum=12):
            defenses.extend((reply, control) for reply in challenged if reply.move != best.move)

    for reply, control in defenses:
        if budget(1.0) < 0.15:
            break
        best_score, reply_score = (item.score.pov(after.turn) for item in (control, reply))
        if (not best_score.is_mate() and (reply_score.is_mate() or best_score.score() - reply_score.score() > 180)
                or best_score.is_mate() and not _quality(after, control, reply)):
            continue
        branch = after.copy()
        branch.push(reply.move)
        if branch.is_game_over() or tactical_acceptances(after, reply.move, branch):
            continue
        candidates = _searched(engine, branch, None, 2, budget(1.10 if detailed else 0.90), cancelled, depth=17)
        if not complete_frame(candidates, minimum=13):
            continue
        verified = _future_sacrifice(engine, branch, candidates,
                                     _intentions(branch, cancelled, anchor_cp=_anchor_cp(branch, candidates[0])),
                                     cancelled, detailed=detailed, deadline=deadline)
        if not verified:
            continue
        joined = _root_line(board, defended, (line.move, reply.move), verified)
        proof = sacrifice_plan(board, joined.pv, verified_compensation=True,
                               verified_underpromotion=verified.move.promotion in UNDERPROMOTION_COSTS,
                               sacrifice_ply=2)
        if not proof or not _quality(board, anchor, joined, setup=True):
            continue
        role = "تدارک دام قربانی"
        reason = (f"اگر حریف {after.san(reply.move)} بازی کند، قربانی {proof.offer} فعال می‌شود. "
                  f"دفاع قوی‌ترِ {after.san(best.move)} جداگانه بررسی شده است. {proof.reason}")
        demand = MoveDemand(role, reason, Skill.CALCULATION, proof.plies)
        return PlanOption(_ordinary(board, anchor, joined), role, reason, demand, 4, proof.cost,
                          tested_replies=1, sacrifice_ply=2, conditional=True, control=anchor)
    return None


def _offer_in_pv(board, pv):
    position = board.copy(stack=False)
    for index, move in enumerate(pv[:17]):
        if not position.is_legal(move):
            break
        after = position.copy(stack=False)
        after.push(move)
        if index % 2 == 0 and (move.promotion in UNDERPROMOTION_COSTS or
                               index + 1 < len(pv) and pv[index + 1] in tactical_acceptances(position, move, after)):
            return True
        position = after
    return False


def _survives_shallow_probe(board, control, candidate, *, motif_score=0):
    if candidate is None:
        return True
    score = candidate.score.pov(board.turn)
    if score.is_mate():
        return (score.mate() or 0) > 0
    floor = -280 if motif_score >= 3 else -180
    gap_limit = 320 if motif_score >= 3 else 220
    return score.score() >= floor or _anchor_cp(board, control) - score.score() <= gap_limit


def _elo_calibrated_option(engine, board, pool, fresh_anchor, refuted, target_elo, cancelled, *, deadline):
    """Select a realistic Elo-calibrated move for ordinary positions, with anti-blunder guard."""
    if target_elo is None or target_elo >= 2350 or board.fullmove_number < 4 or board.is_game_over():
        return None
    anchor_pov = fresh_anchor.score.pov(board.turn)
    if anchor_pov.is_mate():
        return None
    if cancelled.is_set() or not hasattr(engine, "play_at_elo"):
        return None
    remaining = max(0.38, deadline - monotonic())

    anchor_cp = anchor_pov.score(mate_score=10000)
    if anchor_cp <= -180:
        return None
    max_drop = (
        300 if target_elo <= 1050 else
        235 if target_elo <= 1350 else
        185 if target_elo <= 1650 else
        125 if target_elo <= 1950 else
        75
    )

    try:
        elo_move = engine.play_at_elo(board, target_elo, time_limit=min(0.18, remaining * 0.55), cancel_event=cancelled)
    except (OSError, EngineUnavailable, chess.engine.EngineError):
        elo_move = None

    chosen_line = None
    if elo_move is not None and elo_move not in refuted and board.is_legal(elo_move):
        chosen_line = pool.get(elo_move)
        if chosen_line is None:
            if not cancelled.is_set():
                try:
                    checked = _searched(engine, board, (elo_move,), 1, 0.22, cancelled, depth=13)
                    if checked:
                        chosen_line = checked[0]
                except (OSError, EngineUnavailable, chess.engine.EngineError):
                    chosen_line = None

    def _safe_for_elo(line):
        if line is None or line.move in refuted or not board.is_legal(line.move):
            return False
        pov = line.score.pov(board.turn)
        if pov.is_mate():
            return (pov.mate() or 0) > 0
        cp_val = pov.score(mate_score=10000)
        drop = anchor_cp - cp_val
        if drop > max_drop:
            return False
        if anchor_cp >= 350 and cp_val < 200:
            return False
        if anchor_cp >= 60 and cp_val < -10:
            return False
        return True

    if not _safe_for_elo(chosen_line):
        human_pool = [
            line for line in pool.values()
            if _safe_for_elo(line) and 20 <= (anchor_cp - line.score.pov(board.turn).score(mate_score=10000)) <= max_drop
        ]
        if human_pool:
            target_drop = min(max_drop // 2, 70 if target_elo <= 1650 else 40)
            chosen_line = min(
                human_pool,
                key=lambda l: abs((anchor_cp - l.score.pov(board.turn).score(mate_score=10000)) - target_drop),
            )
        else:
            return None

    review = _ordinary(board, fresh_anchor, chosen_line)
    if review.label in ("Mistake", "Blunder"):
        return None
    drop = max(0, anchor_cp - chosen_line.score.pov(board.turn).score(mate_score=10000))
    role = f"حرکت هم‌سطح · Elo {target_elo}"
    if drop <= 25:
        reason = f"انتخاب طبیعی و هم‌سطح ریتینگ {target_elo}؛ در این موقعیت ساده با بهترین حرکت موتور هم‌راستاست."
    else:
        reason = (
            f"انتخاب انسانیِ هم‌سطح ریتینگ {target_elo} (تفاوت {drop / 100:.2f} پیاده با استاک‌فیش کامل) "
            "برای حفظ ریتم طبیعی بازی بدون بلاندر سنگین."
        )
    level = practice_level(target_elo)
    demand = MoveDemand(role, reason, min(Skill.PATTERNS, level.skill), min(3, level.calculation_plies))
    return PlanOption(
        review, role, reason, demand, 2, 0.0,
        sacrifice_ply=-1, control=fresh_anchor, elo_matched=True,
    )


def search_plan(engine, scout, board, baseline, plan, cancelled, *, followup=None, on_progress=None,
                book_roots=(), detailed=False, survey=None, target_elo=None):
    if cancelled.is_set():
        raise AnalysisInterrupted
    if plan != INITIATIVE_PLAN or not complete_frame(baseline) or board.is_game_over():
        return PlanReport(plan, (), detailed=detailed, target_elo=target_elo)
    anchor = max(baseline, key=lambda item: item.score.pov(board.turn))
    book = {entry.move: entry for entry in opening_lines(board)}
    if anchor.score.pov(board.turn).mate() == 1:
        return PlanReport(plan, _structural_sacrificial_setup(board, baseline, book, anchor), detailed=detailed, target_elo=target_elo)
    cp = _anchor_cp(board, anchor)
    deadline = monotonic() + (8.0 if detailed else (3.5 if cp < -165 else 3.9 if cp < -50 else 5.2))

    def budget(cap):
        return min(cap, max(0.0, deadline - monotonic()))

    def time_left():
        return budget(1.0) >= 0.15

    intents = _intentions(board, cancelled, anchor_cp=cp)
    direct = _direct_moves(intents)
    themed_roots = tuple(move for move, entry in book.items() if opening_priority(board, entry))
    book_roots = tuple(dict.fromkeys((*themed_roots, *book_roots, *book)))
    hint = followup if isinstance(followup, ContinuationHint) else ContinuationHint(followup)
    survey = survey if survey is not None else scout_lines(scout, board, cancelled, detailed=detailed) if scout else ScoutLines()
    nominated = {item.move for item in survey.lines}
    options, refuted = {}, set()

    def report():
        marked = (replace(option, nominated=move in nominated, continuation=option.continuation or bool(hint.rank(board, move)))
                  for move, option in options.items())
        return PlanReport(plan, tuple(marked), survey, frozenset(refuted), detailed, target_elo=target_elo)

    pool = {line.move: line for line in baseline}
    controls = dict.fromkeys(pool, anchor)
    rivals = {}
    checked_direct = set()
    # Fast-track direct sacrifices already in Stockfish's top lines (~1-2s to Brilliant).
    for line in baseline[:3]:
        if line.move not in direct or not time_left():
            continue
        if not _quality(board, anchor, line, offer=True):
            continue
        checked_direct.add(line.move)
        rival = next((item for item in baseline if item.move != line.move), None)
        proven = proven_sacrifice_mate(board, anchor, line, cancelled)
        verified, rejected = verify_sacrifice(
            engine, board, anchor, line, intents[line.move].offers, cancelled,
            seconds=budget(1.05), rival=rival,
        )
        if proven:
            option = _direct_option(board, verified) if verified else None
            role = option.role if option and option.counterintuitive else proven.chain.theme
            reason = proven.reason + (" " + option.reason if option and option.counterintuitive else "")
            demand = MoveDemand(role, reason, Skill.CALCULATION, proven.chain.plies)
            options[line.move] = PlanOption(
                replace(proven, reason=reason), role, reason, demand, 6, option.weight if option else 0,
                sacrifice_ply=0, control=anchor, counterintuitive=bool(option and option.counterintuitive),
                surprise_cp=option.surprise_cp if option else 0,
            )
            if on_progress:
                on_progress(report())
            break
        if rejected and line.move != anchor.move:
            refuted.add(line.move)
        elif verified:
            eff_anchor = anchor
            if line.move == anchor.move:
                if rival is not None and rival.move != line.move:
                    eff_pov = max(verified.review.score.pov(board.turn), rival.score.pov(board.turn))
                else:
                    eff_pov = verified.review.score.pov(board.turn)
                eff_anchor = replace(anchor, score=chess.engine.PovScore(eff_pov, board.turn))
            if _quality(board, eff_anchor, verified.review, offer=True):
                option = _direct_option(board, verified, counterattack=cp < -50)
                if option:
                    motif = getattr(intents[line.move], "motif", None)
                    if motif and motif.title not in option.reason:
                        reason = f"{motif.title}: {motif.reason} {option.reason}"
                        option = replace(option, reason=reason, weight=option.weight + motif.score,
                                         review=replace(option.review, reason=reason))
                    options[line.move] = replace(option, control=eff_anchor)
                    if on_progress:
                        on_progress(report())
    anchor_mate = anchor.score.pov(board.turn).mate()
    forcing_mate_root = anchor_mate is not None and anchor_mate > 1
    if not detailed and any(
        o.sacrifice_ply == 0 and o.review.label == "Brilliant" and o.review.move == anchor.move
        and (not forcing_mate_root or anchor_mate <= 2 or (o.review.chain and o.review.chain.forced_mate_in))
        for o in options.values()
    ):
        return report()
    screened_book = () if forcing_mate_root else (move for move in themed_roots if book[move].screened and move not in pool)
    for move in tuple(screened_book)[:2 if detailed else 1]:
        if budget(2.0) < 1.4:
            break
        roots = (anchor.move, move)
        frame = _searched(engine, board, roots, 2, budget(1.25), cancelled, depth=20)
        if not complete_frame(frame, minimum=13, roots=roots):
            continue
        control = max(frame, key=lambda item: item.score.pov(board.turn))
        found = next(item for item in frame if item.move == move)
        if _quality(board, control, found, offer=True, setup=True):
            pool[move], controls[move] = found, control
    if not forcing_mate_root and cp >= -50 and board.fullmove_number <= 14:
        for line in baseline[:3]:
            if line.move in direct or board.gives_check(line.move) or not time_left():
                continue
            piece_kind = board.piece_type_at(line.move.from_square)
            if piece_kind not in (chess.BISHOP, chess.KNIGHT, chess.QUEEN):
                continue
            placed = board.copy(stack=False)
            placed.push(line.move)
            if not _king_pawns_under_bishop(placed, line.move.to_square, board.turn):
                continue
            if not any(_chasing_replies(placed, line.move.to_square, ())):
                continue
            trap = _trap_sacrifice_check(engine, board, anchor, line, cancelled,
                                         detailed=detailed, deadline=deadline)
            if trap:
                options[line.move] = trap
                if on_progress:
                    on_progress(report())
            break
    rechecked = _recheck_recovery(engine, board, baseline, anchor, cancelled, deadline=deadline) if time_left() else ()
    if rechecked:
        options.update((option.review.move, option) for option in rechecked)
        if on_progress:
            on_progress(report())
    scout_roots = tuple(item.move for item in survey.lines if _offer_in_pv(board, item.pv))
    promotions = tuple(move for move in direct if move.promotion in UNDERPROMOTION_COSTS)
    prepared = sorted((move for move in intents if not intents[move].trade),
                      key=lambda move: (hint.rank(board, move), intents[move].setup, intents[move].strike),
                      reverse=True)
    family = tuple(move for move in direct if move not in pool and move not in promotions)
    probes = ()
    if family and time_left():
        try:
            probes = _searched(scout if survey.name else engine, board, family, 4 if detailed else 3,
                               budget(0.34), cancelled, depth=12)
        except (OSError, EngineUnavailable, chess.engine.EngineError):
            pass
    if survey.name:
        nominated.update(item.move for item in probes)
        berserk_new = tuple(item.move for item in survey.lines[:2] if item.move not in pool and board.is_legal(item.move))
        if berserk_new and budget(1.0) >= 0.55:
            try:
                b_checked = _searched(engine, board, berserk_new, len(berserk_new), budget(0.28), cancelled, depth=13)
                for item in b_checked:
                    if _quality(board, anchor, item, setup=True):
                        pool[item.move], controls[item.move] = item, anchor
            except (OSError, EngineUnavailable, chess.engine.EngineError):
                pass
    known_probes = {item.move: item for item in probes}
    promising = (move for move in direct
                 if (intents[move].sharp or (intents[move].motif is not None and intents[move].motif.score >= 3)
                     or intents[move].strike >= 1.15 or board.gives_check(move))
                 and _survives_shallow_probe(
                     board, anchor, pool.get(move, known_probes.get(move)),
                     motif_score=intents[move].motif.score if intents[move].motif else 0,
                 ))
    all_deep = tuple(dict.fromkeys((*promotions, *promising)))
    deep_roots = (tuple(m for m in all_deep if board.gives_check(m))[:6]
                  if forcing_mate_root else all_deep[:8 if detailed else 5])
    for index, move in enumerate(deep_roots):
        if not time_left() or (index > 0 and not detailed and budget(5.2) < (2.0 if cp < -50 else 2.2)):
            break
        peer = anchor.move if move != anchor.move else next((line.move for line in baseline if line.move != move), None)
        if peer is None:
            peer = next(iter(prepared[:1]), None)
        if peer is None or peer == move:
            continue
        roots = (peer, move)
        frame = _searched(engine, board, roots, 2, budget(1.05 if detailed else 0.85), cancelled, depth=20)
        if not complete_frame(frame, minimum=13, roots=roots):
            continue
        found = next(line for line in frame if line.move == move)
        if move in pool and found.depth < pool[move].depth:
            continue
        control = max(frame, key=lambda line: line.score.pov(board.turn))
        if not _quality(board, control, found, offer=True):
            continue
        rivals[move] = next(line for line in frame if line.move == peer)
        pool[move], controls[move] = found, control

    heads = tuple(dict.fromkeys(move for move in (
        hint.exact_move, *promotions, *themed_roots, *(item.move for item in probes), *scout_roots,
        *book_roots, *prepared,
    ) if move in intents and move != anchor.move and (
        move not in pool or move in promotions or move in direct and pool[move].depth < 16)))
    heads = heads[:12 if detailed else 8]
    offers = [move for move in heads if move in direct][:4 if detailed else 2]
    screened_themes = {move for move in themed_roots if book[move].screened}
    pairs = tuple(dict.fromkeys((*offers, *(move for move in heads if move in screened_themes))))
    other = [move for move in heads if move not in pairs]
    batches = [(move,) for move in pairs] + [tuple(other[i:i + 2]) for i in range(0, len(other), 2)]
    mate_batches = [(m,) for m in offers if board.gives_check(m)] if forcing_mate_root else batches
    for batch in mate_batches:
        if not time_left() or (not detailed and budget(5.2) < (1.6 if cp < -50 else 1.75)):
            break
        roots = (anchor.move, *batch)
        seconds = 1.25 if batch[0] in screened_themes else 0.64 if detailed else 0.43
        frame = _searched(engine, board, roots, len(roots), budget(seconds), cancelled, depth=20)
        if not complete_frame(frame, minimum=13, roots=roots):
            continue
        control = max(frame, key=lambda item: item.score.pov(board.turn))
        for line in frame:
            move = line.move
            previous = pool.get(move)
            if move == anchor.move or previous and previous.depth >= line.depth:
                continue
            offer = move in direct or (move in themed_roots and board.piece_type_at(move.from_square) == chess.PAWN)
            if not _quality(board, control, line, offer=offer, setup=True):
                pool.pop(move, None)
                refuted.add(move)
                continue
            pool[move], controls[move] = line, control
            rivals[move] = next(item for item in frame if item.move != move)

    sound = [line for line in pool.values()
             if _quality(board, controls[line.move], line, offer=line.move in direct, setup=line.move not in direct)]
    # Allow book candidates to appear while direct and prepared offers are checked.
    setup = _structural_sacrificial_setup(board, pool.values(), book, anchor, refuted, controls)
    if on_progress:
        on_progress(PlanReport(plan, setup, survey, frozenset(refuted), detailed))

    immediate = sorted((line for line in sound if line.move in direct),
                       key=lambda line: (line.move.promotion in UNDERPROMOTION_COSTS,
                                         line.move in deep_roots, line.score.pov(board.turn),
                                         intents[line.move].strike), reverse=True)
    for line in immediate[:3 if cp < -120 else 8 if detailed else 6]:
        if line.move in checked_direct:
            continue
        if not time_left():
            break
        control = controls[line.move]
        rival = rivals.get(line.move) or next((item for item in baseline if item.move != line.move), None)
        if min(control.depth, line.depth) < 16 and rival is not None:
            roots = (line.move, rival.move)
            frame = _searched(engine, board, roots, 2, budget(0.65), cancelled, depth=19)
            if complete_frame(frame, minimum=13, roots=roots) and frame[0].depth >= line.depth:
                control = frame[0]
                line = next(item for item in frame if item.move == line.move)
                rival = next(item for item in frame if item.move != line.move)
        if not _quality(board, control, line, offer=True):
            if line.move != anchor.move:
                refuted.add(line.move)
            continue
        if not time_left():
            break
        verified, rejected = verify_sacrifice(engine, board, control, line, intents[line.move].offers, cancelled,
                                             seconds=budget(0.85), rival=rival)
        proven = proven_sacrifice_mate(board, control, line, cancelled)
        if proven:
            option = _direct_option(board, verified) if verified else None
            role = option.role if option and option.counterintuitive else proven.chain.theme
            reason = proven.reason
            if option and option.counterintuitive:
                reason += " " + option.reason
            demand = MoveDemand(role, reason, Skill.CALCULATION, proven.chain.plies)
            options[line.move] = PlanOption(
                replace(proven, reason=reason), role, reason, demand, 6, option.weight if option else 0,
                sacrifice_ply=0, control=control, counterintuitive=bool(option and option.counterintuitive),
                surprise_cp=option.surprise_cp if option else 0,
            )
            if on_progress:
                on_progress(report())
            continue
        if rejected and line.move != anchor.move:
            refuted.add(line.move)
        elif verified:
            eff_control = control
            if line.move == control.move:
                if rival is not None and rival.move != line.move:
                    eff_pov = max(verified.review.score.pov(board.turn), rival.score.pov(board.turn))
                else:
                    eff_pov = verified.review.score.pov(board.turn)
                eff_control = replace(control, score=chess.engine.PovScore(eff_pov, board.turn))
            if _quality(board, eff_control, verified.review, offer=True):
                option = _direct_option(board, verified, counterattack=cp < -50)
                if option:
                    motif = getattr(intents[line.move], "motif", None)
                    if motif and motif.title not in option.reason:
                        reason = f"{motif.title}: {motif.reason} {option.reason}"
                        option = replace(option, reason=reason, weight=option.weight + motif.score,
                                         review=replace(option.review, reason=reason))
                    options[line.move] = replace(option, control=eff_control)
                if on_progress:
                    on_progress(report())

    if (not any(o.sacrifice_ply == 0 for o in options.values()) and _has_attacking_potential(board)
            and -165 <= cp <= 320 and board.fullmove_number >= 4 and time_left()):
        tal_hits = search_dark_forest(engine, scout, board, baseline, anchor, intents, cancelled,
                                      detailed=detailed, deadline=deadline, survey=survey,
                                      known_probes=known_probes)
        for hit in tal_hits:
            if hit.review.move not in options:
                refuted.discard(hit.review.move)
                options[hit.review.move] = PlanOption(
                    hit.review, hit.role, hit.reason, hit.demand, 5, hit.tal_score,
                    sacrifice_ply=0, control=anchor, speculative=True,
                    cliff_cp=hit.cliff_cp, accept_trap_cp=hit.accept_trap_cp,
                    berserk_fooled=hit.berserk_fooled,
                )
                if on_progress:
                    on_progress(report())

    preparations = sorted((line for line in sound if cp >= -120 and line.move not in options and line.move not in refuted
                           and _quality(board, controls[line.move], line, setup=True)
                           and _ordinary(board, controls[line.move], line).label not in ("Mistake", "Blunder")),
                          key=lambda line: (_offer_in_pv(board, line.pv), hint.rank(board, line.move),
                                            line.move in book_roots, not intents[line.move].trade,
                                            intents[line.move].setup + intents[line.move].strike,
                                            line.score.pov(board.turn)), reverse=True)
    intent_cache = {}
    for line in preparations[:8 if detailed else 5]:
        if not time_left() or (target_elo is not None and budget(1.0) < 0.55):
            break
        option, comparison, rejected = _prepare_sacrifice(engine, board, controls[line.move], line, cancelled,
                                                          detailed=detailed, intent_cache=intent_cache,
                                                          deadline=deadline)
        if comparison:
            pool[line.move], controls[line.move] = comparison
        if rejected:
            refuted.add(line.move)
        elif option:
            options[line.move] = option
            if on_progress:
                on_progress(report())

    fresh_anchor = max(pool.values(), key=lambda line: line.score.pov(board.turn))
    setup = _structural_sacrificial_setup(board, pool.values(), book, fresh_anchor, refuted, controls, survey=survey)
    has_sound_plan = any(not o.speculative and not o.elo_matched for o in options.values())
    if not has_sound_plan and cp >= -120:
        for setup_option in setup:
            if not time_left():
                break
            move = setup_option.review.move
            if setup_option.tier != 1:
                continue
            trap = _trap_sacrifice_check(engine, board, controls[move], pool[move], cancelled,
                                         detailed=detailed, deadline=deadline)
            if trap:
                options[move] = trap
                has_sound_plan = True
                if on_progress:
                    on_progress(report())
    if not has_sound_plan:
        recovery = recovery_options(board, baseline, refuted)
        if not (recovery or setup) and refuted and _has_attacking_potential(board) and time_left():
            remaining = tuple(move for move in board.legal_moves if move not in refuted)
            frame = _searched(engine, board, remaining, 3, budget(1.15), cancelled, depth=max(17, min(21, anchor.depth)))
            setup = preview_plan(board, frame, plan, cancelled).options
        backups = (recovery or setup)[:2] if options else (recovery or setup)
        for option in backups:
            options.setdefault(option.review.move, option)
    else:
        proven_mating_offer = any(option.sacrifice_ply == 0 and option.review.chain and
                                  option.review.chain.forced_mate_in for option in options.values())
        for option in setup:
            if option.tier == _WINNING_TACTIC and not (proven_mating_offer and
                    (option.review.score.pov(board.turn).mate() or 0) > 1):
                options.setdefault(option.review.move, option)
    has_tactical_initiative = any(
        o.sacrifice_ply != -1 or o.tier >= _WINNING_TACTIC
        for o in options.values()
    )
    if target_elo is not None and not has_tactical_initiative:
        elo_opt = _elo_calibrated_option(engine, board, pool, fresh_anchor, refuted, target_elo, cancelled, deadline=deadline)
        if elo_opt is not None:
            existing = options.get(elo_opt.review.move)
            if existing is not None and existing.sacrifice_ply == -1 and existing.tier < _WINNING_TACTIC:
                options[elo_opt.review.move] = replace(existing, elo_matched=True, role=elo_opt.role, reason=elo_opt.reason)
            elif existing is None:
                options[elo_opt.review.move] = elo_opt
    return report()

