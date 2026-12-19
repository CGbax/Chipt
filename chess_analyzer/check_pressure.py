"""Search for checking attacks, quiet bridges and forced perpetuals."""

from dataclasses import dataclass, replace
from time import monotonic

import chess
import chess.engine

from .coach import MIN_REVIEW_DEPTH, PRACTICE_GRADES, MoveReview, drop_special_grade, review_played_move
from .creative_search import (ContinuationHint, complete_frame, finish_mate_pv, join_line, keeps_quality,
                              king_flights, searched)
from .defense import prove_perpetual_checks
from .engine import AnalysisInterrupted, EngineUnavailable, ScoutLines, scout_lines
from .practice import MoveDemand, Skill, discovered_check, material, move_demand
from .sacrifice_plans import UNDERPROMOTION_COSTS, tactical_acceptances
from .sacrifice_verification import verify_sacrifice


FREE_PLAN = "آزاد"
CHECK_PRESSURE = "فشار با کیش"
INITIATIVE_PLAN = "قربانی و ابتکار"
QUICK_MATE_PLAN = "مات‌های زودهنگام"
CREATIVE_PLANS = (FREE_PLAN, CHECK_PRESSURE, INITIATIVE_PLAN, QUICK_MATE_PLAN)
_SEARCH_FAILURES = (OSError, EngineUnavailable, chess.engine.EngineError)
_LEVEL = 25


@dataclass(frozen=True, slots=True)
class CheckSequence:
    first: int
    second: int
    checks: int
    turns: int
    streak: int
    narrow: int
    first_replies: int
    material_gain: int
    repeats: bool
    bridges: int = 0
    ends_in_mate: bool = False


@dataclass(frozen=True, slots=True)
class PressureOption:
    review: MoveReview
    role: str
    reason: str
    demand: MoveDemand
    priority: int
    sequence: CheckSequence
    proven: bool = False
    nominated: bool = False
    tested_replies: int = 0
    sustained_replies: int = 0
    conditional: bool = False
    bridge: bool = False
    cliff_cp: int = 0
    cliff_cp: int = 0


@dataclass(frozen=True, slots=True)
class PressureReport:
    options: tuple[PressureOption, ...]
    scout_name: str | None = None
    survey: ScoutLines = ScoutLines()
    detailed: bool = False
    refuted: frozenset[chess.Move] = frozenset()

    @property
    def has_scout(self):
        return bool(self.scout_name)


def _potential_checks(board, color):
    position = board.copy(stack=False)
    if position.turn != color:
        position.turn = color
        position.ep_square = None
    return {move for move in position.legal_moves if position.gives_check(move)}


def _bridge_signal(board, move, after, *, offers=None):
    if after.is_check() or after.is_stalemate():
        return 0
    if offers is None:
        offers = tactical_acceptances(board, move, after)
    color = board.turn
    defended = king_flights(board, not color)
    closed = (defended & ~king_flights(after, not color)).bit_count()
    piece = board.piece_type_at(move.from_square)
    if piece == chess.QUEEN and board.piece_type_at(move.to_square) == chess.QUEEN:
        return 0
    new_checks = _potential_checks(after, color) - _potential_checks(board, color)
    return 3 * bool(offers) + 2 * closed + min(3, len(new_checks))


def _root_bridge(board, move):
    after = board.copy(stack=False)
    after.push(move)
    return _bridge_signal(board, move, after)


def _check_sequence(board, moves, score=None) -> CheckSequence | None:
    position = board.copy()
    mover = board.turn
    initial = material(board, mover)
    check_turns, quiet = [], {}
    run = streak = turns = narrow = first_replies = 0
    repeats = ends_in_mate = False
    for move in moves[:33]:
        if not position.is_legal(move) or position.is_game_over():
            return None
        own = position.turn == mover
        before = position.copy(stack=False) if own else None
        position.push(move)
        if own:
            turns += 1
            if position.is_check():
                replies = position.legal_moves.count()
                if not check_turns:
                    first_replies = replies
                check_turns.append(turns)
                narrow += int(replies <= 3)
                run += 1
                streak = max(streak, run)
                if replies == 0:
                    ends_in_mate = True
                    break
            else:
                quiet[turns] = (before, move, position.copy(stack=False))
                run = 0
        if position.halfmove_clock >= 8 and position.is_repetition(3):
            repeats = True
            break
    if len(check_turns) < 2:
        return None
    gain = material(position, mover) - initial
    between = [evidence for turn, evidence in quiet.items() if check_turns[0] < turn < check_turns[-1]]
    bridges = sum(bool(_bridge_signal(before, move, after)) for before, move, after in between)
    clustered = any(c - a <= 3 for a, c in zip(check_turns, check_turns[2:]))
    continuous = check_turns[0] <= 3 and (streak >= 2 or clustered)
    bridged = (len(check_turns) >= 3 and 0 < bridges == len(between) <= 2
               and (ends_in_mate or gain >= 200
                    or len(check_turns) >= 4 and score is not None and score >= chess.engine.Cp(150)))
    bridged_pair = (len(check_turns) == 2 and check_turns[0] <= 2 and check_turns[1] - check_turns[0] == 2
                    and bridges == len(between) == 1
                    and (ends_in_mate or gain >= 150
                         or (score is not None and score >= chess.engine.Cp(100))))
    # A quiet mating threat may first require parrying the opponent's checks.
    # Only use this exception for an actual mate reached on the board.
    parried_mate = (ends_in_mate and streak >= 2 and check_turns[0] == 4 and 1 in quiet
                    and bool(_bridge_signal(*quiet[1])) and all(quiet[turn][0].is_check() for turn in (2, 3)))
    if not (continuous or bridged or bridged_pair or parried_mate):
        return None
    return CheckSequence(check_turns[0], check_turns[1], len(check_turns), turns, streak, narrow,
                         first_replies, gain, repeats, bridges, ends_in_mate)


def pressure_quality(anchor, score, *, bridge=False):
    if anchor == score or keeps_quality(anchor, score):
        return True
    return (bridge and not anchor.is_mate() and not score.is_mate()
            and score >= chess.engine.Cp(300) and anchor.score() - score.score() <= 150)


def _check_frontier_ok(anchor, score, *, bridge=False, is_check=False):
    if pressure_quality(anchor, score, bridge=bridge):
        return True
    return (is_check and not anchor.is_mate() and not score.is_mate()
            and score.score() >= -45 and anchor.score() - score.score() <= 45)


def _pressure_option(board, anchor, control, line, *, verified=None, conditional=False, bridge=False):
    score = line.score.pov(board.turn)
    if not (pressure_quality(anchor.score.pov(board.turn), score, bridge=bridge)
            and pressure_quality(control.score.pov(board.turn), score, bridge=bridge)):
        return None
    sequence = _check_sequence(board, line.pv, score)
    if sequence is None or sequence.repeats and score > chess.engine.Cp(_LEVEL):
        return None
    mate = score.mate()
    if mate is not None and mate > 0 and not conditional:
        priority, role = 4, "حملهٔ پیوسته به مات"
        result = f"استاک‌فیش در این خط مات در {mate} دیده است."
    elif score >= chess.engine.Cp(100):
        priority, role = 3, "فشار با کیش · حفظ برتری"
        result = "ارزیابی حرکت با بهترین دفاع بررسی‌شده برتری را حفظ می‌کند."
    elif score >= chess.engine.Cp(-_LEVEL):
        priority, role = 2, "فشار با کیش"
        result = "خط در ارزیابی استاک‌فیش در حدود تعادل یا بهتر می‌ماند."
    else:
        priority, role = 1, "ضدحمله با کیش"
        result = "ارزیابی حرکت همچنان به نفع حریف است."
    if conditional:
        role = "فشار با کیش در شاخهٔ پذیرش" if verified else "تدارک کیش در شاخهٔ بررسی‌شده"
    if sequence.repeats:
        result = "تکرار در همین خط رخ می‌دهد و به پاسخ‌های حریف وابسته است."
    elif sequence.ends_in_mate and conditional:
        result += " شاخهٔ نمایش‌داده‌شده به مات می‌رسد."
    elif sequence.material_gain >= 200:
        result += f" این شاخه حدود {sequence.material_gain / 100:g} پیاده سود مادی دارد."
    reason = (f"در این شاخه {sequence.checks} کیش و {sequence.streak} کیش پیاپی دیده شد. "
              f"{'بین موج‌های کیش، ' + str(sequence.bridges) + ' حرکت پیونددهنده وجود دارد. ' if sequence.bridges else ''}{result}")
    review = verified if verified else drop_special_grade(review_played_move(board, control, line))
    if review.label not in PRACTICE_GRADES and not bridge:
        return None
    demand = move_demand(board, line)
    steps = 2 * sequence.second - 1
    skill = Skill.FUNDAMENTALS if steps == 3 and sequence.first_replies == 1 else Skill.PATTERNS
    demand = MoveDemand(role, reason, max(demand.skill, skill) if demand.clear_idea else skill,
                        max(demand.calculation_plies, steps))
    return PressureOption(review, role, reason, demand, priority, sequence, conditional=conditional, bridge=bridge)


def _preview_sharp_check(board, anchor, line):
    if len(line.pv) < 2 or not board.gives_check(line.move):
        return None
    score = line.score.pov(board.turn)
    if not pressure_quality(anchor.score.pov(board.turn), score):
        return None
    after = board.copy(stack=False)
    after.push(line.move)
    replies = after.legal_moves.count()
    double_chk = len(after.checkers()) >= 2
    disc_chk = discovered_check(board, line.move, after)
    offers = tactical_acceptances(board, line.move, after)
    if not (double_chk or disc_chk or offers or replies <= 2):
        return None
    review = drop_special_grade(review_played_move(board, anchor, line))
    if review.label not in PRACTICE_GRADES:
        return None
    if double_chk:
        role = "فشار با کیش · کیش دوگانه"
        reason = f"کیش دوگانه شاه حریف را وادار به جابه‌جایی می‌کند ({replies} پاسخ قانونی)."
    elif disc_chk:
        role = "فشار با کیش · کیش کشفی"
        reason = f"با کناررفتن مهره، مسیر کیش کشفی باز می‌شود ({replies} پاسخ قانونی)."
    elif offers:
        role = "فشار با کیش · کیش قربانی‌دار"
        reason = "این کیش با فشار تاکتیکی همراه است و دفاع‌های حریف در حال بررسی عمیق‌اند."
    else:
        role = "فشار با کیش · پاسخ‌های محدود"
        reason = f"حریف پس از این کیش فقط {replies} پاسخ قانونی دارد."
    seq = CheckSequence(1, 1, 1, 1, 1, int(replies <= 3), replies, 0, False, 0, replies == 0)
    demand = MoveDemand(role, reason, Skill.FUNDAMENTALS if replies <= 2 else Skill.PATTERNS, 3)
    return PressureOption(review, role, reason, demand, 2 if score >= chess.engine.Cp(-_LEVEL) else 1, seq)


def preview_check_pressure(board, baseline):
    if not complete_frame(baseline) or board.is_game_over():
        return PressureReport(())
    anchor = max(baseline, key=lambda line: line.score.pov(board.turn))
    options = [option for line in baseline
               if (option := _pressure_option(board, anchor, anchor, line,
                                             bridge=bool(_root_bridge(board, line.move))))]
    seen = {option.review.move for option in options}
    for line in baseline:
        if line.move not in seen and (sharp := _preview_sharp_check(board, anchor, line)):
            options.append(sharp)
    return PressureReport(tuple(options))


def pressure_for_verified_offer(board, review):
    """Describe the conditional checks in an independently verified sacrifice."""
    if not review.sacrifice or review.label != "Brilliant":
        return None
    option = _pressure_option(board, review, review, review, verified=review, conditional=True)
    if not option:
        return None
    return replace(option, reason=f"{review.reason} {option.reason}")


def _perpetual_options(board, checks, cancelled, anchor, *, detailed):
    losing = anchor < chess.engine.Cp(-_LEVEL)
    proof_budget = {"time_budget": 0.60, "node_budget": 2000} if detailed else {}
    for move, proof in prove_perpetual_checks(board, checks, cancelled, **proof_budget).items():
        sequence = _check_sequence(board, proof.moves)
        if sequence is None:
            continue
        role = "نجات با کیش دائم قطعی" if losing else "کیش دائم قطعی"
        repeat = "پنج‌باره" if proof.rule == chess.Termination.FIVEFOLD_REPETITION else "سه‌باره"
        reason = f"در برابر همهٔ پاسخ‌های قانونی، ادامهٔ کیش به تکرار {repeat} و تساوی قابل ثبت می‌رسد."
        if proof.rule == chess.Termination.THREEFOLD_REPETITION:
            reason += " بازیکن می‌تواند تساوی را مطالبه کند."
        score = chess.engine.PovScore(chess.engine.Cp(0), board.turn)
        review = MoveReview(move, board.san(move), "Good", reason, score, proof.moves, 0, 0, False)
        plies = len(proof.moves)
        skill = Skill.CALCULATION if plies <= 7 else Skill.ADVANCED if plies <= 9 else Skill.EXPERT
        yield PressureOption(review, role, reason, MoveDemand(role, reason, skill, plies), 5 if losing else 2,
                             sequence, proven=True)


def _budget(deadline, cap):
    return min(cap, max(0.0, deadline - monotonic())) if deadline is not None else cap


def _time_left(deadline, minimum=0.18):
    return _budget(deadline, minimum + 1.0) >= minimum


def _nominate(engine, scout, board, baseline, cancelled, survey, hint, *, detailed, deadline=None):
    direct_checks, sacrificial_starters, king_cage_starters = [], [], []
    known = {line.move for line in baseline}
    after = board.copy(stack=False)
    for move in board.legal_moves:
        if cancelled.is_set():
            raise AnalysisInterrupted
        if move in known:
            continue
        after.push(move)
        if after.is_check():
            sac_check = bool(tactical_acceptances(board, move, after))
            double_check = len(after.checkers()) >= 2
            direct_checks.append((move.promotion in UNDERPROMOTION_COSTS, sac_check or double_check,
                                  -after.legal_moves.count(), move.uci(), move))
        else:
            offers = tactical_acceptances(board, move, after)
            bridge = _bridge_signal(board, move, after, offers=offers)
            if offers:
                sacrificial_starters.append((bridge, max(offers.values()), move.uci(), move))
            elif bridge:
                king_cage_starters.append((bridge, hint.rank(board, move), move.uci(), move))
        after.pop()
    exact = hint.exact_move
    heads = [exact] if exact is not None and exact != baseline[0].move and board.is_legal(exact) else []
    nominated = {item.move for item in survey.lines}
    searcher = scout if survey.name else engine
    for family in (direct_checks, sacrificial_starters, king_cage_starters):
        group = tuple(item[-1] for item in sorted(family, reverse=True))
        scouted = tuple(item.move for item in survey.lines if item.move in group)
        # Keep checking underpromotions even if absent from the scout's frame.
        promotions = tuple(move for move in group if move.promotion in UNDERPROMOTION_COSTS)
        if _time_left(deadline, 0.14):
            try:
                probed = searched(searcher, board, group[:18], 3 if detailed else 2, _budget(deadline, 0.28),
                                  cancelled, depth=16)
            except _SEARCH_FAILURES:
                probed = ()
        else:
            probed = ()
        if survey.name:
            nominated.update(item.move for item in probed)
        heads.extend(tuple(dict.fromkeys((*promotions, *scouted, *(item.move for item in probed if item.move in group))))
                     [:5 if detailed else 4])
    return tuple(dict.fromkeys(heads)), nominated


def _root_line(board, line, prefix, tail):
    return join_line(board, replace(line, pv=tuple(prefix)), len(prefix), tail)


def _checking_steps(engine, position, baseline, cancelled, *, detailed, deadline=None):
    anchor = baseline[0]
    cp = anchor.score.pov(position.turn)
    found = [item for item in baseline if position.gives_check(item.move)
             and pressure_quality(cp, item.score.pov(position.turn), bridge=False)]
    if found:
        return tuple(found[:2])
    checks = tuple(move for move in position.legal_moves if position.gives_check(move))
    if not checks or not _time_left(deadline, 0.12):
        return ()
    roots = (anchor.move, *checks)
    # Include the unrestricted leader as a same-depth control for the checks.
    frame = searched(engine, position, roots, min(5, len(roots)),
                     _budget(deadline, 0.26 if detailed else 0.16), cancelled, depth=17)
    if not complete_frame(frame, minimum=13):
        return ()
    return tuple(item for item in frame if item.move in checks
                 and pressure_quality(cp, item.score.pov(position.turn))
                 and pressure_quality(frame[0].score.pov(position.turn), item.score.pov(position.turn)))[:2]


def _checking_step(engine, position, baseline, cancelled, *, detailed):
    steps = _checking_steps(engine, position, baseline, cancelled, detailed=detailed)
    return steps[0] if steps else None


def _quiet_steps(position, baseline, has_check, bridges):
    king = position.king(not position.turn)
    exposed = chess.square_file(king) in range(2, 6) or chess.square_rank(king) not in (0, 7)
    if bridges >= 2 or not (has_check or exposed):
        return ()
    result = []
    for item in baseline:
        signal = _root_bridge(position, item.move)
        if signal and pressure_quality(baseline[0].score.pov(position.turn),
                                       item.score.pov(position.turn), bridge=True):
            result.append((signal, item.score.pov(position.turn), item.move.uci(), item))
    return tuple(item[-1] for item in sorted(result, reverse=True))


def _guided_check_rollout(engine, board, anchor, control, line, defense, cancelled, *, detailed,
                          bridge=False, conditional=False, deadline=None):
    position = board.copy()
    position.push(line.move)
    defense = finish_mate_pv(engine, position, defense, board.turn, cancelled)
    estimate = _root_line(board, line, (line.move,), defense)
    root_cp = anchor.score.pov(board.turn)
    if not pressure_quality(root_cp, estimate.score.pov(board.turn), bridge=bridge):
        return None
    best = _pressure_option(board, anchor, control, estimate, conditional=conditional, bridge=bridge)
    if not position.is_legal(defense.move):
        return best
    position.push(defense.move)
    prefix = (line.move, defense.move)
    horizon = 16 if detailed else 12
    has_check = board.gives_check(line.move)
    bridges = 0
    for _ in range(2, horizon + 1, 2):
        if position.is_game_over() or (best and best.sequence.ends_in_mate) or not _time_left(deadline, 0.16):
            break
        baseline = searched(engine, position, None, 3,
                            _budget(deadline, 0.38 if detailed or (conditional and bridge) else 0.18),
                            cancelled, depth=17)
        if not complete_frame(baseline, minimum=13):
            break
        checks_here = _checking_steps(engine, position, baseline, cancelled, detailed=detailed, deadline=deadline)
        quiet = not checks_here
        steps = checks_here if checks_here else _quiet_steps(position, baseline, has_check, bridges)
        continuation = None
        for step in steps:
            if not _time_left(deadline, 0.14):
                break
            after = position.copy()
            after.push(step.move)
            path = (*prefix, step.move)
            if quiet and (offers := tactical_acceptances(position, step.move, after)) and _time_left(deadline, 0.35):
                verified, _ = verify_sacrifice(engine, position, baseline[0], step, offers, cancelled,
                                               seconds=_budget(deadline, 1.25), depth=24)
                if verified and verified.review.sacrifice and verified.review.label == "Brilliant":
                    joined = _root_line(board, estimate, prefix, verified.review)
                    candidate = _pressure_option(board, anchor, control, joined, conditional=True, bridge=bridge)
                    if candidate and (not best or _sequence_rank(candidate) > _sequence_rank(best)):
                        best = replace(candidate, reason=f"{candidate.reason} {verified.reason}")
                    if best and best.sequence.ends_in_mate:
                        return best
            if not _time_left(deadline, 0.14):
                break
            replies = searched(engine, after, None, 1, _budget(deadline, 0.30 if detailed else 0.17),
                               cancelled, depth=17)
            if not complete_frame(replies, minimum=13):
                if after.is_checkmate():
                    joined = _root_line(board, estimate, prefix, step)
                    candidate = _pressure_option(board, anchor, control, joined, conditional=conditional, bridge=bridge)
                    if candidate and (not best or _sequence_rank(candidate) > _sequence_rank(best)):
                        best = candidate
                continue
            reply = finish_mate_pv(engine, after, replies[0], board.turn, cancelled)
            defended = _root_line(board, estimate, path, reply)
            if not pressure_quality(root_cp, defended.score.pov(board.turn), bridge=bridge):
                continue
            candidate = _pressure_option(board, anchor, control, defended, conditional=conditional, bridge=bridge)
            if candidate and (not best or _sequence_rank(candidate) > _sequence_rank(best)):
                best = candidate
            if best and best.sequence.ends_in_mate:
                return best
            after.push(reply.move)
            if quiet and not after.is_game_over():
                if not _time_left(deadline, 0.16):
                    continue
                resumed = searched(engine, after, None, 3, _budget(deadline, 0.22), cancelled, depth=16)
                if not complete_frame(resumed, minimum=13) or not _checking_steps(
                        engine, after, resumed, cancelled, detailed=detailed, deadline=deadline):
                    continue
            continuation = after, defended, (*path, reply.move)
            break
        if not continuation:
            break
        position, estimate, prefix = continuation
        bridges += int(quiet and has_check)
        has_check |= not quiet
    return best


def _sequence_rank(option):
    seq = option.sequence
    return (option.priority, seq.ends_in_mate, seq.streak, seq.checks, seq.narrow, -seq.first)


def _forcing_check_option(board, anchor, control, line, after, replies):
    """Surface concrete forcing single-checks (narrow reply, king stripping, or defensive cliff)."""
    if not board.gives_check(line.move) or not complete_frame(replies, minimum=13):
        return None
    first = replies[0]
    defended = _root_line(board, line, (line.move,), first)
    score = defended.score.pov(board.turn)
    anchor_pov = anchor.score.pov(board.turn)
    eval_1 = score.score(mate_score=10000)
    cliff_cp = max(0, replies[1].score.pov(board.turn).score(mate_score=10000) - eval_1) if len(replies) >= 2 else 0
    legal_replies = after.legal_moves.count()
    sound = pressure_quality(anchor_pov, score, bridge=True)
    if not sound and cliff_cp >= 120 and not anchor_pov.is_mate() and not score.is_mate():
        sound = anchor_pov.score() - score.score() <= 45 and score.score() >= -45
    if not sound:
        return None
    replied = after.copy(stack=False)
    if after.is_legal(first.move):
        replied.push(first.move)
    double_chk = len(after.checkers()) >= 2
    disc_chk = discovered_check(board, line.move, after)
    mover = board.turn
    heavy = after.pieces(chess.QUEEN, not mover) | after.pieces(chess.ROOK, not mover)
    fork_targets = after.attacks(line.move.to_square) & after.pin(mover, line.move.to_square) & heavy
    checking_fork = bool(fork_targets) and not board.is_capture(line.move)
    strips_castle = board.has_castling_rights(after.turn) and not replied.has_castling_rights(after.turn)
    gain = material(replied, mover) - material(board, mover)
    narrow = legal_replies <= 3
    if not (cliff_cp >= 110 or double_chk or disc_chk or checking_fork or legal_replies == 1
            or (narrow and (strips_castle or gain >= 100 or eval_1 >= 120))):
        return None
    review = drop_special_grade(review_played_move(board, control, defended))
    if review.label in ("Mistake", "Blunder"):
        return None
    if cliff_cp >= 110 and len(replies) >= 2:
        role = f"فشار با کیش · پرتگاه دفاعی ({cliff_cp / 100:.1f} پیاده)"
        second_san = after.san(replies[1].move) if after.is_legal(replies[1].move) else ""
        reason = (f"این کیش حریف را روی تک‌دفاع {after.san(first.move)} قرار می‌دهد؛ "
                  f"در صورت لغزش (مثلاً {second_san}) ارزیابی {cliff_cp / 100:.1f} پیاده به سود شما می‌پرد.")
        priority = 3 if eval_1 >= 80 or cliff_cp >= 180 else 2
    elif double_chk:
        role = "فشار با کیش · کیش دوگانه"
        reason = f"کیش دوگانه شاه حریف را مجبور به فرار می‌کند ({legal_replies} پاسخ قانونی؛ بهترین دفاع {after.san(first.move)})."
        priority = 3 if eval_1 >= 80 else 2
    elif checking_fork:
        role = "فشار با کیش · چنگال با کیش"
        reason = f"این کیش هم‌زمان به شاه و مهرهٔ سنگین حریف فشار می‌آورد (بهترین دفاع {after.san(first.move)})."
        priority = 3 if eval_1 >= 100 else 2
    elif disc_chk:
        role = "فشار با کیش · کیش کشفی"
        reason = f"مهره با کناررفتن مسیر کیش کشفی را باز می‌کند (بهترین دفاع {after.san(first.move)})."
        priority = 3 if eval_1 >= 100 else 2
    elif strips_castle:
        role = "فشار با کیش · سلب حق قلعه"
        reason = f"این کیش حریف را وادار به {after.san(first.move)} می‌کند و حق قلعهٔ شاه حریف از بین می‌رود."
        priority = 2
    elif legal_replies == 1:
        role = "فشار با کیش · پاسخ اجباری"
        reason = f"حریف در برابر این کیش تنها یک پاسخ قانونی ({after.san(first.move)}) دارد و ابتکار عمل حفظ می‌شود."
        priority = 2
    else:
        role = "فشار با کیش · محدودکردن شاه"
        reason = f"این کیش پاسخ‌های حریف را به {legal_replies} گزینه محدود می‌کند و فشار روی شاه ادامه دارد."
        priority = 2 if eval_1 >= 0 else 1
    seq = CheckSequence(1, 1, 1, 1, 1, int(narrow), legal_replies, max(0, gain), False, 0, False)
    demand = MoveDemand(role, reason, Skill.FUNDAMENTALS if legal_replies <= 2 else Skill.PATTERNS, 3)
    return PressureOption(review, role, reason, demand, priority, seq,
                          tested_replies=len(replies), sustained_replies=1, cliff_cp=cliff_cp)


def _check_setup_options(board, pool, controls, bridges, anchor_value, refuted):
    """Fallback active king-caging / check-preparing moves when no direct check wave exists."""
    officers = board.occupied_co[board.turn] & ~(board.pawns | board.kings)
    if not (officers & board.queens or officers.bit_count() >= 2):
        return ()
    setups = []
    for line in pool.values():
        move = line.move
        if move in refuted or len(line.pv) < 3 or bridges.get(move, 0) < 3:
            continue
        score = line.score.pov(board.turn)
        if not pressure_quality(anchor_value, score):
            continue
        review = drop_special_grade(review_played_move(board, controls[move], line))
        if review.label not in PRACTICE_GRADES:
            continue
        role = "تدارک موج کیش · تنگ‌کردن حلقهٔ شاه"
        reason = "این حرکت مسیر کیش‌های تازه را باز می‌کند و خانه‌های فرار شاه حریف را می‌بندد."
        seq = CheckSequence(2, 3, 1, 2, 1, 0, 0, 0, False, 1, False)
        demand = MoveDemand(role, reason, Skill.PATTERNS, 3)
        setups.append((bridges[move], score, PressureOption(review, role, reason, demand, 1, seq, bridge=True)))
    setups.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(item[2] for item in setups[:2])


def _test_check_defenses(engine, board, anchor, control, line, cancelled, *, detailed, deadline=None):
    after = board.copy()
    after.push(line.move)
    is_check = after.is_check()
    offers = tactical_acceptances(board, line.move, after)
    bridge = bool(_bridge_signal(board, line.move, after, offers=offers))
    replies = ()
    if _time_left(deadline, 0.16):
        replies = searched(engine, after, None, 3 if (bridge or is_check) else 2,
                           _budget(deadline, 0.85 if detailed or bridge else 0.44),
                           cancelled, depth=19 if detailed else 17)
    main = _pressure_option(board, anchor, control, line, bridge=bridge)
    best_reply = line.pv[1] if len(line.pv) >= 2 else None
    tested = sustained = 0
    avoidance = []
    if complete_frame(replies, minimum=13):
        first = replies[0]
        best_reply = first.move
        defended = _root_line(board, line, (line.move,), first)
        def_pov = defended.score.pov(board.turn)
        anc_pov = anchor.score.pov(board.turn)
        cliff_cp = (max(0, replies[1].score.pov(board.turn).score(mate_score=10000)
                        - def_pov.score(mate_score=10000)) if is_check and len(replies) >= 2 else 0)
        cliff_ok = (cliff_cp >= 110 and not anc_pov.is_mate() and not def_pov.is_mate()
                    and anc_pov.score() - def_pov.score() <= 45 and def_pov.score() >= -45)
        if (first.depth + 1 >= line.depth and not cliff_ok
                and not pressure_quality(anc_pov, def_pov, bridge=bridge)):
            return None, True
        explored = _guided_check_rollout(engine, board, anchor, control, line, first, cancelled, detailed=detailed,
                                         bridge=bridge, deadline=deadline)
        main = explored or (main if first.depth + 1 < line.depth else None)
        tested, sustained = 1, int(main is not None and not main.conditional)
        for reply in replies[1:]:
            if not _time_left(deadline, 0.18):
                break
            best_cp, next_cp = (item.score.pov(after.turn) for item in (first, reply))
            peer = (best_cp == next_cp or keeps_quality(best_cp, next_cp)
                    and (not next_cp.is_mate() or (next_cp.mate() or 0) > 0)
                    and (best_cp.is_mate() or next_cp.is_mate() or best_cp.score() - next_cp.score() <= 150))
            if not peer and not (bridge and (not main or not main.sequence.ends_in_mate)):
                continue
            alt = _guided_check_rollout(engine, board, anchor, control, line, reply, cancelled, detailed=detailed,
                                        bridge=bridge, conditional=True, deadline=deadline)
            if peer:
                tested += 1
                sustained += int(alt is not None)
                if not alt:
                    avoidance.append(f"در دفاع هم‌سطحِ {after.san(reply.move)} ادامهٔ این موج تأیید نشد.")
            if alt and (not main or alt.sequence.ends_in_mate and not main.sequence.ends_in_mate):
                main = alt
    if (offers or line.move.promotion in UNDERPROMOTION_COSTS) and _time_left(deadline, 0.15):
        verified, _ = verify_sacrifice(engine, board, control, line, offers, cancelled,
                                       seconds=max(0.85, _budget(deadline, 1.4 if bridge else 0.95)),
                                       depth=24 if bridge else 20)
        if verified and (verified.review.label == "Brilliant" or verified.offer_verified):
            evidence = verified.review
            value = replace(line, score=evidence.score, pv=evidence.pv, depth=evidence.depth)
            conditional = not main or len(evidence.pv) > 1 and evidence.pv[1] != best_reply
            direct = _pressure_option(board, anchor, control, value, verified=evidence, conditional=conditional,
                                      bridge=True)
            if direct:
                main = direct
                tested, sustained = max(tested, 1), max(sustained, 1)
    if not main and complete_frame(replies, minimum=13):
        main = _forcing_check_option(board, anchor, control, line, after, replies)
    if not main:
        return None, False
    reason = main.reason
    if main.conditional and len(main.review.pv) > 1:
        shown = main.review.pv[1]
        if shown != best_reply and after.is_legal(shown):
            reason = f"در شاخهٔ {after.san(shown)}، {reason}"
    if best_reply is not None and after.is_legal(best_reply):
        reason += f" بهترین دفاع جست‌وجوشده {after.san(best_reply)} بود."
    if avoidance:
        reason = " ".join((reason, *avoidance))
    return replace(main, reason=reason, demand=replace(main.demand, idea=reason),
                   tested_replies=tested, sustained_replies=sustained), False


def analyze_check_pressure(engine, scout, board, broad_lines, cancelled, *, survey=None, followup=None,
                           detailed=False, on_progress=None):
    if cancelled.is_set():
        raise AnalysisInterrupted
    if not complete_frame(broad_lines) or board.is_game_over():
        return PressureReport((), detailed=detailed)
    baseline = tuple(sorted(broad_lines, key=lambda line: line.score.pov(board.turn), reverse=True))
    anchor = baseline[0]
    deadline = monotonic() + (26.0 if detailed else 18.0)
    hint = followup if followup is not None else ContinuationHint()
    survey = survey if survey is not None else scout_lines(scout, board, cancelled, detailed=detailed) if scout else ScoutLines()
    heads, nominated = _nominate(engine, scout, board, baseline, cancelled, survey, hint,
                                 detailed=detailed, deadline=deadline)
    pool = {line.move: line for line in baseline}
    bridges = {move: _root_bridge(board, move) for move in {*pool, *heads}}
    controls = dict.fromkeys(pool, anchor)
    refuted = set()
    for offset in range(0, min(len(heads), 12 if detailed else 9), 2):
        if not _time_left(deadline, 0.25):
            break
        roots = (anchor.move, *heads[offset:offset + 2])
        frame = searched(engine, board, roots, len(roots),
                         _budget(deadline, 0.65 if detailed else 0.38), cancelled, depth=19)
        if not complete_frame(frame, minimum=13, roots=roots):
            continue
        control = frame[0]
        for line in frame:
            if line.move == anchor.move:
                continue
            previous = pool.get(line.move)
            if previous and previous.depth > line.depth:
                continue
            score = line.score.pov(board.turn)
            bridge = bool(bridges[line.move])
            is_chk = board.gives_check(line.move)
            if not (_check_frontier_ok(anchor.score.pov(board.turn), score, bridge=bridge, is_check=is_chk)
                    and _check_frontier_ok(control.score.pov(board.turn), score, bridge=bridge, is_check=is_chk)):
                pool.pop(line.move, None)
                refuted.add(line.move)
                continue
            pool[line.move], controls[line.move] = line, control
    options = {line.move: option for line in pool.values()
               if (option := _pressure_option(board, anchor, controls[line.move], line, bridge=bool(bridges[line.move])))}
    anchor_value = max(line.score.pov(board.turn) for line in pool.values())
    if anchor_value <= chess.engine.Cp(50):
        checks = tuple(dict.fromkeys((*(move for move in pool if board.gives_check(move)),
                                      *(move for move in board.legal_moves if board.gives_check(move)))))
        options.update((option.review.move, option) for option in
                       _perpetual_options(board, checks, cancelled, anchor_value, detailed=detailed))

    def report():
        marked = (replace(option, nominated=move in nominated) for move, option in options.items())
        return PressureReport(tuple(marked), survey.name, survey, detailed, frozenset(refuted))

    if on_progress and options:
        on_progress(report())
    frontier = [line for line in pool.values()
                if _check_frontier_ok(anchor_value, line.score.pov(board.turn),
                                      bridge=bool(bridges[line.move]), is_check=board.gives_check(line.move))
                and not (line.move in options and options[line.move].proven)]

    def priority(line):
        move = line.move
        option = options.get(move)
        return (move.promotion in UNDERPROMOTION_COSTS, hint.rank(board, move),
                option.priority if option else 0, board.gives_check(move), bridges[move],
                line.score.pov(board.turn))

    base_limit = 6 if detailed else 4
    for idx, line in enumerate(sorted(frontier, key=priority, reverse=True)[:8 if detailed else 6]):
        if idx >= base_limit and options:
            break
        if not _time_left(deadline, 0.22):
            break
        option, rejected = _test_check_defenses(engine, board, anchor, controls[line.move], line, cancelled,
                                                detailed=detailed, deadline=deadline)
        if option:
            options[line.move] = option
        else:
            options.pop(line.move, None)
            if rejected:
                refuted.add(line.move)
        if on_progress:
            on_progress(report())
    if not options:
        for setup_opt in _check_setup_options(board, pool, controls, bridges, anchor_value, refuted):
            options[setup_opt.review.move] = setup_opt
    return report()


def ordered_pressure(board, report, band) -> tuple[PressureOption, ...]:
    def key(option):
        sequence = option.sequence
        score = option.review.score.pov(board.turn)
        mate = score.mate()
        mate_rank = (0, mate) if (mate is not None and mate > 0) else (1, 0) if mate is None else (2, -mate)
        return (-option.priority, not option.proven, option.review.label != "Brilliant",
                option.conditional, -(option.sustained_replies * 2 - option.tested_replies),
                mate_rank, not band.learning_level.fits(option.demand), -sequence.streak,
                -option.cliff_cp, sequence.first, -sequence.narrow, -sequence.checks,
                -score.score(mate_score=10000), option.review.move.uci())

    return tuple(sorted(report.options, key=key))

