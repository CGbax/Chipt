"""Look for drawing resources when the side to move is under pressure."""

from collections import Counter
from dataclasses import dataclass, replace
from time import monotonic

import chess
import chess.engine

from .coach import MIN_REVIEW_DEPTH, MoveReview, review_played_move
from .engine import AnalysisInterrupted, Candidate, EngineUnavailable
from .practice import MoveDemand, Skill, material, move_demand, passed_pawn


_DRAW_NAMES = {
    chess.Termination.STALEMATE: "پات",
    chess.Termination.INSUFFICIENT_MATERIAL: "کمبود مهره برای مات",
    chess.Termination.THREEFOLD_REPETITION: "تکرار سه‌باره",
    chess.Termination.FIVEFOLD_REPETITION: "تکرار پنج‌باره",
    chess.Termination.FIFTY_MOVES: "قانون ۵۰ حرکت",
    chess.Termination.SEVENTYFIVE_MOVES: "قانون ۷۵ حرکت",
}
_CLAIMS = {chess.Termination.THREEFOLD_REPETITION, chess.Termination.FIFTY_MOVES}
_REPETITIONS = {chess.Termination.THREEFOLD_REPETITION, chess.Termination.FIVEFOLD_REPETITION}
_OTHER_DRAWS = {
    chess.Termination.STALEMATE,
    chess.Termination.INSUFFICIENT_MATERIAL,
    chess.Termination.FIFTY_MOVES,
    chess.Termination.SEVENTYFIVE_MOVES,
}


@dataclass(frozen=True, slots=True)
class DrawLine:
    rule: chess.Termination
    moves: tuple[chess.Move, ...] = ()
    perpetual: bool = False


@dataclass(frozen=True, slots=True)
class DefenseOption:
    review: MoveReview
    role: str
    reason: str
    priority: int = 0
    demand: MoveDemand | None = None


@dataclass(frozen=True, slots=True)
class DefenseReport:
    status: str
    options: tuple[DefenseOption, ...]
    score: chess.engine.PovScore
    depth: int = 0


@dataclass(frozen=True, slots=True)
class DrawClaim:
    rule: chess.Termination
    move: chess.Move | None = None

    @property
    def name(self):
        return _DRAW_NAMES[self.rule]


def needs_defense(board, lines) -> bool:
    if not lines or lines[0].depth < MIN_REVIEW_DEPTH:
        return False
    score = lines[0].score.pov(board.turn)
    mate = score.mate()
    if mate is not None:
        return mate < 0
    cp = score.score()
    if cp <= -110:
        return True
    if cp > 35:
        return False
    next_score = lines[1].score.pov(board.turn) if len(lines) > 1 else score
    return material(board, board.turn) <= -150 or next_score <= chess.engine.Cp(-110)


def is_hopeless(board, lines) -> bool:
    """True when the position has no realistic play left and must pivot to draw/stalemate survival."""
    if not lines or lines[0].depth < MIN_REVIEW_DEPTH:
        return False
    score = lines[0].score.pov(board.turn)
    mate = score.mate()
    if mate is not None:
        return mate < 0
    return score.score() <= -220


def _clears_last_enemy_pawn(board, after) -> bool:
    enemy = not board.turn
    before_pawns = board.pieces_mask(chess.PAWN, enemy).bit_count()
    after_pawns = after.pieces_mask(chess.PAWN, enemy).bit_count()
    return before_pawns > 0 and after_pawns == 0


def _draw_rule(board):
    # A current claim can be made by the player to move or by the previous
    # player having announced the move that produces this position.
    outcome = board.outcome()
    if outcome:
        return outcome.termination if outcome.winner is None else None
    if board.halfmove_clock >= 100:
        return chess.Termination.FIFTY_MOVES
    if board.halfmove_clock >= 8 and len(board.move_stack) >= 8 and board.is_repetition(3):
        return chess.Termination.THREEFOLD_REPETITION
    return None


def draw_claims(board) -> tuple[DrawClaim, ...]:
    """List a current claim, or the legal moves that can be declared for one."""
    current = _draw_rule(board)
    if current in _CLAIMS:
        return (DrawClaim(current),)
    if current is not None or board.is_checkmate():
        return ()
    if board.halfmove_clock < 99 and (board.halfmove_clock < 7 or len(board.move_stack) < 7
                                     or not board.can_claim_threefold_repetition()):
        return ()
    claims = []
    position = board.copy()
    for move in board.legal_moves:
        position.push(move)
        rule = _draw_rule(position)
        position.pop()
        if rule in _CLAIMS:
            claims.append(DrawClaim(rule, move))
    return tuple(sorted(claims, key=lambda claim: board.san(claim.move)))


def _prepend(move, witness):
    return replace(witness, moves=(move, *witness.moves))


def _longest_witness(witnesses):
    return max(witnesses, key=lambda witness: (witness.rule in _CLAIMS, len(witness.moves)))


def prove_perpetual_checks(board, checks, cancelled, *, time_budget=0.28, node_budget=800,
                           allow_other_draws=False) -> dict[chess.Move, DrawLine]:
    """Prove a repetition by checking on each turn against every legal reply."""
    position = board.copy()
    attacker = board.turn
    deadline = monotonic() + time_budget
    max_checks = 7
    remaining = node_budget
    root_floor = 0
    reply_limit = 8
    memo = {}
    history = Counter()
    cursor = board.copy()
    while True:
        history[cursor.epd(en_passant="legal")] += 1
        if not cursor.move_stack or cursor.is_irreversible(cursor.pop()):
            break

    def ordered_checks():
        candidates = []
        for move in tuple(position.legal_moves):
            if not position.gives_check(move):
                continue
            position.push(move)
            try:
                replies = position.legal_moves.count()
                repeats = position.halfmove_clock >= 4 and position.is_repetition(2)
                if 1 <= replies <= reply_limit or (replies and repeats and position.is_repetition(3)):
                    candidates.append((not repeats, replies, position.halfmove_clock == 0, move.uci(), move))
            finally:
                position.pop()
        return (entry[-1] for entry in sorted(candidates))

    def follow(move, checks_left, counts):
        counts = Counter() if position.is_irreversible(move) else counts
        position.push(move)
        key = position.epd(en_passant="legal")
        counts[key] += 1
        try:
            return prove(checks_left, counts, key)
        finally:
            counts[key] -= 1
            if not counts[key]:
                del counts[key]
            position.pop()

    def prove(checks_left, counts, epd):
        nonlocal remaining
        if cancelled.is_set():
            raise AnalysisInterrupted
        if remaining <= root_floor or monotonic() >= deadline:
            return None
        remaining -= 1
        rule = _draw_rule(position)
        if rule is not None:
            if rule in _REPETITIONS and max_checks - checks_left >= 2:
                return DrawLine(rule, perpetual=True)
            if allow_other_draws and rule in _OTHER_DRAWS:
                return DrawLine(rule, perpetual=False)
            return None
        key = epd, checks_left, counts[epd] >= 2
        # A future repetition can depend on another position visited on the
        # way here. Reuse a transposition only within an equivalent history.
        fifty_move_clock = position.halfmove_clock if position.halfmove_clock >= 90 else None
        signature = fifty_move_clock, frozenset(counts.items())
        bucket = memo.setdefault(key, {})
        if signature in bucket:
            return bucket[signature]
        result = try_moves(checks_left, counts)
        if remaining > root_floor and monotonic() < deadline:
            bucket[signature] = result
        return result

    def try_moves(checks_left, counts):
        our_turn = position.turn == attacker
        if our_turn:
            if not checks_left:
                return None
            moves = ordered_checks()
        else:
            moves = list(position.legal_moves)
            if len(moves) > reply_limit:
                return None
            king = position.king(position.turn)
            checkers = position.checkers()
            moves.sort(key=lambda m: (m.to_square not in checkers, m.from_square != king,
                                      bool(position.attackers(not position.turn, m.to_square))))
        witnesses = []
        for move in moves:
            result = follow(move, checks_left - int(our_turn), counts)
            if result:
                witness = _prepend(move, result)
                if our_turn:
                    return witness
                witnesses.append(witness)
            elif not our_turn:
                return None
        return _longest_witness(witnesses) if witnesses else None

    found = {}
    roots = tuple(dict.fromkeys(move for move in checks if board.is_legal(move) and board.gives_check(move)))
    for index, move in enumerate(roots):
        if cancelled.is_set():
            raise AnalysisInterrupted
        if remaining <= 0 or monotonic() >= deadline:
            break
        root_floor = remaining - max(1, remaining // (len(roots) - index))
        witness = follow(move, max_checks - 1, history)
        if witness:
            found[move] = _prepend(move, witness)
    return found


def _stops_passer(board, move, passers):
    step = -8 if board.turn else 8
    return any(move.to_square in (square, square + step) for square in passers)


def _forced_checks(board, checks, cancelled, *, detailed):
    """Prove repetitions in a sequence where each opponent reply is unique."""
    position = board.copy()
    end = monotonic() + (0.16 if detailed else 0.065)
    remaining = 440 if detailed else 190

    def follow(check, more):
        nonlocal remaining
        if cancelled.is_set():
            raise AnalysisInterrupted
        if remaining <= 0 or monotonic() >= end:
            return None
        remaining -= 1
        position.push(check)
        try:
            rule = _draw_rule(position)
            if rule:
                return DrawLine(rule, (check,), rule in _REPETITIONS)
            replies = tuple(position.legal_moves)
            if len(replies) != 1:
                return None
            reply = replies[0]
            position.push(reply)
            try:
                rule = _draw_rule(position)
                if rule:
                    return DrawLine(rule, (check, reply), rule in _REPETITIONS)
                if more:
                    for move in position.legal_moves:
                        if position.gives_check(move):
                            result = follow(move, more - 1)
                            if result:
                                return _prepend(check, _prepend(reply, result))
            finally:
                position.pop()
        finally:
            position.pop()
        return None

    found = {}
    for root in checks:
        witness = follow(root, 7 if detailed else 5)
        if witness:
            found[root] = witness
    return found


def _search_roots(board, baseline, cancelled, *, detailed):
    """Collect exact claims and traps, and nominate active defensive moves."""
    mover = board.turn
    legal = tuple(board.legal_moves)
    passers = [square for square in board.pieces(chess.PAWN, not mover)
               if (chess.square_rank(square) <= 3 if mover else chess.square_rank(square) >= 4)
               and passed_pawn(board, square, not mover)]
    own_pieces = board.occupied_co[mover].bit_count()
    own_non_pawns = (board.occupied_co[mover] & ~board.pawns).bit_count()
    possible_stalemate = own_pieces <= 6 or own_non_pawns <= 3 or len(legal) <= 14
    exact, traps, ranked, checks, all_checks, pawn_clears = {}, {}, [], [], [], set()
    position = board.copy()
    for move in legal:
        if cancelled.is_set():
            raise AnalysisInterrupted
        capture = position.is_capture(move)
        block = _stops_passer(board, move, passers)
        position.push(move)
        clears_pawn = capture and _clears_last_enemy_pawn(board, position)
        if clears_pawn:
            pawn_clears.add(move)
        rule = _draw_rule(position)
        if rule:
            exact[move] = DrawLine(rule, (move,))
        replies = tuple(position.legal_moves)
        check = position.is_check()
        if check:
            all_checks.append((len(replies), move.uci(), move))
            if len(replies) == 1:
                checks.append(move)
        if not rule and (possible_stalemate or capture or check and len(replies) <= 4):
            draws, capture_draws, avoid = [], [], []
            for reply in replies:
                is_cap_reply = position.is_capture(reply)
                position.push(reply)
                condition = _draw_rule(position)
                position.pop()
                if condition:
                    line_draw = DrawLine(condition, (move, reply))
                    draws.append(line_draw)
                    if is_cap_reply:
                        capture_draws.append(line_draw)
                else:
                    avoid.append(reply)
            if draws:
                witness = _longest_witness(capture_draws or draws)
                if not avoid:
                    exact[move] = witness
                else:
                    traps[move] = witness, avoid[0]
        position.pop()
        if move in traps or clears_pawn or check or capture or block or move.promotion:
            priority = (move in traps, clears_pawn, check and len(replies) <= 2, bool(move.promotion), check, block, capture)
            ranked.append((priority, move))

    ranked.sort(key=lambda item: (item[0], item[1].uci()), reverse=True)
    shortlist = tuple(move for _, move in ranked)
    if not exact and checks:
        priority = dict.fromkeys((*(line.move for line in baseline if line.move in checks), *checks))
        exact = _forced_checks(board, priority, cancelled, detailed=detailed)
    if not exact and all_checks and baseline and baseline[0].score.pov(mover) <= chess.engine.Cp(50):
        ordered_checks = tuple(dict.fromkeys((
            *(line.move for line in baseline if any(m == line.move for _, _, m in all_checks)),
            *(m for _, _, m in sorted(all_checks)),
        )))
        exact = prove_perpetual_checks(
            board, ordered_checks[:10 if detailed else 6], cancelled,
            time_budget=0.45 if detailed else 0.24,
            node_budget=1400 if detailed else 700,
            allow_other_draws=True,
        )
    if not exact and (possible_stalemate or board.halfmove_clock >= 90):
        # At our turns a single drawing continuation suffices. At the
        # opponent's turns every legal reply must be covered by the proof.
        deadline = monotonic() + (0.24 if detailed else 0.09)
        remaining = 1600 if detailed else 560

        def prove(plies):
            nonlocal remaining
            if cancelled.is_set():
                raise AnalysisInterrupted
            if remaining <= 0 or monotonic() >= deadline:
                return None
            remaining -= 1
            rule = _draw_rule(position)
            if rule:
                return DrawLine(rule)
            if not plies:
                return None
            our_turn = position.turn == mover
            replies = tuple(position.legal_moves)
            if not replies or (not our_turn and len(replies) > 8):
                return None
            if our_turn:
                replies = sorted(replies, key=lambda move: not (
                    position.gives_check(move) or position.is_capture(move) or move.promotion))
            proof = []
            for reply in replies:
                position.push(reply)
                result = prove(plies - 1)
                position.pop()
                if result:
                    witness = _prepend(reply, result)
                    if our_turn:
                        return witness
                    proof.append(witness)
                elif not our_turn:
                    return None
            return _longest_witness(proof) if proof else None

        candidates = dict.fromkeys((*traps, *pawn_clears, *(line.move for line in baseline), *shortlist))
        for move in tuple(candidates)[:8 if detailed else 5]:
            position.push(move)
            proof = prove(4 if detailed else 3)
            position.pop()
            if proof:
                exact[move] = _prepend(move, proof)
    return exact, traps, shortlist, passers, frozenset(pawn_clears)


def _line_draw(board, line):
    position = board.copy()
    moves = []
    repeated_check = False
    for move in line.pv[:14]:
        if not position.is_legal(move):
            break
        position.push(move)
        moves.append(move)
        if position.turn != board.turn and position.is_check() and position.is_repetition(2):
            repeated_check = True
        rule = _draw_rule(position)
        if rule:
            return DrawLine(rule, tuple(moves)), repeated_check
        if not any(position.legal_moves):
            break
    return None, repeated_check


def _same_depth(lines, controls, minimum_depth):
    by_move = {line.move: line for line in lines}
    if not all(move in by_move for move in controls):
        return ()
    depth = by_move[controls[0]].depth
    peers = tuple(line for line in lines if line.depth >= minimum_depth and abs(line.depth - depth) <= 1)
    if not all(by_move[move] in peers for move in controls):
        return ()
    return peers


def _safe(board, best, line, *, is_trap=False, clears_last_pawn=False):
    anchor = best.score.pov(board.turn)
    score = line.score.pov(board.turn)
    if score >= anchor:
        return True
    anchor_mate, score_mate = anchor.mate(), score.mate()
    if anchor_mate is not None or score_mate is not None:
        # In a forced-mate endgame, allow a genuine stalemate/draw trap unless it walks into mate-in-3.
        if is_trap and anchor_mate is not None and score_mate is not None:
            if anchor_mate <= -5 and score_mate <= -4 and (score_mate - anchor_mate) <= 3:
                return True
        return False
    anchor_cp, score_cp = anchor.score(), score.score()
    # In hopeless positions (<= -350cp), prefer active stalemate traps or clearing the last enemy pawn
    # instead of passively losing without counter-chances.
    if anchor_cp <= -350:
        if is_trap and anchor_cp - score_cp <= 200:
            return True
        if clears_last_pawn and anchor_cp - score_cp <= 120:
            return True
    # Don't turn the only drawing resource into a loss for the sake of a trap.
    return anchor_cp - score_cp <= 30 and (anchor_cp < -25 or score_cp >= -25)


def _compared_defenses(engine, board, baseline, traps, shortlisted, cancelled, *, detailed, pawn_clears=frozenset()):
    controls = tuple(line.move for line in baseline[:2])
    known = {line.move for line in baseline}
    new = tuple(move for move in shortlisted if move not in known)[:12 if detailed else 8]
    if not new:
        return baseline
    scout = engine.analyse(board, depth=17, multipv=min(3, len(new)), root_moves=new,
                           time_limit=0.9 if detailed else 0.5, cancel_event=cancelled)
    trap = next((move for move in new if move in traps), None)
    pawn_clear = next((move for move in new if move in pawn_clears and move != trap), None)
    nominees = [line.move for line in scout]
    if trap is not None and trap not in nominees[:1]:
        nominees.insert(1, trap)
    if pawn_clear is not None and pawn_clear not in nominees[:2]:
        nominees.insert(min(2, len(nominees)), pawn_clear)
    finalists = (*controls, *tuple(dict.fromkeys(nominees))[:3 if detailed else 2])
    if len(finalists) == len(controls):
        return baseline
    compared = engine.analyse(board, depth=23 if detailed else 19, multipv=len(finalists), root_moves=finalists,
                              time_limit=3.0 if detailed else 1.65, cancel_event=cancelled)
    minimum_depth = max(MIN_REVIEW_DEPTH, *(line.depth for line in baseline[:2]))
    peers = _same_depth(compared, controls, minimum_depth)
    if peers:
        leader = max(peers, key=lambda line: line.score.pov(board.turn))
        if any(line.move not in known and _safe(board, leader, line, is_trap=line.move in traps,
                                                clears_last_pawn=line.move in pawn_clears) for line in peers):
            return peers
    return baseline


def _trap_description(board, line, trap):
    proof, escape = trap
    after = board.copy(stack=False)
    after.push(line.move)
    draw = _DRAW_NAMES[proof.rule]
    reply = after.san(proof.moves[1])
    if proof.rule in _CLAIMS:
        detail = f"پس از {reply}، با {draw} می‌شود مطالبهٔ مساوی کرد."
    else:
        detail = f"اگر حریف {reply} بزند، {draw} رخ می‌دهد."
    if len(line.pv) > 1 and line.pv[1] != proof.moves[1] and after.is_legal(line.pv[1]):
        after.push(line.pv[1])
        if _draw_rule(after) is None:
            escape = line.pv[1]
        after.pop()
    return f"{detail} پاسخ {after.san(escape)} از تساوی فوری می‌گریزد."


def _draw_demand(proof, role, reason, *, conditional=False):
    steps = max(len(proof.moves), 3 if conditional else 1)
    if conditional:
        skill = Skill.PATTERNS
    elif steps == 1:
        skill = Skill.BASIC
    elif steps <= 3:
        skill = Skill.FUNDAMENTALS
    elif steps <= 5:
        skill = Skill.PATTERNS
    else:
        skill = Skill.CALCULATION if steps <= 7 else Skill.ADVANCED
    return MoveDemand(role, reason, skill, steps)


def ordered_defenses(board, report, band):
    """Prefer accessible defenses among alternatives with the same objective."""
    level = band.learning_level
    anchor = report.score.pov(board.turn).score(mate_score=10000)

    def cost(option):
        demand = option.demand
        if demand is None:
            return -option.priority, True, 0
        score = option.review.score.pov(board.turn).score(mate_score=10000)
        teaching = demand.skill + (demand.calculation_plies - 1) * 0.35
        gap = max(0, anchor - score)
        return (-option.priority, not (demand.clear_idea and level.fits(demand)),
                gap * 0.15 + teaching * level.clarity_weight)

    return tuple(sorted(report.options, key=cost))


def analyze_defense(engine, board, baseline, cancelled, *, detailed=False):
    current_claim = _draw_rule(board)
    exact, traps, shortlisted, passers, pawn_clears = _search_roots(board, baseline, cancelled, detailed=detailed)
    lines = baseline
    if not exact and current_claim not in _CLAIMS:
        try:
            lines = _compared_defenses(engine, board, baseline, traps, shortlisted, cancelled,
                                       detailed=detailed, pawn_clears=pawn_clears)
        except (OSError, EngineUnavailable, chess.engine.EngineError):
            # Keep the reliable broad search and any board-level evidence.
            pass
    if cancelled.is_set():
        raise AnalysisInterrupted
    lines = sorted(lines, key=lambda line: line.score.pov(board.turn), reverse=True)
    best = lines[0]
    runner = lines[1] if len(lines) > 1 else None
    options = []
    forced_move = board.legal_moves.count() == 1
    for move, proof in exact.items():
        score = chess.engine.PovScore(chess.engine.Cp(0), board.turn)
        grade = "Forced" if forced_move else "Best"
        review = MoveReview(move, board.san(move), grade, "", score, proof.moves, 0, 0, True)
        claim = proof.rule in _CLAIMS
        role = "مساوی قابل‌مطالبه" if claim else "مساوی قطعی"
        name = _DRAW_NAMES[proof.rule]
        if claim:
            reason = f"در ادامهٔ اجباری، {name} امکان مطالبهٔ مساوی را می‌دهد."
        elif len(proof.moves) == 1:
            reason = f"این حرکت بلافاصله به {name} و تساوی می‌رسد."
        else:
            reason = f"این حرکت دنباله‌ای اجباری تا {name} و تساوی می‌سازد."
        if proof.perpetual:
            role = f"کیش دائم · {role}"
            reason = f"حریف در این زنجیرهٔ کیش‌ها فقط پاسخ‌های مشخصی دارد. {reason}"
        option = DefenseOption(review, role, reason, 4, _draw_demand(proof, role, reason))
        options.append((option.priority, -len(proof.moves), option))
    for line in lines:
        if line.move in exact or not _safe(board, best, line, is_trap=line.move in traps,
                                           clears_last_pawn=line.move in pawn_clears):
            continue
        score = line.score.pov(board.turn)
        review = review_played_move(board, best, line, runner_up=runner)
        witness, cycle = _line_draw(board, line)
        trap = traps.get(line.move)
        proof = None
        if score >= chess.engine.Cp(100) and not witness:
            role = "ضدحمله با برتری"
            reason = "ارزیابی موتور در برابر پاسخِ بررسی‌شده به سود طرفِ در حال دفاع برگشته است."
            priority = 5
        elif witness or score >= chess.engine.Cp(-25):
            if witness:
                proof = witness
                theme = _DRAW_NAMES[witness.rule]
                check_cycle = cycle and witness.rule in (chess.Termination.THREEFOLD_REPETITION, chess.Termination.FIVEFOLD_REPETITION)
                role = "تکرار با کیش" if check_cycle else f"خط مساوی · {theme}"
                reason = f"در ادامهٔ بررسی‌شده، {theme} به دست می‌آید. نتیجه به پاسخ‌های این خط وابسته است."
            elif trap and trap[0].rule == chess.Termination.STALEMATE:
                proof = trap[0]
                role = "دفاع با دام پات"
                reason = _trap_description(board, line, trap)
            else:
                if cycle:
                    role = "امکان تکرار با کیش"
                    reason = "خط بررسی‌شده موقعیت را با کیش تکرار می‌کند. تساوی به ادامه و پاسخ حریف وابسته است."
                else:
                    role = "مسیر نزدیک به مساوی"
                    reason = "موتور در برابر پاسخِ بررسی‌شده موقعیت را نزدیک به مساوی ارزیابی می‌کند."
            priority = 3
        elif trap:
            proof, _ = trap
            role = "دام پات" if proof.rule == chess.Termination.STALEMATE else "دام مساوی"
            reason = _trap_description(board, line, trap)
            # Show the actual trapping continuation. The number is still
            # the evaluation against the opponent's strongest tested play.
            review = replace(review, pv=proof.moves)
            priority = 2
        elif line.move in pawn_clears:
            role = "پاک‌کردن آخرین پیادهٔ حریف"
            reason = "حذف آخرین پیادهٔ حریف شانس ساخت دژ، پات یا مساوی با کمبود مهره را به حداکثر می‌رساند."
            priority = 2
        else:
            role = "مهار پیادهٔ رونده" if _stops_passer(board, line.move, passers) else "دفاع مقاوم"
            reason = "این ادامه در مقایسهٔ هم‌عمق، آسیب موقعیت را محدود می‌کند."
            if score.is_mate() and score.mate() < 0:
                reason = f"در طولانی‌ترین دفاعِ بررسی‌شده، حریف در {abs(score.mate())} حرکت مات می‌کند."
            priority = 1
        if proof:
            demand = _draw_demand(proof, role, reason, conditional=True)
        elif role == "مهار پیادهٔ رونده":
            demand = MoveDemand(role, "راه پیشروی پیادهٔ حریف را ببند.", Skill.FUNDAMENTALS, 2)
        else:
            demand = move_demand(board, review, sacrifice=150 if review.label == "Brilliant" else 0)
            if not demand.clear_idea and board.gives_check(review.move):
                position = board.copy(stack=False)
                position.push(review.move)
                if position.legal_moves.count() <= 2:
                    demand = MoveDemand("محدودکردن پاسخ با کیش", "کیش تعداد پاسخ‌های حریف را محدود می‌کند.",
                                        Skill.FUNDAMENTALS, 3)
        options.append((priority, score.score(mate_score=10000), DefenseOption(review, role, reason, priority, demand)))
    options.sort(key=lambda item: item[:2], reverse=True)
    status = {5: "ضدحمله در تحلیل موتور", 4: "راه تساوی تأیید شد", 3: "مسیر مساوی در تحلیل موتور",
              2: "دام مساوی وابسته به پاسخ حریف", 1: "تساوی پیدا نشد · دفاع مقاوم"}[options[0][0]]
    evaluation = best.score
    if (exact or current_claim in _CLAIMS) and evaluation.pov(board.turn) < chess.engine.Cp(0):
        evaluation = chess.engine.PovScore(chess.engine.Cp(0), board.turn)
    if current_claim in _CLAIMS:
        message = f"با {_DRAW_NAMES[current_claim]}، همین حالا می‌توان مطالبهٔ مساوی کرد."
        rank, score, first = options[0]
        options[0] = rank, score, replace(first, reason=f"{message} {first.reason}")
        status = "همین موقعیت قابل‌مطالبهٔ مساوی است"
    return DefenseReport(status, tuple(item[2] for item in options), evaluation, min(line.depth for line in lines))
