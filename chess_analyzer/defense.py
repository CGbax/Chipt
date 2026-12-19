"""Look for drawing resources when the side to move is under pressure."""

from collections import Counter
from dataclasses import dataclass, replace
from time import monotonic

import chess
import chess.engine

from .coach import MIN_REVIEW_DEPTH, MoveReview, review_played_move
from .engine import AnalysisInterrupted, Candidate, EngineUnavailable
from .practice import MoveDemand, Skill, king_flights, material, move_demand, passed_pawn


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
    practical_rank: int = 0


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


def _reduces_enemy_pawns(board, after) -> bool:
    """Trade off enemy pawns when behind in material to drive toward insufficient material."""
    mover = board.turn
    if material(board, mover) > -150:
        return False
    enemy = not mover
    before_pawns = board.pieces_mask(chess.PAWN, enemy).bit_count()
    after_pawns = after.pieces_mask(chess.PAWN, enemy).bit_count()
    return 0 < after_pawns < before_pawns and after_pawns <= 2


def _is_ocb_endgame(position: chess.Board) -> bool:
    if position.queens or position.rooks or position.knights:
        return False
    wb = list(position.pieces(chess.BISHOP, chess.WHITE))
    bb = list(position.pieces(chess.BISHOP, chess.BLACK))
    if len(wb) != 1 or len(bb) != 1:
        return False
    w_col = (chess.square_file(wb[0]) + chess.square_rank(wb[0])) % 2
    b_col = (chess.square_file(bb[0]) + chess.square_rank(bb[0])) % 2
    return w_col != b_col


def _fortress_label(board: chess.Board, move: chess.Move, after: chess.Board) -> str:
    """Detect classic endgame drawing fortresses (opposite-colored bishops or wrong-corner rook pawn)."""
    mover = board.turn
    enemy = not mover
    enemy_pawns = after.pieces_mask(chess.PAWN, enemy)
    if not _is_ocb_endgame(board) and enemy_pawns.bit_count() <= 3:
        if _is_ocb_endgame(after):
            return "ocb"
        # Also detect trades (e.g. Nxd5 ...cxd5) that enter an OCB endgame after recapture.
        if board.is_capture(move):
            recaps = tuple(after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))
            if recaps:
                probe = after.copy(stack=False)
                all_ocb = True
                for cap in recaps:
                    probe.push(cap)
                    ok = _is_ocb_endgame(probe)
                    probe.pop()
                    if not ok:
                        all_ocb = False
                        break
                if all_ocb:
                    return "ocb"
    # Wrong-colored bishop + rook pawn(s) fortress when our king reaches the promotion corner.
    enemy_non_pawns = after.occupied_co[enemy] & ~(after.kings | after.pawns)
    if (enemy_pawns and enemy_non_pawns == after.pieces_mask(chess.BISHOP, enemy)
            and enemy_non_pawns.bit_count() == 1):
        bishop_sq = chess.lsb(enemy_non_pawns)
        b_col = (chess.square_file(bishop_sq) + chess.square_rank(bishop_sq)) % 2
        promo_rank = 0 if enemy == chess.BLACK else 7
        for file_idx, file_bb in ((0, chess.BB_FILE_A), (7, chess.BB_FILE_H)):
            if enemy_pawns & ~file_bb:
                continue
            corner = chess.square(file_idx, promo_rank)
            if (file_idx + promo_rank) % 2 != b_col:
                my_king = after.king(mover)
                old_king = board.king(mover)
                if my_king is not None and chess.square_distance(my_king, corner) <= 1:
                    if old_king is None or chess.square_distance(my_king, corner) < chess.square_distance(old_king, corner) or my_king == corner:
                        return "wrong_corner"
    return ""


def _stalemate_setup_move(board: chess.Board, move: chess.Move, after: chess.Board) -> bool:
    """True when `move` immobilizes our king/extra piece to arm a stalemate trap on the next move."""
    mover = board.turn
    own_non_king = (after.occupied_co[mover] & ~after.kings).bit_count()
    if own_non_king == 0 or own_non_king > 2 or after.is_check() or after.is_game_over():
        return False
    before_kf = king_flights(board, mover).bit_count()
    after_kf = king_flights(after, mover).bit_count()
    own_king = after.king(mover)
    in_corner = own_king in (chess.A1, chess.H1, chess.A8, chess.H8)
    shrank_mobility = (after_kf == 0 and before_kf > 0) or (in_corner and after_kf <= 1 and after_kf < before_kf)
    offered_extra = (after_kf == 0 and own_non_king == 2 and board.piece_type_at(move.from_square) != chess.KING
                     and any(after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])))
    if not (shrank_mobility or offered_extra):
        return False
    # Verify that on our next turn (ignoring opponent's quiet move), we have a direct capture-stalemate bait.
    probe = after.copy(stack=False)
    probe.push(chess.Move.null())
    for next_move in probe.legal_moves:
        if probe.piece_type_at(next_move.from_square) == chess.KING:
            continue
        if not (probe.gives_check(next_move) or probe.is_capture(next_move)
                or probe.is_attacked_by(not mover, next_move.to_square)):
            continue
        probe.push(next_move)
        armed = False
        for cap in probe.generate_legal_captures(to_mask=chess.BB_SQUARES[next_move.to_square]):
            probe.push(cap)
            if probe.is_stalemate():
                armed = True
            probe.pop()
            if armed:
                break
        probe.pop()
        if armed:
            return True
    return False


def _pv_checks(board: chess.Board, pv: tuple[chess.Move, ...]) -> int:
    pos = board.copy(stack=False)
    mover = board.turn
    count = 0
    for move in pv[:10]:
        if not pos.is_legal(move):
            break
        if pos.turn == mover and pos.gives_check(move):
            count += 1
        pos.push(move)
    return count


@dataclass(frozen=True, slots=True)
class _DefenseRoots:
    exact: dict[chess.Move, DrawLine]
    traps: dict[chess.Move, tuple[DrawLine, chess.Move]]
    bait_traps: frozenset[chess.Move]
    shortlist: tuple[chess.Move, ...]
    passers: tuple[chess.Square, ...]
    pawn_clears: frozenset[chess.Move]
    pawn_reduces: frozenset[chess.Move]
    fortresses: dict[chess.Move, str]
    stalemate_setups: frozenset[chess.Move]
    swindle_checks: frozenset[chess.Move]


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


def _search_roots(board, baseline, cancelled, *, detailed) -> _DefenseRoots:
    """Collect exact claims, practical stalemate/draw traps, fortresses, and active swindles."""
    mover = board.turn
    legal = tuple(board.legal_moves)
    passers = tuple(square for square in board.pieces(chess.PAWN, not mover)
                    if (chess.square_rank(square) <= 3 if mover else chess.square_rank(square) >= 4)
                    and passed_pawn(board, square, not mover))
    own_pieces = board.occupied_co[mover].bit_count()
    own_non_pawns = (board.occupied_co[mover] & ~board.pawns).bit_count()
    possible_stalemate = own_pieces <= 6 or own_non_pawns <= 3 or len(legal) <= 14
    losing = bool(baseline and (
        (baseline[0].score.pov(mover).mate() or 0) < 0
        or (baseline[0].score.pov(mover).score() or 0) <= -180
    ))
    has_heavy = bool(board.occupied_co[mover] & (board.queens | board.rooks))
    exact, traps, fortresses = {}, {}, {}
    bait_traps, pawn_clears, pawn_reduces, stalemate_setups, swindle_checks = set(), set(), set(), set(), set()
    ranked, checks, all_checks = [], [], []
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
        reduces_pawn = capture and not clears_pawn and _reduces_enemy_pawns(board, position)
        if reduces_pawn:
            pawn_reduces.add(move)
        fortress = _fortress_label(board, move, position)
        if fortress:
            fortresses[move] = fortress
        rule = _draw_rule(position)
        if rule:
            exact[move] = DrawLine(rule, (move,))
        replies = tuple(position.legal_moves)
        check = position.is_check()
        if check:
            all_checks.append((len(replies), move.uci(), move))
            if len(replies) == 1:
                checks.append(move)
            if (losing and has_heavy and 1 <= len(replies) <= 4
                    and not any(position.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))):
                swindle_checks.add(move)
        trap_quality = 0
        if not rule and (possible_stalemate or capture or (check and len(replies) <= 4)):
            draws, bait_draws, capture_draws, avoid = [], [], [], []
            for reply in replies:
                is_cap_reply = position.is_capture(reply)
                is_bait_reply = (is_cap_reply and reply.to_square == move.to_square) or bool(reply.promotion)
                position.push(reply)
                condition = _draw_rule(position)
                position.pop()
                if condition:
                    line_draw = DrawLine(condition, (move, reply))
                    draws.append(line_draw)
                    if is_bait_reply:
                        bait_draws.append(line_draw)
                    if is_cap_reply:
                        capture_draws.append(line_draw)
                else:
                    avoid.append(reply)
            if draws:
                witness = _longest_witness(bait_draws or capture_draws or draws)
                if not avoid:
                    exact[move] = witness
                else:
                    # Ignore implausible traps where opponent has many legal moves and only an obscure quiet move draws.
                    plausible = bool(bait_draws or capture_draws or (check and len(replies) <= 4) or len(replies) <= 5)
                    if plausible:
                        traps[move] = witness, avoid[0]
                        if bait_draws or (capture_draws and (check or possible_stalemate)):
                            bait_traps.add(move)
                            trap_quality = 2 if bait_draws else 1
        is_setup = (not rule and move not in traps and possible_stalemate
                    and _stalemate_setup_move(board, move, position))
        if is_setup:
            stalemate_setups.add(move)
        position.pop()
        if (move in traps or clears_pawn or bool(fortress) or is_setup or move in swindle_checks
                or reduces_pawn or check or capture or block or move.promotion):
            priority = (
                trap_quality, move in traps, clears_pawn, bool(fortress),
                is_setup, move in swindle_checks, reduces_pawn,
                check and len(replies) <= 2, bool(move.promotion), check, block, capture,
            )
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
        deadline = monotonic() + (0.26 if detailed else 0.14)
        remaining = 2000 if detailed else 950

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
                if plies <= 2:
                    forcing = [m for m in replies if position.gives_check(m) or position.is_capture(m) or m.promotion]
                    if forcing:
                        replies = forcing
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

        # Prioritize traps, pawn clears, and narrow checks before baseline so 5 passive
        # Stockfish lines never starve a forced mad-rook stalemate proof.
        narrow_checks = tuple(m for _, _, m in sorted(all_checks)[:4])
        candidates = dict.fromkeys((*traps, *pawn_clears, *checks, *narrow_checks,
                                    *(line.move for line in baseline), *shortlist))
        for move in tuple(candidates)[:10 if detailed else 7]:
            position.push(move)
            proof = prove(5 if detailed else 4)
            position.pop()
            if proof:
                exact[move] = _prepend(move, proof)
    return _DefenseRoots(
        exact, traps, frozenset(bait_traps), shortlist, passers,
        frozenset(pawn_clears), frozenset(pawn_reduces), fortresses,
        frozenset(stalemate_setups), frozenset(swindle_checks),
    )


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


def _safe(board, best, line, *, is_trap=False, is_bait=False, clears_last_pawn=False,
          is_fortress=False, is_setup=False, is_swindle=False, reduces_pawns=False):
    anchor = best.score.pov(board.turn)
    score = line.score.pov(board.turn)
    if score >= anchor:
        return True
    anchor_mate, score_mate = anchor.mate(), score.mate()
    if anchor_mate is not None or score_mate is not None:
        # In a forced-mate or dead-lost endgame, prefer a real stalemate trap or active
        # drawing resource over passively getting mated, unless it walks into mate-in-3.
        if anchor_mate is not None and anchor_mate <= -4 and score_mate is not None and score_mate <= -4:
            if is_trap and (is_bait or (score_mate - anchor_mate) <= 4):
                return True
            if (clears_last_pawn or is_fortress or is_setup or is_swindle) and score_mate <= -5 and (score_mate - anchor_mate) <= 4:
                return True
        if (is_trap and is_bait and anchor_mate is None and anchor.score() <= -450
                and score_mate is not None and score_mate <= -4):
            return True
        return False
    anchor_cp, score_cp = anchor.score(), score.score()
    drop = anchor_cp - score_cp
    # In dead-lost positions (<= -500cp), centipawn differences are meaningless;
    # strongly prefer stalemate traps, pawn clears, fortresses, and perpetual swindles.
    if anchor_cp <= -500:
        if is_trap and drop <= (550 if is_bait else 320):
            return True
        if (clears_last_pawn or is_fortress) and drop <= 260:
            return True
        if (is_setup or is_swindle or reduces_pawns) and drop <= 200:
            return True
    # In clearly hopeless positions (<= -300cp), still allow practical drawing attempts.
    elif anchor_cp <= -300:
        if is_trap and drop <= (280 if is_bait else 200):
            return True
        if (clears_last_pawn or is_fortress) and drop <= 160:
            return True
        if (is_setup or is_swindle or reduces_pawns) and drop <= 120:
            return True
    # Don't turn a salvageable or drawing position into a loss for the sake of a trick.
    return drop <= 30 and (anchor_cp < -25 or score_cp >= -25)


def _move_safe(board, leader, line, roots: _DefenseRoots) -> bool:
    move = line.move
    return _safe(
        board, leader, line,
        is_trap=move in roots.traps,
        is_bait=move in roots.bait_traps,
        clears_last_pawn=move in roots.pawn_clears,
        is_fortress=move in roots.fortresses,
        is_setup=move in roots.stalemate_setups,
        is_swindle=move in roots.swindle_checks,
        reduces_pawns=move in roots.pawn_reduces,
    )


def _compared_defenses(engine, board, baseline, roots: _DefenseRoots, cancelled, *, detailed):
    controls = tuple(line.move for line in baseline[:2])
    known = {line.move for line in baseline}
    new = tuple(move for move in roots.shortlist if move not in known)[:14 if detailed else 10]
    if not new:
        return baseline
    scout = engine.analyse(board, depth=17, multipv=min(3, len(new)), root_moves=new,
                           time_limit=0.9 if detailed else 0.5, cancel_event=cancelled)
    priority_picks = []
    for group in (roots.bait_traps, roots.traps, roots.pawn_clears, roots.fortresses,
                  roots.stalemate_setups, roots.swindle_checks, roots.pawn_reduces):
        pick = next((m for m in new if m in group and m not in priority_picks), None)
        if pick is not None:
            priority_picks.append(pick)
    nominees = [line.move for line in scout]
    for idx, pick in enumerate(priority_picks[:3], start=1):
        if pick not in nominees[:idx]:
            nominees.insert(min(idx, len(nominees)), pick)
    finalists = (*controls, *tuple(dict.fromkeys(nominees))[:3 if detailed else 2])
    if len(finalists) == len(controls):
        return baseline
    minimum_depth = max(MIN_REVIEW_DEPTH, *(line.depth for line in baseline[:2]))
    target_depth = max(23 if detailed else 19, minimum_depth)
    compared = engine.analyse(board, depth=target_depth, multipv=len(finalists), root_moves=finalists,
                              time_limit=3.2 if detailed else 2.2, cancel_event=cancelled)
    peers = _same_depth(compared, controls, minimum_depth)
    if peers:
        leader = max(peers, key=lambda line: line.score.pov(board.turn))
        if any(line.move not in known and _move_safe(board, leader, line, roots) for line in peers):
            # Preserve any special drawing resource that was already in baseline[2:].
            peer_moves = {line.move for line in peers}
            preserved = tuple(
                line for line in baseline[2:]
                if line.move not in peer_moves
                and (line.move in roots.traps or line.move in roots.pawn_clears
                     or line.move in roots.fortresses or line.move in roots.stalemate_setups
                     or line.move in roots.swindle_checks or line.move in roots.pawn_reduces)
            )
            return (*peers, *preserved)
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
    steps = max(len(proof.moves), 2 if conditional and len(proof.moves) <= 2 else (3 if conditional else 1))
    if conditional:
        skill = Skill.FUNDAMENTALS if len(proof.moves) <= 2 else Skill.PATTERNS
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
            return -option.priority, -option.practical_rank, True, 0
        score = option.review.score.pov(board.turn).score(mate_score=10000)
        teaching = demand.skill + (demand.calculation_plies - 1) * 0.35
        gap = max(0, anchor - score)
        return (-option.priority, -option.practical_rank, not (demand.clear_idea and level.fits(demand)),
                gap * 0.15 + teaching * level.clarity_weight)

    return tuple(sorted(report.options, key=cost))


def analyze_defense(engine, board, baseline, cancelled, *, detailed=False):
    current_claim = _draw_rule(board)
    roots = _search_roots(board, baseline, cancelled, detailed=detailed)
    exact = roots.exact
    lines = baseline
    if not exact and current_claim not in _CLAIMS:
        try:
            lines = _compared_defenses(engine, board, baseline, roots, cancelled, detailed=detailed)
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
        option = DefenseOption(review, role, reason, 4, _draw_demand(proof, role, reason), practical_rank=5)
        options.append((option.priority, option.practical_rank, -len(proof.moves), option))
    for line in lines:
        if line.move in exact or not _move_safe(board, best, line, roots):
            continue
        score = line.score.pov(board.turn)
        review = review_played_move(board, best, line, runner_up=runner)
        witness, cycle = _line_draw(board, line)
        trap = roots.traps.get(line.move)
        fortress = roots.fortresses.get(line.move, "")
        proof = None
        practical_rank = 0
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
            elif fortress == "ocb":
                role = "دژ فیل ناهمرنگ"
                reason = "ساده‌سازی به آخر بازی فیل‌های ناهمرنگ شانس مساوی و ساخت دژ را تثبیت می‌کند."
            elif fortress == "wrong_corner":
                role = "دژ گوشهٔ ناهمرنگ"
                reason = "رساندن شاه به گوشهٔ ناهمرنگِ فیل حریف، پیادهٔ ستون کناری را بی‌اثر و بازی را مساوی می‌کند."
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
            practical_rank = 4 if line.move in roots.bait_traps else 1
        elif line.move in roots.pawn_clears:
            role = "پاک‌کردن آخرین پیادهٔ حریف"
            reason = "حذف آخرین پیادهٔ حریف شانس ساخت دژ، پات یا مساوی با کمبود مهره را به حداکثر می‌رساند."
            priority = 2
            practical_rank = 3
        elif fortress:
            role = "دژ فیل ناهمرنگ" if fortress == "ocb" else "دژ گوشهٔ ناهمرنگ"
            reason = ("تبدیل به آخر بازی فیل‌های ناهمرنگ بهترین مسیر عملی برای ساخت دژ و مساوی است."
                      if fortress == "ocb"
                      else "شاه به سمت گوشهٔ ناهمرنگِ فیل حریف می‌رود تا جلوی ترفیع پیادهٔ کناری را بگیرد.")
            priority = 3 if score >= chess.engine.Cp(-150) else 2
            practical_rank = 3
        elif line.move in roots.stalemate_setups:
            role = "آماده‌سازی دام پات"
            reason = "با محدودکردن خانه‌های شاه خودی، زمینهٔ فداکردن آخرین مهره و ساخت دام پات در حرکت بعدی فراهم می‌شود."
            priority = 2
            practical_rank = 2
        elif line.move in roots.swindle_checks and (cycle or _pv_checks(board, line.pv) >= 2
                                                   or (best.score.pov(board.turn).score(mate_score=10000) <= -300)):
            role = "تلاش برای کیش دائم"
            reason = "در موقعیت باخته، کیش فعال روی شاه حریف تنها شانس عملی برای کشاندن بازی به تکرار یا لغزش حریف است."
            priority = 2
            practical_rank = 2
        elif line.move in roots.pawn_reduces:
            role = "کاهش پیاده‌های حریف"
            reason = "حذف پیادهٔ حریف در موقعیت عقب‌افتاده، مسیر رسیدن به کمبود مهره یا ساخت دژ مساوی را هموار می‌کند."
            priority = 2
            practical_rank = 1
        else:
            stops = _stops_passer(board, line.move, roots.passers)
            role = "مهار پیادهٔ رونده" if stops else "دفاع مقاوم"
            reason = "این ادامه در مقایسهٔ هم‌عمق، آسیب موقعیت را محدود می‌کند."
            if score.is_mate() and score.mate() < 0:
                reason = f"در طولانی‌ترین دفاعِ بررسی‌شده، حریف در {abs(score.mate())} حرکت مات می‌کند."
            priority = 1
            practical_rank = 1 if stops else 0
        if proof:
            demand = _draw_demand(proof, role, reason, conditional=True)
        elif role in ("مهار پیادهٔ رونده", "پاک‌کردن آخرین پیادهٔ حریف", "کاهش پیاده‌های حریف",
                      "دژ فیل ناهمرنگ", "دژ گوشهٔ ناهمرنگ", "آماده‌سازی دام پات", "تلاش برای کیش دائم"):
            demand = MoveDemand(role, reason, Skill.FUNDAMENTALS, 2)
        else:
            demand = move_demand(board, review, sacrifice=150 if review.label == "Brilliant" else 0)
            if not demand.clear_idea and board.gives_check(review.move):
                position = board.copy(stack=False)
                position.push(review.move)
                if position.legal_moves.count() <= 2:
                    demand = MoveDemand("محدودکردن پاسخ با کیش", "کیش تعداد پاسخ‌های حریف را محدود می‌کند.",
                                        Skill.FUNDAMENTALS, 3)
        options.append((priority, practical_rank, score.score(mate_score=10000),
                        DefenseOption(review, role, reason, priority, demand, practical_rank)))
    options.sort(key=lambda item: item[:3], reverse=True)
    # In hopeless positions where concrete drawing attempts exist, keep at most one
    # passive resistance move at the tail so useless shuffles don't clutter the panel.
    best_pov = best.score.pov(board.turn)
    if (best_pov.score(mate_score=10000) <= -300 and any(item[0] >= 2 for item in options)):
        active_opts = [item for item in options if item[0] >= 2]
        passive_opts = [item for item in options if item[0] < 2][:1]
        options = active_opts + passive_opts
    top_opt = options[0][3]
    if top_opt.priority == 2 and top_opt.role not in ("دام پات", "دام مساوی"):
        status = "تلاش فعال برای مساوی"
    else:
        status = {5: "ضدحمله در تحلیل موتور", 4: "راه تساوی تأیید شد", 3: "مسیر مساوی در تحلیل موتور",
                  2: "دام مساوی وابسته به پاسخ حریف", 1: "تساوی پیدا نشد · دفاع مقاوم"}[top_opt.priority]
    evaluation = best.score
    if (exact or current_claim in _CLAIMS) and evaluation.pov(board.turn) < chess.engine.Cp(0):
        evaluation = chess.engine.PovScore(chess.engine.Cp(0), board.turn)
    if current_claim in _CLAIMS:
        message = f"با {_DRAW_NAMES[current_claim]}، همین حالا می‌توان مطالبهٔ مساوی کرد."
        rank, prac, score_key, first = options[0]
        options[0] = rank, prac, score_key, replace(first, reason=f"{message} {first.reason}")
        status = "همین موقعیت قابل‌مطالبهٔ مساوی است"
    return DefenseReport(status, tuple(item[3] for item in options), evaluation, min(line.depth for line in lines))
