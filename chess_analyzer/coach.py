from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Protocol

import chess
import chess.engine

from .practice import (PIECE_VALUES, MoveDemand, PracticeLevel, Skill, material, mate_in_two,
                       move_demand, practice_level, sacrifice_acceptances)
from .sacrifice_chains import SacrificeChain
from .training import creative_idea


@dataclass(frozen=True, slots=True)
class EloBand:
    minimum: int
    maximum: int

    @property
    def label(self) -> str:
        return f"{self.minimum}–{self.maximum}"

    @property
    def midpoint(self) -> int:
        return (self.minimum + self.maximum) // 2

    @property
    def learning_level(self) -> PracticeLevel:
        return practice_level(self.midpoint)

    @property
    def practice_plies(self) -> int:
        if self.maximum <= 1000:
            return 3
        if self.maximum <= 1600:
            return 5
        return 7


ELO_BANDS = tuple(EloBand(lower, lower + 200) for lower in range(400, 2600, 200))
DEFAULT_BAND = EloBand(1400, 1600)
PRACTICE_GRADES = frozenset({"Best", "Great", "Brilliant", "Good", "Forced"})
MIN_REVIEW_DEPTH = 11
MIN_SUGGESTIONS = 3


class Candidate(Protocol):
    @property
    def move(self) -> chess.Move: ...

    @property
    def score(self) -> chess.engine.PovScore: ...

    @property
    def pv(self) -> tuple[chess.Move, ...]: ...

    @property
    def depth(self) -> int: ...


@dataclass(frozen=True, slots=True)
class SacrificeEvidence:
    piece: chess.PieceType
    acceptance: str
    material_cost: int

    @property
    def theme(self):
        names = {chess.QUEEN: "وزیر", chess.ROOK: "رخ", chess.BISHOP: "فیل", chess.KNIGHT: "اسب"}
        return f"قربانی {names[self.piece]}"


@dataclass(frozen=True, slots=True)
class MoveReview:
    move: chess.Move
    san: str
    label: str
    reason: str
    score: chess.engine.PovScore
    pv: tuple[chess.Move, ...]
    depth: int
    loss: float
    is_best: bool
    is_practical: bool = False
    practical_reason: str = ""
    sacrifice: SacrificeEvidence | None = None
    chain: SacrificeChain | None = None


@dataclass(frozen=True, slots=True)
class PositionReview:
    moves: tuple[MoveReview, ...]
    practical: MoveReview | None = None
    eligible: frozenset[chess.Move] = frozenset()
    rejections: dict[chess.Move, str] = field(default_factory=dict)
    demands: dict[chess.Move, MoveDemand] = field(default_factory=dict)
    ranked: tuple[chess.Move, ...] = ()

    @property
    def best(self) -> MoveReview | None:
        return next((move for move in self.moves if move.is_best), None)


@dataclass(frozen=True, slots=True)
class QualifiedMove:
    review: MoveReview
    demand: MoveDemand
    gap: int


@dataclass(frozen=True, slots=True)
class PositionAssessment:
    """Evaluation and teaching requirements shared by every Elo setting."""

    moves: tuple[MoveReview, ...]
    suitable: tuple[QualifiedMove, ...] = ()
    rejections: dict[chess.Move, str] = field(default_factory=dict)

    def for_band(self, band: EloBand) -> PositionReview:
        level = band.learning_level
        ranks = []
        for item in self.suitable:
            demand = item.demand
            if demand.clear_idea and level.fits(demand):
                teaching_cost = demand.skill + (demand.calculation_plies - 1) * 0.35
                cost = item.review.loss + item.gap * 0.045 + teaching_cost * level.clarity_weight
                ranks.append((cost, item))
        ranks.sort(key=lambda entry: entry[0])
        ranked = tuple(item.review.move for _, item in ranks)
        selected = None
        if ranks:
            item = ranks[0][1]
            selected = replace(item.review, is_practical=True, practical_reason=item.demand.idea)
        moves = tuple(selected if selected and item.move == selected.move else item for item in self.moves)
        demands = {item.review.move: item.demand for item in self.suitable}
        return PositionReview(moves, selected, frozenset(ranked), self.rejections, demands, ranked)


_CENTRAL_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}
BRILLIANT_DEPTH = 18
GREAT_DEPTH = 15


@dataclass(frozen=True, slots=True)
class _MoveProfile:
    idea: str = ""
    sacrifice: int = 0
    forced_mate: bool = False
    material_gain: int = 0
    checking_fork: bool = False
    routine: bool = False
    sacrifice_followup: bool = False


def _profile(board: chess.Board, candidate: Candidate) -> _MoveProfile:
    move = candidate.move
    is_capture = board.is_capture(move)
    is_castling = board.is_castling(move)
    piece = board.piece_type_at(move.from_square)
    mover = board.turn
    before = material(board, mover)
    variation = board.copy(stack=False)
    variation.push(move)
    if variation.is_checkmate():
        return _MoveProfile("با این حرکت شاه حریف مات می‌شود.", forced_mate=True, routine=True)

    is_check = variation.is_check()
    reply_count = variation.legal_moves.count() if is_check else 0
    attacks = variation.attacks(move.to_square) & variation.pin(mover, move.to_square)
    targets = variation.pieces(chess.QUEEN, not mover) | variation.pieces(chess.ROOK, not mover)
    checking_fork = is_check and variation.king(not mover) in attacks and bool(attacks & targets)
    routine = is_capture and not move.promotion and (
        bool(board.move_stack and board.peek().to_square == move.to_square)
        or (board.piece_type_at(move.to_square) not in (None, chess.PAWN)
            and not any(variation.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])))
    )
    accepted_offers = []
    offered_square = move.to_square if PIECE_VALUES.get(piece, 0) > PIECE_VALUES[chess.PAWN] else None
    followup_offer = None
    followup_checks = []
    forcing_chain = is_check
    forced_replies = True
    captures = int(is_capture)
    material_after = []
    replies = candidate.pv[1:9] if candidate.pv and candidate.pv[0] == move else ()
    for reply_index, reply in enumerate(replies, start=1):
        if not variation.is_legal(reply):
            break
        defender_turn = variation.turn != mover
        if forced_replies and defender_turn:
            forced_replies = variation.legal_moves.count() == 1
        is_reply_capture = variation.is_capture(reply)
        if defender_turn and is_reply_capture:
            if reply.to_square == offered_square:
                if reply_index <= 3:
                    accepted_offers.append((reply_index, variation.san(reply)))
                offered_square = None
            elif reply.to_square == followup_offer:
                accepted_offers.append((reply_index, variation.san(reply)))
                followup_offer = None
            elif reply_index == 1 and reply in sacrifice_acceptances(board, move, variation):
                accepted_offers.append((reply_index, variation.san(reply)))
        if not defender_turn:
            if reply.from_square == offered_square:
                offered_square = None  # A later offer by the same piece is a different move.
            gives_check = variation.gives_check(reply)
            if gives_check:
                followup_checks.append(reply_index)
            forcing_chain = forcing_chain and (is_reply_capture or gives_check)
            followup_piece = variation.piece_type_at(reply.from_square)
            if accepted_offers and forcing_chain and PIECE_VALUES.get(followup_piece, 0) > PIECE_VALUES[chess.PAWN]:
                followup_offer = reply.to_square
            else:
                followup_offer = None
        captures += int(is_reply_capture)
        variation.push(reply)
        material_after.append(material(variation, mover))

    forced_mate = forced_replies and variation.turn != mover and variation.is_checkmate()
    if not forced_mate and candidate.score.pov(mover).mate() == 2:
        forced_mate = mate_in_two(board, move)

    # Check up to four plies after the capture, including both sides' replies.
    # This filters instant recaptures while allowing a delayed tactical payoff.
    for offer, (accepted_on, acceptance) in enumerate(accepted_offers):
        proof = material_after[accepted_on:accepted_on + 4]
        reference = max(before, material_after[accepted_on - 3]) if offer else before
        retained = material_after[accepted_on - 1] if forced_mate else max(proof, default=reference)
        concession = reference - retained
        if concession >= 150 and (forced_mate or len(proof) >= 2):
            later_recovery = max(material_after[accepted_on + 4:], default=retained) - retained >= 200
            forcing_reply = any(accepted_on < step <= accepted_on + 4 for step in followup_checks)
            return _MoveProfile(f"حریف با {acceptance} قربانی را می‌پذیرد و کمبود مادی فوری جبران نمی‌شود.",
                                sacrifice=concession, forced_mate=forced_mate,
                                sacrifice_followup=later_recovery or forcing_reply)

    gain = max(0, min(material_after[-2:]) - before) if len(material_after) >= 2 else 0
    if forced_mate:
        return _MoveProfile("برای پاسخ‌های قانونی حریف، ادامهٔ مات پیدا شده است.", forced_mate=True,
                            material_gain=gain, routine=routine)
    if checking_fork:
        return _MoveProfile("مهرهٔ جابه‌جا‌شده هم‌زمان به شاه و یک مهرهٔ سنگین حمله می‌کند.",
                            material_gain=gain, checking_fork=True, routine=routine)
    if gain >= 150:
        return _MoveProfile("دنبالهٔ موتور سود مادیِ پایداری نشان می‌دهد.", material_gain=gain, routine=routine)

    if is_castling:
        return _MoveProfile("قلعه‌رفتن شاه را به کناره می‌برد و رخ را فعال می‌کند.")
    if move.promotion:
        return _MoveProfile("پیاده به آخرین عرض می‌رسد و ترفیع می‌گیرد.")
    if is_capture and material_after and min(material_after) > before:
        return _MoveProfile("گرفتن مهره در کل خط اصلی سود مادی دارد.", routine=routine)
    if is_check and reply_count <= 2:
        return _MoveProfile("کیش، تعداد پاسخ‌های قانونی حریف را محدود می‌کند.", routine=routine)
    if board.fullmove_number <= 12 and not is_capture:
        back_rank = 0 if mover == chess.WHITE else 7
        if piece in {chess.KNIGHT, chess.BISHOP} and chess.square_rank(move.from_square) == back_rank:
            return _MoveProfile("یک مهرهٔ سبک از ردیف شروع وارد بازی می‌شود.")
        if piece == chess.PAWN and move.to_square in _CENTRAL_SQUARES:
            return _MoveProfile("پیاده یکی از خانه‌های مرکز را اشغال می‌کند.")
    if captures >= 3:
        return _MoveProfile("کیفیت حرکت به دنبال‌کردن چند تعویض در خط اصلی وابسته است.", routine=routine)
    if is_check:
        return _MoveProfile("حرکت با کیش همراه است.", routine=routine)
    return _MoveProfile(routine=routine)


def _expectation(board, score):
    # A position and its color mirror use the same game phase for WDL.
    return score.wdl(ply=2 * (board.fullmove_number - 1)).expectation()


def _score_loss(board: chess.Board, best: Candidate, played: Candidate) -> float:
    best_score = best.score.pov(board.turn)
    played_score = played.score.pov(board.turn)
    return max(0.0, 100 * (_expectation(board, best_score) - _expectation(board, played_score)))


def _cp_gap(best: chess.engine.Score, played: chess.engine.Score) -> int:
    best_cp, played_cp = best.score(), played.score()
    if best_cp is None or played_cp is None:
        return 0
    return max(0, best_cp - played_cp)


def _qualifies_as_sacrifice(board, best, candidate, profile, loss):
    best_score = best.score.pov(board.turn)
    score = candidate.score.pov(board.turn)
    best_mate, mate = best_score.mate(), score.mate()
    best_cp, cp = best_score.score(), score.score()
    gap_limit = 110 if (best_cp is not None and cp is not None and min(best_cp, cp) >= 400) else 55
    return (
        profile.sacrifice >= 150
        and loss <= 3.5
        and _cp_gap(best_score, score) <= gap_limit
        and (best_mate is None or best_mate < 0 or (mate is not None and 0 < mate <= best_mate + 1))
        and (best_mate != 1 or mate == 1)
        and _expectation(board, score) >= 0.48
        and (material(board, board.turn) < 300 or (mate is not None and mate > 0) or profile.sacrifice_followup)
    )


def tactical_potential(board: chess.Board, candidate: Candidate) -> bool:
    """Flag lines worth an independent tactical search, before assigning a grade."""
    profile = _profile(board, candidate)
    if profile.sacrifice or profile.material_gain or candidate.move.promotion or board.gives_check(candidate.move):
        return True
    piece = board.piece_type_at(candidate.move.from_square)
    if PIECE_VALUES.get(piece, 0) <= PIECE_VALUES[chess.PAWN]:
        return False
    position = board.copy(stack=False)
    position.push(candidate.move)
    return any(reply.to_square == candidate.move.to_square for reply in position.generate_legal_captures())


def needs_tactical_confirmation(board: chess.Board, lines: list[Candidate]) -> bool:
    if not lines:
        return False
    best = lines[0]
    for line in lines:
        if line.depth >= BRILLIANT_DEPTH:
            continue
        profile = _profile(board, line)
        if not profile.forced_mate and _qualifies_as_sacrifice(board, best, line, profile, _score_loss(board, best, line)):
            return True
    return False


def _great_reason(board, best, runner_up, profile) -> str | None:
    if runner_up is None or runner_up.move == best.move or profile.routine:
        return None
    if abs(best.depth - runner_up.depth) > 1 or min(best.depth, runner_up.depth) < GREAT_DEPTH:
        return None
    best_score = best.score.pov(board.turn)
    other_score = runner_up.score.pov(board.turn)
    alternative = board.san(runner_up.move)
    mate, other_mate = best_score.mate(), other_score.mate()
    if mate is not None:
        if 2 <= mate <= 6 and other_score < chess.engine.Cp(125):
            return f"این حرکت شبکهٔ مات چندمرحله‌ای می‌سازد. گزینهٔ بعدی، {alternative}، برتری تعیین‌کننده‌ای ندارد."
        return None

    best_cp = best_score.score()
    if other_mate is not None:
        if other_mate < 0 and best_cp >= -60:
            return f"این خط از مات اجباری حریف می‌گریزد. بعد از {alternative} حریف مات اجباری دارد."
        return None
    other_cp = other_score.score()
    gap = best_cp - other_cp
    if best_cp >= -45 and other_cp <= -120 and gap >= 90:
        return f"این دفاع موقعیت را نجات می‌دهد. بعد از {alternative} در همان عمق حریف برتری واضح دارد."
    if best_cp >= 135 and other_cp <= 65 and gap >= 85:
        if profile.checking_fork and profile.material_gain >= 150:
            return f"چنگال با کیش به سود مادی پایدار می‌رسد. گزینهٔ بعدی، {alternative}، این برتری را ندارد."
        if profile.material_gain >= 150:
            return f"این تاکتیک به سود مادی پایدار می‌رسد. گزینهٔ بعدی، {alternative}، این برتری را ندارد."
        return f"در مقایسهٔ هم‌عمق، این حرکت برتری روشنی به دست می‌آورد. ادامهٔ {alternative} این فرصت را از دست می‌دهد."
    return None


def _confirmed_sacrifice(best, candidate, profile):
    return profile.forced_mate or (
        min(best.depth, candidate.depth) >= BRILLIANT_DEPTH and abs(best.depth - candidate.depth) <= 1
    )


def _grade(
    board: chess.Board,
    best: Candidate,
    candidate: Candidate,
    profile: _MoveProfile,
    loss: float,
    runner_up: Candidate | None,
) -> tuple[str, str]:
    best_score = best.score.pov(board.turn)
    score = candidate.score.pov(board.turn)
    best_mate, mate = best_score.mate(), score.mate()
    gap = _cp_gap(best_score, score)
    is_best = best.move == candidate.move
    if is_best and board.legal_moves.count() == 1:
        return "Forced", "در این موقعیت فقط یک حرکت قانونی وجود دارد."

    if loss >= 25 or gap >= 400 or (
        mate is not None and mate < 0 and (best_mate is None or best_mate > 0)
        and (best_score >= chess.engine.Cp(-250) or abs(mate) <= 3)
    ):
        return "Blunder", "این حرکت در مقایسه با خط برتر افت شدیدی دارد."
    if loss >= 13 or gap >= 200 or (mate is not None and mate < 0 and best_mate is None):
        return "Mistake", "ارزیابی موقعیت با این حرکت به‌وضوح افت می‌کند."
    if best_mate is not None and best_mate > 0:
        if mate is None or mate <= 0:
            return "Inaccuracy", "در این خط، انجین هنوز مات اجباری نشان نداده است."
        if mate - best_mate >= 3:
            return "Inaccuracy", "مات اجباری باقی می‌ماند و به حرکت‌های بیشتری نیاز دارد."
    if best_mate is not None and best_mate < 0 and mate is not None and mate < 0:
        if mate - best_mate >= 2:
            return "Inaccuracy", "حریف در این خط می‌تواند مات را سریع‌تر کند."
    if loss >= 6 or gap >= 120:
        return "Inaccuracy", "خط برتر ارزیابی بهتری به دست می‌دهد."

    if _qualifies_as_sacrifice(board, best, candidate, profile, loss) and _confirmed_sacrifice(best, candidate, profile):
        compensation = ("ادامهٔ مات تأیید شده است." if profile.forced_mate
                        else "در جست‌وجوی عمیق، ارزیابی این ادامه به خط برتر نزدیک می‌ماند.")
        return "Brilliant", f"{profile.idea} {compensation}"
    if is_best:
        great_reason = _great_reason(board, best, runner_up, profile)
        if great_reason:
            return "Great", great_reason
        return "Best", "بالاترین ارزیابی انجین در این موقعیت."
    return "Good", "ارزیابی نزدیک به خط برتر است."


def _make_review(
    board: chess.Board,
    best: Candidate,
    candidate: Candidate,
    profile: _MoveProfile,
    runner_up: Candidate | None,
) -> MoveReview:
    loss = _score_loss(board, best, candidate)
    label, reason = _grade(board, best, candidate, profile, loss, runner_up)
    if profile.idea and label in {"Best", "Good", "Great"}:
        reason = f"{reason} {profile.idea}"
    return MoveReview(
        move=candidate.move,
        san=board.san(candidate.move),
        label=label,
        reason=reason,
        score=candidate.score,
        pv=candidate.pv,
        depth=candidate.depth,
        loss=loss,
        is_best=candidate.move == best.move,
    )


def _preserves_mate(best_score: chess.engine.Score, score: chess.engine.Score) -> bool:
    best_mate, mate = best_score.mate(), score.mate()
    if best_mate is None:
        return mate is None or mate > 0
    if best_mate > 0:
        return mate is not None and 0 < mate <= best_mate + 1
    return mate is None or mate > 0 or (mate < 0 and mate - best_mate <= 1)


def _quality_issue(review, control_score, score, leader_score, gap):
    if not _preserves_mate(control_score, score) or not _preserves_mate(leader_score, score):
        return "در این خط، مات پیدا‌شدهٔ موتور حفظ نمی‌شود یا حریف سریع‌تر به مات می‌رسد."
    if leader_score.mate() == 1 and score.mate() != 1:
        return "در موقعیت فعلی یک مات مستقیم وجود دارد."
    if review.label not in PRACTICE_GRADES:
        return review.reason
    control_cp, cp = control_score.score(), score.score()
    gap_limit = 45
    if control_cp is not None and cp is not None:
        if control_cp >= -35 and cp < -50:
            return "این حرکت موقعیت متعادل را به برتری حریف تبدیل می‌کند."
        if control_cp >= 135 and cp < 100:
            return "بخشی از برتری روشن موقعیت با این انتخاب از دست می‌رود."
        if min(control_cp, cp) >= 200:
            gap_limit = 70
    if gap > gap_limit:
        return f"افت {gap} سانتی‌پیاده از حد قابل‌قبول این موقعیت بیشتر است."
    if review.loss > 4.5:
        return f"افت امتیاز موردانتظار در مدل موتور {review.loss:.1f} واحد درصد است."
    return ""


def chain_demand(chain: SacrificeChain) -> MoveDemand:
    plies = chain.steps[1].ply + 2
    if chain.forced_mate_in:
        plies = max(plies, chain.forced_mate_in * 2 - 1)
    skill = Skill.CALCULATION if plies <= 7 else Skill.ADVANCED if plies <= 9 else Skill.EXPERT
    return MoveDemand(chain.theme, chain.explanation, skill, min(13, plies))


def _supervise(board, reviews, profiles, local_comparisons, confirmed):
    """Verify chess quality and assess the effort to understand each move."""
    leader = reviews[0]
    leader_score = leader.score.pov(board.turn)
    forced = board.legal_moves.count() == 1
    after = board.copy(stack=False)
    after.push(leader.move)
    proven = forced or after.is_checkmate()
    if leader.depth < MIN_REVIEW_DEPTH and not proven:
        return PositionAssessment(tuple(reviews))

    pool = [(item, profile, leader) for item, profile in zip(reviews, profiles, strict=True)]
    controls = {line.move for line in reviews[:2]}
    present = {line.move for line in reviews}
    for item, anchor in local_comparisons:
        if item.move not in present and anchor.move in controls and board.is_legal(item.move):
            present.add(item.move)
            pool.append((item, _profile(board, item), anchor))
    rejections = {}
    suitable = []
    for review, profile, anchor in pool:
        comparable = (min(review.depth, anchor.depth) >= MIN_REVIEW_DEPTH
                      and abs(review.depth - anchor.depth) <= 1)
        if not comparable and not (proven and review.move == leader.move):
            continue
        control_score = anchor.score.pov(board.turn)
        score = review.score.pov(board.turn)
        cp_gap = _cp_gap(control_score, score)
        issue = _quality_issue(review, control_score, score, leader_score, cp_gap)
        if issue:
            rejections[review.move] = issue
            continue
        proof = confirmed.get(review.move)
        evidence = proof if proof and (proof.depth >= review.depth or proof.label == "Brilliant") else review
        # A confirmed acceptance of a piece can reveal the work needed even
        # when the main variation avoided taking it.
        sacrifice = max(profile.sacrifice, 150 if evidence.label == "Brilliant" else 0)
        demand = move_demand(board, evidence, sacrifice=sacrifice)
        if evidence.chain:
            demand = chain_demand(evidence.chain)
        if not demand.clear_idea and evidence.label not in ("Great", "Brilliant"):
            idea = creative_idea(board, evidence, demand)
            if idea:
                if idea.priority == 1:
                    demand = MoveDemand(idea.theme, idea.reason, Skill.FUNDAMENTALS, 3)
                else:
                    advanced = idea.priority >= 4
                    demand = MoveDemand(idea.theme, idea.reason, Skill.CALCULATION if advanced else Skill.PATTERNS,
                                        5 if advanced else 3)
        suitable.append(QualifiedMove(review, demand, cp_gap))
    return PositionAssessment(tuple(reviews), tuple(suitable), rejections)


def assess_position(
    board: chess.Board,
    candidates: Iterable[Candidate],
    *,
    complete: bool = True,
    local_comparisons: Iterable[tuple[MoveReview, Candidate]] = (),
    confirmed: Iterable[MoveReview] = (),
) -> PositionAssessment:
    """Grade the lines and prepare their rating-independent chess evidence."""
    lines = [candidate for candidate in candidates if board.is_legal(candidate.move)]
    if not lines:
        return PositionAssessment(())

    best = lines[0]
    runner_up = lines[1] if len(lines) > 1 else None
    profiles = [_profile(board, candidate) for candidate in lines]
    reviews = [
        _make_review(board, best, candidate, profile, runner_up)
        for candidate, profile in zip(lines, profiles, strict=True)
    ]
    if not complete:
        return PositionAssessment(tuple(reviews))
    return _supervise(board, reviews, profiles, local_comparisons, {item.move: item for item in confirmed})


def review_position(
    board: chess.Board,
    candidates: Iterable[Candidate],
    band: EloBand = DEFAULT_BAND,
    *,
    complete: bool = True,
    local_comparisons: Iterable[tuple[MoveReview, Candidate]] = (),
) -> PositionReview:
    """Grade the lines, then select a move suited to the rating band."""
    return assess_position(board, candidates, complete=complete, local_comparisons=local_comparisons).for_band(band)


def review_played_move(
    board: chess.Board,
    best: Candidate,
    played: Candidate,
    *,
    runner_up: Candidate | None = None,
) -> MoveReview:
    """Apply the same objective grading to a move searched as the root move."""
    profile = _profile(board, played)
    return _make_review(board, best, played, profile, runner_up)


def review_accepted_sacrifice(board, best, line, defense, concession, *, lasting_offer=False) -> MoveReview | None:
    """Grade an offer after a separate search of the strongest material acceptance."""
    if not defense.pv or defense.pv[0] != defense.move or concession < 150:
        return None
    mover = board.turn
    depth = min(line.depth, defense.depth + 1)
    line_pov = line.score.pov(mover)
    defense_pov = defense.score.pov(mover)
    if (d_mate := defense_pov.mate()) is not None and d_mate > 0:
        defense_pov = chess.engine.Mate(d_mate + 1)
    score = min(line_pov, defense_pov)
    mate = score.mate()
    crushing_long_mate = ((line_pov.mate() or 0) >= 4 and not score.is_mate() and score >= chess.engine.Cp(400))
    if mate == 1 or not (_preserves_mate(line_pov, score) or crushing_long_mate):
        return None
    after = board.copy(stack=False)
    after.push(line.move)
    if not after.is_legal(defense.move):
        return None
    acceptance = after.san(defense.move)
    piece = after.piece_type_at(defense.move.to_square)
    if piece not in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
        return None
    proof = replace(line, score=chess.engine.PovScore(score, mover), pv=(line.move, *defense.pv), depth=depth)
    profile = _profile(board, proof)
    if lasting_offer and not profile.forced_mate and profile.sacrifice < 150:
        return None
    peer_depth = min(best.depth, line.depth)
    after_depth = defense.depth + 1
    conventional_proof = peer_depth >= 16 and after_depth >= 16
    focused_proof = peer_depth >= 13 and after_depth >= BRILLIANT_DEPTH and profile.sacrifice_followup
    clear_compensation = (peer_depth >= 13 and after_depth >= 14 and profile.sacrifice >= 150
                          and profile.sacrifice_followup and score >= chess.engine.Cp(400))
    if (abs(best.depth - line.depth) > 1 or peer_depth < 13
            or not (conventional_proof or focused_proof or clear_compensation or profile.forced_mate)):
        return None
    # The root comparison has comparable depth. The additional acceptance
    # search only supplies the more conservative score and the proof line.
    proved_offer = replace(profile, sacrifice=concession)
    if not _qualifies_as_sacrifice(board, best, proof, proved_offer, _score_loss(board, best, proof)):
        return None
    evidence = SacrificeEvidence(piece, acceptance, concession)
    reason = f"{evidence.theme} با {acceptance} پذیرفته می‌شود. واگذاری خالص حدود {concession / 100:g} پیاده است."
    if profile.forced_mate:
        reason += " ادامهٔ مات روی صفحه تأیید شد."
    elif (acceptance_mate := defense.score.pov(mover).mate()) is not None and acceptance_mate > 0:
        reason += f" موتور پس از گرفتن، مات در {acceptance_mate} برای قربانی‌دهنده پیدا کرد."
    else:
        reason += " ارزیابی جداگانه پس از قبول قربانی جبران را تأیید کرد."
    return replace(_make_review(board, best, proof, profile, None), label="Brilliant", reason=reason,
                   sacrifice=evidence)


def drop_special_grade(review: MoveReview, *, reason: str | None = None) -> MoveReview:
    if review.label not in ("Great", "Brilliant"):
        return review
    default = ("ارزیابی اولیه؛ شواهد ویژه پس از بررسی عمیق‌تر مشخص می‌شود."
               if review.depth < GREAT_DEPTH
               else "جست‌وجوی عمیق‌تر شواهد برچسب ویژه را تأیید نکرد.")
    return replace(review, label="Best" if review.is_best else "Good", sacrifice=None,
                   chain=None,
                   reason=reason if reason is not None else default)
