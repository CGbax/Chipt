"""Broaden an offline analysis and verify promising moves in one search."""

from dataclasses import dataclass, replace
from threading import Event

import chess
import chess.engine

from .coach import (BRILLIANT_DEPTH, MIN_REVIEW_DEPTH, MoveReview, SacrificeEvidence, drop_special_grade,
                    review_accepted_sacrifice, review_played_move, tactical_potential)
from .creative_search import keeps_quality, plan_quality
from .engine import AnalysisInterrupted, Candidate, EngineSession, EngineUnavailable, ScoutLines, scout_lines
from .opening_mates import short_opening_mates
from .practice import material, sacrifice_acceptances
from .sacrifice_chains import checking_offers, describe_chain, prove_mate
from .training import board_tactical_idea, guarded_targets


@dataclass(frozen=True, slots=True)
class TacticalScan:
    lines: tuple[Candidate, ...]
    confirmed: tuple[Candidate, ...]
    special_moves: tuple[MoveReview, ...]
    ordinary_moves: frozenset[chess.Move] = frozenset()
    discovered: frozenset[chess.Move] = frozenset()
    scout_name: str | None = None
    scout_moves: frozenset[chess.Move] = frozenset()
    refuted_offers: frozenset[chess.Move] = frozenset()

    @property
    def scout_brilliants(self) -> tuple[MoveReview, ...]:
        return tuple(review for review in self.special_moves
                     if review.move in self.scout_moves and review.label == "Brilliant" and review.sacrifice)

    @property
    def chains(self) -> tuple[MoveReview, ...]:
        return tuple(review for review in self.special_moves if review.chain)

    def retain_scout_brilliants(self, board, previous):
        return self.retain_verified_offers(board, previous, include_all=False)

    def retain_verified_offers(self, board, previous, *, include_all, initiative=False):
        """Keep an independently verified branch unless a comparable search contradicts it."""
        def verified(scan):
            if not include_all:
                return scan.scout_brilliants
            return tuple(item for item in scan.special_moves
                         if item.sacrifice and item.label == "Brilliant" or item.chain and item.chain.forced_mate_in)

        if previous is None:
            return self
        earlier = verified(previous)
        reviewed = {review.move for review in verified(self)}
        refuted = set(self.refuted_offers)
        if include_all:
            refuted.update(previous.refuted_offers - reviewed)
        if not earlier:
            return replace(self, refuted_offers=frozenset(refuted)) if refuted != self.refuted_offers else self
        references = {line.move for line in self.lines[:2]}
        frames = [self.lines]
        if references <= {line.move for line in self.confirmed}:
            frames.append(self.confirmed)
        retained = {}
        for review in earlier:
            if review.move in reviewed:
                continue
            proven_mate = review.chain and review.chain.forced_mate_in
            contradicted = False
            for frame in frames:
                if not frame or len({line.depth for line in frame}) != 1 or frame[0].depth < review.depth:
                    continue
                match = next((line for line in frame if line.move == review.move), None)
                if match is None:
                    continue
                anchor = max(line.score.pov(board.turn) for line in frame)
                score = match.score.pov(board.turn)
                sound = (plan_quality(board, anchor, score, offer=bool(review.sacrifice)) if initiative
                         else keeps_quality(anchor, score) and (not include_all or score >= chess.engine.Cp(-35)))
                if not sound:
                    contradicted = True
                    break
            if not proven_mate and (contradicted or review.move in refuted):
                refuted.add(review.move)
                continue
            retained[review.move] = review
        if not retained:
            return replace(self, refuted_offers=frozenset(refuted)) if refuted != self.refuted_offers else self
        fresh = tuple(review for review in self.special_moves if review.move not in retained)
        kept = frozenset(retained)
        return replace(self, special_moves=(*fresh, *retained.values()), ordinary_moves=self.ordinary_moves - kept,
                       scout_name=self.scout_name or previous.scout_name,
                       scout_moves=self.scout_moves | (kept & previous.scout_moves),
                       refuted_offers=frozenset(refuted) - kept)

    @property
    def scanned_count(self) -> int:
        return len(self.lines)

    @property
    def confirmed_count(self) -> int:
        return len(self.confirmed)

    @property
    def confirmed_depth(self) -> int | None:
        return min((line.depth for line in self.confirmed), default=None)


def _worth_rechecking(board, best, line):
    best_score = best.score.pov(board.turn)
    score = line.score.pov(board.turn)
    best_cp, cp = best_score.score(), score.score()
    if best_cp is not None and cp is not None:
        return best_cp - cp <= 110
    best_mate = best_score.mate()
    if best_mate is not None and best_mate > 0:
        mate = score.mate()
        return (mate is not None and 0 < mate <= best_mate + 2) or (cp is not None and cp >= 300)
    return score >= best_score


def _probe_roots(board: chess.Board, lines: tuple[Candidate, ...], cancelled, historical=(), *, offers_and_mates=False):
    """Inspect legal moves and leave room for several distinct tactical motifs."""
    scanned = {line.move for line in lines}
    historical = set(historical)
    offers, motifs, plans, checks = [], [], [], []
    offered_moves = set()
    after = board.copy(stack=False)
    for move in board.legal_moves:
        if cancelled.is_set():
            raise AnalysisInterrupted
        after.push(move)
        acceptances = sacrifice_acceptances(board, move, after)
        if acceptances:
            offered_moves.add(move)
        if move in scanned:
            after.pop()
            continue
        idea = None if offers_and_mates else board_tactical_idea(board, move, after)
        if acceptances:
            priority = 12 * after.is_check() + 8 * bool(idea) + max(acceptances.values()) // 100
            offers.append((priority, move))
        elif idea:
            family = plans if idea.priority == 1 else motifs
            family.append((idea.priority, move))
        elif after.is_check() and after.legal_moves.count() <= 3:
            checks.append((3 - after.legal_moves.count(), move))
        elif not offers_and_mates and any(board.attackers(board.turn, target) for target in guarded_targets(board, move)):
            motifs.append((1, move))
        after.pop()
    for group in (offers, motifs, plans, checks):
        group.sort(key=lambda entry: (-entry[0], entry[1] not in historical, entry[1].uci()))
    shortlist = (*offers[:5], *motifs[:3], *plans[:2], *checks[:2], *offers[5:], *motifs[3:], *plans[2:], *checks[2:])
    return tuple(move for _, move in shortlist), frozenset(offered_moves)


def _scout_nominations(engine, board, lines, offers, omitted, survey, cancelled, *, quick, chains=False):
    """Search material offers and keep distinct attacking ideas from Berserk."""
    if not survey.lines:
        return ()
    alternate = survey.lines
    leader = alternate[0]
    controls = {line.move for line in lines[:2]}
    outside = {line.move for line in lines}
    offered = tuple(move for move in omitted if move in offers)
    offered += tuple(sorted(offers - set(offered), key=chess.Move.uci))
    if offered and any(move not in controls for move in offered):
        try:
            probed = engine.analyse(
                board, depth=17 if quick else 20, multipv=min(3, len(offered)),
                root_moves=offered, time_limit=0.46 if quick else 0.9, cancel_event=cancelled,
            )
        except (OSError, EngineUnavailable, chess.engine.EngineError):
            probed = ()
        alternate = (*alternate, *probed)

    # Compare scores only inside Berserk. Stockfish supplies all displayed
    # evaluations once the candidate is searched with the original controls.
    by_move = {}
    for line in alternate:
        if (line.depth >= MIN_REVIEW_DEPTH and _worth_rechecking(board, leader, line)
                and (line.move not in by_move or line.depth > by_move[line.move].depth)):
            by_move[line.move] = line
    sacrifices = sorted((move for move in by_move if move in offers),
                        key=lambda move: (move in outside, -by_move[move].score.pov(board.turn), move.uci()))
    combinations = []
    if chains:
        for move, line in by_move.items():
            if cancelled.is_set():
                raise AnalysisInterrupted
            chain = describe_chain(board, line.pv)
            if chain:
                combinations.append((move, chain))
        combinations.sort(key=lambda item: (not item[1].mate_move, -len(item[1].steps), -item[1].deficit, item[0].uci()))
    ideas = []
    for move in by_move.keys() - offers - controls:
        after = board.copy(stack=False)
        after.push(move)
        idea = board_tactical_idea(board, move, after)
        if idea and idea.priority >= 2:
            ideas.append((move, idea))
    ideas.sort(key=lambda item: (-item[1].priority, item[0] in outside,
                                 -by_move[item[0]].score.pov(board.turn), item[0].uci()))
    return tuple(dict.fromkeys((*(move for move, _ in combinations[:2]),
                                *sacrifices[:2 if quick else 3], *(move for move, _ in ideas[:2]))))


def _roots(
    board: chess.Board,
    lines: tuple[Candidate, ...],
    probes: tuple[Candidate, ...],
    *,
    quick: bool,
    offers: frozenset[chess.Move],
    nominated: tuple[chess.Move, ...] = (),
) -> tuple[chess.Move, ...]:
    if len(lines) < 2:
        return tuple(line.move for line in lines)
    best = lines[0]
    controls = (best.move, lines[1].move)
    discoveries = [line.move for line in probes if _worth_rechecking(board, best, line)]
    promising = [line.move for line in lines[2:]
                 if _worth_rechecking(board, best, line) and tactical_potential(board, line)]
    preferred = tuple(move for move in nominated if move not in controls)
    choices = (*discoveries, *promising)
    # Reserve room for a sound offer even if other ideas filled the probe.
    offers_first = tuple(move for move in choices if move in offers)
    count = 2 + bool(offers_first) if quick else 4
    extras = tuple(dict.fromkeys((*preferred[:2 if quick else 3], *offers_first[:1], *choices)))[:count]
    return (*controls, *extras)


def _standouts(
    board: chess.Board,
    lines: tuple[Candidate, ...],
    confirmed: tuple[Candidate, ...],
) -> tuple[tuple[MoveReview, ...], frozenset[chess.Move]]:
    initial_best = lines[0].move
    comparison = next((line for line in confirmed if line.move == initial_best), None)
    if comparison is None:
        return (), frozenset()
    # MultiPV can stop mid-iteration. Do not compare a fresh score against a
    # significantly shallower score from a previous iteration.
    peers = [line for line in confirmed if abs(line.depth - comparison.depth) <= 1]
    if len(peers) < 2:
        return (), frozenset()
    peers.sort(key=lambda line: line.score.pov(board.turn), reverse=True)
    best = peers[0]
    initial_runner = lines[1].move if len(lines) > 1 else None
    runner_up = peers[1] if len(peers) > 1 else None
    both_controls = any(line.move == initial_runner for line in peers)
    found = []
    ordinary = set()
    # An incomplete or shallower recheck must not remove evidence from the broad search.
    can_revise = both_controls and min(line.depth for line in peers) >= max(BRILLIANT_DEPTH, lines[0].depth)
    for line in peers:
        review = review_played_move(board, best, line, runner_up=runner_up)
        if review.label == "Brilliant" or (review.label == "Great" and both_controls):
            found.append(replace(review, is_best=review.is_best and line.move == initial_best))
        elif can_revise:
            ordinary.add(line.move)
    return tuple(found), frozenset(ordinary)


def _initiative_explanation(board, review):
    position = board.copy(stack=False)
    mover = board.turn
    original_material = material(board, mover)
    checks = []
    for index, move in enumerate(review.pv[:11]):
        if index >= 2 and position.turn == mover and position.gives_check(move):
            checks.append(position.san(move))
        position.push(move)
    if checks:
        continuation = f"در شاخهٔ پذیرش، حمله با {'، '.join(checks[:3])} ادامه پیدا می‌کند."
    elif position.turn == mover and material(position, mover) >= original_material:
        continuation = "تا انتهای این خط، کسری مادی جبران می‌شود."
    else:
        return review
    return replace(review, reason=f"{review.reason} {continuation}")


def _show_lasting_offer(engine, board, candidate, anchor, after, accepted, defense, review, cancelled, *, quick):
    proven = review_accepted_sacrifice(board, anchor, candidate, defense,
                                      accepted[defense.move], lasting_offer=True)
    if proven:
        return proven
    alternatives = sorted((move for move in accepted if move != defense.move),
                          key=lambda move: (-accepted[move], move.uci()))
    for move in alternatives[:1 if quick else 2]:
        responses = engine.analyse(after, depth=20, multipv=1, root_moves=(move,),
                                   time_limit=0.56 if quick else 0.9, cancel_event=cancelled)
        if not responses or responses[0].move != move:
            continue
        proven = review_accepted_sacrifice(board, anchor, candidate, responses[0],
                                          accepted[move], lasting_offer=True)
        if proven:
            # The acceptance illustration can be sharper than the strongest
            # defense. Keep the more conservative result on the card.
            score = min(review.score, proven.score, key=lambda value: value.pov(board.turn))
            return replace(proven, score=score, loss=max(proven.loss, review.loss),
                           depth=min(proven.depth, review.depth))
    return None


def _accepted_sacrifices(engine, board, lines, confirmed, found, cancel_event, *, quick, scouted=frozenset(),
                         proven_moves=frozenset()):
    if len(confirmed) < 2 or not any(line.move == lines[0].move for line in confirmed):
        return (), frozenset()
    leader = max(confirmed, key=lambda line: line.score.pov(board.turn))
    brilliant = {review.move for review in found if review.label == "Brilliant"}
    result = []
    refuted = set()
    offers = []
    for candidate in confirmed:
        if (candidate.move in proven_moves or candidate.depth < MIN_REVIEW_DEPTH
                or abs(candidate.depth - leader.depth) > 1 or not _worth_rechecking(board, leader, candidate)):
            continue
        after = board.copy()
        after.push(candidate.move)
        accepted = sacrifice_acceptances(board, candidate.move, after)
        if accepted:
            offers.append((candidate, after, accepted))
    offers.sort(key=lambda entry: (entry[0].move not in scouted, entry[0].move in brilliant, -max(entry[2].values()),
                                   -entry[0].score.pov(board.turn), entry[0].move.uci()))
    for candidate, after, accepted in offers[:2 if quick else 3]:
        rival = max((peer for peer in confirmed if peer.move != candidate.move
                     and abs(peer.depth - candidate.depth) <= 1),
                    key=lambda peer: peer.score.pov(board.turn), default=None)
        if rival is None:
            continue
        # Compare every way to accept the offer. The root search already covers declining.
        proof = engine.analyse(after, depth=20, multipv=1, root_moves=tuple(accepted),
                               time_limit=1.3 if quick else 2.0, cancel_event=cancel_event)
        if proof and proof[0].move in accepted:
            defense = proof[0]
            if defense.depth + 1 >= candidate.depth and not _worth_rechecking(board, rival, defense):
                refuted.add(candidate.move)
                continue
            concession = accepted[defense.move]
            anchor = leader if candidate.move in scouted else rival
            review = review_accepted_sacrifice(board, anchor, candidate, defense, concession)
            if review is None and min(rival.depth, candidate.depth) < 16 and defense.depth >= 13:
                # Revisit the closest offer and its rival if the broad
                # comparison was cut short but the acceptance has evidence.
                peers = engine.analyse(board, depth=21, multipv=2, root_moves=(rival.move, candidate.move),
                                       time_limit=1.5 if quick else 3.0, cancel_event=cancel_event)
                pair = {peer.move: peer for peer in peers}
                if rival.move in pair and candidate.move in pair:
                    candidate, rival_line = pair[candidate.move], pair[rival.move]
                    anchor = (max(pair.values(), key=lambda line: line.score.pov(board.turn))
                              if candidate.move in scouted else rival_line)
                    review = review_accepted_sacrifice(board, anchor, candidate, defense, concession)
            if not review:
                continue
            if candidate.move in scouted:
                if not _worth_rechecking(board, lines[0], review):
                    continue
                review = _show_lasting_offer(engine, board, candidate, anchor, after, accepted, defense,
                                             review, cancel_event, quick=quick)
                if review is None:
                    continue
                review = _initiative_explanation(board, review)
            else:
                # The strongest reply can take the moved piece. A different
                # capture of a more valuable piece can still lead to mate.
                alternatives = sorted((reply for reply, cost in accepted.items()
                                       if cost > concession and reply.to_square != defense.move.to_square),
                                      key=accepted.__getitem__, reverse=True)
                for reply in alternatives[:2]:
                    san = after.san(reply)
                    after.push(reply)
                    mates = short_opening_mates(after, (), cancel_event)
                    after.pop()
                    if mates:
                        distance = (len(mates[0]) + 1) // 2
                        review = replace(review, reason=f"{review.reason} شاخهٔ {san} به مات قطعی در {distance} می‌رسد.")
                        break
            result.append(replace(review, is_best=candidate.move == lines[0].move))
    return tuple(result), frozenset(refuted)


def _mating_chains(board, lines, alternate, cancelled, *, quick):
    """Prove the mating ideas from hinted lines and check forcing offers outside them."""
    limit = 5 if quick else 6
    best_mate = lines[0].score.pov(board.turn).mate()
    if best_mate is not None and best_mate > 0:
        limit = min(limit, best_mate + 1)
    if limit < 3 or (board.occupied_co[board.turn] & ~(board.pawns | board.kings)).bit_count() < 3:
        return ()

    seeds = {}
    for line in (*lines, *alternate):
        distance = line.score.pov(board.turn).mate()
        if distance is None or not 1 < distance <= limit:
            continue
        pattern = describe_chain(board, line.pv)
        if line.move not in seeds or pattern and pattern.mate_move:
            seeds[line.move] = line.pv, pattern
    order = sorted(seeds, key=lambda move: not (seeds[move][1] and seeds[move][1].mate_move))
    forcing = checking_offers(board)
    roots = tuple(dict.fromkeys((*order[:3], *forcing[:2 if quick else 4])))
    proven = []
    for move in roots:
        hint, pattern = seeds.get(move, ((), None))
        proof = prove_mate(board, move, limit, cancelled, hint=hint, seconds=0.11 if quick else 0.22,
                           nodes=1400 if quick else 4200)
        if not proof:
            continue
        witness = describe_chain(board, proof)
        distance = (len(proof) + 1) // 2
        # A checked engine line can illustrate a sacrifice branch of the
        # proven mate even if the longest defense follows a different branch.
        if pattern and pattern.mate_move and pattern.plies <= len(proof):
            proof, witness = hint[:pattern.plies], pattern
        if witness:
            proven.append((proof, replace(witness, forced_mate_in=distance)))
    return tuple(proven)


def _chain_review(board, anchor, line, chain, previous=None):
    review = previous or review_played_move(board, anchor, line)
    if not previous and review.label == "Brilliant":
        review = drop_special_grade(review)
    sacrifice = review.sacrifice
    if chain.steps[0].ply == 0 and (chain.forced_mate_in or sacrifice):
        first = chain.steps[0]
        sacrifice = SacrificeEvidence(first.piece, first.acceptance, first.cost)
        if chain.forced_mate_in:
            review = replace(review, label="Brilliant")
    score = line.score if chain.forced_mate_in else min(line.score, review.score, key=lambda score: score.pov(board.turn))
    return replace(review, pv=line.pv, score=score, depth=line.depth,
                   sacrifice=sacrifice, chain=chain, reason=chain.explanation)


def _alternate_chain(engine, board, review, cancelled, *, quick):
    """Try another king defense in a verified sacrifice line at a branching check."""
    position = board.copy()
    prefix = []
    tested = 0
    for move in review.pv[:7]:
        if len(prefix) >= 3 and position.turn != board.turn and position.is_check():
            defenses = tuple(position.legal_moves)
            if 1 < len(defenses) <= 5:
                for reply in defenses:
                    if reply == move:
                        continue
                    after = position.copy()
                    after.push(reply)
                    roots = checking_offers(after)
                    if not roots:
                        continue
                    tested += 1
                    roots = roots[:6]
                    lines = engine.analyse(after, depth=20, multipv=min(2, len(roots)), root_moves=roots,
                                           time_limit=0.65 if quick else 1.0, cancel_event=cancelled)
                    for line in lines:
                        if line.depth < MIN_REVIEW_DEPTH or line.score.pov(board.turn) < chess.engine.Cp(100):
                            continue
                        pv = (*prefix, reply, *line.pv)
                        chain = describe_chain(board, pv)
                        if chain:
                            return pv, chain
                    if tested >= (2 if quick else 3):
                        return None
        prefix.append(move)
        position.push(move)
    return None


def _review_chains(engine, board, lines, confirmed, accepted, findings, refuted, cancelled, *, quick):
    control = lines[0]
    best_score = control.score.pov(board.turn)
    # Keep the strongest acceptance PV supplied by Stockfish when it
    # illustrates the chain, and inspect one other defense if it doesn't.
    for review in accepted:
        if review.move not in findings or findings[review.move].chain or review.score.pov(board.turn) < chess.engine.Cp(0):
            continue
        chain = describe_chain(board, review.pv)
        if chain:
            findings[review.move] = replace(review, reason=chain.explanation, chain=chain)
        elif review.sacrifice:
            try:
                branch = _alternate_chain(engine, board, review, cancelled, quick=quick)
            except (OSError, EngineUnavailable, chess.engine.EngineError):
                branch = None
            if branch:
                pv, chain = branch
                findings[review.move] = replace(review, pv=pv, reason=chain.explanation, chain=chain)

    controls = {line.move for line in lines[:2]}
    frames = [lines]
    if controls <= {line.move for line in confirmed} and len({line.depth for line in confirmed}) == 1:
        frames.append(confirmed)
    for frame in frames:
        anchor = max(frame, key=lambda line: line.score.pov(board.turn))
        for line in frame:
            if cancelled.is_set():
                raise AnalysisInterrupted
            if (line.move in refuted or line.depth < 15 or line.score.pov(board.turn) < chess.engine.Cp(0)
                    or not _worth_rechecking(board, control, line) or not _worth_rechecking(board, anchor, line)):
                continue
            mate = line.score.pov(board.turn).mate()
            best_mate = best_score.mate()
            if best_mate is not None and best_mate > 0 and (mate is None or mate > best_mate + 1):
                continue
            old = findings.get(line.move)
            if old and old.chain:
                continue
            chain = describe_chain(board, line.pv)
            if chain and review_played_move(board, anchor, line).loss <= 3.5:
                findings[line.move] = _chain_review(board, anchor, line, chain, old)


def scan_tactics(
    engine: EngineSession, board: chess.Board, cancel_event: Event,
    *, baseline: tuple[Candidate, ...] | None = None, historical: tuple[chess.Move, ...] = (), discover: bool = True,
    on_progress=None, scout: EngineSession | None = None, survey: ScoutLines | None = None, chains=False,
    offers_and_mates=False,
) -> TacticalScan:
    """Search broadly, probe omitted tactical moves and verify likely candidates."""
    if cancel_event.is_set():
        raise AnalysisInterrupted
    if board.outcome():
        return TacticalScan((), (), ())

    quick = baseline is not None
    lines = baseline if quick else tuple(engine.analyse(
        board, depth=21, multipv=12, time_limit=3.6, cancel_event=cancel_event,
    ))
    if cancel_event.is_set():
        raise AnalysisInterrupted
    if len(lines) < 2 or min(line.depth for line in lines[:2]) < MIN_REVIEW_DEPTH:
        return TacticalScan(lines, (), ())
    if quick and (lines[0].score.pov(board.turn).mate() == 1 or board.ply() < 4 and board.castling_rights
                  and board.occupied.bit_count() == 32 and not board.is_check()):
        return TacticalScan(lines, (), ())

    omitted, offers = (_probe_roots(board, lines, cancel_event, historical, offers_and_mates=offers_and_mates)
                       if discover else ((), frozenset()))
    nominated = ()
    if scout is not None:
        survey = survey if survey is not None else scout_lines(scout, board, cancel_event, detailed=not quick)
        nominated = _scout_nominations(scout, board, lines, offers, omitted, survey, cancel_event, quick=quick,
                                       chains=chains)
    scout_name = survey.name if survey else None
    probes = ()
    controls = {line.move for line in lines[:2]}
    if omitted and (not quick or not nominated):
        omitted = omitted[:12 if quick else 22]
        probes = tuple(engine.analyse(
            board, depth=17, multipv=min(4, len(omitted)), root_moves=omitted,
            time_limit=0.62 if quick else 1.35, cancel_event=cancel_event,
        ))
    roots = _roots(board, lines, probes, quick=quick, offers=offers, nominated=nominated)
    best, runner = (line.score.pov(board.turn).score(mate_score=10000) for line in lines[:2])
    if (quick and not (chains and offers) and roots == tuple(line.move for line in lines[:2]) and best - runner < 85
            and not any(tactical_potential(board, line) for line in lines[:2])):
        return TacticalScan(lines, (), (), scout_name=scout_name)
    confirmed = tuple(engine.analyse(
        board, depth=22 if quick else 24, multipv=len(roots), root_moves=roots,
        time_limit=2.0 if quick else 4.5, cancel_event=cancel_event,
    ))
    if cancel_event.is_set():
        raise AnalysisInterrupted
    special, ordinary = _standouts(board, lines, confirmed)
    if offers_and_mates:
        special = tuple(review for review in special if review.sacrifice or (review.score.pov(board.turn).mate() or 0) > 0)
    comparable = controls <= {line.move for line in confirmed} and len({line.depth for line in confirmed}) == 1
    evaluated = frozenset(line.move for line in confirmed if comparable and line.move in nominated
                          and _worth_rechecking(board, lines[0], line))
    scouted = evaluated if confirmed and confirmed[0].depth >= 13 else frozenset()
    # A scout-sponsored offer gets its label only after the independent
    # acceptance search, even if a single principal variation looks good.
    strict_offers = evaluated & offers
    special = tuple(review for review in special if review.move not in strict_offers or review.label != "Brilliant")
    discovered = frozenset(line.move for line in confirmed if line.move in omitted or line.move in nominated)
    exact = {}
    if chains:
        alternate = survey.lines if survey else ()
        for pv, chain in _mating_chains(board, lines, (*confirmed, *alternate), cancel_event, quick=quick):
            move = pv[0]
            score = chess.engine.PovScore(chess.engine.Mate(chain.forced_mate_in), board.turn)
            exact[move] = _chain_review(board, lines[0], Candidate(move, score, pv, 0), chain)
        scouted |= frozenset(line.move for line in alternate if line.move in exact and describe_chain(board, line.pv))
    if on_progress and (special or discovered or exact):
        visible = tuple(review for review in special if review.move not in exact)
        on_progress(TacticalScan(lines, confirmed, (*visible, *exact.values()), (ordinary | strict_offers) - exact.keys(),
                                 discovered, scout_name, (scouted - strict_offers) | (scouted & exact.keys())))
    sacrifices, refuted = _accepted_sacrifices(engine, board, lines, confirmed, special, cancel_event,
                                              quick=quick, scouted=strict_offers, proven_moves=exact.keys())
    findings = {review.move: review for review in (*special, *sacrifices) if review.move not in refuted}
    if chains:
        findings.update(exact)
        _review_chains(engine, board, lines, confirmed, sacrifices, findings, refuted,
                       cancel_event, quick=quick)
    unproved = strict_offers - findings.keys()
    scouted |= frozenset(review.move for review in sacrifices if review.move in strict_offers)
    return TacticalScan(lines, confirmed, tuple(findings.values()), (ordinary | refuted | unproved) - findings.keys(),
                        discovered, scout_name, scouted - refuted, refuted.difference(exact))
