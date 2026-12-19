"""Attacking modes influence the search tree, proof, and main-panel ordering."""

from collections import OrderedDict
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chess
import chess.engine

from chess_analyzer.app import AnalyzerApp, DisplayMove
from chess_analyzer.check_pressure import (CHECK_PRESSURE, FREE_PLAN, INITIATIVE_PLAN, _check_sequence,
                                           _guided_check_rollout, _test_check_defenses,
                                           pressure_for_verified_offer, preview_check_pressure)
from chess_analyzer.coach import DEFAULT_BAND, review_played_move, review_position
from chess_analyzer.engine import AnalysisInterrupted, Candidate, EngineUnavailable, ScoutLines
from chess_analyzer.mixed import ENGINE_SOURCE
from chess_analyzer.creative_search import continuation_hint
from chess_analyzer.style_search import (_direct_moves, _direct_option, _guided_sacrifice_rollout,
                                         _Intent, _intentions, _join, _prepare_sacrifice,
                                         PlanReport, plan_quality, preview_plan, search_plan,
                                         verify_sacrifice)
from chess_analyzer.tactics import TacticalScan
from chess_analyzer.worker import AnalysisWorker, Job


def position(sans):
    b = chess.Board()
    for san in sans.split():
        b.push_san(san)
    return b


def line(board, sans, cp=10, depth=17):
    copy = board.copy()
    pv = tuple(copy.push_san(san) for san in sans.split())
    return Candidate(pv[0], chess.engine.PovScore(chess.engine.Cp(cp), board.turn), pv, depth)


ITALIAN = "e4 e5 Nf3 Nc6 Bc4 Bc5"
EVANS = "b4 Bxb4 c3 Ba5 d4 d6 Qb3 Qd7 dxe5 Bb6 Nbd2 dxe5 Bb5 Qe6"
OPERA = "e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5"
TAL_FISCHER = "2k5/pp2n2Q/4q3/P2p4/8/P1p5/2P2PKP/5R2 b - - 0 21"


class BranchEngine:
    def __init__(self, frames=(), name="Stockfish"):
        self.frames = dict(frames)
        self.calls = []
        self.name = name

    def start(self):
        if not self.name:
            raise EngineUnavailable()
        return SimpleNamespace(name=self.name)

    def analyse(self, board, *, root_moves=None, multipv=1, **options):
        roots = None if root_moves is None else tuple(root_moves)
        self.calls.append((board.fen(), roots))
        lines = (x for x in self.frames.get(board.fen(), ()) if roots is None or x.move in roots)
        return tuple(sorted(lines, key=lambda x: x.score.pov(board.turn), reverse=True))[:multipv]


class StyleSearchTests(unittest.TestCase):
    def test_material_offers_include_nonchecking_moves_for_both_colors(self):
        for board in (position(ITALIAN), position(ITALIAN).mirror()):
            b4 = board.parse_san("b4" if board.turn else "b5")
            intents = _intentions(board, Event())
            self.assertEqual(set(intents), set(board.legal_moves))
            direct = _direct_moves(intents)
            self.assertNotIn(b4, direct)
            self.assertIn(board.parse_san("Bxf7+" if board.turn else "Bxf2+"), direct)
        damiano = position("e4 e5 Nf3 f6")
        starter = damiano.parse_san("Nxe5")
        self.assertIn(starter, _direct_moves(_intentions(damiano, Event())))
        self.assertFalse(damiano.gives_check(starter))

    def test_pawn_gambit_without_a_later_piece_sacrifice_is_not_featured(self):
        board = position(ITALIAN)
        best = line(board, "O-O Nf6 d3", 23)
        other = line(board, "c3 Nf6 d3", 13)
        gambit = line(board, EVANS, -87)
        after = board.copy()
        after.push(gambit.move)
        accept = line(after, EVANS.split(" ", 1)[1], -10)
        before = board.fen()
        engine = BranchEngine(((before, (best, other, gambit)), (after.fen(), (accept,))))
        scout = BranchEngine(((before, (best, gambit)),), "Berserk 14")
        progress = []
        report = search_plan(engine, scout, board, (best, other), INITIATIVE_PLAN, Event(),
                             on_progress=progress.append)
        self.assertTrue(all(opt.sacrifice_ply == -1 and opt.review.move != gambit.move for opt in report.options))
        self.assertFalse(any(opt.sacrifice_ply >= 0 for r in progress for opt in r.options))
        self.assertEqual(board.fen(), before)
        app = AnalyzerApp.__new__(AnalyzerApp)
        app.board, app.lines, app.plan_result = board, (best, other), report
        app.review = review_position(board, app.lines, DEFAULT_BAND)
        app.defense_result = app.tactical_result = None
        app.board_mates = app.opening_options = ()
        app._creative_plan = lambda: INITIATIVE_PLAN
        app._chosen_opening = lambda: ""
        app.cards = [None] * 5
        app.tactical_moves = set()
        base = (DisplayMove(best.move, review_played_move(board, best, best), (ENGINE_SOURCE,)),)
        self.assertNotIn(gambit.move, {card.move for card in app._with_style_plan(base, DEFAULT_BAND)})
        app._creative_plan = lambda: FREE_PLAN
        self.assertEqual(app._with_style_plan(base, DEFAULT_BAND), base)
        app._creative_plan = lambda: INITIATIVE_PLAN
        app._chosen_opening = lambda: "forced repertoire"
        app.opening_options = (SimpleNamespace(move=best.move),)
        self.assertTrue(all(card.move == best.move for card in app._with_style_plan(base, DEFAULT_BAND)))

    def test_pawn_gambit_can_buy_time_and_center_without_checks_or_material_recovery(self):
        board = position(ITALIAN)
        pv = "b4 Bxb4 c3 Ba5 d4 exd4 O-O Nf6 cxd4 Nxe4 d5 Ne7 Qd4"
        offer = line(board, pv, -12, depth=16)
        after = board.copy()
        after.push(offer.move)
        reply = line(after, pv.split(" ", 1)[1], 12, depth=18)
        engine = BranchEngine(((after.fen(), (reply,)),))
        result, rejected = verify_sacrifice(engine, board, line(board, "d3 Nf6", 16, depth=16),
                                           offer, {reply.move: 100}, Event())
        self.assertFalse(rejected)
        self.assertIsNotNone(result)
        self.assertEqual(result.role, "گامبی با جبران")
        self.assertIn("مرکز", result.reason)
        self.assertNotEqual(result.review.label, "Brilliant")

    def test_two_pawns_for_a_knight_needs_sustained_compensation(self):
        board = position(OPERA)
        offer = line(board, "Nxb5 Qb4+ Qxb4 Bxb4+ c3", 545)
        intent = _intentions(board, Event())[offer.move]
        after = board.copy()
        after.push(offer.move)
        acceptance = line(after, "cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3 Bc5 Bxf6 gxf6 Qd5", -590, 19)
        engine = BranchEngine(((after.fen(), (acceptance,)),))
        result, refuted = verify_sacrifice(engine, board, offer, offer, intent.offers, Event())
        self.assertFalse(refuted)
        self.assertEqual(result.review.label, "Brilliant")
        self.assertEqual(result.review.sacrifice.material_cost, 120)
        self.assertEqual(result.review.sacrifice.acceptance, "cxb5")
        self.assertEqual(result.review.pv, (offer.move, *acceptance.pv))
        shallow = replace(acceptance, depth=10)
        engine.frames[after.fen()] = (shallow,)
        self.assertEqual(verify_sacrifice(engine, board, offer, offer, intent.offers, Event()), (None, False))

    def test_quiet_rook_deployment_finds_and_verifies_a_future_queen_offer(self):
        board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2K2R2 w k - 0 16")
        # Neither the neutral root PV nor the strongest unrestricted following
        # move contains the offer. A focused search must discover it on our turn.
        root = line(board, "Rd1 h6 f3", 530)
        after = board.copy()
        after.push(root.move)
        defense = line(after, "h6 f3", -530)
        branch = after.copy()
        branch.push(defense.move)
        neutral = line(branch, "f3", 530)
        offer = line(branch, "Qb8+ Nxb8 Rd8#", 520)
        receiving = branch.copy()
        receiving.push(offer.move)
        take = line(receiving, "Nxb8 Rd8#", -520)
        engine = BranchEngine(((after.fen(), (defense,)), (branch.fen(), (neutral, offer)),
                               (receiving.fen(), (take,))))
        reports = []
        result = search_plan(engine, BranchEngine(), board, (root,), INITIATIVE_PLAN, Event(),
                             on_progress=reports.append)
        option, = result.options
        self.assertEqual(option.sacrifice_ply, 2)
        self.assertEqual(option.review.pv, (root.move, defense.move, *offer.pv))
        self.assertNotEqual(option.review.label, "Brilliant")
        self.assertIn("Qb8+", option.reason)
        self.assertIn((after.fen(), None), engine.calls)
        self.assertIn((branch.fen(), None), engine.calls)
        self.assertIn((receiving.fen(), (take.move,)), engine.calls)
        self.assertIn(-1, {o.sacrifice_ply for o in reports[0].options})
        self.assertEqual({o.sacrifice_ply for o in reports[-1].options}, {2})

        # A later acceptance search at the same board refutes the combination.
        engine.frames[receiving.fen()] = (line(receiving, "Nxb8", 220),)
        setup, = search_plan(engine, BranchEngine(), board, (root,), INITIATIVE_PLAN, Event()).options
        self.assertEqual(setup.sacrifice_ply, -1)
        self.assertEqual(setup.review.pv, root.pv)
        engine.frames[receiving.fen()] = (take,)
        # The old PV is decorative if the best defender chooses another move.
        root = line(board, "Rd1 h6 Qb8+ Nxb8 Rd8#", 530)
        engine.frames[after.fen()] = (line(after, "Qxb3", 220),)
        reports.clear()
        result = search_plan(engine, BranchEngine(), board, (root,), INITIATIVE_PLAN, Event(),
                             on_progress=reports.append)
        fallback, = result.options
        self.assertEqual(fallback.sacrifice_ply, -1)
        self.assertEqual(fallback.review.pv, (root.move, after.parse_san("Qxb3")))
        self.assertEqual(fallback.role, "ضدحمله و ایجاد پیچیدگی")
        self.assertNotIn(root.move, result.refuted)
        self.assertTrue(all(o.sacrifice_ply == -1 for r in reports for o in r.options))

    def test_strong_direct_sacrifice_outside_the_root_multipv_is_rechecked(self):
        board = chess.Board("4kb1r/p2n1pp1/4q2p/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 17")
        best = line(board, "f3", 530)
        offer = line(board, "Qb8+ Nxb8 Rd8#", 520)
        after = board.copy()
        after.push(offer.move)
        take = line(after, "Nxb8 Rd8#", -520)
        engine = BranchEngine(((board.fen(), (best, offer)), (after.fen(), (take,))))
        scout = BranchEngine(((board.fen(), (offer,)),), "Berserk")
        result = search_plan(engine, scout, board, (best,), INITIATIVE_PLAN, Event())
        option, = result.options
        self.assertEqual((option.review.move, option.sacrifice_ply, option.review.label),
                         (offer.move, 0, "Brilliant"))
        self.assertIn((board.fen(), (best.move, offer.move)), engine.calls)
        engine.frames[after.fen()] = (line(after, "Nxb8", 220),)
        refuted = search_plan(engine, scout, board, (best,), INITIATIVE_PLAN, Event())
        self.assertIn(offer.move, refuted.refuted)
        self.assertEqual([(o.review.move, o.sacrifice_ply) for o in refuted.options], [(best.move, -1)])

    def test_preparation_refutes_a_challenger_only_after_an_equal_depth_comparison(self):
        board = position("d4 d5 Bf4 e6 e3 Nf6")
        best = line(board, "Nf3 c5", 70)
        candidate = line(board, "Bd3 c5", 55)
        after = board.copy()
        after.push(candidate.move)
        defense = line(after, "c5 c3", 75)
        engine = BranchEngine(((after.fen(), (defense,)),))
        arguments = (engine, board, best, candidate, Event())
        self.assertEqual(_prepare_sacrifice(*arguments, detailed=False, intent_cache={}), (None, None, False))
        self.assertIn((board.fen(), (best.move, candidate.move)), engine.calls)

        measured_best = line(board, "Nf3 c5", 25, depth=18)
        measured_move = line(board, "Bd3 c5", 16, depth=18)
        engine.frames[board.fen()] = (measured_best, measured_move)
        _, comparison, rejected = _prepare_sacrifice(*arguments, detailed=False, intent_cache={})
        self.assertFalse(rejected)
        self.assertEqual(comparison, (measured_move, measured_best))

        losing_move = line(board, "Bd3 c5", -85, depth=18)
        engine.frames[board.fen()] = (measured_best, losing_move)
        self.assertEqual(_prepare_sacrifice(*arguments, detailed=False, intent_cache={}), (None, None, True))

    def test_rollout_continues_through_a_sound_recapture(self):
        board = position("d4 d5 Bf4 e6 e3 Nf6 Bb5+ c6 Be2 b5 Nd2 Nbd7 Ngf3 h6 a4 Qb6 a5 Qd8")
        root = line(board, "O-O Ne4 Nxe4 Nf6", 70)
        after = board.copy()
        after.push(root.move)
        defense = line(after, "Ne4 Nxe4 Nf6", -70)
        branch = after.copy()
        branch.push(defense.move)
        recapture = line(branch, "Nxe4 Nf6", 280)
        other = line(branch, "c3 Nef6", 273)
        receiving = branch.copy()
        receiving.push(recapture.move)
        reply = line(receiving, "Nf6", -280)
        later = receiving.copy()
        later.push(reply.move)
        engine = BranchEngine(((branch.fen(), (recapture, other)), (receiving.fen(), (reply,))))
        intents = {candidate.move: _Intent({}, -1, False) for candidate in (recapture, other)}
        with patch("chess_analyzer.style_search._intentions", return_value=intents):
            _guided_sacrifice_rollout(engine, board, root, root, defense, Event(), detailed=False, intent_cache={})
        self.assertIn((receiving.fen(), None), engine.calls)
        self.assertIn((later.fen(), None), engine.calls)

    def test_winning_offer_keeps_its_ordinary_grade_after_verification(self):
        board = chess.Board(position(OPERA).fen())
        board.set_piece_at(chess.A3, chess.Piece(chess.ROOK, chess.WHITE))
        best = line(board, "Be2 Qe6", 600, depth=18)
        offer = line(board, "Nxb5 cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3", 550, depth=18)
        after = board.copy()
        after.push(offer.move)
        take = line(after, "cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3", -560, depth=19)
        engine = BranchEngine(((after.fen(), (take,)),))
        proof, rejected = verify_sacrifice(engine, board, best, offer, _intentions(board, Event())[offer.move].offers,
                                           Event())
        self.assertFalse(rejected)
        self.assertTrue(proof.offer_verified)
        self.assertEqual(proof.review.label, review_played_move(board, best, offer).label)
        option = _direct_option(board, proof)
        self.assertEqual(option.role, "قربانی کوبنده در حمله")
        self.assertEqual(option.sacrifice_ply, 0)
        self.assertEqual(option.review.sacrifice.acceptance, "cxb5")
        bigger_gap = replace(best, score=chess.engine.PovScore(chess.engine.Cp(720), board.turn))
        self.assertEqual(review_played_move(board, bigger_gap, offer).label, "Inaccuracy")
        proof, _ = verify_sacrifice(engine, board, bigger_gap, offer, _intentions(board, Event())[offer.move].offers,
                                    Event())
        self.assertIsNone(proof)

    def test_confirmed_sacrifice_survives_switch_to_pressure_with_its_own_line(self):
        board = position(OPERA)
        offer = line(board, "Nxb5 Qb4+ Qxb4 Bxb4+ c3", 530)
        after = board.copy()
        after.push(offer.move)
        take = line(after, "cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3 Bc5 Bxf6 gxf6 Qd5", -590, 19)
        engine = BranchEngine(((after.fen(), (take,)),))
        verified, _ = verify_sacrifice(engine, board, offer, offer, _intentions(board, Event())[offer.move].offers, Event())
        option = _direct_option(board, verified)
        worker = AnalysisWorker.__new__(AnalysisWorker)
        key = worker._key(board)
        worker._plan_previews = OrderedDict()
        worker._plans = {(key, INITIATIVE_PLAN): PlanReport(INITIATIVE_PLAN, (replace(option, nominated=True),),
                                                            ScoutLines("Berserk 14", (offer,)))}
        evidence = worker._plan_evidence(key)
        pressure_scan = TacticalScan((offer,), (), ())
        retained = pressure_scan.retain_scout_brilliants(board, evidence)
        self.assertEqual(retained.scout_brilliants[0].pv, (offer.move, *take.pv))
        pressure = pressure_for_verified_offer(board, retained.scout_brilliants[0])
        self.assertEqual(pressure.review.label, "Brilliant")
        self.assertEqual(pressure.sequence.checks, 2)
        self.assertFalse(pressure.proven)

    def test_search_changes_future_own_move_after_real_unrestricted_reply(self):
        board = chess.Board(TAL_FISCHER)
        neutral = line(board, "Qg4+ Kh1 Qe2", 0)
        branch = board.copy()
        for m in neutral.pv[:2]:
            branch.push(m)
        quiet = line(branch, "Qe2", 0)
        checks = line(branch, "Qf3+ Kg1 Qg4+ Kh1 Qf3+ Kg1 Qg4+", 0)
        after = board.copy()
        after.push(neutral.move)
        defense = line(after, "Kh1 Qe2", 0)
        checked = branch.copy()
        checked.push(checks.move)
        continuation = line(checked, "Kg1 Qg4+ Kh1 Qf3+ Kg1 Qg4+", 0)
        engine = BranchEngine(((branch.fen(), (quiet, checks)), (checked.fen(), (continuation,))))
        found = _guided_check_rollout(engine, board, neutral, neutral, neutral, defense, Event(), detailed=False)
        self.assertEqual(found.review.pv, (*neutral.pv[:2], *checks.pv))
        self.assertGreaterEqual(found.sequence.streak, 4)
        self.assertFalse(found.proven)
        engine.frames[branch.fen()] = (quiet, replace(checks, score=chess.engine.PovScore(chess.engine.Cp(-250), branch.turn)))
        rejected = _guided_check_rollout(engine, board, neutral, neutral, neutral, defense, Event(), detailed=False)
        self.assertIsNone(rejected)

    def test_a_second_strong_defense_can_avoid_the_conditional_checks(self):
        board = chess.Board("6k1/r7/8/5p2/3BQ3/1q6/8/7K w - - 0 1")
        after = board.copy()
        after.push_san("Qa8+")
        first = line(after, "Kh7 Qh8+ Kg6 Qf6+", 0)
        escape = line(after, "Rxa8", 0)
        root = line(board, "Qa8+ Kh7 Qh8+ Kg6 Qf6+", 0)
        engine = BranchEngine(((after.fen(), (first, escape)),))
        examined, rejected = _test_check_defenses(engine, board, root, root, root, Event(), detailed=False)
        self.assertFalse(rejected)
        self.assertEqual((examined.tested_replies, examined.sustained_replies), (2, 1))
        self.assertIn("Rxa8", examined.reason)
        self.assertFalse(examined.proven)
        self.assertIn((after.fen(), None), engine.calls)
        engine.frames[after.fen()] = (first, replace(escape, score=chess.engine.PovScore(chess.engine.Cp(-200), after.turn)))
        examined, _ = _test_check_defenses(engine, board, root, root, root, Event(), detailed=False)
        self.assertEqual((examined.tested_replies, examined.sustained_replies), (1, 1))

    def test_gambit_tolerance_preserves_result_and_requires_material_evidence(self):
        board = chess.Board()
        cp = chess.engine.Cp
        self.assertFalse(plan_quality(board, cp(24), cp(-18)))
        self.assertTrue(plan_quality(board, cp(24), cp(-18), offer=True))
        self.assertFalse(plan_quality(board, cp(30), cp(-70), offer=True))
        self.assertFalse(plan_quality(board, chess.engine.Mate(2), cp(900), offer=True))
        self.assertTrue(plan_quality(board, cp(-512), cp(-564)))
        self.assertFalse(plan_quality(board, cp(-512), cp(-590)))
        self.assertTrue(plan_quality(board, cp(720), cp(550), offer=True))
        self.assertFalse(plan_quality(board, cp(720), cp(500), offer=True))
        self.assertFalse(plan_quality(board, cp(720), cp(500)))
        self.assertFalse(plan_quality(board, cp(480), cp(249), offer=True))
        self.assertFalse(plan_quality(board, cp(900), cp(570), offer=True))
        self.assertTrue(plan_quality(board, cp(900), chess.engine.Mate(4), offer=True))

    def test_quiet_runup_repetition_and_side_correct_mate_distances(self):
        b = chess.Board(TAL_FISCHER)
        prepared = line(b, "Kb8 Rb1 Kc8 Rf1 Qg4+ Kh1 Qf3+ Kg1 Qg4+ Kh1", 0)
        sequence = _check_sequence(b, prepared.pv)
        self.assertEqual((sequence.first, sequence.second, sequence.streak), (3, 4, 3))
        prefix = replace(prepared, score=chess.engine.PovScore(chess.engine.Mate(2), b.turn))
        after = b.copy()
        after.push(prefix.move)
        tail = line(after, "Rb1", 0)
        for side in (b.turn, not b.turn):
            value = chess.engine.Mate(3 if side == b.turn else -3)
            test = replace(tail, score=chess.engine.PovScore(value, b.turn))
            joined = _join(b, prefix, 1, test)
            self.assertEqual(joined.score.pov(b.turn).mate(), 4 if side == b.turn else -3)
        self.assertEqual(_check_sequence(b, prepared.pv[:4]), None)

    def test_plan_continuation_obeys_history_plan_and_changed_defense(self):
        b = position(OPERA)
        root = line(b, "Nxb5 Qb4+ Qxb4 Bxb4+ c3", 530)
        after = b.copy()
        after.push(root.move)
        take = line(after, "cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3 Bc5 Bxf6 gxf6 Qd5", -590, 19)
        intent = _intentions(b, Event())[root.move]
        engine = BranchEngine(((after.fen(), (take,)),))
        verified, _ = verify_sacrifice(engine, b, root, root, intent.offers, Event())
        option = _direct_option(b, verified)
        self.assertIsNotNone(option)
        worker = AnalysisWorker.__new__(AnalysisWorker)
        worker._plan_previews = OrderedDict()
        worker._plans = {(worker._key(b), INITIATIVE_PLAN): PlanReport(INITIATIVE_PLAN, (option,))}
        changed = b.copy()
        changed.push(root.move)
        changed.push_san("Qb4+")
        hint = worker._continuation(changed, INITIATIVE_PLAN)
        self.assertTrue(hint is None or hint.exact_move is None)
        for m in option.review.pv[:2]:
            b.push(m)
        self.assertEqual(worker._continuation(b, INITIATIVE_PLAN).exact_move, option.review.pv[2])
        worker._pressure_cache = {}
        self.assertIsNone(worker._continuation(b, CHECK_PRESSURE))
        self.assertIsNone(worker._continuation(chess.Board(b.fen()), INITIATIVE_PLAN))

    def test_inherited_tempo_alone_cannot_bypass_initiative_proof(self):
        board = position(ITALIAN + " b4 Bxb4")
        continuation = line(board, "c3 Ba5 d4", 0)
        report = search_plan(BranchEngine(), BranchEngine(), board, (continuation,), INITIATIVE_PLAN,
                             Event(), followup=continuation.move)
        self.assertFalse(any(opt.sacrifice_ply >= 0 for opt in report.options))

    def test_worker_continues_a_structural_preview_and_a_recovery(self):
        board = chess.Board()
        first = line(board, "e4 e5 Nf3", 25)
        preview = preview_plan(board, (first,), INITIATIVE_PLAN, Event())
        worker = AnalysisWorker.__new__(AnalysisWorker)
        worker._plans = {}
        key = worker._key(board), INITIATIVE_PLAN
        worker._plan_previews = OrderedDict({key: preview})
        child = board.copy()
        for move in first.pv[:2]:
            child.push(move)
        self.assertEqual(worker._continuation(child, INITIATIVE_PLAN).exact_move, first.pv[2])
        recovery = replace(preview.options[0], sacrifice_ply=None, continuation=True)
        worker._plans[key] = PlanReport(INITIATIVE_PLAN, (recovery,))
        self.assertEqual(worker._continuation(child, INITIATIVE_PLAN).exact_move, first.pv[2])

    def test_a_different_reply_can_keep_the_threats_without_reusing_a_move(self):
        board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2K2R2 w k - 0 16")
        previous = line(board, "Rd1 h6 Qb8+ Nxb8 Rd8#", 530)
        live = board.copy()
        live.push_san("Rd1")
        live.push_san("g6")
        hint = continuation_hint(board, live, previous.pv)
        self.assertIsNone(hint.exact_move)
        self.assertIn(chess.B8, hint.target_squares)
        self.assertIn(chess.B3, hint.attacking_pieces)
        self.assertEqual(hint.rank(live, live.parse_san("Qb8+")), 1)

    def test_first_complete_frame_and_cancellation(self):
        b = chess.Board()
        legal = line(b, "e4 e5 Nf3", 10)
        self.assertEqual(preview_plan(b, (legal,), INITIATIVE_PLAN, Event()).options[0].sacrifice_ply, -1)
        self.assertFalse(preview_check_pressure(b, (legal,)).options)
        self.assertEqual(Job(0, b, berserk_tactics=True).plan, INITIATIVE_PLAN)
        self.assertEqual(Job(0, b, check_pressure=True, berserk_tactics=True).plan, CHECK_PRESSURE)
        self.assertIsNone(Job(0, b, check_pressure=True, berserk_tactics=True, creative=False).plan)
        cancelled = Event()
        cancelled.set()
        with self.assertRaises(AnalysisInterrupted):
            search_plan(BranchEngine(), BranchEngine(), b, (legal,), CHECK_PRESSURE, cancelled)

    def test_geometric_sacrifice_motifs_and_shallow_horizon_survival(self):
        from chess_analyzer.sacrifice_motifs import detect_sacrifice_motif
        from chess_analyzer.sacrifice_plans import tactical_acceptances
        from chess_analyzer.style_search import _survives_shallow_probe

        gg = chess.Board("rnbq1rk1/ppp2ppp/4pn2/3p4/1b1P4/2NBPN2/PPP2PPP/R1BQK2R w KQ - 0 6")
        gg.remove_piece_at(chess.F6)
        bxh7 = gg.parse_san("Bxh7+")
        after = gg.copy()
        after.push(bxh7)
        m1 = detect_sacrifice_motif(gg, bxh7, after, tactical_acceptances(gg, bxh7, after))
        self.assertIsNotNone(m1)
        self.assertEqual(m1.code, "greek_gift")

        drag = chess.Board("2r2rk1/pp1bppbp/3p1np1/q7/4P3/1BN1BP2/PPPQ2PP/2KR3R b - - 0 13")
        rxc3 = drag.parse_san("Rxc3")
        after2 = drag.copy()
        after2.push(rxc3)
        m2 = detect_sacrifice_motif(drag, rxc3, after2, tactical_acceptances(drag, rxc3, after2))
        self.assertIsNotNone(m2)
        self.assertEqual(m2.code, "exchange_sac")

        fl = chess.Board("r1bqkb1r/ppp2ppp/2n5/3np1N1/2B5/8/PPPP1PPP/RNBQK2R w KQkq - 0 6")
        nxf7 = fl.parse_san("Nxf7")
        after3 = fl.copy()
        after3.push(nxf7)
        m3 = detect_sacrifice_motif(fl, nxf7, after3, tactical_acceptances(fl, nxf7, after3))
        self.assertIsNotNone(m3)
        self.assertEqual(m3.code, "f7_strike")

        ctrl = Candidate(bxh7, chess.engine.PovScore(chess.engine.Cp(40), chess.WHITE), (bxh7,), 12)
        dip = Candidate(bxh7, chess.engine.PovScore(chess.engine.Cp(-240), chess.WHITE), (bxh7,), 12)
        self.assertFalse(_survives_shallow_probe(gg, ctrl, dip, motif_score=0))
        self.assertTrue(_survives_shallow_probe(gg, ctrl, dip, motif_score=3))

