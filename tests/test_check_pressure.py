"""Pressure recommendations preserve results and distinguish lines from proofs."""

from threading import Event
from unittest import TestCase
from unittest.mock import Mock

import chess
import chess.engine

from chess_analyzer.check_pressure import analyze_check_pressure, ordered_pressure
from chess_analyzer.coach import EloBand
from chess_analyzer.defense import prove_perpetual_checks
from chess_analyzer.engine import AnalysisInterrupted, Candidate, EngineUnavailable


FISCHER_TAL = "2k5/pp2n2Q/4q3/P2p4/8/P1p5/2P2PKP/5R2 b - - 0 21"
ATTACK = "6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34"
ATTACK_PV = "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7"


def candidate(board, san, score, depth=17):
    position = board.copy()
    pv = tuple(position.push_san(token) for token in san.split())
    return Candidate(pv[0], chess.engine.PovScore(score, board.turn), pv, depth)


class CheckPressureTests(TestCase):
    def test_tal_fischer_proves_perpetual_from_the_board(self):
        board = chess.Board(FISCHER_TAL)
        best = candidate(board, "Qg4+ Kh1 Qf3+ Kg1 Qg4+", chess.engine.Cp(0))
        stockfish = Mock()
        stockfish.analyse.return_value = []
        berserk = Mock()
        berserk.start.side_effect = EngineUnavailable()
        report = analyze_check_pressure(stockfish, berserk, board, (best,), Event())
        option, = report.options
        self.assertEqual(option.review.san, "Qg4+")
        self.assertIn("مطالبه", option.reason)
        self.assertIsNone(report.scout_name)
        self.assertTrue(option.proven)
        position = board.copy()
        for move in option.review.pv:
            if position.turn == board.turn:
                self.assertTrue(position.gives_check(move))
            position.push(move)
        self.assertTrue(position.is_repetition(3))

    def test_escape_from_one_legal_reply_prevents_a_perpetual_label(self):
        board = chess.Board("6k1/r7/8/5p2/3BQ3/1q6/8/7K w - - 0 1")
        escaping = board.parse_san("Qa8+")
        forced = board.parse_san("Qe8+")
        before = board.fen()
        result = prove_perpetual_checks(board, (escaping, forced), Event())
        self.assertNotIn(escaping, result)
        self.assertEqual(result[forced].rule, chess.Termination.THREEFOLD_REPETITION)
        self.assertEqual(board.fen(), before)

    def test_quiet_attack_nominated_by_berserk_uses_stockfish_score(self):
        board = chess.Board(ATTACK)
        reference = candidate(board, "c4", chess.engine.Cp(850))
        control = candidate(board, "Qe3", chess.engine.Cp(808))
        nomination = candidate(board, ATTACK_PV, chess.engine.Cp(990), depth=14)
        checked = candidate(board, ATTACK_PV, chess.engine.Cp(824))
        scout = Mock()
        scout.start.return_value.name = "Berserk 14"
        scout.analyse.side_effect = lambda _, **kw: (nomination,) if kw.get("root_moves") is None else ()
        engine = Mock()
        frame = [reference, checked, control]

        def compare(position, *, root_moves=None, **kw):
            return tuple(line for line in frame if line.move in root_moves) if position == board and root_moves else ()

        engine.analyse.side_effect = compare
        report = analyze_check_pressure(engine, scout, board, (reference, control), Event())
        self.assertIn((reference.move, checked.move), [call.kwargs["root_moves"] for call in engine.analyse.call_args_list])
        option, = ordered_pressure(board, report, EloBand(2400, 2600))
        self.assertEqual(report.scout_name, "Berserk 14")
        self.assertTrue(option.nominated)
        self.assertEqual(option.review.score, checked.score)
        self.assertNotEqual(option.review.label, "Brilliant")
        self.assertFalse(board.gives_check(option.review.move))
        self.assertEqual(option.sequence.streak, 2)
        self.assertFalse(EloBand(800, 1000).learning_level.fits(option.demand))

        rejected = candidate(board, ATTACK_PV, chess.engine.Cp(180))
        shallow = candidate(board, ATTACK_PV, chess.engine.Cp(830), depth=12)
        for bad in (rejected, shallow):
            with self.subTest(depth=bad.depth, score=bad.score):
                frame[:] = (reference, control, bad)
                self.assertEqual(analyze_check_pressure(engine, scout, board, (reference, control), Event()).options, ())

    def test_do_not_suggest_a_draw_instead_of_a_winning_line(self):
        board = chess.Board(FISCHER_TAL)
        win = candidate(board, "Qh3+", chess.engine.Cp(200))
        draw = candidate(board, "Qg4+ Kh1 Qf3+ Kg1 Qg4+", chess.engine.Cp(0))
        scout = Mock()
        scout.start.return_value.name = "Berserk 14"
        scout.analyse.return_value = (draw,)
        engine = Mock()
        engine.analyse.return_value = ()
        self.assertEqual(analyze_check_pressure(engine, scout, board, (win, draw), Event()).options, ())

    def test_a_superseded_job_does_not_finish_the_scout_search(self):
        board = chess.Board(ATTACK)
        reference = candidate(board, "c4", chess.engine.Cp(850))
        scout = Mock()
        scout.analyse.side_effect = AnalysisInterrupted
        engine = Mock()
        with self.assertRaises(AnalysisInterrupted):
            analyze_check_pressure(engine, scout, board, (reference,), Event())
        engine.analyse.assert_not_called()

    def test_forcing_single_check_with_defensive_cliff_and_setup_fallback(self):
        board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        chk = candidate(board, "Bxf7+ Kxf7", chess.engine.Cp(40))
        quiet = candidate(board, "d3 d6 O-O", chess.engine.Cp(45))
        after = board.copy()
        after.push(chk.move)
        r1 = candidate(after, "Kxf7", chess.engine.Cp(-35))
        r2 = candidate(after, "Ke7", chess.engine.Cp(-220))
        engine = Mock()

        def fake_analyse(pos, **kw):
            if pos.board_fen() == after.board_fen():
                return (r1, r2)
            return ()

        engine.analyse.side_effect = fake_analyse
        scout = Mock()
        scout.start.side_effect = EngineUnavailable()
        report = analyze_check_pressure(engine, scout, board, (quiet, chk), Event())
        self.assertTrue(any(o.review.move == chk.move and "پرتگاه" in o.role for o in report.options))

    def test_ordered_pressure_ranks_winning_mate_above_non_mate_and_avoids_getting_mated(self):
        from chess_analyzer.check_pressure import CheckSequence, PressureOption, PressureReport
        from chess_analyzer.coach import review_played_move
        from chess_analyzer.practice import MoveDemand, Skill

        board = chess.Board("6k1/5ppp/8/8/8/5N2/5PPP/3Q2K1 w - - 0 1")
        mating = candidate(board, "Qd8#", chess.engine.Mate(4))
        quiet = candidate(board, "Qd4", chess.engine.Cp(220))
        losing = candidate(board, "Qa1", chess.engine.Mate(-2))
        seq = CheckSequence(1, 2, 2, 2, 2, 1, 1, 0, False)
        demand = MoveDemand("pressure", "checks", Skill.PATTERNS, 3)

        def opt(line, priority):
            return PressureOption(review_played_move(board, mating, line), "pressure", "", demand,
                                  priority, seq, conditional=True)

        report = PressureReport((opt(losing, 2), opt(quiet, 2), opt(mating, 2)))
        ordered = ordered_pressure(board, report, EloBand(2400, 2600))
        self.assertEqual([o.review.move for o in ordered], [mating.move, quiet.move, losing.move])

    def test_two_check_bridged_mate_or_attack_is_recognized_as_a_check_sequence(self):
        from chess_analyzer.check_pressure import _check_sequence

        board = chess.Board("r5k1/p5pp/8/8/8/3Q1N2/PP3PPP/6K1 w - - 0 1")
        pos = board.copy()
        pv = tuple(pos.push_san(san) for san in ("Qd5+", "Kh8", "Ng5", "a6", "Nf7+"))
        seq = _check_sequence(board, pv, chess.engine.Cp(250))
        self.assertIsNotNone(seq)
        self.assertEqual((seq.checks, seq.bridges), (2, 1))

    def test_preview_surfaces_sharp_forcing_check_and_session_keeps_cliff_checks(self):
        from pathlib import Path
        from unittest.mock import patch
        from chess_analyzer.check_pressure import CHECK_PRESSURE, PressureReport, preview_check_pressure
        from chess_analyzer.session import AnalysisSession

        # Double check on baseline surfaces immediately in preview_check_pressure
        dbl = chess.Board("4k3/8/8/3N4/8/8/8/4R1K1 w - - 0 1")
        nc7 = candidate(dbl, "Nc7+ Kd7", chess.engine.Cp(650))
        other = candidate(dbl, "Re4", chess.engine.Cp(640))
        preview = preview_check_pressure(dbl, (nc7, other))
        self.assertTrue(any(o.review.move == nc7.move and "دوگانه" in o.role for o in preview.options))

        # Session retains cliff-check option with 40cp objective cost and formats single-check status cleanly
        board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        chk = candidate(board, "Bxf7+ Kxf7", chess.engine.Cp(5))
        quiet = candidate(board, "d3 d6 O-O", chess.engine.Cp(45))
        after = board.copy()
        after.push(chk.move)
        r1 = candidate(after, "Kxf7", chess.engine.Cp(-5))
        r2 = candidate(after, "Ke7", chess.engine.Cp(-210))
        engine = Mock()
        engine.analyse.side_effect = lambda pos, **kw: (r1, r2) if pos.board_fen() == after.board_fen() else ()
        scout = Mock()
        scout.start.side_effect = EngineUnavailable()
        report = analyze_check_pressure(engine, scout, board, (quiet, chk), Event())
        with patch("chess_analyzer.session.AnalysisWorker") as worker:
            worker.return_value.forecast.lookup.return_value = None
            session = AnalysisSession(Path("."))
            try:
                session._install_main_line(board, (), "test")
                session.creative_plan_value.set(CHECK_PRESSURE)
                session._preferences_changed(None)
                session.lines = (quiet, chk)
                session.analysis_status = "ready"
                session.pressure_result = report
                session._draw_lines()
                self.assertTrue(any(r["san"] == "Bxf7+" for r in session.card_rows))
                self.assertNotIn("1 کیش در خط بررسی‌شده", session.pressure_label)
            finally:
                session.close()
