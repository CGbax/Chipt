"""Defensive suggestions must separate legal draw proofs and practical chances."""

from threading import Event
import unittest
from unittest.mock import Mock

import chess
from chess import engine

from chess_analyzer.coach import EloBand, review_played_move
from chess_analyzer.defense import DefenseOption, DefenseReport, DrawClaim, _draw_rule, analyze_defense, draw_claims, needs_defense, ordered_defenses
from chess_analyzer.engine import Candidate
from chess_analyzer.practice import MoveDemand, Skill


STALEMATE = "7k/5Kq1/8/8/8/8/8/6R1 w - - 0 1"
TRAP = "8/8/8/8/8/6k1/5q2/4R2K w - - 0 1"
PERPETUAL = "6k1/r7/8/5p2/3BQ3/1q6/8/7K w - - 0 1"


def candidate(board, san, score, depth=17):
    value = engine.Cp(score) if isinstance(score, int) else score
    position = board.copy()
    pv = tuple(position.push_san(token) for token in san.split())
    return Candidate(pv[0], engine.PovScore(value, board.turn), pv, depth)


class DrawDefenseTests(unittest.TestCase):
    def test_a_proven_stalemate_outside_engine_lines_overrides_the_losing_move(self):
        for board, alternative, save in (
            (chess.Board(STALEMATE), "Ke6", "Rxg7"),
            (chess.Board(STALEMATE).mirror(), "Ke3", "Rxg2"),
        ):
            stockfish = Mock()
            original = (candidate(board, alternative, -350),)
            self.assertTrue(needs_defense(board, original))
            plan = analyze_defense(stockfish, board, original, Event())
            first = plan.options[0]
            self.assertEqual(first.review.san, save)
            self.assertEqual(first.role, "مساوی قطعی")
            self.assertEqual(first.review.score.pov(board.turn).score(), 0)
            self.assertEqual(plan.score.pov(board.turn).score(), 0)
            self.assertIn("پات", first.reason)
            stockfish.analyse.assert_not_called()

    def test_forced_check_sequence_is_replayed_until_threefold(self):
        board = chess.Board(PERPETUAL)
        best = candidate(board, "Qd5+", 0)
        report = analyze_defense(Mock(), board, (best,), Event())
        first = report.options[0]
        self.assertEqual(first.review.san, "Qe8+")
        self.assertIn("کیش دائم", first.role)
        self.assertIn("مطالبه", first.role)
        terminal = board.copy()
        for index, move in enumerate(first.review.pv):
            if index % 2:
                self.assertEqual(list(terminal.legal_moves), [move])
            terminal.push(move)
        self.assertTrue(terminal.is_repetition(3))
        self.assertIsNone(_draw_rule(chess.Board(terminal.fen())))

    def test_a_current_claim_is_displayed_before_the_next_move(self):
        board = chess.Board("7k/8/8/8/8/6q1/8/K7 w - - 100 75")
        report = analyze_defense(Mock(), board, (candidate(board, "Kb2", -300),), Event())
        self.assertEqual(report.status, "همین موقعیت قابل‌مطالبهٔ مساوی است")
        self.assertIn("همین حالا", report.options[0].reason)

    def test_a_good_trap_states_the_reply_and_can_never_hide_a_refutation(self):
        board = chess.Board(TRAP)
        controls = (candidate(board, "Re2", -150), candidate(board, "Rb1", -173))
        trap = candidate(board, "Re3+ Kh4", -152)
        stockfish = Mock()
        stockfish.analyse.side_effect = [(trap,), (controls[0], trap, controls[1])]
        report = analyze_defense(stockfish, board, controls, Event())
        first = report.options[0]
        self.assertEqual(first.review.move, trap.move)
        self.assertEqual(first.role, "دام پات")
        self.assertIn("Qxe3", first.reason)
        self.assertIn("می‌گریزد", first.reason)
        self.assertIn(trap.move, stockfish.analyse.call_args_list[0].kwargs["root_moves"])
        self.assertEqual(stockfish.analyse.call_args_list[1].kwargs["root_moves"][:2],
                         tuple(line.move for line in controls))

        refuted = candidate(board, "Re3+ Kh4", -290)
        stockfish.analyse.side_effect = [(refuted,), (*controls, refuted)]
        report = analyze_defense(stockfish, board, controls, Event())
        self.assertTrue(all(option.review.move != trap.move for option in report.options))

    def test_a_forced_loss_is_reported_as_resistance(self):
        board = chess.Board("7k/8/8/8/8/6q1/8/K7 w - - 0 1")
        lines = (candidate(board, "Kb2", engine.Mate(-9)), candidate(board, "Ka2", engine.Mate(-6)))
        stockfish = Mock()
        stockfish.analyse.return_value = []
        report = analyze_defense(stockfish, board, lines, Event())
        self.assertEqual(report.status, "تساوی پیدا نشد · دفاع مقاوم")
        self.assertEqual([item.review.san for item in report.options], ["Kb2"])

    def test_shallow_probe_cannot_replace_a_deeper_mate_with_a_draw(self):
        board = chess.Board(TRAP)
        original = (candidate(board, "Re2", engine.Mate(-9), depth=21),
                    candidate(board, "Rb1", engine.Mate(-7), depth=21))
        scout = candidate(board, "Re3+ Kh4", 0, depth=11)
        stockfish = Mock()
        stockfish.analyse.side_effect = [(scout,),
                                        (scout, candidate(board, "Re2", -81, depth=11),
                                         candidate(board, "Rb1", -87, depth=11))]
        report = analyze_defense(stockfish, board, original, Event())
        self.assertEqual(report.score.relative.mate(), -9)
        self.assertEqual(report.depth, 21)
        self.assertEqual(report.options[0].review.san, "Re2")

    def test_elo_reranks_comparable_defenses_and_keeps_the_proven_draw_first(self):
        board = chess.Board(TRAP)
        hard = candidate(board, "Re3+ Kh4", -150)
        easy = candidate(board, "Re2", -173)
        complex_plan = DefenseOption(review_played_move(board, hard, hard), "دفاع", "", 1,
                                     MoveDemand("پاسخ دقیق", "", Skill.PATTERNS, 5))
        direct_plan = DefenseOption(review_played_move(board, hard, easy), "دفاع", "", 1,
                                    MoveDemand("دفاع ساده", "", Skill.FUNDAMENTALS, 2))
        report = DefenseReport("", (complex_plan, direct_plan), hard.score)
        self.assertEqual(ordered_defenses(board, report, EloBand(800, 1000))[0], direct_plan)
        self.assertEqual(ordered_defenses(board, report, EloBand(2400, 2600))[0], complex_plan)

        position = chess.Board(PERPETUAL)
        baseline = (candidate(position, "Qd5+", 0),)
        exact = analyze_defense(Mock(), position, baseline, Event())
        self.assertIn("مطالبه", ordered_defenses(position, exact, EloBand(800, 1000))[0].role)

    def test_draw_claims_distinguish_an_announced_move_from_a_current_claim(self):
        board = chess.Board()
        for san in "Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1".split():
            board.push_san(san)
        intended = board.parse_san("Ng8")
        original = board.fen()
        rule = chess.Termination.THREEFOLD_REPETITION
        self.assertEqual(draw_claims(board), (DrawClaim(rule, intended),))
        self.assertEqual(board.fen(), original)
        board.push(intended)
        self.assertEqual(draw_claims(board), (DrawClaim(rule),))

    def test_fifty_move_claim_excludes_captures_pawn_moves_and_finished_games(self):
        board = chess.Board("7k/8/8/8/8/5Q2/p7/7K w - - 99 50")
        claims = draw_claims(board)
        self.assertTrue(claims)
        self.assertTrue(all(claim.rule == chess.Termination.FIFTY_MOVES
                            and not board.is_zeroing(claim.move) for claim in claims))
        board.halfmove_clock = 100
        self.assertEqual(draw_claims(board), (DrawClaim(chess.Termination.FIFTY_MOVES),))
        board.halfmove_clock = 150
        self.assertFalse(draw_claims(board))

    def test_winning_and_opening_positions_do_not_switch_objective(self):
        board = chess.Board()
        self.assertFalse(needs_defense(board, (candidate(board, "e4", 24),)))
        self.assertFalse(needs_defense(board, (candidate(board, "e4", 190),)))
        self.assertFalse(needs_defense(board, (candidate(board, "e4", -190, depth=5),)))


    def test_multi_reply_perpetual_check_is_proven_automatically(self):
        # 1. Qg5+ forces Black between Kf8 and Kh8 (2 replies), then 2. Qd8+ Kg7 3. Qg5+ proves perpetual.
        board = chess.Board("8/5pkp/8/3Q4/8/1q6/2r5/K7 w - - 0 1")
        losing = (candidate(board, "Qd1", -700),)
        stockfish = Mock()
        report = analyze_defense(stockfish, board, losing, Event())
        first = report.options[0]
        self.assertEqual(first.review.san, "Qg5+")
        self.assertGreaterEqual(first.priority, 4)
        self.assertIn("کیش دائم", first.role)
        self.assertEqual(report.score.pov(board.turn).score(), 0)
        stockfish.analyse.assert_not_called()

    def test_mad_rook_forced_stalemate_sequence_overrides_losing_line(self):
        # 1. Re8+ Kh7 2. Rh8+ Kxh8 is an unavoidable stalemate even when baseline only lists a losing move.
        board = chess.Board("7k/5p2/5Pp1/8/8/7p/5q1P/4R2K w - - 0 1")
        losing = (candidate(board, "Rg1", engine.Mate(-1)),)
        stockfish = Mock()
        report = analyze_defense(stockfish, board, losing, Event())
        first = report.options[0]
        self.assertEqual(first.review.san, "Re8+")
        self.assertEqual(first.priority, 4)
        self.assertEqual(first.role, "مساوی قطعی")
        self.assertIn("پات", first.reason)
        stockfish.analyse.assert_not_called()

    def test_hopeless_position_prefers_stalemate_trap_and_last_pawn_clear(self):
        # Down -600, a stalemate trap (-710 if avoided) is practically superior to passively losing (-600).
        board = chess.Board(TRAP)
        controls = (candidate(board, "Re2", -600), candidate(board, "Rb1", -620))
        trap = candidate(board, "Re3+ Kh4", -710)
        stockfish = Mock()
        stockfish.analyse.side_effect = [(trap,), (controls[0], controls[1], trap)]
        report = analyze_defense(stockfish, board, controls, Event())
        self.assertEqual(report.options[0].review.san, "Re3+")
        self.assertEqual(report.options[0].role, "دام پات")

        # Clearing the opponent's last pawn in a hopeless endgame gets promoted over passive waiting.
        endgame = chess.Board("8/8/4k3/4p3/8/3N4/2r5/4K3 w - - 0 1")
        passive = (candidate(endgame, "Kd1", -460), candidate(endgame, "Nb4", -480))
        clear = candidate(endgame, "Nxe5", -520)
        stockfish = Mock()
        stockfish.analyse.side_effect = [(clear,), (passive[0], passive[1], clear)]
        report = analyze_defense(stockfish, endgame, passive, Event())
        self.assertEqual(report.options[0].review.san, "Nxe5")
        self.assertEqual(report.options[0].role, "پاک‌کردن آخرین پیادهٔ حریف")

    def test_check_pressure_and_initiative_both_pivot_to_draw_survival_when_hopeless(self):
        from pathlib import Path
        from unittest.mock import patch as mock_patch
        from chess_analyzer.check_pressure import CHECK_PRESSURE, INITIATIVE_PLAN
        from chess_analyzer.session import AnalysisSession

        board = chess.Board(STALEMATE)
        losing = (candidate(board, "Ke6", -650),)
        defense = analyze_defense(Mock(), board, losing, Event())
        with mock_patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(Path("."))
            session.worker.forecast.lookup.return_value = None
            for plan in (CHECK_PRESSURE, INITIATIVE_PLAN):
                session._install_main_line(board, (), "test", cursor=0)
                session.creative_plan_value.set(plan)
                session._preferences_changed(None)
                session.lines = losing
                session.analysis_status = "ready"
                session.defense_result = defense
                session._draw_lines()
                self.assertTrue(session.card_rows, f"Expected survival card for {plan}")
                self.assertEqual(session.card_rows[0]["san"], "Rxg7")
            session.close()

    def test_dead_lost_bait_stalemate_trap_beats_passive_moves_even_with_large_cp_or_mate_drop(self):
        # Down -650 or Mate(-11): a desperado stalemate trap (Re3+ where Qxe3 is stalemate)
        # must NOT be discarded even if declining is -1000 or Mate(-5).
        board = chess.Board(TRAP)
        for controls, trap_score in (
            ((candidate(board, "Re2", -650), candidate(board, "Rb1", -680)), -1020),
            ((candidate(board, "Re2", engine.Mate(-11)), candidate(board, "Rb1", engine.Mate(-10))), engine.Mate(-5)),
            ((candidate(board, "Re2", -650), candidate(board, "Rb1", -680)), engine.Mate(-6)),
        ):
            with self.subTest(trap_score=trap_score):
                trap = candidate(board, "Re3+ Kh4", trap_score)
                stockfish = Mock()
                stockfish.analyse.side_effect = [(trap,), (controls[0], controls[1], trap)]
                report = analyze_defense(stockfish, board, controls, Event())
                self.assertEqual(report.options[0].review.san, "Re3+")
                self.assertEqual(report.options[0].role, "دام پات")

    def test_five_passive_baseline_moves_never_starve_forced_mad_rook_stalemate(self):
        board = chess.Board("7k/5p2/5Pp1/8/8/7p/5q1P/4R2K w - - 0 1")
        five_losing = tuple(
            candidate(board, san, engine.Mate(-2))
            for san in ("Rg1", "Rd1", "Rc1", "Rb1", "Ra1")
        )
        stockfish = Mock()
        report = analyze_defense(stockfish, board, five_losing, Event())
        self.assertEqual(report.options[0].review.san, "Re8+")
        self.assertEqual(report.options[0].role, "مساوی قطعی")
        stockfish.analyse.assert_not_called()

    def test_opposite_colored_bishops_fortress_and_pawn_liquidation_outrank_passive_shuffles(self):
        # 1a. Capturing the last knight to enter true opposite-colored bishops (Bf3 light vs be7 dark)
        ocb = chess.Board("8/4bpk1/6p1/3n3p/8/5B2/7P/6K1 w - - 0 1")
        passive = (candidate(ocb, "Kf2", -340), candidate(ocb, "Kg2", -360))
        trade_ocb = candidate(ocb, "Bxd5", -410)
        stockfish = Mock()
        stockfish.analyse.side_effect = [(trade_ocb,), (passive[0], passive[1], trade_ocb)]
        report = analyze_defense(stockfish, ocb, passive, Event())
        self.assertEqual(report.options[0].review.san, "Bxd5")
        self.assertEqual(report.options[0].role, "دژ فیل ناهمرنگ")

        # 1b. Trading knights (Nxd5 ...cxd5) to reach opposite-colored bishops endgame
        ocb2 = chess.Board("8/4bpk1/2p3p1/3n4/8/2N2B2/7P/6K1 w - - 0 1")
        passive_ocb2 = (candidate(ocb2, "Kf2", -340), candidate(ocb2, "Kg2", -360))
        trade_n = candidate(ocb2, "Nxd5", -400)
        stockfish_ocb2 = Mock()
        stockfish_ocb2.analyse.side_effect = [(trade_n,), (passive_ocb2[0], passive_ocb2[1], trade_n)]
        report_ocb2 = analyze_defense(stockfish_ocb2, ocb2, passive_ocb2, Event())
        self.assertEqual(report_ocb2.options[0].review.san, "Nxd5")
        self.assertEqual(report_ocb2.options[0].role, "دژ فیل ناهمرنگ")

        # 2. Reducing enemy pawns from 2 -> 1 when down a Rook in a hopeless endgame
        liq = chess.Board("8/5pk1/8/4p3/8/3N4/2r5/4K3 w - - 0 1")
        passive2 = (candidate(liq, "Kd1", -520), candidate(liq, "Nb4", -540))
        take_pawn = candidate(liq, "Nxe5", -610)
        stockfish2 = Mock()
        stockfish2.analyse.side_effect = [(take_pawn,), (passive2[0], passive2[1], take_pawn)]
        report2 = analyze_defense(stockfish2, liq, passive2, Event())
        self.assertEqual(report2.options[0].review.san, "Nxe5")
        self.assertEqual(report2.options[0].role, "کاهش پیاده‌های حریف")

    def test_stalemate_setup_and_perpetual_swindle_outrank_passive_king_shuffles(self):
        # 1. Stalemate setup: escaping Qd4+ with Kh1 (0 flights) arms Re3+ Qxe3 stalemate trap
        setup_board = chess.Board("8/8/8/8/3q4/6k1/8/4R1K1 w - - 0 1")
        passive = (candidate(setup_board, "Kf1", -580), candidate(setup_board, "Re3", -650))
        tuck = candidate(setup_board, "Kh1", -660)
        stockfish = Mock()
        stockfish.analyse.side_effect = [(tuck,), (passive[0], passive[1], tuck)]
        report = analyze_defense(stockfish, setup_board, passive, Event())
        self.assertEqual(report.options[0].review.san, "Kh1")
        self.assertEqual(report.options[0].role, "آماده‌سازی دام پات")

        # 2. Practical perpetual swindle: checking exposed enemy king beats passive waiting when down -500
        swindle = chess.Board("6k1/5p2/6p1/8/8/1q6/r4PPP/3Q2K1 w - - 0 1")
        passive_s = (candidate(swindle, "Qe1", -520), candidate(swindle, "Qf1", -540))
        chk = candidate(swindle, "Qd8+ Kg7 Qd4+ Kg8", -590)
        stockfish2 = Mock()
        stockfish2.analyse.side_effect = [(chk,), (passive_s[0], passive_s[1], chk)]
        report2 = analyze_defense(stockfish2, swindle, passive_s, Event())
        self.assertEqual(report2.options[0].review.san, "Qd8+")
        self.assertEqual(report2.options[0].role, "تلاش برای کیش دائم")

    def test_initiative_pivots_to_practical_draw_at_minus_180_when_no_tactical_counterplay(self):
        from pathlib import Path
        from unittest.mock import patch as mock_patch
        from chess_analyzer.check_pressure import INITIATIVE_PLAN
        from chess_analyzer.session import AnalysisSession
        from chess_analyzer.style_search import preview_plan

        board = chess.Board(TRAP)
        controls = (candidate(board, "Re2", -180), candidate(board, "Rb1", -195))
        trap = candidate(board, "Re3+ Kh4", -182)
        stockfish = Mock()
        stockfish.analyse.side_effect = [(trap,), (controls[0], trap, controls[1])]
        defense = analyze_defense(stockfish, board, controls, Event())
        with mock_patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(Path("."))
            session.worker.forecast.lookup.return_value = None
            session._install_main_line(board, (), "test", cursor=0)
            session.creative_plan_value.set(INITIATIVE_PLAN)
            session._preferences_changed(None)
            session.lines = controls
            session.analysis_status = "ready"
            session.plan_result = preview_plan(board, controls, INITIATIVE_PLAN, Event())
            session.defense_result = defense
            session._draw_lines()
            self.assertEqual(session.card_rows[0]["san"], "Re3+")
            self.assertIn("دام پات", session.card_rows[0]["role"])
            session.close()


if __name__ == "__main__":
    unittest.main()
