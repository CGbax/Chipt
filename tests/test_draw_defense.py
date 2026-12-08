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


if __name__ == "__main__":
    unittest.main()
