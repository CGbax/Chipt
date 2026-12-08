"""Regression positions for choosing a sound lesson at the selected rating."""

import unittest
from dataclasses import replace

import chess
import chess.engine

from chess_analyzer.coach import EloBand, review_played_move, review_position
from chess_analyzer.engine import Candidate
from chess_analyzer.practice import Skill, move_demand


BEGINNER = EloBand(800, 1000)
ADVANCED = EloBand(2400, 2600)
TAL_LARSEN = "6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34"


def line(board, san, score, depth=17):
    position = board.copy()
    pv = []
    for token in san.split():
        move = position.parse_san(token)
        position.push(move)
        pv.append(move)
    value = chess.engine.Cp(score) if isinstance(score, int) else score
    return Candidate(pv[0], chess.engine.PovScore(value, board.turn), tuple(pv), depth)


class EloPracticeTests(unittest.TestCase):
    def setUp(self):
        self.board = chess.Board(TAL_LARSEN)
        self.sacrifice = line(self.board, "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", 875)
        self.direct = line(self.board, "c4", 830)

    def test_same_search_can_recommend_different_moves(self):
        candidates = (self.sacrifice, self.direct)
        beginner = review_position(self.board, candidates, BEGINNER)
        experienced = review_position(self.board, candidates, ADVANCED)
        self.assertEqual(beginner.best.move, self.sacrifice.move)
        self.assertEqual(beginner.practical.move, self.direct.move)
        self.assertEqual(experienced.practical.move, self.sacrifice.move)
        self.assertEqual(beginner.demands[self.sacrifice.move].skill, Skill.ADVANCED)
        self.assertEqual(beginner.demands[self.direct.move].theme, "پیشروی پیادهٔ رونده")
        self.assertEqual([move.depth for move in beginner.moves], [move.depth for move in experienced.moves])

    def test_elo_changes_selection_with_same_display_length(self):
        early = EloBand(600, 800)
        self.assertEqual(early.practice_plies, BEGINNER.practice_plies)
        first = review_position(self.board, (self.direct,), early)
        second = review_position(self.board, (self.direct,), BEGINNER)
        self.assertIsNone(first.practical)
        self.assertEqual(second.practical.move, self.direct.move)

    def test_material_offer_is_visible_even_if_line_is_truncated(self):
        short = replace(self.sacrifice, pv=self.sacrifice.pv[:1])
        full = move_demand(self.board, self.sacrifice)
        excerpt = move_demand(self.board, short)
        self.assertEqual(full.theme, excerpt.theme)
        self.assertFalse(BEGINNER.learning_level.fits(excerpt))

    def test_no_simpler_choice_is_better_than_a_blunder(self):
        inferior = line(self.board, "c4", -150)
        result = review_position(self.board, (self.sacrifice, inferior), BEGINNER)
        self.assertIsNone(result.practical)
        self.assertIn(inferior.move, result.rejections)
        self.assertIn(self.sacrifice.move, result.demands)

    def test_simple_theme_cannot_justify_losing_a_balanced_position(self):
        board = chess.Board()
        strong = line(board, "e4", -10)
        losing = line(board, "d4", -55)
        for band in (BEGINNER, ADVANCED):
            with self.subTest(band=band.label):
                result = review_position(board, (strong, losing), band)
                self.assertEqual(result.practical.move, strong.move)
                self.assertIn(losing.move, result.rejections)

    def test_simple_centre_play_is_recognized(self):
        board = chess.Board()
        centre = line(board, "c4 e5 Nc3", 20)
        self.assertEqual(move_demand(board, centre).theme, "کنترل مرکز")
        self.assertEqual(move_demand(board, centre).calculation_plies, 1)

    def test_quick_queen_fork_is_a_teachable_tactic(self):
        board = chess.Board("r2q3r/pb1p1Bkp/1p2pn1N/2p3B1/3n4/4Q3/PPP2PPP/R3K2R b KQ - 1 15")
        fork = line(board, "Nxc2+ Ke2 Nxe3", 785)
        demand = move_demand(board, fork)
        self.assertEqual(demand.theme, "چنگال با کیش")
        self.assertEqual(demand.calculation_plies, 3)
        self.assertTrue(BEGINNER.learning_level.fits(demand))

    def test_clear_mate_and_forced_reply_remain_accessible(self):
        mating = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        mate = line(mating, "Qg7#", chess.engine.Mate(1), depth=4)
        self.assertEqual(review_position(mating, (mate,), BEGINNER).practical.move, mate.move)
        forced = chess.Board("7k/R7/5K2/8/8/8/8/8 b - - 0 1")
        reply = line(forced, forced.san(next(iter(forced.legal_moves))), -150, depth=4)
        self.assertEqual(review_position(forced, (reply,), BEGINNER).practical.label, "Forced")

    def test_compared_archive_move_uses_the_same_elo_decision(self):
        feedback = review_played_move(self.board, self.sacrifice, self.direct)
        comparison = ((feedback, self.sacrifice),)
        preview = review_position(self.board, (self.sacrifice,), BEGINNER, complete=False,
                                  local_comparisons=comparison)
        ready = review_position(self.board, (self.sacrifice,), BEGINNER, local_comparisons=comparison)
        too_shallow = review_position(self.board, (self.sacrifice,), BEGINNER,
                                      local_comparisons=((replace(feedback, depth=9), self.sacrifice),))
        self.assertIsNone(preview.practical)
        self.assertEqual(ready.practical.move, self.direct.move)
        self.assertIsNone(too_shallow.practical)

    def test_grade_at_the_loss_boundary_is_symmetric_between_colors(self):
        white = chess.Board("r1bqk2r/4bppp/p1np1n2/1p1Np1B1/4P3/N7/PPP2PPP/R2QKB1R w KQkq - 2 10")
        black = white.mirror()
        review_white = review_played_move(white, line(white, "Bxf6", 40), line(white, "Be2", -87))
        review_black = review_played_move(black, line(black, "Bxf3", 40), line(black, "Be7", -87))
        self.assertEqual(review_white.loss, review_black.loss)
        self.assertEqual(review_white.label, review_black.label)


if __name__ == "__main__":
    unittest.main()
