"""Show available sound moves while keeping Elo advice and engine depth intact."""

from collections import OrderedDict
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import chess
import chess.engine

from chess_analyzer.app import AnalyzerApp
from chess_analyzer.coach import EloBand, review_position
from chess_analyzer.engine import Candidate
from chess_analyzer.worker import AnalysisWorker, Job


def candidate(board, san, cp, depth=17):
    move = board.parse_san(san)
    return Candidate(move, chess.engine.PovScore(chess.engine.Cp(cp), board.turn), (move,), depth)


def panel_moves(board, lines):
    review = review_position(board, lines, EloBand(800, 1000))
    panel = SimpleNamespace(board=board, review=review, lines=lines, analysis_status="ready",
                            opening_options=(), style_value=SimpleNamespace(get=lambda: "متوازن"),
                            tactical_result=None, board_mates=(), cards=[None] * 5)
    return AnalyzerApp._candidate_moves(panel, {}), review


class SuggestionTests(unittest.TestCase):
    def test_lists_three_sound_moves_including_verified_elo_fallbacks(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        lines = [candidate(board, move, score) for move, score in
                 (("Qe3", 880), ("h5", 867), ("b4", 850), ("Re8+", -150), ("c4", -200))]

        moves, review = panel_moves(board, lines)

        self.assertLess(len(review.eligible), 3)
        self.assertEqual([move.review.san for move in moves], ["Qe3", "h5", "b4"])
        self.assertTrue(all(move.move in review.demands for move in moves))

    def test_does_not_fill_with_moves_that_lose_a_balanced_position(self):
        board = chess.Board()
        lines = [candidate(board, move, score) for move, score in
                 (("e4", 10), ("d4", 5), ("g4", -130), ("f3", -210), ("Nh3", -290))]

        moves, _ = panel_moves(board, lines)

        self.assertEqual({move.review.san for move in moves}, {"e4", "d4"})

    def test_retries_a_shallow_search_with_three_lines_and_caches_the_result(self):
        board = chess.Board()
        shallow = [candidate(board, san, 20, depth=9) for san in ("e4", "d4", "Nf3", "c4", "e3")]
        complete = [candidate(board, san, 20, depth=12) for san in ("e4", "d4", "Nf3")]
        worker = AnalysisWorker.__new__(AnalysisWorker)
        worker._cache = OrderedDict()
        worker._preview_cache = OrderedDict()
        worker._local_cache = OrderedDict()
        worker._search = Mock(side_effect=(shallow, complete))

        self.assertEqual(worker._lines(Job(1, board), board, publish_early=True), complete)
        self.assertEqual(worker._search.call_args.kwargs["count"], 3)
        self.assertEqual(worker._lines(Job(2, board), board, publish_early=True), complete)
        self.assertEqual(worker._search.call_count, 2)

    def test_uncached_played_move_gets_feedback_before_optional_refinement(self):
        previous = chess.Board()
        played = previous.parse_san("e4")
        board = previous.copy()
        board.push(played)
        worker = AnalysisWorker.__new__(AnalysisWorker)
        worker._cache = OrderedDict()
        worker._preview_cache = OrderedDict()
        worker._preview_labels = OrderedDict()
        worker.engine = Mock()
        worker._emit = Mock()
        worker._grade = Mock(side_effect=(False, True))
        worker._lines = Mock(return_value=[candidate(board, "e5", 10)])
        worker._search = Mock(return_value=[candidate(previous, "e4", 20, 13),
                                           candidate(previous, "d4", 14, 13)])
        worker._archive = Mock(return_value=())
        worker._compare_local = Mock()
        worker._run_tactical_scan = Mock()

        job = Job(1, board)
        worker._process(job)
        messages = [event.args[1] for event in worker._emit.call_args_list]
        self.assertLess(messages.index("lines"), messages.index("played_preview"))
        self.assertLess(messages.index("played_preview"), messages.index("analysis_done"))
        self.assertEqual(worker._search.call_count, 1)


if __name__ == "__main__":
    unittest.main()
