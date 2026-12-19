"""Keep early move advice on complete, comparable UCI iterations."""

import unittest

import chess
import chess.engine

from chess_analyzer.engine import _search_result


class EngineProgressTests(unittest.TestCase):
    def test_publishes_first_complete_qualified_frame_before_final_result(self):
        board = chess.Board()
        first = chess.Move.from_uci("e2e4")
        second = chess.Move.from_uci("d2d4")
        published = []

        def report(depth, rank, move, **flags):
            return {"depth": depth, "multipv": rank, "pv": [move],
                    "score": chess.engine.PovScore(chess.engine.Cp(22 - rank), board.turn), **flags}

        def updates():
            yield report(10, 1, first)
            yield report(10, 2, second)
            yield report(11, 1, first)
            yield report(11, 2, second, lowerbound=True)
            yield report(11, 2, chess.Move.from_uci("e7e5"))
            self.assertEqual(published, [])
            yield report(11, 2, second)
            self.assertEqual([[line.depth for line in frame] for frame in published], [[11, 11]])
            yield report(13, 1, second)
            yield report(13, 2, first)

        result = _search_result(updates(), board, 2, first_frame=(11, published.append))

        self.assertEqual(len(published), 1)
        self.assertEqual([line.move for line in published[0]], [first, second])
        self.assertEqual([line.move for line in result], [second, first])
        self.assertEqual([line.depth for line in result], [13, 13])



    def test_worker_falls_back_to_berserk_when_stockfish_is_unavailable(self):
        from collections import OrderedDict
        from unittest.mock import Mock
        from chess_analyzer.engine import Candidate, EngineInfo, EngineUnavailable
        from chess_analyzer.worker import AnalysisWorker, Job
        from pathlib import Path

        board = chess.Board()
        e4 = board.parse_san("e4")
        berserk_line = Candidate(e4, chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE), (e4,), 17)
        berserk_info = EngineInfo("Berserk 14", Path("berserk.exe"), 2, 48, None, None)

        worker = AnalysisWorker.__new__(AnalysisWorker)
        worker.engine = Mock()
        worker.engine.start.side_effect = EngineUnavailable("Stockfish crashed")
        worker.engine.analyse.side_effect = EngineUnavailable("Stockfish crashed")
        worker.berserk = Mock()
        worker.berserk.start.return_value = berserk_info
        worker.berserk.analyse.return_value = [berserk_line]
        worker._fallback_to_berserk = False
        worker._primary_retry_at = 0.0
        worker._cache = OrderedDict()
        worker._preview_cache = OrderedDict()
        worker._preview_labels = OrderedDict()
        worker._local_cache = OrderedDict()
        worker._defense_cache = OrderedDict()
        worker._tactical_cache = OrderedDict()
        worker._emit = Mock()
        worker._archive = Mock(return_value=())
        worker._compare_local = Mock()
        worker._run_tactical_scan = Mock()

        worker._process(Job(1, board))
        events = [call.args[1] for call in worker._emit.call_args_list]
        self.assertIn("engine", events)
        self.assertIn("lines", events)
        self.assertNotIn("error", events)
        self.assertTrue(worker._fallback_to_berserk)

    def test_berserk_fallback_does_not_poison_primary_cache(self):
        from collections import OrderedDict
        from unittest.mock import Mock
        from chess_analyzer.engine import Candidate, EngineInfo, EngineUnavailable
        from chess_analyzer.worker import AnalysisWorker, Job
        from pathlib import Path

        board = chess.Board()
        e4 = board.parse_san("e4")
        berserk_line = Candidate(e4, chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE), (e4,), 17)
        berserk_info = EngineInfo("Berserk 14", Path("berserk.exe"), 2, 48, None, None)

        worker = AnalysisWorker.__new__(AnalysisWorker)
        worker.engine = Mock()
        worker.engine.start.side_effect = EngineUnavailable("Stockfish crashed")
        worker.engine.analyse.side_effect = EngineUnavailable("Stockfish crashed")
        worker.berserk = Mock()
        worker.berserk.start.return_value = berserk_info
        worker.berserk.analyse.return_value = [berserk_line]
        worker._fallback_to_berserk = False
        worker._primary_retry_at = 0.0
        worker._cache = OrderedDict()
        worker._preview_cache = OrderedDict()
        worker._preview_labels = OrderedDict()
        worker._local_cache = OrderedDict()
        worker._defense_cache = OrderedDict()
        worker._tactical_cache = OrderedDict()
        worker._emit = Mock()
        worker._archive = Mock(return_value=())
        worker._compare_local = Mock()
        worker._run_tactical_scan = Mock()

        worker._process(Job(1, board))
        self.assertTrue(worker._fallback_to_berserk)
        self.assertEqual(len(worker._cache), 0)


if __name__ == "__main__":
    unittest.main()
