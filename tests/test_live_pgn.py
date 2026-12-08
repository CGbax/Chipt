from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import chess
import chess.engine

from chess_analyzer.engine import AnalysisInterrupted, Candidate
from chess_analyzer.fair_play import DEPTH, _recorded_lines
from chess_analyzer.pgn_input import LivePgn, file_stamp, read_pgn


class LivePgnTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "current.pgn"
        self.write("*")
        self.source = LivePgn(self.path, file_stamp(self.path))

    def write(self, moves, result="*"):
        self.path.write_text(f'[Event "Test"]\n[Result "{result}"]\n\n{moves}\n', encoding="utf-8")

    def test_reads_only_a_changed_settled_snapshot(self):
        self.assertIsNone(self.source.poll())
        self.write("1. e4 *")
        self.assertIsNone(self.source.poll())
        self.write("1. e4 e5 *")
        self.assertIsNone(self.source.poll())
        game = self.source.poll()
        self.assertEqual(tuple(move.uci() for move in game.mainline_moves()), ("e2e4", "e7e5"))
        self.assertIsNone(self.source.poll())

    def test_ignores_invalid_snapshot_and_recovers_after_replacement(self):
        self.write("1. e4 Ke7 *")
        self.assertIsNone(self.source.poll())
        with patch("chess.pgn.GameBuilder.handle_error", lambda builder, error: builder.game.errors.append(error)):
            self.assertIsNone(self.source.poll())
        self.path.unlink()
        self.assertIsNone(self.source.poll())
        replacement = self.path.with_suffix(".new")
        replacement.write_text('[Event "Test"]\n[Result "1-0"]\n\n1. e4 c5 1-0\n', encoding="utf-8")
        replacement.replace(self.path)
        self.assertIsNone(self.source.poll())
        self.assertEqual(self.source.poll().headers["Result"], "1-0")

    def test_discards_a_snapshot_changed_while_reading(self):
        self.write("1. e4 *")
        self.assertIsNone(self.source.poll())

        def simultaneous_update(path, **options):
            game = read_pgn(path, **options)
            self.write("1. e4 e5 2. Nf3 *")
            return game

        with patch("chess_analyzer.pgn_input.read_pgn", side_effect=simultaneous_update):
            self.assertIsNone(self.source.poll())
        self.assertIsNone(self.source.poll())
        self.assertEqual(len(tuple(self.source.poll().mainline_moves())), 3)

    def test_rejects_text_skipped_by_the_lenient_parser(self):
        for text in ("Only plain text", "1. e4 e5 2. Ke9 *", "1.e4 e5 {unterminated",
                     '[Result "1-0"]\n\n1. e4 0-1'):
            with self.subTest(pgn=text):
                self.path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_pgn(self.path)

    def test_preserves_comments_variations_and_first_game_of_an_archive(self):
        self.path.write_text(
            '[Event "First"]\n\n1.e4 {multiline\ncomment} (1. d4 d5) e5 $1 *\n\n'
            '[Event "Second"]\n\n1. c4 *\n', encoding="utf-8",
        )
        game = read_pgn(self.path, complete=True)
        self.assertEqual(game.headers["Event"], "First")
        self.assertEqual([move.uci() for move in game.mainline_moves()], ["e2e4", "e7e5"])
        self.assertEqual(len(game.variations), 2)

    def test_live_reader_ignores_complete_tokens_during_an_unfinished_write(self):
        self.write("1. e4 e5")
        self.assertEqual(len(list(read_pgn(self.path).mainline_moves())), 2)
        self.assertIsNone(self.source.poll())
        self.assertIsNone(self.source.poll())
        self.write("1. e4 e5 2.Nf3 *")
        self.assertIsNone(self.source.poll())
        self.assertEqual(len(list(self.source.poll().mainline_moves())), 3)


class ReplayCacheTests(unittest.TestCase):
    def setUp(self):
        self.board = chess.Board()
        root = chess.engine.PovScore(chess.engine.Cp(25), self.board.turn)
        self.exact = [Candidate(move, root, (move,), DEPTH)
                      for move in (chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4"))]
        self.engine = Mock()
        self.engine.analyse.return_value = self.exact
        self.cache = OrderedDict()
        self.cancel = Event()

    def test_can_reuse_exact_search_but_not_a_shallow_or_cancelled_one(self):
        shallow = [replace(line, depth=DEPTH - 1) for line in self.exact]
        self.engine.analyse.side_effect = [self.exact[:1], shallow, self.exact]
        for _ in range(4):
            _recorded_lines(self.engine, self.board, DEPTH, 1.0, self.cancel, self.cache)
        self.assertEqual(self.engine.analyse.call_count, 3)
        self.cancel.set()
        with self.assertRaises(AnalysisInterrupted):
            _recorded_lines(self.engine, self.board, DEPTH, 1.0, self.cancel, self.cache)

    def test_keeps_different_histories_with_the_same_final_fen_separate(self):
        a, b = self.board.copy(), self.board.copy()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8"):
            a.push_san(san)
        for san in ("Nc3", "Nc6", "Nb1", "Nb8"):
            b.push_san(san)
        self.assertEqual(a.fen(), b.fen())
        for board in (a, b, a):
            _recorded_lines(self.engine, board, DEPTH, 1.0, self.cancel, self.cache)
        self.assertEqual(self.engine.analyse.call_count, 2)


if __name__ == "__main__":
    unittest.main()
