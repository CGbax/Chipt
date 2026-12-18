"""Chess960 coverage independent of the installed engine or an internet connection."""

from pathlib import Path
from queue import SimpleQueue
from unittest import TestCase
from unittest.mock import patch

import chess
from PIL import Image

from chess_analyzer.opening_forecast import position_key
from chess_analyzer.pgn_input import read_pgn_text, read_position
from chess_analyzer.phone import PhoneBridge
from chess_analyzer.screen_pieces import board_options
from chess_analyzer.screen_sync import BoardTracker, ScreenSync, _legal_continuation, orient
from chess_analyzer.session import AnalysisSession


class Chess960Tests(TestCase):
    def sync(self):
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        return sync

    def test_all_starts_both_orientations(self):
        for number in range(960):
            expected = chess.Board.from_chess960_pos(number)
            for flipped in (True, False):
                labels = orient(expected.piece_map(), flipped)
                direction, board, pending = next(board_options(labels))
                self.assertEqual(direction, flipped, number)
                self.assertEqual(board.chess960_pos(), number)
                self.assertEqual(board.chess960, number != 518)
                self.assertEqual(board.shredder_fen(), expected.shredder_fen())
                self.assertFalse(pending)

    def test_identical_518_requires_explicit_mode_and_its_own_cache(self):
        standard = chess.Board()
        target = chess.Board.from_chess960_pos(518)
        sync = self.sync()
        sync.force_960 = True
        self.assertNotEqual(position_key(standard), position_key(target))
        crop = Image.new("RGB", (480, 480))
        with patch("chess_analyzer.screen_sync.read_shapes", return_value=standard.piece_map()):
            result = sync._read_position(crop, standard, ())
            update = sync._commit_position((0, 0, 480, 480), crop, standard, *result)
        self.assertTrue(update.position.chess960)
        self.assertFalse(update.pending_turn)
        self.assertEqual(update.position, target)

    def test_switching_known_game_to_518_replays_castle_and_preserves_history(self):
        board = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "O-O", "a5"):
            board.push_san(san)
        sync = self.sync()
        sync.force_960 = True
        with patch("chess_analyzer.screen_sync.read_shapes", return_value=board.piece_map()):
            _, converted, pending = sync._read_position(None, board, ())
        self.assertFalse(pending)
        self.assertTrue(converted.chess960)
        self.assertEqual(converted.move_stack[-2].uci(), "e1h1")
        self.assertEqual(converted.fen(en_passant="fen"), board.fen(en_passant="fen"))
        self.assertEqual(board.move_stack[-2].uci(), "e1g1")

    def test_partial_read_cannot_use_unknown_set_calibration(self):
        sync = self.sync()
        with patch("chess_analyzer.screen_sync.read_shapes", return_value={}), \
                patch("chess_analyzer.screen_sync.known_pieces") as weaker:
            self.assertIsNone(sync._read_position(None, chess.Board(), ()))
            weaker.assert_not_called()

    def test_early_knight_and_pawn_restore_rights_and_stack(self):
        start = chess.Board.from_chess960_pos(3)
        sync = self.sync()
        for san in ("Nc3", "e5"):
            start.push_san(san)
            with patch("chess_analyzer.screen_sync.read_shapes", return_value=start.piece_map()):
                _, result, pending = sync._read_position(None, chess.Board(), ())
            self.assertFalse(pending)
            self.assertTrue(result.chess960)
            self.assertEqual(result.move_stack, start.move_stack)
            self.assertEqual(result.shredder_fen(en_passant="fen"), start.shredder_fen(en_passant="fen"))

    def test_forced_midgame_does_not_invent_rights(self):
        target = chess.Board.from_chess960_pos(121)
        for move in ("d4", "e5", "dxe5"):
            target.push_san(move)
        sync = self.sync()
        sync.force_960 = True
        with patch("chess_analyzer.screen_sync.read_shapes", return_value=target.piece_map()):
            _, diagram, pending = sync._read_position(None, chess.Board(), ())
            _, preserved, _ = sync._read_position(None, target, ())
        self.assertTrue(pending)
        self.assertTrue(diagram.chess960)
        self.assertEqual(diagram.castling_rights, 0)
        self.assertIs(preserved, target)

    def test_castling_stationary_king_or_rook_and_swap_with_missed_reply(self):
        for rank, rights, san in (("6KR", "H", "O-O"), ("4KR2", "F", "O-O"),
                                  ("5KR1", "G", "O-O"), ("R1K5", "A", "O-O-O"),
                                  ("3RK3", "D", "O-O-O"), ("2RK4", "C", "O-O-O")):
            root = chess.Board(f"4k3/p7/8/8/8/8/8/{rank} w {rights} - 0 1", chess960=True)
            after = root.copy()
            for step in (san, "a6"):
                after.push_san(step)
                line = _legal_continuation(root, after.piece_map())
                self.assertIsNotNone(line, rank)
                self.assertEqual(line[1], tuple(after.move_stack))

    def test_fen_and_pgn_keep_variant_and_castling_notation(self):
        root = read_position("960 3")
        self.assertTrue(read_position("960 518").chess960)
        self.assertFalse(read_position(chess.STARTING_FEN).chess960)
        self.assertTrue(read_position(root.shredder_fen()).chess960)
        game = read_pgn_text(f'[Variant "Chess960"]\n[SetUp "1"]\n[FEN "{root.fen()}"]\n\n1. O-O O-O *')
        self.assertTrue(game.board().chess960)
        self.assertEqual([m.uci() for m in game.mainline_moves()], ["f1g1", "f8g8"])
        for text in ("960 960", "960 -1", "960 bad"):
            with self.assertRaises(ValueError):
                read_position(text)

    def test_stable_frames_reuse_labels_but_still_need_confirmation(self):
        root = chess.Board.from_chess960_pos(3)
        after = root.copy()
        castle = after.push_san("O-O")
        sync = self.sync()
        sync.mode = "watching"
        sync.region = (0, 0, 420, 420)
        sync.tracker = BoardTracker()
        a, b = [Image.new("RGB", (420, 420), shade) for shade in ("white", "gray")]
        with patch("chess_analyzer.screen_sync.read_shapes",
                   side_effect=[root.piece_map(), after.piece_map()]) as classifier:
            self.assertTrue(sync.tracker.calibrate(a, root))
            self.assertIsNone(sync._consume_frame(b, root, cropped=True))
            update = sync._consume_frame(b.copy(), root, cropped=True)
            self.assertEqual(update.moves, (castle,))
            self.assertIsNone(sync._consume_frame(b, after, cropped=True))
            self.assertEqual(classifier.call_count, 2)

    def test_phone_mode_switch_and_atomic_castles(self):
        screen = ScreenSync()
        with patch("chess_analyzer.session.AnalysisWorker") as worker:
            worker.return_value.events = SimpleQueue()
            session = AnalysisSession(Path("."), phone_only=True, screen_sync=screen)
            self.addCleanup(session.close)
            session.phone_bridge = PhoneBridge()
            payload = {"action": "screen_start", "revision": session.revision}
            self.assertEqual(session._apply_phone_action(dict(payload, chess960="false"))[0], 422)
            self.assertFalse(screen.active)
            self.assertEqual(session._apply_phone_action(dict(payload, chess960=True))[0], 200)
            self.assertTrue(screen.force_960)
            root = chess.Board.from_chess960_pos(3)
            moves = tuple(map(chess.Move.from_uci, ("f1g1", "f8g8")))
            self.assertTrue(session._apply_screen_update(root, moves, pending_turn=False))
            state = session.phone_bridge.snapshot()
            self.assertTrue(state["chess960"])
            self.assertEqual(state["last_move"]["san"], "O-O")
            self.assertEqual(state["board"]["f8"], "r")
            self.assertEqual(state["board"]["g1"], "K")
            worker.return_value.submit.assert_called_once()
