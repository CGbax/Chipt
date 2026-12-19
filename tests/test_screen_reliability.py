"""Regression tests for visual identity, legal tracking and isolation of the engine."""

from pathlib import Path
from queue import SimpleQueue
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import patch

import chess
from PIL import Image, ImageDraw

from chess_analyzer.screen_shapes import plausible_material, read_shapes
from chess_analyzer.screen_sync import BoardTracker, ScreenSync
from chess_analyzer.session import AnalysisSession


DIAGRAM = "r3k2r/2b5/8/8/8/8/2B5/R3K2R w KQkq - 0 1"


def sketch(board, *, size=72, flipped=False):
    """Draw independent simplified shapes. No test-time download or reference images."""
    frame = Image.new("RGB", (800, 800))
    for sq in chess.SQUARES:
        row, col = divmod(sq if flipped else 63 - sq, 8)
        col = 7 - col
        cell = Image.new("RGB", (100, 100), ("#e6dec1", "#7b965e")[(row + col) % 2])
        piece = board.piece_at(sq)
        if piece:
            draw = ImageDraw.Draw(cell)
            fill = "#f8f8f8" if piece.color else "#575453"
            edge = "#242223"

            def polygon(points):
                draw.polygon(points, fill=fill, outline=edge, width=3)

            if piece.piece_type == chess.ROOK:
                polygon([(25, 18), (37, 18), (37, 28), (45, 28), (45, 17), (55, 17), (55, 28),
                         (63, 28), (63, 18), (75, 18), (72, 40), (66, 43), (72, 80), (28, 80),
                         (34, 43), (28, 40)])
                draw.line((30, 41, 70, 41), edge, width=3)
            elif piece.piece_type == chess.BISHOP:
                draw.ellipse((26, 22, 74, 81), fill, edge, width=3)
                polygon([(27, 48), (50, 16), (63, 27), (50, 50), (56, 51), (67, 32),
                         (74, 48), (71, 61), (27, 61)])
                draw.ellipse((43, 10, 57, 24), fill, edge, width=3)
            elif piece.piece_type == chess.KING:
                polygon([(44, 9), (56, 9), (56, 15), (64, 15), (64, 24), (56, 24), (56, 35),
                         (44, 35), (44, 24), (36, 24), (36, 15), (44, 15)])
                polygon([(33, 77), (12, 52), (12, 40), (21, 30), (38, 30), (50, 39),
                         (62, 30), (79, 30), (88, 40), (88, 52), (67, 77)])
                for x in (34, 65):
                    draw.ellipse((x - 8, 43, x + 8, 60), "#bbb696", edge, width=3)
            else:
                raise ValueError(piece)
            draw.rounded_rectangle((21, 74, 79, 90), 5, fill, edge, width=3)
        frame.paste(cell, (100 * col, 100 * row))
    return frame.resize((size * 8, size * 8), Image.Resampling.LANCZOS)


class ScreenReliabilityTests(TestCase):
    def lock(self, board):
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        sync.region = (0, 0, 576, 576)
        sync.tracker = BoardTracker()
        self.assertTrue(sync.tracker.calibrate(sketch(board), board))
        self.assertTrue(sync.tracker.visual)
        sync.mode = "watching"
        return sync

    def test_rook_bishop_identity_on_light_and_dark_squares(self):
        board = chess.Board(DIAGRAM)
        for size in (36, 57, 84):
            for flipped in (False, True):
                with self.subTest(size=size, flipped=flipped):
                    image = sketch(board, size=size, flipped=flipped)
                    expected = {63 - sq if flipped else sq: p for sq, p in board.piece_map().items()}
                    self.assertEqual(read_shapes(image), expected)
                    wrong = board.copy()
                    wrong.set_piece_at(chess.A1, chess.Piece(chess.BISHOP, chess.WHITE))
                    self.assertFalse(BoardTracker().calibrate(image, wrong))

    def test_both_castles_followed_by_rooks_and_bishops(self):
        board = chess.Board(DIAGRAM)
        sync = self.lock(board)
        for san in ("O-O", "O-O-O", "Rfe1", "Bd6", "Bf5", "Kb8", "Re7"):
            target = board.copy()
            move = target.push_san(san)
            image = sketch(target)
            self.assertIsNone(sync._consume_frame(image, board, cropped=True))
            result = sync._consume_frame(image, board, cropped=True)
            self.assertIsNone(result.position)
            self.assertEqual(result.moves, (move,))
            board.push(move)
        self.assertFalse(board.castling_rights)

    def test_impossible_bishops_need_promotions(self):
        pieces = chess.Board().piece_map()
        pieces[chess.A1] = pieces[chess.C1]
        self.assertFalse(plausible_material(pieces))
        del pieces[chess.A2]
        self.assertTrue(plausible_material(pieces))

    def test_one_unreadable_square_never_becomes_a_move(self):
        board = chess.Board(DIAGRAM)
        sync = self.lock(board)
        after = board.copy()
        move = after.push_san("O-O")
        image = sketch(after)
        bad = image.copy()
        ImageDraw.Draw(bad).rectangle((9, 510, 49, 560), fill="magenta")
        self.assertFalse(read_shapes(bad))
        for frame in (image, bad, image):
            self.assertIsNone(sync._consume_frame(frame, board, cropped=True))
        self.assertEqual(sync._consume_frame(image, board, cropped=True).moves, (move,))

    def test_repeated_piece_substitution_cannot_replace_the_game(self):
        board = chess.Board(DIAGRAM)
        sync = self.lock(board)
        substitute = board.copy()
        substitute.set_piece_at(chess.H1, chess.Piece(chess.BISHOP, chess.WHITE))
        substitute.castling_rights = substitute.clean_castling_rights()
        self.assertEqual(read_shapes(sketch(substitute)), substitute.piece_map())
        self.assertTrue(substitute.is_valid())
        for _ in range(4):
            self.assertIsNone(sync._consume_frame(sketch(substitute), board, cropped=True))
        self.assertEqual(sync.tracker.reference, board.piece_map())
        self.assertIsNone(sync._consume_frame(sketch(board), board, cropped=True))
        self.assertIsNone(sync.pending_position)

    def test_takeback_and_flip_preserve_exact_history_and_castling(self):
        board = chess.Board(DIAGRAM)
        board.push_san("O-O")
        saved = board.copy()
        board.push_san("O-O-O")
        sync = self.lock(board)
        for _ in range(2):
            self.assertIsNone(sync._consume_frame(sketch(board, flipped=True), board, cropped=True))
        self.assertTrue(sync.flipped)
        for _ in range(2):
            result = sync._consume_frame(sketch(saved, flipped=True), board, cropped=True)
        self.assertEqual(result.position.fen(), saved.fen())
        self.assertEqual(result.position.move_stack, saved.move_stack)

    def test_slow_capture_cannot_revive_after_stop_or_turn_change(self):
        entered, release = Event(), Event()
        board = chess.Board(DIAGRAM)
        image = sketch(board)
        threads = []

        def grab():
            entered.set()
            release.wait(5)
            return image

        sync = ScreenSync(grab=grab, exclude_rect=lambda: threads.append(get_ident()))
        self.addCleanup(sync.close)
        self.addCleanup(release.set)
        sync.begin(unknown_turn=True)
        sync.poll(board)
        self.assertTrue(entered.wait(2))
        sync.resolve_turn()
        release.set()
        sync.future.result(timeout=5)
        self.assertIsNone(sync.poll(board))
        self.assertIsNone(sync.pending_position)
        self.assertFalse(sync.turn_pending)
        self.assertEqual(threads, [get_ident()])
        sync.poll(board)
        future = sync.future
        sync.stop()
        if not future.cancelled():
            future.result(timeout=5)
        self.assertFalse(sync.active)
        self.assertIsNone(sync.tracker)

    def test_bad_second_move_preserves_analysis_and_history(self):
        with patch("chess_analyzer.session.AnalysisWorker") as worker:
            worker.return_value.events = SimpleQueue()
            worker.return_value.forecast.lookup.return_value = None
            session = AnalysisSession(Path("."), phone_only=True)
            self.addCleanup(session.close)
            session._position_changed()
            previous = (session.revision, session.analysis_revision, session.board.fen(),
                        session.analysis_status, session.worker.submit.call_count)
            bad = tuple(map(chess.Move.from_uci, ("e2e4", "e2e3")))
            self.assertFalse(session._apply_screen_update(None, bad, pending_turn=False))
            self.assertEqual(previous, (session.revision, session.analysis_revision, session.board.fen(),
                                       session.analysis_status, session.worker.submit.call_count))
            self.assertFalse(session.recorded_moves)
            self.assertFalse(session._apply_screen_update(chess.Board(None), (), pending_turn=True))
            self.assertFalse(session.screen_turn_pending)

    def test_move_arrows_across_empty_squares_never_break_visual_tracking(self):
        from math import atan2, cos, sin

        def draw_arrow(img, src_sq, dst_sq, *, flipped, width=3, color="#1a1a1a"):
            out = img.copy()
            draw = ImageDraw.Draw(out)
            tile = out.width / 8.0

            def sq_center(sq):
                f, r = chess.square_file(sq), chess.square_rank(sq)
                c, row = (7 - f, r) if flipped else (f, 7 - r)
                return (c + 0.5) * tile, (row + 0.5) * tile

            x1, y1 = sq_center(src_sq)
            x2, y2 = sq_center(dst_sq)
            ang = atan2(y2 - y1, x2 - x1)
            tx, ty = x2 - cos(ang) * tile * 0.46, y2 - sin(ang) * tile * 0.46
            draw.line((x1, y1, tx, ty), fill=color, width=width)
            head = tile * 0.14
            p1 = (tx - cos(ang - 0.5) * head, ty - sin(ang - 0.5) * head)
            p2 = (tx - cos(ang + 0.5) * head, ty - sin(ang + 0.5) * head)
            draw.polygon([(tx, ty), p1, p2], fill=color)
            return out

        board = chess.Board("3rk2r/3b4/8/8/8/8/8/R2BK2R w KQ - 0 1")
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        sync.region = (0, 0, 576, 576)
        sync.tracker = BoardTracker()
        self.assertTrue(sync.tracker.calibrate(sketch(board, flipped=True), board))
        sync.mode = "watching"

        # Multi-square diagonal move with thin black arrow (like Screenshots 4094/4095) and thick colored arrow
        for san, width, color in (("Bb3", 3, "#1a1a1a"), ("Ba4", 8, "#2a8a44")):
            target = board.copy()
            move = target.push_san(san)
            frame = draw_arrow(sketch(target, flipped=True), move.from_square, move.to_square,
                               flipped=True, width=width, color=color)
            expected = {63 - sq: p for sq, p in target.piece_map().items()}
            self.assertEqual(read_shapes(frame), expected, f"Arrow broke read_shapes on {san}")
            self.assertIsNone(sync._consume_frame(frame, board, cropped=True))
            update = sync._consume_frame(frame, board, cropped=True)
            self.assertIsNotNone(update, f"Arrow broke tracking on {san}: {sync.message}")
            self.assertEqual(update.moves, (move,))
            board.push(move)

    def test_static_real_board_skips_redundant_shape_recognition_and_deepcopy_is_lightweight(self):
        from copy import deepcopy
        from chess_analyzer.screen_sync import IDLE_SCAN_INTERVAL

        board = chess.Board(DIAGRAM)
        frame1 = sketch(board)
        frame2 = frame1.copy()
        frame2.putpixel((5, 5), (0, 0, 0))
        tracker = BoardTracker()
        calls = []
        orig = read_shapes

        def spy(img, **kw):
            calls.append(1)
            return orig(img, **kw)

        with patch("chess_analyzer.screen_sync.read_shapes", side_effect=spy):
            self.assertTrue(tracker.calibrate(frame1, board))
            self.assertEqual(len(calls), 1)
            self.assertEqual(tracker.labels(frame2), tracker.labels(frame1))
            self.assertEqual(len(calls), 1)
            after = board.copy()
            after.push_san("O-O")
            self.assertIsNotNone(tracker.labels(sketch(after)))
            self.assertEqual(len(calls), 2)

        cloned = deepcopy(tracker)
        self.assertIs(cloned._ref_vectors, tracker._ref_vectors)
        self.assertGreater(IDLE_SCAN_INTERVAL, 0.12)

