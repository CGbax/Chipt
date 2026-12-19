"""Screen input must confirm stable, legal moves before changing the board."""

from pathlib import Path
from queue import SimpleQueue
from unittest import TestCase
from unittest.mock import Mock, patch

import chess
from PIL import Image, ImageDraw

from chess_analyzer.phone import PhoneBridge
from chess_analyzer.screen_sync import BoardTracker, ScreenSync, ScreenUpdate, _find_region
from chess_analyzer.session import AnalysisSession


def image(board, *, flipped=False, highlight=(), badge=None):
    frame = Image.new("RGB", (480, 480))
    draw = ImageDraw.Draw(frame)
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        column, row = (7 - file, rank) if flipped else (file, 7 - rank)
        x, y = 60 * column, 60 * row
        shade = ((225, 195, 160), (139, 94, 65))[(column + row) % 2]
        if square in highlight:
            shade = ((203, 202, 107), (123, 130, 62))[(column + row) % 2]
        draw.rectangle((x, y, x + 59, y + 59), fill=shade)
        piece = board.piece_at(square)
        if piece is None:
            continue
        ink = (250, 250, 245) if piece.color else (30, 30, 33)
        draw.rectangle((x + 20, y + 35, x + 40, y + 47), fill=ink)
        heights = {
            chess.PAWN: [9, 13, 16, 13, 9], chess.KNIGHT: [22, 24, 23, 16, 4],
            chess.BISHOP: [5, 15, 25, 16, 5], chess.ROOK: [24, 11, 24, 11, 24],
            chess.QUEEN: [23, 16, 28, 16, 23], chess.KING: [9, 9, 28, 9, 9],
        }
        for column, height in enumerate(heights[piece.piece_type]):
            draw.rectangle((x + 14 + column * 7, y + 38 - height, x + 20 + column * 7, y + 38), fill=ink)
        if square == badge:
            draw.ellipse((x + 41, y + 2, x + 58, y + 19), fill="#293566", outline="white")
    return frame


class BoardTrackerTests(TestCase):
    def assert_detected(self, board, san, *, flipped=False):
        tracker = BoardTracker(flipped=flipped)
        self.assertTrue(tracker.calibrate(image(board, flipped=flipped), board))
        after = board.copy()
        move = after.push_san(san)
        frame = image(after, flipped=flipped, highlight=(move.from_square, move.to_square))
        self.assertEqual(tracker.observe(frame, board), (None, True))
        self.assertEqual(tracker.observe(frame, board), (move, True))
        self.assertEqual(tracker.observe(frame, after), (None, True))

    def test_white_and_black_moves_with_highlights_on_a_flipped_board(self):
        board = chess.Board()
        tracker = BoardTracker(flipped=True)
        self.assertTrue(tracker.calibrate(image(board, flipped=True), board))
        for san in ("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6"):
            move = board.parse_san(san)
            after = board.copy()
            after.push(move)
            frame = image(after, flipped=True, highlight=(move.from_square, move.to_square), badge=move.to_square)
            self.assertEqual(tracker.observe(frame, board), (None, True))
            self.assertEqual(tracker.observe(frame, board), (move, True))
            board.push(move)

    def test_castling_en_passant_and_promotion(self):
        cases = (
            ("r3k2r/pppp1ppp/2n5/4p3/4P3/2N5/PPPP1PPP/R3K2R w KQkq - 0 5", "O-O"),
            ("rnbqkb1r/ppp1p1pp/7n/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 4", "exd6"),
            ("1n6/P3k3/8/8/8/8/4K3/RNBQ1B2 w - - 0 1", "a8=N"),
        )
        for fen, san in cases:
            with self.subTest(san=san):
                self.assert_detected(chess.Board(fen), san)

    def test_bad_calibration_and_multiple_moves_are_never_committed(self):
        board = chess.Board()
        wrong = board.copy()
        wrong.push_san("e4")
        tracker = BoardTracker()
        self.assertFalse(tracker.calibrate(image(wrong), board))
        self.assertTrue(tracker.calibrate(image(board), board))
        wrong.push_san("e5")
        for _ in range(3):
            self.assertEqual(tracker.observe(image(wrong), board), (None, False))
        self.assertEqual(tracker.observe(image(board, highlight=(chess.B1, chess.E4)), board), (None, True))

    def test_move_dots_on_other_squares_do_not_block_a_legal_move(self):
        board = chess.Board()
        tracker = BoardTracker()
        self.assertTrue(tracker.calibrate(image(board), board))
        after = board.copy()
        move = after.push_san("e4")
        frame = image(after, highlight=(move.from_square, move.to_square))
        draw = ImageDraw.Draw(frame)
        for square in (chess.C3, chess.D3, chess.F3, chess.G3):
            x = chess.square_file(square) * 60 + 30
            y = (7 - chess.square_rank(square)) * 60 + 30
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill="#666655")
        self.assertEqual(tracker.observe(frame, board), (None, True))
        self.assertEqual(tracker.observe(frame, board), (move, True))

    def test_promotion_waits_when_the_piece_set_is_incomplete(self):
        board = chess.Board("1n6/P3k3/8/8/8/8/4K3/1NBQ1B2 w - - 0 1")
        tracker = BoardTracker()
        self.assertTrue(tracker.calibrate(image(board), board))
        after = board.copy()
        after.push_san("a8=R")
        self.assertEqual(tracker.observe(image(after), board), (None, False))
        self.assertEqual(tracker.observe(image(after), board), (None, False))

    def test_crop_snaps_to_edges_after_a_rough_drag(self):
        board = chess.Board()
        frame = Image.new("RGB", (630, 600), "#171717")
        frame.paste(image(board), (72, 58))
        tracker = BoardTracker()
        rough = (59, 49, 561, 550)
        region = _find_region(frame, rough)
        self.assertIsNotNone(region)
        self.assertTrue(tracker.calibrate(frame.crop(region), board))
        self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(region, (72, 58, 552, 538))))
        move = board.parse_san("e4")
        after = board.copy()
        after.push(move)
        frame.paste(image(after), (72, 58))
        self.assertEqual(tracker.observe(frame.crop(region), board), (None, True))
        self.assertEqual(tracker.observe(frame.crop(region), board), (move, True))

    def test_grid_is_found_when_both_drag_corners_are_shifted(self):
        board = chess.Board()
        board.push_san("e4")
        board.push_san("e5")
        frame = Image.new("RGB", (650, 615), "#212121")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((56, 70, 72, 549), fill="#edece0")
        frame.paste(image(board, highlight=(chess.E7, chess.E5)), (75, 70))
        tracker = BoardTracker()
        region = _find_region(frame, (112, 103, 592, 583))
        self.assertIsNotNone(region)
        self.assertTrue(tracker.calibrate(frame.crop(region), board))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(region, (75, 70, 555, 550))), 2)

    def test_calibration_corrects_reversed_orientation_when_colors_are_clear(self):
        board = chess.Board()
        tracker = BoardTracker()
        self.assertTrue(tracker.calibrate(image(board, flipped=True), board))
        self.assertTrue(tracker.flipped)
        after = board.copy()
        move = after.push_san("e4")
        frame = image(after, flipped=True, highlight=(move.from_square, move.to_square))
        self.assertEqual(tracker.observe(frame, board), (None, True))
        self.assertEqual(tracker.observe(frame, board), (move, True))


class AutomaticScreenTests(TestCase):
    @staticmethod
    def desktop(board, *, origin=(133, 87), flipped=False):
        screen = Image.new("RGB", (1150, 795), "#29252a")
        screen.paste(image(board, flipped=flipped), origin)
        return screen

    def test_unknown_shuffled_theme_never_learns_a_false_standard_position(self):
        sync = ScreenSync()
        self.addCleanup(sync.close)
        for index in (0, 3, 121, 519, 959):
            start = chess.Board.from_chess960_pos(index)
            frame = image(start)
            self.assertIsNone(sync._read_position(frame, chess.Board(), ()), index)
            flipped, seeded, pending = sync._read_position(frame, start, ())
            self.assertIs(seeded, start)
            self.assertFalse(flipped or pending)

    def test_scans_and_tracks_both_colors_after_the_board_moves(self):
        starting = chess.Board()
        screen = self.desktop(starting, flipped=True)
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        self.assertIsNone(sync._consume_frame(screen, starting))
        self.assertIsNone(sync._consume_frame(screen, starting))
        self.assertEqual(sync.mode, "watching")
        self.assertTrue(sync.flipped)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(sync.region, (133, 87, 613, 567))), 2)

        after = starting.copy()
        move = after.push_san("e4")
        moved = self.desktop(after, origin=(550, 213), flipped=True)
        for _ in range(3):
            self.assertIsNone(sync._consume_frame(moved, starting))
        self.assertEqual(sync._consume_frame(moved, starting).moves, (move,))
        self.assertIn("e4", sync.message)

    def test_recovers_two_missed_plies_only_when_the_line_is_unique(self):
        before = chess.Board()
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        for _ in range(2):
            sync._consume_frame(self.desktop(before), before)
        after = before.copy()
        moves = tuple(after.push_san(san) for san in ("e4", "e5"))
        frame = self.desktop(after)
        self.assertIsNone(sync._consume_frame(frame, before))
        self.assertEqual(sync._consume_frame(frame, before).moves, moves)

    def test_waits_when_two_comparable_boards_are_visible(self):
        position = chess.Board()
        frame = self.desktop(position)
        frame.paste(image(position), (649, 212))
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        self.assertIsNone(sync._consume_frame(frame, position))
        self.assertEqual(sync.mode, "searching")
        self.assertIn("چند صفحه", sync.message)

    def test_unknown_turn_is_resolved_by_the_first_legal_move(self):
        initial = chess.Board()
        for san in ("e4", "e5", "Nf3"):
            initial.push_san(san)
        pictured = self.desktop(initial)
        # Feed the same visual classifier result as a supported piece set.
        with patch("chess_analyzer.screen_sync.known_pieces", return_value=initial.piece_map()):
            sync = ScreenSync()
            self.addCleanup(sync.close)
            sync.begin()
            self.assertIsNone(sync._consume_frame(pictured, chess.Board()))
            update = sync._consume_frame(pictured, chess.Board())
        self.assertTrue(update.pending_turn)
        self.assertEqual(update.position.board_fen(), initial.board_fen())
        self.assertTrue(update.position.turn)
        after = initial.copy()
        move = after.push_san("Nc6")
        frame = self.desktop(after)
        self.assertIsNone(sync._consume_frame(frame, update.position))
        result = sync._consume_frame(frame, update.position)
        self.assertEqual(result.moves, (move,))
        self.assertFalse(result.position.turn)
        self.assertFalse(result.pending_turn)


class PhoneScreenTests(TestCase):
    def test_imported_diagram_waits_for_side_before_sending_analysis(self):
        screen = Mock(mode="watching", active=True, message="", flipped=False)
        with patch("chess_analyzer.session.AnalysisWorker") as worker:
            worker.return_value.events = SimpleQueue()
            session = AnalysisSession(Path("."), phone_only=True, screen_sync=screen)
            session.phone_bridge = PhoneBridge()
            try:
                board = chess.Board()
                board.push_san("e4")
                board = board.copy(stack=False)
                board.ep_square = None
                board.castling_rights = 0
                board.turn = chess.WHITE
                session._apply_screen_update(board, (), pending_turn=True)
                self.assertTrue(session.phone_bridge.snapshot()["screen_sync"]["pending_turn"])
                self.assertEqual(session.phone_bridge.snapshot()["legal_moves"], [])
                worker.return_value.submit.assert_not_called()
                status, _ = session._apply_phone_action({"action": "screen_turn", "side": "black",
                                                         "revision": session.revision})
                self.assertEqual(status, 200)
                screen.resolve_turn.assert_called_once()
                self.assertEqual(session.phone_bridge.snapshot()["turn"], "black")
                worker.return_value.submit.assert_called_once()
            finally:
                session.close()

    def test_phone_source_and_start_stop_across_revisions(self):
        screen = Mock(mode="idle", active=False, message="", flipped=True)
        screen.poll.return_value = None
        with patch("chess_analyzer.session.AnalysisWorker") as worker:
            worker.return_value.events = SimpleQueue()
            session = AnalysisSession(Path("."), phone_only=True, screen_sync=screen)
            session.phone_bridge = PhoneBridge()
            try:
                session._position_changed()
                old_rev = session.revision
                status, _ = session._apply_phone_action({"action": "screen_start", "revision": old_rev})
                self.assertEqual(status, 200)
                screen.begin.assert_called_once_with(unknown_turn=False)
                self.assertIs(session.phone_bridge.snapshot()["screen_sync"]["flipped"], True)
                screen.active = True
                screen.poll.return_value = ScreenUpdate(moves=(chess.Move.from_uci("e2e4"),))
                session.poll()
                self.assertEqual(session.board.peek().uci(), "e2e4")
                self.assertIn("خواندن صفحهٔ کامپیوتر", session.phone_bridge.snapshot()["last_move"]["input_label"])
                screen.stop.assert_not_called()
                status, _ = session._apply_phone_action({"action": "screen_stop", "revision": old_rev})
                self.assertEqual(status, 200)
                screen.stop.assert_called_once()
            finally:
                session.close()


class ThemeAndOnDemandScreenTests(TestCase):
    @staticmethod
    def styled_board(board, *, flipped=False, light=(60, 63, 68), dark=(44, 47, 52),
                     white_ink=(200, 204, 210), black_ink=(18, 20, 24), outline_only=False):
        frame = Image.new("RGB", (480, 480))
        draw = ImageDraw.Draw(frame)
        heights = {
            chess.PAWN: [9, 13, 16, 13, 9], chess.KNIGHT: [22, 24, 23, 16, 4],
            chess.BISHOP: [5, 15, 25, 16, 5], chess.ROOK: [24, 11, 24, 11, 24],
            chess.QUEEN: [23, 16, 28, 16, 23], chess.KING: [9, 9, 28, 9, 9],
        }
        for square in chess.SQUARES:
            file, rank = chess.square_file(square), chess.square_rank(square)
            column, row = (7 - file, rank) if flipped else (file, 7 - rank)
            x, y = 60 * column, 60 * row
            shade = (light, dark)[(column + row) % 2]
            draw.rectangle((x, y, x + 59, y + 59), fill=shade)
            piece = board.piece_at(square)
            if piece is None:
                continue
            ink = white_ink if piece.color else black_ink
            if outline_only:
                border = (25, 25, 25) if piece.color else (235, 235, 235)
                draw.rectangle((x + 14, y + 14, x + 45, y + 46), fill=ink, outline=border, width=3)
            else:
                draw.rectangle((x + 20, y + 35, x + 40, y + 47), fill=ink)
                for col_i, height in enumerate(heights[piece.piece_type]):
                    draw.rectangle((x + 14 + col_i * 7, y + 38 - height, x + 20 + col_i * 7, y + 38), fill=ink)
        return frame

    def test_idle_until_begin_and_stops_grabbing_on_stop(self):
        grab = Mock(return_value=Image.new("RGB", (800, 600), "#101010"))
        sync = ScreenSync(grab=grab, clock=lambda: 10.0)
        self.addCleanup(sync.close)
        self.assertFalse(sync.active)
        self.assertIsNone(sync.poll(chess.Board()))
        grab.assert_not_called()
        sync.begin()
        self.assertTrue(sync.active)
        sync.stop()
        self.assertFalse(sync.active)
        self.assertIsNone(sync.poll(chess.Board()))
        grab.assert_not_called()

    def test_dark_low_contrast_theme_detects_both_orientations_and_tracks_moves(self):
        starting = chess.Board()
        for flipped in (False, True):
            with self.subTest(flipped=flipped):
                desktop = Image.new("RGB", (1150, 795), "#15171a")
                desktop.paste(self.styled_board(starting, flipped=flipped), (140, 90))
                sync = ScreenSync()
                self.addCleanup(sync.close)
                sync.begin()
                self.assertIsNone(sync._consume_frame(desktop, starting))
                self.assertIsNone(sync._consume_frame(desktop, starting))
                self.assertEqual(sync.mode, "watching")
                self.assertEqual(sync.flipped, flipped)
                after = starting.copy()
                move = after.push_san("d4")
                next_screen = Image.new("RGB", (1150, 795), "#15171a")
                next_screen.paste(self.styled_board(after, flipped=flipped), (140, 90))
                self.assertIsNone(sync._consume_frame(next_screen, starting))
                update = sync._consume_frame(next_screen, starting)
                self.assertIsNotNone(update)
                self.assertEqual(update.moves, (move,))

    def test_hollow_white_on_white_pieces_preserve_true_brightness_and_orientation(self):
        starting = chess.Board()
        frame = self.styled_board(
            starting, flipped=True,
            light=(248, 248, 248), dark=(228, 228, 232),
            white_ink=(252, 252, 252), black_ink=(22, 22, 26),
            outline_only=True,
        )
        tracker = BoardTracker(flipped=False)
        self.assertTrue(tracker.calibrate(frame, starting))
        self.assertTrue(tracker.flipped)

    def test_excludes_own_application_window_when_two_boards_are_visible(self):
        starting = chess.Board()
        desktop = Image.new("RGB", (1200, 800), "#181818")
        desktop.paste(image(starting, flipped=False), (60, 80))
        desktop.paste(image(starting, flipped=True), (640, 80))
        # Own window covers the left board (60..540); scanner must lock cleanly onto the right board (flipped=True).
        sync = ScreenSync(exclude_rect=lambda: (40, 40, 580, 620))
        self.addCleanup(sync.close)
        sync.begin()
        self.assertIsNone(sync._consume_frame(desktop, starting))
        self.assertIsNone(sync._consume_frame(desktop, starting))
        self.assertEqual(sync.mode, "watching")
        self.assertTrue(sync.flipped)
        self.assertGreaterEqual(sync.region[0], 630)

    @staticmethod
    def newspaper_hatched_board(board, *, flipped=False, highlight=(), phase_shift=False):
        """Render a Chess.com Newspaper-style B&W board with diagonal hatching & grid lines."""
        tile = 84
        size = tile * 8
        frame = Image.new("RGB", (size, size), (236, 236, 236))
        draw = ImageDraw.Draw(frame)
        heights = {
            chess.PAWN: [12, 18, 22, 18, 12], chess.KNIGHT: [30, 34, 32, 22, 6],
            chess.BISHOP: [8, 20, 34, 22, 8], chess.ROOK: [32, 16, 32, 16, 32],
            chess.QUEEN: [32, 22, 38, 22, 32], chess.KING: [12, 12, 38, 12, 12],
        }
        for square in chess.SQUARES:
            file, rank = chess.square_file(square), chess.square_rank(square)
            column, row = (7 - file, rank) if flipped else (file, 7 - rank)
            x, y = tile * column, tile * row
            is_dark = (column + row) % 2 == 1
            base = (225, 222, 160) if square in highlight else (238, 238, 238)
            draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill=base, outline=(75, 75, 75), width=1)
            if is_dark:
                stripe_color = (115, 112, 70) if square in highlight else (72, 72, 72)
                offset = ((column * 3 + row * 5) % 8) if phase_shift else 0
                for d in range(-tile + offset, tile * 2, 8):
                    p1 = (x + max(1, d), y + max(1, -d))
                    p2 = (x + min(tile - 2, d + tile - 2), y + min(tile - 2, tile - 2 - d))
                    if p1[0] <= p2[0] and p1[1] <= p2[1]:
                        draw.line((p1, p2), fill=stripe_color, width=2)
            piece = board.piece_at(square)
            if piece is None:
                continue
            fill = (248, 248, 248) if piece.color else (92, 92, 92)
            outline = (28, 28, 28)
            draw.rectangle((x + 22, y + 50, x + 62, y + 68), fill=fill, outline=outline, width=2)
            for idx_c, h in enumerate(heights[piece.piece_type]):
                cx = x + 17 + idx_c * 10
                draw.rectangle((cx, y + 54 - h, cx + 9, y + 54), fill=fill, outline=outline, width=2)
        return frame

    def test_newspaper_hatched_bw_theme_locks_instantly_and_tracks_moves_both_orientations(self):
        from time import monotonic
        starting = chess.Board()
        for flipped, phase_shift in ((False, False), (True, False), (False, True)):
            with self.subTest(flipped=flipped, phase_shift=phase_shift):
                desktop = Image.new("RGB", (1920, 1080), "#262522")
                draw = ImageDraw.Draw(desktop)
                # Eval bar immediately left of the board, just like Chess.com
                draw.rectangle((355, 190, 382, 862), fill="#f2f2f2")
                desktop.paste(self.newspaper_hatched_board(starting, flipped=flipped, phase_shift=phase_shift), (390, 190))
                sync = ScreenSync()
                self.addCleanup(sync.close)
                sync.begin()
                t0 = monotonic()
                self.assertIsNone(sync._consume_frame(desktop, starting))
                self.assertIsNone(sync._consume_frame(desktop, starting))
                elapsed = monotonic() - t0
                self.assertEqual(sync.mode, "watching", f"Failed to lock: {sync.message}")
                self.assertEqual(sync.flipped, flipped)
                self.assertLess(elapsed, 1.0, f"Too slow: {elapsed:.3f}s")
                self.assertLessEqual(max(abs(a - b) for a, b in zip(sync.region, (390, 190, 1062, 862))), 3)

                # Play two moves including moving pieces onto hatched dark squares with highlight
                cur = starting.copy()
                for san in ("e4", "d5", "Nf3"):
                    after = cur.copy()
                    move = after.push_san(san)
                    crop = self.newspaper_hatched_board(after, flipped=flipped, highlight=(move.from_square, move.to_square),
                                                        phase_shift=phase_shift)
                    self.assertIsNone(sync._consume_frame(crop, cur, cropped=True))
                    update = sync._consume_frame(crop, cur, cropped=True)
                    self.assertIsNotNone(update, f"Missed move {san} on hatched theme")
                    self.assertEqual(update.moves, (move,))
                    cur = after

    def test_real_poll_loop_locks_and_tracks_moves_without_crashing(self):
        from time import sleep
        starting = chess.Board()
        after = starting.copy()
        move = after.push_san("e4")
        f1 = Image.new("RGB", (1150, 795), "#181818")
        f1.paste(image(starting), (140, 90))
        f2 = Image.new("RGB", (1150, 795), "#181818")
        f2.paste(image(after, highlight=(move.from_square, move.to_square)), (140, 90))
        current = [f1]
        now = [0.0]

        sync = ScreenSync(grab=lambda: current[0], clock=lambda: now[0])
        self.addCleanup(sync.close)
        sync.begin()

        def step(board):
            now[0] += 1.0
            sync.poll(board)  # submit grab to worker thread
            for _ in range(100):
                res = sync.poll(board)
                if sync.future is None:
                    return res
                sleep(0.005)
            self.fail("ScreenSync poll future did not complete")

        self.assertIsNone(step(starting))
        self.assertIsNone(step(starting))
        self.assertEqual(sync.mode, "watching")
        current[0] = f2
        self.assertIsNone(step(starting))
        update = step(starting)
        self.assertIsNotNone(update)
        self.assertEqual(update.moves, (move,))

    def test_reacquire_after_missed_animation_keeps_turn_and_triggers_analysis(self):
        board = chess.Board()
        board.push_san("e4")
        after = board.copy()
        move = after.push_san("e5")
        desktop = Image.new("RGB", (1150, 795), "#181818")
        desktop.paste(image(after), (140, 90))
        with patch("chess_analyzer.screen_sync.known_pieces", return_value=after.piece_map()):
            sync = ScreenSync()
            self.addCleanup(sync.close)
            sync.begin()
            self.assertIsNone(sync._consume_frame(desktop, board))
            update = sync._consume_frame(desktop, board)
        self.assertIsNotNone(update)
        self.assertFalse(update.pending_turn)
        self.assertEqual(update.moves, (move,))
        self.assertIsNone(update.position)

    def test_rapid_back_to_back_blitz_moves_commit_prefix_smoothly(self):
        starting = chess.Board()
        b1 = starting.copy()
        m1 = b1.push_san("e4")
        b2 = b1.copy()
        m2 = b2.push_san("e5")
        b3 = b2.copy()
        m3 = b3.push_san("Nf3")

        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        d0 = Image.new("RGB", (1150, 795), "#181818")
        d0.paste(image(starting), (140, 90))
        self.assertIsNone(sync._consume_frame(d0, starting))
        self.assertIsNone(sync._consume_frame(d0, starting))
        self.assertEqual(sync.mode, "watching")

        # Frame 1: e4 played (pending)
        self.assertIsNone(sync._consume_frame(image(b1, highlight=(m1.from_square, m1.to_square)), starting, cropped=True))
        # Frame 2: Black immediately replies e5 before e4 had a second static frame -> e4 commits cleanly!
        u1 = sync._consume_frame(image(b2, highlight=(m2.from_square, m2.to_square)), starting, cropped=True)
        self.assertIsNotNone(u1)
        self.assertEqual(u1.moves, (m1,))
        # Frame 3: White immediately plays Nf3 -> e5 commits cleanly!
        u2 = sync._consume_frame(image(b3, highlight=(m3.from_square, m3.to_square)), b1, cropped=True)
        self.assertIsNotNone(u2)
        self.assertEqual(u2.moves, (m2,))
        # Frame 4: Static frame after Nf3 -> Nf3 commits cleanly!
        u3 = sync._consume_frame(image(b3, highlight=(m3.from_square, m3.to_square)), b2, cropped=True)
        self.assertIsNotNone(u3)
        self.assertEqual(u3.moves, (m3,))
        self.assertEqual(sync.mode, "watching")

    def test_atomic_multi_move_screen_update_submits_analysis_only_once(self):
        from pathlib import Path
        from unittest.mock import patch as mock_patch
        from chess_analyzer.session import AnalysisSession

        board = chess.Board()
        m1 = board.parse_san("e4")
        board.push(m1)
        m2 = board.parse_san("e5")
        with mock_patch("chess_analyzer.session.AnalysisWorker") as worker_cls:
            worker_cls.return_value.events = SimpleQueue()
            worker_cls.return_value.forecast.lookup.return_value = None
            session = AnalysisSession(Path("."), phone_only=True)
            try:
                session._position_changed()
                before = session.worker.submit.call_count
                session._apply_screen_update(None, (m1, m2), pending_turn=False)
                self.assertEqual(session.worker.submit.call_count, before + 1)
                self.assertEqual(len(session.board.move_stack), 2)
                self.assertFalse(session.screen_turn_pending)
            finally:
                session.close()

    def test_midgame_standard_scan_preserves_castling_and_tracks_castle_move(self):
        from chess_analyzer.screen_pieces import board_options

        mid = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"):
            mid.push_san(san)
        flipped, imported, pending = next(board_options(mid.piece_map(), force_960=False))
        self.assertFalse(flipped)
        self.assertTrue(pending)
        self.assertTrue(imported.has_kingside_castling_rights(chess.WHITE))
        self.assertTrue(imported.has_queenside_castling_rights(chess.WHITE))
        self.assertTrue(imported.has_kingside_castling_rights(chess.BLACK))
        self.assertTrue(imported.has_queenside_castling_rights(chess.BLACK))
        self.assertTrue(imported.is_legal(imported.parse_san("O-O")))

        # Early 1-ply scan (1. e4) recovers turn, history, and full castling rights automatically
        one_ply = chess.Board()
        one_ply.push_san("e4")
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        with patch("chess_analyzer.screen_sync.read_shapes", return_value=one_ply.piece_map()):
            _, recovered, is_pending = sync._read_position(None, chess.Board(), ())
        self.assertFalse(is_pending)
        self.assertEqual(recovered.castling_rights, chess.BB_CORNERS)
        self.assertEqual(recovered.move_stack, one_ply.move_stack)

    def test_desktop_board_supports_both_two_square_and_king_onto_rook_castling(self):
        from chess_analyzer.board import ChessBoard

        for board, king_sq, targets in (
            (chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"), chess.E1, (chess.G1, chess.H1, chess.C1, chess.A1)),
            (chess.Board("4k3/8/8/8/8/8/8/1K5R w H - 0 1", chess960=True), chess.B1, (chess.G1, chess.H1)),
        ):
            for dest in targets:
                with self.subTest(chess960=board.chess960, dest=chess.square_name(dest)):
                    played = []
                    view = ChessBoard.__new__(ChessBoard)
                    view._board = board.copy(stack=False)
                    view._on_move = played.append
                    view._clear_selection = lambda _e=None: None
                    view._redraw = lambda: None
                    view._choose_promotion = lambda _m: None
                    view._select(king_sq)
                    self.assertTrue(view._try_move(dest))
                    self.assertEqual(len(played), 1)
                    self.assertTrue(board.is_castling(played[0]))

    def test_worldchess_minimal_bw_and_subtle_contrast_board_detected_and_read(self):
        from tools.extend_screen_shapes import _draw_piece
        from chess_analyzer.screen_shapes import read_shapes

        board = chess.Board()
        tile = 80
        canvas = Image.new("RGB", (tile * 8, tile * 8), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for sq in chess.SQUARES:
            file, rank = chess.square_file(sq), chess.square_rank(sq)
            col, row = file, 7 - rank
            x, y = col * tile, row * tile
            # Subtle WorldChess-style light gray vs pure white B&W board
            bg = (232, 232, 232) if (col + row) % 2 == 1 else (255, 255, 255)
            draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill=bg, outline=(195, 195, 195), width=1)
            piece = board.piece_at(sq)
            if piece:
                icon = _draw_piece("worldchess_bw", piece, tile)
                canvas.paste(icon, (x, y), icon)
        desktop = Image.new("RGB", (1280, 800), (24, 24, 24))
        desktop.paste(canvas, (300, 80))
        sync = ScreenSync()
        self.addCleanup(sync.close)
        sync.begin()
        self.assertIsNone(sync._consume_frame(desktop, board))
        self.assertIsNone(sync._consume_frame(desktop, board))
        self.assertEqual(sync.mode, "watching", f"Failed on WorldChess B&W: {sync.message}")
        self.assertEqual(read_shapes(canvas), board.piece_map())

