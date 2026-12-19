"""Identity tracking, conservative visual ties and replay before a single update."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import chess
import numpy as np
from PIL import Image

from chess_analyzer.screen_history import PieceHistory, advance, initial_branches, oriented, branch_roots
from chess_analyzer.screen_shapes import LABELS, _close_choices
from chess_analyzer.screen_sync import ScreenSync


def evidence(board, square=None, options=""):
    result = {sq: (piece,) for sq, piece in board.piece_map().items()}
    if square is not None:
        result[square] = tuple(map(chess.Piece.from_symbol, options))
    return result


class HistoryTests(TestCase):
    def test_same_piece_after_capture_en_passant_and_takeback(self):
        board = chess.Board()
        for san in ("e4", "a6", "e5", "d5", "exd6", "cxd6"):
            board.push_san(san)
        history = PieceHistory.from_board(board)
        self.assertEqual(history.at(chess.D6).origin, chess.C7)
        lost = {t.origin: t for t in history.tracks if t.captured_at is not None}
        self.assertEqual(lost[chess.D7].captured_at, 5)
        self.assertEqual(lost[chess.E2].path, (chess.E2, chess.E4, chess.E5, chess.D6))
        self.assertEqual(lost[chess.E2].captured_at, 6)
        board.pop()
        self.assertEqual(PieceHistory.from_board(board).at(chess.D6).origin, chess.E2)
        self.assertIs(deepcopy(history), history)

    def test_castling_swaps_and_stationary_pieces(self):
        for rank, rights, king, rook in (("5KR1", "G", chess.F1, chess.G1),
                                        ("6KR", "H", chess.G1, chess.H1),
                                        ("4KR2", "F", chess.E1, chess.F1)):
            b = chess.Board(f"4k3/p7/8/8/8/8/8/{rank} w {rights} - 0 1", chess960=True)
            b.push_san("O-O")
            history = PieceHistory.from_board(b)
            self.assertEqual(history.at(chess.G1).origin, king)
            self.assertEqual(history.at(chess.F1).origin, rook)
            self.assertTrue(history.fits(evidence(b)))

    def test_blocker_pin_and_unreadable_square_cannot_be_explained_away(self):
        for fen, src, dest in (("7k/8/8/8/P7/8/R7/6K1 w - - 0 1", chess.A2, chess.A6),
                               ("4r2k/8/8/8/8/8/4R3/4K3 w - - 0 1", chess.E2, chess.A2)):
            b = chess.Board(fen)
            start = tuple(branch_roots(b, PieceHistory.from_board(b), False, False))
            proposed = evidence(b)
            del proposed[src]
            proposed[dest] = tuple(map(chess.Piece.from_symbol, "RB"))
            self.assertFalse(advance(start, proposed))
            proposed[dest] = ()
            self.assertFalse(advance(start, proposed))

    def test_close_shape_filters_color_king_outliers_and_too_many_ties(self):
        def read(pair, count=1, score=.31):
            costs = np.ones((count, 12))
            for symbol in pair:
                costs[:, LABELS.index(chess.Piece.from_symbol(symbol))] = score
            return _close_choices(range(count), costs, costs.min(axis=1), np.ones(count, dtype=bool))
        self.assertEqual(set(read("RB")[0]), set(map(chess.Piece.from_symbol, "RB")))
        for pair in ("Rb", "KQ", "BQRN"):
            self.assertIsNone(read(pair))
        self.assertIsNone(read("BR", count=3))
        self.assertIsNone(read("BR", score=.57))

    def test_branch_budget_never_picks_first_guess(self):
        diagram = evidence(chess.Board())
        for sq in (chess.A1, chess.C1, chess.H1):
            diagram[sq] = tuple(map(chess.Piece.from_symbol, "RBQ"))
        self.assertFalse(initial_branches(diagram))


class TemporalScreenTests(TestCase):
    def setUp(self):
        self.sync = ScreenSync()
        self.sync.begin()
        self.addCleanup(self.sync.close)
        self.board = chess.Board()
        self.readings = {}

        def classify(image, *, hint=None):
            data = self.readings[image.getpixel((0, 0))[0]]
            if hint is not None:
                hint.alternatives = None
                hint.runner_up = getattr(self, "runner", None)
            if data and all(len(options) == 1 for options in data.values()):
                return {s: values[0] for s, values in data.items()}
            if hint is not None:
                hint.alternatives = data
            return {}

        self.enterContext(patch("chess_analyzer.screen_sync.read_shapes", side_effect=classify))
        self.enterContext(patch("chess_analyzer.screen_sync.find_boards", return_value=[(0, 0, 320, 320)]))
        self.enterContext(patch("chess_analyzer.screen_sync._find_region", side_effect=lambda _, box: box))

    def frame(self, readings):
        key = len(self.readings) + 1
        self.readings[key] = readings
        return Image.new("RGB", (320, 320), (key, 0, 0))

    def twice(self, readings):
        image = self.frame(readings)
        self.assertIsNone(self.sync._consume_frame(image, self.board))
        return self.sync._consume_frame(image.copy(), self.board)

    def test_unresolved_rook_queen_then_diagonal_replays_whole_line(self):
        target = chess.Board("7k/6p1/8/8/8/8/QP5P/6K1 w - - 0 1")
        self.assertIsNone(self.twice(evidence(target, chess.A2, "RQ")))
        self.assertEqual(len(self.sync.tracker.waiting), 4)
        target.push_uci("a2a4")
        self.assertIsNone(self.twice(evidence(target, chess.A4, "QR")))
        self.assertEqual(len(self.sync.tracker.waiting), 2)
        for _ in range(3):
            self.assertIsNone(self.twice(evidence(target, chess.A4, "RQ")))
        self.assertIn("وزیر", self.sync.message)
        target.push_uci("g7g6")
        self.assertIsNone(self.twice(evidence(target, chess.A4, "RQ")))
        target.push_uci("a4c6")
        result = self.twice(evidence(target, chess.C6, "QR"))
        self.assertEqual(result.position.move_stack, target.move_stack)
        self.assertEqual(result.position.fen(), target.fen())
        self.assertEqual(self.sync.tracker.history.at(chess.C6).path, (chess.A2, chess.A4, chess.C6))
        self.assertFalse(self.sync.tracker.waiting)
        self.assertEqual(self.board, chess.Board())

    def test_auto_import_rechecks_borderline_read_and_replays_earlier_moves(self):
        self.runner = (chess.A2, chess.Piece.from_symbol("Q"))
        start = chess.Board("7k/6p1/8/8/8/8/RP5P/6K1 w - - 0 1")
        self.board = self.twice(evidence(start)).position
        self.assertIsNotNone(self.sync.tracker.review)
        self.runner = None
        for uci in ("a2a4", "g7g6"):
            target = self.board.copy()
            move = target.push_uci(uci)
            self.assertEqual(self.twice(evidence(target)).moves, (move,))
            self.board = target
        corrected = chess.Board("7k/6p1/8/8/8/8/QP5P/6K1 w - - 0 1")
        for uci in ("a2a4", "g7g6", "a4c6"):
            corrected.push_uci(uci)
        update = self.twice(evidence(corrected))
        self.assertEqual(update.position.fen(), corrected.fen())
        self.assertEqual(update.position.move_stack, corrected.move_stack)
        self.assertEqual(self.sync.tracker.history.at(chess.C6).origin, chess.A2)
        self.assertEqual(self.sync.last_san, "Qc6")
        self.assertIn("اصلاح", self.sync.message)
        self.assertEqual(self.board.piece_at(chess.A4).symbol(), "R")

    def test_manual_position_never_uses_retrospective_replacement(self):
        self.board = chess.Board("7k/6p1/8/8/8/8/RP5P/6K1 w - - 0 1")
        self.runner = (chess.A2, chess.Piece.from_symbol("Q"))
        self.assertIsNone(self.twice(evidence(self.board)))
        self.assertIsNone(self.sync.tracker.review)
        target = chess.Board("7k/6p1/8/8/8/8/QP5P/6K1 w - - 0 1")
        target.push_uci("a2c4")
        self.assertIsNone(self.twice(evidence(target)))
        self.assertEqual(self.sync.tracker.history.at(chess.A2).piece.symbol(), "R")

    def test_stationary_piece_cannot_trigger_retrospective_replacement(self):
        self.runner = (chess.A2, chess.Piece.from_symbol("Q"))
        start = chess.Board("7k/6p1/8/8/8/8/RP5P/6K1 w - - 0 1")
        self.board = self.twice(evidence(start)).position
        self.assertIsNotNone(self.sync.tracker.review)
        self.runner = None
        target = chess.Board("7k/6p1/8/8/8/8/QP5P/6K1 w - - 0 1")
        self.assertIsNone(self.twice(evidence(target)))
        self.assertEqual(self.sync.tracker.history.at(chess.A2).piece.symbol(), "R")

    def test_flipped_rook_or_bishop_resolved_by_motion(self):
        target = chess.Board("7k/6p1/8/8/8/8/BP5P/6K1 w - - 0 1")
        self.assertIsNone(self.twice(oriented(evidence(target, chess.A2, "RB"), True)))
        self.assertTrue(self.sync.flipped)
        target.push_uci("a2c4")
        update = self.twice(oriented(evidence(target, chess.C4, "RB"), True))
        self.assertEqual(update.position, target)
        self.assertEqual(self.sync.tracker.history.at(chess.C4).original.symbol(), "B")

    def test_known_track_resolves_weak_destination_but_not_substitution(self):
        self.board = chess.Board("7k/6p1/8/8/8/8/RP5P/6K1 w - - 0 1")
        self.assertIsNone(self.twice(evidence(self.board)))
        tracker = self.sync.tracker
        original = tracker.history
        target = self.board.copy()
        move = target.push_san("Ra4")
        self.assertIsNone(self.twice(evidence(target, chess.A4, "BQ")))
        self.assertIs(tracker.history, original)
        result = self.twice(evidence(target, chess.A4, "RB"))
        self.assertEqual(result.moves, (move,))
        self.assertEqual(tracker.history.at(chess.A4).origin, chess.A2)
        self.assertIsNone(original.at(chess.A4))

    def test_ambiguous_promotion_preserves_pawn_identity_and_missed_reply(self):
        self.board = chess.Board("7k/P7/8/8/8/8/8/6K1 w - - 0 1")
        self.assertIsNone(self.twice(evidence(self.board)))
        target = self.board.copy()
        target.push_uci("a7a8q")
        self.assertIsNone(self.twice(evidence(target, chess.A8, "QR")))
        self.assertEqual(len(self.sync.tracker.waiting), 2)
        target.push_uci("h8h7")
        target.push_uci("a8d5")
        update = self.twice(evidence(target, chess.D5, "QR"))
        self.assertIsNone(update.position)
        self.assertEqual(update.moves, tuple(target.move_stack))
        track = self.sync.tracker.history.at(chess.D5)
        self.assertEqual((track.original.symbol(), track.piece.symbol()), ("P", "Q"))
        self.assertEqual(track.origin, chess.A7)

    def test_crop_noise_breaks_confirmation_and_stop_clears_all_hypotheses(self):
        target = chess.Board("7k/6p1/8/8/8/8/RP5P/6K1 w - - 0 1")
        self.assertIsNone(self.twice(evidence(target, chess.A2, "RB")))
        target.push_san("Ra4")
        image = self.frame(evidence(target, chess.A4, "RB"))
        for item in (image, self.frame(None), image):
            self.assertIsNone(self.sync._consume_frame(item, self.board))
        self.sync.stop()
        self.assertIsNone(self.sync.tracker)
        self.assertIsNone(self.sync.pending_position)

    def test_locked_game_preserves_full_rights_and_takeback(self):
        self.board = chess.Board()
        self.board.push_san("e4")
        self.assertIsNone(self.twice(evidence(self.board, chess.A1, "RB")))
        self.assertEqual(self.sync.tracker.history.plies, 1)
        after = self.board.copy()
        move = after.push_san("e5")
        self.assertEqual(self.twice(evidence(after)).moves, (move,))
        self.board = after
        old = after.copy()
        old.pop()
        update = self.twice(evidence(old))
        self.assertEqual(update.position.shredder_fen(en_passant="fen"), old.shredder_fen(en_passant="fen"))
        self.assertEqual(self.sync.tracker.history.plies, 1)

    def test_review_replay_cleans_stale_castling_rights_on_corner_correction(self):
        # Corner h1 misread as Rook with castling rights; diagonal move corrects it to Bishop cleanly.
        self.runner = (chess.H1, chess.Piece.from_symbol("B"))
        start = chess.Board("4k3/p7/8/8/8/8/P7/4K2R w K - 0 1")
        self.board = self.twice(evidence(start)).position
        self.assertIsNotNone(self.sync.tracker.review)
        self.runner = None
        corrected = chess.Board("4k3/p7/8/8/8/8/P7/4K2B w - - 0 1")
        corrected.push_uci("h1f3")
        update = self.twice(evidence(corrected))
        self.assertIsNotNone(update)
        self.assertEqual(update.position.piece_at(chess.F3), chess.Piece.from_symbol("B"))
        self.assertEqual(update.position.castling_rights, 0)
        self.assertIn("اصلاح", self.sync.message)

