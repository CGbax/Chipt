import unittest

import chess

from chess_analyzer.sacrifice_plans import sacrifice_plan


OPERA = "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2K2R2 w k - 0 16"
FINISH = "Qb8+ Nxb8 Rd8#"


def moves(board, notation):
    replay = board.copy()
    return tuple(replay.push_san(san) for san in notation.split())


class SacrificePlanTests(unittest.TestCase):
    def test_quiet_rook_preparation_and_immediate_queen_sacrifice_for_both_sides(self):
        board = chess.Board(OPERA)
        line = moves(board, "Rd1 h6 " + FINISH)
        mirror = tuple(chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square)) for m in line)
        for root, pv in ((board, line), (board.mirror(), mirror)):
            with self.subTest(color=root.turn):
                prepared = sacrifice_plan(root, pv)
                self.assertEqual((prepared.ply, prepared.piece, prepared.cost, prepared.plies), (2, chess.QUEEN, 900, 5))
                self.assertIn(root.san(pv[0]), prepared.reason)
                position = root.copy()
                for move in pv[:2]:
                    position.push(move)
                prior = position.fen(), list(position.move_stack)
                direct = sacrifice_plan(position, pv[2:])
                self.assertEqual((direct.ply, direct.offer, direct.acceptance), (0, prepared.offer, prepared.acceptance))
                self.assertIn(position.variation_san(pv[2:]).split()[-1], prepared.reason)
                self.assertEqual((position.fen(), position.move_stack), prior)

    def test_clearance_counts_even_when_a_second_blocker_only_moves_later(self):
        board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPPB1PPP/2KR4 w k - 0 16")
        pv = moves(board, "Bc3 h6 " + FINISH)
        prepared = sacrifice_plan(board, pv)
        self.assertEqual(prepared.ply, 2)
        self.assertIn("d2", prepared.reason)
        self.assertIn("Rd8#", prepared.reason)

    def test_waiting_move_before_an_already_available_combination_is_not_preparation(self):
        board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 16")
        self.assertIsNotNone(sacrifice_plan(board, moves(board, FINISH)))
        self.assertIsNone(sacrifice_plan(board, moves(board, "a3 h6 " + FINISH)))

    def test_new_guard_denies_a_real_king_escape_after_the_sacrifice(self):
        board = chess.Board("7k/1p4p1/8/2N5/8/3B4/3Q4/R3K3 w - - 0 1")
        pv = moves(board, "Ne6 b6 Qh6+ gxh6 Ra8#")
        prepared = sacrifice_plan(board, pv)
        self.assertEqual(prepared.ply, 2)
        self.assertIn("g7", prepared.reason)
        self.assertIn("Ra8#", prepared.reason)

    def test_ordinary_development_pawn_gambit_and_prompt_recovery(self):
        initial = chess.Board()
        self.assertIsNone(sacrifice_plan(initial, moves(initial, "e4 e5 Nf3 Nc6 Bc4 Bc5")))
        for move in moves(initial, "e4 e5 Nf3 Nc6 Bc4 Bc5"):
            initial.push(move)
        self.assertIsNone(sacrifice_plan(initial, moves(initial, "b4 Bxb4 c3 Ba5 d4 d6")))
        fork = chess.Board("r5k1/8/7p/8/8/5N2/6B1/6K1 w - - 0 1")
        self.assertIsNone(sacrifice_plan(fork, moves(fork, "Ng5 hxg5 Bxa8")))

    def test_net_piece_for_pawns_with_two_followup_checks(self):
        board = chess.Board()
        for move in moves(board, "e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5"):
            board.push(move)
        pv = moves(board, "Nxb5 cxb5 Bxb5+ Kd8 O-O-O+")
        plan = sacrifice_plan(board, pv)
        self.assertEqual((plan.ply, plan.cost, plan.offer), (0, 120, "Nxb5"))

    def test_incomplete_or_illegal_lines_cannot_qualify(self):
        board = chess.Board(OPERA)
        pv = moves(board, "Rd1 h6 " + FINISH)
        self.assertIsNone(sacrifice_plan(board, pv[:-1]))
        self.assertIsNone(sacrifice_plan(board, (*pv, chess.Move.null())))
