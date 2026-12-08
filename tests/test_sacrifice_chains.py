"""Verify tactical chains separately from the engines' suggested variations."""

from threading import Event
from unittest import TestCase
from unittest.mock import Mock

import chess
import chess.engine

from chess_analyzer.engine import AnalysisInterrupted, Candidate
from chess_analyzer.sacrifice_chains import describe_chain, prove_mate
from chess_analyzer.tactics import _mating_chains, scan_tactics


DAMIANO = "4qrk1/6p1/5pP1/8/8/8/4P3/2KQ1R1R w - - 0 25"
TWO_ROOKS = "Rh8+ Kxh8 Rh1+ Kg8 Rh8+ Kxh8 Qh1+ Kg8 Qh7#"


def moves(board, sans):
    line = board.copy()
    return tuple(line.push_san(token) for token in sans.split())


def candidate(board, san, cp):
    line = moves(board, san)
    return Candidate(line[0], chess.engine.PovScore(chess.engine.Cp(cp), board.turn), line, 16)


class SacrificeChainTests(TestCase):
    def test_both_rooks_are_counted_and_the_queen_finishes_for_either_color(self):
        board = chess.Board(DAMIANO)
        white_line = moves(board, TWO_ROOKS)
        black_line = tuple(chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square))
                           for move in white_line)
        for position, pv, mate in ((board, white_line, "Qh7#"), (board.mirror(), black_line, "Qh2#")):
            with self.subTest(color=position.turn):
                chain = describe_chain(position, pv)
                self.assertEqual([step.piece for step in chain.steps], [chess.ROOK, chess.ROOK])
                self.assertEqual([step.ply for step in chain.steps], [0, 4])
                self.assertEqual([step.number for step in chain.steps], [25, 27])
                self.assertEqual(chain.deficit, 1000)
                self.assertTrue(chain.last_piece)
                self.assertEqual(chain.mate_move, mate)
                self.assertEqual(chain.decoy_square, "h8" if position.turn else "h1")
                self.assertFalse(chain.forced_mate_in)
                self.assertEqual(prove_mate(position, pv[0], 5, Event(), hint=pv), pv)

    def test_an_extra_defender_keeps_the_same_mating_pv_conditional(self):
        board = chess.Board("4qrk1/5np1/5pP1/8/8/8/4P3/2KQ1R1R w - - 0 25")
        pv = moves(board, TWO_ROOKS)
        chain = describe_chain(board, pv)
        self.assertEqual(chain.mate_move, "Qh7#")
        self.assertFalse(chain.forced_mate_in)
        after = board.copy()
        after.push(pv[0])
        self.assertIn("Nxh8", [after.san(reply) for reply in after.legal_moves])
        self.assertIsNone(prove_mate(board, pv[0], 5, Event(), hint=pv))

    def test_board_can_nominate_the_chain_when_the_engines_omit_its_first_move(self):
        board = chess.Board(DAMIANO)
        baseline = (candidate(board, "Qd3", 420), candidate(board, "Rf3", 380))
        stockfish = Mock()
        stockfish.analyse.side_effect = [(baseline[0],), baseline]
        scan = scan_tactics(stockfish, board, Event(), baseline=baseline, chains=True)
        result, = scan.chains
        self.assertNotIn(result.move, {line.move for line in baseline})
        self.assertEqual(result.san, "Rh8+")
        self.assertEqual(result.chain.forced_mate_in, 5)
        self.assertEqual(result.score.relative.mate(), 5)
        self.assertEqual(result.label, "Brilliant")
        self.assertEqual(result.sacrifice.acceptance, "Kxh8")

    def test_a_later_offering_is_attributed_to_the_preparation(self):
        board = chess.Board("4qrk1/6p1/5pP1/8/8/8/2Q1P3/2K2R1R w - - 0 25")
        following = moves(board, f"Qd1 f5 {TWO_ROOKS}")
        chain = describe_chain(board, following)
        self.assertIsNotNone(chain)
        self.assertGreater(chain.steps[0].ply, 0)
        self.assertFalse(chain.forced_mate_in)
        self.assertIn("تدارک", chain.theme)

    def test_rook_for_knight_and_pawn_can_continue_a_full_piece_offer(self):
        board = chess.Board("r3k2r/p4pp1/bp1b1n2/3Pp1N1/2q5/2N1B1Q1/PP4PP/R4RK1 w kq - 2 18")
        pv = moves(board, "Ne6 fxe6 Qg6+ Kf8 Rxf6+ gxf6 Qxf6+ Kg8")
        chain = describe_chain(board, pv)
        self.assertEqual([(step.piece, step.cost) for step in chain.steps],
                         [(chess.KNIGHT, 320), (chess.ROOK, 80)])
        self.assertIsNone(chain.mate_move)
        self.assertFalse(chain.forced_mate_in)
        self.assertEqual(chain.steps[1].acceptance, "gxf6")

    def test_a_single_sacrifice_and_cancelled_proof(self):
        board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 16")
        self.assertIsNone(describe_chain(board, moves(board, "Qb8+ Nxb8 Rd8#")))
        cancelled = Event()
        cancelled.set()
        mate = chess.Board(DAMIANO)
        controls = (candidate(mate, "Qd3", 420), candidate(mate, "Rf3", 380))
        with self.assertRaises(AnalysisInterrupted):
            _mating_chains(mate, controls, (), cancelled, quick=True)
