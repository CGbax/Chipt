from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

import chess
import chess.engine
import chess.pgn

from chess_analyzer.app import AnalyzerApp, DisplayMove, MATE_EXAMPLE_COLOR
from chess_analyzer.board import layout_arrows
from chess_analyzer.check_pressure import FREE_PLAN, QUICK_MATE_PLAN
from chess_analyzer.coach import DEFAULT_BAND, PositionReview
from chess_analyzer.engine import Candidate
from chess_analyzer.opening_mates import (ATTACK_EXAMPLES, MATE_EXAMPLES, attacking_examples, matching_examples,
                                         mating_examples, short_opening_mates)
from chess_analyzer.session import AnalysisSession


class OpeningMateTests(unittest.TestCase):
    def test_examples_are_real_checkmates_on_the_stated_move(self):
        finishes, colors = set(), set()
        for example in MATE_EXAMPLES.values():
            with self.subTest(example=example.key):
                position = chess.Board()
                for move in example.moves:
                    self.assertTrue(position.is_legal(move))
                    position.push(move)
                self.assertTrue(position.is_checkmate())
                self.assertEqual((len(position.move_stack) + 1) // 2, example.finish)
                finishes.add(example.finish)
                colors.add(not position.turn)
        self.assertIn(7, finishes)
        self.assertIn(8, finishes)
        self.assertEqual(colors, {chess.WHITE, chess.BLACK})

    def test_legal_trap_is_conditional_until_the_queen_is_taken(self):
        example = MATE_EXAMPLES["legal"]
        position = chess.Board()
        for move in example.moves[:8]:
            position.push(move)
        self.assertIn("legal", matching_examples(position))
        continuation = example.moves[8:]
        alleged_mate = Candidate(continuation[0], chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE),
                                 continuation, 20)
        proofs = short_opening_mates(position, (alleged_mate,), Event())
        self.assertNotIn(continuation[0], {line[0] for line in proofs})
        position.push(continuation[0])
        safer = position.copy()
        safer.push_san("dxe5")
        self.assertNotIn("legal", matching_examples(safer))
        position.push(continuation[1])
        self.assertEqual(short_opening_mates(position, (), Event()), (continuation[2:],))

    def test_eighth_move_mate_is_found_without_an_engine_line(self):
        example = MATE_EXAMPLES["haxo"]
        position = chess.Board()
        for move in example.moves[:-1]:
            position.push(move)
        self.assertEqual(position.fullmove_number, 8)
        self.assertIn(example.moves[-1:], short_opening_mates(position, (), Event()))

    def test_examples_follow_the_attacker_and_disappear_after_a_deviation(self):
        for key, setup, expected, reply in (("legal", 8, "Nxe5", "Bxd1"),
                                             ("stafford", 11, "Nxe4", "Bxd8")):
            with self.subTest(example=key):
                position = chess.Board()
                for move in MATE_EXAMPLES[key].moves[:setup]:
                    position.push(move)
                line, = mating_examples(position)
                self.assertEqual(position.san(line.moves[0]), expected)
                self.assertEqual(line.reply, reply)
                position.push(line.moves[0])
                self.assertFalse(mating_examples(position))
                position.push_san("dxe5" if key == "legal" else "dxe4")
                self.assertFalse(mating_examples(position))

    def test_new_examples_offer_the_setup_move_and_recorded_reply(self):
        examples = (
            ("mason", 6, chess.WHITE, "Bd3", "f6", "Qxg6#", 7),
            ("vienna", 10, chess.WHITE, "Bg5", "Qg6", "Qd8#", 7),
            ("owen", 10, chess.WHITE, "Nxe5", "Bxg2", "Bxf7#", 7),
            ("cfile", 12, chess.WHITE, "Rc1", "Qf5", "Rxc8#", 8),
            ("blackburne", 7, chess.BLACK, "Qg5", "Nxf7", "Nf3#", 7),
            ("englund", 11, chess.BLACK, "Bb4", "Qd3", "Qc1#", 8),
        )
        for key, setup, color, start, reply, mate, finish in examples:
            with self.subTest(example=key):
                position = chess.Board()
                for move in MATE_EXAMPLES[key].moves[:setup]:
                    position.push(move)
                self.assertEqual(position.turn, color)
                line = next(line for line in mating_examples(position) if line.example.key == key)
                self.assertEqual(position.san(line.moves[0]), start)
                self.assertEqual(line.reply, reply)
                self.assertEqual(line.finish, finish)
                position.push(line.moves[0])
                self.assertFalse(any(item.example.key == key for item in mating_examples(position)))
                for move in line.moves[1:-1]:
                    position.push(move)
                self.assertEqual(position.san(line.moves[-1]), mate)
                self.assertIn(line.moves[-1:], short_opening_mates(position, (), Event()))

    def test_example_gets_a_numbered_card_without_an_engine_recommendation(self):
        app = AnalyzerApp.__new__(AnalyzerApp)
        app.board = chess.Board()
        for move in MATE_EXAMPLES["philidor"].moves[:8]:
            app.board.push(move)
        app.mating_examples = mating_examples(app.board)
        app.opening_options = ()
        app.review = PositionReview(())
        app.tactical_result = None
        app.tactical_moves = set()
        app.cards = [None] * 5

        move = app.board.parse_san("Bxf7+")
        usual = tuple(DisplayMove(choice, None, ()) for choice in app.board.legal_moves if choice != move)[:5]
        cards = app._with_mating_examples(usual, {})
        self.assertEqual(cards[:-1], usual[:4])
        self.assertEqual(cards[-1].move, move)
        arrows = layout_arrows(tuple(card.move for card in cards), (MATE_EXAMPLE_COLOR,) * len(cards))
        row = app._candidate_row(cards[-1], DEFAULT_BAND, arrows[-1], usual[0].move)
        self.assertEqual(row["arrow"]["number"], 5)
        self.assertEqual(row["grade"], "Example")
        self.assertEqual(row["mate_example"], "philidor")
        self.assertIsNone(row["mate_in"])
        self.assertIsNone(row["score"])
        self.assertIn("Kxf7", row["lesson"])
        self.assertTrue(row["pv"].endswith("Qe6#"))

        shared = app._with_mating_examples((DisplayMove(move, None, ()), *usual[:4]), {})
        self.assertEqual(len(shared), 5)
        self.assertEqual(sum(card.move == move for card in shared), 1)
        self.assertEqual(shared[0].mate_example.example.key, "philidor")

    def test_defender_can_claim_draw_in_a_nominal_mating_line(self):
        board = chess.Board("k7/8/1K6/8/8/8/8/1Q6 w - - 0 6")
        move = board.parse_san("Qe4+")
        self.assertIn(move, {line[0] for line in short_opening_mates(board, (), Event())})
        for halfmove in (98, 99):
            board.halfmove_clock = halfmove
            self.assertNotIn(move, {line[0] for line in short_opening_mates(board, (), Event())})

    def test_attacking_pgn_matches_the_catalog_with_distinct_mating_studies(self):
        examples = [item for item in ATTACK_EXAMPLES.values() if item.group != "classic"]
        self.assertEqual([item.group for item in examples], ["reference"] * 3 + ["study"] * 20)
        pgn = Path(__file__).resolve().parents[1] / "Attacking-Studies.pgn"
        with pgn.open(encoding="utf-8") as file:
            for example in examples:
                game = chess.pgn.read_game(file)
                self.assertIsNotNone(game)
                self.assertFalse(game.errors)
                self.assertEqual(tuple(game.mainline_moves()), example.moves)
                self.assertEqual(game.end().board().is_checkmate(), example.ends_in_mate)
                self.assertEqual(game.headers["Result"] == "*", not example.ends_in_mate)
            self.assertIsNone(chess.pgn.read_game(file))
        self.assertEqual(len({item.moves for item in examples}), 23)

    def test_quick_mate_plan_matches_albin_promotion_and_actual_defense(self):
        with patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(Path("."))
            example = ATTACK_EXAMPLES["albin-supplied-2"]
            session._install_main_line(chess.Board(), example.moves, "test", cursor=13)
            self.assertEqual(session._creative_plan(), FREE_PLAN)
            before = session.board.fen()
            session._toggle_quick_mates()
            self.assertEqual(session.board.fen(), before)
            self.assertEqual(session._creative_plan(), QUICK_MATE_PLAN)
            self.assertEqual(session.card_rows[0]["san"], "fxg1=N+")
            self.assertEqual(session.card_rows[0]["arrow"]["color"], MATE_EXAMPLE_COLOR)
            session._redo()
            self.assertFalse(any(card["mate_example"] for card in session.card_rows))
            session._redo()
            self.assertEqual(session.card_rows[0]["san"], "Bg4+")
            session._undo()
            session._play(session.board.parse_san("Kf2"))
            self.assertFalse(any(card["mate_example"] for card in session.card_rows))
            session._toggle_quick_mates()
            self.assertTrue(session.study_library_visible)
            self.assertTrue(session._load_mate_example("damiano-supplied", tactical_start=True))
            self.assertEqual(session.board.fullmove_number, 3)
            self.assertEqual(session.board.san(session.redo_moves[-1].move), "Nxe5")
            session.close()

    def test_quick_mate_plan_withdraws_analyzed_example_that_loses_a_mate(self):
        with patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(Path("."))
            example = ATTACK_EXAMPLES["albin-supplied-2"]
            session._install_main_line(chess.Board(), example.moves, "test", cursor=19)
            session._toggle_quick_mates()
            self.assertIn("Qd2+", [card["san"] for card in session.card_rows if card["mate_example"]])

            def line(san, score):
                move = session.board.parse_san(san)
                return Candidate(move, chess.engine.PovScore(score, chess.BLACK), (move,), 17)

            session.lines = (line("Qd4+", chess.engine.Mate(5)), line("Qd2+", chess.engine.Cp(8)))
            session.analysis_status = "ready"
            session._draw_lines()
            self.assertEqual(session.card_rows[0]["san"], "Qd4+")
            self.assertIn(session.board.parse_san("Qd2+"), session.review.rejections)
            self.assertNotIn("Qd2+", [card["san"] for card in session.card_rows if card["mate_example"]])
            session.close()

    def test_match_can_finish_with_a_proven_mate_or_the_end_of_an_incomplete_line(self):
        for key, san, role in (("albin-supplied-1", "Qe4+", "ادامهٔ ثبت‌شده"),
                               ("damiano-supplied", "Rxh5#", "مات قطعی در 1")):
            with self.subTest(key=key), patch("chess_analyzer.session.AnalysisWorker"):
                session = AnalysisSession(Path("."))
                example = ATTACK_EXAMPLES[key]
                session._install_main_line(chess.Board(), example.moves, "test", cursor=len(example.moves) - 1)
                session._toggle_quick_mates()
                row = session.card_rows[0]
                self.assertEqual(row["san"], san)
                self.assertEqual(row["role"], role)
                self.assertEqual(row["arrow"]["color"], MATE_EXAMPLE_COLOR)
                session.close()

    def test_supplied_albin_variation_matches_after_the_branch(self):
        example = ATTACK_EXAMPLES["albin-supplied-1"]
        board = chess.Board()
        for move in example.moves[:16]:
            board.push(move)
        for san in ("Kd2", "Nc6", "Bc3", "Bg4", "Qc2"):
            board.push_san(san)
        line = next(line for line in attacking_examples(board) if line.example.key == example.key)
        self.assertEqual(board.san(line.moves[0]), "O-O-O+")
        for move in line.moves:
            board.push(move)
        self.assertTrue(board.is_checkmate())


if __name__ == "__main__":
    unittest.main()
