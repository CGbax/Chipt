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


    def test_at_least_40_classic_traps_exist_and_show_purple_arrow_when_sound(self):
        from chess_analyzer.check_pressure import INITIATIVE_PLAN
        from chess_analyzer.style_search import preview_plan

        classic = [item for item in ATTACK_EXAMPLES.values() if item.group == "classic"]
        self.assertGreaterEqual(len(classic), 40)
        for item in classic:
            with self.subTest(trap=item.key):
                board = chess.Board()
                for move in item.moves:
                    self.assertTrue(board.is_legal(move))
                    board.push(move)

        # In a sound trap position (Petrov Nc6+), FREE_PLAN and INITIATIVE_PLAN both show the purple arrow
        board = chess.Board()
        for tok in ("e4", "e5", "Nf3", "Nf6", "Nxe5", "Nxe4", "Qe2", "Nf6"):
            board.push_san(tok)
        nc6 = board.parse_san("Nc6+")
        alt = board.parse_san("d4")
        lines = (
            Candidate(nc6, chess.engine.PovScore(chess.engine.Cp(780), chess.WHITE), (nc6,), 17),
            Candidate(alt, chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE), (alt,), 17),
        )
        with patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(Path("."))
            session.worker.forecast.lookup.return_value = None
            for plan in (FREE_PLAN, INITIATIVE_PLAN):
                session._install_main_line(chess.Board(), tuple(board.move_stack), "test", cursor=len(board.move_stack))
                session.creative_plan_value.set(plan)
                session._preferences_changed(None)
                session.lines = lines
                session.analysis_status = "ready"
                if plan == INITIATIVE_PLAN:
                    session.plan_result = preview_plan(board, lines, INITIATIVE_PLAN, Event())
                session._draw_lines()
                row = next(r for r in session.card_rows if r["san"] == "Nc6+")
                self.assertEqual(row["arrow"]["color"], MATE_EXAMPLE_COLOR)
                self.assertEqual(row["mate_example"], "petrov-nc6")
            session.close()

    def test_zero_eval_stalemate_save_works_in_all_plans_and_elo_labels_stay_clean(self):
        from chess_analyzer.check_pressure import CHECK_PRESSURE, INITIATIVE_PLAN
        from chess_analyzer.defense import analyze_defense
        from chess_analyzer.style_search import _elo_calibrated_option, PlanReport
        from unittest.mock import Mock

        # 1. Exact 0.00 stalemate save (7k/5Kq1/8/8/8/8/8/6R1) must display Rxg7 in FREE, INITIATIVE, CHECK_PRESSURE
        board = chess.Board("7k/5Kq1/8/8/8/8/8/6R1 w - - 0 1")
        rxg7 = board.parse_san("Rxg7")
        ke6 = board.parse_san("Ke6")
        lines = (
            Candidate(rxg7, chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE), (rxg7,), 17),
            Candidate(ke6, chess.engine.PovScore(chess.engine.Cp(-800), chess.WHITE), (ke6,), 17),
        )
        defense = analyze_defense(Mock(), board, lines, Event())
        with patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(Path("."))
            session.worker.forecast.lookup.return_value = None
            for plan in (FREE_PLAN, INITIATIVE_PLAN, CHECK_PRESSURE):
                session._install_main_line(board, (), "test", cursor=0)
                session.creative_plan_value.set(plan)
                session._preferences_changed(None)
                session.lines = lines
                session.analysis_status = "ready"
                session.defense_result = defense
                session._draw_lines()
                self.assertTrue(session.card_rows, f"Empty cards in {plan}")
                self.assertEqual(session.card_rows[0]["san"], "Rxg7")
                self.assertIn("مساوی قطعی", session.card_rows[0]["role"])

            # 2. Elo 900 card must NOT simultaneously display "فراتر از Elo" and must clear on band switch
            mid = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 7")
            m1, m2 = mid.parse_san("Bg5"), mid.parse_san("h3")
            mid_lines = (
                Candidate(m1, chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE), (m1,), 17),
                Candidate(m2, chess.engine.PovScore(chess.engine.Cp(15), chess.WHITE), (m2,), 17),
            )
            fake_eng = Mock()
            fake_eng.play_at_elo.return_value = m2
            opt900 = _elo_calibrated_option(fake_eng, mid, {m1: mid_lines[0], m2: mid_lines[1]}, mid_lines[0], set(), 900, Event(), deadline=9e9)
            self.assertIsNotNone(opt900)
            session._install_main_line(mid, (), "test", cursor=0)
            session.creative_plan_value.set(INITIATIVE_PLAN)
            session._preferences_changed(None)
            session.band_value.set("800–1000")
            session.lines = mid_lines
            session.analysis_status = "ready"
            session.plan_result = PlanReport(INITIATIVE_PLAN, (opt900,), target_elo=900)
            session._draw_lines()
            self.assertIn("Elo 900", session.card_rows[0]["role"])
            self.assertNotIn("فراتر از Elo", session.card_rows[0]["role"])
            session.band_value.set("1800–2000")
            session._band_changed(None)
            self.assertFalse(any("Elo 900" in r["role"] for r in session.card_rows))
            session.close()


    def test_free_mode_withdraws_mating_trap_rejected_by_engine(self):
        board = chess.Board()
        for tok in ("d4", "f5", "Bg5", "h6", "Bh4", "g5"):
            board.push_san(tok)
        bad_trap = board.parse_san("e4")
        solid = board.parse_san("Bg3")
        lines = (
            Candidate(solid, chess.engine.PovScore(chess.engine.Cp(80), chess.WHITE), (solid,), 17),
            Candidate(bad_trap, chess.engine.PovScore(chess.engine.Cp(-180), chess.WHITE), (bad_trap,), 17),
        )
        with patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(Path("."))
            session.worker.forecast.lookup.return_value = None
            session._install_main_line(chess.Board(), tuple(board.move_stack), "test", cursor=len(board.move_stack))
            session.lines = lines
            session.analysis_status = "ready"
            session._draw_lines()
            self.assertIn(bad_trap, session.review.rejections)
            self.assertNotIn("e4", [row["san"] for row in session.card_rows])
            session.close()


if __name__ == "__main__":
    unittest.main()
