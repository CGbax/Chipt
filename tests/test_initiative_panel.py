"""The desktop and phone share live-gated, style-specific suggestions."""

import unittest
from unittest.mock import patch
from queue import SimpleQueue
from threading import Event

import chess
import chess.engine

from chess_analyzer.brilliant import BrilliantResult
from chess_analyzer.check_pressure import CHECK_PRESSURE, FREE_PLAN, INITIATIVE_PLAN
from chess_analyzer.training import FREE_OPENING
from chess_analyzer.initiative_book import BOOK_MOVES, book_exit, opening_lines
from chess_analyzer.coach import review_accepted_sacrifice, review_played_move
from chess_analyzer.engine import Candidate
from chess_analyzer.opening_mates import MATE_EXAMPLES
from chess_analyzer.phone import PhoneBridge
from chess_analyzer.practice import MoveDemand, Skill
from chess_analyzer.sacrifice_plans import sacrifice_plan
from chess_analyzer.session import AnalysisSession
from chess_analyzer.style_search import PlanOption, PlanReport, preview_plan
from chess_analyzer.white_repertoire import EVANS


def line(board, sans, cp):
    position = board.copy(stack=False)
    pv = tuple(position.push_san(san) for san in sans.split())
    return Candidate(pv[0], chess.engine.PovScore(chess.engine.Cp(cp), board.turn), pv, 17)


class InitiativePanelTests(unittest.TestCase):
    def setUp(self):
        worker = patch("chess_analyzer.session.AnalysisWorker")
        worker.start()
        self.addCleanup(worker.stop)
        self.session = AnalysisSession(".")
        self.session.worker.forecast.lookup.return_value = None
        self.session.worker.events = SimpleQueue()
        self.addCleanup(self.session.close)
        self.session.phone_bridge = PhoneBridge()

    def test_book_waits_for_live_evaluation_and_respects_the_repertoire(self):
        session = self.session
        session.creative_plan_value.set(INITIATIVE_PLAN)
        session._position_changed()
        self.assertFalse(session.card_rows)
        self.assertEqual(session.worker.submit.call_args.args[0].plan, INITIATIVE_PLAN)
        session.white_opening_value.set(EVANS)
        session._preferences_changed(None)
        session.lines = (line(session.board, "Nf3 d5", 30), line(session.board, "e4 e5", 25))
        session.plan_result = preview_plan(session.board, session.lines, INITIATIVE_PLAN, Event())
        session.analysis_status = "ready"
        session._draw_lines()
        session._publish_phone_state()
        state = session.phone_bridge.snapshot()
        self.assertEqual([row["san"] for row in state["candidates"]], ["e4"])
        self.assertIsNotNone(state["candidates"][0]["score"])
        self.assertNotEqual(state["candidates"][0]["grade"], "Brilliant")
        session.creative_plan_value.set(FREE_PLAN)
        session._preferences_changed(None)
        self.assertIn("e4", [row["san"] for row in session.card_rows])

    def test_historical_trap_is_book_until_independently_confirmed(self):
        session = self.session
        session.creative_plan_value.set(INITIATIVE_PLAN)
        example = MATE_EXAMPLES["legal"]
        session._install_main_line(chess.Board(), example.moves, "test", cursor=8)
        self.assertTrue(session.mating_examples)
        self.assertFalse(session.card_rows)
        session.lines = (line(session.board, "Nxe5 dxe5 Qxg4", 140),)
        session.plan_result = preview_plan(session.board, session.lines, INITIATIVE_PLAN, Event())
        session.analysis_status = "refining"
        session._draw_lines()
        row = next(row for row in session.card_rows if row["san"] == "Nxe5")
        self.assertNotEqual(row["grade"], "Brilliant")
        self.assertIsNone(row["sacrifice"])

    def test_engine_mate_is_displayed_in_both_attacking_styles(self):
        session = self.session
        session.board = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
        session.creative_plan_value.set(INITIATIVE_PLAN)
        session._position_changed()
        mate = session.board.parse_san("Qg7#")
        session.board_mates = ((mate,),)
        session.lines = (Candidate(mate, chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE), (mate,), 17),)
        session.plan_result = preview_plan(session.board, session.lines, INITIATIVE_PLAN, Event())
        session._draw_lines()
        self.assertEqual([row["san"] for row in session.card_rows], ["Qg7#"])
        self.assertEqual(session.card_rows[0]["plan"], "ادامهٔ مات‌ساز")
        session.creative_plan_value.set(CHECK_PRESSURE)
        session._preferences_changed(None)
        row, = session.card_rows
        self.assertEqual(row["san"], "Qg7#")
        self.assertNotEqual(row["grade"], "Brilliant")
        self.assertEqual(len(session.arrows), 1)

    def test_forecast_keeps_an_evaluated_card_until_live_refinement(self):
        session = self.session
        session.creative_plan_value.set(INITIATIVE_PLAN)
        target = book_exit(chess.Board(), FREE_OPENING, FREE_OPENING)
        self.assertEqual(target.fullmove_number, BOOK_MOVES + 1)
        board = chess.Board()
        for move in target.move_stack:
            self.assertEqual(move, next(entry.move for entry in opening_lines(board) if entry.screened))
            board.push(move)
        self.assertFalse(opening_lines(board))
        move = next(iter(board.legal_moves))
        after = board.copy()
        after.push(move)
        pv = (move, next(iter(after.legal_moves)))
        warmed = Candidate(move, chess.engine.PovScore(chess.engine.Cp(20), board.turn), pv, 17)
        session.worker.forecast.lookup.return_value = ((warmed,), None)
        session._install_main_line(chess.Board(), target.move_stack, "test", cursor=len(target.move_stack))
        self.assertEqual(session.lines, (warmed,))
        row, = session.card_rows
        self.assertEqual(row["san"], target.san(move))
        self.assertEqual(len(session.arrows), 1)
        self.assertNotEqual(row["grade"], "Brilliant")
        self.assertTrue(session.worker.submit.called)

    def test_refuted_book_moves_yield_to_an_evaluated_card_and_keep_error_status(self):
        session = self.session
        session.creative_plan_value.set(INITIATIVE_PLAN)
        session._position_changed()
        best = line(session.board, "a3 d5", 25)
        book = opening_lines(session.board)
        session.lines = (best, *(line(session.board, session.board.san(item.move), -180) for item in book))
        session.analysis_status = "refining"
        session._draw_lines()
        self.assertEqual([row["san"] for row in session.card_rows], ["a3"])
        session.worker.events.put((session.analysis_revision, "error", "interrupted engine connection"))
        session.poll()
        self.assertEqual(len(session.arrows), 1)
        self.assertEqual(session.analysis_status, "error")

    def test_setup_card_explains_the_later_sacrifice_and_keeps_its_own_grade(self):
        session = self.session
        board = session.board = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2K2R2 w k - 0 16")
        session.creative_plan_value.set(INITIATIVE_PLAN)
        session._position_changed()
        setup = line(board, "Rd1 h6 Qb8+ Nxb8 Rd8#", 530)
        evidence = sacrifice_plan(board, setup.pv)
        review = review_played_move(board, setup, setup)
        demand = MoveDemand("تدارک قربانی", evidence.reason, Skill.CALCULATION, evidence.plies)
        option = PlanOption(review, demand.theme, demand.idea, demand, 5, 6, sacrifice_ply=evidence.ply)
        session.plan_result = PlanReport(INITIATIVE_PLAN, (option,))
        session.lines = (setup, line(board, "f3", 505))
        session.analysis_status = "refining"
        session._draw_lines()
        row, = session.card_rows
        self.assertEqual(row["san"], "Rd1")
        self.assertNotEqual(row["grade"], "Brilliant")
        self.assertTrue(row["role"].startswith("تدارک قربانی"))
        for san in ("Qb8+", "Nxb8", "Rd8#"):
            self.assertIn(san, row["lesson"])
            self.assertIn(san, row["pv"])
        # A new broad frame and a partial scan on the same board may omit
        # a witnessed sacrifice while investigating other candidates.
        revision = session.analysis_revision
        empty = PlanReport(INITIATIVE_PLAN, ())
        session.worker.events.put((revision, "style_preview_lines", (session.lines, empty)))
        session.worker.events.put((revision, "style_plan_partial", empty))
        session.poll()
        self.assertEqual(session.card_rows[0]["role"], row["role"])
        self.assertEqual(len(session.arrows), 1)
        session.worker.events.put((revision, "style_plan", PlanReport(INITIATIVE_PLAN, (), refuted=frozenset({setup.move}))))
        session.poll()
        self.assertNotIn(setup.move, {card.move for card in session.display_moves})

    def test_separately_verified_brilliant_keeps_its_acceptance_line_on_the_phone(self):
        session = self.session
        board = session.board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        session.creative_plan_value.set(INITIATIVE_PLAN)
        session._position_changed()
        best = line(board, "b4", 875)
        offer = line(board, "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", 860)
        after = board.copy(stack=False)
        after.push(offer.move)
        accept = line(after, "Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", -860)
        review = review_accepted_sacrifice(board, best, offer, accept, 330)
        self.assertIsNotNone(review)
        session.api_result = BrilliantResult("found", "", review)
        session.lines = (best, line(board, "c4", 855))
        session.analysis_status = "ready"
        session._draw_lines()
        session._publish_phone_state()
        row, = session.phone_bridge.snapshot()["candidates"]
        self.assertEqual(row["uci"], offer.move.uci())
        self.assertEqual(row["grade"], "Brilliant")
        self.assertIn("Qxc5", row["pv"])
        self.assertEqual(row["sacrifice"]["acceptance"], "Qxc5")
        self.assertEqual(session.selected, offer.move)


if __name__ == "__main__":
    unittest.main()
