"""Repertoire choices and authenticated tactical ideas in the main panel."""

import unittest
from types import SimpleNamespace

import chess
import chess.engine

from chess_analyzer.app import AnalyzerApp, DisplayMove
from chess_analyzer.board import layout_arrows
from chess_analyzer.check_pressure import CHECK_PRESSURE, CheckSequence, PressureOption, PressureReport
from chess_analyzer.coach import (DEFAULT_BAND, EloBand, assess_position, review_accepted_sacrifice,
                                 review_played_move, review_position)
from chess_analyzer.engine import Candidate
from chess_analyzer.mixed import ENGINE_SOURCE, LocalCandidate, MoveSource, compare_local, compared_tactics
from chess_analyzer.practice import MoveDemand, Skill
from chess_analyzer.tactics import TacticalScan
from chess_analyzer.training import (CREATIVE_STYLE, FREE_OPENING, SCANDINAVIAN, SWEDISH, board_tactical_idea,
                                     WHITE_OPENING_CHOICES, opening_lessons)
from chess_analyzer.white_repertoire import EVANS, POLISH, PONZIANI, TROMPOWSKY


def position(sequence):
    board = chess.Board()
    for san in sequence.split():
        board.push_san(san)
    return board


def candidate(board, sequence, cp):
    current = board.copy(stack=False)
    pv = tuple(current.push_san(san) for san in sequence.split())
    return Candidate(pv[0], chess.engine.PovScore(chess.engine.Cp(cp), board.turn), pv, 18)


def panel(board, lines, *, opening=FREE_OPENING, style=CREATIVE_STYLE, local=(), band=DEFAULT_BAND):
    app = AnalyzerApp.__new__(AnalyzerApp)
    app.board = board
    app.lines = lines
    app.review = review_position(board, lines, band, local_comparisons=((item.review, item.control) for item in local))
    app.analysis_status = "ready" if lines else "pending"
    app.opening_options = opening_lessons(board, opening)
    app.opening_value = SimpleNamespace(get=lambda: opening)
    app.white_opening_value = SimpleNamespace(get=lambda: opening)
    app.board_mates = ()
    app.style_value = SimpleNamespace(get=lambda: style)
    app.tactical_result = None
    app.cards = [None] * 5
    return app, {item.move: item for item in local}


class PlayStyleTests(unittest.TestCase):
    def test_scandinavian_shows_only_book_replies_and_waits_for_a_real_score(self):
        board = position("e4")
        app, local = panel(board, (), opening=SCANDINAVIAN)
        moves = app._candidate_moves(local)
        self.assertEqual([board.san(item.move) for item in moves], ["d5"])
        arrow = layout_arrows((moves[0].move,), ("#B5B5B5",))[0]
        row = app._candidate_row(moves[0], DEFAULT_BAND, arrow, moves[0].move)
        self.assertEqual(row["grade"], "Book")
        self.assertIsNone(row["score"])

        lines = (candidate(board, "e5", 0), candidate(board, "c5", -8), candidate(board, "d5", -48))
        app, local = panel(board, lines, opening=SCANDINAVIAN)
        self.assertEqual([item.review.san for item in app._candidate_moves(local)], ["d5"])
        retreats = position("e4 d5 exd5 Qxd5 Nc3")
        self.assertEqual({retreats.san(item.move) for item in opening_lessons(retreats, SCANDINAVIAN)},
                         {"Qa5", "Qd6", "Qd8"})
        advance = position("e4 d5 e5")
        self.assertEqual([advance.san(item.move) for item in opening_lessons(advance, SCANDINAVIAN)], ["c5"])

    def test_swedish_tarrasch_and_incompatible_opening(self):
        board = position("d4 d5 c4 e6 Nc3 c5 cxd5 exd5 Nf3 Nc6 g3")
        app, local = panel(board, (), opening=SWEDISH)
        self.assertEqual([board.san(item.move) for item in app._candidate_moves(local)], ["c4"])
        self.assertFalse(opening_lessons(board, SCANDINAVIAN))
        self.assertFalse(opening_lessons(position("d4 d5"), SWEDISH))  # White to move.
        board.push_san("c4")
        board.push_san("e4")
        self.assertEqual([board.san(item.move) for item in opening_lessons(board, SWEDISH)], ["dxe4"])

        board = position("e4")
        app, local = panel(board, (candidate(board, "e5", 0),), opening=SWEDISH)
        self.assertEqual([item.review.san for item in app._candidate_moves(local)], ["e5"])

    def test_white_repertoires_have_independent_legal_branches(self):
        board = chess.Board()
        self.assertEqual(len(WHITE_OPENING_CHOICES) - 1, 7)
        self.assertEqual([board.san(opening_lessons(board, name)[0].move) for name in WHITE_OPENING_CHOICES[1:]],
                         ["b4", "b3", "f4", "Nc3", "d4", "e4", "e4"])
        for sequence, opening, expected in (
            ("b4 e5", POLISH, ["Bb2"]),
            ("e4 e5 Nf3 Nc6 Bc4 Bc5", EVANS, ["b4"]),
            ("e4 e5 Nf3 Nc6 c3 d5", PONZIANI, ["Qa4", "Bb5"]),
            ("d4 Nf6 Bg5 Ne4", TROMPOWSKY, ["Bf4", "h4"]),
        ):
            with self.subTest(opening=opening):
                app, local = panel(position(sequence), (), opening=opening)
                self.assertEqual([app.board.san(item.move) for item in app._candidate_moves(local)], expected)
        self.assertFalse(opening_lessons(position("b4"), POLISH))
        self.assertFalse(opening_lessons(position("b4 g5"), POLISH))

    def test_verified_quiet_fork_can_be_featured_above_the_best_line(self):
        board = chess.Board("6k1/8/5r2/2r5/8/2N5/8/K2Q4 w - - 0 1")
        baseline = (candidate(board, "Na2", 20), candidate(board, "Qd3", 15))
        fork = candidate(board, "Ne4", 13)
        extra = compared_tactics(board, baseline, (baseline[0], fork))
        self.assertEqual(len(extra), 1)
        self.assertFalse(compared_tactics(board, baseline, (baseline[1], fork)))

        app, local = panel(board, baseline, local=extra)
        app.tactical_result = TacticalScan(baseline, (*baseline, fork), (), discovered=frozenset({fork.move}))
        featured = app._candidate_moves(local)[0]
        self.assertEqual(featured.move, fork.move)
        self.assertEqual(featured.review.label, "Good")
        self.assertIsNotNone(featured.idea)
        self.assertIn("حملهٔ دوگانه", featured.idea.theme)
        self.assertIn("کاوش خلاقانه", {source.label for source in featured.sources})

        balanced, local = panel(board, baseline, style="متوازن", local=extra)
        self.assertNotEqual(balanced._candidate_moves(local)[0].move, fork.move)

        bad_fork = candidate(board, "Ne4", -180)
        app, local = panel(board, baseline, local=compared_tactics(board, baseline, (baseline[0], bad_fork)))
        self.assertNotIn(bad_fork.move, {item.move for item in app._candidate_moves(local)})

    def test_outpost_requires_pawn_support_and_cannot_be_chased_by_a_pawn(self):
        for fen, theme in (
            ("6k1/6pp/8/8/8/2NP4/8/6K1 w - - 0 16", "پایگاه اسب"),
            ("6k1/5ppp/8/8/8/2NP4/8/6K1 w - - 0 16", None),
        ):
            board = chess.Board(fen)
            move = board.parse_san("Ne4")
            after = board.copy()
            after.push(move)
            idea = board_tactical_idea(board, move, after)
            self.assertEqual(idea.theme if idea else None, theme)

    def test_elo_controls_the_first_card_even_in_creative_style(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        sacrifice = candidate(board, "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", 875)
        simple = candidate(board, "c4", 830)
        search = (sacrifice, simple)
        assessment = assess_position(board, search)
        panels = []
        for band in (EloBand(800, 1000), EloBand(2400, 2600)):
            app, local = panel(board, search, band=band)
            app.review = assessment.for_band(band)
            moves = app._candidate_moves(local)
            arrows = layout_arrows(tuple(card.move for card in moves), ("#B5B5B5",) * len(moves))
            panels.append([app._candidate_row(card, band, arrow, moves[0].move)
                           for card, arrow in zip(moves, arrows, strict=True)])
        beginner, advanced = panels
        self.assertEqual([row["san"] for row in beginner], ["c4", "Bc5"])
        self.assertTrue(beginner[0]["practical"])
        self.assertFalse(beginner[1]["elo_fit"])
        self.assertEqual(advanced[0]["san"], "Bc5")
        self.assertTrue(advanced[0]["practical"])
        self.assertEqual(beginner[1]["score"], advanced[0]["score"])
        self.assertEqual(beginner[1]["grade"], "Brilliant")

    def test_pressure_keeps_the_verified_berserk_sacrifice_with_no_ordinary_cards(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        reference = candidate(board, "b4", 875)
        choices = tuple(candidate(board, san, score) for san, score in (("c4", 857), ("h5", 851), ("Ke2", 845)))
        offer = candidate(board, "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", 860)
        after = board.copy()
        after.push(offer.move)
        acceptance = candidate(after, "Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", -860)
        brilliant = review_accepted_sacrifice(board, reference, offer, acceptance, 330)
        app, _ = panel(board, (reference, *choices))
        app.creative_plan_value = SimpleNamespace(get=lambda: CHECK_PRESSURE)
        app.defense_result = None
        sequence = CheckSequence(1, 2, 2, 2, 2, 2, 1, 0, False)
        demand = MoveDemand("pressure", "continued checks", Skill.FUNDAMENTALS, 3)
        checks = tuple(candidate(board, san, 863) for san in ("Re8+", "Qxh7+", "Qg6"))
        options = tuple(PressureOption(review_played_move(board, reference, line), "pressure", "",
                                       demand, 3, sequence, nominated=True) for line in checks)
        app.pressure_result = PressureReport(options, "Berserk 14")
        app.tactical_result = TacticalScan((reference,), (), (brilliant,), scout_name="Berserk 14",
                                          scout_moves=frozenset({offer.move}))
        app.tactical_moves = set()

        displayed = app._check_pressure_moves(DEFAULT_BAND)
        self.assertEqual(len(displayed), 4)
        self.assertTrue(all(any(move.move == check.move for move in displayed) for check in checks))
        self.assertNotIn(reference.move, {c.move for c in displayed})
        shown = next(move for move in displayed if move.move == offer.move)
        self.assertTrue(shown.scout_brilliant)
        self.assertLess(shown.review.score.relative, reference.score.relative)
        self.assertEqual(shown.review.pv, (offer.move, *acceptance.pv))

    def test_local_comparison_publishes_completed_batches_without_waiting_for_the_rest(self):
        board = chess.Board()
        baseline = (candidate(board, "e4", 24), candidate(board, "d4", 23))
        archive = tuple(LocalCandidate(board.parse_san(san), (ENGINE_SOURCE,)) for san in ("Nf3", "c4", "a3", "b3"))
        progress = []
        calls = []

        def analyse(_, *, root_moves, **options):
            self.assertEqual(len(progress), len(calls))
            calls.append(root_moves)
            return tuple(candidate(board, board.san(move), 20) for move in root_moves)

        result = compare_local(SimpleNamespace(analyse=analyse), board, baseline, archive, None, on_progress=progress.append)
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(len(progress), len(calls) - 1)
        self.assertEqual(sum(item.review is not None for item in progress[0]), 3)
        self.assertTrue(all(next(entry for entry in result if entry.move == item.move).review for item in archive))

    def test_position_evidence_is_reused_until_the_position_or_search_changes(self):
        board = chess.Board()
        app, _ = panel(board, (candidate(board, "e4", 22),))
        app.assessment_cache = None
        app.local_moves = ()
        app.revision = 3
        first, _ = app._assess_lines(True)
        second, _ = app._assess_lines(True)
        self.assertIs(first, second)
        app.lines = (candidate(board, "Nf3", 26),)
        refreshed, _ = app._assess_lines(True)
        self.assertIsNot(first, refreshed)
        app.revision += 1
        self.assertIsNot(refreshed, app._assess_lines(True)[0])


if __name__ == "__main__":
    unittest.main()
