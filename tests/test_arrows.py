"""Board overlays remain distinguishable when several moves share a path."""

import unittest

import chess

from chess_analyzer.app import grade_color
from chess_analyzer.board import layout_arrows


class ArrowLayoutTests(unittest.TestCase):
    def test_six_cards_and_collinear_moves_have_distinct_markers(self):
        board = chess.Board()
        moves = tuple(board.parse_uci(uci) for uci in ("e2e3", "e2e4", "d2d3", "d2d4", "g1f3", "b1c3"))
        colors = (grade_color("Good"),) * len(moves)
        arrows = layout_arrows(moves, colors)

        self.assertEqual([arrow.number for arrow in arrows], list(range(1, 7)))
        self.assertEqual(tuple(arrow.color for arrow in arrows), colors)
        self.assertNotEqual(arrows[0].origin[0], arrows[1].origin[0])
        self.assertNotEqual(arrows[0].badge[0], arrows[1].badge[0])
        self.assertEqual(layout_arrows(moves, colors), arrows)

    def test_promotions_share_square_with_separate_badges(self):
        board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
        moves = tuple(board.parse_uci(f"a7a8{piece}") for piece in "qrbn")
        arrows = layout_arrows(moves, (grade_color("Best"),) * len(moves))

        self.assertEqual(len({arrow.origin for arrow in arrows}), 4)
        self.assertEqual(len({arrow.badge for arrow in arrows}), 4)
        for arrow in arrows:
            self.assertTrue(all(0 < coordinate < 1 for coordinate in arrow.badge))

    def test_blue_is_reserved_for_special_grades(self):
        board = chess.Board()
        moves = tuple(board.parse_uci(uci) for uci in ("e2e4", "e2e3", "d2d4", "d2d3"))
        grades = ("Great", "Best", "Good", "Brilliant")
        colors = tuple(grade_color(grade) for grade in grades)
        arrows = layout_arrows(moves, colors)
        self.assertNotEqual(arrows[0].color, arrows[3].color)
        self.assertTrue({arrows[0].color, arrows[3].color}.isdisjoint(arrow.color for arrow in arrows[1:3]))


if __name__ == "__main__":
    unittest.main()
