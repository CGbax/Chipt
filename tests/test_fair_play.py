import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import chess
import chess.engine

from chess_analyzer.engine import Candidate
from chess_analyzer.fair_play import (
    DEPTH, GameContext, Observation, Player, Reference, ReferenceGame,
    _confirm_matches, _observation, assess, checkpoints, review_game,
)


class FairPlayTests(unittest.TestCase):
    def setUp(self):
        self.game = GameContext("target", "rapid", (Player("Alice", 800), Player("Bob", 800)))
        self.matches = tuple(Observation(ply, chess.WHITE, "match", ply) for ply in range(15, 30, 2))
        self.reference = Reference({
            ("rapid", 800, chess.WHITE): tuple(
                ReferenceGame(f"ref-{i}", f"player-{i}", {8: 4, 14: 7})
                for i in range(100)
            )
        })

    def evaluate(self, records, *, reference=None, confirm_matches=lambda plies: plies):
        return assess(records, self.game, reference or self.reference, confirm_matches=confirm_matches)

    def test_metadata_uses_recorded_rating_and_clock_even_if_game_unfinished(self):
        context = GameContext.from_headers({
            "Site": "https://lichess.org/abcdef12", "Result": "*", "White": "Alice", "Black": "Bob",
            "WhiteElo": "945", "BlackElo": "1203", "TimeControl": "600+0",
        })
        self.assertEqual(context.speed, "rapid")
        self.assertEqual(context.player(chess.WHITE).band, 800)
        self.assertEqual(context.player(chess.BLACK).band, 1200)

    def test_flag_requires_an_exceptional_pattern_in_matched_reference(self):
        output = self.evaluate(self.matches)
        self.assertEqual([ply for ply, mark in output.items() if mark.flagged], [23, 25, 27, 29])
        self.assertIn("مشکوک", output[29].label)
        self.assertIn("100", output[29].detail)

    def test_single_move_and_course_of_only_forced_positions_cannot_flag(self):
        records = (self.matches[0],) + tuple(
            Observation(row.ply, row.color, "context", detail="تکرار") for row in self.matches[1:]
        )
        output = self.evaluate(records)
        self.assertEqual(output[15].label, "شواهد ناکافی")
        self.assertEqual(output[17].detail, "تکرار")
        self.assertFalse(any(mark.flagged for mark in output.values()))

    def test_ties_do_not_trigger_and_opponent_has_independent_result(self):
        records = tuple(Observation(row.ply, row.color, "other" if row.ply < 23 else "match")
                        for row in self.matches)
        records += (Observation(30, chess.BLACK, "match"),)
        output = self.evaluate(records)
        self.assertEqual(output[29].label, "نشانه‌ای برای ارجاع پیدا نشد")
        self.assertEqual(output[30].label, "شواهد ناکافی")
        self.assertFalse(any(mark.flagged for mark in output.values()))

    def test_excludes_the_same_game_player_duplicates_and_incompatible_cohorts(self):
        good = ReferenceGame("a", "human", {8: 6})
        other_game = ReferenceGame(self.game.key, "other", {8: 3})
        same_player = ReferenceGame("b", self.game.player(chess.WHITE).key, {8: 3})
        duplicate = ReferenceGame("third", "human", {8: 8, 14: 12})
        ref = Reference({
            ("rapid", 800, chess.WHITE): (good, other_game, same_player, duplicate),
            ("blitz", 800, chess.WHITE): self.reference.rows["rapid", 800, chess.WHITE],
        })
        self.assertEqual(ref.counts(self.game, chess.WHITE, self.game.player(chess.WHITE), 8), [6])
        self.assertFalse(any(mark.flagged for mark in self.evaluate(self.matches, reference=ref).values()))

    def test_incomplete_search_cannot_be_skipped_to_reach_checkpoint(self):
        records = self.matches[:2] + (Observation(18, chess.WHITE, "missing"),) + self.matches[2:]
        self.assertEqual(checkpoints(records, chess.WHITE), {})
        self.assertFalse(any(mark.flagged for mark in self.evaluate(records).values()))

    def test_opening_position_is_not_analysed_as_evidence(self):
        board = chess.Board()
        move = board.parse_san("e4")
        engine = Mock()
        self.assertEqual(_observation(engine, board, move, 1, Event()).kind, "context")
        engine.analyse.assert_not_called()

    def test_deeper_search_must_reconfirm_the_played_move(self):
        board = chess.Board()
        board.push_san("e4")
        other = chess.Move.from_uci("d2d4")
        engine = SimpleNamespace(analyse=lambda *args, **kwargs: [
            Candidate(other, chess.engine.PovScore(chess.engine.Cp(60), chess.WHITE), (other,), DEPTH + 4)
        ])
        self.assertEqual(_confirm_matches(engine, board, {1}, Event()), set())

    def test_checks_every_match_and_retests_the_pattern(self):
        verify = Mock(return_value=frozenset(row.ply for row in self.matches[:4]))
        output = self.evaluate(self.matches, confirm_matches=verify)
        verify.assert_called_once_with(frozenset(row.ply for row in self.matches))
        self.assertFalse(any(mark.flagged for mark in output.values()))
        self.assertEqual(output[29].label, "شواهد ناکافی")

        verify.return_value = frozenset(row.ply for row in self.matches[:5])
        output = self.evaluate(self.matches, confirm_matches=verify)
        self.assertEqual([ply for ply, mark in output.items() if mark.flagged], [17, 19, 21, 23])
        self.assertIn("5 از 8", output[23].detail)

    def test_active_window_has_enough_distinct_peers_in_the_bundled_reference(self):
        reference = Reference.load()
        self.assertEqual(len(reference.rows), 12)
        for speed, band, color in reference.rows:
            player = Player("other player", band)
            context = GameContext("other game", speed, (player, player))
            peers = reference.counts(context, color, player, 8)
            self.assertGreaterEqual(len(peers), 79)
            self.assertLess(max(peers), 8)

    def test_unknown_metadata_gives_insufficient_evidence_without_engine(self):
        board = chess.Board()
        board.push_san("e4")
        engine = Mock()
        self.assertEqual(review_game(engine, board, None, Event())[1].label, "شواهد ناکافی")
        engine.start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
