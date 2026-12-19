"""Regression coverage for chess evidence behind the special grades."""

from dataclasses import replace
from threading import Event
import unittest
from unittest.mock import Mock

import chess
from chess import engine

from chess_analyzer.coach import drop_special_grade, review_accepted_sacrifice, review_played_move, review_position
from chess_analyzer.defense import DefenseOption, DefenseReport
from chess_analyzer.engine import Candidate
from chess_analyzer.practice import sacrifice_acceptances
from chess_analyzer.tactics import TacticalScan, _standouts, scan_tactics
from chess_analyzer.worker import AnalysisWorker, Job


def candidate(board, san_line, score, depth=18):
    continuation = board.copy()
    pv = tuple(continuation.push_san(san) for san in san_line.split())
    return Candidate(pv[0], engine.PovScore(score, board.turn), pv, depth)


class TacticalScanTests(unittest.TestCase):
    def test_free_capture_and_direct_mate_are_best(self):
        for fen, pv, score, alternative in (
            ("6k1/6pp/8/8/4q3/8/6PP/4R1K1 w - - 0 1", "Rxe4 Kf7 Kf2", engine.Cp(670), "Rd1"),
            ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "Qg7#", engine.Mate(1), "Qe6"),
        ):
            with self.subTest(move=pv.split()[0]):
                board = chess.Board(fen)
                lines = (candidate(board, pv, score), candidate(board, alternative, engine.Cp(-160)))
                self.assertEqual(review_position(board, lines).best.label, "Best")

    def test_critical_defense_earns_great_against_a_verified_alternative(self):
        board = chess.Board("r1b2rk1/p1p2ppp/2p5/3pP3/5Pnq/P1PB4/2P3PP/R1BQK2R w KQ - 1 12")
        defense = candidate(board, "g3", engine.Cp(59))
        alternative = candidate(board, "Kd2", engine.Cp(-293))
        review = review_position(board, (defense, alternative)).best
        self.assertEqual(review.label, "Great")
        self.assertIn("Kd2", review.reason)

        shallow = (replace(defense, depth=12), replace(alternative, depth=12))
        self.assertEqual(review_position(board, shallow).best.label, "Best")
        equally_good = replace(alternative, score=engine.PovScore(engine.Cp(43), board.turn))
        self.assertEqual(review_position(board, (defense, equally_good)).best.label, "Best")

        suggested, ordinary = _standouts(board, (defense, alternative), (defense, equally_good))
        self.assertEqual(suggested, ())
        self.assertIn(defense.move, ordinary)
        self.assertEqual(drop_special_grade(review).label, "Best")

    def test_later_sacrifice_does_not_label_the_setup_move(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        alternative = candidate(board, "b4", engine.Cp(855))
        sacrifice = candidate(board, "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Cp(875))
        setup = candidate(board, "Be3 h6 Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8", engine.Cp(875))
        brilliant = review_position(board, (sacrifice, alternative)).best
        self.assertEqual(brilliant.label, "Brilliant")
        self.assertIn("Qxc5", brilliant.reason)
        self.assertEqual(review_position(board, (setup, alternative)).best.label, "Best")

    def test_historical_nomination_needs_comparable_search(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        first = board.parse_san("b4")
        second = board.parse_san("c4")
        sacrifice = board.parse_san("Bc5")

        def candidate(move, cp, depth, *, pv=None):
            return Candidate(move, engine.PovScore(engine.Cp(cp), board.turn), pv or (move,), depth)

        continuation = board.copy()
        pv = []
        for san in "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7".split():
            move = continuation.parse_san(san)
            pv.append(move)
            continuation.push(move)
        baseline = (candidate(first, 875, 17), candidate(second, 840, 17))

        for depth, expected in ((12, ()), (19, ("Brilliant",))):
            with self.subTest(depth=depth):
                stockfish = Mock()
                stockfish.analyse.side_effect = [
                    [candidate(sacrifice, 870, 16, pv=tuple(pv))],
                    [candidate(first, 875, depth), candidate(sacrifice, 870, depth, pv=tuple(pv)),
                     candidate(second, 840, depth)],
                    [],
                ]
                scan = scan_tactics(stockfish, board, Event(), baseline=baseline, historical=(sacrifice,))
                self.assertIn(sacrifice, stockfish.analyse.call_args_list[0].kwargs["root_moves"])
                self.assertEqual(stockfish.analyse.call_args_list[1].kwargs["root_moves"], (first, second, sacrifice))
                self.assertEqual(tuple(review.label for review in scan.special_moves), expected)

    def test_independent_quiet_fork_can_earn_great_when_both_controls_are_beaten(self):
        board = chess.Board("6k1/8/5r2/2r5/8/2N5/8/K2Q4 w - - 0 1")
        controls = (candidate(board, "Na2", engine.Cp(26)), candidate(board, "Qd3", engine.Cp(13)))
        fork = candidate(board, "Ne4", engine.Cp(153))
        stockfish = Mock()
        stockfish.analyse.side_effect = [(fork,), (fork, *controls)]
        creative = scan_tactics(stockfish, board, Event(), baseline=controls)
        self.assertIn(fork.move, stockfish.analyse.call_args_list[0].kwargs["root_moves"])
        self.assertIn(fork.move, creative.discovered)
        self.assertEqual([(review.move, review.label) for review in creative.special_moves], [(fork.move, "Great")])
        self.assertEqual(_standouts(board, controls, (fork, controls[0]))[0], ())

        stockfish = Mock()
        stockfish.analyse.return_value = controls
        balanced = scan_tactics(stockfish, board, Event(), baseline=controls, discover=False)
        self.assertFalse(balanced.discovered)
        self.assertFalse(balanced.special_moves)
        self.assertTrue(all(fork.move not in call.kwargs["root_moves"] for call in stockfish.analyse.call_args_list))

    def test_acceptance_of_offer_must_hold_up_against_the_reference(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        leader = candidate(board, "b4", engine.Cp(875))
        offer = candidate(board, "Bc5 h6", engine.Cp(870))
        after = board.copy()
        after.push(offer.move)
        defense = candidate(after, "Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Cp(-860))
        concession = sacrifice_acceptances(board, offer.move, after)[defense.move]

        verified = review_accepted_sacrifice(board, leader, offer, defense, concession)
        self.assertEqual(verified.label, "Brilliant")
        self.assertEqual(verified.pv[1], defense.move)
        self.assertIn("Qxc5", verified.reason)
        refutation = replace(defense, score=engine.PovScore(engine.Cp(140), after.turn))
        self.assertIsNone(review_accepted_sacrifice(board, leader, offer, refutation, concession))

    def test_can_prove_a_stationary_queen_offer_without_claiming_unconditional_mate(self):
        board = chess.Board()
        for san in "e4 e5 Nf3 d6 Bc4 Bg4 Nc3 g6".split():
            board.push_san(san)
        alternative = candidate(board, "d3", engine.Cp(132), depth=18)
        offer = candidate(board, "Nxe5 dxe5 Qxg4", engine.Cp(155), depth=18)
        after = board.copy()
        after.push(offer.move)
        accepted = candidate(after, "Bxd1 Bxf7+ Ke7 Nd5#", engine.Mate(-2), depth=18)
        cost = sacrifice_acceptances(board, offer.move, after)[accepted.move]
        review = review_accepted_sacrifice(board, alternative, offer, accepted, cost)
        self.assertEqual(review.label, "Brilliant")
        self.assertEqual(review.sacrifice.piece, chess.QUEEN)
        self.assertEqual(review.sacrifice.acceptance, "Bxd1")
        self.assertFalse(review.score.is_mate())
        self.assertEqual(review.pv[1:], accepted.pv)

    def test_berserk_adds_an_off_list_offer_and_stockfish_checks_the_acceptance(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        first = candidate(board, "b4", engine.Cp(875))
        second = candidate(board, "c4", engine.Cp(830))
        offer = candidate(board, "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Cp(875))
        after = board.copy()
        after.push(offer.move)
        accepted = candidate(after, "Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Cp(-860))
        for reply, confirmed in (
            (accepted, True),
            (replace(accepted, score=engine.PovScore(engine.Cp(250), after.turn)), False),
        ):
            with self.subTest(accepted=confirmed):
                berserk = Mock()
                berserk.start.return_value.name = "Berserk 14"
                berserk.analyse.side_effect = [(candidate(board, "b4", engine.Cp(210)),),
                                               (replace(offer, score=engine.PovScore(engine.Cp(160), board.turn)),)]
                stockfish = Mock()
                stockfish.analyse.side_effect = [(first, offer, second), (reply,)]
                progress = Mock()
                scan = scan_tactics(stockfish, board, Event(), baseline=(first, second),
                                    scout=berserk, on_progress=progress)
                self.assertEqual(scan.scout_name, "Berserk 14")
                self.assertIn(offer.move, berserk.analyse.call_args.kwargs["root_moves"])
                self.assertEqual(stockfish.analyse.call_args_list[0].kwargs["root_moves"],
                                 (first.move, second.move, offer.move))
                self.assertEqual(stockfish.analyse.call_args.kwargs["root_moves"], (accepted.move,))
                self.assertFalse(progress.call_args.args[0].scout_brilliants)
                if confirmed:
                    review, = scan.scout_brilliants
                    self.assertEqual(review.move, offer.move)
                    self.assertIn(review.move, scan.discovered)
                    self.assertEqual(review.score.relative, engine.Cp(860))
                    self.assertIn("Re8+", review.reason)
                    self.assertEqual(review.pv[1], accepted.move)
                else:
                    self.assertFalse(scan.scout_brilliants)
                    self.assertIn(offer.move, scan.ordinary_moves)
                    self.assertIn(offer.move, scan.refuted_offers)

    def test_an_incomplete_rescan_reuses_the_proven_offer_until_there_is_a_refutation(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        lines = (candidate(board, "b4", engine.Cp(875)), candidate(board, "c4", engine.Cp(830)))
        offer = candidate(board, "Bc5 h6", engine.Cp(870))
        after = board.copy()
        after.push(offer.move)
        accepted = candidate(after, "Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Cp(-860))
        proof = review_accepted_sacrifice(board, lines[0], offer, accepted, 330)
        quick = TacticalScan(lines, (*lines, offer), (proof,), scout_name="Berserk 14",
                            scout_moves=frozenset({offer.move}))
        partial = TacticalScan(lines, lines, (), ordinary_moves=frozenset({offer.move}))

        kept = partial.retain_scout_brilliants(board, quick)
        self.assertEqual(kept.scout_brilliants, (proof,))
        self.assertNotIn(offer.move, kept.ordinary_moves)

        refuted = replace(offer, score=engine.PovScore(engine.Cp(-100), board.turn), depth=20)
        controls = tuple(replace(line, depth=20) for line in lines)
        recheck = replace(partial, confirmed=(*controls, refuted))
        result = recheck.retain_scout_brilliants(board, quick)
        self.assertFalse(result.scout_brilliants)
        self.assertIn(offer.move, result.refuted_offers)

    def test_played_grade_can_keep_a_verified_sacrifice_over_an_ordinary_defense(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        reference = candidate(board, "c4", engine.Cp(860))
        offer = candidate(board, "Bc5 h6", engine.Cp(863))
        after = board.copy()
        after.push(offer.move)
        acceptance = candidate(after, "Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Cp(-850))
        proof = review_accepted_sacrifice(board, reference, offer, acceptance, 330)
        normal = review_played_move(board, offer, offer)
        self.assertEqual(normal.label, "Best")
        baseline = (offer, reference)
        report = TacticalScan(baseline, baseline, (proof,), scout_name="Berserk 14",
                              scout_moves=frozenset({offer.move}))
        worker = AnalysisWorker.__new__(AnalysisWorker)
        key = worker._key(board)
        worker._cache = {key: baseline}
        worker._preview_labels = {}
        worker._defense_cache = {(key, False): DefenseReport("", (DefenseOption(normal, "", "", 3),), offer.score)}
        worker._tactical_cache = {(key, False, True, True): report}
        worker._emit = Mock()

        self.assertTrue(worker._grade(Job(1, after), board, offer.move, cached_only=True))
        grade = worker._emit.call_args.args[2]
        self.assertEqual(grade.label, "Brilliant")
        self.assertEqual(grade.pv, proof.pv)

    def test_scout_prefers_the_genuine_queen_offer_to_an_immediate_even_trade(self):
        board = chess.Board()
        for san in "e4 e5 Nf3 d6 Bc4 Bg4 Nc3 g6".split():
            board.push_san(san)
        reference = candidate(board, "d3", engine.Cp(132))
        offer = candidate(board, "Nxe5 dxe5 Qxg4", engine.Cp(150))
        after = board.copy()
        after.push(offer.move)
        exchange = candidate(after, "dxe5 Qxg4 Nc6 Qf3", engine.Cp(-145))
        queen = candidate(after, "Bxd1 Bxf7+ Ke7 Nd5#", engine.Mate(-2))
        acceptances = sacrifice_acceptances(board, offer.move, after)
        self.assertIsNone(review_accepted_sacrifice(board, offer, offer, exchange, acceptances[exchange.move],
                                                   lasting_offer=True))
        stockfish = Mock()
        beyond = Mock()
        beyond.start.return_value.name = "Berserk 14"
        beyond.analyse.side_effect = [(offer, reference), (offer,)]
        stockfish.analyse.side_effect = [(offer, reference), (exchange,), (queen,)]
        result = scan_tactics(stockfish, board, Event(), baseline=(offer, reference), scout=beyond)
        review, = result.scout_brilliants
        self.assertEqual(review.sacrifice.piece, chess.QUEEN)
        self.assertEqual(review.sacrifice.acceptance, "Bxd1")
        self.assertEqual(review.score.relative, engine.Cp(145))
        self.assertEqual(review.pv[1:], queen.pv)

    def test_walking_into_forced_mate_from_non_mate_is_never_graded_good(self):
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3Q2K1 b - - 0 1")
        best = candidate(board, "h6", engine.Cp(-420), depth=17)
        walk_m1 = candidate(board, "Kf8", engine.Mate(-1), depth=17)
        walk_m6 = candidate(board, "f6", engine.Mate(-6), depth=17)
        self.assertEqual(review_played_move(board, best, walk_m1).label, "Blunder")
        self.assertEqual(review_played_move(board, best, walk_m6).label, "Mistake")

    def test_crushing_sacrifice_and_acceptance_mate_distance_are_graded_accurately(self):
        board = chess.Board("6k1/1b4pp/p2q4/3PR1P1/3BQ2P/1PP5/1P1K4/5r2 w - - 1 34")
        best = candidate(board, "b4", engine.Cp(760), depth=18)
        sac = candidate(board, "Bc5 Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Cp(670), depth=18)
        self.assertEqual(review_played_move(board, best, sac).label, "Brilliant")

        # Defense mate reported 1 ply deeper (Mate(-2) for defender -> Mate(+2) after capture) is Mate(+3) from root.
        after = board.copy()
        after.push(sac.move)
        line_m2 = candidate(board, "Bc5 h6", engine.Mate(2), depth=18)
        def_m2 = candidate(after, "Qxc5 Re8+ Rf8 Qe6+ Kh8 Qf7", engine.Mate(-2), depth=18)
        cost = sacrifice_acceptances(board, sac.move, after)[def_m2.move]
        accepted = review_accepted_sacrifice(board, line_m2, line_m2, def_m2, cost)
        self.assertIsNotNone(accepted)
        self.assertEqual(accepted.score.pov(chess.WHITE).mate(), 3)


if __name__ == "__main__":
    unittest.main()
