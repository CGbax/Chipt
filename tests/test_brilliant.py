"""Cloud nominations require independent, board-specific sacrifice evidence."""

from dataclasses import replace
from io import BytesIO
import json
from queue import SimpleQueue
from threading import Event
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import chess
import chess.engine

from chess_analyzer.brilliant import (BrilliantError, BrilliantJob, BrilliantResult, ENDPOINT, _offer_map,
                                      request_moves, verify_candidates)
from chess_analyzer.engine import AnalysisInterrupted, Candidate
from chess_analyzer.session import AnalysisSession, CHATGPT_SOURCE


OPERA = "e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5"


def position():
    board = chess.Board()
    for san in OPERA.split():
        board.push_san(san)
    return board


def candidate(board, sans, cp, depth=18):
    after = board.copy()
    pv = tuple(after.push_san(san) for san in sans.split())
    return Candidate(pv[0], chess.engine.PovScore(chess.engine.Cp(cp), board.turn), pv, depth)


def reply_text(moves):
    return json.dumps({
        "status": "completed", "output": [
            {"type": "reasoning", "id": "test"},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": json.dumps({"moves": moves})},
            ]},
        ],
    }).encode()


def case():
    board = position()
    offer = candidate(board, "Nxb5 Qb4+ Qxb4 Bxb4+ c3", 530)
    other = candidate(board, "Bxf6", 145)
    third = candidate(board, "Bxb5", 26)
    after = board.copy()
    after.push(offer.move)
    accept = candidate(after, "cxb5 Bxb5+ Kd8 O-O-O+ Kc8 Rd3 Qc7 Rc3 Bc5 Bxf6 gxf6 Qd5", -590)
    job = BrilliantJob(3, board, "test-credential", "test-model", (offer, other, third), (other,))
    offers = _offer_map(board, tuple(board.legal_moves), job.cancelled)
    return job, offer, other, accept, offers


class BrilliantTests(unittest.TestCase):
    def test_request_contains_only_board_and_engine_evidence_and_checks_uci(self):
        job, offer, other, _, offers = case()
        job.allowed = frozenset((offer.move,))
        provider = Mock()
        provider.open.return_value = BytesIO(reply_text(["x1x2", other.move.uci(), offer.move.uci(), offer.move.uci()]))
        with patch("chess_analyzer.brilliant.build_opener", return_value=provider):
            result = request_moves(job, offers)
        self.assertEqual(result, (offer.move,))
        request = provider.open.call_args.args[0]
        self.assertEqual(request.full_url, ENDPOINT)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-credential")
        payload = json.loads(request.data)
        self.assertFalse(payload["store"])
        self.assertTrue(payload["text"]["format"]["strict"])
        data = json.loads(payload["input"])
        self.assertEqual(data["fen"], job.board.fen())
        self.assertEqual(data["allowed_uci"], [offer.move.uci()])
        self.assertTrue(data["stockfish"] and data["berserk"])
        self.assertNotIn(job.key, request.data.decode())
        self.assertNotIn(job.key, repr(job))

    def test_http_failure_incomplete_response_and_cancellation(self):
        job, _, _, _, offers = case()
        provider = Mock()
        with patch("chess_analyzer.brilliant.build_opener", return_value=provider):
            provider.open.side_effect = HTTPError(ENDPOINT, 401, job.key, {}, BytesIO(b""))
            with self.assertRaises(BrilliantError) as error:
                request_moves(job, offers)
            self.assertNotIn(job.key, str(error.exception))
            provider.open.side_effect = None
            provider.open.return_value = BytesIO(b'{"status":"incomplete","output":[]}')
            with self.assertRaises(BrilliantError):
                request_moves(job, offers)
            job.cancelled.set()
            with self.assertRaises(AnalysisInterrupted):
                request_moves(job, offers)
        self.assertEqual(provider.open.call_count, 2)

    def test_only_a_verified_brilliant_survives_the_strongest_acceptance(self):
        job, offer, other, accept, offers = case()
        engine = Mock()
        engine.analyse.side_effect = [job.baseline, (offer, other), (accept,)]
        review = verify_candidates(engine, job, (offer.move,), offers)
        self.assertEqual(review.label, "Brilliant")
        self.assertEqual(review.sacrifice.acceptance, "cxb5")
        self.assertEqual(review.pv, (offer.move, *accept.pv))
        calls = engine.analyse.call_args_list
        self.assertNotIn("root_moves", calls[0].kwargs)
        self.assertEqual(calls[1].kwargs["root_moves"], (other.move, offer.move))
        self.assertEqual(set(calls[2].kwargs["root_moves"]), set(offers[offer.move]))
        engine.analyse.side_effect = [job.baseline, (offer, other),
                                      (replace(accept, score=chess.engine.PovScore(chess.engine.Cp(-230), job.board.turn)),)]
        self.assertIsNone(verify_candidates(engine, job, (offer.move,), offers))
        engine.analyse.reset_mock()
        self.assertIsNone(verify_candidates(engine, job, (job.board.parse_san("a3"),), offers))
        engine.analyse.assert_not_called()

    def test_request_does_not_replace_local_job_and_old_results_cannot_reappear(self):
        job, offer, other, accept, offers = case()
        engine = Mock()
        engine.analyse.side_effect = [job.baseline, (offer, other), (accept,)]
        review = verify_candidates(engine, job, (offer.move,), offers)
        cloud = Mock()
        cloud.results = SimpleQueue()
        with patch("chess_analyzer.session.AnalysisWorker") as local, patch(
                "chess_analyzer.session.BrilliantWorker", return_value=cloud):
            local.return_value.events = SimpleQueue()
            session = AnalysisSession(".")
            session._install_main_line(job.board.root(), tuple(job.board.move_stack), "test")
            for _ in job.board.move_stack:
                session._redo()
            session.lines = job.baseline
            session.analysis_status = "ready"
            session.api_key = job.key
            before = local.return_value.submit.call_count

            self.assertIsNone(session.search_brilliant())
            self.assertIsNone(session.search_brilliant())
            self.assertEqual(local.return_value.submit.call_count, before)
            cloud.submit.assert_called_once()
            request_id = cloud.submit.call_args.args[0].request_id
            cloud.results.put((request_id, BrilliantResult("found", "confirmed", review)))
            session.poll()
            card, = [c for c in session.display_moves if CHATGPT_SOURCE in c.sources]
            self.assertEqual(card.review.label, "Brilliant")
            self.assertEqual(len([r for r in session.card_rows if r["uci"] == offer.move.uci()]), 1)

            session._play(offer.move)
            self.assertEqual(session.played_review.label, "Brilliant")
            self.assertEqual(local.return_value.submit.call_args.args[0].verified_played.move, offer.move)
            cloud.results.put((request_id, BrilliantResult("found", "late", review)))
            session.poll()
            self.assertIsNone(session.api_result.review)
            self.assertFalse(any(CHATGPT_SOURCE in c.sources for c in session.display_moves))
            session.close()
