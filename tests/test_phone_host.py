"""The paired web session works independently of the desktop window."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import chess

from chess_analyzer.engine import _engine_candidates
from chess_analyzer.session import AnalysisSession


def action(url, payload):
    req = Request(url + "api/action", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


class PhoneHostTests(unittest.TestCase):
    def test_pairing_callback_requires_the_valid_session_and_phone_can_end_it(self):
        with patch("chess_analyzer.session.AnalysisWorker") as worker:
            worker.return_value.events = SimpleQueue()
            session = AnalysisSession(".", phone_only=True)
            session._position_changed()
            connected = Event()
            url, = session.start_phone(connected=connected.set, host="127.0.0.1", port=0)
            try:
                invalid = url.split("/s/", 1)[0] + "/s/invalid/api/state"
                with self.assertRaises(HTTPError) as response:
                    urlopen(invalid, timeout=3)
                response.exception.close()
                self.assertEqual(response.exception.code, 404)
                self.assertFalse(connected.is_set())
                with urlopen(url + "api/state", timeout=3) as response:
                    state = json.load(response)
                self.assertTrue(connected.wait(1))
                self.assertTrue(state["phone_only"])
                self.assertFalse(state["host_stopping"])
                self.assertNotIn("api_key", state)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    def apply(name, **args):
                        payload = {"action": name, "revision": session.revision, **args}
                        pending = pool.submit(action, url, payload)
                        until = monotonic() + 3
                        while not pending.done() and monotonic() < until:
                            session.poll()
                            sleep(0.005)
                        return pending.result(timeout=1)

                    code, response = apply("load_pgn", position="1. e4 e5 2. Nf3 *")
                    self.assertEqual(code, 200)
                    self.assertTrue(response["state"]["can_redo"])
                    self.assertEqual(apply("redo")[0], 200)
                    self.assertEqual(session.board.peek(), chess.Move.from_uci("e2e4"))
                    self.assertEqual(apply("load_fen", position="broken")[0], 422)
                    self.assertEqual(apply("load_fen", position=chess.STARTING_FEN)[0], 200)
                    self.assertFalse(session.board.move_stack)
                    self.assertEqual(apply("stop_host")[0], 200)
                    self.assertTrue(session.phone_bridge.snapshot()["host_stopping"])
                    self.assertEqual(apply("reset")[0], 503)
            finally:
                session.close()
            self.assertIsNone(session.phone_server)

    def test_the_phone_launcher_is_never_started_as_a_chess_engine(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("Stockfish Studio.exe", "Stockfish Phone.exe", "stockfish-avx2.exe"):
                (root / name).touch()
            with patch("chess_analyzer.engine._is_executable", return_value=True):
                candidates = _engine_candidates(root)
            self.assertEqual(candidates, [root / "stockfish-avx2.exe"])

    def test_desktop_pairing_does_not_expose_host_shutdown(self):
        with patch("chess_analyzer.session.AnalysisWorker"):
            session = AnalysisSession(".")
            session._position_changed()
            self.assertEqual(session._apply_phone_action({"action":"stop_host", "revision": session.revision})[0], 422)
            self.assertIsNone(session.stop_at)
            session.close()
