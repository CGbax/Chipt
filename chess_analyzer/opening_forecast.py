"""Use idle opening time to analyse the likely position when book play ends."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import chess.engine

from .check_pressure import INITIATIVE_PLAN
from .coach import MIN_REVIEW_DEPTH
from .engine import AnalysisInterrupted, EngineSession
from .initiative_book import book_exit, opening_lines
from .style_search import search_plan


def position_key(board):
    epd = board.epd(en_passant="legal")
    return epd, board.chess960, board.halfmove_clock >= 4 and board.is_repetition(2)


class OpeningForecast:
    def __init__(self, root):
        self.engine = EngineSession(root, repeatable=True, background=True)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="opening-forecast")
        self.lock = Lock()
        self.control = Lock()
        self.results = OrderedDict()
        self.target = self.future = self.cancelled = None
        self.closed = False

    def lookup(self, board):
        key = position_key(board)
        with self.lock:
            return self.results.get(key)

    def prepare(self, board, white_opening, black_opening):
        current = position_key(board)
        exit_board = book_exit(board, white_opening, black_opening)
        key = position_key(exit_board) if exit_board is not None else None
        # Serialize changing the target with interrupting the previous UCI
        # command. The new job must not be submitted before that interrupt.
        with self.control:
            with self.lock:
                if self.closed or self.target == current or self.target == key:
                    return
                cached = self.results.get(key)
            self._cancel_target()
            if key is None:
                return
            if cached and cached[1] is not None:
                return
            with self.lock:
                self.target, self.cancelled = key, Event()
                self.future = self.pool.submit(self._analyse, exit_board, key, self.cancelled)

    def _save(self, key, cancelled, lines, report):
        with self.lock:
            if self.target == key and self.cancelled is cancelled and not cancelled.is_set():
                self.results[key] = (lines, report)
                self.results.move_to_end(key)
                if len(self.results) > 8:
                    self.results.popitem(last=False)

    def _analyse(self, board, key, cancelled):
        try:
            lines = tuple(self.engine.analyse(board, depth=17, multipv=4, time_limit=1.6, cancel_event=cancelled))
            if not lines or min(item.depth for item in lines) < MIN_REVIEW_DEPTH:
                return
            self._save(key, cancelled, lines, None)
            book_roots = tuple(item.move for item in opening_lines(board))
            report = search_plan(self.engine, None, board, lines, INITIATIVE_PLAN, cancelled, book_roots=book_roots)
            self._save(key, cancelled, lines, report)
        except (AnalysisInterrupted, OSError, RuntimeError, ValueError, chess.engine.EngineError):
            # A prediction is optional; the live board has its own engine
            # and never waits on or displays errors from a hypothetical line.
            return

    def cancel(self):
        with self.control:
            self._cancel_target()

    def _cancel_target(self):
        with self.lock:
            event, future = self.cancelled, self.future
            self.target = self.cancelled = None
        if event is not None:
            event.set()
            future.cancel()
            self.engine.interrupt()

    def close(self):
        with self.control:
            with self.lock:
                if self.closed:
                    return
                self.closed = True
            self._cancel_target()
            with self.lock:
                # Close after the interrupted UCI command consumes bestmove.
                self.future = self.pool.submit(self.engine.close)
            self.pool.shutdown(wait=False)

    def is_alive(self):
        with self.lock:
            return self.future is not None and not self.future.done()
