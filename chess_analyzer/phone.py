"""Exchange published board state and actions with the LAN request threads."""

from concurrent.futures import Future
import logging
from queue import Empty, Full, Queue
from threading import Lock


LOGGER = logging.getLogger(__name__)


class PhoneBridge:
    def __init__(self):
        self._actions = Queue(maxsize=16)
        self._lock = Lock()
        self._state = {}
        self._closed = False

    def publish(self, state):
        with self._lock:
            self._state = state

    def snapshot(self):
        with self._lock:
            return self._state

    def request(self, payload):
        future = Future()
        with self._lock:
            if self._closed:
                return 503, {"error": "اشتراک‌گذاری صفحه متوقف شده است."}
            try:
                self._actions.put_nowait((payload, future))
            except Full:
                return 429, {"error": "چند درخواست در صف هستند. دوباره تلاش کنید."}

        try:
            return future.result(timeout=3)
        except TimeoutError:
            future.cancel()
            return 503, {"error": "کامپیوتر هنوز پاسخ نداده است. وضعیت صفحه را دوباره بررسی کنید."}

    def process_actions(self, apply_action):
        for _ in range(8):
            try:
                payload, future = self._actions.get_nowait()
            except Empty:
                break
            if future.set_running_or_notify_cancel():
                try:
                    response = apply_action(payload)
                except Exception:
                    LOGGER.exception("Could not apply phone action")
                    response = 500, {"error": "انجام درخواست روی کامپیوتر ممکن نشد."}
                future.set_result(response)

    def close(self):
        with self._lock:
            self._closed = True
            while True:
                try:
                    _, future = self._actions.get_nowait()
                except Empty:
                    break
                if future.set_running_or_notify_cancel():
                    future.set_result((503, {"error": "اشتراک‌گذاری صفحه متوقف شده است."}))
