"""Serve the current analysis session to a browser on a private IPv4 network."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import errno
from hmac import compare_digest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Network
import json
import logging
from pathlib import Path
import re
from secrets import token_urlsafe
import socket
from threading import Thread


DEFAULT_PORT = 8765
MAX_ACTION_BYTES = 64 * 1024
LOGGER = logging.getLogger(__name__)
PRIVATE_NETWORKS = tuple(IPv4Network(network) for network in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
))
PAGE_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}
ART_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp", ".ico": "image/x-icon"}
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


def _private(address: IPv4Address) -> bool:
    return any(address in network for network in PRIVATE_NETWORKS)


def lan_addresses() -> list[str]:
    """List private addresses, preferring the interface on the default route."""
    candidates = []
    with suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        # UDP connect selects a local interface without sending a packet.
        probe.connect(("192.0.2.1", 9))
        candidates.append(probe.getsockname()[0])
    with suppress(OSError):
        candidates.extend(
            info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM)
        )
    return [address for address in dict.fromkeys(candidates) if _private(IPv4Address(address))]


def _assets(directory: Path) -> dict[str, tuple[str, bytes]]:
    pages = {
        name: (content_type, (directory / name).read_bytes())
        for name, content_type in PAGE_TYPES.items()
    }
    pages[""] = pages["index.html"]
    asset_root = directory / "assets"
    for root in (directory, asset_root):
        if not root.is_dir() or root.is_symlink():
            continue
        for asset in root.iterdir():
            content_type = ART_TYPES.get(asset.suffix.lower())
            valid_name = re.fullmatch(r"[a-zA-Z0-9_-]+\.[a-zA-Z]+", asset.name)
            if content_type and valid_name and not asset.is_symlink() and asset.is_file():
                pages[asset.relative_to(directory).as_posix()] = content_type, asset.read_bytes()
    return pages


class _PhoneHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def __init__(self, address, token, pages, snapshot, on_action, on_connect):
        super().__init__(address, _PhoneRequest)
        self.token = token
        self.pages = pages
        self.snapshot = snapshot
        self.on_action = on_action
        self.on_connect = on_connect
        self.pairing_active = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def verify_request(self, request, client_address):
        client = IPv4Address(client_address[0])
        if IPv4Address(self.server_address[0]).is_loopback:
            return client.is_loopback
        return _private(client)


class _PhoneRequest(BaseHTTPRequestHandler):
    timeout = 3

    def log_message(self, *_args):
        # The session link is a credential and should stay out of access logs.
        pass

    def _route(self) -> str | None:
        path, _, _query = self.path.partition("?")
        parts = path.split("/", 3)
        host, port = self.server.server_address
        endpoints = {host, f"{host}:{port}"} if port == 80 else {f"{host}:{port}"}
        if (
            self.server.pairing_active
            and self.headers.get("Host") in endpoints
            and len(parts) == 4
            and parts[1] == "s"
            and parts[2].isascii()
            and compare_digest(parts[2], self.server.token)
        ):
            return parts[3]
        return None

    def _send(self, status: int, content_type: str, data: bytes):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            return False
        return True

    def _json(self, status: int, value: dict):
        data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return self._send(status, "application/json; charset=utf-8", data)

    def _not_found(self):
        self._json(HTTPStatus.NOT_FOUND, {"error": "نشانی اتصال معتبر نیست."})

    def _api_error(self):
        LOGGER.exception("Phone session request failed")
        self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "ارتباط با برنامهٔ کامپیوتر برقرار نشد."})

    def do_GET(self):
        route = self._route()
        if route == "api/state":
            try:
                state = self.server.snapshot()
                sent = self._json(HTTPStatus.OK, state)
                if sent and state and self.server.on_connect is not None:
                    self.server.on_connect()
            except Exception:
                self._api_error()
        elif route in self.server.pages:
            content_type, data = self.server.pages[route]
            self._send(HTTPStatus.OK, content_type, data)
        else:
            self._not_found()

    def do_POST(self):
        if self._route() != "api/action":
            self._not_found()
            return
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "فرمت درخواست معتبر نیست."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length < 1 or length > MAX_ACTION_BYTES:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "اندازهٔ درخواست معتبر نیست."})
            return
        try:
            raw = self.rfile.read(length)
            payload = json.loads(raw)
            if len(raw) != length or not isinstance(payload, dict):
                raise ValueError
        except (OSError, ValueError, RecursionError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "درخواست قابل خواندن نیست."})
            return
        try:
            status, result = self.server.on_action(payload)
            self._json(status, result)
        except Exception:
            self._api_error()


class LanServer:
    """Start pairing on local interfaces and give each pairing a fresh token."""

    def __init__(
        self,
        snapshot: Callable[[], dict],
        on_action: Callable[[dict], tuple[int, dict]],
        *,
        host: str | None = None,
        port: int = DEFAULT_PORT,
        asset_dir: Path | None = None,
        on_connect: Callable[[], None] | None = None,
    ) -> None:
        self._snapshot = snapshot
        self._on_action = on_action
        self._on_connect = on_connect
        self._host = host
        self._port = port
        self._asset_dir = asset_dir if asset_dir is not None else Path(__file__).resolve().parent / "mobile"
        self._bindings: list[tuple[_PhoneHttpServer, str]] = []

    @property
    def url(self) -> str | None:
        return self._bindings[0][1] if self._bindings else None

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(url for _, url in self._bindings)

    @staticmethod
    def _listen(host: str, port: int, options) -> _PhoneHttpServer:
        try:
            return _PhoneHttpServer((host, port), *options)
        except OSError as error:
            busy_port = {errno.EADDRINUSE, errno.EACCES, 10048, 10013}
            if not port or error.errno not in busy_port:
                raise
            return _PhoneHttpServer((host, 0), *options)

    def start(self) -> str:
        if self._bindings:
            return self._bindings[0][1]
        hosts = [self._host] if self._host is not None else lan_addresses()
        if not hosts:
            raise OSError("نشانی IPv4 شبکهٔ محلی پیدا نشد. اتصال کامپیوتر به شبکه را بررسی کنید.")
        for host in hosts:
            address = IPv4Address(host)
            if not (_private(address) or address.is_loopback):
                raise ValueError("اتصال گوشی به یک نشانی IPv4 محلی نیاز دارد.")
        token = token_urlsafe(24)
        pages = _assets(self._asset_dir)
        options = (token, pages, self._snapshot, self._on_action, self._on_connect)
        port = self._port
        failures = []
        for host in hosts:
            try:
                server = self._listen(host, port, options)
            except OSError as error:
                failures.append(error)
                continue
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, name="phone-lan", daemon=True)
            try:
                thread.start()
            except RuntimeError as error:
                server.server_close()
                failures.append(error)
                continue
            bound_port = server.server_address[1]
            if not self._bindings:
                port = bound_port
            self._bindings.append((server, f"http://{host}:{bound_port}/s/{token}/"))
        if not self._bindings:
            raise failures[0]
        return self._bindings[0][1]

    @staticmethod
    def _stop(server: _PhoneHttpServer) -> None:
        try:
            server.shutdown()
        finally:
            server.server_close()

    def close(self) -> None:
        bindings, self._bindings = self._bindings, []
        for server, _ in bindings:
            server.pairing_active = False
        if len(bindings) == 1:
            self._stop(bindings[0][0])
        elif bindings:
            workers = [Thread(target=self._stop, args=(server,), daemon=True) for server, _ in bindings]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
