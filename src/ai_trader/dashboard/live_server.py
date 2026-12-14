"""Local, read-only web viewer for the live training files (M6 extension, D-095).

``python -m ai_trader dashboard --live`` serves one page on ``http://127.0.0.1:<port>``.

- Loopback only: the server refuses any other bind address, and every request whose
  ``Host`` header is not a loopback name is refused (stops DNS-rebinding pages).
- GET and HEAD only. There is no POST, no upload, no form and nothing that trades.
  It reads the live files under the runs folder and never writes anything.
- The page loads no outside resources (strict Content-Security-Policy, own files only).
- Run ids are matched against the runs found on disk; a path in a request is never
  opened directly.

Everything it shows is SIMULATED (a backtest on past data).
"""

from __future__ import annotations

import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ai_trader.dashboard import live_log, search_view

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8765
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
STATIC = {
    "/": ("live.html", "text/html; charset=utf-8"),
    "/live.js": ("live.js", "text/javascript; charset=utf-8"),
    "/live.css": ("live.css", "text/css; charset=utf-8"),
}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class LiveServerError(RuntimeError):
    """The viewer cannot start safely."""


def static_file(name: str) -> bytes:
    return resources.files("ai_trader.dashboard").joinpath("static", name).read_bytes()


def _host_ok(host_header: str | None) -> bool:
    if not host_header:
        return False
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8765
        host = host[1:].split("]", 1)[0]
    elif host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host in LOOPBACK_HOSTS


def make_handler(root: Path, reports: Path | None = None) -> type[BaseHTTPRequestHandler]:
    root = root.resolve()
    reports = reports.resolve() if reports is not None else None

    class Handler(BaseHTTPRequestHandler):
        server_version = "ai-trader-live-viewer"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("viewer: " + format, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, data: Any) -> None:
            body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def do_HEAD(self) -> None:  # noqa: N802
            self.do_GET()

        def do_GET(self) -> None:  # noqa: N802
            if not _host_ok(self.headers.get("Host")):
                logger.warning("viewer: refused request with Host %r",
                               self.headers.get("Host"))
                self._json(HTTPStatus.FORBIDDEN, {"error": "local access only"})
                return
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if url.path in STATIC:
                name, ctype = STATIC[url.path]
                self._send(HTTPStatus.OK, static_file(name), ctype)
                return
            try:
                data = self._api(url.path, query)
            except live_log.LiveLogError as exc:
                self._json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            if data is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            self._json(HTTPStatus.OK, data)

        def _api(self, path: str, query: dict[str, list[str]]) -> Any:
            run_id = (query.get("id") or [""])[0]
            if path == "/api/runs":
                return {"label": live_log.SIMULATED, "root_name": root.name,
                        "runs": [{"id": r.run_id, "status": r.status}
                                 for r in live_log.find_runs(root)]}
            if path == "/api/search":
                return search_view.load_overview(reports, root)
            if path == "/api/run":
                return live_log.load_run(root, run_id)
            if path == "/api/prices":
                return live_log.load_prices(root, run_id)
            if path == "/api/check":
                return live_log.load_check(root, run_id, (query.get("which") or [""])[0])
            return None

    return Handler


def make_server(root: Path, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                reports: Path | None = None) -> ThreadingHTTPServer:
    """The viewer server (not started). Refuses any address that is not loopback."""
    if host not in LOOPBACK_HOSTS:
        logger.error("viewer must listen on this computer only, not %s", host)
        raise LiveServerError(f"refused bind address {host!r}: loopback only "
                              "(127.0.0.1, localhost or ::1)")
    if not root.is_dir():
        logger.error("runs folder not found: %s", root)
        raise LiveServerError(f"runs folder not found: {root}")
    cls = ThreadingHTTPServer
    if ":" in host:
        import socket  # noqa: PLC0415

        class V6(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        cls = V6
    server = cls((host, port), make_handler(root, reports))
    server.daemon_threads = True
    return server


def serve(root: Path, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          reports: Path | None = None) -> None:
    server = make_server(root, host, port, reports)
    shown = f"[{host}]" if ":" in host else host
    print(f"Live training dashboard: http://{shown}:{server.server_address[1]}/")
    print(f"Reading live files under: {root}")
    if reports is not None:
        print(f"Reading the search results under: {reports / 'search'}")
    print("SIMULATED results only. Read-only. Press Ctrl+C to stop the viewer "
          "(training is not affected).")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("Viewer stopped.")
    finally:
        server.server_close()
