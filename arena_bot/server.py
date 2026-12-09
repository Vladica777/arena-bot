"""Loopback-only HTTP server for the browser Snake test fixture.

Serves ``browser_lab.html`` at ``/`` and a passive test-metrics sink at ``/metrics``:

* ``GET /``         -> the fixture page (self-contained, no external resources)
* ``POST /metrics`` -> page reports ``{variant,steps,score,alive,running,lastKey,keys}``
* ``GET /metrics``  -> ``{"latest": <last metrics or null>, "count": <posts received>}``

The metrics exist only so a test harness can assert what the page saw. The bot must not
read them for control. There are no endpoints that drive the game.

Run with ``python -m arena_bot.server --port 8765``.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
HTML_PATH = Path(__file__).with_name("browser_lab.html")
MAZE_HTML_PATH = Path(__file__).with_name("browser_maze.html")
MAX_BODY = 4096

_METRIC_TYPES: dict[str, tuple[type, ...]] = {
    "variant": (str,),
    "steps": (int,),
    "score": (int,),
    "alive": (bool,),
    "running": (bool,),
    "lastKey": (str, type(None)),
    "keys": (int,),
}

CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")


class MetricsStore:
    """Thread-safe holder for the latest metrics posted by the page."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._count = 0

    def update(self, metrics: dict[str, Any]) -> None:
        with self._lock:
            self._latest = dict(metrics)
            self._count += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"latest": dict(self._latest) if self._latest is not None else None,
                    "count": self._count}


def validate_metrics(payload: Any) -> dict[str, Any]:
    """Return a sanitized metrics dict or raise ValueError."""
    if not isinstance(payload, dict):
        raise ValueError("metrics must be a JSON object")
    out: dict[str, Any] = {}
    for name, types in _METRIC_TYPES.items():
        if name not in payload:
            raise ValueError(f"missing field: {name}")
        value = payload[name]
        # bool is a subclass of int; keep the int fields strictly numeric.
        if int in types and isinstance(value, bool):
            raise ValueError(f"bad type for {name}")
        if not isinstance(value, types):
            raise ValueError(f"bad type for {name}")
        if isinstance(value, int) and not isinstance(value, bool) and value < 0:
            raise ValueError(f"negative {name}")
        if isinstance(value, str) and len(value) > 64:
            raise ValueError(f"{name} too long")
        out[name] = value
    if out["variant"] not in ("maze", "flow"):
        raise ValueError("variant must be 'maze' or 'flow'")
    for name in ('restartCount','beginCount','totalSteps'):
        if name in payload:
            value=payload[name]
            if type(value) is not int or value<0:
                raise ValueError(f'bad nonnegative integer for {name}')
            out[name]=value
    return out


class LabServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], html: bytes, maze_html: bytes | None = None) -> None:
        self.html = html
        self.pages={'/':html}
        if maze_html is not None:
            self.pages['/maze']=maze_html
        self.store = MetricsStore()
        self.quiet = False
        super().__init__(address, LabHandler)


class LabHandler(BaseHTTPRequestHandler):
    server: LabServer
    server_version = "SnakeVisionLab/1"
    sys_version = ""
    timeout = 10  # seconds; avoids idle connections pinning handler threads

    # -- helpers ---------------------------------------------------------------
    def _drain(self, cap: int = 64 * 1024) -> None:
        """Consume an unread request body so closing the socket doesn't RST the reply."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if 0 < length <= cap:
            self.rfile.read(length)
        elif length > cap:
            self.close_connection = True

    def _send(self, status: int, body: bytes, content_type: str, *,
              head_only: bool = False, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _json(self, status: int, obj: Any, *, head_only: bool = False,
              extra: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8",
                   head_only=head_only, extra=extra)

    def _path(self) -> str:
        return self.path.split("?", 1)[0].split("#", 1)[0]

    def _allowed(self, path: str) -> str | None:
        if path in self.server.pages:
            return 'GET, HEAD'
        return 'GET, HEAD, POST' if path=='/metrics' else None

    def _get(self, head_only: bool) -> None:
        self._drain()
        path = self._path()
        if path in self.server.pages:
            self._send(HTTPStatus.OK, self.server.pages[path], "text/html; charset=utf-8",
                       head_only=head_only, extra={"Content-Security-Policy": CSP})
        elif path == "/metrics":
            self._json(HTTPStatus.OK, self.server.store.snapshot(), head_only=head_only)
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"}, head_only=head_only)

    def _method_not_allowed(self) -> None:
        self._drain()
        allowed = self._allowed(self._path())
        if allowed is None:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        else:
            self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed"},
                       extra={"Allow": allowed})

    # -- verbs -----------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        self._get(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._get(head_only=True)

    def do_POST(self) -> None:  # noqa: N802
        if self._path() != "/metrics":
            self._method_not_allowed()
            return
        ctype = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._drain()
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "expected application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.close_connection = True
            self._json(HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length required"})
            return
        if length < 0 or length > MAX_BODY:
            self._drain()
            self.close_connection = True
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body too large"})
            return
        raw = self.rfile.read(length)
        try:
            metrics = validate_metrics(json.loads(raw.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self.server.store.update(metrics)
        self._json(HTTPStatus.OK, {"ok": True})

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.server.quiet:
            super().log_message(format, *args)


def _loopback_host(host: str) -> str:
    """Return an IPv4 loopback address for ``host`` or raise ValueError."""
    if host == "localhost":
        return DEFAULT_HOST
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if not isinstance(addr, ipaddress.IPv4Address) or not addr.is_loopback:
        raise ValueError(f"refusing to bind {host!r}; only IPv4 loopback (127.0.0.1) is allowed")
    return str(addr)


def make_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *,
                html_path: Path = HTML_PATH, maze_html_path: Path | None = MAZE_HTML_PATH, quiet: bool = False) -> LabServer:
    """Create (but do not start) the fixture server. ``port=0`` picks a free port."""
    maze_html=Path(maze_html_path).read_bytes() if maze_html_path is not None and Path(maze_html_path).exists() else None
    srv = LabServer((_loopback_host(host), port), Path(html_path).read_bytes(),maze_html)
    srv.quiet = quiet
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve the local Snake Vision Lab fixture.")
    ap.add_argument("--host", default=DEFAULT_HOST, help="loopback address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--quiet", action="store_true", help="suppress request logging")
    args = ap.parse_args(argv)
    try:
        srv = make_server(args.host, args.port, quiet=args.quiet)
    except ValueError as exc:
        ap.error(str(exc))
    host, port = srv.server_address[:2]
    print(f"Snake Vision Lab fixture on http://{host}:{port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
