from __future__ import annotations

import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

_ASSETS = {
    "/": ("dashboard.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}


def read_events(path: Path, offset: int, limit: int = 2000) -> dict[str, Any]:
    if offset < 0 or limit < 1:
        raise ValueError("Invalid event offset or limit")
    events = []
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            reset = offset > size
            stream.seek(0 if reset else offset)
            for _ in range(limit):
                start = stream.tell()
                line = stream.readline()
                if not line.endswith(b"\n"):
                    stream.seek(start)
                    break
                try:
                    event = json.loads(line, parse_constant=_invalid_constant, parse_float=_finite_float)
                except (ValueError, RecursionError):
                    continue
                if isinstance(event, dict) and event.get("kind") in ("step", "epoch"):
                    events.append(event)
            return {"offset": stream.tell(), "reset": reset, "events": events}
    except FileNotFoundError:
        return {"offset": 0, "reset": offset != 0, "events": []}


def _invalid_constant(token: str) -> None:
    raise ValueError(f"Invalid numeric constant {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Event value is outside the finite floating-point range")
    return value


def create_server(log_path: str | Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    path = Path(log_path)

    class DashboardHandler(BaseHTTPRequestHandler):
        def _respond(self, status: HTTPStatus, mime: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
            )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            request = urlsplit(self.path)
            if request.path == "/api/events":
                try:
                    offset = int(parse_qs(request.query).get("offset", ["0"])[0])
                    payload = read_events(path, offset)
                    body = json.dumps(payload, allow_nan=False).encode()
                except ValueError:
                    self._respond(HTTPStatus.BAD_REQUEST, "text/plain", b"Invalid events request")
                    return
                except OSError:
                    self._respond(HTTPStatus.SERVICE_UNAVAILABLE, "text/plain", b"Could not read training log")
                    return
                self._respond(HTTPStatus.OK, "application/json", body)
            elif request.path in _ASSETS:
                filename, mime = _ASSETS[request.path]
                self._respond(HTTPStatus.OK, mime, files("neutrino").joinpath("static", filename).read_bytes())
            else:
                self._respond(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), DashboardHandler)


def serve_dashboard(log_path: str | Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    with create_server(log_path, host, port) as server:
        print(f"Neutrino dashboard at http://{host}:{server.server_port}", flush=True)
        server.serve_forever()
