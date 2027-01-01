"""HTTP request handler factory for Plotato's loopback-only interactive editor server."""

from __future__ import annotations

import hmac
import json
import logging
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from typing import Any

from ._editor_ui import render_editor_html

_LOGGER = logging.getLogger("plotato")
_SOCKET_TIMEOUT_SEC = 10.0


def make_editor_request_handler(session: Any) -> type[BaseHTTPRequestHandler]:
    """Create a ``BaseHTTPRequestHandler`` subclass bound to ``session``."""

    class _EditorRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(_SOCKET_TIMEOUT_SEC)
            except OSError as exc:
                _LOGGER.debug("Failed to set socket timeout: %s", exc)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'",
            )
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _validate_host_header(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            allowed_hosts = {
                f"127.0.0.1:{session.port}",
                f"localhost:{session.port}",
            }
            return host_hdr in allowed_hosts

        def _validate_origin_headers(self) -> bool:
            allowed_origins = {
                f"http://127.0.0.1:{session.port}",
                f"http://localhost:{session.port}",
            }
            origin = self.headers.get("Origin")
            if origin is not None and origin.strip():
                if origin.strip().rstrip("/") not in allowed_origins:
                    return False
            referer = self.headers.get("Referer")
            if referer is not None and referer.strip():
                parsed_ref = urllib.parse.urlsplit(referer.strip())
                ref_origin = f"{parsed_ref.scheme}://{parsed_ref.netloc}"
                if ref_origin not in allowed_origins:
                    return False
            return True

        def _check_host(self) -> bool:
            if not self._validate_host_header():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Host header"})
                return False
            return True

        def _check_api_auth(self) -> bool:
            if not self._check_host():
                return False
            if not self._validate_origin_headers():
                self._send_json(
                    HTTPStatus.FORBIDDEN, {"error": "Invalid Origin or Referer"}
                )
                return False
            provided = self.headers.get("X-Plotato-Token", "")
            if not provided or not hmac.compare_digest(provided, session.token):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Missing or invalid session token"},
                )
                return False
            return True

        def _read_json_body(self) -> dict[str, Any] | None:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"}
                )
                return None
            if length < 0 or length > 4 * 1024 * 1024:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": "Payload too large"},
                )
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON body"}
                )
                return None
            if not isinstance(parsed, dict):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"}
                )
                return None
            return parsed

        def do_GET(self) -> None:
            if not self._check_host():
                return
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path
            if route in ("/", "/index.html"):
                html = render_editor_html(title=session._title)
                self._send_bytes(
                    HTTPStatus.OK,
                    html.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return

            if route == "/api/state":
                if not self._check_api_auth():
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                inc_spec = (qs.get("include_spec") or [""])[0] in (
                    "1",
                    "true",
                    "yes",
                )
                with session._lock:
                    self._send_json(
                        HTTPStatus.OK,
                        session._build_state_payload(include_spec=inc_spec),
                    )
                return

            if route == "/api/status":
                if not self._check_api_auth():
                    return
                with session._lock:
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "alive": True,
                            "revision": session._revision,
                            "external_change": session._has_external_change(),
                        },
                    )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

        def do_POST(self) -> None:
            if not self._check_host():
                return
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path

            if route == "/api/pair":
                if not self._validate_origin_headers():
                    self._send_json(
                        HTTPStatus.FORBIDDEN, {"error": "Invalid Origin or Referer"}
                    )
                    return
                body = self._read_json_body()
                if body is None:
                    return
                with session._lock:
                    tok = session._consume_pair_code(str(body.get("code", "")))
                if tok is None:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "Invalid, expired, or already-used pairing code"},
                    )
                    return
                self._send_json(HTTPStatus.OK, {"token": tok})
                return

            if not self._check_api_auth():
                return
            body = self._read_json_body()
            if body is None:
                return
            inc_spec = bool(body.get("include_spec", False))

            if route == "/api/update":
                with session._lock:
                    try:
                        if "updates" in body and isinstance(body["updates"], list):
                            items = [
                                (
                                    str(it.get("artist_id", "")),
                                    dict(it.get("changes") or {}),
                                )
                                for it in body["updates"]
                                if isinstance(it, dict)
                            ]
                        else:
                            items = [
                                (
                                    str(body.get("artist_id", "")),
                                    dict(body.get("changes") or {}),
                                )
                            ]
                        data = session._apply_updates_transactional(
                            items, include_spec=inc_spec
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, data)
                return

            if route == "/api/diff":
                with session._lock:
                    force_sc = bool(body.get("force_sidecar", False))
                    self._send_json(
                        HTTPStatus.OK,
                        session._current_preview(force_sidecar=force_sc),
                    )
                return

            if route == "/api/save":
                with session._lock:
                    mode = str(body.get("mode", "code"))
                    target_path = body.get("target_path")
                    status, payload = session._save(
                        mode=mode,
                        target_path=(
                            str(target_path) if target_path is not None else None
                        ),
                        include_spec=inc_spec,
                    )
                    self._send_json(status, payload)
                return

            if route == "/api/undo":
                with session._lock:
                    status, payload = session._undo_last_save(include_spec=inc_spec)
                    self._send_json(status, payload)
                return

            if route == "/api/reset":
                with session._lock:
                    self._send_json(
                        HTTPStatus.OK,
                        session._reset_edits(include_spec=inc_spec),
                    )
                return

            if route == "/api/reload":
                with session._lock:
                    try:
                        status, payload = session._reload_from_script(
                            include_spec=inc_spec
                        )
                    except (
                        AttributeError,
                        ImportError,
                        KeyError,
                        NameError,
                        OSError,
                        PermissionError,
                        RuntimeError,
                        SyntaxError,
                        TypeError,
                        ValueError,
                    ) as exc:
                        _LOGGER.debug("Script reload failed: %s", exc)
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
                        )
                        return
                    self._send_json(status, payload)
                return

            if route == "/api/shutdown":
                self._send_json(HTTPStatus.OK, {"shutdown": True})
                threading.Thread(target=session.stop, daemon=True).start()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

    return _EditorRequestHandler
