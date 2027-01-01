"""Loopback-only HTTP server and session lifecycle for Plotato's interactive figure editor."""

from __future__ import annotations

import copy
import hmac
import json
import logging
import os
import secrets
import subprocess
import tempfile
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger("plotato")

from ._editor_apply import (
    apply_artist_changes_to_figure,
    ensure_tracked_artists_for_editor,
    serialize_editor_artists,
)
from ._editor_capture import TrackedArtist, edit_mode
from ._editor_rewrite import plan_rewrites
from ._editor_ui import render_editor_html


class _LoopbackThreadingServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``path`` using a same-directory temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".plotato_edit_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError as exc:
            _LOGGER.debug("Failed to remove temporary editor file %s: %s", tmp_name, exc)
        raise


class EditorSession:
    """Loopback-only local web editor session bound to a live :class:`plotato.Figure`.

    Parameters
    ----------
    fig : Figure
        Live figure instance to inspect and mutate interactively.
    script_path : str or Path, optional
        Optional fallback user script path used when no provenance was captured
        during figure creation.
    host : str, default "127.0.0.1"
        Bind address; strictly restricted to ``"127.0.0.1"`` for loopback safety.
    port : int, default 0
        TCP port to bind (``0`` picks an ephemeral free port automatically).
    title : str, default "Plotato Studio Editor"
        Browser tab title displayed in the studio shell.
    """

    def __init__(
        self,
        fig: Any,
        *,
        script_path: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        title: str = "Plotato Studio Editor",
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError(
                f"Editor server must bind strictly to loopback 127.0.0.1, got {host!r}"
            )
        self._fig = fig
        self._host = host
        self._requested_port = int(port)
        self._title = str(title)
        self._token = secrets.token_urlsafe(24)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._server: _LoopbackThreadingServer | None = None
        self._thread: threading.Thread | None = None
        self._gpui_proc: subprocess.Popen[bytes] | None = None
        self._backend: str = "headless"
        self._revision: int = 0

        ensure_tracked_artists_for_editor(self._fig)
        self._initial_spec_json: str = self._fig.to_json()
        self._initial_props: dict[str, dict[str, Any]] = {
            aid: copy.deepcopy(rec.props)
            for aid, rec in getattr(self._fig, "_tracked_artists", {}).items()
        }
        self._pending_changes: dict[str, dict[str, Any]] = {}
        self._undo_stack: list[list[tuple[Path, bool, bytes]]] = []

        self._allowed_source_files: set[Path] = set()
        self._allowed_sidecar_files: set[Path] = set()
        self._primary_script: Path | None = None
        self._default_sidecar: Path | None = None
        self._tracked_mtimes: dict[Path, int] = {}

        self._init_allowlist(script_path)

    def _init_allowlist(self, script_path: str | Path | None) -> None:
        """Build the strict file-path allowlist from captured provenance and optional script path."""
        tracked: dict[str, TrackedArtist] = getattr(self._fig, "_tracked_artists", {})
        candidates: list[Path] = []
        for rec in tracked.values():
            if rec.provenance is not None and rec.provenance.file_path:
                raw = rec.provenance.file_path
                if not (raw.startswith("<") and raw.endswith(">")):
                    p = Path(raw).resolve()
                    if p.is_file():
                        candidates.append(p)
        if script_path is not None:
            sp = Path(script_path).resolve()
            if sp.is_file():
                candidates.append(sp)

        for p in candidates:
            self._allowed_source_files.add(p)
            self._allowed_sidecar_files.add(p.with_suffix(".tweaks.json").resolve())
            if self._primary_script is None:
                self._primary_script = p

        if self._primary_script is not None:
            self._default_sidecar = self._primary_script.with_suffix(".tweaks.json").resolve()
            self._allowed_sidecar_files.add(self._default_sidecar)
        elif script_path is not None:
            sp = Path(script_path).resolve()
            self._default_sidecar = sp.with_suffix(".tweaks.json").resolve()
            self._allowed_sidecar_files.add(self._default_sidecar)

        self._refresh_mtimes()

    def _refresh_mtimes(self) -> None:
        self._tracked_mtimes.clear()
        for p in self._allowed_source_files:
            try:
                self._tracked_mtimes[p] = p.stat().st_mtime_ns
            except OSError as exc:
                _LOGGER.debug("Failed to stat source file %s: %s", p, exc)

    def _has_external_change(self) -> bool:
        for p, prev_mtime in self._tracked_mtimes.items():
            try:
                if p.stat().st_mtime_ns != prev_mtime:
                    return True
            except OSError as exc:
                _LOGGER.debug("Failed to check mtime for %s: %s", p, exc)
        return False

    def _is_path_allowed(self, raw_path: str | Path, *, allow_source: bool = True, allow_sidecar: bool = True) -> Path | None:
        """Resolve ``raw_path`` and return it only if it is in the strict allowlist."""
        try:
            resolved = Path(raw_path).resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            return None
        if allow_source and resolved in self._allowed_source_files:
            return resolved
        if allow_sidecar and resolved in self._allowed_sidecar_files:
            return resolved
        return None

    @property
    def token(self) -> str:
        """Return the per-session cryptographic authentication token."""
        return self._token

    @property
    def port(self) -> int:
        """Return the bound loopback TCP port, or ``0`` before :meth:`start`."""
        if self._server is None:
            return 0
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        """Return the loopback base URL without query token."""
        return f"http://{self._host}:{self.port}"

    @property
    def url(self) -> str:
        """Return the authenticated loopback studio URL including session token."""
        return f"{self.base_url}/?token={urllib.parse.quote(self._token, safe='')}"

    @property
    def is_running(self) -> bool:
        """Return ``True`` while the background HTTP server thread is alive."""
        return self._server is not None and not self._stop_event.is_set()

    @property
    def backend(self) -> str:
        """Return the active interactive editor frontend (``"gpui"``, ``"web"``, or ``"headless"``)."""
        return self._backend

    def attach_gpui_process(self, proc: subprocess.Popen[bytes]) -> None:
        """Attach a native GPUI viewer subprocess to this editor session lifecycle."""
        self._gpui_proc = proc
        self._backend = "gpui"

    def _current_preview(self, *, force_sidecar: bool = False) -> dict[str, Any]:
        tracked = getattr(self._fig, "_tracked_artists", {})
        plan = plan_rewrites(
            tracked,
            self._pending_changes,
            default_sidecar_path=self._default_sidecar,
            force_sidecar=force_sidecar,
        )
        return plan.to_preview_dict()

    def _build_state_payload(self, *, include_spec: bool = False) -> dict[str, Any]:
        layout_doc = json.loads(self._fig.layout_json())
        svg = "" if include_spec else self._fig.to_svg()
        artists = serialize_editor_artists(self._fig, layout_doc=layout_doc)
        payload: dict[str, Any] = {
            "svg": svg,
            "layout": layout_doc,
            "artists": artists,
            "dirty_changes": copy.deepcopy(self._pending_changes),
            "preview": self._current_preview(),
            "can_undo": bool(self._undo_stack),
            "undo_depth": len(self._undo_stack),
            "script_name": self._primary_script.name if self._primary_script else "",
            "sidecar_name": self._default_sidecar.name if self._default_sidecar else "",
            "source_files": [str(p) for p in sorted(self._allowed_source_files)],
            "sidecar_path": str(self._default_sidecar) if self._default_sidecar else None,
            "external_change": self._has_external_change(),
            "revision": self._revision,
        }
        if include_spec:
            payload["spec_json"] = self._fig.to_json()
        return payload

    def _apply_update(
        self,
        artist_id: str,
        changes: dict[str, Any],
        *,
        include_spec: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(artist_id, str) or not artist_id:
            raise ValueError("artist_id must be a non-empty string")
        if not isinstance(changes, dict) or not changes:
            raise ValueError("changes must be a non-empty dict")
        ok = apply_artist_changes_to_figure(self._fig, artist_id, changes)
        if not ok:
            raise ValueError(f"Unable to apply changes to artist {artist_id!r}")
        bucket = self._pending_changes.setdefault(artist_id, {})
        bucket.update(changes)
        self._revision += 1
        return self._build_state_payload(include_spec=include_spec)

    def _reset_edits(self, *, include_spec: bool = False) -> dict[str, Any]:
        self._fig._restore_spec_json(self._initial_spec_json)
        tracked = getattr(self._fig, "_tracked_artists", {})
        for aid, props in self._initial_props.items():
            if aid in tracked:
                tracked[aid].props = copy.deepcopy(props)
        self._pending_changes.clear()
        self._revision += 1
        return self._build_state_payload(include_spec=include_spec)

    def _save(
        self,
        *,
        mode: str = "code",
        target_path: str | None = None,
        include_spec: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        force_sidecar = str(mode).strip().lower() == "sidecar"
        sidecar_override: Path | None = self._default_sidecar
        if target_path is not None:
            resolved = self._is_path_allowed(
                target_path,
                allow_source=(not force_sidecar),
                allow_sidecar=True,
            )
            if resolved is None:
                return (
                    HTTPStatus.FORBIDDEN,
                    {"error": "Target path is outside the allowed session files"},
                )
            if resolved in self._allowed_sidecar_files:
                sidecar_override = resolved

        tracked = getattr(self._fig, "_tracked_artists", {})
        plan = plan_rewrites(
            tracked,
            self._pending_changes,
            default_sidecar_path=sidecar_override,
            force_sidecar=force_sidecar,
        )

        # Verify every destination path against the strict allowlist before writing a single byte
        for sp in plan.source_rewrites:
            if self._is_path_allowed(sp, allow_source=True, allow_sidecar=False) is None:
                return (
                    HTTPStatus.FORBIDDEN,
                    {"error": f"Source file is not in allowlist: {sp.name}"},
                )
        if plan.sidecar_path is not None and plan.sidecar_updated:
            if self._is_path_allowed(plan.sidecar_path, allow_source=False, allow_sidecar=True) is None:
                return (
                    HTTPStatus.FORBIDDEN,
                    {"error": f"Sidecar file is not in allowlist: {plan.sidecar_path.name}"},
                )

        undo_frame: list[tuple[Path, bool, bytes]] = []
        saved_files: list[str] = []
        sidecar_files: list[str] = []

        for sp, rw in plan.source_rewrites.items():
            if not rw.unified_diff:
                continue
            existed = sp.is_file()
            prior = sp.read_bytes() if existed else b""
            undo_frame.append((sp, existed, prior))
            _atomic_write_text(sp, rw.updated_text)
            saved_files.append(sp.name)

        if plan.sidecar_path is not None and plan.sidecar_diff:
            sc_p = plan.sidecar_path
            existed = sc_p.is_file()
            prior = sc_p.read_bytes() if existed else b""
            undo_frame.append((sc_p, existed, prior))
            _atomic_write_text(sc_p, plan.sidecar_updated)
            sidecar_files.append(sc_p.name)

        if undo_frame:
            self._undo_stack.append(undo_frame)
            self._initial_spec_json = self._fig.to_json()
            self._initial_props = {
                aid: copy.deepcopy(rec.props)
                for aid, rec in getattr(self._fig, "_tracked_artists", {}).items()
            }
            self._pending_changes.clear()
            self._refresh_mtimes()
            self._revision += 1

        payload = self._build_state_payload(include_spec=include_spec)
        payload.update(
            {
                "saved_files": saved_files,
                "sidecar_files": sidecar_files,
                "diagnostics": [d.to_dict() for d in plan.diagnostics],
                "diff": plan.to_preview_dict(),
            }
        )
        return (HTTPStatus.OK, payload)

    def _undo_last_save(self, *, include_spec: bool = False) -> tuple[int, dict[str, Any]]:
        if not self._undo_stack:
            return (HTTPStatus.BAD_REQUEST, {"error": "No saved changes to undo"})
        frame = self._undo_stack.pop()
        restored_files: list[str] = []
        for path, existed, prior in reversed(frame):
            if self._is_path_allowed(path, allow_source=True, allow_sidecar=True) is None:
                continue
            if existed:
                _atomic_write_text(path, prior.decode("utf-8"))
            else:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    _LOGGER.debug("Failed to unlink newly created sidecar %s: %s", path, exc)
            restored_files.append(path.name)
        self._refresh_mtimes()
        self._revision += 1
        payload = self._build_state_payload(include_spec=include_spec)
        payload["restored_files"] = restored_files
        return (HTTPStatus.OK, payload)

    def _reload_from_script(self, *, include_spec: bool = False) -> tuple[int, dict[str, Any]]:
        """Re-execute the primary allowlisted script in capture mode to pick up external IDE edits."""
        if self._primary_script is None or not self._primary_script.is_file():
            self._refresh_mtimes()
            return (HTTPStatus.OK, self._build_state_payload(include_spec=include_spec))

        from .figure import Figure

        captured_figs: list[Any] = []
        orig_show = Figure.show

        def _capture_show(fig_self: Any, *args: Any, **kwargs: Any) -> Any:
            captured_figs.append(fig_self)
            return fig_self

        Figure.show = _capture_show  # type: ignore[method-assign]
        try:
            source = self._primary_script.read_text(encoding="utf-8")
            code_obj = compile(source, str(self._primary_script), "exec")
            ns: dict[str, Any] = {
                "__name__": "__main__",
                "__file__": str(self._primary_script),
            }
            with edit_mode(True):
                exec(code_obj, ns, ns)
            if not captured_figs:
                for val in ns.values():
                    if isinstance(val, Figure):
                        captured_figs.append(val)
        finally:
            Figure.show = orig_show  # type: ignore[method-assign]

        if captured_figs:
            self._fig = captured_figs[-1]
            ensure_tracked_artists_for_editor(self._fig)
            self._initial_spec_json = self._fig.to_json()
            self._initial_props = {
                aid: copy.deepcopy(rec.props)
                for aid, rec in getattr(self._fig, "_tracked_artists", {}).items()
            }
            self._pending_changes.clear()
        self._refresh_mtimes()
        self._revision += 1
        return (HTTPStatus.OK, self._build_state_payload(include_spec=include_spec))

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        session = self

        class _EditorRequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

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

            def _check_api_auth(self) -> bool:
                if not self._validate_origin_headers():
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Origin or Referer"})
                    return False
                provided = self.headers.get("X-Plotato-Token", "")
                if not provided or not hmac.compare_digest(provided, session.token):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Missing or invalid session token"})
                    return False
                return True

            def _read_json_body(self) -> dict[str, Any] | None:
                raw_len = self.headers.get("Content-Length", "0")
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                    return None
                if length < 0 or length > 4 * 1024 * 1024:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large"})
                    return None
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON body"})
                    return None
                if not isinstance(parsed, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
                    return None
                return parsed

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path
                if route in ("/", "/index.html"):
                    qs = urllib.parse.parse_qs(parsed.query)
                    tok = (qs.get("token") or [""])[0]
                    if not tok or not hmac.compare_digest(tok, session.token):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Missing or invalid session token"})
                        return
                    html = render_editor_html(token=session.token, title=session._title)
                    self._send_bytes(HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if route == "/api/state":
                    if not self._check_api_auth():
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    inc_spec = (qs.get("include_spec") or [""])[0] in ("1", "true", "yes")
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
                        primary_mtime = (
                            session._tracked_mtimes.get(session._primary_script, 0)
                            if session._primary_script is not None
                            else 0
                        )
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "alive": True,
                                "revision": session._revision,
                                "script_mtime": primary_mtime,
                                "external_change": session._has_external_change(),
                            },
                        )
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path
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
                                data = session._build_state_payload(include_spec=inc_spec)
                                for item in body["updates"]:
                                    data = session._apply_update(
                                        str(item.get("artist_id", "")),
                                        dict(item.get("changes") or {}),
                                        include_spec=inc_spec,
                                    )
                            else:
                                data = session._apply_update(
                                    str(body.get("artist_id", "")),
                                    dict(body.get("changes") or {}),
                                    include_spec=inc_spec,
                                )
                        except (KeyError, TypeError, ValueError) as exc:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                            return
                        self._send_json(HTTPStatus.OK, data)
                    return

                if route == "/api/diff":
                    with session._lock:
                        force_sc = bool(body.get("force_sidecar", False))
                        self._send_json(HTTPStatus.OK, session._current_preview(force_sidecar=force_sc))
                    return

                if route == "/api/save":
                    with session._lock:
                        mode = str(body.get("mode", "code"))
                        target_path = body.get("target_path")
                        status, payload = session._save(
                            mode=mode,
                            target_path=str(target_path) if target_path is not None else None,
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
                            status, payload = session._reload_from_script(include_spec=inc_spec)
                        except (
                            AttributeError,
                            ImportError,
                            KeyError,
                            NameError,
                            OSError,
                            RuntimeError,
                            SyntaxError,
                            TypeError,
                            ValueError,
                        ) as exc:
                            _LOGGER.debug("Script reload failed: %s", exc)
                            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                            return
                        self._send_json(status, payload)
                    return

                if route == "/api/shutdown":
                    self._send_json(HTTPStatus.OK, {"shutdown": True})
                    threading.Thread(target=session.stop, daemon=True).start()
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

        return _EditorRequestHandler

    def start(self, *, open_browser: bool = False) -> EditorSession:
        """Start the loopback HTTP server in a daemon thread.

        Parameters
        ----------
        open_browser : bool, default False
            When ``True``, open the authenticated editor URL in the user's default browser.

        Returns
        -------
        EditorSession
            ``self`` for chaining.
        """
        if self._server is not None:
            return self
        self._stop_event.clear()
        self._server = _LoopbackThreadingServer(
            (self._host, self._requested_port),
            self._make_handler(),
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="plotato-editor-server",
            daemon=True,
        )
        self._thread.start()
        if open_browser:
            self._backend = "web"
            webbrowser.open(self.url)
        return self

    def stop(self) -> None:
        """Shut down the loopback server and release its listening socket."""
        self._stop_event.set()
        proc = self._gpui_proc
        self._gpui_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except (subprocess.TimeoutExpired, OSError) as exc:
                _LOGGER.debug("GPUI editor process terminate error: %s", exc)
                try:
                    proc.kill()
                except OSError as kexc:
                    _LOGGER.debug("GPUI editor process kill error: %s", kexc)
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
            except OSError as exc:
                _LOGGER.debug("Editor server shutdown socket error: %s", exc)
            try:
                srv.server_close()
            except OSError as exc:
                _LOGGER.debug("Editor server close socket error: %s", exc)
        thr = self._thread
        self._thread = None
        if thr is not None and thr is not threading.current_thread():
            thr.join(timeout=2.0)

    def wait(self) -> None:
        """Block until the editor server is shut down, the GPUI window closes, or ``Ctrl+C``."""
        try:
            while not self._stop_event.wait(timeout=0.2):
                if self._gpui_proc is not None and self._gpui_proc.poll() is not None:
                    self.stop()
                    break
        except KeyboardInterrupt:
            self.stop()

    def __enter__(self) -> EditorSession:
        return self.start(open_browser=False)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
