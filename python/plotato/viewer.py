"""Standalone non-blocking GPUI viewer launcher for Plotato.

Invoked automatically by ``fig.show(window=True, block=False)`` and ``%plotato gpui``
so Zed REPL / Jupyter / IPython kernels stay responsive and can open multiple
simultaneous 120 FPS ``gpui 0.3`` desktop windows.

Supports both one-way ``--watch`` temp-file hot-reload and sub-millisecond
bidirectional ``--stdio-ipc`` newline-delimited JSON event/command streams.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

_LOGGER = logging.getLogger(__name__)


def _find_native_viewer_binary() -> str | None:
    """Locate the standalone pure-Rust `plotato-view` binary.

    Using the standalone binary avoids conda/micromamba `libEGL.so.1` RPATH conflicts
    with system GLVND Wayland/X11 drivers on Linux.
    """
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "bin" / "plotato-view",
        pkg_dir.parent.parent / "target" / "release" / "plotato-view",
        pkg_dir.parent.parent / "target" / "debug" / "plotato-view",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("plotato-view")
    return found


def _invoke_control_callback(
    callback: Callable[..., object], value: object, event: dict[str, object]
) -> object:
    """Invoke a user `on_change` callback with `(value)` or `(value, event)`."""
    try:
        sig = inspect.signature(callback)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_varargs or len(positional) >= 2:
            return callback(value, event)
    except (TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "viewer._invoke_control_callback: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    return callback(value)


class LiveViewerSession:
    """Handle to a running live-updating GPUI viewer process (`--watch` and optional `--stdio-ipc`)."""

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        spec_path: str | Path,
        title: str | None = None,
        *,
        ipc: bool = False,
        control_callbacks: Mapping[str, Sequence[Callable[..., object]]] | None = None,
        selection_callbacks: Mapping[str, Sequence[Callable[..., object]]]
        | None = None,
        on_event: Callable[[dict[str, object]], object] | None = None,
    ) -> None:
        self.proc: subprocess.Popen[bytes] = proc
        self.spec_path: Path = Path(spec_path)
        self.title: str | None = title
        self.ipc_enabled: bool = bool(
            ipc or control_callbacks or selection_callbacks or on_event is not None
        )
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._control_callbacks: dict[str, list[Callable[..., object]]] = {
            str(k): list(v) for k, v in (control_callbacks or {}).items()
        }
        self._selection_callbacks: dict[str, list[Callable[..., object]]] = {
            str(k): list(v) for k, v in (selection_callbacks or {}).items()
        }
        self._event_callbacks: list[Callable[[dict[str, object]], object]] = (
            [on_event] if on_event is not None else []
        )
        self._reader_thread: threading.Thread | None = None

        if self.ipc_enabled and getattr(proc, "stdout", None) is not None:
            self._reader_thread = threading.Thread(
                target=self._read_ipc_events,
                name="plotato-ipc-client",
                daemon=True,
            )
            self._reader_thread.start()

    def on_control_change(
        self, control_id: str, callback: Callable[..., object]
    ) -> LiveViewerSession:
        """Register a callback invoked when `control_id` emits a `control_change` IPC event.

        Parameters
        ----------
        control_id : str
            Identifier of the reactive control to observe (matching the control
            ``id`` declared on the figure), or ``"*"`` to receive events from
            all controls.
        callback : callable
            Handler invoked whenever the control updates. Accepts either
            ``callback(value)`` for the updated control value alone, or
            ``callback(value, event)`` to also receive the full decoded
            ``control_change`` IPC event dictionary (``{"type", "id", "value",
            "final"}``).

        Returns
        -------
        LiveViewerSession
            This session instance for fluent method chaining.

        Raises
        ------
        TypeError
            If ``callback`` is not callable.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        with self._lock:
            self._control_callbacks.setdefault(str(control_id), []).append(callback)
        return self

    def on_selection(
        self, callback: Callable[..., object], *, brush_id: str = "brush_0"
    ) -> LiveViewerSession:
        """Register a callback invoked when `brush_id` emits a `selection` IPC event.

        Parameters
        ----------
        callback : callable
            Handler called with each decoded ``selection`` IPC event dictionary
            containing keys such as ``type``, ``brush_id``, ``axes_id``,
            ``mode``, ``indices``, ``points``, and ``bounds``.
        brush_id : str, default "brush_0"
            Identifier of the brush interaction to observe, or ``"*"`` to
            receive selection events from every brush.

        Returns
        -------
        LiveViewerSession
            This session instance for fluent method chaining.

        Raises
        ------
        TypeError
            If ``callback`` is not callable.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        with self._lock:
            self._selection_callbacks.setdefault(str(brush_id), []).append(callback)
        return self

    def on_event(
        self, callback: Callable[[dict[str, object]], object]
    ) -> LiveViewerSession:
        """Register a listener invoked for every incoming `--stdio-ipc` JSON event.

        Parameters
        ----------
        callback : callable
            Handler invoked with each decoded JSON event dictionary emitted on
            the viewer's ``stdout`` (such as ``ready``, ``control_change``,
            ``selection``, ``viewport``, ``camera``, or ``exported`` events).

        Returns
        -------
        LiveViewerSession
            This session instance for fluent method chaining.

        Raises
        ------
        TypeError
            If ``callback`` is not callable.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        with self._lock:
            self._event_callbacks.append(callback)
        return self

    def is_alive(self) -> bool:
        """Return ``True`` while the viewer subprocess is still running.

        Returns
        -------
        bool
            ``True`` if the underlying ``plotato-view`` subprocess has not
            terminated yet; ``False`` once it has exited.
        """
        return self.proc.poll() is None

    def send_command(self, command: Mapping[str, object]) -> bool:
        """Write a single JSONL command to the viewer's `stdin` when `--stdio-ipc` is active.

        Parameters
        ----------
        command : Mapping[str, object]
            JSON-serializable host command mapping containing a ``"type"`` key
            recognized by the viewer IPC protocol (for example ``"patch"``,
            ``"stream_delta"``, ``"replace_spec"``, ``"set_control"``, or
            ``"close"``) together with command-specific payload fields.

        Returns
        -------
        bool
            ``True`` if the command was serialized and flushed to the running
            viewer's ``stdin``; ``False`` if IPC is disabled, the viewer process
            has exited, or serialization/write fails.
        """
        if not self.ipc_enabled or not self.is_alive():
            return False
        stdin = getattr(self.proc, "stdin", None)
        if stdin is None:
            return False
        try:
            payload = (json.dumps(dict(command), separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
            with self._write_lock:
                stdin.write(payload)
                stdin.flush()
            return True
        except (OSError, ValueError, TypeError):
            return False

    def send_patch(
        self,
        ops: Sequence[Mapping[str, object]],
        *,
        layout_invariant: bool = False,
    ) -> bool:
        """Push RFC 6902 JSON Patch operations over `--stdio-ipc`.

        Parameters
        ----------
        ops : Sequence[Mapping[str, object]]
            Sequence of RFC 6902 JSON Patch operation mappings (each specifying
            ``"op"``, ``"path"``, and optional ``"value"`` or ``"from"`` fields)
            to apply to the live ``FigureSpec``.
        layout_invariant : bool, default False
            When ``True``, hints that the patch does not alter axes geometry or
            layout bounds so the viewer can skip full relayout.

        Returns
        -------
        bool
            ``True`` if the ``"patch"`` IPC command was sent to the live viewer;
            ``False`` otherwise.
        """
        return self.send_command(
            {
                "type": "patch",
                "ops": [dict(op) for op in ops],
                "layout_invariant": bool(layout_invariant),
            }
        )

    def send_stream_delta(self, batch: Mapping[str, object]) -> bool:
        """Push a `StreamDeltaBatch` payload directly over `--stdio-ipc`.

        Parameters
        ----------
        batch : Mapping[str, object]
            Serialized ``StreamDeltaBatch`` mapping containing keys such as
            ``protocol_version``, ``generation``, ``layout_dirty``, and
            ``streams`` for incremental series updates.

        Returns
        -------
        bool
            ``True`` if the ``"stream_delta"`` IPC command was sent to the live
            viewer; ``False`` otherwise.
        """
        return self.send_command({"type": "stream_delta", "batch": dict(batch)})

    def set_control(self, control_id: str, value: object) -> bool:
        """Programmatically set a reactive control value in the live viewer over `--stdio-ipc`.

        Parameters
        ----------
        control_id : str
            Identifier of the declarative control to update in the running
            viewer window.
        value : float, int, bool, str, or sequence
            New JSON-serializable control value matching the target control's
            parameter type (for example a numeric slider position, boolean
            toggle state, or dropdown option string).

        Returns
        -------
        bool
            ``True`` if the ``"set_control"`` IPC command was sent to the live
            viewer; ``False`` otherwise.
        """
        return self.send_command(
            {"type": "set_control", "id": str(control_id), "value": value}
        )

    def update(self, spec_json: str) -> bool:
        """Push an updated `FigureSpec` JSON via `--stdio-ipc` or atomic watched-file replace.

        Parameters
        ----------
        spec_json : str
            Serialized UTF-8 ``FigureSpec`` JSON payload describing the updated
            figure state to render in the live viewer window.

        Returns
        -------
        bool
            ``True`` if the update was transmitted over ``--stdio-ipc`` or
            atomically written to ``spec_path``; ``False`` if the viewer process
            is no longer running or the write fails.
        """
        if not self.is_alive():
            return False
        if self.ipc_enabled and getattr(self.proc, "stdin", None) is not None:
            try:
                parsed = json.loads(spec_json)
            except ValueError:
                parsed = None
            if parsed is not None and self.send_command(
                {"type": "replace_spec", "spec": parsed}
            ):
                return True
        tmp_path = self.spec_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(spec_json, encoding="utf-8")
            os.replace(tmp_path, self.spec_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as _exc:
                _LOGGER.debug(
                    "viewer.update: suppressed %s: %s", type(_exc).__name__, _exc
                )
            return False
        return True

    def _dispatch_event(self, event: dict[str, object]) -> None:
        with self._lock:
            generic = list(self._event_callbacks)
            kind = event.get("type")
            ctrl_cbs: list[Callable[..., object]] = []
            sel_cbs: list[Callable[..., object]] = []
            if kind == "control_change":
                cid = str(event.get("id", ""))
                ctrl_cbs = list(self._control_callbacks.get(cid, ())) + list(
                    self._control_callbacks.get("*", ())
                )
            elif kind == "selection":
                bid = str(event.get("brush_id", "brush_0"))
                sel_cbs = list(self._selection_callbacks.get(bid, ())) + list(
                    self._selection_callbacks.get("*", ())
                )

        for cb in generic:
            try:
                cb(event)
            except Exception:  # plotato-broad-except: user IPC event callback
                _LOGGER.debug("Plotato IPC event callback raised", exc_info=True)
        if ctrl_cbs:
            val = event.get("value")
            for cb in ctrl_cbs:
                try:
                    _invoke_control_callback(cb, val, event)
                except Exception:  # plotato-broad-except: user IPC control callback
                    _LOGGER.debug("Plotato IPC control callback raised", exc_info=True)
        if sel_cbs:
            for cb in sel_cbs:
                try:
                    cb(event)
                except Exception:  # plotato-broad-except: user IPC selection callback
                    _LOGGER.debug(
                        "Plotato IPC selection callback raised", exc_info=True
                    )

    def _read_ipc_events(self) -> None:
        stdout = getattr(self.proc, "stdout", None)
        if stdout is None:
            return
        while not self._stop_event.is_set():
            try:
                raw = stdout.readline()
            except (OSError, ValueError):
                break
            if not raw:
                break
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except ValueError as _exc:
                _LOGGER.debug(
                    "viewer._read_ipc_events: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
                continue
            if isinstance(parsed, dict):
                self._dispatch_event(parsed)

    def close(self) -> None:
        """Terminate the live viewer subprocess (if running) and remove its temporary spec file."""
        self._stop_event.set()
        if self.ipc_enabled and self.is_alive():
            self.send_command({"type": "close"})
            stdin = getattr(self.proc, "stdin", None)
            if stdin is not None:
                try:
                    stdin.close()
                except OSError as _exc:
                    _LOGGER.debug(
                        "viewer.close: suppressed %s: %s", type(_exc).__name__, _exc
                    )
        if self.is_alive():
            try:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1.0)
                except (subprocess.TimeoutExpired, OSError):
                    self.proc.kill()
            except OSError as _exc:
                _LOGGER.debug(
                    "viewer.close: suppressed %s: %s", type(_exc).__name__, _exc
                )
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=0.5)
        for path in (self.spec_path, self.spec_path.with_suffix(".json.tmp")):
            try:
                path.unlink(missing_ok=True)
            except OSError as _exc:
                _LOGGER.debug(
                    "viewer.close: suppressed %s: %s", type(_exc).__name__, _exc
                )


def has_native_editor_display() -> bool:
    """Return ``True`` when the native GPUI viewer binary and a graphical display are available.

    Returns
    -------
    bool
        ``True`` if ``plotato-view`` is present on disk and the host environment
        exposes a graphical display session; ``False`` in headless environments.
    """
    if _find_native_viewer_binary() is None:
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def launch_editor_window(
    spec_json: str,
    *,
    edit_port: int,
    edit_token: str,
    title: str | None = None,
    detached: bool = True,
) -> subprocess.Popen[bytes] | None:
    """Spawn the native GPUI ``plotato-view`` window wired to the loopback edit server.

    Passes the session token through the child environment (``PLOTATO_EDIT_TOKEN``)
    rather than command-line arguments so it is not exposed in process listings.

    Parameters
    ----------
    spec_json : str
        Serialized UTF-8 ``FigureSpec`` JSON payload for the initial figure frame.
    edit_port : int
        Loopback TCP port of the running local editor HTTP server on ``127.0.0.1``.
    edit_token : str
        Per-session cryptographic authentication token for the loopback API.
    title : str or None, optional
        Optional native window title passed via ``--title``.
    detached : bool, default True
        When ``True``, launch the window in its own OS session.

    Returns
    -------
    subprocess.Popen[bytes] or None
        Running subprocess handle, or ``None`` if the native GPUI binary or
        graphical display is unavailable.
    """
    if not has_native_editor_display():
        return None
    native_bin = _find_native_viewer_binary()
    if native_bin is None:
        return None

    fd, tmp_path = tempfile.mkstemp(prefix="plotato_edit_fig_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(spec_json)

    cmd = [native_bin, tmp_path, "--delete", "--edit-port", str(int(edit_port))]
    if title:
        cmd.extend(["--title", title])
    env = dict(os.environ)
    env["PLOTATO_EDIT_TOKEN"] = str(edit_token)

    try:
        return subprocess.Popen(
            cmd,
            env=env,
            start_new_session=detached,
            close_fds=True,
        )
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError as unlink_exc:
            _LOGGER.debug(
                "Failed removing temp spec %s after spawn error: %s",
                tmp_path,
                unlink_exc,
            )
        raise


def launch_detached_window(
    spec_json: str,
    title: str | None = None,
    *,
    detached: bool = True,
) -> subprocess.Popen[bytes]:
    """Serialize `spec_json` to a temporary file and spawn a GPUI viewer process.

    Parameters
    ----------
    spec_json : str
        Serialized UTF-8 ``FigureSpec`` JSON string to display in the native
        GPUI desktop viewer.
    title : str or None, optional
        Optional window title passed via ``--title`` to the viewer process.
    detached : bool, default True
        When ``True``, launch the viewer in a new OS session
        (``start_new_session=True``) so it survives REPL interrupts.

    Returns
    -------
    subprocess.Popen[bytes]
        Running subprocess handle for the launched ``plotato-view`` or
        ``python -m plotato.viewer`` process.
    """
    fd, tmp_path = tempfile.mkstemp(prefix="plotato_fig_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(spec_json)

    native_bin = _find_native_viewer_binary()
    if native_bin is not None:
        cmd = [native_bin, tmp_path, "--delete"]
    else:
        cmd = [sys.executable, "-m", "plotato.viewer", tmp_path, "--delete"]
    if title:
        cmd.extend(["--title", title])

    return subprocess.Popen(
        cmd,
        start_new_session=detached,
        close_fds=True,
    )


def launch_live_window(
    spec_json: str,
    title: str | None = None,
    *,
    detached: bool = True,
    ipc: bool = False,
    control_callbacks: Mapping[str, Sequence[Callable[..., object]]] | None = None,
    selection_callbacks: Mapping[str, Sequence[Callable[..., object]]] | None = None,
    on_event: Callable[[dict[str, object]], object] | None = None,
) -> LiveViewerSession:
    """Serialize `spec_json` to a watched temp file and spawn a live-updating GPUI viewer.

    Parameters
    ----------
    spec_json : str
        Initial serialized UTF-8 ``FigureSpec`` JSON string displayed when the
        live viewer window opens.
    title : str or None, optional
        Optional native window title passed via ``--title``.
    detached : bool, default True
        When ``True``, spawn the viewer in its own OS session so terminal
        signals do not immediately close the window.
    ipc : bool, default False
        When ``True``, enable bidirectional newline-delimited JSON IPC over
        ``stdin``/``stdout`` (automatically enabled if any callback is given).
    control_callbacks : Mapping[str, Sequence[callable]] or None, optional
        Mapping from reactive control IDs (or ``"*"``) to callbacks invoked on
        ``control_change`` IPC events.
    selection_callbacks : Mapping[str, Sequence[callable]] or None, optional
        Mapping from brush IDs (or ``"*"``) to callbacks invoked on
        ``selection`` IPC events.
    on_event : callable or None, optional
        Catch-all listener invoked with every decoded JSON event dictionary
        emitted by the viewer over ``--stdio-ipc``.

    Returns
    -------
    LiveViewerSession
        Active session handle supporting live patches, stream deltas, control
        updates, and event callbacks.
    """
    fd, tmp_path = tempfile.mkstemp(prefix="plotato_live_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(spec_json)

    use_ipc = bool(
        ipc or control_callbacks or selection_callbacks or on_event is not None
    )

    native_bin = _find_native_viewer_binary()
    if native_bin is not None:
        cmd = [native_bin, tmp_path, "--watch", "--cleanup-on-exit"]
    else:
        cmd = [
            sys.executable,
            "-m",
            "plotato.viewer",
            tmp_path,
            "--watch",
            "--cleanup-on-exit",
        ]
    if use_ipc:
        cmd.append("--stdio-ipc")
    if title:
        cmd.extend(["--title", title])

    popen_kwargs: dict[str, Any] = {
        "start_new_session": detached,
        "close_fds": True,
    }
    if use_ipc:
        popen_kwargs["stdin"] = subprocess.PIPE
        popen_kwargs["stdout"] = subprocess.PIPE

    proc = subprocess.Popen(cmd, **popen_kwargs)
    return LiveViewerSession(
        proc=cast("subprocess.Popen[bytes]", proc),
        spec_path=Path(tmp_path),
        title=title,
        ipc=use_ipc,
        control_callbacks=control_callbacks,
        selection_callbacks=selection_callbacks,
        on_event=on_event,
    )


_ORIG_LAUNCH_DETACHED_WINDOW = launch_detached_window
_ORIG_LAUNCH_LIVE_WINDOW = launch_live_window


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for opening a serialized Plotato JSON figure in a GPUI window.

    Parameters
    ----------
    argv : list of str or None, optional
        Command-line argument list parsed by ``argparse`` (defaults to
        ``sys.argv[1:]`` when ``None``). Expects ``spec_path`` and optional
        flags ``--title``, ``--delete``, ``--watch``, ``--cleanup-on-exit``,
        and ``--stdio-ipc``.
    """
    parser = argparse.ArgumentParser(
        description="Open a Plotato JSON figure in a native gpui window."
    )
    parser.add_argument("spec_path", help="Path to serialized FigureSpec JSON file")
    parser.add_argument("--title", default=None, help="Optional window title")
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete spec_path immediately after loading into memory",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Watch spec_path for live updates",
    )
    parser.add_argument(
        "--cleanup-on-exit",
        action="store_true",
        help="Delete spec_path when the viewer exits",
    )
    parser.add_argument(
        "--stdio-ipc",
        action="store_true",
        help="Enable bidirectional newline-delimited JSON IPC over stdin/stdout",
    )
    args = parser.parse_args(argv)

    path = Path(args.spec_path)
    spec_json = path.read_text(encoding="utf-8")
    if args.delete and not args.watch:
        try:
            path.unlink()
        except OSError as _exc:
            _LOGGER.debug("viewer.main: suppressed %s: %s", type(_exc).__name__, _exc)

    # Restore default SIGINT so Ctrl+C immediately closes the viewer process cleanly.
    try:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    except (ValueError, OSError) as _exc:
        _LOGGER.debug("viewer.main: suppressed %s: %s", type(_exc).__name__, _exc)

    from ._plotato import FigureHandle

    try:
        handle = FigureHandle.from_json(spec_json)
        handle.show(title=args.title)
    finally:
        if args.cleanup_on_exit:
            try:
                path.unlink(missing_ok=True)
            except OSError as _exc:
                _LOGGER.debug(
                    "viewer.main: suppressed %s: %s", type(_exc).__name__, _exc
                )


if __name__ == "__main__":
    main()
