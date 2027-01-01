"""Public API for Plotato's bidirectional interactive figure editor.

Examples
--------
>>> import plotato as plt
>>> with plt.edit_mode():
...     fig, ax = plt.subplots()
...     ax.plot([0.0, 1.0, 2.0], [0.0, 1.5, 0.8])
...     ax.text(1.0, 1.5, "Peak")
>>> session = plt.edit(fig, block=False, open_browser=False)
>>> assert session.is_running
>>> session.stop()
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._editor_apply import apply_tweaks as apply_tweaks
from ._editor_capture import (
    CallsiteProvenance as CallsiteProvenance,
    TrackedArtist as TrackedArtist,
    capture_callsite as _capture_callsite,
    edit_mode as edit_mode,
    get_tracked_artists as get_tracked_artists,
    is_edit_mode_active as is_edit_mode_active,
)
from ._editor_rewrite import (
    EditDiagnostic as EditDiagnostic,
    FileRewrite as FileRewrite,
    RewritePlan as RewritePlan,
    plan_rewrites as plan_rewrites,
)
from ._editor_server import EditorSession as EditorSession
from ._editor_storage import normalize_destination_path as _normalize_destination_path

__all__ = [
    "CallsiteProvenance",
    "EditDiagnostic",
    "EditorSession",
    "FileRewrite",
    "RewritePlan",
    "TrackedArtist",
    "apply_tweaks",
    "edit",
    "edit_mode",
    "get_tracked_artists",
    "is_edit_mode_active",
    "plan_rewrites",
]


def edit(
    fig: Any,
    *,
    block: bool | None = None,
    open_browser: bool = True,
    backend: str = "auto",
    script_path: str | Path | None = None,
    title: str | None = None,
    port: int = 0,
) -> EditorSession:
    """Launch Plotato's local interactive figure editor for ``fig``.

    Defaults to **native in-window GPUI editing** (``plotato-view``) when the
    native GPUI binary and graphical display are available, falling back
    automatically to the zero-CDN local browser studio UI when headless or when
    ``backend="web"`` is requested. Both frontends communicate with the same
    loopback-only (``127.0.0.1``) token-authenticated server.

    Parameters
    ----------
    fig : Figure
        Live :class:`plotato.Figure` instance to edit interactively.
    block : bool, optional
        When ``True``, block until the user closes the editor window or sends
        ``KeyboardInterrupt``. When ``False``, return the running
        :class:`EditorSession` immediately.
    open_browser : bool, default True
        When ``True``, launch the interactive frontend (native GPUI window in
        ``"auto"``/``"gpui"`` mode, or default web browser in ``"web"`` mode).
        When ``False`` and ``backend="auto"``, start only the loopback HTTP
        server headlessly without spawning a window or browser tab.
    backend : {'auto', 'gpui', 'web'}, default 'auto'
        Preferred interactive frontend. ``"auto"`` prefers native GPUI when
        available and falls back to the local browser studio; ``"gpui"``
        requires the native GPUI viewer; ``"web"`` forces the browser UI.
    script_path : str or Path, optional
        Explicit user script path for sidecar output and reload monitoring when
        ``fig`` was created outside ``edit_mode()``. Inferred automatically
        from the caller stack when omitted.
    title : str, optional
        Window or browser tab title for the editor shell.
    port : int, default 0
        TCP port on ``127.0.0.1`` (``0`` allocates an ephemeral free port).

    Returns
    -------
    EditorSession
        Running (or cleanly stopped, if ``block=True``) local editor session.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 80)
    >>> with plt.edit_mode():
    ...     fig, ax = plt.subplots()
    ...     ax.plot(x, np.sin(x))
    ...     ax.set_title("Interactive Preview")
    >>> session = plt.edit(fig, block=False, open_browser=False)
    >>> assert session.url.startswith("http://127.0.0.1:")
    >>> session.stop()
    """
    mode_key = str(backend).strip().lower()
    if mode_key not in ("auto", "gpui", "web"):
        raise ValueError(
            f"Unknown editor backend {backend!r}; expected 'auto', 'gpui', or 'web'"
        )

    inferred_script: Path | None = None
    if script_path is not None:
        inferred_script = _normalize_destination_path(script_path)
    else:
        caller = _capture_callsite()
        if (
            caller is not None
            and caller.file_path
            and not caller.file_path.startswith("<")
        ):
            cand = _normalize_destination_path(caller.file_path)
            if cand.is_file() and not cand.is_symlink():
                inferred_script = cand

    prev_session = getattr(fig, "_editor_session", None)
    if prev_session is not None and getattr(prev_session, "is_running", False):
        prev_session.stop()

    win_title = title or "Plotato Studio Editor"
    session = EditorSession(
        fig,
        script_path=inferred_script,
        port=int(port),
        title=win_title,
    )

    try:
        if mode_key == "web":
            session.start(open_browser=False)
            if open_browser:
                import sys
                import webbrowser

                session._backend = "web"
                if session.pair_code:
                    sys.stderr.write(
                        f"Plotato Editor URL: {session.url} (one-time pair code: {session.pair_code})\n"
                    )
                if not webbrowser.open(session.url):
                    raise RuntimeError(
                        f"Failed to launch web browser for interactive editor at {session.url}"
                    )
        else:
            session.start(open_browser=False)
            want_gpui = mode_key == "gpui" or bool(open_browser)
            launched_gpui = False
            if want_gpui:
                from . import viewer as _viewer_mod

                proc = _viewer_mod.launch_editor_window(
                    fig.to_json(),
                    edit_port=session.port,
                    edit_token=session.token,
                    title=win_title,
                    detached=(not bool(block)),
                )
                if proc is not None:
                    session.attach_gpui_process(proc)
                    launched_gpui = True
                elif mode_key == "gpui":
                    raise RuntimeError(
                        "Native GPUI editor requested (backend='gpui'), but plotato-view or a graphical display is unavailable."
                    )
            if not launched_gpui and open_browser:
                import sys
                import webbrowser

                session._backend = "web"
                if session.pair_code:
                    sys.stderr.write(
                        f"Plotato Editor URL: {session.url} (one-time pair code: {session.pair_code})\n"
                    )
                if not webbrowser.open(session.url):
                    raise RuntimeError(
                        f"Failed to launch web browser for interactive editor at {session.url}"
                    )
    except Exception:
        session.stop()
        raise

    setattr(fig, "_editor_session", session)
    if block:
        try:
            session.wait()
        finally:
            session.stop()
    return session
