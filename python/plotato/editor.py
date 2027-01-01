"""Public API for Plotato's bidirectional interactive figure editor."""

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
    script_path: str | Path | None = None,
    title: str | None = None,
    port: int = 0,
) -> EditorSession:
    """Launch Plotato's local interactive figure editor for ``fig``.

    Spawns a loopback-only (``127.0.0.1``) HTTP server protected by a random
    per-session token and strict file allowlist so labels, annotations, titles,
    axis limits, and legends can be adjusted visually and written back cleanly
    to Python source code or a ``*.tweaks.json`` sidecar.

    Parameters
    ----------
    fig : Figure
        Live :class:`plotato.Figure` instance to edit interactively.
    block : bool, optional
        When ``True``, block until the user closes the editor session or sends
        ``KeyboardInterrupt``. When ``False``, return the running
        :class:`EditorSession` immediately. Defaults to ``False`` so callers
        can inspect ``session.url`` or stop it programmatically unless
        ``block=True`` is requested.
    open_browser : bool, default True
        Automatically open the authenticated studio URL in the default browser.
    script_path : str or Path, optional
        Explicit user script path for sidecar output and reload monitoring when
        ``fig`` was created outside ``edit_mode()``. Inferred automatically
        from the caller stack when omitted.
    title : str, optional
        Browser tab title for the editor shell.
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
    inferred_script: Path | None = None
    if script_path is not None:
        inferred_script = Path(script_path).resolve()
    else:
        caller = _capture_callsite()
        if caller is not None and caller.file_path and not caller.file_path.startswith("<"):
            cand = Path(caller.file_path).resolve()
            if cand.is_file():
                inferred_script = cand

    session = EditorSession(
        fig,
        script_path=inferred_script,
        port=int(port),
        title=title or "Plotato Studio Editor",
    )
    session.start(open_browser=bool(open_browser))
    if block:
        try:
            session.wait()
        finally:
            session.stop()
    return session
