"""Display (`show`), `suptitle`, and border-axes helpers for Plotato Figure."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, TYPE_CHECKING, cast
from ._typing import ColorLike, ColorSequence, SizeLike
from . import axes as _axes_mod
from ._editor_capture import (
    is_edit_mode_active as _is_edit_mode_active,
    record_tracked_artist as _record_tracked_artist,
)


from ._figure_helpers import (
    _coerce_color_arg,
)
from .axes import (
    Axes,
)
from .rc import rc
from .units import units

if TYPE_CHECKING:
    pass
if TYPE_CHECKING:
    from .figure import Figure


def _is_zmq_notebook_kernel() -> bool:
    """Resolve ``_is_zmq_notebook_kernel`` via ``plotato.figure`` so monkeypatching works."""
    return sys.modules[f"{__package__}.figure"]._is_zmq_notebook_kernel()


def _is_interactive_terminal() -> bool:
    """Resolve ``_is_interactive_terminal`` via ``plotato.figure``."""
    return sys.modules[f"{__package__}.figure"]._is_interactive_terminal()


def _get_show_mode() -> str:
    """Resolve ``get_show_mode`` via ``plotato.figure``."""
    return sys.modules[f"{__package__}.figure"].get_show_mode()


def _isinteractive() -> bool:
    """Resolve ``isinteractive`` via ``plotato.figure``."""
    return sys.modules[f"{__package__}.figure"].isinteractive()


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object


class _FigureCoreShowMixin(_MixinBase):
    """Display (`show`), `suptitle`, and border-axes helpers for Plotato Figure."""

    def show(
        self,
        title: str | None = None,
        window: bool | None = None,
        block: bool | None = None,
        *,
        edit: bool | None = None,
        open_browser: bool = True,
        backend: str = "auto",
    ) -> Any:
        """Display the figure inline, in a native `gpui` window, or in the local interactive editor.

        Parameters
        ----------
        title : str, optional
            Window or browser tab title.
        window : bool, optional
            - ``True``: always open an interactive native `gpui 0.3` desktop window.
            - ``False``: display inline via ``IPython.display.display(self)``.
            - ``None`` (default): follows ``get_show_mode()`` (set via ``%plotato gpui`` /
              ``%plotato inline``); in ``"auto"`` mode, displays inline inside a Jupyter /
              Zed REPL ZMQ kernel and opens a native `gpui` window in regular scripts.
        block : bool, optional
            When opening a `gpui` window or interactive editor, ``False`` returns
            immediately while ``True`` blocks until closed (default ``False`` inside
            ZMQ kernels, interactive terminals, or when ``plt.ion()`` is enabled;
            ``True`` in non-interactive standalone scripts).
        edit : bool, optional
            When ``True`` (or when ``None`` and ``PLOTATO_EDIT=1`` is set), launch
            Plotato's loopback-only interactive figure editor instead of the static
            viewer.
        open_browser : bool, default True
            When ``edit=True``, automatically open the interactive editor frontend
            (native GPUI window when available, or web browser fallback).
        backend : {'auto', 'gpui', 'web'}, default 'auto'
            Frontend used when ``edit=True``: ``"auto"`` prefers native GPUI and
            falls back to the local browser studio when headless.

        Returns
        -------
        Figure, EditorSession, or None
            Inline display returns None; native window display returns the figure;
            interactive editor display returns the active :class:`plotato.editor.EditorSession`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> ax.format(xlabel="Phase ($\\theta$, rad)", ylabel="Signal ($y$)")
        >>> fig.show(window=False)
        """
        env_edit = os.environ.get("PLOTATO_EDIT", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        want_edit = bool(edit) if edit is not None else env_edit
        if want_edit:
            in_zmq = _is_zmq_notebook_kernel()
            should_block = (
                (not (in_zmq or _is_interactive_terminal() or _isinteractive()))
                if block is None
                else bool(block)
            )
            from .editor import edit as _launch_editor

            session = _launch_editor(
                self,
                block=should_block,
                open_browser=bool(open_browser),
                backend=backend,
                title=title,
            )
            self._editor_session = session
            return session

        in_zmq = _is_zmq_notebook_kernel()
        mode = _get_show_mode()
        want_window = (
            True
            if window is True
            else False
            if window is False
            else (True if mode == "gpui" else False if mode == "inline" else not in_zmq)
        )

        if not want_window:
            try:
                from IPython.display import display
            except ImportError:
                if window is False or mode == "inline":
                    return cast("Figure", self)
            else:
                display(self)
                return None

        should_block = (
            (not (in_zmq or _is_interactive_terminal() or _isinteractive()))
            if block is None
            else bool(block)
        )
        from . import viewer as _viewer_mod

        self._syncing_live_viewer = True
        try:
            spec_json = self._serialize_live_spec()
        finally:
            self._syncing_live_viewer = False

        if should_block:
            proc = _viewer_mod.launch_detached_window(
                spec_json, title=title, detached=False
            )
            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except (subprocess.TimeoutExpired, OSError):
                    proc.kill()
                raise
        else:
            if (
                self._live_viewer is not None
                and self._live_viewer.is_alive()
                and self._live_viewer.update(spec_json)
            ):
                self._attach_live_sync()
                return cast("Figure", self)
            if (
                _viewer_mod.launch_detached_window
                is not _viewer_mod._ORIG_LAUNCH_DETACHED_WINDOW
                and _viewer_mod.launch_live_window
                is _viewer_mod._ORIG_LAUNCH_LIVE_WINDOW
            ):
                _viewer_mod.launch_detached_window(
                    spec_json, title=title, detached=True
                )
            else:
                self._live_viewer = _viewer_mod.launch_live_window(
                    spec_json, title=title, detached=True
                )
                self._attach_live_sync()
        return cast("Figure", self)

    def suptitle(
        self,
        title: str | None,
        *,
        va: str | None = None,
        verticalalignment: str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        fontsize: Any = None,
        size: SizeLike | None = None,
        weight: Any = None,
        fontweight: Any = None,
        color: ColorLike | ColorSequence | None = None,
        x: float | None = None,
        y: float | None = None,
        pad: Any = None,
        **kwargs: Any,
    ) -> Figure:
        """Set or clear the figure suptitle with optional typography and placement overrides.

        Parameters
        ----------
        title : str or None
            Figure super-title string, or ``None`` to clear the suptitle.
        va : {'top', 'center', 'bottom', 'baseline'}, optional
            Vertical alignment of the suptitle text.
        verticalalignment : str, optional
            Matplotlib-compatible alias for ``va``.
        ha : {'left', 'center', 'right'}, optional
            Horizontal alignment of the suptitle text.
        horizontalalignment : str, optional
            Matplotlib-compatible alias for ``ha``.
        fontsize : float or str, optional
            Font size in points or named size string (e.g. ``"large"``).
        size : float or str, optional
            Matplotlib-compatible alias for ``fontsize``.
        weight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``).
        fontweight : str, optional
            Matplotlib-compatible alias for ``weight``.
        color : str or RGBA tuple, optional
            Suptitle text color as a CSS/hex string, named color, or RGBA tuple.
        x : float, optional
            Horizontal anchor in figure-fraction coordinates ``[0, 1]``.
        y : float, optional
            Vertical anchor in figure-fraction coordinates ``[0, 1]``.
        pad : float or str, optional
            Spacing between the suptitle and the top of the subplot grid (points or unit string).
        **kwargs : Any
            Additional Matplotlib compatibility options such as ``c`` (alias for ``color``).

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        self._handle.set_suptitle(None if title is None else str(title))
        if title is None:
            return cast("Figure", self)
        st_ov = {}
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fs_pt = _axes_mod._coerce_fontsize_pt(eff_fs)
            if fs_pt is not None:
                st_ov["suptitle_size"] = fs_pt
        eff_wt = fontweight if fontweight is not None else weight
        if eff_wt is not None:
            st_ov["suptitle_weight"] = str(eff_wt)
        if pad is not None:
            st_ov["suptitle_pad"] = float(
                units(pad, numeric="pt", dest="pt", fontsize=float(rc["font.size"]))
            )
        if st_ov:
            self._handle.set_theme_override(st_ov)
        eff_color_raw = color if color is not None else kwargs.get("c")
        eff_color = (
            _coerce_color_arg(eff_color_raw) if eff_color_raw is not None else None
        )
        eff_ha = ha if ha is not None else horizontalalignment
        eff_va = va if va is not None else verticalalignment
        if (
            eff_color is not None
            or x is not None
            or y is not None
            or eff_ha is not None
            or eff_va is not None
        ):
            self._handle.set_suptitle_style(
                color=eff_color,
                x=None if x is None else float(x),
                y=None if y is None else float(y),
                ha=None if eff_ha is None else str(eff_ha),
                va=None if eff_va is None else str(eff_va),
            )
        if _is_edit_mode_active(self):
            sup_props: dict[str, Any] = {
                "text": str(title),
                "x": float(x) if x is not None else 0.5,
                "y": float(y) if y is not None else 0.96,
                "ha": str(eff_ha).lower() if eff_ha is not None else "center",
                "va": str(eff_va).lower() if eff_va is not None else "top",
                "color": str(eff_color) if eff_color is not None else "#000000",
            }
            if "suptitle_size" in st_ov:
                sup_props["fontsize"] = float(st_ov["suptitle_size"])
            _record_tracked_artist(
                self,
                kind="suptitle",
                axes_id=None,
                call_method="suptitle",
                props=sup_props,
                binding={"slot_kind": "suptitle"},
                gid=kwargs.get("gid"),
            )
        return cast("Figure", self)

    def apply_tweaks(self, path: str | Path) -> Figure:
        """Apply saved interactive editor tweaks from a ``*.tweaks.json`` sidecar file.

        Parameters
        ----------
        path : str or Path
            Filesystem path to a JSON sidecar file saved by Plotato's interactive editor.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from ._editor_apply import apply_tweaks as _apply_tweaks

        _apply_tweaks(self, path)
        return cast("Figure", self)

    def _get_border_axes(
        self,
        *,
        same_type: bool = False,
        force_recalculate: bool = False,
    ) -> dict[str, list[Axes]]:
        """Return axes lying on the outer `'left'`, `'right'`, `'top'`, and `'bottom'` borders."""
        border_axes: dict[str, list[Axes]] = {
            "left": [],
            "right": [],
            "top": [],
            "bottom": [],
        }
        if not self._axes:
            return border_axes

        cell_by_id = self._cell_map_by_id()
        nrows = max(1, int(self._nrows))
        ncols = max(1, int(self._ncols))
        grid: list[list[Axes | None]] = [
            [None for _ in range(ncols)] for _ in range(nrows)
        ]
        grid_type: list[list[str | None]] = [
            [None for _ in range(ncols)] for _ in range(nrows)
        ]
        ax_type: dict[int, str] = {}

        for ax in self._axes:
            r, c, rs, cs = cell_by_id.get(ax._id, (0, 0, 1, 1))
            proj_type = ax.projection
            ax_type[ax._id] = proj_type
            is_vis = ax.get_visible() if hasattr(ax, "get_visible") else True
            for rr in range(r, min(nrows, r + rs)):
                for cc in range(c, min(ncols, c + cs)):
                    if is_vis:
                        grid[rr][cc] = ax
                    grid_type[rr][cc] = proj_type

        dirs = {
            "left": (0, -1),
            "right": (0, 1),
            "top": (-1, 0),
            "bottom": (1, 0),
        }

        def _is_border(ax: Axes, dr: int, dc: int) -> bool:
            r, c, rs, cs = cell_by_id.get(ax._id, (0, 0, 1, 1))
            my_type = ax_type[ax._id]
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    nr, nc = rr + dr, cc + dc
                    while True:
                        if not (0 <= nr < nrows and 0 <= nc < ncols):
                            return True
                        other = grid[nr][nc]
                        if other is ax:
                            nr += dr
                            nc += dc
                            continue
                        if other is None:
                            nr += dr
                            nc += dc
                            continue
                        if not same_type and grid_type[nr][nc] != my_type:
                            return True
                        o_r, o_c, o_rs, o_cs = cell_by_id.get(other._id, (0, 0, 1, 1))
                        if dr == 0:
                            if not (r == o_r and rs == o_rs):
                                return True
                        else:
                            if not (c == o_c and cs == o_cs):
                                return True
                        break
            return False

        for ax in self._axes:
            for side, (dr, dc) in dirs.items():
                if _is_border(ax, dr, dc) and ax not in border_axes[side]:
                    border_axes[side].append(ax)
        return border_axes
