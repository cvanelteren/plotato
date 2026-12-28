"""Display (`show`), `suptitle`, and border-axes helpers for Plotato Figure."""

from __future__ import annotations

import subprocess
import sys
from typing import Any, TYPE_CHECKING, cast
from ._typing import ColorLike, ColorSequence, SizeLike
from . import axes as _axes_mod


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
    ) -> Figure | None:
        """Display the figure either inline (Zed REPL / Jupyter ZMQ kernel) or in a native `gpui` window.

        Parameters
        ----------
        title : str, optional
            Window title when opening a native `gpui 0.3` desktop window.
        window : bool, optional
            - ``True``: always open an interactive native `gpui 0.3` desktop window.
            - ``False``: display inline via ``IPython.display.display(self)``.
            - ``None`` (default): follows ``get_show_mode()`` (set via ``%plotato gpui`` /
              ``%plotato inline``); in ``"auto"`` mode, displays inline inside a Jupyter /
              Zed REPL ZMQ kernel and opens a native `gpui` window in regular scripts.
        block : bool, optional
            When opening a `gpui` window, ``False`` spawns a live-updating detached viewer
            subprocess so interactive terminals, ``plt.ion()`` sessions, and Zed REPL /
            Jupyter kernels remain non-blocking and automatically reflect subsequent
            mutations (default ``False`` inside ZMQ kernels, interactive terminals, or when
            ``plt.ion()`` is enabled; ``True`` in non-interactive standalone scripts).

        Returns
        -------
        Figure or None
            Inline display returns None so the notebook displays the figure once.
            Native window display returns the figure for chaining.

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
