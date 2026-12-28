"""Figure, AxesGrid, and top-level `subplots` / `figure` entrypoints for Plotato."""

from __future__ import annotations

import logging

import json
import sys
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from . import axes as _axes_mod
from ._figure_export import (
    _FigureExportMixin,
)
from ._figure_export import (
    _roundtrip_spec_doc as _roundtrip_spec_doc,
)
from ._figure_export import (
    embed_html_runtime_js as embed_html_runtime_js,
)
from ._figure_export import (
    embed_html_script_tag as embed_html_script_tag,
)
from ._figure_grid import (
    _GEO_PROJECTION_ALIASES as _GEO_PROJECTION_ALIASES,
)
from ._figure_grid import (
    AlbersEqualArea as AlbersEqualArea,
)
from ._figure_grid import (
    AxesGrid as AxesGrid,
)
from ._figure_grid import (
    AzimuthalEquidistant as AzimuthalEquidistant,
)
from ._figure_grid import (
    EckertIV as EckertIV,
)
from ._figure_grid import (
    EqualEarth as EqualEarth,
)
from ._figure_grid import (
    Geostationary as Geostationary,
)
from ._figure_grid import (
    KavrayskiyVII as KavrayskiyVII,
)
from ._figure_grid import (
    LambertAzimuthalEqualArea as LambertAzimuthalEqualArea,
)
from ._figure_grid import (
    LambertConformal as LambertConformal,
)
from ._figure_grid import (
    Mercator as Mercator,
)
from ._figure_grid import (
    Miller as Miller,
)
from ._figure_grid import (
    Mollweide as Mollweide,
)
from ._figure_grid import (
    NorthPolarStereo as NorthPolarStereo,
)
from ._figure_grid import (
    Orthographic as Orthographic,
)
from ._figure_grid import (
    PlateCarree as PlateCarree,
)
from ._figure_grid import (
    Proj as Proj,
)
from ._figure_grid import (
    Robinson as Robinson,
)
from ._figure_grid import (
    RotatedPole as RotatedPole,
)
from ._figure_grid import (
    SouthPolarStereo as SouthPolarStereo,
)
from ._figure_grid import (
    Stereographic as Stereographic,
)
from ._figure_grid import (
    SubplotGrid as SubplotGrid,
)
from ._figure_grid import (
    TransverseMercator as TransverseMercator,
)
from ._figure_grid import (
    WinkelTripel as WinkelTripel,
)
from ._figure_grid import (
    adjust_text as adjust_text,
)
from ._figure_grid import (
    figure as figure,
)
from ._figure_grid import (
    journal_preset as journal_preset,
)
from ._figure_grid import (
    subplot as subplot,
)
from ._figure_grid import (
    subplots as subplots,
)
from ._figure_grid import (
    use_style as use_style,
)
from ._figure_guides import (
    _ColorbarAxesProxy as _ColorbarAxesProxy,
)
from ._figure_guides import (
    _ColorbarOutlineProxy as _ColorbarOutlineProxy,
)
from ._figure_guides import (
    _ColorbarProxy as _ColorbarProxy,
)
from ._figure_guides import (
    _FigureGuidesMixin,
)
from ._figure_interactive import (
    _FigureInteractiveMixin,
)
from ._figure_helpers import (
    _coerce_spacing_pt as _coerce_spacing_pt,
    _format_figure_facecolor_rgba,
    _normalize_figure_facecolor,
)
from ._plotato import FigureHandle, available_backends
from ._typing import (
    BackendName,
    ColorLike,
)
from .axes import (
    Axes,
)
from .legends import (
    _build_legend_entries,
    _handle_to_entry_dict,
)
from .legends import _resolve_country_geometry as _legend_resolve_country_geometry
from .rc import rc

if TYPE_CHECKING:
    from .viewer import LiveViewerSession
from ._figure_core_proxies import (
    _FigureRenderer as _FigureRenderer,
    _LIVE_MUTATING_PREFIXES as _LIVE_MUTATING_PREFIXES,
    _LiveSyncHandle as _LiveSyncHandle,
    _FigureCanvas as _FigureCanvas,
    _FigureTransformProxy as _FigureTransformProxy,
)
from ._figure_core_init import _FigureCoreInitMixin
from ._figure_core_layout import _FigureCoreLayoutMixin
from ._figure_core_lifecycle import _FigureCoreLifecycleMixin
from ._figure_core_show import _FigureCoreShowMixin
from ._figure_core_format import _FigureCoreFormatMixin
from ._figure_core_axes import _FigureCoreAxesMixin

_LOGGER = logging.getLogger("plotato")

Proj.__module__ = __name__


AxesGrid.__module__ = __name__


# Route Axes.legend() through the unified, spec-aware legend entry builder.
_axes_mod._handle_to_entry_dict = _handle_to_entry_dict


_axes_mod._build_legend_entries = _build_legend_entries


_INTERACTIVE_MODE: bool = False


_CURRENT_FIGURE: Figure | None = None


_BACKEND_ALIASES: dict[str, str] = {
    "auto": "auto",
    "wgpu-fast": "wgpu-fast",
    "wgpu_fast": "wgpu-fast",
    "fast": "wgpu-fast",
    "gpu-fast": "wgpu-fast",
    "gpu_fast": "wgpu-fast",
    "wgpu-quality": "wgpu-quality",
    "wgpu_quality": "wgpu-quality",
    "quality": "wgpu-quality",
    "gpu": "wgpu-quality",
    "wgpu": "wgpu-quality",
    "cpu": "cpu",
    "cpu-raster": "cpu",
    "cpu_raster": "cpu",
    "tiny-skia": "cpu",
    "tiny_skia": "cpu",
    "skia": "cpu",
    "resvg": "cpu",
    "svg": "svg",
    "pdf": "pdf",
    "html": "html",
    "typst": "typst",
    "typ": "typst",
    "latex": "typst",
}


_CURRENT_BACKEND: str = "auto"


if rc.is_explicit("backend"):
    _rc_backend = rc.get("backend")
    if isinstance(_rc_backend, str) and _rc_backend.strip():
        _CURRENT_BACKEND = _rc_backend.strip()


_NOTEBOOK_FORMATS: frozenset[str] = frozenset({"auto", "png", "svg", "html", "pdf"})


_CURRENT_NOTEBOOK_FORMAT: str = "auto"


_SHOW_MODES: frozenset[str] = frozenset({"auto", "inline", "gpui"})


_CURRENT_SHOW_MODE: str = "auto"


def set_show_mode(mode: str) -> str:
    """Set how ``fig.show()`` displays figures (``"auto"``, ``"inline"``, or ``"gpui"``).

    Parameters
    ----------
    mode : {'auto', 'inline', 'gpui', 'window', 'desktop', 'native'}
        Display target mode; ``"window"``, ``"desktop"``, and ``"native"`` map to ``"gpui"``.

    Returns
    -------
    str
        Canonical active show mode (``"auto"``, ``"inline"``, or ``"gpui"``).
    """
    global _CURRENT_SHOW_MODE
    if not isinstance(mode, str):
        raise TypeError(f"show mode must be a str, got {type(mode).__name__}")
    key = mode.strip().lower()
    if key in ("window", "desktop", "native"):
        key = "gpui"
    if key not in _SHOW_MODES:
        raise ValueError(
            f"Unknown show mode {mode!r}; expected one of {sorted(_SHOW_MODES)}"
        )
    _CURRENT_SHOW_MODE = key
    return _CURRENT_SHOW_MODE


def get_show_mode() -> str:
    """Return the active ``fig.show()`` display mode.

    Returns
    -------
    str
        Active mode: ``"auto"``, ``"inline"``, or ``"gpui"``.
    """
    return _CURRENT_SHOW_MODE


def set_notebook_format(fmt: str) -> str:
    """Set the default inline display format for Zed REPL, Jupytext, and Jupyter notebooks.

    Parameters
    ----------
    fmt : {'auto', 'png', 'svg', 'html'}
        Inline MIME format preference for notebook rich display hooks.

    Returns
    -------
    str
        Normalized active notebook display format string.
    """
    global _CURRENT_NOTEBOOK_FORMAT
    if not isinstance(fmt, str):
        raise TypeError(f"notebook format must be a str, got {type(fmt).__name__}")
    key = fmt.strip().lower()
    if key not in _NOTEBOOK_FORMATS:
        raise ValueError(
            f"Unknown notebook format {fmt!r}; expected one of {sorted(_NOTEBOOK_FORMATS)}"
        )
    _CURRENT_NOTEBOOK_FORMAT = key
    return _CURRENT_NOTEBOOK_FORMAT


def get_notebook_format() -> str:
    """Return the active inline display format for Zed REPL, Jupytext, and Jupyter notebooks.

    Returns
    -------
    str
        Current format preference (``"auto"``, ``"png"``, ``"svg"``, or ``"html"``).
    """
    return _CURRENT_NOTEBOOK_FORMAT


def _is_interactive_terminal() -> bool:
    """Return True when running inside an interactive Python terminal / REPL."""
    return bool(getattr(sys, "ps1", None)) or bool(sys.flags.interactive)


def _is_zmq_notebook_kernel() -> bool:
    """Return True when running inside a Jupyter / Zed REPL ZMQ kernel."""
    ip = None
    ip_mod = sys.modules.get("IPython")
    if ip_mod is not None:
        try:
            get_ipython = getattr(ip_mod, "get_ipython", None)
            if callable(get_ipython):
                ip = get_ipython()
        except (AttributeError, RuntimeError, TypeError):
            ip = None
    if ip is None:
        builtin_get_ip = (
            __builtins__.get("get_ipython")
            if isinstance(__builtins__, dict)
            else getattr(__builtins__, "get_ipython", None)
        )
        if callable(builtin_get_ip):
            try:
                ip = builtin_get_ip()
            except (AttributeError, RuntimeError, TypeError):
                ip = None
    if ip is None:
        return False
    return "ZMQ" in type(ip).__name__


def _normalize_backend(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"backend name must be a str, got {type(name).__name__}")
    key = name.strip().lower()
    if key not in _BACKEND_ALIASES:
        from .rosti import rosti_error as _rosti_error

        raise ValueError(
            _rosti_error(
                "backend",
                f"Unknown backend {name!r}; expected one of {available_backends()}",
                value=name,
                candidates=available_backends(),
            )
        )
    return _BACKEND_ALIASES[key]


def set_backend(name: BackendName | str) -> str:
    """Set the global default Plotato rendering backend.

    Parameters
    ----------
    name : BackendName or str
        Backend identifier (``"auto"``, ``"wgpu"``, ``"wgpu-fast"``, ``"wgpu-quality"``,
        ``"cpu"``, ``"svg"``, ``"pdf"``, ``"html"``, or ``"typst"``).

    Returns
    -------
    str
        Canonical normalized active backend name.
    """
    global _CURRENT_BACKEND
    _CURRENT_BACKEND = _normalize_backend(name)
    try:
        from . import backends as _backends_mod

        mapped = (
            "wgpu"
            if _CURRENT_BACKEND in ("auto", "wgpu-fast", "wgpu-quality")
            else _CURRENT_BACKEND
        )
        if mapped in _backends_mod._REGISTRY:
            _backends_mod._ACTIVE_BACKEND = mapped
            rc["backend"] = mapped
    except (ImportError, AttributeError, KeyError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "figure.set_backend: suppressed %s: %s", type(_exc).__name__, _exc
        )
    return _CURRENT_BACKEND


def get_backend() -> str:
    """Return the currently active global Plotato rendering backend.

    Returns
    -------
    str
        Canonical name of the currently active global backend.
    """
    return _CURRENT_BACKEND


class Figure(
    _FigureCoreInitMixin,
    _FigureCoreLayoutMixin,
    _FigureCoreLifecycleMixin,
    _FigureCoreShowMixin,
    _FigureCoreFormatMixin,
    _FigureCoreAxesMixin,
    _FigureGuidesMixin,
    _FigureExportMixin,
    _FigureInteractiveMixin,
):
    """High-level Plotato figure wrapping a native Rust ``FigureHandle``.

    Usually constructed via :func:`plotato.subplots` or :func:`plotato.figure`.

    Parameters
    ----------
    handle : FigureHandle
        Native Rust figure specification handle.
    nrows : int, default 1
        Number of grid rows in the subplot layout.
    ncols : int, default 1
        Number of grid columns in the subplot layout.
    axes_list : list of Axes, optional
        Pre-built :class:`Axes` wrappers corresponding to ``handle.axes_ids()``.
    backend : str, optional
        Per-figure default rendering backend override.
    cells : sequence of tuple of 4 int, optional
        Mosaic cell spans ``(row, col, rowspan, colspan)`` aligned with ``axes_list``.
    text_mode : {'mathtext', 'typst', 'plain'}, optional
        Text interpretation mode applied to all figure text elements.
    typst_preamble : str, optional
        Optional Typst preamble emitted after page/text setup during Typst export.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 6.0, 120)
    >>> fig, ax = plt.subplots(figsize=(5.5, 3.5))
    >>> ax.plot(t, np.exp(-0.3 * t) * np.cos(2.0 * t), color="#2563eb")
    >>> fig.format(suptitle="Damped Oscillation")
    >>> assert len(fig.axes) == 1
    """

    def __init__(
        self,
        handle: FigureHandle,
        nrows: int = 1,
        ncols: int = 1,
        axes_list: list[Axes] | None = None,
        backend: str | None = None,
        cells: Sequence[tuple[int, int, int, int]] | None = None,
        text_mode: str | None = None,
        typst_preamble: str | None = None,
    ) -> None:
        global _CURRENT_FIGURE
        self._handle = handle
        self._nrows = int(nrows)
        self._ncols = int(ncols)
        self._backend: str | None = (
            _normalize_backend(backend) if backend is not None else None
        )
        self._text_mode_explicit: bool = False
        self._typst_preamble_explicit: bool = False
        self._figure_defaults: dict[str, object] = {}
        if text_mode is not None:
            self.set_text_mode(text_mode)
        if typst_preamble is not None:
            self.set_typst_preamble(typst_preamble)
        if axes_list is not None:
            self._axes = list(axes_list)
        else:
            self._axes = [Axes(self, handle, ax_id) for ax_id in handle.axes_ids()]
        if cells is not None:
            self._grid = AxesGrid(
                self._axes, self._nrows, self._ncols, cells=cells, figure=self
            )
        elif len(self._axes) == self._nrows * self._ncols:
            self._grid = AxesGrid(self._axes, self._nrows, self._ncols, figure=self)
        else:
            self._grid = None
        self._external_slots: dict[int, object] = {}
        self._datashade_axes: dict[int, object] = {}
        self._live_axes_wrappers: weakref.WeakSet[Any] = weakref.WeakSet(self._axes)
        self._guide_queue: dict[
            tuple[str, tuple[object, ...], str], dict[str, Any]
        ] = {}
        self._pending_1d_colorbars: dict[
            tuple[tuple[object, ...], str], dict[str, Any]
        ] = {}
        self._layout_options: dict[str, object] = {}
        self._tight_effective: bool = bool(dict.__getitem__(rc, "subplots.tight"))
        self._wspace_explicit: bool = False
        self._hspace_explicit: bool = False
        self._wspace_derived: bool = False
        self._hspace_derived: bool = False
        self._innerpad_pt: float | None = None
        self._is_fresh_figure: bool = False
        self._refnum: int = 1
        self._refwidth_target: float | None = None
        self._refheight_target: float | None = None
        self._refaspect_target: float = 1.0
        self._refaspect_explicit: bool = False
        self._dpi: float = float(dict.__getitem__(rc, "dpi"))
        self.stale: bool = False
        self._last_legend_entries: list[dict[str, Any]] | None = None
        self._last_legend_ref: Any = None
        self._live_viewer: LiveViewerSession | None = None
        self._syncing_live_viewer: bool = False
        self._has_streams: bool = False
        self._canvas = _FigureCanvas(self)
        self._trans_figure_proxy: _FigureTransformProxy | None = None
        self.patches: list[object] = []
        self.artists: list[object] = []
        self.lines: list[object] = []
        self._added_axes: list[Axes] = []
        self._implicit_canvas_hidden: bool = False
        self._implicit_canvas_ax: Axes | None = None
        self._figure_patch_axes: Axes | None = None
        self._figure_axes_rects: list[
            tuple[Axes, Axes, tuple[float, float, float, float]]
        ] = []
        self._subplots_adjust_params: dict[str, float] = {}
        self._control_callbacks: dict[str, list[object]] = {}
        self._selection_callbacks: dict[str, list[object]] = {}
        _CURRENT_FIGURE = self

    def set_facecolor(self, color: ColorLike | None) -> Figure:
        """Set or reset the figure background color.

        Parameters
        ----------
        color : str, tuple, array-like, or None
            Background color as a hex string (``"#rgb"``, ``"#rrggbb"``,
            ``"#rrggbbaa"``), CSS/Matplotlib/OpenColor named color (e.g.
            ``"white"``, ``"tab:blue"``), grayscale string (e.g. ``"0.95"``),
            ``"none"``/``"transparent"`` for a transparent canvas, RGB/RGBA
            tuple with channels in ``[0, 1]``, or ``None`` to reset to the
            active theme default.

        Returns
        -------
        Figure
            This figure for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> fig.set_facecolor("#f5f5f5")
        >>> assert fig.get_facecolor() == "#f5f5f5"
        """
        normalized = _normalize_figure_facecolor(color)
        self._handle.set_figure_facecolor_override(normalized)
        if normalized is None:
            self._figure_defaults.pop("facecolor", None)
        else:
            self._figure_defaults["facecolor"] = normalized
        return self

    def get_facecolor(self) -> str:
        """Return the effective figure background color as a hex string or ``"none"``.

        Returns
        -------
        str
            Current explicit figure facecolor override (e.g. ``"#f5f5f5"``,
            ``"#1f77b480"``, or ``"none"``), or the active theme's default
            figure background color when no override is set.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> assert fig.get_facecolor() == "#ffffff"
        """
        override = self._handle.get_figure_facecolor_override()
        if override is not None:
            return str(override)
        spec_theme = json.loads(self._handle.spec_meta_json()).get("theme")
        if isinstance(spec_theme, dict):
            fc = spec_theme.get("figure_facecolor")
            if isinstance(fc, dict):
                return _format_figure_facecolor_rgba(
                    float(fc.get("r", 1.0)),
                    float(fc.get("g", 1.0)),
                    float(fc.get("b", 1.0)),
                    float(fc.get("a", 1.0)),
                )
        return "#ffffff"

    @property
    def transFigure(self) -> _FigureTransformProxy:
        """Cached normalized figure-fraction-to-pixel transform proxy (``fig.transFigure``).

        Maps normalized figure coordinates ``(u, v) in [0, 1]^2`` to display
        pixels using the solved figure size from ``layout_json()``. Accepted by
        ``fig.text(..., transform=fig.transFigure)``, ``ax.text(..., transform=fig.transFigure)``,
        ``ax.annotate(..., xycoords=fig.transFigure)``, ``ax.add_patch(...)``, and
        ``ax.inset_axes(..., transform=fig.transFigure)``.

        Returns
        -------
        _FigureTransformProxy
            Cached transform proxy bound to this figure with
            ``_plotato_coord_system == "figure"``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 40)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x))
        >>> fig.text(0.5, 0.97, "Overview", transform=fig.transFigure, ha="center")
        >>> assert len(fig.to_svg()) > 0
        """
        if self._trans_figure_proxy is None:
            self._trans_figure_proxy = _FigureTransformProxy(self)
        return self._trans_figure_proxy

    def __or__(self, other: object) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("h", self, other)
        return NotImplemented

    def __ror__(self, other: object) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("h", other, self)
        return NotImplemented

    def __truediv__(self, other: object) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("v", self, other)
        return NotImplemented

    def __rtruediv__(self, other: object) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("v", other, self)
        return NotImplemented

    def close(self) -> None:
        """Close any open live viewer window associated with this figure and release it."""
        global _CURRENT_FIGURE
        viewer = self._live_viewer
        self._detach_live_sync()
        if viewer is not None:
            viewer.close()
        if _CURRENT_FIGURE is self:
            _CURRENT_FIGURE = None


def close(fig: Figure | str | None = None) -> None:
    """Close a figure (and any open live viewer window) and release the current-figure reference.

    Parameters
    ----------
    fig : Figure, 'all', or None, optional
        Specific :class:`Figure` to close, ``"all"`` or ``None`` to close the most
        recently created active figure.
    """
    global _CURRENT_FIGURE
    if fig is None or fig == "all":
        target = _CURRENT_FIGURE
        _CURRENT_FIGURE = None
        if target is not None:
            target.close()
        return None
    if isinstance(fig, Figure):
        fig.close()
        return None
    if fig is _CURRENT_FIGURE:
        _CURRENT_FIGURE = None
    return None


def legend(*args: Any, **kwargs: Any) -> Any:
    """Top-level legend helper forwarding to the passed or most recently created :class:`Figure` or :class:`Axes`.

    Parameters
    ----------
    *args : Any
        Optional leading :class:`Figure` or :class:`Axes` target followed by positional
        arguments forwarded to ``.legend(...)``.
    **kwargs : Any
        Keyword options forwarded directly to :meth:`Figure.legend` or :meth:`Axes.legend`.

    Returns
    -------
    Figure or Axes
        Return value of the delegated ``.legend(...)`` call.
    """
    if args and isinstance(args[0], (Figure, Axes)):
        return args[0].legend(*args[1:], **kwargs)
    if _CURRENT_FIGURE is None:
        fig = figure()
        return fig.legend(*args, **kwargs)
    return _CURRENT_FIGURE.legend(*args, **kwargs)


legend._resolve_country_geometry = _legend_resolve_country_geometry  # type: ignore[attr-defined]


def show(*args: Any, **kwargs: Any) -> None:
    """Top-level display helper forwarding to :meth:`Figure.show` when passed a :class:`Figure`.

    Parameters
    ----------
    *args : Any
        Optional leading :class:`Figure` instance followed by positional arguments for
        :meth:`Figure.show`.
    **kwargs : Any
        Keyword arguments (``title``, ``window``, ``block``) forwarded to :meth:`Figure.show`.
    """
    if args and isinstance(args[0], Figure):
        args[0].show(*args[1:], **kwargs)
    return None


def ion() -> None:
    """Enable interactive mode so ``fig.show()`` defaults to non-blocking live-updating windows."""
    global _INTERACTIVE_MODE
    _INTERACTIVE_MODE = True


def ioff() -> None:
    """Disable interactive mode so standalone scripts block on ``fig.show()`` by default."""
    global _INTERACTIVE_MODE
    _INTERACTIVE_MODE = False


def isinteractive() -> bool:
    """Return whether interactive mode (:func:`ion`) is currently enabled.

    Returns
    -------
    bool
        ``True`` when interactive non-blocking mode is active, else ``False``.
    """
    return _INTERACTIVE_MODE


switch_backend = set_backend
