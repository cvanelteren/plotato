"""Figure, AxesGrid, and top-level `subplots` / `figure` entrypoints for Plotato."""

from __future__ import annotations

import json
import math
import sys
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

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
    _apply_axes_projection,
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
    _coerce_color_arg,
    _coerce_label_list,
    _coerce_spacing_pt,
    _coerce_unit_in,
    _format_axes_list,
    _format_figure_facecolor_rgba,
    _norm_index,
    _normalize_figure_facecolor,
    _parse_share_arg,
)
from ._plotato import FigureHandle, available_backends
from ._typing import (
    BackendName,
    Unpack,
    _FigureAxesBroadcastKwargs,
)
from .axes import (
    Axes,
    _Affine2D,
    _Bbox,
    _CompositeTransform,
)
from .legends import (
    _build_legend_entries,
    _handle_to_entry_dict,
)
from .legends import _resolve_country_geometry as _legend_resolve_country_geometry
from .rc import rc
from .units import units

if TYPE_CHECKING:
    from .gridspec import GridSpec
    from .viewer import LiveViewerSession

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
        except Exception:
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
            except Exception:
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
    except Exception:
        pass
    return _CURRENT_BACKEND


def get_backend() -> str:
    """Return the currently active global Plotato rendering backend.

    Returns
    -------
    str
        Canonical name of the currently active global backend.
    """
    return _CURRENT_BACKEND


class _FigureRenderer:
    """Lightweight renderer proxy for Matplotlib/UltraPlot compatibility."""

    def __init__(self, figure: Figure) -> None:
        self.figure = figure


_LIVE_MUTATING_PREFIXES: tuple[str, ...] = (
    "add_",
    "set_",
    "format_",
    "configure_",
    "clear_",
    "remove_",
    "update_",
    "patch_",
    "create_",
    "apply_",
    "register_",
    "inherit_",
)


class _LiveSyncHandle:
    """Zero-overhead transparent proxy over `FigureHandle` active only while a live window is open."""

    __slots__ = ("_raw", "_fig_ref")

    def __init__(self, raw_handle: FigureHandle, figure: Figure) -> None:
        if isinstance(raw_handle, _LiveSyncHandle):
            raw_handle = raw_handle._raw
        self._raw: FigureHandle = raw_handle
        self._fig_ref = weakref.ref(figure)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._raw, name)
        if not name.startswith(_LIVE_MUTATING_PREFIXES) or not callable(attr):
            return attr
        fig_ref = self._fig_ref

        def _sync_call(*args: Any, **kwargs: Any) -> Any:
            result = attr(*args, **kwargs)
            fig = fig_ref()
            if fig is not None:
                fig._notify_live_viewer()
            return result

        return _sync_call


class _FigureCanvas:
    """Lightweight canvas proxy (`fig.canvas`) for Matplotlib/UltraPlot compatibility."""

    def __init__(self, figure: Figure) -> None:
        self.figure = figure
        self._renderer = _FigureRenderer(figure)

    def draw(self) -> None:
        """Flush pending guides, solve layout, and notify any open live viewer window."""
        self.figure._flush_guide_queue()
        self.figure._handle.layout_json()
        self.figure._notify_live_viewer()

    def draw_idle(self) -> None:
        """Trigger a canvas redraw (Matplotlib compatibility alias for :meth:`draw`)."""
        self.draw()

    def get_renderer(self) -> _FigureRenderer:
        """Return the lightweight renderer proxy associated with this canvas.

        Returns
        -------
        _FigureRenderer
            Matplotlib-compatible renderer proxy referencing the parent figure.
        """
        return self._renderer


class _FigureTransformProxy:
    """Live normalized figure-fraction-to-pixel transform proxy (``fig.transFigure``)."""

    __slots__ = ("_figure", "_inverse")

    def __init__(self, figure: Figure, inverse: bool = False) -> None:
        self._figure = figure
        self._inverse = bool(inverse)

    @property
    def _plotato_coord_system(self) -> str | None:
        if self._inverse:
            return None
        return "figure"

    def _figure_box_px(self) -> tuple[float, float]:
        dpi = float(getattr(self._figure, "dpi", 150.0))
        handle = getattr(self._figure, "_handle", None)
        if handle is not None and hasattr(handle, "layout_json"):
            try:
                layout = json.loads(handle.layout_json())
                raw_dpi = layout.get("dpi")
                if raw_dpi is not None and float(raw_dpi) > 0.0:
                    dpi = float(raw_dpi)
                scale = dpi / 72.0
                fw_pt = float(layout.get("figure_width_pt", 0.0))
                fh_pt = float(layout.get("figure_height_pt", 0.0))
                if (
                    math.isfinite(fw_pt)
                    and fw_pt > 0.0
                    and math.isfinite(fh_pt)
                    and fh_pt > 0.0
                ):
                    return (max(1.0, fw_pt * scale), max(1.0, fh_pt * scale))
            except Exception:
                pass
        get_size = getattr(self._figure, "get_size_inches", None)
        if callable(get_size):
            try:
                w_in, h_in = get_size()
                return (max(1.0, float(w_in) * dpi), max(1.0, float(h_in) * dpi))
            except Exception:
                pass
        return (6.4 * dpi, 4.8 * dpi)

    def transform(self, values: Any) -> np.ndarray:
        """Transform 2D point(s) between normalized figure coords ``[0, 1]^2`` and display pixels.

        Parameters
        ----------
        values : array-like of shape (2,) or (N, 2)
            Single ``(x, y)`` pair or array of 2D coordinates in figure fraction (or
            display pixels when inverted).

        Returns
        -------
        numpy.ndarray
            Transformed float64 coordinate array with the same shape as ``values``.
        """
        arr = np.asarray(values, dtype=np.float64)
        is_1d = arr.ndim == 1
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.float64)
        pts = arr.reshape(1, 2) if is_1d else arr.reshape(-1, 2)
        fw_px, fh_px = self._figure_box_px()
        out = np.empty_like(pts, dtype=np.float64)
        if not self._inverse:
            out[:, 0] = pts[:, 0] * fw_px
            out[:, 1] = pts[:, 1] * fh_px
        else:
            out[:, 0] = pts[:, 0] / fw_px
            out[:, 1] = pts[:, 1] / fh_px
        return out[0] if is_1d else out

    def transform_point(self, point: Sequence[float]) -> np.ndarray:
        """Transform a single 2D point ``(u, v)``.

        Parameters
        ----------
        point : sequence of 2 float
            Coordinate pair ``(u, v)`` to transform.

        Returns
        -------
        numpy.ndarray
            1D float64 array of shape ``(2,)`` with the transformed coordinates.
        """
        pt = np.asarray(point, dtype=np.float64).ravel()
        return self.transform(pt[:2])

    def transform_bbox(self, bbox: _Bbox) -> _Bbox:
        """Transform a bounding box through this figure transform.

        Parameters
        ----------
        bbox : _Bbox
            Axis-aligned bounding box to map through this transform.

        Returns
        -------
        _Bbox
            New transformed bounding box instance.
        """
        return bbox.transformed(self)

    def inverted(self) -> _FigureTransformProxy:
        """Return the inverse figure transform proxy.

        Returns
        -------
        _FigureTransformProxy
            Inverse transform mapping display pixels back to figure fractions (or vice versa).
        """
        return _FigureTransformProxy(self._figure, inverse=not self._inverse)

    def __add__(self, other: Any) -> Any:
        if hasattr(other, "transform"):
            return _CompositeTransform(self, other)
        return NotImplemented

    def __radd__(self, other: Any) -> Any:
        if hasattr(other, "transform"):
            return _CompositeTransform(other, self)
        return NotImplemented

    def __repr__(self) -> str:
        inv_s = ", inverse=True" if self._inverse else ""
        return f"_FigureTransformProxy(coord_system='figure'{inv_s})"


class Figure(_FigureGuidesMixin, _FigureExportMixin, _FigureInteractiveMixin):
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
        self._figure_defaults: dict[str, Any] = {}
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
        self._external_slots: dict[int, Any] = {}
        self._datashade_axes: dict[int, Any] = {}
        self._live_axes_wrappers: weakref.WeakSet[Any] = weakref.WeakSet(self._axes)
        self._guide_queue: dict[tuple[str, tuple[Any, ...], str], dict[str, Any]] = {}
        self._pending_1d_colorbars: dict[
            tuple[tuple[Any, ...], str], dict[str, Any]
        ] = {}
        self._layout_options: dict[str, Any] = {}
        self._tight_effective: bool = bool(rc["subplots.tight"])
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
        self._dpi: float = float(rc["dpi"])
        self.stale: bool = False
        self._last_legend_entries: list[dict[str, Any]] | None = None
        self._last_legend_ref: Any = None
        self._live_viewer: LiveViewerSession | None = None
        self._syncing_live_viewer: bool = False
        self._has_streams: bool = False
        self._canvas = _FigureCanvas(self)
        self._trans_figure_proxy: _FigureTransformProxy | None = None
        self.patches: list[Any] = []
        self.artists: list[Any] = []
        self.lines: list[Any] = []
        self._added_axes: list[Axes] = []
        self._implicit_canvas_hidden: bool = False
        self._implicit_canvas_ax: Axes | None = None
        self._figure_patch_axes: Axes | None = None
        self._figure_axes_rects: list[
            tuple[Axes, Axes, tuple[float, float, float, float]]
        ] = []
        self._subplots_adjust_params: dict[str, float] = {}
        self._control_callbacks: dict[str, list[Any]] = {}
        self._selection_callbacks: dict[str, list[Any]] = {}
        _CURRENT_FIGURE = self

    @property
    def dpi(self) -> float:
        """Figure resolution in dots per inch (Matplotlib compatibility)."""
        return float(self._dpi)

    @dpi.setter
    def dpi(self, value: float) -> None:
        self._dpi = float(value)
        self._handle.set_dpi(self._dpi)

    @property
    def text_mode(self) -> str:
        """Active text interpretation mode (``"mathtext"``, ``"typst"``, or ``"plain"``)."""
        return str(self._handle.get_text_mode())

    @text_mode.setter
    def text_mode(self, mode: str) -> None:
        self.set_text_mode(mode)

    def set_text_mode(self, mode: str) -> Figure:
        """Set text interpretation mode for all text rendered on this figure.

        Parameters
        ----------
        mode : {'mathtext', 'typst', 'plain'}
            Text parser mode: Plotato native LaTeX-like ``"mathtext"``, native
            ``"typst"`` markup, or literal ``"plain"`` strings.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if not isinstance(mode, str):
            raise ValueError(
                f"Invalid text_mode {mode!r}; expected 'mathtext', 'typst', or 'plain'"
            )
        self._handle.set_text_mode(mode)
        self._text_mode_explicit = True
        self._figure_defaults["text_mode"] = self._handle.get_text_mode()
        return self

    @property
    def typst_preamble(self) -> str | None:
        """Optional Typst preamble emitted after ``#set page(...)`` and ``#set text(...)``."""
        return self._handle.get_typst_preamble()

    @typst_preamble.setter
    def typst_preamble(self, preamble: str | None) -> None:
        self.set_typst_preamble(preamble)

    def set_typst_preamble(self, preamble: str | None) -> Figure:
        """Set or clear the Typst preamble injected into Typst exports.

        Parameters
        ----------
        preamble : str or None
            Typst macro/package definitions inserted into standalone Typst exports,
            or ``None`` to clear any custom preamble.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if preamble is not None and not isinstance(preamble, str):
            raise ValueError(
                f"Invalid typst_preamble {preamble!r}; expected str or None"
            )
        self._handle.set_typst_preamble(preamble)
        self._typst_preamble_explicit = True
        cur_pre = self._handle.get_typst_preamble()
        if cur_pre is None:
            self._figure_defaults.pop("typst_preamble", None)
        else:
            self._figure_defaults["typst_preamble"] = cur_pre
        return self

    def set_facecolor(self, color: Any) -> Figure:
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
    def dpi_scale_trans(self) -> _Affine2D:
        """Inches-to-pixels scale transform for Matplotlib/Seaborn compatibility."""
        return _Affine2D().scale(float(self._dpi))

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

    def __repr__(self) -> str:
        return f"Figure(grid=({self._nrows}, {self._ncols}), axes={len(self._axes)})"

    def __or__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("h", self, other)
        return NotImplemented

    def __ror__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("h", other, self)
        return NotImplemented

    def __truediv__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("v", self, other)
        return NotImplemented

    def __rtruediv__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("v", other, self)
        return NotImplemented

    @property
    def axes(self) -> list[Axes]:
        """List of active user-facing :class:`Axes` belonging to this figure."""
        out = [
            a
            for a in self._axes
            if not getattr(a, "_is_internal_backing_canvas", False)
            and not (self._implicit_canvas_hidden and a is self._implicit_canvas_ax)
        ]
        seen = {id(a) for a in out}
        for a in self._added_axes:
            if id(a) not in seen:
                seen.add(id(a))
                out.append(a)
        return out

    def get_axes(self) -> list[Axes]:
        """Return the list of active :class:`Axes` belonging to this figure.

        Returns
        -------
        list of Axes
            Active grid and positioned axes on this figure in creation order.
        """
        return self.axes

    @property
    def subplotgrid(self) -> AxesGrid:
        """Return the figure's `AxesGrid` (`SubplotGrid`)."""
        if self._grid is not None:
            return self._grid
        return AxesGrid(self._axes, 1, len(self._axes), figure=self)

    @property
    def canvas(self) -> _FigureCanvas:
        """Return the lightweight canvas proxy for Matplotlib/UltraPlot compatibility."""
        return self._canvas

    def auto_layout(self) -> Figure:
        """Flush queued guides and solve figure layout, preserving explicit ``refwidth`` and ``refaspect``.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        self._flush_guide_queue()
        if (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and 1 <= self._refnum <= len(self._axes)
        ):
            ref_id = self._axes[self._refnum - 1]._id
            target_w = float(self._refwidth_target)
            target_h = (
                float(self._refheight_target)
                if self._refheight_target is not None and self._refheight_target > 0.0
                else (target_w / max(float(self._refaspect_target), 1e-6))
            )

            def _measure() -> tuple[float, float, float, float] | None:
                layout = json.loads(self._handle.layout_json())
                fw = float(layout.get("figure_width_pt", 0.0)) / 72.0
                fh = float(layout.get("figure_height_pt", 0.0)) / 72.0
                for ax_item in layout.get("axes", ()):
                    if ax_item.get("axes_id") == ref_id:
                        pb = ax_item.get("plot_box")
                        if isinstance(pb, dict) and fw > 0.0 and fh > 0.0:
                            return (
                                fw,
                                fh,
                                float(pb.get("width", 0.0)) / 72.0,
                                float(pb.get("height", 0.0)) / 72.0,
                            )
                return None

            m0 = _measure()
            if m0 is not None:
                fw0, fh0, rw0, rh0 = m0
                need_w = rw0 > 1e-6 and abs(target_w - rw0) > 1e-4 * target_w
                need_h = rh0 > 1e-6 and abs(target_h - rh0) > 1e-4 * target_h
                if need_w or need_h:
                    # Independently solve figure width (for refwidth) and figure height
                    # (for refheight = refwidth / refaspect) so attached panels never
                    # squash rows vertically when adjusting width.
                    fw1 = max(0.5, fw0 * (target_w / rw0)) if need_w else fw0
                    fh1 = max(0.5, fh0 * (target_h / rh0)) if need_h else fh0
                    self._handle.set_size_in(fw1, fh1)
                    prev_fw, prev_fh, prev_rw, prev_rh = fw0, fh0, rw0, rh0
                    for _ in range(12):
                        m1 = _measure()
                        if m1 is None:
                            break
                        cur_fw, cur_fh, rw1, rh1 = m1
                        w_ok = abs(target_w - rw1) <= 1e-4 * target_w
                        h_ok = abs(target_h - rh1) <= 1e-4 * target_h
                        if w_ok and h_ok:
                            break
                        if w_ok:
                            next_fw = cur_fw
                        else:
                            dw = rw1 - prev_rw
                            if abs(dw) > 1e-7 and abs(cur_fw - prev_fw) > 1e-7:
                                next_fw = cur_fw + (target_w - rw1) * (
                                    (cur_fw - prev_fw) / dw
                                )
                            else:
                                next_fw = cur_fw + (target_w - rw1)
                        if h_ok:
                            next_fh = cur_fh
                        else:
                            dh = rh1 - prev_rh
                            if abs(dh) > 1e-7 and abs(cur_fh - prev_fh) > 1e-7:
                                next_fh = cur_fh + (target_h - rh1) * (
                                    (cur_fh - prev_fh) / dh
                                )
                            else:
                                next_fh = cur_fh + (target_h - rh1)
                        next_fw = max(0.5, min(200.0, next_fw))
                        next_fh = max(0.5, min(200.0, next_fh))
                        prev_fw, prev_fh, prev_rw, prev_rh = cur_fw, cur_fh, rw1, rh1
                        self._handle.set_size_in(next_fw, next_fh)
        self._handle.layout_json()
        return self

    def subplots_adjust(
        self,
        left: float | None = None,
        bottom: float | None = None,
        right: float | None = None,
        top: float | None = None,
        wspace: float | None = None,
        hspace: float | None = None,
    ) -> Figure:
        """Adjust subplot outer margins and inter-axes spacing using Matplotlib conventions.

        Parameters
        ----------
        left, right, bottom, top : float, optional
            Subplot region bounds as fractions of figure width/height in ``[0, 1]``
            (with ``left < right`` and ``bottom < top``).
        wspace, hspace : float, optional
            Horizontal/vertical gap between subplots as non-negative fractions of the
            average subplot width/height.

        Returns
        -------
        Figure
            This figure for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 50)
        >>> fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.5))
        >>> axs[0].plot(x, np.sin(x)); axs[1].plot(x, np.cos(x))
        >>> fig.subplots_adjust(left=0.1, right=0.95, wspace=0.35)
        >>> assert len(fig.to_svg()) > 0
        """
        if all(v is None for v in (left, bottom, right, top, wspace, hspace)):
            return self

        def _check_finite(val: float, name: str) -> float:
            if isinstance(val, bool):
                raise TypeError(f"{name} must be a real number, not bool")
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"{name} must be finite, got {val!r}")
            return f

        vals: dict[str, float] = {}
        if left is not None:
            lf = _check_finite(left, "left")
            if not (0.0 <= lf < 1.0):
                raise ValueError(f"left must be in [0, 1), got {lf}")
            vals["left"] = lf
        if right is not None:
            rf = _check_finite(right, "right")
            if not (0.0 < rf <= 1.0):
                raise ValueError(f"right must be in (0, 1], got {rf}")
            vals["right"] = rf
        if bottom is not None:
            bf = _check_finite(bottom, "bottom")
            if not (0.0 <= bf < 1.0):
                raise ValueError(f"bottom must be in [0, 1), got {bf}")
            vals["bottom"] = bf
        if top is not None:
            tf = _check_finite(top, "top")
            if not (0.0 < tf <= 1.0):
                raise ValueError(f"top must be in (0, 1], got {tf}")
            vals["top"] = tf
        if wspace is not None:
            wf = _check_finite(wspace, "wspace")
            if wf < 0.0:
                raise ValueError(f"wspace must be non-negative, got {wf}")
            vals["wspace"] = wf
        if hspace is not None:
            hf = _check_finite(hspace, "hspace")
            if hf < 0.0:
                raise ValueError(f"hspace must be non-negative, got {hf}")
            vals["hspace"] = hf

        eff_left = vals.get("left", self._subplots_adjust_params.get("left"))
        eff_right = vals.get("right", self._subplots_adjust_params.get("right"))
        if eff_left is not None and eff_right is not None and eff_left >= eff_right:
            raise ValueError(f"left ({eff_left}) cannot be >= right ({eff_right})")
        eff_bottom = vals.get("bottom", self._subplots_adjust_params.get("bottom"))
        eff_top = vals.get("top", self._subplots_adjust_params.get("top"))
        if eff_bottom is not None and eff_top is not None and eff_bottom >= eff_top:
            raise ValueError(f"bottom ({eff_bottom}) cannot be >= top ({eff_top})")

        self._subplots_adjust_params.update(vals)
        self._apply_subplots_adjust()
        return self

    def get_size_inches(self) -> tuple[float, float]:
        """Return the current figure size ``(width, height)`` in inches.

        Returns
        -------
        tuple of (float, float)
            Solved ``(width_in, height_in)`` in inches.
        """
        try:
            layout = json.loads(self._handle.layout_json())
            fw_pt = float(layout.get("figure_width_pt", 0.0))
            fh_pt = float(layout.get("figure_height_pt", 0.0))
            if (
                math.isfinite(fw_pt)
                and fw_pt > 0.0
                and math.isfinite(fh_pt)
                and fh_pt > 0.0
            ):
                return (fw_pt / 72.0, fh_pt / 72.0)
        except Exception:
            pass
        try:
            sz = json.loads(self._handle.spec_meta_json()).get("size_in")
            if isinstance(sz, (list, tuple)) and len(sz) == 2:
                return (float(sz[0]), float(sz[1]))
        except Exception:
            pass
        return (6.4, 4.8)

    def _apply_subplots_adjust(self) -> None:
        """Recompute and push all stored Matplotlib ``subplots_adjust`` fractions to the layout solver."""
        params = self._subplots_adjust_params
        if not params:
            return
        layout_doc: dict[str, Any] = {}
        try:
            layout_doc = json.loads(self._handle.layout_json())
        except Exception:
            layout_doc = {}
        fw_pt = float(layout_doc.get("figure_width_pt", 0.0))
        fh_pt = float(layout_doc.get("figure_height_pt", 0.0))
        if not (
            math.isfinite(fw_pt)
            and fw_pt > 0.0
            and math.isfinite(fh_pt)
            and fh_pt > 0.0
        ):
            fig_w, fig_h = self.get_size_inches()
            fw_pt = float(fig_w) * 72.0
            fh_pt = float(fig_h) * 72.0

        eff_left = params.get("left")
        eff_right = params.get("right")
        eff_bottom = params.get("bottom")
        eff_top = params.get("top")

        l_pt = eff_left * fw_pt if eff_left is not None else None
        r_pt = (1.0 - eff_right) * fw_pt if eff_right is not None else None
        b_pt = eff_bottom * fh_pt if eff_bottom is not None else None
        t_pt = (1.0 - eff_top) * fh_pt if eff_top is not None else None

        # Apply explicit outer margins first when any spacing ratio depends on an omitted
        # opposite margin so `layout_json()` reports the exact actual solved edges at the
        # current figure size instead of substituting mismatched fixed fractions.
        if ("wspace" in params and (eff_left is None or eff_right is None)) or (
            "hspace" in params and (eff_bottom is None or eff_top is None)
        ):
            self._handle.set_grid_spacing(
                left_pad_pt=l_pt,
                right_pad_pt=r_pt,
                bottom_pad_pt=b_pt,
                top_pad_pt=t_pt,
            )
            try:
                layout_doc = json.loads(self._handle.layout_json())
                fw_pt = float(layout_doc.get("figure_width_pt") or fw_pt)
                fh_pt = float(layout_doc.get("figure_height_pt") or fh_pt)
            except Exception:
                pass

        ax_lays = layout_doc.get("axes") or []

        ws_pt: float | None = None
        if "wspace" in params:
            ncols = max(1, int(self._ncols))
            left_x_pt = l_pt if l_pt is not None else 0.125 * fw_pt
            right_x_pt = (fw_pt - r_pt) if r_pt is not None else 0.9 * fw_pt
            if (eff_left is None or eff_right is None) and ax_lays:
                xs0 = [
                    float(a["plot_box"]["x"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                xs1 = [
                    float(a["plot_box"]["x"]) + float(a["plot_box"]["width"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                if eff_left is None and xs0:
                    left_x_pt = min(xs0)
                if eff_right is None and xs1:
                    right_x_pt = max(xs1)
            avail_w_pt = max(1.0, right_x_pt - left_x_pt)
            avg_ax_w_pt = avail_w_pt / (ncols + max(0, ncols - 1) * params["wspace"])
            ws_pt = params["wspace"] * avg_ax_w_pt

        hs_pt: float | None = None
        if "hspace" in params:
            nrows = max(1, int(self._nrows))
            top_y_pt = t_pt if t_pt is not None else (1.0 - 0.88) * fh_pt
            bottom_y_pt = (fh_pt - b_pt) if b_pt is not None else (1.0 - 0.11) * fh_pt
            if (eff_bottom is None or eff_top is None) and ax_lays:
                ys0 = [
                    float(a["plot_box"]["y"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                ys1 = [
                    float(a["plot_box"]["y"]) + float(a["plot_box"]["height"])
                    for a in ax_lays
                    if isinstance(a.get("plot_box"), dict)
                ]
                if eff_top is None and ys0:
                    top_y_pt = min(ys0)
                if eff_bottom is None and ys1:
                    bottom_y_pt = max(ys1)
            avail_h_pt = max(1.0, bottom_y_pt - top_y_pt)
            avg_ax_h_pt = avail_h_pt / (nrows + max(0, nrows - 1) * params["hspace"])
            hs_pt = params["hspace"] * avg_ax_h_pt

        self._tight_effective = False
        self._layout_options["tight"] = False
        if ws_pt is not None:
            self._wspace_explicit = True
            self._wspace_derived = False
        if hs_pt is not None:
            self._hspace_explicit = True
            self._hspace_derived = False

        self._handle.set_grid_spacing(
            wspace_pt=ws_pt,
            hspace_pt=hs_pt,
            left_pad_pt=l_pt,
            right_pad_pt=r_pt,
            top_pad_pt=t_pt,
            bottom_pad_pt=b_pt,
        )

    @property
    def handle(self) -> FigureHandle:
        """Underlying native Rust ``FigureHandle`` (unwrapping any live viewer sync proxy)."""
        if isinstance(self._handle, _LiveSyncHandle):
            return self._handle._raw
        return self._handle

    @property
    def gridspec(self) -> Any:
        """Return a `GridSpec` representing this figure's grid geometry and spacing."""
        from .gridspec import GridSpec

        grid = json.loads(self._handle.spec_meta_json()).get("grid", {})
        wr = grid.get("width_ratios")
        hr = grid.get("height_ratios")
        w_ratios = wr if isinstance(wr, list) and len(wr) == self._ncols else None
        h_ratios = hr if isinstance(hr, list) and len(hr) == self._nrows else None
        return GridSpec(
            self._nrows,
            self._ncols,
            width_ratios=w_ratios,
            height_ratios=h_ratios,
            wspace=f"{grid['wspace_pt']}pt"
            if grid.get("wspace_pt") is not None
            else None,
            hspace=f"{grid['hspace_pt']}pt"
            if grid.get("hspace_pt") is not None
            else None,
            left=f"{grid['left_pad_pt']}pt"
            if grid.get("left_pad_pt") is not None
            else None,
            right=f"{grid['right_pad_pt']}pt"
            if grid.get("right_pad_pt") is not None
            else None,
            top=f"{grid['top_pad_pt']}pt"
            if grid.get("top_pad_pt") is not None
            else None,
            bottom=f"{grid['bottom_pad_pt']}pt"
            if grid.get("bottom_pad_pt") is not None
            else None,
        )

    def get_axis_sharing(self) -> tuple[int, int]:
        """Return ``(sharex, sharey)`` axis sharing levels (0 through 4).

        Returns
        -------
        tuple of (int, int)
            Current ``(sharex_level, sharey_level)`` pair in ``0..4``.
        """
        grid = json.loads(self._handle.spec_meta_json()).get("grid", {})
        mode_map = {"None": 0, "Auto": 3, "All": 3, "Row": 3, "Col": 3}
        sx_lvl = grid.get("share_x_level")
        sy_lvl = grid.get("share_y_level")
        sx = (
            int(sx_lvl)
            if sx_lvl is not None
            else mode_map.get(str(grid.get("share_x", "Auto")), 3)
        )
        sy = (
            int(sy_lvl)
            if sy_lvl is not None
            else mode_map.get(str(grid.get("share_y", "Auto")), 3)
        )
        return (sx, sy)

    def set_axis_sharing(
        self,
        level: bool | int | str,
        which: str = "both",
    ) -> Figure:
        """Set axis sharing level for ``'both'``, ``'x'``, or ``'y'`` channels.

        Parameters
        ----------
        level : bool, int, or str
            Sharing level from ``0`` (none) through ``4`` (all), boolean, or mode name
            (``"none"``, ``"auto"``, ``"all"``, ``"row"``, ``"col"``, ``"labels"``,
            ``"limits"``).
        which : {'both', 'x', 'y'}, default 'both'
            Axis channel(s) to update.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        w = str(which).strip().lower()
        if w not in ("both", "x", "y"):
            raise ValueError(f"which must be 'both', 'x', or 'y', got {which!r}")
        mode, lvl = _parse_share_arg(level)
        if lvl is None:
            lvl = 3
        self._handle.set_share_levels(
            lvl if w in ("both", "x") else None,
            lvl if w in ("both", "y") else None,
        )
        if mode is not None and str(mode).lower() in (
            "none",
            "auto",
            "all",
            "row",
            "col",
        ):
            self._handle.set_share_modes(
                share_x=str(mode).lower() if w in ("both", "x") else None,
                share_y=str(mode).lower() if w in ("both", "y") else None,
            )
        return self

    def _bind_handle_all_axes(self, target_handle: Any) -> None:
        self._handle = target_handle
        seen: set[int] = set()

        def _rebind_ax(ax_obj: Any) -> None:
            if ax_obj is None or id(ax_obj) in seen:
                return
            seen.add(id(ax_obj))
            if hasattr(ax_obj, "_handle"):
                ax_obj._handle = target_handle
            pdict = getattr(ax_obj, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    for pax in plist:
                        _rebind_ax(pax)
            insets = getattr(ax_obj, "_insets", None)
            if isinstance(insets, list):
                for iax in insets:
                    _rebind_ax(iax)

        for a in self._axes:
            _rebind_ax(a)
        if self._grid is not None:
            for a in self._grid._axes:
                _rebind_ax(a)

    def _rebind_handle(self, new_handle: FigureHandle) -> None:
        if hasattr(self._handle, "next_colorbar_id") and hasattr(
            new_handle, "set_next_colorbar_id"
        ):
            try:
                new_handle.set_next_colorbar_id(int(self._handle.next_colorbar_id()))
            except Exception:
                pass
        target: Any = new_handle
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(new_handle, _LiveSyncHandle)
        ):
            target = _LiveSyncHandle(new_handle, self)
        self._bind_handle_all_axes(target)

    def _attach_live_sync(self) -> None:
        """Wrap the underlying `FigureHandle` with `_LiveSyncHandle` across this figure and all axes."""
        raw = self._handle
        proxy: Any = (
            raw if isinstance(raw, _LiveSyncHandle) else _LiveSyncHandle(raw, self)
        )
        self._bind_handle_all_axes(proxy)

    def _detach_live_sync(self) -> None:
        """Unwrap `_LiveSyncHandle` back to the raw `FigureHandle` once the live viewer closes."""
        self._live_viewer = None
        if isinstance(self._handle, _LiveSyncHandle):
            self._bind_handle_all_axes(self._handle._raw)

    def _serialize_live_spec(self) -> str:
        self._flush_guide_queue()
        spec_json = self._handle.to_json()
        if self._external_slots:
            from .external import inject_external_overlays_into_json

            spec_json = inject_external_overlays_into_json(
                spec_json, self._external_slots
            )
        return spec_json

    def _notify_live_viewer(self) -> None:
        """Push the current figure spec to the open live viewer window (no-op if none)."""
        if self._syncing_live_viewer:
            return
        viewer = self._live_viewer
        if viewer is None:
            return
        if not viewer.is_alive():
            self._detach_live_sync()
            return
        self._syncing_live_viewer = True
        try:
            spec_json = self._serialize_live_spec()
            if not viewer.update(spec_json):
                self._detach_live_sync()
        finally:
            self._syncing_live_viewer = False

    def refresh(self) -> Figure:
        """Explicitly push the latest figure specification to an open live viewer window.

        Returns
        -------
        Figure
            This figure for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 5.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.4 * t), color="#2563eb")
        >>> fig.refresh()
        >>> assert len(fig.axes) == 1
        """
        self._notify_live_viewer()
        return self

    def close(self) -> None:
        """Close any open live viewer window associated with this figure and release it."""
        global _CURRENT_FIGURE
        viewer = self._live_viewer
        self._detach_live_sync()
        if viewer is not None:
            viewer.close()
        if _CURRENT_FIGURE is self:
            _CURRENT_FIGURE = None

    def _axes_id_exists(self, aid: int) -> bool:
        try:
            self._handle.inset_descendant_ids(aid)
            return True
        except ValueError:
            return False

    def delaxes(self, ax: Axes) -> None:
        """Remove ``ax`` cleanly from the figure, its grid, and the underlying Rust ``FigureSpec``.

        Parameters
        ----------
        ax : Axes
            Subplot or positioned axes instance belonging to this figure.
        """
        if isinstance(ax, Axes) and getattr(ax, "_figure", None) is not self:
            raise ValueError(
                "Cannot remove an Axes that does not belong to this Figure"
            )
        ax_id = ax._id if isinstance(ax, Axes) else int(ax)

        # Preserve independent figure-relative overlays (`add_axes(..., transform="figure")`
        # and the figure-level artist overlay) when a grid subplot is deleted — including
        # when deleting the sole/last real subplot (by retaining a fresh hidden backing host).
        surviving_hosts = [a for a in self._axes if a._id != ax_id]
        deleting_host = any(a._id == ax_id for a in self._axes)
        if deleting_host:
            new_host: Axes | None = None
            if surviving_hosts:
                new_host = surviving_hosts[-1]
            elif self._added_axes or self._figure_patch_axes is not None:
                hidden_id = int(self._handle.create_hidden_backing_host())
                hidden_ax = Axes(
                    self, self._handle, hidden_id, is_3d=False, _sync_rc=False
                )
                hidden_ax._axis_on = False
                hidden_ax._frame_on = False
                hidden_ax._is_internal_backing_canvas = True
                self._axes.append(hidden_ax)
                self._implicit_canvas_ax = hidden_ax
                self._implicit_canvas_hidden = True
                new_host = hidden_ax
            if new_host is not None:
                try:
                    moved_ids = set(
                        self._handle.reparent_figure_insets(ax_id, new_host._id)
                    )
                except ValueError:
                    moved_ids = set()
                if moved_ids and isinstance(ax, Axes):
                    moved_wrappers = [
                        ins for ins in ax._insets if int(ins._id) in moved_ids
                    ]
                    ax._insets = [
                        ins for ins in ax._insets if int(ins._id) not in moved_ids
                    ]
                    for mw in moved_wrappers:
                        if not any(existing is mw for existing in new_host._insets):
                            new_host._insets.append(mw)

        self._axes = [a for a in self._axes if a._id != ax_id]
        self._handle.remove_axes(ax_id)

        valid_ids = {int(i) for i in self._handle.all_axes_ids()}
        self._added_axes = [a for a in self._added_axes if int(a._id) in valid_ids]
        self._figure_axes_rects = [
            entry
            for entry in self._figure_axes_rects
            if int(entry[0]._id) in valid_ids and int(entry[1]._id) in valid_ids
        ]
        if (
            self._implicit_canvas_ax is not None
            and int(self._implicit_canvas_ax._id) not in valid_ids
        ):
            self._implicit_canvas_ax = None
            self._implicit_canvas_hidden = False
        if (
            self._figure_patch_axes is not None
            and int(self._figure_patch_axes._id) not in valid_ids
        ):
            self._figure_patch_axes = None
            self.patches.clear()
            self.lines.clear()
            self.artists = [
                art
                for art in self.artists
                if callable(getattr(art, "get_text", None))
                and callable(getattr(art, "get_position", None))
            ]

        candidate_ids: set[int] = {ax_id}
        candidate_ids.update(self._datashade_axes.keys())
        candidate_ids.update(self._external_slots.keys())
        for _, tkey, _ in self._guide_queue:
            if tkey[0] == "axes":
                candidate_ids.add(int(tkey[1]))
        for tkey, _ in self._pending_1d_colorbars:
            if tkey[0] == "axes":
                candidate_ids.add(int(tkey[1]))

        visited_axes: list[Axes] = []
        seen_objs: set[int] = set()
        walk_stack: list[Axes] = list(self._axes)
        walk_stack.extend(self._datashade_axes.values())
        walk_stack.extend(self._live_axes_wrappers)
        if isinstance(ax, Axes):
            walk_stack.append(ax)
        while walk_stack:
            cur = walk_stack.pop()
            if id(cur) in seen_objs:
                continue
            seen_objs.add(id(cur))
            visited_axes.append(cur)
            candidate_ids.add(cur._id)
            walk_stack.extend(getattr(cur, "_insets", ()))
            walk_stack.extend(ins for ins, _ in getattr(cur, "_data_insets", ()))
            for plist in getattr(cur, "_panel_dict", {}).values():
                walk_stack.extend(plist)

        deleted_ids = {
            aid
            for aid in candidate_ids
            if aid == ax_id or not self._axes_id_exists(aid)
        }
        for cur in visited_axes:
            if cur._id in deleted_ids:
                cur._deleted = True
                self._live_axes_wrappers.discard(cur)
                cur._datashade_layers.clear()
                cur._insets.clear()
                cur._data_insets.clear()
                for plist in cur._panel_dict.values():
                    plist.clear()
            else:
                if cur._insets:
                    cur._insets = [
                        ins for ins in cur._insets if ins._id not in deleted_ids
                    ]
                if cur._data_insets:
                    cur._data_insets = [
                        (ins, box)
                        for ins, box in cur._data_insets
                        if ins._id not in deleted_ids
                    ]
                for side_k, plist in cur._panel_dict.items():
                    if plist:
                        cur._panel_dict[side_k] = [
                            p for p in plist if p._id not in deleted_ids
                        ]
        for ds_aid in deleted_ids:
            sub_ds_ax = self._datashade_axes.pop(ds_aid, None)
            if sub_ds_ax is not None and hasattr(sub_ds_ax, "_datashade_layers"):
                sub_ds_ax._datashade_layers.clear()
            self._external_slots.pop(ds_aid, None)

        for qkey in list(self._guide_queue.keys()):
            _, tkey, _ = qkey
            if tkey[0] == "axes" and tkey[1] in deleted_ids:
                slot = self._guide_queue.pop(qkey, None)
                if slot is not None:
                    for p in slot.get("proxies", ()):
                        p._bind_id(None)
        for pkey in list(self._pending_1d_colorbars.keys()):
            tkey, _ = pkey
            if tkey[0] == "axes" and tkey[1] in deleted_ids:
                slot = self._pending_1d_colorbars.pop(pkey, None)
                if slot is not None:
                    for p in slot.get("proxies", ()):
                        p._bind_id(None)

        self._handle.prune_datashade_colormaps(
            keep_colormaps=self._collect_live_datashade_colormaps()
        )

        if self._grid is not None:
            old_axes = self._grid._axes
            keep_mask = [a._id != ax_id for a in old_axes]
            self._grid._axes = [a for a, keep in zip(old_axes, keep_mask) if keep]
            if self._grid._cells is not None and len(self._grid._cells) == len(
                old_axes
            ):
                self._grid._cells = [
                    c for c, keep in zip(self._grid._cells, keep_mask) if keep
                ]
            if not self._grid._axes:
                self._grid = None
            else:
                for r in range(len(self._grid._cell_map)):
                    for c in range(len(self._grid._cell_map[r])):
                        cell_ax = self._grid._cell_map[r][c]
                        if cell_ax is not None and cell_ax._id == ax_id:
                            self._grid._cell_map[r][c] = None
                if len(self._grid._axes) != self._grid._nrows * self._grid._ncols:
                    self._grid._grid = []
                    self._grid._is_mosaic = True

    def subplot(self, *args: Any, **kwargs: Any) -> Axes:
        """Retrieve or create a 1-based subplot :class:`Axes` on this figure.

        Parameters
        ----------
        *args : int or SubplotSpec
            1-based subplot index, 3-digit shorthand (e.g. ``221``), ``(nrows, ncols, index)``,
            or :class:`SubplotSpec` forwarded to :meth:`add_subplot`.
        **kwargs : Any
            Projection and axes formatting options forwarded to :meth:`add_subplot`.

        Returns
        -------
        Axes
            Target subplot axes instance.
        """
        if not args and "index" in kwargs:
            args = (kwargs.pop("index"),)
        elif not args:
            args = (1,)
        return self.add_subplot(*args, **kwargs)

    def subplots(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Return :attr:`subplotgrid` if already populated, or create a subplot grid on this figure.

        Parameters
        ----------
        *args : Any
            Optional grid geometry arguments (``nrows``, ``ncols``, mosaic array, or
            :class:`GridSpec`) forwarded to :func:`plotato.subplots`.
        **kwargs : Any
            Layout, projection, ratio, sharing, or formatting options merged with any
            defaults stored via :func:`plotato.figure`.

        Returns
        -------
        AxesGrid
            Indexable grid container of the figure's subplots.
        """
        has_grid_args = bool(args) or any(
            k in kwargs
            for k in (
                "nrows",
                "ncols",
                "mosaic",
                "array",
                "wratios",
                "hratios",
                "width_ratios",
                "height_ratios",
                "proj",
                "projection",
            )
        )
        if not has_grid_args and self._axes:
            self._is_fresh_figure = False
            if kwargs:
                self.format(**kwargs)
            return self.subplotgrid

        sp_kw: dict[str, Any] = dict(self._figure_defaults)
        sp_kw.update(kwargs)
        spec_doc = json.loads(self._handle.spec_meta_json())
        if "dpi" not in sp_kw and "dpi" in spec_doc:
            sp_kw["dpi"] = spec_doc["dpi"]
        if "backend" not in sp_kw and self._backend is not None:
            sp_kw["backend"] = self._backend
        if (
            "size_in" not in sp_kw
            and "figsize" not in sp_kw
            and "figwidth" not in sp_kw
            and "figheight" not in sp_kw
            and "refwidth" not in sp_kw
            and "refheight" not in sp_kw
            and "axwidth" not in sp_kw
            and "axheight" not in sp_kw
            and "journal" not in sp_kw
            and spec_doc.get("size_in")
        ):
            sp_kw["size_in"] = tuple(spec_doc["size_in"])
        if (
            "suptitle" not in sp_kw
            and "figtitle" not in sp_kw
            and spec_doc.get("suptitle")
        ):
            sp_kw["suptitle"] = spec_doc["suptitle"]
        if "text_mode" not in kwargs:
            if self._text_mode_explicit:
                sp_kw["text_mode"] = self._handle.get_text_mode()
            else:
                sp_kw.pop("text_mode", None)
        live_fc_exact: dict[str, Any] | None = None
        if "facecolor" not in kwargs:
            live_fc = self._handle.get_figure_facecolor_override()
            if live_fc is not None:
                sp_kw["facecolor"] = live_fc
                spec_ov = spec_doc.get("theme_override")
                if isinstance(spec_ov, dict) and isinstance(
                    spec_ov.get("figure_facecolor"), dict
                ):
                    live_fc_exact = dict(spec_ov["figure_facecolor"])
            else:
                sp_kw.pop("facecolor", None)
        clear_preamble_after = False
        if "typst_preamble" not in kwargs:
            if self._typst_preamble_explicit:
                cur_pre = self._handle.get_typst_preamble()
                if cur_pre is None:
                    sp_kw.pop("typst_preamble", None)
                    clear_preamble_after = True
                else:
                    sp_kw["typst_preamble"] = cur_pre
            else:
                cur_pre = self._handle.get_typst_preamble()
                if cur_pre:
                    sp_kw["typst_preamble"] = cur_pre
                else:
                    sp_kw.pop("typst_preamble", None)

        new_fig, _ = subplots(*args, **sp_kw)
        if live_fc_exact is not None:
            new_fig._handle.apply_patch(
                json.dumps(
                    [
                        {
                            "op": "replace",
                            "path": "/theme_override/figure_facecolor",
                            "value": live_fc_exact,
                        }
                    ]
                )
            )
        if clear_preamble_after:
            new_fig.set_typst_preamble(None)
        # Clear any live arrow tracking belonging to the old replaced grid so stale
        # records can never overwrite series/patches on the replacement axes.
        for old_a in getattr(self, "_axes", ()) or ():
            if hasattr(old_a, "_fancy_arrows"):
                old_a._fancy_arrows.clear()
            if hasattr(old_a, "_custom_arrows"):
                old_a._custom_arrows.clear()
            if hasattr(old_a, "_transformed_patches"):
                old_a._transformed_patches.clear()
            if hasattr(old_a, "_blended_annotations"):
                old_a._blended_annotations.clear()
        for attr, rec_attr in (
            ("_fancy_arrow_axes", "_fancy_arrows"),
            ("_custom_arrow_axes", "_custom_arrows"),
            ("_transformed_patch_axes", "_transformed_patches"),
            ("_blended_annotation_axes", "_blended_annotations"),
        ):
            for old_a in getattr(self, attr, None) or ():
                if hasattr(old_a, rec_attr):
                    getattr(old_a, rec_attr).clear()
            setattr(self, attr, [])
        self._handle = new_fig._handle
        self._nrows = new_fig._nrows
        self._ncols = new_fig._ncols
        self._axes = new_fig._axes
        self._grid = new_fig._grid
        self._text_mode_explicit = new_fig._text_mode_explicit
        self._typst_preamble_explicit = new_fig._typst_preamble_explicit
        self._layout_options = dict(new_fig._layout_options)
        self._tight_effective = new_fig._tight_effective
        self._wspace_explicit = new_fig._wspace_explicit
        self._hspace_explicit = new_fig._hspace_explicit
        self._wspace_derived = new_fig._wspace_derived
        self._hspace_derived = new_fig._hspace_derived
        self._innerpad_pt = new_fig._innerpad_pt
        final_fc = self._handle.get_figure_facecolor_override()
        if final_fc is None:
            self._figure_defaults.pop("facecolor", None)
        else:
            self._figure_defaults["facecolor"] = final_fc
        self._refnum = new_fig._refnum
        self._refwidth_target = new_fig._refwidth_target
        self._refheight_target = new_fig._refheight_target
        self._refaspect_target = new_fig._refaspect_target
        self._refaspect_explicit = new_fig._refaspect_explicit
        self._is_fresh_figure = False
        self._added_axes = []
        self._implicit_canvas_hidden = False
        self._implicit_canvas_ax = None
        self._figure_patch_axes = None
        self._figure_axes_rects = []
        self._subplots_adjust_params = {}
        self.patches.clear()
        self.artists.clear()
        self.lines.clear()
        self._guide_queue.clear()
        self._pending_1d_colorbars.clear()
        for sub_ds_ax in self._datashade_axes.values():
            if hasattr(sub_ds_ax, "_datashade_layers"):
                sub_ds_ax._datashade_layers.clear()
        self._datashade_axes.clear()
        self._live_axes_wrappers = weakref.WeakSet(self._axes)
        for a in self._axes:
            a._figure = self
        if self._grid is not None:
            self._grid._figure = self
        if self._live_viewer is not None and self._live_viewer.is_alive():
            self._attach_live_sync()
            self._notify_live_viewer()

        return self.subplotgrid

    add_subplots = subplots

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
        mode = get_show_mode()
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
                    return self
            else:
                display(self)
                return None

        should_block = (
            (not (in_zmq or _is_interactive_terminal() or isinteractive()))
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
                except Exception:
                    proc.kill()
                raise
        else:
            if (
                self._live_viewer is not None
                and self._live_viewer.is_alive()
                and self._live_viewer.update(spec_json)
            ):
                self._attach_live_sync()
                return self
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
        return self

    def suptitle(
        self,
        title: str | None,
        *,
        va: str | None = None,
        verticalalignment: str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        fontsize: Any = None,
        size: Any = None,
        weight: Any = None,
        fontweight: Any = None,
        color: Any = None,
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
            return self
        st_ov: dict[str, Any] = {}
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
        return self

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

    def format(
        self,
        *,
        axs: Any = None,
        suptitle: str | None = None,
        figtitle: str | None = None,
        suptitlesize: Any = None,
        suptitleweight: Any = None,
        suptitlepad: Any = None,
        suptitlecolor: Any = None,
        abc: bool | int | str | None = None,
        abcloc: str | None = None,
        abc_loc: str | None = None,
        abcborder: Any = None,
        abcbbox: Any = None,
        abcsize: Any = None,
        abcweight: Any = None,
        abccolor: Any = None,
        abcpad: Any = None,
        align_row_titles: bool | None = None,
        theme: str | None = None,
        dpi: float | None = None,
        size_in: tuple[Any, Any] | None = None,
        figsize: tuple[Any, Any] | None = None,
        leftlabels: Any = None,
        rightlabels: Any = None,
        toplabels: Any = None,
        bottomlabels: Any = None,
        collabels: Any = None,
        rowlabels: Any = None,
        toplabelweight: Any = None,
        leftlabelweight: Any = None,
        rightlabelweight: Any = None,
        bottomlabelweight: Any = None,
        toplabelsize: Any = None,
        leftlabelsize: Any = None,
        rightlabelsize: Any = None,
        bottomlabelsize: Any = None,
        wspace: Any = None,
        hspace: Any = None,
        space: Any = None,
        left: Any = None,
        right: Any = None,
        top: Any = None,
        bottom: Any = None,
        outerpad: Any = None,
        innerpad: Any = None,
        panelpad: Any = None,
        tight: bool | None = None,
        includepanels: Any = None,
        text_mode: str | None = None,
        typst_preamble: str | None = None,
        **axes_kwargs: Unpack[_FigureAxesBroadcastKwargs],
    ) -> Figure:
        """Configure figure-level styling and broadcast axes-level options to subplots.

        Parameters
        ----------
        axs : Axes, SubplotGrid, int, or sequence, optional
            Subset of axes to receive broadcast ``**axes_kwargs`` (default: all active axes).
        suptitle : str, optional
            Centered figure super-title.
        figtitle : str, optional
            UltraPlot alias for ``suptitle``.
        suptitlesize : float or str, optional
            Suptitle font size in points or named size string.
        suptitleweight : str, optional
            Suptitle font weight (e.g. ``"bold"`` or ``"normal"``).
        suptitlepad : float or str, optional
            Padding between the suptitle and top subplot edge in points or unit string.
        suptitlecolor : str or RGBA tuple, optional
            Color override for the figure suptitle text.
        abc : bool, int, or str, optional
            Enable subplot panel labels (e.g. ``True``, ``"a."``, ``"(a)"``, ``"A)"``)
            or disable them with ``False`` / ``0``.
        abcloc : str, optional
            Anchor corner or edge for panel labels (e.g. ``"ul"``, ``"ur"``, ``"l"``).
        abc_loc : str, optional
            Snake-case alias for ``abcloc``.
        abcborder : bool, optional
            Draw a contrasting halo/outline around panel label glyphs.
        abcbbox : bool or dict, optional
            Draw a background box behind panel labels.
        abcsize : float or str, optional
            Panel label font size in points or named size string.
        abcweight : str, optional
            Panel label font weight (e.g. ``"bold"``).
        abccolor : str or RGBA tuple, optional
            Panel label text color as CSS/hex string or RGBA tuple.
        abcpad : float or str, optional
            Padding offset in points or unit string for panel labels.
        align_row_titles : bool, optional
            When ``True``, align panel titles across each grid row.
        theme : str, optional
            Apply a named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"nature"``).
        dpi : float, optional
            Update the figure's default raster resolution in dots per inch.
        size_in : tuple of (float or str, float or str), optional
            Update overall figure ``(width, height)`` in inches or unit strings.
        figsize : tuple of (float or str, float or str), optional
            Matplotlib-compatible alias for ``size_in``.
        leftlabels : sequence of str, optional
            Row super-labels placed along the left side of the grid.
        rightlabels : sequence of str, optional
            Row super-labels placed along the right side of the grid.
        toplabels : sequence of str, optional
            Column super-labels placed across the top of the grid.
        bottomlabels : sequence of str, optional
            Column super-labels placed across the bottom of the grid.
        collabels : sequence of str, optional
            UltraPlot alias for ``toplabels`` placing column super-labels across the top edge.
        rowlabels : sequence of str, optional
            UltraPlot alias for ``leftlabels`` placing row super-labels along the left edge.
        toplabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for top column super-labels.
        leftlabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for left row super-labels.
        rightlabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for right row super-labels.
        bottomlabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for bottom column super-labels.
        toplabelsize : float or str, optional
            Font size in points or named size for top column super-labels.
        leftlabelsize : float or str, optional
            Font size in points or named size for left row super-labels.
        rightlabelsize : float or str, optional
            Font size in points or named size for right row super-labels.
        bottomlabelsize : float or str, optional
            Font size in points or named size for bottom column super-labels.
        wspace : float, str, or sequence, optional
            Horizontal spacing between subplot columns (inches or unit string).
        hspace : float, str, or sequence, optional
            Vertical spacing between subplot rows (inches or unit string).
        space : float or str, optional
            Uniform spacing fallback applied to both ``wspace`` and ``hspace``.
        left : float or str, optional
            Left outer margin override in inches or unit string.
        right : float or str, optional
            Right outer margin override in inches or unit string.
        top : float or str, optional
            Top outer margin override in inches or unit string.
        bottom : float or str, optional
            Bottom outer margin override in inches or unit string.
        outerpad : float or str, optional
            Outer padding around the entire grid in points or unit string.
        innerpad : float or str, optional
            Minimum padding between adjacent subplots in points or unit string.
        panelpad : float or str, optional
            Padding between subplots and attached side panels/colorbars.
        tight : bool, optional
            Enable or disable automatic tight layout spacing.
        includepanels : bool, optional
            Include attached side panels when computing equal subplot sizing.
        text_mode : {'mathtext', 'typst', 'plain'}, optional
            Update the text interpretation mode for this figure.
        typst_preamble : str, optional
            Update or clear the Typst preamble emitted during Typst export.
        **axes_kwargs : AxesFormatKwargs
            Any :meth:`Axes.format` keyword arguments broadcast to targeted subplots.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 8.0, 120)
        >>> fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.0, 3.0))
        >>> axs[0].plot(t, np.exp(-0.2 * t), color="#2563eb")
        >>> axs[1].plot(t, np.exp(-0.5 * t), color="#dc2626")
        >>> fig.format(suptitle="Relaxation Kinetics", abc="a.", xlabel="Time ($t$, s)", grid=True)
        >>> assert len(fig.to_svg()) > 0
        """
        eff_suptitle = suptitle if suptitle is not None else figtitle
        if eff_suptitle is not None:
            self._handle.set_suptitle(str(eff_suptitle))
        eff_abcloc = abcloc if abcloc is not None else abc_loc
        if abc is not None:
            if abc is False or (isinstance(abc, (int, np.integer)) and int(abc) == 0):
                self._handle.set_abc(None, None)
            elif abc is True or (isinstance(abc, (int, np.integer)) and int(abc) == 1):
                self._handle.set_abc(
                    "a",
                    str(eff_abcloc)
                    if eff_abcloc is not None
                    else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None),
                )
            else:
                self._handle.set_abc(
                    str(abc),
                    str(eff_abcloc)
                    if eff_abcloc is not None
                    else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None),
                )
        elif eff_abcloc is not None:
            existing_abc = json.loads(self._handle.spec_meta_json()).get("abc")
            if isinstance(existing_abc, dict) and existing_abc.get("style"):
                self._handle.set_abc(str(existing_abc["style"]), str(eff_abcloc))

        for _abc_k, _abc_v in (
            ("abcborder", abcborder),
            ("abcbbox", abcbbox),
            ("abcsize", abcsize),
            ("abcweight", abcweight),
            ("abccolor", abccolor),
            ("abcpad", abcpad),
        ):
            if _abc_v is not None and _abc_k not in axes_kwargs:
                axes_kwargs[_abc_k] = _abc_v

        theme_ov: dict[str, Any] = {}
        if suptitlesize is not None:
            st_fs = _axes_mod._coerce_fontsize_pt(suptitlesize)
            if st_fs is not None:
                theme_ov["suptitle_size"] = st_fs
        if suptitleweight is not None:
            theme_ov["suptitle_weight"] = str(suptitleweight)
        if suptitlepad is not None:
            theme_ov["suptitle_pad"] = float(
                units(
                    suptitlepad,
                    numeric="pt",
                    dest="pt",
                    fontsize=float(rc["font.size"]),
                )
            )
        if suptitlecolor is not None:
            st_col = _coerce_color_arg(suptitlecolor)
            if st_col is not None:
                theme_ov["suptitle_color"] = st_col
        if abcsize is not None:
            abc_fs = _axes_mod._coerce_fontsize_pt(abcsize)
            if abc_fs is not None:
                theme_ov["abc_size"] = abc_fs
        if abcweight is not None:
            theme_ov["abc_weight"] = str(abcweight)
        if abccolor is not None:
            abc_col = _coerce_color_arg(abccolor)
            if abc_col is not None:
                theme_ov["abc_color"] = abc_col
        if axs is None:
            if axes_kwargs.get("titleweight") is not None:
                theme_ov["title_weight"] = str(axes_kwargs["titleweight"])
            if axes_kwargs.get("titlecolor") is not None:
                t_col = _coerce_color_arg(axes_kwargs["titlecolor"])
                if t_col is not None:
                    theme_ov["title_color"] = t_col
            if axes_kwargs.get("titlesize") is not None:
                t_fs = _axes_mod._coerce_fontsize_pt(axes_kwargs["titlesize"])
                if t_fs is not None:
                    theme_ov["title_size"] = t_fs
            if axes_kwargs.get("labelpad") is not None:
                theme_ov["label_pad"] = float(
                    units(
                        axes_kwargs["labelpad"],
                        numeric="pt",
                        dest="pt",
                        fontsize=float(rc["font.size"]),
                    )
                )
            if axes_kwargs.get("gridlinestyle") is not None:
                theme_ov["grid_linestyle"] = str(axes_kwargs["gridlinestyle"])
        if theme_ov:
            self._handle.set_theme_override(theme_ov)

        if align_row_titles is not None:
            self._handle.set_align_row_titles(bool(align_row_titles))
        if theme is not None:
            self._handle.set_theme(theme)
        if text_mode is not None:
            self.set_text_mode(text_mode)
        if typst_preamble is not None:
            self.set_typst_preamble(typst_preamble)
        if dpi is not None:
            self._handle.set_dpi(float(dpi))
        sz = size_in if size_in is not None else figsize
        if sz is not None:
            w_in = _coerce_unit_in(sz[0])
            h_in = _coerce_unit_in(sz[1])
            assert w_in is not None and h_in is not None
            self._handle.set_size_in(w_in, h_in)
            self._refwidth_target = None
            self._refheight_target = None
            if self._subplots_adjust_params:
                self._apply_subplots_adjust()

        eff_leftlabels = leftlabels if leftlabels is not None else rowlabels
        eff_toplabels = toplabels if toplabels is not None else collabels
        if any(
            v is not None
            for v in (eff_leftlabels, rightlabels, eff_toplabels, bottomlabels)
        ):
            self._handle.set_grid_super_labels(
                left=_coerce_label_list(eff_leftlabels),
                right=_coerce_label_list(rightlabels),
                top=_coerce_label_list(eff_toplabels),
                bottom=_coerce_label_list(bottomlabels),
            )

        if includepanels is not None:
            self._layout_options["includepanels"] = bool(includepanels)
        if outerpad is not None:
            self._layout_options["outerpad"] = outerpad
        if innerpad is not None:
            self._layout_options["innerpad"] = innerpad
        if panelpad is not None:
            self._layout_options["panelpad"] = panelpad
        if tight is not None:
            self._tight_effective = bool(tight)
            self._layout_options["tight"] = bool(tight)

        eff_tight = bool(self._tight_effective)
        op_pt = _coerce_spacing_pt(outerpad)
        ip_pt = _coerce_spacing_pt(innerpad)
        if ip_pt is not None:
            self._innerpad_pt = ip_pt
        pp_pt = _coerce_spacing_pt(panelpad)

        explicit_w = wspace if wspace is not None else space
        explicit_h = hspace if hspace is not None else space
        ws_pt = _coerce_spacing_pt(explicit_w)
        hs_pt = _coerce_spacing_pt(explicit_h)
        clear_wspace = False
        clear_hspace = False

        if ws_pt is not None:
            self._wspace_explicit = True
            self._wspace_derived = False
        elif eff_tight:
            if self._wspace_derived:
                clear_wspace = True
                self._wspace_derived = False
        elif not self._wspace_explicit and (ip_pt is not None or tight is not None):
            base_ip = ip_pt if ip_pt is not None else self._innerpad_pt
            if base_ip is None:
                base_ip = float(
                    json.loads(self._handle.spec_meta_json())
                    .get("grid", {})
                    .get("inner_pad_pt", 0.0)
                )
            ws_pt = base_ip
            self._wspace_derived = True

        if hs_pt is not None:
            self._hspace_explicit = True
            self._hspace_derived = False
        elif eff_tight:
            if self._hspace_derived:
                clear_hspace = True
                self._hspace_derived = False
        elif not self._hspace_explicit and (ip_pt is not None or tight is not None):
            base_ip = ip_pt if ip_pt is not None else self._innerpad_pt
            if base_ip is None:
                base_ip = float(
                    json.loads(self._handle.spec_meta_json())
                    .get("grid", {})
                    .get("inner_pad_pt", 0.0)
                )
            hs_pt = base_ip
            self._hspace_derived = True

        l_pt = _coerce_spacing_pt(left) if left is not None else op_pt
        r_pt = _coerce_spacing_pt(right) if right is not None else op_pt
        t_pt = _coerce_spacing_pt(top) if top is not None else op_pt
        b_pt = _coerce_spacing_pt(bottom) if bottom is not None else op_pt
        if (
            clear_wspace
            or clear_hspace
            or any(
                v is not None
                for v in (ws_pt, hs_pt, l_pt, r_pt, t_pt, b_pt, op_pt, ip_pt, pp_pt)
            )
        ):
            self._handle.set_grid_spacing(
                wspace_pt=ws_pt,
                hspace_pt=hs_pt,
                left_pad_pt=l_pt,
                right_pad_pt=r_pt,
                top_pad_pt=t_pt,
                bottom_pad_pt=b_pt,
                outer_pad_pt=op_pt,
                inner_pad_pt=ip_pt,
                panel_pad_pt=pp_pt,
                clear_wspace=clear_wspace,
                clear_hspace=clear_hspace,
            )

        if axes_kwargs:
            if axs is None:
                target_axes = self.axes
            elif isinstance(axs, Axes):
                target_axes = [axs]
            elif isinstance(axs, AxesGrid):
                target_axes = axs.flat
            elif isinstance(axs, (int, np.integer)) and not isinstance(axs, bool):
                target_axes = [self._axes[_norm_index(int(axs), len(self._axes))]]
            elif isinstance(axs, Sequence) and not isinstance(axs, (str, bytes)):
                items = list(axs)
                if items and all(
                    isinstance(a, (int, np.integer)) and not isinstance(a, bool)
                    for a in items
                ):
                    target_axes = [
                        self._axes[_norm_index(int(a), len(self._axes))] for a in items
                    ]
                else:
                    target_axes = items
            else:
                raise TypeError(
                    f"axs must be Axes, AxesGrid, int, or sequence of Axes, got {type(axs).__name__}"
                )
            _format_axes_list(target_axes, axes_kwargs)
        return self

    def set_size_inches(self, w: Any, h: float | None = None) -> Figure:
        """Set figure dimensions in inches.

        Parameters
        ----------
        w : float or sequence of 2 float
            Figure width in inches, or a 2-element ``(width, height)`` sequence when
            ``h`` is omitted.
        h : float, optional
            Figure height in inches when ``w`` is a scalar width.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if h is None and isinstance(w, Sequence) and not isinstance(w, (str, bytes)):
            width_in, height_in = float(w[0]), float(w[1])
        elif h is not None:
            width_in, height_in = float(w), float(h)
        else:
            raise TypeError("set_size_inches() expects (w, h) or a 2-element sequence")
        self._handle.set_size_in(width_in, height_in)
        self._refwidth_target = None
        self._refheight_target = None
        if self._subplots_adjust_params:
            self._apply_subplots_adjust()
        return self

    def apply_journal(
        self,
        name: str,
        *,
        columns: float = 1.0,
        aspect: float | None = None,
    ) -> Figure:
        """Apply a curated publication journal layout preset to this figure in one call.

        Sets the exact physical width (from ``columns``), figure height (from
        ``aspect`` or grid ratio), print resolution (``300`` DPI), and journal
        typography/stroke theme (font family, label/tick/panel sizes, linewidths).

        Parameters
        ----------
        name : str
            Journal preset name (``"nature"``, ``"science"``, ``"pnas"``, ``"ieee"``,
            ``"aps"``, ``"cell"``, ``"lancet"``, ``"nejm"``) or alias (e.g. ``"prl"``).
        columns : float, default 1.0
            Column span (typically ``1``, ``1.5``, or ``2``).
        aspect : float, optional
            Explicit figure width-to-height ratio (``width / height``).

        Returns
        -------
        Figure
            This figure for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 60)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.25 * x))
        >>> fig.apply_journal("nature", columns=2)
        >>> assert len(fig.to_svg()) > 0
        """
        _w_in, _h_in, eff_dpi = self._handle.apply_journal_preset(
            str(name),
            columns=float(columns),
            aspect=float(aspect) if aspect is not None else None,
        )
        self._dpi = float(eff_dpi)
        self._refwidth_target = None
        self._refheight_target = None
        self._notify_live_viewer()
        return self

    def clear(self) -> Figure:
        """Clear all axes contents, overlays, figure artists, guide queues, and suptitle on this figure.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        was_implicit_canvas = bool(self._implicit_canvas_hidden)
        internal_backing_ids = {
            int(a._id)
            for a in self._axes
            if getattr(a, "_is_internal_backing_canvas", False)
        }
        for sub_ax in list(self._datashade_axes.values()):
            if self._axes_id_exists(sub_ax._id):
                sub_ax.cla(_clear_figure_insets=True)
            elif hasattr(sub_ax, "_datashade_layers"):
                sub_ax._datashade_layers.clear()
        for ax in self._axes:
            ax.cla(_clear_figure_insets=True)
        for ax in self._added_axes:
            ax._deleted = True
        if self._figure_patch_axes is not None:
            self._figure_patch_axes._deleted = True
        self._added_axes.clear()
        self._figure_patch_axes = None
        self._figure_axes_rects.clear()
        self.patches.clear()
        self.artists.clear()
        self.lines.clear()
        if hasattr(self, "texts"):
            self.texts.clear()
        self._handle.clear_figure_annotations()
        for attr, rec_attr in (
            ("_custom_arrow_axes", "_custom_arrows"),
            ("_fancy_arrow_axes", "_fancy_arrows"),
            ("_transformed_patch_axes", "_transformed_patches"),
            ("_blended_annotation_axes", "_blended_annotations"),
        ):
            tracked = getattr(self, attr, None)
            if isinstance(tracked, list):
                for a in tracked:
                    if hasattr(a, rec_attr):
                        getattr(a, rec_attr).clear()
                tracked.clear()
        self._external_slots.clear()
        self._guide_queue.clear()
        try:
            self._handle.remove_figure_legends()
        except Exception:
            pass
        self._last_legend_ref = None
        self._last_legend_entries = None
        self._pending_1d_colorbars.clear()
        self._datashade_axes.clear()
        self._handle.prune_datashade_colormaps(keep_colormaps=[])
        self._handle.set_suptitle(None)
        if was_implicit_canvas and self._axes:
            self._hide_implicit_canvas()
            self._is_fresh_figure = True
        for ax in self._axes:
            if int(ax._id) in internal_backing_ids:
                ax.set_axis_off()
                ax._is_internal_backing_canvas = True
                self._handle.set_axes_visibility(
                    ax._id, axis_on=False, internal_backing_canvas=True
                )
        return self

    def add_subplot(self, *args: Any, **kwargs: Any) -> Axes:
        """Retrieve or create a subplot :class:`Axes` on this figure.

        Parameters
        ----------
        *args : SubplotSpec or int
            Accepts a :class:`SubplotSpec` (from slicing a :class:`GridSpec`), a
            3-digit integer shorthand (e.g. ``221``), a 1-based flat index, or
            three integers ``(nrows, ncols, index)``.
        **kwargs : Any
            Optional ``proj`` / ``projection``, ``proj_kw``, ``extent``, figure-level
            ``abc``/``suptitle`` keys, and axes formatting keywords forwarded to
            :meth:`Axes.format`.

        Returns
        -------
        Axes
            Created or retrieved subplot axes instance.
        """
        from .gridspec import SubplotSpec

        proj = kwargs.pop("projection", kwargs.pop("proj", None))
        proj_kw = kwargs.pop("proj_kw", None)
        map_projection = kwargs.pop("map_projection", None)
        kwargs.pop("basemap", None)
        extent = kwargs.pop("extent", None)
        if map_projection is not None and (
            proj is None or (isinstance(proj, str) and proj.strip().lower() == "geo")
        ):
            proj = map_projection

        fig_only_keys = ("abc", "abcloc", "abc_loc", "suptitle", "figtitle")
        fig_fmt_kw = {k: kwargs.pop(k) for k in fig_only_keys if k in kwargs}

        if len(args) == 1 and isinstance(args[0], SubplotSpec):
            ss = args[0]
            gs = ss.get_gridspec()

            def _get_or_span_grid_axes(root_ss: SubplotSpec) -> Axes:
                root_gs_inner = root_ss.get_gridspec()
                r0, r1, c0, c1 = root_ss.to_grid_span()
                rowspan = r1 - r0
                colspan = c1 - c0
                if not self._axes or self._is_fresh_figure:
                    self.subplots(root_gs_inner)
                if (
                    self._grid is not None
                    and 0 <= r0 < self._nrows
                    and r1 <= self._nrows
                    and 0 <= c0 < self._ncols
                    and c1 <= self._ncols
                ):
                    anchor = self._grid[r0, c0]
                    if rowspan > 1 or colspan > 1:
                        covered_others: list[Axes] = []
                        seen_ids: set[int] = {anchor._id}
                        for rr in range(r0, min(r1, self._nrows)):
                            for cc in range(c0, min(c1, self._ncols)):
                                cell_ax = self._grid._cell_map[rr][cc]
                                if cell_ax is not None and cell_ax._id not in seen_ids:
                                    seen_ids.add(cell_ax._id)
                                    covered_others.append(cell_ax)
                        for other_ax in covered_others:
                            self.delaxes(other_ax)
                        self._handle.set_axes_cell(anchor._id, r0, c0, rowspan, colspan)
                        if self._grid is not None:
                            for rr in range(r0, min(r1, self._nrows)):
                                for cc in range(c0, min(c1, self._ncols)):
                                    self._grid._cell_map[rr][cc] = anchor
                            if self._grid._cells is not None:
                                for i, a_item in enumerate(self._grid._axes):
                                    if a_item._id == anchor._id and i < len(
                                        self._grid._cells
                                    ):
                                        self._grid._cells[i] = (
                                            r0,
                                            c0,
                                            rowspan,
                                            colspan,
                                        )
                            self._grid._grid = []
                            self._grid._is_mosaic = True
                    return anchor
                return self._axes[0]

            parent_ss = getattr(gs, "_parent_subplotspec", None)
            if parent_ss is not None:
                topmost = ss.get_topmost_subplotspec()
                root_gs = topmost.get_gridspec()
                f_l, f_b, f_w, f_h = ss.resolve_nested_fraction()
                if not self._axes or self._is_fresh_figure:
                    self.subplots(root_gs)
                if (
                    self._grid is not None
                    and self._nrows == root_gs.nrows
                    and self._ncols == root_gs.ncols
                ):
                    host_ax = _get_or_span_grid_axes(topmost)
                    if (
                        not getattr(host_ax, "_nested_container_hidden", False)
                        and host_ax._current_series_count() == 0
                    ):
                        host_ax.format(spines="none", xticks=[], yticks=[], grid=False)
                        host_ax._nested_container_hidden = True
                    p_l, p_b, p_w, p_h = topmost.resolve_nested_fraction()
                    rel_l = (f_l - p_l) / p_w if p_w > 0.0 else 0.0
                    rel_b = (f_b - p_b) / p_h if p_h > 0.0 else 0.0
                    rel_w = f_w / p_w if p_w > 0.0 else 1.0
                    rel_h = f_h / p_h if p_h > 0.0 else 1.0
                    ax = host_ax.inset_axes(
                        [rel_l, rel_b, rel_w, rel_h], indicate_zoom=False
                    )
                else:
                    ax = self.add_axes([f_l, f_b, f_w, f_h])
                ax._subplotspec = ss
            else:
                ax = _get_or_span_grid_axes(ss)
                ax._subplotspec = ss
        else:
            if not args:
                nrows, ncols, index = 1, 1, 1
            elif len(args) == 1:
                pos = int(args[0])
                if 100 <= pos <= 999:
                    nrows = pos // 100
                    ncols = (pos // 10) % 10
                    index = pos % 10
                else:
                    nrows, ncols, index = self._nrows, self._ncols, pos
            elif len(args) == 3:
                nrows, ncols, index = int(args[0]), int(args[1]), int(args[2])
            else:
                raise TypeError(
                    f"add_subplot() expected 0, 1, or 3 positional args, got {len(args)}"
                )

            if nrows < 1 or ncols < 1 or not (1 <= index <= nrows * ncols):
                raise ValueError(
                    f"Invalid subplot specification ({nrows}, {ncols}, {index})"
                )

            if (not self._axes) or (
                self._is_fresh_figure and (nrows, ncols) != (self._nrows, self._ncols)
            ):
                self.subplots(nrows, ncols)
                ax = self._axes[index - 1]
            elif (
                nrows == self._nrows
                and ncols == self._ncols
                and index <= len(self._axes)
            ):
                self._is_fresh_figure = False
                ax = self._axes[index - 1]
            elif index == 1 and nrows == 1 and ncols == 1:
                self._is_fresh_figure = False
                ax = self._axes[0]
            else:
                r = (index - 1) // ncols
                c = (index - 1) % ncols
                bounds = [c / ncols, (nrows - 1 - r) / nrows, 1.0 / ncols, 1.0 / nrows]
                ax = self._axes[0].inset_axes(bounds, indicate_zoom=False)

        if proj is not None:
            _apply_axes_projection(
                ax, self._handle, proj, proj_kw, None, None, None, None, None
            )
        if fig_fmt_kw:
            self.format(**fig_fmt_kw)
        if extent is not None and not isinstance(extent, str):
            try:
                if len(extent) == 4:
                    ax.format(
                        lonlim=(extent[0], extent[1]), latlim=(extent[2], extent[3])
                    )
            except Exception:
                pass
        if kwargs:
            ax.format(**kwargs)
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(ax._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return ax

    def _is_untouched_implicit_canvas(self, ax: Axes) -> bool:
        """Return True when ``ax`` is an untouched implicit canvas created by ``plt.figure()``."""
        if ax._current_series_count() > 0:
            return False
        if ax.patches or ax.lines or ax.texts or ax.collections or ax._format_meta:
            return False
        return True

    def _hide_implicit_canvas(self) -> None:
        """Hide the implicit 1x1 backing axes created by ``plt.figure()`` cleanly."""
        if not self._axes:
            return
        base = self._axes[0]
        base.set_axis_off()
        base._is_internal_backing_canvas = True
        self._handle.set_axes_visibility(
            base._id, axis_on=False, internal_backing_canvas=True
        )
        self._implicit_canvas_hidden = True
        self._implicit_canvas_ax = base
        self._is_fresh_figure = False

    def _ensure_figure_overlay_axes(self) -> Axes:
        """Lazily create a transparent full-canvas [0, 1]^2 overlay axes for figure-level artists."""
        if self._figure_patch_axes is not None and self._axes_id_exists(
            self._figure_patch_axes._id
        ):
            return self._figure_patch_axes
        if not self._axes:
            self.subplots(1, 1)
            self._hide_implicit_canvas()
        elif (
            self._is_fresh_figure
            and not self._implicit_canvas_hidden
            and self._is_untouched_implicit_canvas(self._axes[0])
        ):
            self._hide_implicit_canvas()
        host = self._axes[-1]
        overlay = host.inset_axes(
            [0.0, 0.0, 1.0, 1.0],
            transform="figure",
            indicate_zoom=False,
            _is_figure_artist_overlay=True,
        )
        overlay.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            xmargin=0.0,
            ymargin=0.0,
        )
        overlay.set_axis_off()
        overlay._is_figure_overlay = True
        self._figure_patch_axes = overlay
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(overlay._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return overlay

    def add_patch(self, patch: Any) -> Any:
        """Render a Plotato or Matplotlib ``Patch`` in figure-fraction coordinates across the figure.

        Parameters
        ----------
        patch : Patch
            Plotato ``Patch`` or duck-typed ``matplotlib.patches.Patch`` object
            specified in figure-fraction ``[0, 1]^2`` coordinates (or with an
            explicit ``transform``).

        Returns
        -------
        Any
            The added patch object.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.patches import Rectangle
        >>> fig, ax = plt.subplots()
        >>> fig.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, fc="none", ec="#1f77b4", lw=1.5))
        >>> assert len(fig.patches) == 1
        """
        from .patches import draw_patch as _draw_patch

        if any(existing is patch for existing in self.patches):
            return patch
        self.patches.append(patch)
        if not any(existing is patch for existing in self.artists):
            self.artists.append(patch)
        overlay = self._ensure_figure_overlay_axes()
        _draw_patch(overlay, patch)
        return patch

    def add_artist(self, artist: Any) -> Any:
        """Render a figure-level ``Patch``, ``Line2D``, or ``Text`` artist onto this figure.

        Parameters
        ----------
        artist : Any
            Plotato or Matplotlib ``Patch``, ``Line2D``, or ``Text`` artist.

        Returns
        -------
        Any
            The added artist object.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.patches import Line2D
        >>> fig, ax = plt.subplots()
        >>> fig.add_artist(Line2D([0.05, 0.95], [0.96, 0.96], color="#333333", lw=1.2))
        >>> assert len(fig.artists) == 1
        """
        from .patches import Line2D as _Line2D
        from .patches import Patch as _Patch
        from .patches import _extract_artist_transform
        from .patches import draw_artist as _draw_artist

        cls_name = type(artist).__name__
        if (
            isinstance(artist, _Patch)
            or cls_name
            in {
                "Rectangle",
                "Circle",
                "Ellipse",
                "Polygon",
                "RegularPolygon",
                "Wedge",
                "Arc",
                "FancyBboxPatch",
                "FancyArrowPatch",
                "Patch",
            }
            or callable(getattr(artist, "get_facecolor", None))
        ):
            return self.add_patch(artist)

        if any(existing is artist for existing in self.artists):
            return artist
        self.artists.append(artist)

        if (
            isinstance(artist, _Line2D)
            or cls_name == "Line2D"
            or (
                callable(getattr(artist, "get_xdata", None))
                and callable(getattr(artist, "get_ydata", None))
            )
        ):
            if not any(existing is artist for existing in self.lines):
                self.lines.append(artist)
            overlay = self._ensure_figure_overlay_axes()
            _draw_artist(overlay, artist)
            return artist

        if callable(getattr(artist, "get_text", None)) and callable(
            getattr(artist, "get_position", None)
        ):
            if (
                self._axes
                and self._is_fresh_figure
                and not self._implicit_canvas_hidden
                and self._is_untouched_implicit_canvas(self._axes[0])
            ):
                self._hide_implicit_canvas()
            pos = artist.get_position()
            tx, ty = float(pos[0]), float(pos[1])
            get_col = getattr(artist, "get_color", None)
            get_fs = getattr(artist, "get_fontsize", None)
            get_ha = getattr(artist, "get_ha", None) or getattr(
                artist, "get_horizontalalignment", None
            )
            get_va = getattr(artist, "get_va", None) or getattr(
                artist, "get_verticalalignment", None
            )
            get_wt = getattr(artist, "get_fontweight", None) or getattr(
                artist, "get_weight", None
            )
            get_rot = getattr(artist, "get_rotation", None)
            self.text(
                tx,
                ty,
                str(artist.get_text()),
                color=get_col() if callable(get_col) else None,
                fontsize=get_fs() if callable(get_fs) else None,
                ha=get_ha() if callable(get_ha) else None,
                va=get_va() if callable(get_va) else None,
                weight=get_wt() if callable(get_wt) else None,
                rotation=get_rot() if callable(get_rot) else None,
                transform=_extract_artist_transform(artist),
            )
            return artist

        return artist

    def add_axes(self, rect: Sequence[float], **kwargs: Any) -> Axes:
        """Create a positioned :class:`Axes` at ``rect = [left, bottom, width, height]`` in figure fraction.

        Parameters
        ----------
        rect : sequence of 4 float
            Normalized bounding box ``[left, bottom, width, height]`` in ``[0, 1]``
            figure coordinates (or in the coordinate space specified by ``transform``).
        **kwargs : Any
            Optional ``proj`` / ``projection``, ``proj_kw``, ``transform`` (default
            ``"figure"``), ``indicate_zoom`` / ``zoom``, ``frameon``, and formatting
            options forwarded to :meth:`Axes.format`.

        Returns
        -------
        Axes
            Newly created positioned axes instance.
        """
        if len(rect) != 4:
            raise ValueError(
                f"add_axes rect must have 4 elements [x, y, w, h], got {len(rect)}"
            )
        if not self._axes:
            self.subplots(1, 1)
            self._hide_implicit_canvas()
        elif (
            self._is_fresh_figure
            and not self._implicit_canvas_hidden
            and self._is_untouched_implicit_canvas(self._axes[0])
        ):
            self._hide_implicit_canvas()
        proj = kwargs.pop("projection", kwargs.pop("proj", None))
        proj_kw = kwargs.pop("proj_kw", None)
        zoom = kwargs.pop("indicate_zoom", kwargs.pop("zoom", False))
        transform = kwargs.pop("transform", "figure")
        frameon = kwargs.pop("frameon", kwargs.pop("frame_on", None))
        rect_vals = [float(v) for v in rect]
        host = self._axes[0]
        ax = host.inset_axes(
            rect_vals,
            transform=transform,
            indicate_zoom=bool(zoom),
            _is_positioned_axes=True,
        )
        self._added_axes.append(ax)
        if proj is not None:
            _apply_axes_projection(
                ax, self._handle, proj, proj_kw, None, None, None, None, None
            )
        if kwargs:
            ax.format(**kwargs)
        if frameon is not None:
            ax.set_frame_on(bool(frameon))
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(ax._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return ax

    def tight_layout(self, *args: Any, **kwargs: Any) -> Figure:
        """No-op compatibility method (Plotato's layout solver is already deterministic and overlap-free).

        Parameters
        ----------
        *args : Any
            Ignored positional Matplotlib compatibility arguments.
        **kwargs : Any
            Ignored keyword Matplotlib compatibility arguments (e.g. ``pad``, ``rect``).

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        return self


def close(fig: Any = None) -> None:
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
