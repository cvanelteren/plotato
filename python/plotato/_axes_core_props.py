"""Core initialization, artist registration, text, and geometry helpers for ``Axes``."""

from __future__ import annotations

import json
import logging
import math
from typing import Any, TYPE_CHECKING, cast


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
if TYPE_CHECKING:
    from ._plotato import FigureHandle

from ._axes_helpers import (
    _Bbox,
    _ExternalContext,
    _find_axes_layout_and_bounds,
    _TextProxy,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes

_LOGGER = logging.getLogger("plotato")


def _axes_init(
    self: Axes | _AxesMixinHost,
    figure: Any,
    handle: FigureHandle,
    axes_id: int,
    is_3d: bool = False,
    *,
    _sync_rc: bool = True,
) -> None:
    self._figure = figure
    self._handle = handle
    self._id = int(axes_id)
    self._is_3d = bool(is_3d)
    self._is_ternary = False
    self._ternary_cfg = {}
    self._last_mappable = None
    self._invert_x = False
    self._invert_y = False
    self._auto_inverted_x = False
    self._auto_inverted_y = False
    self._seen_non_decreasing_x = False
    self._seen_non_decreasing_y = False
    self._user_xlim = False
    self._user_ylim = False
    self._user_invert_x = False
    self._user_invert_y = False
    self._user_aspect = False
    self._is_datetime_x = False
    self._is_datetime_y = False
    self._x_unit = None
    self._y_unit = None
    self._data_insets = []
    self._datashade_layers = []
    self._custom_arrows = []
    self._fancy_arrows = []
    self._blended_annotations = []
    self._transformed_patches = []
    self._trans_data_proxy = None
    self._trans_axes_proxy = None
    self._xaxis_transform_proxy = None
    self._yaxis_transform_proxy = None
    self._insets = []
    self._twins = []
    self._color_norm_kind = None
    self._is_inset = False
    self._call_cycle_state = None
    self._wcs_frame = None
    self._coords_proxy = None
    self._yrotation = None
    self._format_meta = {}
    self._tick_params_meta = {}
    self._spine_offsets = {}
    self._is_twin_x = False
    self._is_twin_y = False
    self._last_contour_data = None
    self._last_tricontour_data = None
    self._last_pie_data = None
    self._last_legend_entries = None
    self._last_legend_ref = None
    self._cmap_counter = 0
    self._registered_cmaps = {}
    self._facecolor = None
    self._spines_proxy = None
    self._xaxis_proxy = None
    self._yaxis_proxy = None
    self._external = False
    self._minorlocator = None
    self._xticklen_pt = 4.0
    self._yticklen_pt = 4.0
    self._xtickwidth_pt = 0.8
    self._ytickwidth_pt = 0.8
    self.texts = []
    self.containers = []
    self.collections = []
    self.patches = []
    self.lines = []
    self._labeled_handles = []
    self._panel_dict = {
        "left": [],
        "right": [],
        "top": [],
        "bottom": [],
    }
    self._panel_side = None
    self._panel_parent = None
    self._gridlines_major = None
    self._gridlines_minor = None
    self._gridliner_overrides = {}
    self._xlabel_visible = True
    self._ylabel_visible = True
    self._axisbelow = rc["axes.axisbelow"]
    self._axis_on = True
    self._frame_on = True
    self._deleted = False
    self._bounds_in_figure = False
    self._pre_axis_off_state = None
    self._pre_frame_off_state = None
    if _sync_rc and handle is not None:
        rc_ab = self._axisbelow
        if isinstance(rc_ab, bool):
            ab_mode = "below" if rc_ab else "above"
        elif isinstance(rc_ab, str) and rc_ab.strip().lower() == "line":
            ab_mode = "line"
            self._axisbelow = "line"
        else:
            ab_mode = "below"
        if ab_mode != "below" and hasattr(handle, "set_axes_axisbelow"):
            try:
                handle.set_axes_axisbelow(self._id, ab_mode)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("Failed to apply initial axisbelow mode: %s", exc)
    if figure is not None and hasattr(figure, "_live_axes_wrappers"):
        figure._live_axes_wrappers.add(self)


def _axes_set(self: Axes | _AxesMixinHost, **kwargs: Any) -> Axes:
    """Matplotlib-compatible bulk property setter delegating to :meth:`format`.

    Parameters
    ----------
    **kwargs : Any
        Axes formatting properties such as ``xlabel``, ``ylabel``, ``zlabel``,
        ``title``, ``xlim``, ``ylim``, ``zlim``, ``xticks``, ``yticks``,
        ``xticklabels``, ``yticklabels``, ``xscale``, ``yscale``, ``aspect``,
        ``facecolor``/``fc``, ``grid``, ``spines``, ``axisbelow``, and ``frame_on``.

    Returns
    -------
    Axes
        ``self`` for method chaining.
    """
    fmt_keys = {
        "xlabel",
        "ylabel",
        "zlabel",
        "title",
        "xlim",
        "ylim",
        "zlim",
        "xticks",
        "yticks",
        "xticklabels",
        "yticklabels",
        "xscale",
        "yscale",
        "aspect",
        "facecolor",
        "fc",
        "grid",
        "spines",
    }
    fmt_kw = {k: v for k, v in kwargs.items() if k in fmt_keys}
    if "fc" in fmt_kw and "facecolor" not in fmt_kw:
        fmt_kw["facecolor"] = fmt_kw.pop("fc")
    if "axisbelow" in kwargs:
        self.set_axisbelow(kwargs["axisbelow"])
    if "frame_on" in kwargs:
        self.set_frame_on(bool(kwargs["frame_on"]))
    if fmt_kw:
        self.format(**fmt_kw)
    return cast("Axes", self)


def _axes_add_artist(self: Axes | _AxesMixinHost, artist: object) -> object:
    """Render a Plotato or duck-typed Matplotlib artist onto this axes.

    Parameters
    ----------
    artist : Patch, Line2D, Text, or duck-typed Matplotlib artist
        Plotato or Matplotlib-compatible vector artist object to draw onto
        this subplot axes.

    Returns
    -------
    Any
        The added artist instance.
    """
    from .patches import draw_artist as _draw_artist

    _draw_artist(cast("Axes", self), artist)
    return artist


def _axes_add_collection(
    self: Axes | _AxesMixinHost, collection: object, autolim: bool = True
) -> object:
    """Register a Matplotlib-compatible artist collection on this axes.

    Parameters
    ----------
    collection : Any
        Collection artist instance (such as a ``LineCollection`` or
        ``PatchCollection``) to attach to ``self.collections``.
    autolim : bool, default True
        Accepted for Matplotlib signature compatibility.

    Returns
    -------
    Any
        The registered collection instance.
    """
    self.collections.append(collection)
    return collection


def _axes_add_patch(self: Axes | _AxesMixinHost, patch: object) -> object:
    """Render a Plotato :class:`Patch` (or duck-typed Matplotlib patch) onto this axes.

    Parameters
    ----------
    patch : Patch or duck-typed matplotlib.patches.Patch
        Geometric patch instance (such as ``Rectangle``, ``Circle``, ``Polygon``,
        ``Ellipse``, ``Wedge``, or ``FancyBboxPatch``) to render on this axes.

    Returns
    -------
    Any
        The added patch instance.
    """
    from .patches import draw_patch as _draw_patch

    self.patches.append(patch)
    _draw_patch(cast("Axes", self), patch)
    return patch


def _axes_add_line(self: Axes | _AxesMixinHost, line: object) -> object:
    """Render a :class:`Line2D` artist onto this axes.

    Parameters
    ----------
    line : Line2D or duck-typed matplotlib.lines.Line2D
        Line artist exposing ``get_xdata()``, ``get_ydata()``, and stroke styling
        to render onto this axes.

    Returns
    -------
    Any
        The added line artist instance.
    """
    from .patches import draw_artist as _draw_artist

    self.lines.append(line)
    _draw_artist(cast("Axes", self), line)
    return line


def _axes_get_legend_handles_labels(
    self: Axes | _AxesMixinHost,
) -> tuple[list[object], list[str]]:
    """Return deduplicated labeled artist handles and their legend strings.

    Returns
    -------
    tuple of (list, list of str)
        Pair ``(handles, labels)`` omitting private labels starting with ``"_"``.
    """
    handles: list[object] = []
    labels: list[str] = []
    seen: set[str] = set()
    for h in self._labeled_handles:
        lbl = h.get_label()
        if lbl and not lbl.startswith("_") and lbl not in seen:
            seen.add(lbl)
            handles.append(h)
            labels.append(lbl)
    return (handles, labels)


def _axes_get_legend(self: Axes | _AxesMixinHost) -> object:
    """Return a live Matplotlib-style legend proxy for this axes' legend, or ``None``.

    Returns
    -------
    LegendProxy or None
        Proxy exposing ``get_texts()`` and styling methods, or ``None`` if unset.
    """
    from . import legends as _legends_mod

    return _legends_mod._legend_proxy_for(self)


def _axes_autoscale_view(
    self: Axes | _AxesMixinHost, *args: object, **kwargs: object
) -> None:
    """No-op Matplotlib compatibility method (Plotato autoscales data bounds automatically).

    Parameters
    ----------
    *args : Any
        Ignored positional Matplotlib compatibility arguments.
    **kwargs : Any
        Ignored keyword Matplotlib compatibility arguments (``tight``, ``scalex``, ``scaley``).
    """
    return None


def _axes_relim(self: Axes | _AxesMixinHost, *args: object, **kwargs: object) -> None:
    """No-op Matplotlib compatibility method (data limits are tracked natively in Rust).

    Parameters
    ----------
    *args : Any
        Ignored positional Matplotlib compatibility arguments.
    **kwargs : Any
        Ignored keyword Matplotlib compatibility arguments (``visible_only``).
    """
    return None


def _axes_set_autoscale_on(self: Axes | _AxesMixinHost, b: bool) -> None:
    """No-op Matplotlib compatibility setter for autoscaling state.

    Parameters
    ----------
    b : bool
        Requested autoscaling flag (accepted for API compatibility).
    """
    return None


def _axes_get_autoscale_on(self: Axes | _AxesMixinHost) -> bool:
    """Return whether autoscaling is active on this axes.

    Returns
    -------
    bool
        Always ``True`` for Matplotlib compatibility.
    """
    return True


def _axes_findobj(
    self: Axes | _AxesMixinHost, match: object = None, include_self: bool = True
) -> list[object]:
    """Return child text/artist proxies matching a Matplotlib-style ``findobj`` query.

    Parameters
    ----------
    match : callable, type, or None, optional
        Optional predicate or artist type accepted for Matplotlib compatibility.
    include_self : bool, default True
        Accepted for Matplotlib compatibility.

    Returns
    -------
    list of _TextProxy
        Text proxies attached to this axes (or a single placeholder proxy if empty).
    """
    texts = self.get_texts()
    if texts:
        return list(texts)
    return [_TextProxy("")]


def _axes_get_texts(self: Axes | _AxesMixinHost) -> list[_TextProxy]:
    """Return legend text proxies (compatible with ``leg = ax.legend(); leg.get_texts()``).

    When this axes has a legend, the proxies are live: ``set_color(...)`` recolors the
    matching legend entry (display order, honoring ``alphabetize`` / ``reverse``).

    Returns
    -------
    list of _TextProxy
        Ordered text proxies for legend or series labels on this axes.
    """
    from . import legends as _legends_mod

    ref = _legends_mod._legend_ref_for(self)
    if ref is not None:
        live = ref.texts(_TextProxy)
        if live:
            return live
    # No live or queued legend: any cached `_last_legend_entries` list is stale (its
    # legend was removed natively or by JSON patch), so never resurrect its labels.
    if self._labeled_handles:
        out_h: list[_TextProxy] = []
        seen_h: set[str] = set()
        for h in self._labeled_handles:
            lbl = h.get_label()
            if lbl and not lbl.startswith("_") and lbl not in seen_h:
                seen_h.add(lbl)
                out_h.append(_TextProxy(lbl))
        if out_h:
            return out_h
    # Fall back to series labels recorded in the Rust figure spec for this axes
    labels_out: list[_TextProxy] = []
    seen: set[str] = set()
    try:
        spec = json.loads(self._handle.spec_meta_json())
        for ax_item in spec.get("axes", ()):
            if int(ax_item.get("id", -1)) == self._id:
                for ser in ax_item.get("series", ()):
                    if isinstance(ser, dict):
                        # Rust serializes enum variants as {VariantName: {..., label: ...}}
                        for v in ser.values():
                            if isinstance(v, dict):
                                lbl = v.get("label")
                                if (
                                    isinstance(lbl, str)
                                    and lbl
                                    and not lbl.startswith("_")
                                    and lbl not in seen
                                ):
                                    seen.add(lbl)
                                    labels_out.append(_TextProxy(lbl))
                break
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to inspect spec_meta_json for series labels: %s", exc)
    return labels_out


def _axes_get_window_extent(self: Axes | _AxesMixinHost, renderer: Any = None) -> _Bbox:
    """Return this axes' plot box in bottom-origin display pixels as a ``_Bbox``.

    Parameters
    ----------
    renderer : Any, optional
        Optional Matplotlib renderer placeholder (ignored; Plotato queries the
        native layout solver directly).

    Returns
    -------
    _Bbox
        Plot box bounding rectangle in bottom-origin pixel coordinates.
    """
    dpi = float(getattr(self._figure, "dpi", 150.0))
    try:
        layout = json.loads(self._handle.layout_json())
        raw_dpi = layout.get("dpi")
        if raw_dpi is not None and float(raw_dpi) > 0.0:
            dpi = float(raw_dpi)
        scale = dpi / 72.0
        fig_h_pt = float(layout.get("figure_height_pt") or 0.0)
        found = _find_axes_layout_and_bounds(layout, int(self._id))
        if found is not None:
            pb, _, _ = found
            pb_x = float(pb.get("x", 0.0))
            pb_y = float(pb.get("y", 0.0))
            pb_w = float(pb.get("width", 200.0))
            pb_h = float(pb.get("height", 150.0))
            by_pt = (
                fig_h_pt - (pb_y + pb_h)
                if math.isfinite(fig_h_pt) and fig_h_pt > 0.0
                else pb_y
            )
            return _Bbox.from_bounds(
                pb_x * scale,
                by_pt * scale,
                max(1.0, pb_w * scale),
                max(1.0, pb_h * scale),
            )
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to compute axes bbox from layout_json: %s", exc)
    return _Bbox.from_bounds(0.0, 0.0, 300.0, 200.0)


def _axes_external(
    self: Axes | _AxesMixinHost, *args: object, **kwargs: object
) -> _ExternalContext:
    """Context manager enabling UltraPlot-compatible external plotting mode on this axes.

    Parameters
    ----------
    *args : Any
        Optional positional compatibility arguments accepted and ignored.
    **kwargs : Any
        Optional keyword compatibility arguments accepted and ignored.

    Returns
    -------
    _ExternalContext
        Context manager setting external plotting state for the duration of the block.
    """
    return _ExternalContext(cast("Axes", self))


def _axes_get_external(self: Axes | _AxesMixinHost) -> bool:
    """Return whether external plotting mode is currently enabled on this axes.

    Returns
    -------
    bool
        ``True`` when inside an :meth:`external` block or after ``set_external(True)``.
    """
    return self._external


def _axes_set_external(self: Axes | _AxesMixinHost, value: bool = True) -> Axes:
    """Toggle UltraPlot-compatible external plotting mode on this axes.

    Parameters
    ----------
    value : bool, default True
        Whether external plotting mode is enabled.

    Returns
    -------
    Axes
        ``self`` for method chaining.
    """
    self._external = bool(value)
    return cast("Axes", self)
