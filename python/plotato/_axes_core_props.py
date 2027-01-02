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
    from collections.abc import Callable

    from .axes import Axes

_LOGGER = logging.getLogger("plotato")
_CACHED_DRAW_PATCH: Callable[[Axes, object], object] | None = None
_CACHED_DRAW_ARTIST: Callable[[Axes, object], object] | None = None

_AXES_INIT_DEFAULTS: dict[str, object] = {
    "_is_ternary": False,
    "_last_mappable": None,
    "_invert_x": False,
    "_invert_y": False,
    "_auto_inverted_x": False,
    "_auto_inverted_y": False,
    "_seen_non_decreasing_x": False,
    "_seen_non_decreasing_y": False,
    "_user_xlim": False,
    "_user_ylim": False,
    "_user_invert_x": False,
    "_user_invert_y": False,
    "_user_aspect": False,
    "_is_datetime_x": False,
    "_is_datetime_y": False,
    "_x_unit": None,
    "_y_unit": None,
    "_trans_data_proxy": None,
    "_trans_axes_proxy": None,
    "_xaxis_transform_proxy": None,
    "_yaxis_transform_proxy": None,
    "_color_norm_kind": None,
    "_is_inset": False,
    "_call_cycle_state": None,
    "_wcs_frame": None,
    "_coords_proxy": None,
    "_yrotation": None,
    "_is_twin_x": False,
    "_is_twin_y": False,
    "_last_contour_data": None,
    "_last_tricontour_data": None,
    "_last_pie_data": None,
    "_last_legend_entries": None,
    "_last_legend_ref": None,
    "_cmap_counter": 0,
    "_facecolor": None,
    "_patch_proxy": None,
    "_datalim_x": None,
    "_datalim_y": None,
    "_spines_proxy": None,
    "_xaxis_proxy": None,
    "_yaxis_proxy": None,
    "_external": False,
    "_minorlocator": None,
    "_xticklen_pt": 4.0,
    "_yticklen_pt": 4.0,
    "_xtickwidth_pt": 0.8,
    "_ytickwidth_pt": 0.8,
    "_panel_side": None,
    "_panel_parent": None,
    "_gridlines_major": None,
    "_gridlines_minor": None,
    "_xlabel_visible": True,
    "_ylabel_visible": True,
    "_axis_on": True,
    "_frame_on": True,
    "_deleted": False,
    "_bounds_in_figure": False,
    "_pre_axis_off_state": None,
    "_pre_frame_off_state": None,
}


def _axes_init(
    self: Axes | _AxesMixinHost,
    figure: Any,
    handle: FigureHandle,
    axes_id: int,
    is_3d: bool = False,
    *,
    _sync_rc: bool = True,
) -> None:
    d = self.__dict__
    d.update(_AXES_INIT_DEFAULTS)
    d["_figure"] = figure
    d["_handle"] = handle
    d["_id"] = int(axes_id)
    d["_is_3d"] = bool(is_3d)
    d["_ternary_cfg"] = {}
    d["_data_insets"] = []
    d["_datashade_layers"] = []
    d["_custom_arrows"] = []
    d["_fancy_arrows"] = []
    d["_blended_annotations"] = []
    d["_transformed_patches"] = []
    d["_live_line_collections"] = []
    d["_insets"] = []
    d["_twins"] = []
    d["_format_meta"] = {}
    d["_tick_params_meta"] = {}
    d["_spine_offsets"] = {}
    d["_registered_cmaps"] = {}
    d["texts"] = []
    d["containers"] = []
    d["collections"] = []
    d["patches"] = []
    d["lines"] = []
    d["_labeled_handles"] = []
    d["_panel_dict"] = {"left": [], "right": [], "top": [], "bottom": []}
    d["_gridliner_overrides"] = {}
    rc_ab = dict.__getitem__(rc, "axes.axisbelow")
    d["_axisbelow"] = rc_ab
    if _sync_rc and handle is not None:
        if rc_ab is True:
            ab_mode = "below"
        elif rc_ab is False:
            ab_mode = "above"
        elif isinstance(rc_ab, str) and rc_ab.strip().lower() == "line":
            ab_mode = "line"
            d["_axisbelow"] = "line"
        else:
            ab_mode = "below"
        if ab_mode != "below" and hasattr(handle, "set_axes_axisbelow"):
            try:
                handle.set_axes_axisbelow(d["_id"], ab_mode)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("Failed to apply initial axisbelow mode: %s", exc)
    if figure is not None:
        live_set = getattr(figure, "_live_axes_wrappers", None)
        if live_set is not None:
            live_set.add(self)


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
    global _CACHED_DRAW_ARTIST
    fn = _CACHED_DRAW_ARTIST
    if fn is None:
        from .patches import draw_artist as fn

        _CACHED_DRAW_ARTIST = fn
    fn(cast("Axes", self), artist)
    return artist


def _axes_add_collection(
    self: Axes | _AxesMixinHost, collection: object, autolim: bool = True
) -> object:
    """Register and render a Matplotlib-compatible artist collection on this axes.

    Parameters
    ----------
    collection : Any
        Collection artist instance (such as a ``LineCollection`` or
        ``PatchCollection``) to attach to ``self.collections`` and render.
    autolim : bool, default True
        When ``True`` and the collection is in data coordinates, include its
        segment bounds when computing axis limits.

    Returns
    -------
    Any
        The registered collection instance.
    """
    if not any(existing is collection for existing in self.collections):
        self.collections.append(collection)
    from ._patches_collections import _draw_line_collection, _is_line_collection

    if _is_line_collection(collection):
        _draw_line_collection(cast("Axes", self), collection, autolim=bool(autolim))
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
    global _CACHED_DRAW_PATCH
    fn = _CACHED_DRAW_PATCH
    if fn is None:
        from .patches import draw_patch as fn

        _CACHED_DRAW_PATCH = fn
    self.patches.append(patch)
    fn(cast("Axes", self), patch)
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
    global _CACHED_DRAW_ARTIST
    fn = _CACHED_DRAW_ARTIST
    if fn is None:
        from .patches import draw_artist as fn

        _CACHED_DRAW_ARTIST = fn
    self.lines.append(line)
    fn(cast("Axes", self), line)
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


def _axes_update_datalim(
    self: Axes | _AxesMixinHost,
    xys: Any,
    updatex: bool = True,
    updatey: bool = True,
) -> None:
    """Expand tracked data limits with 2D ``(x, y)`` corner or vertex points.

    Provides Matplotlib compatibility for third-party libraries (such as
    NetworkX ``draw_networkx_edges``) that call ``ax.update_datalim(corners)``
    followed by ``ax.autoscale_view()``.

    Parameters
    ----------
    xys : array-like of shape (N, 2)
        Sequence or array of ``(x, y)`` data coordinates (e.g. ``((xmin, ymin), (xmax, ymax))``).
    updatex : bool, default True
        Whether to update tracked x-axis data limits.
    updatey : bool, default True
        Whether to update tracked y-axis data limits.
    """
    import numpy as np

    arr = np.asarray(xys, dtype=np.float64)
    if arr.size == 0:
        return
    if arr.ndim == 1:
        if arr.size != 2:
            raise ValueError(
                f"update_datalim() expected (N, 2) points, got shape {arr.shape}"
            )
        arr = arr.reshape(1, 2)
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"update_datalim() expected (N, 2) points, got shape {arr.shape}"
        )
    if updatex:
        xs = arr[:, 0]
        xs = xs[np.isfinite(xs)]
        if xs.size > 0:
            lo, hi = float(np.min(xs)), float(np.max(xs))
            cur_x = getattr(self, "_datalim_x", None)
            if cur_x is not None:
                lo = min(lo, float(cur_x[0]))
                hi = max(hi, float(cur_x[1]))
            setattr(self, "_datalim_x", (lo, hi))
    if updatey:
        ys = arr[:, 1]
        ys = ys[np.isfinite(ys)]
        if ys.size > 0:
            lo, hi = float(np.min(ys)), float(np.max(ys))
            cur_y = getattr(self, "_datalim_y", None)
            if cur_y is not None:
                lo = min(lo, float(cur_y[0]))
                hi = max(hi, float(cur_y[1]))
            setattr(self, "_datalim_y", (lo, hi))


def _collect_native_series_extents(
    self: Axes | _AxesMixinHost,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return finite ``(xmin, xmax), (ymin, ymax)`` extents across native plotted series."""
    import json
    import numpy as np

    try:
        doc = json.loads(self._handle.to_json())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None, None
    ax_spec = self._find_ax_spec_in_doc(doc, self._id)
    if not isinstance(ax_spec, dict):
        return None, None
    xs: list[float] = []
    ys: list[float] = []

    def _extend_num(dest: list[float], vals: object) -> None:
        if isinstance(vals, (list, tuple)):
            for v in vals:
                if isinstance(v, (int, float)) and np.isfinite(v):
                    dest.append(float(v))

    for s_entry in ax_spec.get("series") or ():
        if not isinstance(s_entry, dict) or not s_entry:
            continue
        body = next(iter(s_entry.values()))
        if not isinstance(body, dict):
            continue
        for xk in ("x", "positions", "edges", "x_edges", "x0", "x1"):
            _extend_num(xs, body.get(xk))
        for yk in ("y", "y1", "y2", "heights", "bottoms", "y_edges", "y0"):
            _extend_num(ys, body.get(yk))
    xb = (min(xs), max(xs)) if xs else None
    yb = (min(ys), max(ys)) if ys else None
    return xb, yb


def _axes_autoscale_view(
    self: Axes | _AxesMixinHost,
    tight: bool | None = None,
    scalex: bool = True,
    scaley: bool = True,
) -> None:
    """Apply tracked data limits from ``update_datalim()`` unioned with native data extents.

    Parameters
    ----------
    tight : bool or None, optional
        When ``True``, omit automatic margins around tracked data limits.
    scalex : bool, default True
        Whether to autoscale the x-axis.
    scaley : bool, default True
        Whether to autoscale the y-axis.
    """
    dx = getattr(self, "_datalim_x", None)
    dy = getattr(self, "_datalim_y", None)
    if dx is None and dy is None:
        return None
    native_x, native_y = _collect_native_series_extents(self)
    new_xlim: tuple[float, float] | None = None
    new_ylim: tuple[float, float] | None = None
    pad_frac = 0.0 if tight else 0.05
    if scalex and not getattr(self, "_user_xlim", False) and dx is not None:
        lo, hi = float(dx[0]), float(dx[1])
        if native_x is not None:
            lo = min(lo, native_x[0])
            hi = max(hi, native_x[1])
        span = hi - lo
        pad = (span * pad_frac) if span > 0.0 else 0.5
        new_xlim = (lo - pad, hi + pad)
    if scaley and not getattr(self, "_user_ylim", False) and dy is not None:
        lo, hi = float(dy[0]), float(dy[1])
        if native_y is not None:
            lo = min(lo, native_y[0])
            hi = max(hi, native_y[1])
        span = hi - lo
        pad = (span * pad_frac) if span > 0.0 else 0.5
        new_ylim = (lo - pad, hi + pad)
    if new_xlim is not None or new_ylim is not None:
        self._handle.format_axes(self._id, xlim=new_xlim, ylim=new_ylim)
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
