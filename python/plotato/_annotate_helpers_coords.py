"""Coordinate conversion and layout metrics helpers for annotations."""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from .data import coerce_coord_scalar

_DEFAULT_FIGSIZE_IN = (6.4, 4.8)


_DEFAULT_DPI = 150.0


_BEZIER_SAMPLES = 32


_DEFAULT_HEAD_LENGTH_PT = 6.0


_DEFAULT_HEAD_WIDTH_PT = 4.0


_DEFAULT_MUTATION_SCALE = 10.0


_NAMED_FONTSIZES_PT: dict[str, float] = {
    "xx-small": 6.0,
    "x-small": 7.5,
    "small": 9.0,
    "med-small": 9.5,
    "medium": 10.5,
    "med": 10.5,
    "med-large": 12.0,
    "large": 13.0,
    "x-large": 15.0,
    "xx-large": 18.0,
    "smaller": 9.0,
    "larger": 13.0,
}


_ARROWSTYLE_HEADS: dict[str, tuple[bool, bool]] = {
    "->": (False, True),
    "-|>": (False, True),
    "simple": (False, True),
    "fancy": (False, True),
    "wedge": (False, True),
    "<-": (True, False),
    "<|-": (True, False),
    "<->": (True, True),
    "<|-|>": (True, True),
    "-": (False, False),
}


def _find_axes_layout(
    layout: Mapping[str, object], axes_id: int
) -> Mapping[str, Any] | None:
    """Recursively locate the layout dictionary for ``axes_id``, inheriting host ``plot_box`` for twins."""
    from ._spec_tree import find_axes_layout

    return find_axes_layout(layout, axes_id, inherit_host_plot_box=True)


def _get_axes_bounds(
    ax: Axes | _AxesMixinHost,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``((x0, x1), (y0, y1))`` data bounds with ``(0.0, 1.0)`` fallback."""
    xlim = (0.0, 1.0)
    ylim = (0.0, 1.0)

    get_xlim = getattr(ax, "get_xlim", None)
    if callable(get_xlim):
        with contextlib.suppress(TypeError, ValueError, AttributeError, RuntimeError):
            raw_x = get_xlim()
            if isinstance(raw_x, (list, tuple)) and len(raw_x) == 2:
                x0, x1 = float(raw_x[0]), float(raw_x[1])
                if math.isfinite(x0) and math.isfinite(x1) and x0 != x1:
                    xlim = (x0, x1)

    get_ylim = getattr(ax, "get_ylim", None)
    if callable(get_ylim):
        with contextlib.suppress(TypeError, ValueError, AttributeError, RuntimeError):
            raw_y = get_ylim()
            if isinstance(raw_y, (list, tuple)) and len(raw_y) == 2:
                y0, y1 = float(raw_y[0]), float(raw_y[1])
                if math.isfinite(y0) and math.isfinite(y1) and y0 != y1:
                    ylim = (y0, y1)

    return xlim, ylim


def _get_layout_metrics_pt(
    ax: Axes | _AxesMixinHost,
) -> tuple[float, float, float, float, float, float, float]:
    """Return ``(box_left_pt, box_bottom_pt, box_w_pt, box_h_pt, fig_w_pt, fig_h_pt, dpi)``.

    All origin coordinates are bottom-left in typographic points (matching Matplotlib's
    figure/axes coordinate convention) even though Plotato's `layout_json()` uses
    top-left SVG coordinates.
    """
    box_left_pt: float | None = None
    box_bottom_pt: float | None = None
    width_pt: float | None = None
    height_pt: float | None = None
    fig_w_pt: float | None = None
    fig_h_pt: float | None = None
    dpi: float | None = None

    handle = getattr(ax, "_handle", None)
    axes_id = getattr(ax, "_id", None)
    if handle is not None and hasattr(handle, "layout_json"):
        with contextlib.suppress(
            TypeError, ValueError, KeyError, AttributeError, RuntimeError
        ):
            layout = json.loads(handle.layout_json())
            raw_dpi = layout.get("dpi")
            if raw_dpi is not None and float(raw_dpi) > 0.0:
                dpi = float(raw_dpi)
            fw = layout.get("figure_width_pt")
            if fw is not None and math.isfinite(float(fw)) and float(fw) > 0.0:
                fig_w_pt = float(fw)
            fh = layout.get("figure_height_pt")
            if fh is not None and math.isfinite(float(fh)) and float(fh) > 0.0:
                fig_h_pt = float(fh)
            if axes_id is not None:
                ax_lay = _find_axes_layout(layout, int(axes_id))
                if ax_lay is not None and isinstance(ax_lay.get("plot_box"), Mapping):
                    pb = ax_lay["plot_box"]
                    w = float(pb.get("width", 0.0))
                    h = float(pb.get("height", 0.0))
                    px = float(pb.get("x", 0.0))
                    py = float(pb.get("y", 0.0))
                    if math.isfinite(w) and w > 0.0:
                        width_pt = w
                    if math.isfinite(h) and h > 0.0:
                        height_pt = h
                    if math.isfinite(px):
                        box_left_pt = px
                    if (
                        fig_h_pt is not None
                        and height_pt is not None
                        and math.isfinite(py)
                    ):
                        box_bottom_pt = fig_h_pt - (py + height_pt)

    fig = getattr(ax, "_figure", None) or getattr(ax, "figure", None)
    if dpi is None and fig is not None:
        raw_fig_dpi = getattr(fig, "dpi", None)
        if raw_fig_dpi is not None:
            with contextlib.suppress(TypeError, ValueError):
                val = float(raw_fig_dpi)
                if math.isfinite(val) and val > 0.0:
                    dpi = val

    if (fig_w_pt is None or fig_h_pt is None) and fig is not None:
        get_size = getattr(fig, "get_size_inches", None)
        if callable(get_size):
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                sz = get_size()
                if isinstance(sz, (list, tuple)) and len(sz) == 2:
                    w_in, h_in = float(sz[0]), float(sz[1])
                    if fig_w_pt is None and math.isfinite(w_in) and w_in > 0.0:
                        fig_w_pt = w_in * 72.0
                    if fig_h_pt is None and math.isfinite(h_in) and h_in > 0.0:
                        fig_h_pt = h_in * 72.0

    if (
        (fig_w_pt is None or fig_h_pt is None)
        and handle is not None
        and (hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json"))
    ):
        with contextlib.suppress(
            TypeError, ValueError, KeyError, AttributeError, RuntimeError
        ):
            raw_json = (
                handle.spec_meta_json()
                if hasattr(handle, "spec_meta_json")
                else handle.to_json()
            )
            spec = json.loads(raw_json)
            sz = spec.get("size_in")
            if isinstance(sz, (list, tuple)) and len(sz) == 2:
                w_in, h_in = float(sz[0]), float(sz[1])
                if fig_w_pt is None and math.isfinite(w_in) and w_in > 0.0:
                    fig_w_pt = w_in * 72.0
                if fig_h_pt is None and math.isfinite(h_in) and h_in > 0.0:
                    fig_h_pt = h_in * 72.0
            if dpi is None and spec.get("dpi") is not None:
                d_val = float(spec["dpi"])
                if math.isfinite(d_val) and d_val > 0.0:
                    dpi = d_val

    if fig_w_pt is None:
        fig_w_pt = _DEFAULT_FIGSIZE_IN[0] * 72.0
    if fig_h_pt is None:
        fig_h_pt = _DEFAULT_FIGSIZE_IN[1] * 72.0
    if width_pt is None:
        width_pt = fig_w_pt
    if height_pt is None:
        height_pt = fig_h_pt
    if box_left_pt is None:
        box_left_pt = 0.0
    if box_bottom_pt is None:
        box_bottom_pt = 0.0
    if dpi is None:
        dpi = _DEFAULT_DPI

    return (box_left_pt, box_bottom_pt, width_pt, height_pt, fig_w_pt, fig_h_pt, dpi)


def _get_axes_metrics_pt(ax: Axes | _AxesMixinHost) -> tuple[float, float, float]:
    """Return ``(axes_width_pt, axes_height_pt, dpi)`` for point/pixel conversions."""
    _, _, width_pt, height_pt, _, _, dpi = _get_layout_metrics_pt(ax)
    return (width_pt, height_pt, dpi)


def _normalize_coord_name(name: object) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def _get_axes_scale_and_inversion(
    ax: Axes | _AxesMixinHost,
) -> tuple[Any, Any, bool, bool]:
    """Return ``(xscale_spec, yscale_spec, invert_x, invert_y)`` for ``ax`` (including twins)."""
    invert_x = bool(getattr(ax, "_invert_x", False))
    invert_y = bool(getattr(ax, "_invert_y", False))
    handle = getattr(ax, "_handle", None)
    axes_id = getattr(ax, "_id", None)
    if (
        handle is not None
        and axes_id is not None
        and (hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json"))
    ):
        with contextlib.suppress(
            TypeError, ValueError, KeyError, AttributeError, RuntimeError
        ):
            from .patches import _find_axes_spec_and_host

            raw_json = (
                handle.spec_meta_json()
                if hasattr(handle, "spec_meta_json")
                else handle.to_json()
            )
            spec_doc = json.loads(raw_json)
            ax_spec, host_spec, tw_kind = _find_axes_spec_and_host(
                spec_doc, int(axes_id)
            )
            if isinstance(ax_spec, Mapping):
                cfg = ax_spec.get("config") or {}
                host_cfg = (
                    (host_spec.get("config") or {})
                    if isinstance(host_spec, Mapping)
                    else {}
                )
                if isinstance(cfg, Mapping):
                    if tw_kind == "TwinX" and isinstance(host_cfg, Mapping):
                        return (
                            host_cfg.get("xscale", "Linear"),
                            cfg.get("yscale", "Linear"),
                            bool(host_cfg.get("invert_x", invert_x)),
                            bool(cfg.get("invert_y", invert_y)),
                        )
                    if tw_kind == "TwinY" and isinstance(host_cfg, Mapping):
                        return (
                            cfg.get("xscale", "Linear"),
                            host_cfg.get("yscale", "Linear"),
                            bool(cfg.get("invert_x", invert_x)),
                            bool(host_cfg.get("invert_y", invert_y)),
                        )
                    return (
                        cfg.get("xscale", "Linear"),
                        cfg.get("yscale", "Linear"),
                        bool(cfg.get("invert_x", invert_x)),
                        bool(cfg.get("invert_y", invert_y)),
                    )
    return ("Linear", "Linear", invert_x, invert_y)


def _frac_to_data_coord(
    frac: float,
    lo: float,
    hi: float,
    scale_spec: object = None,
    inverted: bool = False,
) -> float:
    """Convert axes fraction ``frac`` to data coordinate, respecting log/symlog/power/logit scales."""
    if scale_spec is None or scale_spec == "Linear":
        return lo + frac * (hi - lo)
    from .patches import _scale_forward_scalar, _scale_inverse_scalar

    s_lo, s_hi = (hi, lo) if lo > hi else (lo, hi)
    eff_inv = bool(inverted) or (lo > hi)
    u = (1.0 - frac) if eff_inv else frac
    f0 = _scale_forward_scalar(s_lo, scale_spec)
    f1 = _scale_forward_scalar(s_hi, scale_spec)
    if math.isfinite(f0) and math.isfinite(f1) and abs(f1 - f0) > 1e-15:
        out = _scale_inverse_scalar(f0 + u * (f1 - f0), scale_spec)
        if math.isfinite(out):
            return out
    return lo + frac * (hi - lo)


def _resolve_axis_coord(
    val: float,
    coord: str,
    lo: float,
    hi: float,
    span_pt: float,
    dpi: float,
    ref_val: float,
    *,
    box_origin_pt: float = 0.0,
    fig_span_pt: float | None = None,
    scale_spec: object = None,
    inverted: bool = False,
) -> float:
    key = _normalize_coord_name(coord)
    span = hi - lo
    eff_fig_span = span_pt if fig_span_pt is None else fig_span_pt
    if key == "data":
        return val
    if key in ("axes fraction", "axes"):
        return _frac_to_data_coord(
            val, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
    if key in ("figure fraction", "figure"):
        ax_frac = (val * eff_fig_span - box_origin_pt) / span_pt
        return _frac_to_data_coord(
            ax_frac, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
    if key == "offset points":
        ref_frac = _data_to_axes_frac(
            ref_val, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
        return _frac_to_data_coord(
            ref_frac + val / span_pt,
            lo,
            hi,
            scale_spec=scale_spec,
            inverted=inverted,
        )
    if key == "offset pixels":
        ref_frac = _data_to_axes_frac(
            ref_val, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
        return _frac_to_data_coord(
            ref_frac + (val * 72.0 / dpi) / span_pt,
            lo,
            hi,
            scale_spec=scale_spec,
            inverted=inverted,
        )
    if key == "axes points":
        return _frac_to_data_coord(
            val / span_pt,
            lo,
            hi,
            scale_spec=scale_spec,
            inverted=inverted,
        )
    if key == "figure points":
        ax_frac = (val - box_origin_pt) / span_pt
        return _frac_to_data_coord(
            ax_frac, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
    if key == "axes pixels":
        return _frac_to_data_coord(
            (val * 72.0 / dpi) / span_pt,
            lo,
            hi,
            scale_spec=scale_spec,
            inverted=inverted,
        )
    if key == "figure pixels":
        ax_frac = (val * 72.0 / dpi - box_origin_pt) / span_pt
        return _frac_to_data_coord(
            ax_frac, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
    raise ValueError(f"Unsupported coordinate system: {coord!r}")


def _coord_spec_for_axis(
    ax: Axes | _AxesMixinHost, spec: Any, axis: str
) -> tuple[str, Any]:
    """Normalize a single-axis coordinate spec (str or Transform) to ``(coord_name, owner_ax)``."""
    if isinstance(spec, str):
        return (spec, None)
    from ._axes_helpers import (
        _classify_transform,
        _validate_transform_object,
        _validate_transform_owner,
    )

    _validate_transform_object(spec, target_ax=ax)
    kind, owner = _classify_transform(spec, target_ax=ax)
    _validate_transform_owner(kind, owner, target_ax=ax)
    if kind == "data":
        return ("data", owner)
    if kind == "axes":
        return ("axes fraction", owner)
    if kind == "figure":
        return ("figure fraction", None)
    if kind == "xaxis":
        return ("data" if axis == "x" else "axes fraction", owner)
    if kind == "yaxis":
        return ("axes fraction" if axis == "x" else "data", owner)
    raise ValueError(f"Unsupported coordinate system: {spec!r}")


def _data_to_axes_frac(
    val: float,
    lo: float,
    hi: float,
    scale_spec: object = None,
    inverted: bool = False,
) -> float:
    """Convert a data coordinate ``val`` on ``[lo, hi]`` to axes fraction ``[0, 1]``."""
    if scale_spec is None or scale_spec == "Linear":
        span = hi - lo
        return (val - lo) / span if abs(span) > 1e-12 else 0.0
    from .patches import _scale_forward_scalar

    s_lo, s_hi = (hi, lo) if lo > hi else (lo, hi)
    eff_inv = bool(inverted) or (lo > hi)
    f0 = _scale_forward_scalar(s_lo, scale_spec)
    f1 = _scale_forward_scalar(s_hi, scale_spec)
    fv = _scale_forward_scalar(val, scale_spec)
    if (
        math.isfinite(f0)
        and math.isfinite(f1)
        and math.isfinite(fv)
        and abs(f1 - f0) > 1e-15
    ):
        u = (fv - f0) / (f1 - f0)
        return (1.0 - u) if eff_inv else u
    span = hi - lo
    return (val - lo) / span if abs(span) > 1e-12 else 0.0


def resolve_coord(
    ax: Axes | _AxesMixinHost,
    pt: Sequence[float],
    coords: Any = "data",
    *,
    ref_xy: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Resolve an annotation point ``pt`` into axes data coordinates ``(x, y)``.

    Parameters
    ----------
    ax : Axes
        Plotato ``Axes`` instance (or compatible object exposing ``get_xlim``
        and ``get_ylim``).
    pt : Sequence[float]
        2-element sequence ``(x, y)`` expressed in the coordinate system
        specified by ``coords``.
    coords : str, Transform, or tuple[str | Transform, str | Transform], default: "data"
        Coordinate system string (for example ``"data"``, ``"axes fraction"``,
        ``"figure fraction"``, ``"offset points"``, ``"offset pixels"``), a
        Plotato Transform proxy (``ax.transData``, ``ax.transAxes``,
        ``fig.transFigure``, ``ax.get_xaxis_transform()``,
        ``ax.get_yaxis_transform()``, or any object exposing ``.transform()``),
        or a 2-tuple ``(xcoords, ycoords)``.
    ref_xy : Sequence[float], optional
        Reference point ``(x, y)`` in data coordinates used by
        ``"offset points"`` and ``"offset pixels"``. Defaults to ``(0.0, 0.0)``.

    Returns
    -------
    tuple[float, float]
        Resolved ``(x, y)`` coordinates in axes data space.

    Raises
    ------
    ValueError
        If ``pt`` does not have length 2 or an unsupported coordinate system is
        requested.
    """
    if len(pt) != 2:
        raise ValueError(f"pt must be a 2-element sequence, got length {len(pt)}")

    # Handle single Transform object (Plotato proxy or arbitrary .transform() object)
    if not isinstance(coords, (str, tuple, list)):
        from ._axes_helpers import (
            _classify_transform,
            _validate_transform_object,
            _validate_transform_owner,
        )

        _validate_transform_object(coords, target_ax=ax)
        tf_kind, tf_owner = _classify_transform(coords, target_ax=ax)
        _validate_transform_owner(tf_kind, tf_owner, target_ax=ax)
        if tf_kind is None:
            tf_fn = getattr(coords, "transform", None)
            if callable(tf_fn):
                px = np.asarray(
                    tf_fn((float(pt[0]), float(pt[1]))), dtype=np.float64
                ).ravel()
                inv_pt = np.asarray(
                    ax.transData.inverted().transform(px[:2]), dtype=np.float64
                ).ravel()
                return (float(inv_pt[0]), float(inv_pt[1]))
            raise ValueError(f"Unsupported coordinate system: {coords!r}")

        # Cross-axes transform on the same Figure: convert owner coords -> figure pt -> target ax data
        if (
            tf_owner is not None
            and tf_owner is not ax
            and tf_kind in ("data", "axes", "xaxis", "yaxis")
        ):
            o_left, o_bot, o_w, o_h, fig_w, fig_h, _ = _get_layout_metrics_pt(tf_owner)
            (ox0, ox1), (oy0, oy1) = _get_axes_bounds(tf_owner)
            o_xs, o_ys, o_ix, o_iy = _get_axes_scale_and_inversion(tf_owner)
            raw_x = (
                coerce_coord_scalar(pt[0])
                if tf_kind in ("data", "xaxis")
                else float(pt[0])
            )
            raw_y = (
                coerce_coord_scalar(pt[1])
                if tf_kind in ("data", "yaxis")
                else float(pt[1])
            )
            u_o = (
                _data_to_axes_frac(raw_x, ox0, ox1, o_xs, o_ix)
                if tf_kind in ("data", "xaxis")
                else raw_x
            )
            v_o = (
                _data_to_axes_frac(raw_y, oy0, oy1, o_ys, o_iy)
                if tf_kind in ("data", "yaxis")
                else raw_y
            )
            fig_x = (o_left + u_o * o_w) / fig_w
            fig_y = (o_bot + v_o * o_h) / fig_h
            return resolve_coord(ax, (fig_x, fig_y), "figure fraction", ref_xy=ref_xy)

        if tf_kind == "data":
            return (coerce_coord_scalar(pt[0]), coerce_coord_scalar(pt[1]))
        if tf_kind == "axes":
            coords = "axes fraction"
        elif tf_kind == "figure":
            coords = "figure fraction"
        elif tf_kind == "xaxis":
            coords = ("data", "axes fraction")
        elif tf_kind == "yaxis":
            coords = ("axes fraction", "data")

    if isinstance(coords, (tuple, list)):
        if len(coords) != 2:
            raise ValueError(
                f"Mixed coords tuple must have length 2, got length {len(coords)}"
            )
        x_coord, x_owner = _coord_spec_for_axis(ax, coords[0], "x")
        y_coord, y_owner = _coord_spec_for_axis(ax, coords[1], "y")
    else:
        x_coord = y_coord = str(coords)
        x_owner = y_owner = None

    x_key = _normalize_coord_name(x_coord)
    y_key = _normalize_coord_name(y_coord)
    px = coerce_coord_scalar(pt[0]) if x_key == "data" else float(pt[0])
    py = coerce_coord_scalar(pt[1]) if y_key == "data" else float(pt[1])
    if (
        x_key == "data"
        and y_key == "data"
        and (x_owner is None or x_owner is ax)
        and (y_owner is None or y_owner is ax)
    ):
        return (px, py)

    (x0, x1), (y0, y1) = _get_axes_bounds(ax)
    xscale, yscale, inv_x, inv_y = _get_axes_scale_and_inversion(ax)
    box_left_pt, box_bottom_pt, width_pt, height_pt, fig_w_pt, fig_h_pt, dpi = (
        _get_layout_metrics_pt(ax)
    )
    if ref_xy is not None:
        ref_x, ref_y = (
            coerce_coord_scalar(ref_xy[0]),
            coerce_coord_scalar(ref_xy[1]),
        )
    else:
        ref_x, ref_y = 0.0, 0.0

    # If a tuple element came from a different axes on the same figure, convert via figure fraction
    if x_owner is not None and x_owner is not ax:
        o_left, _, o_w, _, o_fw, _, _ = _get_layout_metrics_pt(x_owner)
        (ox0, ox1), _ = _get_axes_bounds(x_owner)
        o_xs, _, o_ix, _ = _get_axes_scale_and_inversion(x_owner)
        u_o = _data_to_axes_frac(px, ox0, ox1, o_xs, o_ix) if x_key == "data" else px
        px = (o_left + u_o * o_w) / o_fw
        x_coord = "figure fraction"
    if y_owner is not None and y_owner is not ax:
        _, o_bot, _, o_h, _, o_fh, _ = _get_layout_metrics_pt(y_owner)
        _, (oy0, oy1) = _get_axes_bounds(y_owner)
        _, o_ys, _, o_iy = _get_axes_scale_and_inversion(y_owner)
        v_o = _data_to_axes_frac(py, oy0, oy1, o_ys, o_iy) if y_key == "data" else py
        py = (o_bot + v_o * o_h) / o_fh
        y_coord = "figure fraction"

    rx = _resolve_axis_coord(
        px,
        x_coord,
        x0,
        x1,
        width_pt,
        dpi,
        ref_x,
        box_origin_pt=box_left_pt,
        fig_span_pt=fig_w_pt,
        scale_spec=xscale,
        inverted=inv_x,
    )
    ry = _resolve_axis_coord(
        py,
        y_coord,
        y0,
        y1,
        height_pt,
        dpi,
        ref_y,
        box_origin_pt=box_bottom_pt,
        fig_span_pt=fig_h_pt,
        scale_spec=yscale,
        inverted=inv_y,
    )
    return (float(rx), float(ry))
