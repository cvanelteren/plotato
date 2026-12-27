"""Standalone Matplotlib-compatible annotation coordinate and styled-arrow helpers."""

from __future__ import annotations

import contextlib
import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .colors import parse_color_rgba, rgba_to_hex
from .data import coerce_coord_scalar

__all__ = [
    "_register_blended_annotation_record",
    "_register_custom_arrow_record",
    "draw_styled_arrow",
    "resolve_coord",
    "sync_blended_annotations_in_spec",
    "sync_custom_arrows_in_spec",
]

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
    layout: Mapping[str, Any], axes_id: int
) -> Mapping[str, Any] | None:
    """Recursively locate the layout dictionary for ``axes_id``, inheriting host ``plot_box`` for twins."""

    def _search(
        entry: Any, parent_plot_box: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any] | None:
        if not isinstance(entry, Mapping):
            return None
        own_pb = entry.get("plot_box")
        eff_pb = own_pb if isinstance(own_pb, Mapping) else parent_plot_box
        if int(entry.get("axes_id", -1)) == axes_id:
            if not isinstance(own_pb, Mapping) and eff_pb is not None:
                merged = dict(entry)
                merged["plot_box"] = eff_pb
                return merged
            return entry
        for key in ("twin_x", "twin_y"):
            found = _search(entry.get(key), eff_pb)
            if found is not None:
                return found
        for key in ("extra_twins", "secondary_axes"):
            for child in entry.get(key) or ():
                found = _search(child, eff_pb)
                if found is not None:
                    return found
        for key in ("panels", "insets"):
            for container in entry.get(key) or ():
                if isinstance(container, Mapping):
                    found = _search(container.get("axes"), None)
                    if found is not None:
                        return found
        return None

    for ax_entry in layout.get("axes") or ():
        found = _search(ax_entry)
        if found is not None:
            return found
    return None


def _get_axes_bounds(ax: Any) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``((x0, x1), (y0, y1))`` data bounds with ``(0.0, 1.0)`` fallback."""
    xlim = (0.0, 1.0)
    ylim = (0.0, 1.0)

    get_xlim = getattr(ax, "get_xlim", None)
    if callable(get_xlim):
        with contextlib.suppress(TypeError, ValueError, AttributeError, RuntimeError):
            raw_x = get_xlim()
            if raw_x is not None and len(raw_x) == 2:
                x0, x1 = float(raw_x[0]), float(raw_x[1])
                if math.isfinite(x0) and math.isfinite(x1) and x0 != x1:
                    xlim = (x0, x1)

    get_ylim = getattr(ax, "get_ylim", None)
    if callable(get_ylim):
        with contextlib.suppress(TypeError, ValueError, AttributeError, RuntimeError):
            raw_y = get_ylim()
            if raw_y is not None and len(raw_y) == 2:
                y0, y1 = float(raw_y[0]), float(raw_y[1])
                if math.isfinite(y0) and math.isfinite(y1) and y0 != y1:
                    ylim = (y0, y1)

    return xlim, ylim


def _get_layout_metrics_pt(
    ax: Any,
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
                if sz is not None and len(sz) == 2:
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


def _get_axes_metrics_pt(ax: Any) -> tuple[float, float, float]:
    """Return ``(axes_width_pt, axes_height_pt, dpi)`` for point/pixel conversions."""
    _, _, width_pt, height_pt, _, _, dpi = _get_layout_metrics_pt(ax)
    return (width_pt, height_pt, dpi)


def _normalize_coord_name(name: Any) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def _get_axes_scale_and_inversion(ax: Any) -> tuple[Any, Any, bool, bool]:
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
    scale_spec: Any = None,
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
    scale_spec: Any = None,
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
        return ref_val + val * (span / span_pt)
    if key == "offset pixels":
        return ref_val + (val * 72.0 / dpi) * (span / span_pt)
    if key == "axes points":
        return lo + val * (span / span_pt)
    if key == "figure points":
        ax_frac = (val - box_origin_pt) / span_pt
        return _frac_to_data_coord(
            ax_frac, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
    if key == "axes pixels":
        return lo + (val * 72.0 / dpi) * (span / span_pt)
    if key == "figure pixels":
        ax_frac = (val * 72.0 / dpi - box_origin_pt) / span_pt
        return _frac_to_data_coord(
            ax_frac, lo, hi, scale_spec=scale_spec, inverted=inverted
        )
    raise ValueError(f"Unsupported coordinate system: {coord!r}")


def _coord_spec_for_axis(ax: Any, spec: Any, axis: str) -> tuple[str, Any]:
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
    scale_spec: Any = None,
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
    ax: Any,
    pt: Sequence[float],
    coords: Any = "data",
    *,
    ref_xy: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Resolve an annotation point ``pt`` into axes data coordinates ``(x, y)``.

    Parameters
    ----------
    ax
        Plotato ``Axes`` instance (or compatible object with ``get_xlim`` / ``get_ylim``).
    pt
        2-element sequence ``(x, y)`` in the coordinate system specified by ``coords``.
    coords
        Coordinate system string, Plotato Transform proxy (``ax.transData``,
        ``ax.transAxes``, ``fig.transFigure``, ``ax.get_xaxis_transform()``,
        ``ax.get_yaxis_transform()``, or any transform with ``.transform()``),
        or a 2-tuple ``(xcoords, ycoords)``.
    ref_xy
        Reference point ``(x, y)`` in data coordinates used by ``"offset points"`` and
        ``"offset pixels"``. Defaults to ``(0.0, 0.0)`` when omitted.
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


def _coerce_color_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s if s else None
    if isinstance(value, Sequence) and len(value) in (3, 4):
        with contextlib.suppress(TypeError, ValueError):
            rgba = (
                float(value[0]),
                float(value[1]),
                float(value[2]),
                float(value[3]) if len(value) == 4 else 1.0,
            )
            return rgba_to_hex(rgba, include_alpha=len(value) == 4)
    return str(value)


def _coerce_fontsize_pt(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        tok = value.strip().lower()
        if tok in _NAMED_FONTSIZES_PT:
            return _NAMED_FONTSIZES_PT[tok]
        if tok.endswith("pt"):
            return float(tok[:-2].strip())
    return float(value)


def _parse_style_spec(spec: Any, default_name: str) -> tuple[str, dict[str, float]]:
    """Parse Matplotlib style strings like ``'arc3,rad=0.25'`` or ``'->,head_length=8'``."""
    if spec is None:
        return default_name, {}
    raw = str(spec).strip()
    if not raw:
        return default_name, {}
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return default_name, {}
    name = parts[0].strip().lower()
    params: dict[str, float] = {}
    for item in parts[1:]:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k_norm = k.strip().lower()
        try:
            params[k_norm] = float(v.strip())
        except ValueError:
            continue
    return name, params


_BBOX_VISUAL_KEYS = (
    "bbox_facecolor",
    "bbox_edgecolor",
    "bbox_pad",
    "bbox_radius_pt",
    "bbox_linewidth",
)


def _has_visual_bbox(norm_bbox: Mapping[str, Any]) -> bool:
    return any(norm_bbox.get(k) is not None for k in _BBOX_VISUAL_KEYS)


def _normalize_bbox_kw(
    bbox_kw: Mapping[str, Any] | None, *, fontsize: float | None = None
) -> dict[str, Any]:
    """Normalize either Plotato ``add_annotation`` style kwargs or Matplotlib ``bbox`` dicts."""
    if not bbox_kw:
        return {}
    out: dict[str, Any] = {}

    for direct_key in (
        "rotation_deg",
        "italic",
        "border_color",
        "border_width",
        "bbox_facecolor",
        "bbox_edgecolor",
        "bbox_pad",
        "bbox_radius_pt",
        "bbox_linewidth",
    ):
        if direct_key in bbox_kw and bbox_kw[direct_key] is not None:
            val = bbox_kw[direct_key]
            if direct_key == "italic":
                if bool(val):
                    out[direct_key] = True
            elif direct_key in (
                "rotation_deg",
                "border_width",
                "bbox_pad",
                "bbox_radius_pt",
                "bbox_linewidth",
            ):
                out[direct_key] = float(val)
            else:
                out[direct_key] = _coerce_color_str(val)

    if "bbox_facecolor" not in out:
        fc = bbox_kw.get("facecolor", bbox_kw.get("fc"))
        if fc is not None:
            out["bbox_facecolor"] = _coerce_color_str(fc)
    if "bbox_edgecolor" not in out:
        ec = bbox_kw.get("edgecolor", bbox_kw.get("ec"))
        if ec is not None:
            out["bbox_edgecolor"] = _coerce_color_str(ec)

    bs_name: str | None = None
    bs_params: dict[str, float] = {}
    if bbox_kw.get("boxstyle") is not None:
        bs_name, bs_params = _parse_style_spec(bbox_kw.get("boxstyle"), "square")

    eff_fs = (
        float(fontsize) if (fontsize is not None and float(fontsize) > 0.0) else 9.0
    )
    if "bbox_pad" not in out:
        if bbox_kw.get("pad") is not None:
            out["bbox_pad"] = float(bbox_kw["pad"])
        elif "pad" in bs_params:
            out["bbox_pad"] = max(0.0, float(bs_params["pad"]) * eff_fs)

    if "bbox_radius_pt" not in out:
        if bbox_kw.get("radius") is not None:
            out["bbox_radius_pt"] = max(0.0, float(bbox_kw["radius"]))
        elif bs_name is not None:
            if bs_name in ("square", "sawtooth", "none", ""):
                out["bbox_radius_pt"] = 0.0
            elif bs_name in ("round", "round4", "roundtooth", "circle"):
                if "rounding_size" in bs_params:
                    out["bbox_radius_pt"] = max(
                        0.0, float(bs_params["rounding_size"]) * eff_fs
                    )
                else:
                    out["bbox_radius_pt"] = 0.25 * eff_fs

    if "bbox_linewidth" not in out:
        raw_lw = bbox_kw.get("linewidth", bbox_kw.get("lw"))
        if raw_lw is not None:
            out["bbox_linewidth"] = float(raw_lw)

    alpha = bbox_kw.get("alpha")
    if alpha is not None and out.get("bbox_facecolor") is not None:
        with contextlib.suppress(TypeError, ValueError):
            r, g, b, _ = parse_color_rgba(out["bbox_facecolor"])
            out["bbox_facecolor"] = rgba_to_hex(
                (r, g, b, max(0.0, min(1.0, float(alpha)))), include_alpha=True
            )

    return out


def _polyline_arclengths(pts: np.ndarray) -> np.ndarray:
    if pts.shape[0] <= 1:
        return np.zeros(pts.shape[0], dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate(([0.0], np.cumsum(seg)))


def _trim_polyline(pts: np.ndarray, trim_start: float, trim_end: float) -> np.ndarray:
    """Trim ``trim_start`` from the start and ``trim_end`` from the end by arc length."""
    if pts.shape[0] < 2:
        return pts.copy()
    cum = _polyline_arclengths(pts)
    total = float(cum[-1])
    if total <= 1e-9:
        return pts.copy()

    s0 = max(0.0, min(trim_start, total))
    s1 = max(s0, min(total, total - max(0.0, trim_end)))
    if s1 - s0 <= 1e-9:
        mid = 0.5 * (s0 + s1)
        mx = float(np.interp(mid, cum, pts[:, 0]))
        my = float(np.interp(mid, cum, pts[:, 1]))
        return np.array([[mx, my], [mx, my]], dtype=np.float64)

    p_start = np.array(
        [float(np.interp(s0, cum, pts[:, 0])), float(np.interp(s0, cum, pts[:, 1]))],
        dtype=np.float64,
    )
    p_end = np.array(
        [float(np.interp(s1, cum, pts[:, 0])), float(np.interp(s1, cum, pts[:, 1]))],
        dtype=np.float64,
    )
    interior_mask = (cum > s0 + 1e-9) & (cum < s1 - 1e-9)
    if np.any(interior_mask):
        return np.vstack([p_start, pts[interior_mask], p_end])
    return np.vstack([p_start, p_end])


def _sample_quadratic_bezier(
    p0: np.ndarray, ctrl: np.ndarray, p2: np.ndarray, t: np.ndarray
) -> np.ndarray:
    omt = 1.0 - t
    x = (omt**2) * p0[0] + 2.0 * omt * t * ctrl[0] + (t**2) * p2[0]
    y = (omt**2) * p0[1] + 2.0 * omt * t * ctrl[1] + (t**2) * p2[1]
    return np.column_stack((x, y))


def _bezier_tangent(
    p0: np.ndarray, ctrl: np.ndarray, p2: np.ndarray, t: float
) -> np.ndarray:
    return 2.0 * (1.0 - t) * (ctrl - p0) + 2.0 * t * (p2 - ctrl)


def _normalize_vec(vec: np.ndarray) -> np.ndarray | None:
    norm = float(math.hypot(float(vec[0]), float(vec[1])))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return np.array([float(vec[0]) / norm, float(vec[1]) / norm], dtype=np.float64)


def _build_bar_polyline(
    p0: np.ndarray, p1: np.ndarray, params: Mapping[str, float]
) -> np.ndarray:
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    dist = math.hypot(dx, dy)
    if dist <= 1e-9:
        return np.vstack([p0, p1])

    fraction = float(params.get("fraction", 0.3))
    arm_a = params.get("arma")
    arm_b = params.get("armb")
    angle = params.get("angle")

    if angle is not None:
        theta = math.radians(float(angle))
        perp = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
        len_a = float(arm_a) if arm_a is not None else fraction * dist
        len_b = float(arm_b) if arm_b is not None else len_a
        c1 = p0 + perp * len_a
        c2 = p1 + perp * len_b
        return np.vstack([p0, c1, c2, p1])

    ux, uy = -dy / dist, dx / dist
    len_a = float(arm_a) if arm_a is not None else fraction * dist
    len_b = float(arm_b) if arm_b is not None else len_a
    c1 = np.array([p0[0] + ux * len_a, p0[1] + uy * len_a], dtype=np.float64)
    c2 = np.array([p1[0] + ux * len_b, p1[1] + uy * len_b], dtype=np.float64)
    return np.vstack([p0, c1, c2, p1])


def _make_arrowhead_triangle(
    tip: np.ndarray, unit_dir: np.ndarray, head_length: float, head_width: float
) -> np.ndarray:
    perp = np.array([-unit_dir[1], unit_dir[0]], dtype=np.float64)
    base = tip - unit_dir * head_length
    half_w = 0.5 * head_width
    left = base + perp * half_w
    right = base - perp * half_w
    return np.vstack([tip, left, right])


def _default_text_align(dx_pt: float) -> str:
    if dx_pt > 2.0:
        return "right"
    if dx_pt < -2.0:
        return "left"
    return "center"


def _is_bold_font_weight(weight: Any) -> bool:
    if weight is None:
        return False
    s = str(weight).strip().lower()
    if s in ("bold", "semibold", "demibold", "heavy", "black", "ultrabold"):
        return True
    try:
        return float(s) >= 600.0
    except ValueError:
        return False


def _estimate_rust_text_size_pt(
    text_str: str,
    fs_pt: float,
    *,
    bold: bool = False,
    italic: bool = False,
    linespacing: float | None = None,
    font_family: str = "",
    text_mode: str = "mathtext",
) -> tuple[float, float]:
    """Match `crates/plotato-style/src/lib.rs` `measure_text_size_for_mode_styled`."""
    try:
        from ._plotato import measure_text_size_pt

        ls_arg = (
            float(linespacing)
            if (linespacing is not None and float(linespacing) > 0.0)
            else None
        )
        w, h = measure_text_size_pt(
            text_str,
            float(fs_pt),
            bool(bold),
            ls_arg,
            str(font_family),
            bool(italic),
            str(text_mode or "mathtext"),
        )
        return (float(w), float(h))
    except Exception:
        pass
    lines = text_str.splitlines()
    if not lines:
        return (0.0, fs_pt)
    bold_factor = 1.06 if bold else 1.0
    ls = (
        float(linespacing)
        if (linespacing is not None and float(linespacing) > 0.0)
        else 1.22
    )
    narrow = frozenset("ilI!|.,:;' ")
    med_narrow = frozenset("fjrt()[]-")
    wide = frozenset("mwMW")
    max_line_w = 0.0
    for line in lines:
        w = 0.0
        for ch in line:
            if unicodedata.combining(ch) != 0:
                continue
            if ch in narrow:
                adv = 0.28
            elif ch in med_narrow:
                adv = 0.36
            elif ch in wide:
                adv = 0.84
            elif "A" <= ch <= "Z":
                adv = 0.68
            elif "0" <= ch <= "9":
                adv = 0.56
            elif ch in "°¹²³":
                adv = 0.38
            else:
                adv = 0.55
            w += adv * fs_pt * bold_factor
        if w > max_line_w:
            max_line_w = w
    height = max(1, len(lines)) * fs_pt * ls
    return (max_line_w, height)


def _active_font_family_for_axes(
    ax: Any, spec_doc: Mapping[str, Any] | None = None
) -> str:
    """Resolve the active font family stack for `ax` (`theme_override.font_family` -> rc -> base theme)."""
    doc = spec_doc
    if doc is None:
        with contextlib.suppress(Exception):
            h = ax._handle
            raw_json = (
                h.spec_meta_json() if hasattr(h, "spec_meta_json") else h.to_json()
            )
            doc = json.loads(raw_json)
    if isinstance(doc, Mapping):
        t_ov = doc.get("theme_override")
        if isinstance(t_ov, Mapping):
            ff = t_ov.get("font_family")
            if isinstance(ff, str) and ff.strip():
                return ff.strip()
    with contextlib.suppress(Exception):
        from .rc import rc

        ov = rc.to_theme_override()
        ff = ov.get("font_family")
        if isinstance(ff, str) and ff.strip():
            return ff.strip()
    if isinstance(doc, Mapping):
        theme = doc.get("theme")
        if isinstance(theme, Mapping):
            fams = theme.get("font_families")
            if isinstance(fams, list) and fams:
                parts = [str(f).strip() for f in fams if str(f).strip()]
                if parts:
                    return ", ".join(parts)
    return ""


def _active_text_mode_for_axes(
    ax: Any, spec_doc: Mapping[str, Any] | None = None
) -> str:
    """Resolve the active `text_mode` (`"mathtext"`, `"typst"`, or `"plain"`) for `ax`."""
    if isinstance(spec_doc, Mapping):
        tm = spec_doc.get("text_mode")
        if isinstance(tm, str) and tm.strip():
            return tm.strip().lower()
    with contextlib.suppress(Exception):
        tm = ax._handle.get_text_mode()
        if isinstance(tm, str) and tm.strip():
            return tm.strip().lower()
    return "mathtext"


def _clip_polyline_start_to_text_bbox(
    pts_pt: np.ndarray,
    text_str: str,
    *,
    fs_pt: float,
    ha: str,
    va: str,
    sy_sign: float,
    sx_sign: float = 1.0,
    bold: bool = False,
    italic: bool = False,
    rotation_deg: float = 0.0,
    linespacing: float | None = None,
    pad_pt: float = 2.5,
    font_family: str = "",
    text_mode: str = "mathtext",
) -> float:
    """Return arc-length to trim from the start of `pts_pt` so the shaft starts outside the text box."""
    if pts_pt.shape[0] < 2:
        return 0.0
    text_w, text_h = _estimate_rust_text_size_pt(
        text_str,
        fs_pt,
        bold=bold,
        italic=italic,
        linespacing=linespacing,
        font_family=font_family,
        text_mode=text_mode,
    )
    if text_w <= 0.0:
        return 0.0

    p0 = pts_pt[0]
    ha_k = ha.strip().lower()
    if ha_k in ("center", "c"):
        min_x = -0.5 * text_w - pad_pt
        max_x = 0.5 * text_w + pad_pt
    elif ha_k in ("right", "r"):
        min_x = -text_w - pad_pt
        max_x = pad_pt
    else:  # left
        min_x = -pad_pt
        max_x = text_w + pad_pt

    # Match Rust `valign_center_y_with_linespacing(0.0, va, fs_pt, n_lines, ls)` in screen Y-down
    n_lines = max(1, len(text_str.split("\n")))
    ls = (
        float(linespacing)
        if (linespacing is not None and float(linespacing) > 0.0)
        else 1.22
    )
    line_height = float(fs_pt) * ls
    total_h = float(n_lines) * line_height
    va_k = va.strip().lower()
    if va_k in ("center", "c", "center_baseline"):
        cy_off = 0.0
    elif va_k in ("top", "t"):
        cy_off = 0.5 * total_h
    elif va_k == "baseline":
        cy_off = -0.34 * float(fs_pt) - 0.5 * float(max(0, n_lines - 1)) * line_height
    else:  # bottom
        cy_off = -0.5 * total_h
    min_y = cy_off - 0.5 * text_h - pad_pt
    max_y = cy_off + 0.5 * text_h + pad_pt

    x_dir = 1.0 if sx_sign >= 0.0 else -1.0
    y_down_dir = -1.0 if sy_sign >= 0.0 else 1.0
    rot = float(rotation_deg) if math.isfinite(float(rotation_deg)) else 0.0
    use_rot = abs(rot) > 1e-6
    if use_rot:
        rad_r = math.radians(rot)
        sin_r = math.sin(rad_r)
        cos_r = math.cos(rad_r)
    else:
        sin_r = 0.0
        cos_r = 1.0

    def _inside(pt: np.ndarray) -> bool:
        dx_scr = (float(pt[0]) - float(p0[0])) * x_dir
        dy_scr = (float(pt[1]) - float(p0[1])) * y_down_dir
        if use_rot:
            lx = dx_scr * cos_r + dy_scr * sin_r
            ly = -dx_scr * sin_r + dy_scr * cos_r
        else:
            lx = dx_scr
            ly = dy_scr
        return min_x <= lx <= max_x and min_y <= ly <= max_y

    if not _inside(pts_pt[0]):
        return 0.0

    cum = _polyline_arclengths(pts_pt)
    total = float(cum[-1])
    if total <= 1e-9:
        return 0.0

    for i in range(pts_pt.shape[0] - 1):
        a = pts_pt[i]
        b = pts_pt[i + 1]
        if not _inside(b):
            # Binary search exact exit parameter along segment [a, b]
            lo_t = 0.0
            hi_t = 1.0
            for _ in range(18):
                mid_t = 0.5 * (lo_t + hi_t)
                probe = a + mid_t * (b - a)
                if _inside(probe):
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            seg_len = float(cum[i + 1] - cum[i])
            return min(total * 0.85, float(cum[i]) + hi_t * seg_len)

    return total * 0.85


def _compute_custom_arrow_geometry(
    *,
    tx_start: float,
    ty_start: float,
    tx_end: float,
    ty_end: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    width_pt: float,
    height_pt: float,
    conn_name: str,
    conn_params: Mapping[str, float],
    rad: float,
    head_at_start: bool,
    head_at_end: bool,
    hl: float,
    hw: float,
    shrink_a: float,
    shrink_b: float,
    shrink_frac: float,
    text_str: str | None,
    eff_fs: float | None,
    ha: str | None,
    va: str | None,
    font_weight: str | None,
    linespacing: float | None,
    norm_bbox: Mapping[str, Any],
    font_family: str = "",
    text_mode: str = "mathtext",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str, str]:
    """Compute custom styled-arrow shaft and arrowhead coordinates in data space for a live layout."""
    sx = width_pt / (x1 - x0)
    sy = height_pt / (y1 - y0)

    def _to_pt(xd: float, yd: float) -> np.ndarray:
        return np.array([(xd - x0) * sx, (yd - y0) * sy], dtype=np.float64)

    def _to_data_pts(pts_pt: np.ndarray) -> np.ndarray:
        return np.column_stack((x0 + pts_pt[:, 0] / sx, y0 + pts_pt[:, 1] / sy))

    p_start = _to_pt(tx_start, ty_start)
    p_end = _to_pt(tx_end, ty_end)
    dx_pt = float(p_end[0] - p_start[0])
    dy_pt = float(p_end[1] - p_start[1])
    chord = math.hypot(dx_pt, dy_pt)

    eff_custom_align = ha if ha is not None else _default_text_align(dx_pt)
    eff_custom_va = va if va is not None else "bottom"
    eff_custom_fs = eff_fs if eff_fs is not None else 9.0
    eff_custom_bold = _is_bold_font_weight(font_weight)
    eff_custom_italic = bool(norm_bbox.get("italic", False))
    eff_custom_rot_deg = float(norm_bbox.get("rotation_deg", 0.0) or 0.0)
    if _has_visual_bbox(norm_bbox):
        bbox_lw = float(norm_bbox.get("bbox_linewidth") or 0.0)
        eff_custom_pad = float(norm_bbox.get("bbox_pad", 3.0)) + max(
            1.5, 0.5 * bbox_lw + 1.0
        )
    else:
        eff_custom_pad = 2.5

    shaft_data: np.ndarray | None = None
    end_head_data: np.ndarray | None = None
    start_head_data: np.ndarray | None = None

    if chord > 1e-6:
        if conn_name == "bar":
            raw_poly = _build_bar_polyline(p_start, p_end, conn_params)
            total_len = float(_polyline_arclengths(raw_poly)[-1])
            text_clip_a = (
                _clip_polyline_start_to_text_bbox(
                    raw_poly,
                    text_str,
                    fs_pt=eff_custom_fs,
                    ha=eff_custom_align,
                    va=eff_custom_va,
                    sy_sign=sy,
                    sx_sign=sx,
                    bold=eff_custom_bold,
                    italic=eff_custom_italic,
                    rotation_deg=eff_custom_rot_deg,
                    linespacing=linespacing,
                    pad_pt=eff_custom_pad,
                    font_family=font_family,
                    text_mode=text_mode,
                )
                if text_str is not None
                else 0.0
            )
            s_a = max(shrink_a + shrink_frac * total_len, text_clip_a)
            s_b = shrink_b + shrink_frac * total_len
            trimmed = _trim_polyline(raw_poly, s_a, s_b)
            trimmed_len = float(_polyline_arclengths(trimmed)[-1])

            max_hl = trimmed_len * (0.45 if (head_at_start and head_at_end) else 0.7)
            eff_hl = (
                max(2.0, min(hl, max_hl)) if trimmed_len > 2.0 else trimmed_len * 0.5
            )
            eff_hw = max(1.5, hw)

            tip_end = trimmed[-1]
            tip_start = trimmed[0]
            dir_end = _normalize_vec(trimmed[-1] - trimmed[-2])
            dir_start = _normalize_vec(trimmed[0] - trimmed[1])

            shaft_trim_a = eff_hl * 0.85 if head_at_start else 0.0
            shaft_trim_b = eff_hl * 0.85 if head_at_end else 0.0
            shaft_pt = _trim_polyline(trimmed, shaft_trim_a, shaft_trim_b)
        else:
            # Quadratic Bezier ("arc3", straight or curved)
            mid = 0.5 * (p_start + p_end)
            ctrl = np.array(
                [mid[0] + rad * dy_pt, mid[1] - rad * dx_pt], dtype=np.float64
            )
            t_dense = np.linspace(0.0, 1.0, 129)
            dense_pts = _sample_quadratic_bezier(p_start, ctrl, p_end, t_dense)
            cum = _polyline_arclengths(dense_pts)
            total_len = float(cum[-1])

            text_clip_a = (
                _clip_polyline_start_to_text_bbox(
                    dense_pts,
                    text_str,
                    fs_pt=eff_custom_fs,
                    ha=eff_custom_align,
                    va=eff_custom_va,
                    sy_sign=sy,
                    sx_sign=sx,
                    bold=eff_custom_bold,
                    italic=eff_custom_italic,
                    rotation_deg=eff_custom_rot_deg,
                    linespacing=linespacing,
                    pad_pt=eff_custom_pad,
                    font_family=font_family,
                    text_mode=text_mode,
                )
                if text_str is not None
                else 0.0
            )
            s_a = min(
                max(shrink_a + shrink_frac * total_len, text_clip_a),
                total_len * 0.85,
            )
            s_b = min(shrink_b + shrink_frac * total_len, total_len * 0.45)
            s_start = max(0.0, s_a)
            s_end = max(s_start, total_len - s_b)
            trimmed_len = s_end - s_start

            t_start = float(np.interp(s_start, cum, t_dense))
            t_end = float(np.interp(s_end, cum, t_dense))

            max_hl = trimmed_len * (0.45 if (head_at_start and head_at_end) else 0.7)
            eff_hl = (
                max(2.0, min(hl, max_hl)) if trimmed_len > 2.0 else trimmed_len * 0.5
            )
            eff_hw = max(1.5, hw)

            tip_start = _sample_quadratic_bezier(
                p_start, ctrl, p_end, np.array([t_start])
            )[0]
            tip_end = _sample_quadratic_bezier(p_start, ctrl, p_end, np.array([t_end]))[
                0
            ]
            dir_end = _normalize_vec(_bezier_tangent(p_start, ctrl, p_end, t_end))
            dir_start = _normalize_vec(-_bezier_tangent(p_start, ctrl, p_end, t_start))

            s_shaft_start = s_start + (eff_hl * 0.85 if head_at_start else 0.0)
            s_shaft_end = s_end - (eff_hl * 0.85 if head_at_end else 0.0)
            if s_shaft_end > s_shaft_start + 1e-6:
                ts0 = float(np.interp(s_shaft_start, cum, t_dense))
                ts1 = float(np.interp(s_shaft_end, cum, t_dense))
                t_samples = np.linspace(ts0, ts1, _BEZIER_SAMPLES)
                shaft_pt = _sample_quadratic_bezier(p_start, ctrl, p_end, t_samples)
            else:
                shaft_pt = np.empty((0, 2), dtype=np.float64)

        if shaft_pt.shape[0] >= 2:
            shaft_data = _to_data_pts(shaft_pt)
        if head_at_end and dir_end is not None and eff_hl > 1e-6:
            tri_pt = _make_arrowhead_triangle(tip_end, dir_end, eff_hl, eff_hw)
            end_head_data = _to_data_pts(tri_pt)
        if head_at_start and dir_start is not None and eff_hl > 1e-6:
            tri_pt = _make_arrowhead_triangle(tip_start, dir_start, eff_hl, eff_hw)
            start_head_data = _to_data_pts(tri_pt)

    return (shaft_data, end_head_data, start_head_data, eff_custom_align, eff_custom_va)


def _find_axes_spec_entry(
    spec_doc: dict[str, Any], axes_id: int
) -> dict[str, Any] | None:
    def _search(entry: Any) -> dict[str, Any] | None:
        if not isinstance(entry, dict):
            return None
        if int(entry.get("id", -1)) == axes_id:
            return entry
        for k in ("twin_x", "twin_y"):
            found = _search(entry.get(k))
            if found is not None:
                return found
        for k in ("extra_twins", "secondary_axes"):
            for child in entry.get(k) or ():
                found = _search(child)
                if found is not None:
                    return found
        for k in ("panels", "insets"):
            for wrapper in entry.get(k) or ():
                if isinstance(wrapper, dict):
                    found = _search(wrapper.get("axes"))
                    if found is not None:
                        return found
        return None

    for ax_item in spec_doc.get("axes") or ():
        found = _search(ax_item)
        if found is not None:
            return found
    return None


def _register_custom_arrow_record(ax: Any, record: dict[str, Any]) -> None:
    """Attach a live custom styled-arrow record on ``ax`` and register ``ax`` on its figure."""
    if not hasattr(ax, "_custom_arrows"):
        ax._custom_arrows = []
    ax._custom_arrows.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_custom_arrow_axes", None)
        if tracked is None:
            tracked = []
            fig._custom_arrow_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _collect_custom_arrow_axes(fig: Any) -> list[Any]:
    """Return all live Axes (main, panels, twins, insets) attached to ``fig`` with custom arrows."""
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return []
    live: list[Any] = []
    seen: set[int] = set()

    def _visit(ax_obj: Any) -> None:
        if ax_obj is None or id(ax_obj) in seen:
            return
        if getattr(ax_obj, "_handle", None) is not fig_handle:
            return
        seen.add(id(ax_obj))
        live.append(ax_obj)
        pdict = getattr(ax_obj, "_panel_dict", None)
        if isinstance(pdict, dict):
            for plist in pdict.values():
                for pax in plist:
                    _visit(pax)
        for child_attr in (
            "_insets",
            "_panels",
            "_twins",
            "_twin_axes",
            "_extra_twins",
        ):
            children = getattr(ax_obj, child_attr, None)
            if isinstance(children, (list, tuple)):
                for ch in children:
                    _visit(ch)

    for a in getattr(fig, "_axes", ()) or ():
        _visit(a)
    tracked = getattr(fig, "_custom_arrow_axes", None)
    if isinstance(tracked, list):
        kept: list[Any] = []
        for a in tracked:
            if (
                getattr(a, "_handle", None) is fig_handle
                and getattr(a, "_figure", None) is fig
                and getattr(a, "_custom_arrows", None)
            ):
                kept.append(a)
                _visit(a)
        fig._custom_arrow_axes = kept
    return [a for a in live if getattr(a, "_custom_arrows", None)]


def _register_blended_annotation_record(ax: Any, record: dict[str, Any]) -> None:
    """Attach a live blended-transform annotation record on ``ax`` for post-layout sync."""
    if not hasattr(ax, "_blended_annotations"):
        ax._blended_annotations = []
    ax._blended_annotations.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_blended_annotation_axes", None)
        if tracked is None:
            tracked = []
            fig._blended_annotation_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _collect_blended_annotation_axes(fig: Any) -> list[Any]:
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return []
    live: list[Any] = []
    seen: set[int] = set()

    def _visit(ax_obj: Any) -> None:
        if ax_obj is None or id(ax_obj) in seen:
            return
        if getattr(ax_obj, "_handle", None) is not fig_handle:
            return
        seen.add(id(ax_obj))
        live.append(ax_obj)
        pdict = getattr(ax_obj, "_panel_dict", None)
        if isinstance(pdict, dict):
            for plist in pdict.values():
                for pax in plist:
                    _visit(pax)
        for child_attr in (
            "_insets",
            "_panels",
            "_twins",
            "_twin_axes",
            "_extra_twins",
        ):
            children = getattr(ax_obj, child_attr, None)
            if isinstance(children, (list, tuple)):
                for ch in children:
                    _visit(ch)

    for a in getattr(fig, "_axes", ()) or ():
        _visit(a)
    tracked = getattr(fig, "_blended_annotation_axes", None)
    if isinstance(tracked, list):
        kept: list[Any] = []
        for a in tracked:
            if (
                getattr(a, "_handle", None) is fig_handle
                and getattr(a, "_figure", None) is fig
                and getattr(a, "_blended_annotations", None)
            ):
                kept.append(a)
                _visit(a)
        fig._blended_annotation_axes = kept
    return [a for a in live if getattr(a, "_blended_annotations", None)]


def sync_blended_annotations_in_spec(fig: Any, spec_doc: dict[str, Any]) -> bool:
    """Recompute blended-transform (``get_xaxis_transform``/``get_yaxis_transform``) annotations against final limits/scales."""
    tracked_axes = _collect_blended_annotation_axes(fig)
    if not tracked_axes:
        return False
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    try:
        layout = json.loads(fig_handle.layout_json())
    except Exception:
        return False

    from ._axes_helpers import _find_axes_layout_and_bounds
    from .patches import _extract_cartesian_transform_state

    dirty = False
    for ax in tracked_axes:
        records = getattr(ax, "_blended_annotations", None)
        if not records:
            continue
        ax_id = int(ax._id)
        ax_spec = _find_axes_spec_entry(spec_doc, ax_id)
        if ax_spec is None:
            continue
        anns = ax_spec.get("annotations")
        if not isinstance(anns, list):
            continue

        state = _extract_cartesian_transform_state(spec_doc, layout, ax_id)
        if state is not None:
            x0, x1 = state["x0"], state["x1"]
            y0, y1 = state["y0"], state["y1"]
            xscale, yscale = state["xscale"], state["yscale"]
            inv_x, inv_y = state["invert_x"], state["invert_y"]
            cur_key: Any = state["layout_key"]
        else:
            found = _find_axes_layout_and_bounds(layout, ax_id)
            if found is None:
                continue
            _, xb, yb = found
            x0, x1 = float(xb[0]), float(xb[1])
            y0, y1 = float(yb[0]), float(yb[1])
            xscale, yscale = "Linear", "Linear"
            inv_x = bool(getattr(ax, "_invert_x", False))
            inv_y = bool(getattr(ax, "_invert_y", False))
            cur_key = (
                round(x0, 9),
                round(x1, 9),
                round(y0, 9),
                round(y1, 9),
                inv_x,
                inv_y,
            )

        for rec in records:
            if rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("layout_key") == cur_key:
                continue
            ann_idx = rec.get("ann_idx")
            if not (isinstance(ann_idx, int) and 0 <= ann_idx < len(anns)):
                continue
            ann = anns[ann_idx]
            if not isinstance(ann, dict):
                continue
            kind = rec.get("kind")
            if kind == "xaxis":
                new_y = _frac_to_data_coord(
                    float(rec["raw_y"]),
                    y1 if inv_y else y0,
                    y0 if inv_y else y1,
                    scale_spec=yscale,
                    inverted=inv_y,
                )
                if math.isfinite(new_y):
                    ann["y"] = float(new_y)
                    dirty = True
            elif kind == "yaxis":
                new_x = _frac_to_data_coord(
                    float(rec["raw_x"]),
                    x1 if inv_x else x0,
                    x0 if inv_x else x1,
                    scale_spec=xscale,
                    inverted=inv_x,
                )
                if math.isfinite(new_x):
                    ann["x"] = float(new_x)
                    dirty = True
            rec["layout_key"] = cur_key

    return dirty


def sync_custom_arrows_in_spec(fig: Any, spec_doc: dict[str, Any]) -> bool:
    """Recompute custom styled-arrow shaft/head geometry in `spec_doc` when layout size or limits change."""
    tracked_axes = _collect_custom_arrow_axes(fig)
    if not tracked_axes:
        return False

    try:
        layout = json.loads(fig._handle.layout_json())
    except Exception:
        return False

    dirty = False
    for ax in tracked_axes:
        records = getattr(ax, "_custom_arrows", None)
        if not records:
            continue
        ax_lay = _find_axes_layout(layout, int(ax._id))
        if ax_lay is None or not isinstance(ax_lay.get("plot_box"), Mapping):
            continue
        pb = ax_lay["plot_box"]
        width_pt = float(pb.get("width", 0.0))
        height_pt = float(pb.get("height", 0.0))
        if not (
            math.isfinite(width_pt)
            and width_pt > 0.0
            and math.isfinite(height_pt)
            and height_pt > 0.0
        ):
            continue
        (x0, x1), (y0, y1) = _get_axes_bounds(ax)
        active_ff = _active_font_family_for_axes(ax, spec_doc)
        active_tm = _active_text_mode_for_axes(ax, spec_doc)
        cur_key = (
            round(width_pt, 4),
            round(height_pt, 4),
            round(x0, 9),
            round(x1, 9),
            round(y0, 9),
            round(y1, 9),
            active_ff,
            active_tm,
        )
        ax_spec = _find_axes_spec_entry(spec_doc, int(ax._id))
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")

        for rec in records:
            if rec.get("layout_key") == cur_key:
                continue
            sync_geom_args = dict(rec["geom_args"])
            sync_geom_args["font_family"] = active_ff
            sync_geom_args["text_mode"] = active_tm
            shaft_data, end_head_data, start_head_data, _, _ = (
                _compute_custom_arrow_geometry(
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    **sync_geom_args,
                )
            )
            s_idx = rec.get("series_idx")
            if (
                s_idx is not None
                and isinstance(series_list, list)
                and 0 <= s_idx < len(series_list)
                and isinstance(series_list[s_idx], dict)
                and isinstance(series_list[s_idx].get("Line"), dict)
            ):
                line_body = series_list[s_idx]["Line"]
                if shaft_data is not None and shaft_data.shape[0] >= 2:
                    line_body["x"] = [float(v) for v in shaft_data[:, 0]]
                    line_body["y"] = [float(v) for v in shaft_data[:, 1]]
                else:
                    line_body["x"] = []
                    line_body["y"] = []
                dirty = True

            for p_key, head_pts in (
                ("end_patch_idx", end_head_data),
                ("start_patch_idx", start_head_data),
            ):
                p_idx = rec.get(p_key)
                if (
                    p_idx is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_idx < len(patches_list)
                    and isinstance(patches_list[p_idx], dict)
                    and isinstance(patches_list[p_idx].get("Polygon"), dict)
                ):
                    poly_body = patches_list[p_idx]["Polygon"]
                    if head_pts is not None and head_pts.shape[0] >= 3:
                        poly_body["points"] = [
                            [float(pt[0]), float(pt[1])] for pt in head_pts
                        ]
                    else:
                        poly_body["points"] = []
                    dirty = True

            rec["layout_key"] = cur_key

    return dirty


def sync_custom_arrows_in_handle(fig: Any, spec_meta_doc: dict[str, Any]) -> bool:
    """Recompute custom styled-arrow shaft/head geometry directly in Rust without JSON round-trips."""
    tracked_axes = _collect_custom_arrow_axes(fig)
    if not tracked_axes:
        return False

    try:
        layout = json.loads(fig._handle.layout_json())
    except Exception:
        return False

    dirty = False
    for ax in tracked_axes:
        records = getattr(ax, "_custom_arrows", None)
        if not records:
            continue
        ax_id = int(ax._id)
        ax_lay = _find_axes_layout(layout, ax_id)
        if ax_lay is None or not isinstance(ax_lay.get("plot_box"), Mapping):
            continue
        pb = ax_lay["plot_box"]
        width_pt = float(pb.get("width", 0.0))
        height_pt = float(pb.get("height", 0.0))
        if not (
            math.isfinite(width_pt)
            and width_pt > 0.0
            and math.isfinite(height_pt)
            and height_pt > 0.0
        ):
            continue
        (x0, x1), (y0, y1) = _get_axes_bounds(ax)
        active_ff = _active_font_family_for_axes(ax, spec_meta_doc)
        active_tm = _active_text_mode_for_axes(ax, spec_meta_doc)
        cur_key = (
            round(width_pt, 4),
            round(height_pt, 4),
            round(x0, 9),
            round(x1, 9),
            round(y0, 9),
            round(y1, 9),
            active_ff,
            active_tm,
        )
        ax_spec = _find_axes_spec_entry(spec_meta_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")

        for rec in records:
            if rec.get("layout_key") == cur_key:
                continue
            sync_geom_args = dict(rec["geom_args"])
            sync_geom_args["font_family"] = active_ff
            sync_geom_args["text_mode"] = active_tm
            shaft_data, end_head_data, start_head_data, _, _ = (
                _compute_custom_arrow_geometry(
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    **sync_geom_args,
                )
            )
            s_idx = rec.get("series_idx")
            if (
                s_idx is not None
                and isinstance(series_list, list)
                and 0 <= s_idx < len(series_list)
                and isinstance(series_list[s_idx], dict)
                and isinstance(series_list[s_idx].get("Line"), dict)
            ):
                if (
                    shaft_data is not None
                    and shaft_data.shape[0] >= 2
                    and bool(np.all(np.isfinite(shaft_data)))
                ):
                    fig._handle.patch_series_data(
                        ax_id,
                        int(s_idx),
                        x=np.ascontiguousarray(shaft_data[:, 0], dtype=np.float64),
                        y=np.ascontiguousarray(shaft_data[:, 1], dtype=np.float64),
                    )
                else:
                    fig._handle.patch_series_data(ax_id, int(s_idx), x=[], y=[])
                dirty = True

            for p_key, head_pts in (
                ("end_patch_idx", end_head_data),
                ("start_patch_idx", start_head_data),
            ):
                p_idx = rec.get(p_key)
                if (
                    p_idx is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_idx < len(patches_list)
                    and isinstance(patches_list[p_idx], dict)
                    and isinstance(patches_list[p_idx].get("Polygon"), dict)
                ):
                    if (
                        head_pts is not None
                        and head_pts.shape[0] >= 3
                        and bool(np.all(np.isfinite(head_pts)))
                    ):
                        fig._handle.patch_patch_geometry(
                            ax_id,
                            int(p_idx),
                            points=np.ascontiguousarray(head_pts, dtype=np.float64),
                        )
                    else:
                        fig._handle.patch_patch_geometry(ax_id, int(p_idx), points=[])
                    dirty = True

            rec["layout_key"] = cur_key

    return dirty


def draw_styled_arrow(
    ax: Any,
    xy: Sequence[float],
    xytext: Sequence[float],
    arrowprops: Mapping[str, Any] | None = None,
    *,
    text: str | None = None,
    color: Any = None,
    fontsize: float | str | None = None,
    linewidth: float | None = None,
    ha: str | None = None,
    va: str | None = None,
    font_weight: str | None = None,
    linespacing: float | None = None,
    bbox_kw: Mapping[str, Any] | None = None,
) -> Any:
    """Draw a Matplotlib-compatible styled arrow (straight, curved, or bar) and optional text.

    Parameters
    ----------
    ax
        Plotato ``Axes`` instance.
    xy
        Target point ``(x, y)`` in data coordinates.
    xytext
        Start / label point ``(x, y)`` in data coordinates.
    arrowprops
        Mapping of Matplotlib arrow properties: ``connectionstyle`` (``"arc3"``,
        ``"arc3,rad=0.25"``, ``"bar"``), ``arrowstyle`` (``"->"``, ``"<-"``, ``"<->"``,
        ``"-|>"``, ``"-"``), ``color`` / ``ec`` / ``fc``, ``lw`` / ``linewidth``,
        ``ls`` / ``linestyle``, ``alpha``, ``shrinkA``, ``shrinkB``, ``head_length``,
        ``head_width``, ``mutation_scale``.
    text
        Optional annotation text rendered at ``xytext``.
    color
        Text color (and fallback arrow color when ``arrowprops`` omits color keys).
    fontsize
        Optional text font size in points (or named size like ``"small"``).
    linewidth
        Fallback line width when ``arrowprops`` omits ``lw`` / ``linewidth``.
    ha
        Optional horizontal alignment for ``text``.
    bbox_kw
        Optional text-box styling dict (Matplotlib ``bbox`` keys or Plotato
        ``add_annotation`` style kwargs).
    """
    props: dict[str, Any] = dict(arrowprops) if arrowprops is not None else {}

    tx_end, ty_end = coerce_coord_scalar(xy[0]), coerce_coord_scalar(xy[1])
    tx_start, ty_start = (
        coerce_coord_scalar(xytext[0]),
        coerce_coord_scalar(xytext[1]),
    )

    conn_name, conn_params = _parse_style_spec(props.get("connectionstyle"), "arc3")
    arrow_name, arrow_params = _parse_style_spec(props.get("arrowstyle"), "->")
    if arrow_name not in _ARROWSTYLE_HEADS:
        raise ValueError(f"Unsupported arrowstyle: {props.get('arrowstyle')!r}")
    head_at_start, head_at_end = _ARROWSTYLE_HEADS[arrow_name]

    rad = float(conn_params.get("rad", 0.0)) if conn_name == "arc3" else 0.0

    # Resolve colors
    explicit_text_color = _coerce_color_str(color)
    prop_color = _coerce_color_str(props.get("color"))
    raw_ec = props.get("edgecolor", props.get("ec"))
    raw_fc = props.get("facecolor", props.get("fc"))
    prop_ec = _coerce_color_str(raw_ec)
    prop_fc = _coerce_color_str(raw_fc)

    shaft_color = (
        prop_ec
        if prop_ec is not None
        else (
            prop_color
            if prop_color is not None
            else (prop_fc if prop_fc is not None else explicit_text_color)
        )
    )
    head_fc = (
        prop_fc
        if prop_fc is not None
        else (
            prop_color
            if prop_color is not None
            else (prop_ec if prop_ec is not None else explicit_text_color)
        )
    )
    head_ec = prop_ec if prop_ec is not None else shaft_color
    text_color = explicit_text_color if explicit_text_color is not None else shaft_color

    # Resolve linewidth, linestyle, alpha
    raw_lw = props.get("linewidth", props.get("lw", linewidth))
    eff_lw = float(raw_lw) if raw_lw is not None else None

    raw_ls = props.get("linestyle", props.get("ls"))
    eff_ls = str(raw_ls).strip() if raw_ls is not None else None
    is_solid_ls = eff_ls is None or eff_ls.lower() in ("", "-", "solid")

    eff_alpha = max(0.0, min(1.0, float(props.get("alpha", 1.0))))
    eff_fs = _coerce_fontsize_pt(fontsize)
    norm_bbox = _normalize_bbox_kw(bbox_kw, fontsize=eff_fs)

    # Resolve shrink parameters (points, plus optional fractional 'shrink')
    shrink_a = max(0.0, float(props.get("shrinkA", props.get("shrinka", 0.0))))
    shrink_b = max(0.0, float(props.get("shrinkB", props.get("shrinkb", 0.0))))
    shrink_frac = max(0.0, min(0.45, float(props.get("shrink", 0.0))))

    # Resolve head dimensions in points
    mutation_scale_raw = props.get("mutation_scale")
    mutation_scale = (
        float(mutation_scale_raw)
        if mutation_scale_raw is not None
        else _DEFAULT_MUTATION_SCALE
    )
    scale_factor = mutation_scale / _DEFAULT_MUTATION_SCALE

    hl = _DEFAULT_HEAD_LENGTH_PT
    hw = _DEFAULT_HEAD_WIDTH_PT
    if "head_length" in arrow_params or "headlength" in arrow_params:
        v = arrow_params.get("head_length", arrow_params.get("headlength", 0.6))
        hl = v * mutation_scale if v <= 2.0 else v
    elif "head_length" in props or "headlength" in props:
        hl = float(props.get("head_length", props.get("headlength"))) * scale_factor
    else:
        hl = _DEFAULT_HEAD_LENGTH_PT * scale_factor

    if "head_width" in arrow_params or "headwidth" in arrow_params:
        v = arrow_params.get("head_width", arrow_params.get("headwidth", 0.4))
        hw = v * mutation_scale if v <= 2.0 else v
    elif "head_width" in props or "headwidth" in props:
        hw = float(props.get("head_width", props.get("headwidth"))) * scale_factor
    else:
        hw = _DEFAULT_HEAD_WIDTH_PT * scale_factor

    if arrow_name in ("-|>", "<|-", "<|-|>"):
        hl *= 1.15

    # Fast path: straight single-headed "->" delegates to native Rust add_arrow
    is_curved = (conn_name == "arc3" and abs(rad) > 1e-12) or conn_name != "arc3"
    has_distinct_head_colors = (
        head_fc is not None
        and head_ec is not None
        and head_fc.lower() != head_ec.lower()
    ) or (head_fc is not None and head_fc.lower() == "none")
    use_native_arrow = (
        not is_curved
        and arrow_name == "->"
        and is_solid_ls
        and shrink_a == 0.0
        and shrink_b == 0.0
        and shrink_frac == 0.0
        and not has_distinct_head_colors
    )

    text_str = str(text) if text is not None and str(text).strip() != "" else None

    if use_native_arrow:
        native_color = shaft_color
        if eff_alpha < 1.0:
            with contextlib.suppress(TypeError, ValueError):
                r, g, b, a = parse_color_rgba(
                    shaft_color if shaft_color is not None else "#000000"
                )
                native_color = rgba_to_hex(
                    (r, g, b, max(0.0, min(1.0, a * eff_alpha))),
                    include_alpha=True,
                )
        needs_separate_text = text_str is not None and (
            bool(norm_bbox)
            or ha is not None
            or va is not None
            or font_weight is not None
            or linespacing is not None
            or eff_alpha < 1.0
            or (
                explicit_text_color is not None
                and shaft_color is not None
                and explicit_text_color != shaft_color
            )
        )
        if needs_separate_text and text_str is not None:
            eff_clip_ha = ha if ha is not None else "left"
            eff_clip_va = va if va is not None else "bottom"
            if _has_visual_bbox(norm_bbox):
                bbox_lw = float(norm_bbox.get("bbox_linewidth") or 0.0)
                clip_pad: float | None = float(norm_bbox.get("bbox_pad", 3.0)) + max(
                    1.5, 0.5 * bbox_lw + 1.0
                )
            else:
                clip_pad = None
            ax._handle.add_arrow(
                ax._id,
                tx_end,
                ty_end,
                [tx_start, ty_start],
                text=None,
                color=native_color,
                linewidth=eff_lw,
                head_length=max(2.0, hl),
                head_width=max(1.5, hw),
                font_size=eff_fs,
                clip_text=text_str,
                clip_ha=eff_clip_ha,
                clip_va=eff_clip_va,
                clip_pad_pt=clip_pad,
                clip_rotation_deg=norm_bbox.get("rotation_deg"),
                clip_bold=_is_bold_font_weight(font_weight),
                clip_italic=bool(norm_bbox.get("italic", False)),
                clip_linespacing=linespacing,
            )
            ax._handle.add_annotation(
                ax._id,
                text_str,
                tx_start,
                ty_start,
                color=text_color,
                font_size=eff_fs,
                align=eff_clip_ha,
                valign=eff_clip_va,
                font_weight=font_weight,
                linespacing=linespacing,
                in_axes_fraction=False,
                **norm_bbox,
            )
        else:
            ax._handle.add_arrow(
                ax._id,
                tx_end,
                ty_end,
                [tx_start, ty_start],
                text=text_str,
                color=native_color,
                linewidth=eff_lw,
                head_length=max(2.0, hl),
                head_width=max(1.5, hw),
                font_size=eff_fs,
                clip_text=None,
                clip_ha=None,
                clip_va=None,
                clip_pad_pt=None,
            )
        return ax

    # Custom path: geometry in isotropic point space -> map back to data space
    (x0, x1), (y0, y1) = _get_axes_bounds(ax)
    width_pt, height_pt, _dpi = _get_axes_metrics_pt(ax)

    eff_shaft_color = shaft_color if shaft_color is not None else "#000000"
    eff_head_fc = head_fc if head_fc is not None else eff_shaft_color
    eff_head_ec = head_ec if head_ec is not None else eff_shaft_color
    head_edgewidth = (
        max(0.6, (eff_lw if eff_lw is not None else 1.2) * 0.6)
        if eff_head_fc.lower() == "none" or eff_head_fc.lower() != eff_head_ec.lower()
        else 0.0
    )

    geom_args: dict[str, Any] = {
        "tx_start": tx_start,
        "ty_start": ty_start,
        "tx_end": tx_end,
        "ty_end": ty_end,
        "conn_name": conn_name,
        "conn_params": dict(conn_params),
        "rad": rad,
        "head_at_start": head_at_start,
        "head_at_end": head_at_end,
        "hl": hl,
        "hw": hw,
        "shrink_a": shrink_a,
        "shrink_b": shrink_b,
        "shrink_frac": shrink_frac,
        "text_str": text_str,
        "eff_fs": eff_fs,
        "ha": ha,
        "va": va,
        "font_weight": font_weight,
        "linespacing": linespacing,
        "norm_bbox": dict(norm_bbox),
        "font_family": _active_font_family_for_axes(ax),
        "text_mode": _active_text_mode_for_axes(ax),
    }

    shaft_data, end_head_data, start_head_data, eff_custom_align, eff_custom_va = (
        _compute_custom_arrow_geometry(
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            width_pt=width_pt,
            height_pt=height_pt,
            **geom_args,
        )
    )

    shaft_series_idx: int | None = None
    end_patch_idx: int | None = None
    start_patch_idx: int | None = None

    if shaft_data is not None:
        shaft_series_idx = ax._handle.add_line(
            ax._id,
            shaft_data[:, 0],
            shaft_data[:, 1],
            label=None,
            color=eff_shaft_color,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=eff_alpha,
        )

    patch_count_before: int | None = None
    if end_head_data is not None or start_head_data is not None:
        with contextlib.suppress(Exception):
            h = ax._handle
            raw_json = (
                h.spec_meta_json() if hasattr(h, "spec_meta_json") else h.to_json()
            )
            cur_spec = json.loads(raw_json)
            ax_entry = _find_axes_spec_entry(cur_spec, int(ax._id))
            if ax_entry is not None and isinstance(ax_entry.get("patches"), list):
                patch_count_before = len(ax_entry["patches"])

    if end_head_data is not None:
        ax._handle.add_polygon(
            ax._id,
            end_head_data,
            facecolor=eff_head_fc,
            edgecolor=eff_head_ec,
            edgewidth=head_edgewidth,
            alpha=eff_alpha,
        )
        if patch_count_before is not None:
            end_patch_idx = patch_count_before
            patch_count_before += 1

    if start_head_data is not None:
        ax._handle.add_polygon(
            ax._id,
            start_head_data,
            facecolor=eff_head_fc,
            edgecolor=eff_head_ec,
            edgewidth=head_edgewidth,
            alpha=eff_alpha,
        )
        if patch_count_before is not None:
            start_patch_idx = patch_count_before
            patch_count_before += 1

    if hasattr(ax, "_custom_arrows") and (
        shaft_series_idx is not None
        or end_patch_idx is not None
        or start_patch_idx is not None
    ):
        _register_custom_arrow_record(
            ax,
            {
                "layout_key": (
                    round(width_pt, 4),
                    round(height_pt, 4),
                    round(x0, 9),
                    round(x1, 9),
                    round(y0, 9),
                    round(y1, 9),
                    geom_args["font_family"],
                    geom_args["text_mode"],
                ),
                "series_idx": shaft_series_idx,
                "end_patch_idx": end_patch_idx,
                "start_patch_idx": start_patch_idx,
                "geom_args": geom_args,
            },
        )

    if text_str is not None:
        ax._handle.add_annotation(
            ax._id,
            text_str,
            tx_start,
            ty_start,
            color=text_color,
            font_size=eff_fs,
            align=eff_custom_align,
            valign=eff_custom_va,
            font_weight=font_weight,
            linespacing=linespacing,
            in_axes_fraction=False,
            **norm_bbox,
        )

    return ax
