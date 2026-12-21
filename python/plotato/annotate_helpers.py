"""Standalone Matplotlib-compatible annotation coordinate and styled-arrow helpers."""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .colors import parse_color_rgba, rgba_to_hex
from .data import coerce_coord_scalar

__all__ = ["draw_styled_arrow", "resolve_coord"]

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
    """Recursively locate the layout dictionary for ``axes_id``."""

    def _search(entry: Any) -> Mapping[str, Any] | None:
        if not isinstance(entry, Mapping):
            return None
        if int(entry.get("axes_id", -1)) == axes_id:
            return entry
        for key in ("twin_x", "twin_y"):
            found = _search(entry.get(key))
            if found is not None:
                return found
        for key in ("extra_twins", "secondary_axes"):
            for child in entry.get(key) or ():
                found = _search(child)
                if found is not None:
                    return found
        for key in ("panels", "insets"):
            for container in entry.get(key) or ():
                if isinstance(container, Mapping):
                    found = _search(container.get("axes"))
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
        and hasattr(handle, "to_json")
    ):
        with contextlib.suppress(
            TypeError, ValueError, KeyError, AttributeError, RuntimeError
        ):
            spec = json.loads(handle.to_json())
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
) -> float:
    key = _normalize_coord_name(coord)
    span = hi - lo
    eff_fig_span = span_pt if fig_span_pt is None else fig_span_pt
    if key == "data":
        return val
    if key in ("axes fraction", "axes"):
        return lo + val * span
    if key in ("figure fraction", "figure"):
        ax_frac = (val * eff_fig_span - box_origin_pt) / span_pt
        return lo + ax_frac * span
    if key == "offset points":
        return ref_val + val * (span / span_pt)
    if key == "offset pixels":
        return ref_val + (val * 72.0 / dpi) * (span / span_pt)
    if key == "axes points":
        return lo + val * (span / span_pt)
    if key == "figure points":
        ax_frac = (val - box_origin_pt) / span_pt
        return lo + ax_frac * span
    if key == "axes pixels":
        return lo + (val * 72.0 / dpi) * (span / span_pt)
    if key == "figure pixels":
        ax_frac = (val * 72.0 / dpi - box_origin_pt) / span_pt
        return lo + ax_frac * span
    raise ValueError(f"Unsupported coordinate system: {coord!r}")


def resolve_coord(
    ax: Any,
    pt: Sequence[float],
    coords: str | Sequence[str] = "data",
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
        Coordinate system string or a 2-tuple ``(xcoords, ycoords)``. Supported names:
        ``"data"``, ``"axes fraction"`` / ``"axes"``, ``"figure fraction"``,
        ``"offset points"``, ``"offset pixels"``, ``"axes points"``, ``"axes pixels"``.
    ref_xy
        Reference point ``(x, y)`` in data coordinates used by ``"offset points"`` and
        ``"offset pixels"``. Defaults to ``(0.0, 0.0)`` when omitted.
    """
    if len(pt) != 2:
        raise ValueError(f"pt must be a 2-element sequence, got length {len(pt)}")

    if isinstance(coords, (tuple, list)):
        if len(coords) != 2:
            raise ValueError(
                f"Mixed coords tuple must have length 2, got length {len(coords)}"
            )
        x_coord, y_coord = str(coords[0]), str(coords[1])
    else:
        x_coord = y_coord = str(coords)

    x_key = _normalize_coord_name(x_coord)
    y_key = _normalize_coord_name(y_coord)
    px = coerce_coord_scalar(pt[0]) if x_key == "data" else float(pt[0])
    py = coerce_coord_scalar(pt[1]) if y_key == "data" else float(pt[1])
    if x_key == "data" and y_key == "data":
        return (px, py)

    (x0, x1), (y0, y1) = _get_axes_bounds(ax)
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


def _normalize_bbox_kw(bbox_kw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize either Plotato ``add_annotation`` style kwargs or Matplotlib ``bbox`` dicts."""
    if not bbox_kw:
        return {}
    out: dict[str, Any] = {}

    for direct_key in (
        "rotation_deg",
        "border_color",
        "border_width",
        "bbox_facecolor",
        "bbox_edgecolor",
        "bbox_pad",
    ):
        if direct_key in bbox_kw and bbox_kw[direct_key] is not None:
            val = bbox_kw[direct_key]
            if direct_key in ("rotation_deg", "border_width", "bbox_pad"):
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
    if "bbox_pad" not in out and bbox_kw.get("pad") is not None:
        out["bbox_pad"] = float(bbox_kw["pad"])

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
    norm_bbox = _normalize_bbox_kw(bbox_kw)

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
        and eff_alpha >= 1.0
        and not has_distinct_head_colors
    )

    text_str = str(text) if text is not None and str(text).strip() != "" else None

    if use_native_arrow:
        needs_separate_text = text_str is not None and (
            bool(norm_bbox)
            or ha is not None
            or va is not None
            or font_weight is not None
            or linespacing is not None
            or (
                explicit_text_color is not None
                and shaft_color is not None
                and explicit_text_color != shaft_color
            )
        )
        ax._handle.add_arrow(
            ax._id,
            tx_end,
            ty_end,
            [tx_start, ty_start],
            text=None if needs_separate_text else text_str,
            color=shaft_color,
            linewidth=eff_lw,
            head_length=max(2.0, hl),
            head_width=max(1.5, hw),
            font_size=eff_fs,
        )
        if needs_separate_text and text_str is not None:
            ax._handle.add_annotation(
                ax._id,
                text_str,
                tx_start,
                ty_start,
                color=text_color,
                font_size=eff_fs,
                align=ha,
                valign=va,
                font_weight=font_weight,
                linespacing=linespacing,
                in_axes_fraction=False,
                **norm_bbox,
            )
        return ax

    # Custom path: geometry in isotropic point space -> map back to data space
    (x0, x1), (y0, y1) = _get_axes_bounds(ax)
    width_pt, height_pt, _dpi = _get_axes_metrics_pt(ax)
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

    eff_shaft_color = shaft_color if shaft_color is not None else "#000000"
    eff_head_fc = head_fc if head_fc is not None else eff_shaft_color
    eff_head_ec = head_ec if head_ec is not None else eff_shaft_color
    head_edgewidth = (
        max(0.6, (eff_lw if eff_lw is not None else 1.2) * 0.6)
        if eff_head_fc.lower() == "none" or eff_head_fc.lower() != eff_head_ec.lower()
        else 0.0
    )

    if chord > 1e-6:
        if conn_name == "bar":
            raw_poly = _build_bar_polyline(p_start, p_end, conn_params)
            total_len = float(_polyline_arclengths(raw_poly)[-1])
            s_a = shrink_a + shrink_frac * total_len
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

            s_a = min(shrink_a + shrink_frac * total_len, total_len * 0.45)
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
            ax._handle.add_line(
                ax._id,
                shaft_data[:, 0],
                shaft_data[:, 1],
                label=None,
                color=eff_shaft_color,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=eff_alpha,
            )

        if head_at_end and dir_end is not None and eff_hl > 1e-6:
            tri_pt = _make_arrowhead_triangle(tip_end, dir_end, eff_hl, eff_hw)
            ax._handle.add_polygon(
                ax._id,
                _to_data_pts(tri_pt),
                facecolor=eff_head_fc,
                edgecolor=eff_head_ec,
                edgewidth=head_edgewidth,
                alpha=eff_alpha,
            )

        if head_at_start and dir_start is not None and eff_hl > 1e-6:
            tri_pt = _make_arrowhead_triangle(tip_start, dir_start, eff_hl, eff_hw)
            ax._handle.add_polygon(
                ax._id,
                _to_data_pts(tri_pt),
                facecolor=eff_head_fc,
                edgecolor=eff_head_ec,
                edgewidth=head_edgewidth,
                alpha=eff_alpha,
            )

    if text_str is not None:
        eff_align = ha if ha is not None else _default_text_align(dx_pt)
        ax._handle.add_annotation(
            ax._id,
            text_str,
            tx_start,
            ty_start,
            color=text_color,
            font_size=eff_fs,
            align=eff_align,
            valign=va,
            font_weight=font_weight,
            linespacing=linespacing,
            in_axes_fraction=False,
            **norm_bbox,
        )

    return ax
