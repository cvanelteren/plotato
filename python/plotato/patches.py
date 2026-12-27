"""Native Matplotlib-compatible artist and patch primitives for Plotato.

Zero Matplotlib runtime dependency: provides clean, typed ``Patch`` subclasses,
``Line2D``, geometry helpers (including ``rounded_rect_vertices``), and the
``draw_patch`` / ``draw_artist`` dispatchers that render both Plotato primitives
and duck-typed ``matplotlib.patches.*`` / ``matplotlib.lines.Line2D`` instances
directly onto a Plotato ``Axes`` via its Rust backend handle.

Examples
--------
>>> import plotato as plt
>>> from plotato import patches
>>> fig, ax = plt.subplots(refwidth=3.6)
>>> ax.add_patch(patches.Rectangle((0.15, 0.2), 0.35, 0.45, facecolor="#38bdf8", edgecolor="#0f172a"))
>>> ax.add_patch(patches.Circle((0.72, 0.55), 0.16, facecolor="#f97316", alpha=0.8))
>>> ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xlabel="Position ($x$)", ylabel="Position ($y$)")
>>> assert "<svg" in fig.to_svg()
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "Arc",
    "Circle",
    "Ellipse",
    "FancyArrowPatch",
    "FancyBboxPatch",
    "Line2D",
    "Patch",
    "Polygon",
    "Rectangle",
    "RegularPolygon",
    "Wedge",
    "draw_artist",
    "draw_patch",
    "rounded_rect_vertices",
]

_TRANSPARENT_NAMES = frozenset({"none", "transparent"})
_NO_LINE_STYLES = frozenset({"none", "", " "})
_SOLID_LINE_STYLES = frozenset({"-", "solid"})
_SUPPORTED_MARKERS = frozenset(
    {
        "o",
        "s",
        "^",
        "v",
        "<",
        ">",
        "D",
        "d",
        "+",
        "P",
        "x",
        "X",
        "*",
        "p",
        "h",
        "H",
        "8",
        ".",
        ",",
        "1",
        "2",
        "3",
        "4",
        "_",
        "|",
    }
)
_MARKER_ALIASES: dict[str, str] = {
    "circle": "o",
    "square": "s",
    "triangle_up": "^",
    "triangle_down": "v",
    "triangle_left": "<",
    "triangle_right": ">",
    "diamond": "D",
    "plus": "+",
    "plus_filled": "P",
    "cross": "x",
    "x_filled": "X",
    "star": "*",
    "pentagon": "p",
    "hexagon": "h",
    "octagon": "8",
    "point": ".",
    "pixel": ",",
    "tri_down": "1",
    "tri_up": "2",
    "tri_left": "3",
    "tri_right": "4",
    "hline": "_",
    "h_line": "_",
    "h-line": "_",
    "vline": "|",
    "v_line": "|",
    "v-line": "|",
}
_SUPPORTED_HATCH_CHARS = frozenset({"/", "\\", "x", "+", "-", "|", ".", "o"})


# ---------------------------------------------------------------------------
# Color, style, and transform coercion helpers
# ---------------------------------------------------------------------------


def _coerce_color(value: Any) -> str | None:
    """Normalize a color spec (str, RGB/RGBA sequence, or None) to a Plotato color string."""
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if s.lower() in _TRANSPARENT_NAMES:
            return "none"
        return s
    if isinstance(value, (tuple, list, np.ndarray)):
        arr = np.asarray(value, dtype=np.float64).ravel()
        if arr.size in (3, 4):
            r = round(float(np.clip(arr[0], 0.0, 1.0)) * 255.0)
            g = round(float(np.clip(arr[1], 0.0, 1.0)) * 255.0)
            b = round(float(np.clip(arr[2], 0.0, 1.0)) * 255.0)
            if arr.size == 4:
                a = float(np.clip(arr[3], 0.0, 1.0))
                if a <= 0.0:
                    return "none"
                if a < 1.0:
                    ai = round(a * 255.0)
                    return f"#{r:02x}{g:02x}{b:02x}{ai:02x}"
            return f"#{r:02x}{g:02x}{b:02x}"
    s = str(value).strip()
    return s if s else None


def _is_none_color(color: str | None) -> bool:
    return color is not None and color.strip().lower() in _TRANSPARENT_NAMES


def _apply_alpha_to_color(color: str | None, alpha: float) -> str | None:
    """Fold a scalar alpha into a color string (for backends without a separate alpha arg)."""
    if color is None or _is_none_color(color):
        return color
    a = float(np.clip(alpha, 0.0, 1.0))
    if a >= 1.0 - 1e-6:
        return color
    try:
        from .colors import to_rgba

        r, g, b, base_a = to_rgba(color)
        eff_a = float(np.clip(base_a * a, 0.0, 1.0))
        if eff_a <= 0.0:
            return "none"
        return (
            f"#{round(r * 255):02x}"
            f"{round(g * 255):02x}"
            f"{round(b * 255):02x}"
            f"{round(eff_a * 255):02x}"
        )
    except (ValueError, TypeError, KeyError):
        return color


def _normalize_linestyle(ls: Any) -> str | None:
    """Normalize Matplotlib linestyle strings or dash tuples to Plotato specs."""
    if ls is None:
        return None
    if isinstance(ls, str):
        s = ls.strip().lower()
        if s in _SOLID_LINE_STYLES:
            return "-"
        if s in ("--", "dashed"):
            return "--"
        if s in (":", "dotted"):
            return ":"
        if s in ("-.", "dashdot", "dash-dot"):
            return "-."
        if s in _NO_LINE_STYLES:
            return "none"
        return "-"
    if isinstance(ls, (tuple, list)) and len(ls) == 2:
        _offset, dashes = ls
        if dashes is None or len(dashes) == 0:
            return "-"
        if len(dashes) >= 4:
            return "-."
        try:
            if float(dashes[0]) <= 1.5:
                return ":"
        except (TypeError, ValueError):
            pass
        return "--"
    return "-"


def _normalize_marker(marker: Any) -> str | None:
    """Normalize Matplotlib marker specs to Plotato's supported marker set."""
    if marker is None:
        return None
    s = str(marker).strip()
    if not s or s.lower() == "none":
        return None
    if s in _SUPPORTED_MARKERS:
        return s
    mapped = _MARKER_ALIASES.get(s) or _MARKER_ALIASES.get(s.lower())
    return mapped


def _normalize_hatch(hatch: Any) -> str | None:
    """Normalize Matplotlib hatch strings to Plotato's supported hatch patterns."""
    if hatch is None:
        return None
    s = str(hatch).strip()
    if not s or s.lower() == "none":
        return None
    low = s.lower()
    for ch in low:
        if ch in _SUPPORTED_HATCH_CHARS:
            return ch
    return None


def _is_axes_transform(ax: Any, transform: Any) -> bool:
    if transform is None:
        return False
    if isinstance(transform, str):
        return transform.strip().lower() in (
            "axes",
            "ax",
            "axes_fraction",
            "axes fraction",
        )
    cs = getattr(transform, "_plotato_coord_system", None)
    if (
        isinstance(cs, str)
        and cs.strip().lower() == "axes"
        and not getattr(transform, "_inverse", False)
    ):
        owner = getattr(transform, "_ax", None)
        return owner is None or owner is ax
    trans_axes = getattr(ax, "transAxes", None)
    return trans_axes is not None and transform is trans_axes


def _is_geo_or_wcs_transform(transform: Any) -> bool:
    if transform is None:
        return False
    if hasattr(transform, "proj4_init") or hasattr(transform, "to_proj4"):
        return True
    cls_name = type(transform).__name__
    if cls_name in ("WcsTransform", "Proj"):
        return True
    return False


def _needs_point_transform(ax: Any, transform: Any) -> bool:
    """Return True when ``transform`` maps non-data coordinates onto ``ax``."""
    if transform is None or _is_geo_or_wcs_transform(transform):
        return False
    from ._axes_helpers import _classify_transform

    kind, owner = _classify_transform(transform, target_ax=ax)
    if kind == "data":
        return owner is not None and owner is not ax
    if kind in ("axes", "figure", "xaxis", "yaxis"):
        return True
    return callable(getattr(transform, "transform", None))


def _transform_points_with_state(
    ax: Any,
    points: Sequence[tuple[float, float]],
    transform: Any,
    *,
    state: dict[str, Any] | None = None,
    layout_doc: dict[str, Any] | None = None,
) -> list[tuple[float, float]]:
    if not _needs_point_transform(ax, transform):
        return [(float(px), float(py)) for px, py in points]

    from ._axes_helpers import (
        _classify_transform,
        _validate_transform_object,
        _validate_transform_owner,
    )
    from .annotate_helpers import (
        _data_to_axes_frac,
        _frac_to_data_coord,
        _get_axes_bounds,
        _get_axes_scale_and_inversion,
        _get_layout_metrics_pt,
    )

    _validate_transform_object(transform, target_ax=ax)
    kind, owner = _classify_transform(transform, target_ax=ax)
    _validate_transform_owner(kind, owner, target_ax=ax)

    if state is not None:
        x0, x1 = state["x0"], state["x1"]
        y0, y1 = state["y0"], state["y1"]
        xscale, yscale = state["xscale"], state["yscale"]
        inv_x, inv_y = state["invert_x"], state["invert_y"]
        lx0, lx1 = (x1, x0) if inv_x else (x0, x1)
        ly0, ly1 = (y1, y0) if inv_y else (y0, y1)
    else:
        lx0, lx1 = _axes_limits(ax, "x")
        ly0, ly1 = _axes_limits(ax, "y")
        xscale, yscale, inv_x, inv_y = _get_axes_scale_and_inversion(ax)

    if kind == "axes" and (owner is None or owner is ax):
        return [
            (
                _frac_to_data_coord(
                    float(u), lx0, lx1, scale_spec=xscale, inverted=inv_x
                ),
                _frac_to_data_coord(
                    float(v), ly0, ly1, scale_spec=yscale, inverted=inv_y
                ),
            )
            for u, v in points
        ]

    if kind == "xaxis" and (owner is None or owner is ax):
        return [
            (
                float(x_val),
                _frac_to_data_coord(
                    float(v), ly0, ly1, scale_spec=yscale, inverted=inv_y
                ),
            )
            for x_val, v in points
        ]

    if kind == "yaxis" and (owner is None or owner is ax):
        return [
            (
                _frac_to_data_coord(
                    float(u), lx0, lx1, scale_spec=xscale, inverted=inv_x
                ),
                float(y_val),
            )
            for u, y_val in points
        ]

    if kind == "figure":
        box_left_pt, box_bottom_pt, width_pt, height_pt, fig_w_pt, fig_h_pt, _ = (
            _get_layout_metrics_pt(ax)
        )
        out_fig: list[tuple[float, float]] = []
        for fx, fy in points:
            u = (float(fx) * fig_w_pt - box_left_pt) / width_pt
            v = (float(fy) * fig_h_pt - box_bottom_pt) / height_pt
            out_fig.append(
                (
                    _frac_to_data_coord(u, lx0, lx1, scale_spec=xscale, inverted=inv_x),
                    _frac_to_data_coord(v, ly0, ly1, scale_spec=yscale, inverted=inv_y),
                )
            )
        return out_fig

    if (
        kind in ("data", "axes", "xaxis", "yaxis")
        and owner is not None
        and owner is not ax
    ):
        o_left, o_bot, o_w, o_h, _, _, _ = _get_layout_metrics_pt(owner)
        s_left, s_bot, s_w, s_h, _, _, _ = _get_layout_metrics_pt(ax)
        (ox0, ox1), (oy0, oy1) = _get_axes_bounds(owner)
        o_xs, o_ys, o_ix, o_iy = _get_axes_scale_and_inversion(owner)
        out_cross: list[tuple[float, float]] = []
        for rx, ry in points:
            u_o = (
                _data_to_axes_frac(float(rx), ox0, ox1, o_xs, o_ix)
                if kind in ("data", "xaxis")
                else float(rx)
            )
            v_o = (
                _data_to_axes_frac(float(ry), oy0, oy1, o_ys, o_iy)
                if kind in ("data", "yaxis")
                else float(ry)
            )
            u_s = ((o_left + u_o * o_w) - s_left) / s_w
            v_s = ((o_bot + v_o * o_h) - s_bot) / s_h
            out_cross.append(
                (
                    _frac_to_data_coord(
                        u_s, lx0, lx1, scale_spec=xscale, inverted=inv_x
                    ),
                    _frac_to_data_coord(
                        v_s, ly0, ly1, scale_spec=yscale, inverted=inv_y
                    ),
                )
            )
        return out_cross

    tf_fn = getattr(transform, "transform", None)
    if callable(tf_fn):
        arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        px = np.asarray(tf_fn(arr), dtype=np.float64).reshape(-1, 2)
        inv = np.asarray(
            ax.transData.inverted().transform(px), dtype=np.float64
        ).reshape(-1, 2)
        return [(float(r[0]), float(r[1])) for r in inv]

    return [(float(px), float(py)) for px, py in points]


def _transform_points(
    ax: Any,
    points: Sequence[tuple[float, float]],
    transform: Any,
) -> list[tuple[float, float]]:
    return _transform_points_with_state(ax, points, transform)


def _axes_limits(ax: Any, axis: str) -> tuple[float, float]:
    getter = getattr(ax, f"get_{axis}lim", None)
    if callable(getter):
        try:
            lo, hi = getter()
            lo_f, hi_f = float(lo), float(hi)
            if math.isfinite(lo_f) and math.isfinite(hi_f) and abs(hi_f - lo_f) > 1e-12:
                return (lo_f, hi_f)
        except (ValueError, TypeError, RuntimeError):
            return (0.0, 1.0)
    return (0.0, 1.0)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def rounded_rect_vertices(
    x: float,
    y: float,
    width: float,
    height: float,
    radius: float,
    *,
    n_arc: int = 12,
    aspect: float = 1.0,
) -> list[tuple[float, float]]:
    """Return counter-clockwise vertices for a rounded rectangle.

    Corner radii are cleanly clamped to ``rx <= width / 2`` and
    ``ry <= height / 2`` (with ``ry`` scaled by ``aspect`` when ``aspect != 1``).

    Parameters
    ----------
    x : float
        Lower-left corner x-coordinate (negative ``width`` is normalized).
    y : float
        Lower-left corner y-coordinate (negative ``height`` is normalized).
    width : float
        Rectangle horizontal extent in data coordinates.
    height : float
        Rectangle vertical extent in data coordinates.
    radius : float
        Desired corner rounding radius along the x-axis (clamped to half the
        width/height).
    n_arc : int, default: 12
        Number of polyline segments approximating each quarter-ellipse corner arc.
    aspect : float, default: 1.0
        Vertical-to-horizontal corner-radius aspect ratio (``ry = radius * aspect``).

    Returns
    -------
    list[tuple[float, float]]
        Counter-clockwise ``(x, y)`` polygon vertices tracing the rounded box.
    """
    x_f = float(x)
    y_f = float(y)
    w_f = float(width)
    h_f = float(height)
    x0, x1 = (x_f, x_f + w_f) if w_f >= 0.0 else (x_f + w_f, x_f)
    y0, y1 = (y_f, y_f + h_f) if h_f >= 0.0 else (y_f + h_f, y_f)
    w = x1 - x0
    h = y1 - y0

    r = max(0.0, float(radius))
    asp = float(aspect) if aspect and float(aspect) > 0.0 else 1.0
    rx = min(r, 0.5 * w)
    ry = min(r * asp, 0.5 * h)

    if rx <= 1e-12 or ry <= 1e-12 or n_arc <= 0:
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    corners = (
        (x1 - rx, y0 + ry, -0.5 * math.pi, 0.0),
        (x1 - rx, y1 - ry, 0.0, 0.5 * math.pi),
        (x0 + rx, y1 - ry, 0.5 * math.pi, math.pi),
        (x0 + rx, y0 + ry, math.pi, 1.5 * math.pi),
    )
    verts: list[tuple[float, float]] = []
    steps = max(1, int(n_arc))
    for cx, cy, a0, a1 in corners:
        for i in range(steps + 1):
            t = a0 + (a1 - a0) * (i / steps)
            pt = (cx + rx * math.cos(t), cy + ry * math.sin(t))
            if verts:
                prev_x, prev_y = verts[-1]
                if math.hypot(pt[0] - prev_x, pt[1] - prev_y) <= 1e-12:
                    continue
            verts.append(pt)
    if (
        len(verts) > 1
        and math.hypot(verts[-1][0] - verts[0][0], verts[-1][1] - verts[0][1]) <= 1e-12
    ):
        verts.pop()
    return verts


def _polar_deg_to_eccentric_rad(theta_deg: float, rx: float, ry: float) -> float:
    """Convert a geometric polar angle (degrees) on an ellipse to its eccentric anomaly (radians)."""
    rad = math.radians(theta_deg)
    if rx <= 1e-12 or ry <= 1e-12 or abs(rx - ry) <= 1e-12:
        return rad
    return math.atan2(rx * math.sin(rad), ry * math.cos(rad))


def _ellipse_points(
    cx: float,
    cy: float,
    width: float,
    height: float,
    *,
    angle: float = 0.0,
    theta1: float = 0.0,
    theta2: float = 360.0,
    n_full: int = 72,
    closed_full: bool = False,
    polar_angles: bool = False,
) -> list[tuple[float, float]]:
    rx = 0.5 * float(width)
    ry = 0.5 * float(height)
    t1 = float(theta1)
    t2 = float(theta2)
    while t2 < t1:
        t2 += 360.0
    sweep = t2 - t1
    if sweep <= 1e-12:
        if closed_full:
            sweep = 360.0
            t2 = t1 + 360.0
        else:
            rad_t1 = (
                _polar_deg_to_eccentric_rad(t1, rx, ry)
                if polar_angles
                else math.radians(t1)
            )
            a_rad = math.radians(angle)
            ca, sa = math.cos(a_rad), math.sin(a_rad)
            lx, ly = rx * math.cos(rad_t1), ry * math.sin(rad_t1)
            return [(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)]

    n = max(12, math.ceil(n_full * min(sweep, 360.0) / 360.0))
    a_rad = math.radians(angle)
    ca, sa = math.cos(a_rad), math.sin(a_rad)
    if polar_angles and not closed_full and sweep < 360.0 - 1e-9:
        t1_rad = _polar_deg_to_eccentric_rad(t1, rx, ry)
        t2_rad = _polar_deg_to_eccentric_rad(t2, rx, ry)
        while t2_rad < t1_rad - 1e-12:
            t2_rad += 2.0 * math.pi
        if sweep > 180.0 and (t2_rad - t1_rad) < math.pi - 1e-9:
            t2_rad += 2.0 * math.pi
    else:
        t1_rad = math.radians(t1)
        t2_rad = math.radians(t2)

    pts: list[tuple[float, float]] = []
    count = n if closed_full else n + 1
    denom = float(n)
    for i in range(count):
        t = t1_rad + (t2_rad - t1_rad) * (i / denom)
        lx = rx * math.cos(t)
        ly = ry * math.sin(t)
        pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
    return pts


def _wedge_vertices(
    cx: float,
    cy: float,
    r: float,
    theta1: float,
    theta2: float,
    *,
    width: float | None = None,
    n_full: int = 72,
) -> list[tuple[float, float]]:
    radius = max(0.0, float(r))
    if radius <= 0.0:
        return []
    t1 = float(theta1)
    t2 = float(theta2)
    while t2 < t1:
        t2 += 360.0
    sweep = t2 - t1
    if sweep <= 1e-12:
        return []

    is_full = sweep >= 360.0 - 1e-9
    annular = width is not None and 0.0 < float(width) < radius

    if is_full and not annular:
        return _ellipse_points(
            cx,
            cy,
            2.0 * radius,
            2.0 * radius,
            theta1=t1,
            theta2=t1 + 360.0,
            n_full=n_full,
            closed_full=True,
        )

    outer = _ellipse_points(
        cx,
        cy,
        2.0 * radius,
        2.0 * radius,
        theta1=t1,
        theta2=t1 + min(sweep, 360.0),
        n_full=n_full,
        closed_full=False,
    )
    if not annular:
        return [(float(cx), float(cy)), *outer]

    r_inner = radius - float(width)  # type: ignore[arg-type]
    inner = _ellipse_points(
        cx,
        cy,
        2.0 * r_inner,
        2.0 * r_inner,
        theta1=t1,
        theta2=t1 + min(sweep, 360.0),
        n_full=n_full,
        closed_full=False,
    )
    inner.reverse()
    return outer + inner


def _parse_style_spec(spec: str) -> tuple[str, dict[str, float]]:
    """Parse a Matplotlib style spec string such as ``'round,pad=0.04,rounding_size=0.08'``."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        return ("", {})
    name = parts[0].lower()
    params: dict[str, float] = {}
    for token in parts[1:]:
        if "=" in token:
            k, v = token.split("=", 1)
            try:
                params[k.strip().lower()] = float(v.strip())
            except ValueError:
                pass
    return (name, params)


def _parse_boxstyle(
    boxstyle: Any,
    mutation_scale: float = 1.0,
) -> tuple[str, float, float | None]:
    scale = float(mutation_scale) if mutation_scale is not None else 1.0
    if isinstance(boxstyle, str):
        name, params = _parse_style_spec(boxstyle)
        pad = params.get("pad", 0.3) * scale
        r_raw = params.get("rounding_size")
        rounding = None if r_raw is None else r_raw * scale
        return (name or "round", pad, rounding)

    name = type(boxstyle).__name__.lower()
    pad_attr = getattr(boxstyle, "pad", 0.3)
    pad = (0.3 if pad_attr is None else float(pad_attr)) * scale
    r_attr = getattr(boxstyle, "rounding_size", None)
    rounding = None if r_attr is None else float(r_attr) * scale
    return (name, pad, rounding)


def _fancy_bbox_vertices(
    x: float,
    y: float,
    width: float,
    height: float,
    boxstyle: Any,
    *,
    mutation_scale: float = 1.0,
    mutation_aspect: float = 1.0,
    n_arc: int = 12,
) -> list[tuple[float, float]]:
    name, pad, rounding = _parse_boxstyle(boxstyle, mutation_scale=mutation_scale)
    asp = (
        float(mutation_aspect)
        if mutation_aspect and float(mutation_aspect) > 0.0
        else 1.0
    )
    pad_x = pad
    pad_y = pad * asp
    bx = float(x) - pad_x
    by = float(y) - pad_y
    bw = float(width) + 2.0 * pad_x
    bh = float(height) + 2.0 * pad_y

    if name in ("square", "sawtooth", "roundtooth"):
        return [(bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)]

    if name == "rarrow":
        dd = 0.25 * bh
        dx = 0.75 * bh
        head_x = bx + bw - dd
        tip_x = head_x + dx
        ym = by + 0.5 * bh
        return [
            (bx, by),
            (head_x, by),
            (head_x, by - dd),
            (tip_x, ym),
            (head_x, by + bh + dd),
            (head_x, by + bh),
            (bx, by + bh),
        ]

    if name == "larrow":
        dd = 0.25 * bh
        dx = 0.75 * bh
        head_x = bx + dd
        tip_x = head_x - dx
        ym = by + 0.5 * bh
        return [
            (bx + bw, by),
            (head_x, by),
            (head_x, by - dd),
            (tip_x, ym),
            (head_x, by + bh + dd),
            (head_x, by + bh),
            (bx + bw, by + bh),
        ]

    if name == "darrow":
        dd = 0.25 * bh
        dx = 0.75 * bh
        l_head = bx + dd
        r_head = bx + bw - dd
        ym = by + 0.5 * bh
        return [
            (l_head, by),
            (r_head, by),
            (r_head, by - dd),
            (r_head + dx, ym),
            (r_head, by + bh + dd),
            (r_head, by + bh),
            (l_head, by + bh),
            (l_head, by + bh + dd),
            (l_head - dx, ym),
            (l_head, by - dd),
        ]

    if name == "circle":
        cx = float(x) + 0.5 * float(width)
        cy = float(y) + 0.5 * float(height)
        rad = 0.5 * math.hypot(float(width), float(height)) + pad
        return _ellipse_points(cx, cy, 2.0 * rad, 2.0 * rad, closed_full=True)

    # Default: "round" / "round4"
    r = pad if rounding is None else rounding
    return rounded_rect_vertices(bx, by, bw, bh, r, n_arc=n_arc, aspect=asp)


def _parse_arrowstyle(
    arrowstyle: Any,
) -> tuple[bool, bool, bool, float, float]:
    """Return ``(head_start, head_end, filled, head_length_scale, head_half_width_scale)``."""
    if isinstance(arrowstyle, str):
        name, params = _parse_style_spec(arrowstyle)
        hl = params.get("head_length", 0.4)
        hw = params.get("head_width", 0.2)
        if name in ("->", "curveb"):
            return (False, True, False, hl, hw)
        if name in ("<-", "curvea"):
            return (True, False, False, hl, hw)
        if name in ("<->", "curveab"):
            return (True, True, False, hl, hw)
        if name in ("-|>", "curvefilledb"):
            return (False, True, True, hl, hw)
        if name in ("<|-", "curvefilleda"):
            return (True, False, True, hl, hw)
        if name in ("<|-|>", "curvefilledab"):
            return (True, True, True, hl, hw)
        if name in ("-", "curve", "none"):
            return (False, False, False, 0.0, 0.0)
        if name in ("simple", "fancy", "wedge"):
            # Matplotlib Simple/Fancy specify full head_width (default 0.4 -> half-width 0.2).
            return (
                False,
                True,
                True,
                params.get("head_length", 0.5),
                0.5 * params.get("head_width", 0.4),
            )
        return (False, True, False, hl, hw)

    # Duck-typed Matplotlib ArrowStyle object
    cls_name = type(arrowstyle).__name__.lower()
    hl = float(getattr(arrowstyle, "head_length", 0.4))
    hw = float(getattr(arrowstyle, "head_width", 0.2))
    begin = bool(getattr(arrowstyle, "_beginarrow_head", False))
    end = bool(getattr(arrowstyle, "_endarrow_head", False))
    filled = bool(
        getattr(arrowstyle, "fillend", False)
        or getattr(arrowstyle, "fillbegin", False)
        or cls_name in ("simple", "fancy", "wedge")
        or "filled" in cls_name
    )
    if cls_name in ("simple", "fancy", "wedge"):
        return (False, True, True, hl, 0.5 * hw)
    if cls_name == "curve":
        return (False, False, False, 0.0, 0.0)
    if not begin and not end and "curve" not in cls_name:
        end = True
    return (begin, end, filled, hl, hw)


def _parse_connectionstyle(connectionstyle: Any) -> tuple[str, float]:
    """Return ``(kind, rad)`` for a connection style string or duck-typed object."""
    if connectionstyle is None:
        return ("arc3", 0.0)
    if isinstance(connectionstyle, str):
        name, params = _parse_style_spec(connectionstyle)
        return (name or "arc3", float(params.get("rad", 0.0)))
    cls_name = type(connectionstyle).__name__.lower()
    rad = float(getattr(connectionstyle, "rad", 0.0))
    return (cls_name, rad)


def _quadratic_bezier_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    n: int = 48,
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    steps = max(2, int(n))
    for i in range(steps + 1):
        t = t_start + (t_end - t_start) * (i / steps)
        u = 1.0 - t
        px = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
        py = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
        pts.append((px, py))
    return pts


def _quadratic_bezier_tangent(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    dx = 2.0 * u * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0])
    dy = 2.0 * u * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1])
    return (dx, dy)


# ---------------------------------------------------------------------------
# Patch & Line2D classes
# ---------------------------------------------------------------------------


class Patch:
    """Base Matplotlib-compatible patch artist with common styling getters and setters.

    Defaults to Matplotlib's ``zorder=1``; numeric ``zorder`` values are rounded
    to the nearest integer layer when serialized to the Rust rendering backends.

    Parameters
    ----------
    facecolor : str or tuple[float, ...], optional
        Interior fill color (hex string, named color, ``"none"``, or RGB/RGBA
        tuple).
    fc : str or tuple[float, ...], optional
        Shorthand alias for ``facecolor``.
    edgecolor : str or tuple[float, ...], optional
        Border stroke color.
    ec : str or tuple[float, ...], optional
        Shorthand alias for ``edgecolor``.
    color : str or tuple[float, ...], optional
        Convenience color setting both ``facecolor`` and ``edgecolor`` when
        either is unset.
    linewidth : float, optional
        Border stroke width in points.
    lw : float, optional
        Shorthand alias for ``linewidth``.
    linestyle : str or tuple, optional
        Border dash pattern (for example ``"-"``, ``"--"``, ``":"``, ``"-."``).
    ls : str or tuple, optional
        Shorthand alias for ``linestyle``.
    alpha : float, optional
        Opacity in ``[0.0, 1.0]``.
    hatch : str, optional
        Fill hatch pattern string (for example ``"//"``, ``"xx"``, ``".."``).
    fill : bool, default: True
        Whether to fill the patch interior.
    label : str, optional
        Legend label associated with the patch when drawn on an ``Axes``.
    zorder : float, optional
        Drawing layer order (defaults to ``1.0``).
    transform : Any, optional
        Optional coordinate transform (such as ``ax.transAxes`` or
        ``ax.get_xaxis_transform()``). Defaults to data coordinates.
    visible : bool, default: True
        Whether the patch is rendered.
    **extra_kwargs : Any
        Additional Matplotlib-compatible artist attributes preserved on the
        patch instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 10.0, 120)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(x, np.sin(x))
    >>> patch = plt.Rectangle((2.0, -0.8), 3.0, 1.6, facecolor="#4c78a8", edgecolor="#1f2937", alpha=0.28, label="ROI")
    >>> ax.add_patch(patch)
    >>> ax.format(xlabel="Position ($x$, mm)", ylabel="Signal ($y$)")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        *,
        facecolor: Any = None,
        fc: Any = None,
        edgecolor: Any = None,
        ec: Any = None,
        color: Any = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: Any = None,
        ls: Any = None,
        alpha: float | None = None,
        hatch: str | None = None,
        fill: bool = True,
        label: str | None = None,
        zorder: float | None = None,
        transform: Any = None,
        visible: bool = True,
        **extra_kwargs: Any,
    ) -> None:
        if facecolor is None and fc is not None:
            facecolor = fc
        if edgecolor is None and ec is not None:
            edgecolor = ec
        if color is not None:
            if facecolor is None:
                facecolor = color
            if edgecolor is None:
                edgecolor = color
        if linewidth is None and lw is not None:
            linewidth = lw
        if linestyle is None and ls is not None:
            linestyle = ls

        self._facecolor: Any = facecolor
        self._edgecolor: Any = edgecolor
        self._linewidth: float | None = None if linewidth is None else float(linewidth)
        self._linestyle: Any = linestyle
        self._alpha: float | None = None if alpha is None else float(alpha)
        self._hatch: str | None = hatch
        self._fill: bool = bool(fill)
        self._label: str = "" if label is None else str(label)
        self._zorder: float | None = 1.0 if zorder is None else float(zorder)
        self._transform: Any = transform
        self._visible: bool = bool(visible)
        self._extra_kwargs: dict[str, Any] = dict(extra_kwargs)

    # Getters / setters -----------------------------------------------------

    def get_facecolor(self) -> Any:
        """Return the interior fill color specification.

        Returns
        -------
        Any
            Configured facecolor (color string, tuple, or ``None``).
        """
        return self._facecolor

    def set_facecolor(self, color: Any) -> None:
        """Set the interior fill color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New fill color specification (hex, named color, RGBA tuple, or ``None``).
        """
        self._facecolor = color

    set_fc = set_facecolor

    def get_edgecolor(self) -> Any:
        """Return the border stroke color specification.

        Returns
        -------
        Any
            Configured edgecolor (color string, tuple, or ``None``).
        """
        return self._edgecolor

    def set_edgecolor(self, color: Any) -> None:
        """Set the border stroke color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New edge color specification (hex, named color, RGBA tuple, or ``None``).
        """
        self._edgecolor = color

    set_ec = set_edgecolor

    def set_color(self, color: Any) -> None:
        """Set both interior ``facecolor`` and border ``edgecolor`` simultaneously.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            Color specification applied to both fill and stroke.
        """
        self._facecolor = color
        self._edgecolor = color

    def get_linewidth(self) -> float | None:
        """Return the border stroke width in points, or ``None`` if default.

        Returns
        -------
        float or None
            Line width in points.
        """
        return self._linewidth

    def set_linewidth(self, lw: float | None) -> None:
        """Set the border stroke width in points.

        Parameters
        ----------
        lw : float or None
            Stroke width in points (or ``None`` to use the theme default).
        """
        self._linewidth = None if lw is None else float(lw)

    set_lw = set_linewidth

    def get_linestyle(self) -> Any:
        """Return the border line dash style specification.

        Returns
        -------
        Any
            Configured linestyle (string, dash tuple, or ``None``).
        """
        return self._linestyle

    def set_linestyle(self, ls: Any) -> None:
        """Set the border line dash style specification.

        Parameters
        ----------
        ls : str, tuple, or None
            Line style string (``"-"``, ``"--"``, ``":"``, ``"-."``, ``"none"``)
            or Matplotlib dash tuple.
        """
        self._linestyle = ls

    set_ls = set_linestyle

    def get_alpha(self) -> float | None:
        """Return the patch opacity in ``[0.0, 1.0]``, or ``None``.

        Returns
        -------
        float or None
            Opacity factor.
        """
        return self._alpha

    def set_alpha(self, alpha: float | None) -> None:
        """Set the patch opacity in ``[0.0, 1.0]``.

        Parameters
        ----------
        alpha : float or None
            Opacity value in ``[0.0, 1.0]``, or ``None`` for opaque default.
        """
        self._alpha = None if alpha is None else float(alpha)

    def get_hatch(self) -> str | None:
        """Return the hatch pattern string, or ``None``.

        Returns
        -------
        str or None
            Configured hatch pattern string.
        """
        return self._hatch

    def set_hatch(self, hatch: str | None) -> None:
        """Set the interior hatch pattern string.

        Parameters
        ----------
        hatch : str or None
            Hatch pattern using ``/``, ``\\``, ``x``, ``+``, ``-``, ``|``,
            ``.``, ``o``, or ``None`` to disable hatching.
        """
        self._hatch = hatch

    def get_fill(self) -> bool:
        """Return whether the patch interior is filled.

        Returns
        -------
        bool
            ``True`` when filled, ``False`` for outline-only rendering.
        """
        return self._fill

    def set_fill(self, fill: bool) -> None:
        """Enable or disable interior fill rendering.

        Parameters
        ----------
        fill : bool
            ``True`` to fill the interior; ``False`` to stroke outline only.
        """
        self._fill = bool(fill)

    def get_label(self) -> str:
        """Return the legend label string attached to this patch.

        Returns
        -------
        str
            Legend label string (``""`` if unlabeled).
        """
        return self._label

    def set_label(self, label: Any) -> None:
        """Set the legend label string for this patch.

        Parameters
        ----------
        label : Any
            Legend label value (converted to ``str``, or ``""`` when ``None``).
        """
        self._label = "" if label is None else str(label)

    def get_zorder(self) -> float | None:
        """Return the drawing layer ``zorder`` of this patch.

        Returns
        -------
        float or None
            Layer priority (higher values render on top).
        """
        return self._zorder

    def set_zorder(self, zorder: float | None) -> None:
        """Set the drawing layer ``zorder`` of this patch.

        Parameters
        ----------
        zorder : float or None
            Numeric drawing layer order (rounded to integer layer in Rust).
        """
        self._zorder = None if zorder is None else float(zorder)

    def get_transform(self) -> Any:
        """Return the coordinate transform associated with this patch.

        Returns
        -------
        Any
            Transform object (such as ``ax.transAxes``) or ``None`` for data space.
        """
        return self._transform

    def set_transform(self, transform: Any) -> None:
        """Set the coordinate transform used when rendering this patch.

        Parameters
        ----------
        transform : Any
            Plotato transform proxy (for example ``ax.transAxes`` or
            ``ax.get_xaxis_transform()``), custom transform, or ``None``.
        """
        self._transform = transform

    def get_visible(self) -> bool:
        """Return whether this patch is visible when drawn.

        Returns
        -------
        bool
            ``True`` if rendered, ``False`` if hidden.
        """
        return self._visible

    def set_visible(self, visible: bool) -> None:
        """Set visibility of this patch.

        Parameters
        ----------
        visible : bool
            ``True`` to render the patch, ``False`` to suppress it.
        """
        self._visible = bool(visible)

    def set(self, **kwargs: Any) -> None:
        """Apply multiple property setters via ``set_<key>(val)``.

        Parameters
        ----------
        **kwargs : Any
            Property name-value pairs dispatched to ``self.set_<key>(val)``
            when available, or assigned directly via ``setattr``.
        """
        for key, val in kwargs.items():
            setter = getattr(self, f"set_{key}", None)
            if callable(setter):
                setter(val)
            else:
                setattr(self, key, val)


class Rectangle(Patch):
    """Axis-aligned or rotated rectangle patch anchored at lower-left corner ``xy``.

    Parameters
    ----------
    xy : tuple[float, float]
        Anchor corner ``(x, y)`` (bottom-left before rotation).
    width : float
        Horizontal extent of the rectangle in data or transformed coordinates.
    height : float
        Vertical extent of the rectangle.
    angle : float, default: 0.0
        Counter-clockwise rotation angle in degrees around ``rotation_point``.
    rotation_point : {"xy", "center"} or tuple[float, float], default: "xy"
        Pivot point for rotation: ``"xy"`` (anchor corner), ``"center"``
        (rectangle midpoint), or an explicit ``(rx, ry)`` coordinate pair.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 24.0, 180)
    >>> signal = 1.0 + 0.6 * np.sin(2.0 * np.pi * t / 12.0) + 0.4 * np.exp(-((t - 15.0) / 1.8) ** 2)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> ax.plot(t, signal, color="#1f77b4")
    >>> ax.add_patch(plt.Rectangle((12.5, 0.2), 5.0, 1.8, facecolor="#f59e0b", alpha=0.22, edgecolor="#b45309", label="Stimulus window"))
    >>> ax.format(xlabel="Time ($t$, h)", ylabel="Response ($R$)", title="Highlighted Event Window")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        angle: float = 0.0,
        rotation_point: str | tuple[float, float] = "xy",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._x0: float = float(xy[0])
        self._y0: float = float(xy[1])
        self._width: float = float(width)
        self._height: float = float(height)
        self._angle: float = float(angle)
        self.rotation_point: str | tuple[float, float] = rotation_point

    @property
    def xy(self) -> tuple[float, float]:
        """Anchor corner ``(x, y)`` of the rectangle."""
        return (self._x0, self._y0)

    @xy.setter
    def xy(self, value: tuple[float, float]) -> None:
        self._x0 = float(value[0])
        self._y0 = float(value[1])

    def get_xy(self) -> tuple[float, float]:
        """Return the rectangle anchor corner ``(x, y)``.

        Returns
        -------
        tuple[float, float]
            Lower-left corner coordinates ``(x, y)``.
        """
        return (self._x0, self._y0)

    def set_xy(self, xy: tuple[float, float]) -> None:
        """Set the rectangle anchor corner ``(x, y)``.

        Parameters
        ----------
        xy : tuple[float, float]
            New anchor corner coordinates ``(x, y)``.
        """
        self.xy = xy

    def get_x(self) -> float:
        """Return the x-coordinate of the rectangle anchor corner.

        Returns
        -------
        float
            Lower-left x-coordinate.
        """
        return self._x0

    def set_x(self, x: float) -> None:
        """Set the x-coordinate of the rectangle anchor corner.

        Parameters
        ----------
        x : float
            New lower-left x-coordinate.
        """
        self._x0 = float(x)

    def get_y(self) -> float:
        """Return the y-coordinate of the rectangle anchor corner.

        Returns
        -------
        float
            Lower-left y-coordinate.
        """
        return self._y0

    def set_y(self, y: float) -> None:
        """Set the y-coordinate of the rectangle anchor corner.

        Parameters
        ----------
        y : float
            New lower-left y-coordinate.
        """
        self._y0 = float(y)

    def get_width(self) -> float:
        """Return the rectangle width.

        Returns
        -------
        float
            Horizontal extent.
        """
        return self._width

    def set_width(self, width: float) -> None:
        """Set the rectangle width.

        Parameters
        ----------
        width : float
            New horizontal extent.
        """
        self._width = float(width)

    def get_height(self) -> float:
        """Return the rectangle height.

        Returns
        -------
        float
            Vertical extent.
        """
        return self._height

    def set_height(self, height: float) -> None:
        """Set the rectangle height.

        Parameters
        ----------
        height : float
            New vertical extent.
        """
        self._height = float(height)

    def get_angle(self) -> float:
        """Return the counter-clockwise rotation angle in degrees.

        Returns
        -------
        float
            Rotation angle in degrees.
        """
        return self._angle

    def set_angle(self, angle: float) -> None:
        """Set the counter-clockwise rotation angle in degrees.

        Parameters
        ----------
        angle : float
            New rotation angle in degrees.
        """
        self._angle = float(angle)

    def get_corners(self) -> list[tuple[float, float]]:
        """Return the four corner coordinates ``[(x, y), ...]`` after rotation.

        Returns
        -------
        list[tuple[float, float]]
            Four counter-clockwise corner points incorporating ``angle`` and
            ``rotation_point``.
        """
        x0, y0 = self._x0, self._y0
        w, h = self._width, self._height
        pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        if abs(self._angle % 360.0) <= 1e-12:
            return pts
        if self.rotation_point == "center":
            rx, ry = x0 + 0.5 * w, y0 + 0.5 * h
        elif isinstance(self.rotation_point, (tuple, list)):
            rx, ry = float(self.rotation_point[0]), float(self.rotation_point[1])
        else:
            rx, ry = x0, y0
        rad = math.radians(self._angle)
        ca, sa = math.cos(rad), math.sin(rad)
        return [
            (rx + (px - rx) * ca - (py - ry) * sa, ry + (px - rx) * sa + (py - ry) * ca)
            for px, py in pts
        ]


class Circle(Patch):
    """Circle patch centered at ``xy`` with radius ``radius``.

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)``.
    radius : float, default: 5.0
        Circle radius in data or transformed coordinates.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> x = rng.normal(0.0, 0.8, 120)
    >>> y = rng.normal(0.0, 0.8, 120)
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.scatter(x, y, s=14, alpha=0.6)
    >>> ax.add_patch(plt.Circle((0.0, 0.0), radius=1.6, fill=False, edgecolor="#dc2626", linewidth=1.6, linestyle="--"))
    >>> ax.format(aspect=1.0, xlabel="Offset ($x$, mm)", ylabel="Offset ($y$, mm)", title="Beam Aperture Ring")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        radius: float = 5.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._center: tuple[float, float] = (float(xy[0]), float(xy[1]))
        self._radius: float = float(radius)

    @property
    def center(self) -> tuple[float, float]:
        """Center coordinates ``(cx, cy)`` of the circle."""
        return self._center

    @center.setter
    def center(self, xy: tuple[float, float]) -> None:
        self._center = (float(xy[0]), float(xy[1]))

    @property
    def radius(self) -> float:
        """Radius of the circle."""
        return self._radius

    @radius.setter
    def radius(self, radius: float) -> None:
        self._radius = float(radius)

    def get_center(self) -> tuple[float, float]:
        """Return the circle center ``(cx, cy)``.

        Returns
        -------
        tuple[float, float]
            Center coordinates.
        """
        return self._center

    def set_center(self, xy: tuple[float, float]) -> None:
        """Set the circle center ``(cx, cy)``.

        Parameters
        ----------
        xy : tuple[float, float]
            New center coordinates ``(cx, cy)``.
        """
        self.center = xy

    def get_radius(self) -> float:
        """Return the circle radius.

        Returns
        -------
        float
            Circle radius.
        """
        return self._radius

    def set_radius(self, radius: float) -> None:
        """Set the circle radius.

        Parameters
        ----------
        radius : float
            New circle radius.
        """
        self.radius = radius


class Ellipse(Patch):
    """Ellipse patch centered at ``xy`` with total ``width``, ``height``, and ``angle`` (degrees).

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)``.
    width : float
        Total length of the horizontal axis (2 * semi-major/minor x-radius).
    height : float
        Total length of the vertical axis (2 * semi-major/minor y-radius).
    angle : float, default: 0.0
        Counter-clockwise rotation angle in degrees.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(11)
    >>> cov = np.array([[1.4, 0.75], [0.75, 0.8]])
    >>> pts = rng.multivariate_normal([1.0, 2.0], cov, size=150)
    >>> fig, ax = plt.subplots(refwidth=3.5)
    >>> ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.55)
    >>> ax.add_patch(plt.Ellipse((1.0, 2.0), width=4.8, height=2.2, angle=32.0, facecolor="#2563eb", alpha=0.18, edgecolor="#1d4ed8", linewidth=1.4))
    >>> ax.format(xlabel="Feature ($x_1$)", ylabel="Feature ($x_2$)", title="Covariance Confidence Ellipse")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        angle: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._center: tuple[float, float] = (float(xy[0]), float(xy[1]))
        self._width: float = float(width)
        self._height: float = float(height)
        self._angle: float = float(angle)

    @property
    def center(self) -> tuple[float, float]:
        """Center coordinates ``(cx, cy)`` of the ellipse."""
        return self._center

    @center.setter
    def center(self, xy: tuple[float, float]) -> None:
        self._center = (float(xy[0]), float(xy[1]))

    @property
    def width(self) -> float:
        """Total horizontal axis length of the ellipse."""
        return self._width

    @width.setter
    def width(self, width: float) -> None:
        self._width = float(width)

    @property
    def height(self) -> float:
        """Total vertical axis length of the ellipse."""
        return self._height

    @height.setter
    def height(self, height: float) -> None:
        self._height = float(height)

    @property
    def angle(self) -> float:
        """Counter-clockwise rotation angle in degrees."""
        return self._angle

    @angle.setter
    def angle(self, angle: float) -> None:
        self._angle = float(angle)

    def get_center(self) -> tuple[float, float]:
        """Return the ellipse center ``(cx, cy)``.

        Returns
        -------
        tuple[float, float]
            Center coordinates.
        """
        return self._center

    def set_center(self, xy: tuple[float, float]) -> None:
        """Set the ellipse center ``(cx, cy)``.

        Parameters
        ----------
        xy : tuple[float, float]
            New center coordinates ``(cx, cy)``.
        """
        self.center = xy

    def get_width(self) -> float:
        """Return the total horizontal axis length of the ellipse.

        Returns
        -------
        float
            Ellipse width.
        """
        return self._width

    def set_width(self, width: float) -> None:
        """Set the total horizontal axis length of the ellipse.

        Parameters
        ----------
        width : float
            New ellipse width.
        """
        self.width = width

    def get_height(self) -> float:
        """Return the total vertical axis length of the ellipse.

        Returns
        -------
        float
            Ellipse height.
        """
        return self._height

    def set_height(self, height: float) -> None:
        """Set the total vertical axis length of the ellipse.

        Parameters
        ----------
        height : float
            New ellipse height.
        """
        self.height = height

    def get_angle(self) -> float:
        """Return the counter-clockwise rotation angle in degrees.

        Returns
        -------
        float
            Rotation angle in degrees.
        """
        return self._angle

    def set_angle(self, angle: float) -> None:
        """Set the counter-clockwise rotation angle in degrees.

        Parameters
        ----------
        angle : float
            New rotation angle in degrees.
        """
        self.angle = angle


class Polygon(Patch):
    """General closed or open polygon patch defined by ``xy`` vertices.

    Parameters
    ----------
    xy : Sequence[Sequence[float]] or numpy.ndarray
        Array-like of shape ``(N, 2)`` containing ordered ``(x, y)`` polygon
        vertices.
    closed : bool, default: True
        If ``True``, connect the last vertex back to the first to form a closed
        polygon; if ``False``, render as an open polyline.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> hull = np.array([[0.5, 0.4], [2.8, 0.9], [3.6, 2.7], [1.9, 3.4], [0.2, 1.8]])
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.Polygon(hull, closed=True, facecolor="#10b981", alpha=0.28, edgecolor="#047857", linewidth=1.6))
    >>> ax.scatter(hull[:, 0], hull[:, 1], color="#047857", s=24)
    >>> ax.format(xlim=(-0.2, 4.0), ylim=(0.0, 3.8), xlabel="East ($x$, km)", ylabel="North ($y$, km)", title="Survey Convex Hull")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: Sequence[Sequence[float]] | np.ndarray,
        *,
        closed: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._xy: np.ndarray = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        self._closed: bool = bool(closed)

    def get_xy(self) -> np.ndarray:
        """Return a copy of the ``(N, 2)`` polygon vertex array.

        Returns
        -------
        numpy.ndarray
            ``float64`` array of shape ``(N, 2)`` holding ``(x, y)`` vertices.
        """
        return self._xy.copy()

    def set_xy(self, xy: Sequence[Sequence[float]] | np.ndarray) -> None:
        """Replace the polygon vertices with a new ``(N, 2)`` sequence or array.

        Parameters
        ----------
        xy : Sequence[Sequence[float]] or numpy.ndarray
            Vertex coordinates reshaped to ``(-1, 2)``.
        """
        self._xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)

    def get_closed(self) -> bool:
        """Return whether the polygon closes its last vertex back to the first.

        Returns
        -------
        bool
            ``True`` if closed, ``False`` if open.
        """
        return self._closed

    def set_closed(self, closed: bool) -> None:
        """Set whether the polygon is closed or open.

        Parameters
        ----------
        closed : bool
            ``True`` for a closed polygon, ``False`` for an open polyline.
        """
        self._closed = bool(closed)


class RegularPolygon(Patch):
    """Regular ``numVertices``-gon patch centered at ``xy`` with ``radius`` and ``orientation`` (rad).

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)`` of the regular polygon.
    numVertices : int
        Number of polygon sides/vertices (clamped to ``>= 3``).
    radius : float, default: 5.0
        Circumradius from ``xy`` to each vertex.
    orientation : float, default: 0.0
        Counter-clockwise rotation offset in radians (``0.0`` places the first
        vertex pointing straight up along ``+y``).
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.RegularPolygon((0.0, 0.0), numVertices=6, radius=1.2, facecolor="#6366f1", alpha=0.35, edgecolor="#3730a3", linewidth=1.6))
    >>> ax.format(xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect=1.0, xlabel="Lattice ($x$, A)", ylabel="Lattice ($y$, A)", title="Hexagonal Wigner-Seitz Cell")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        numVertices: int,
        *,
        radius: float = 5.0,
        orientation: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.xy: tuple[float, float] = (float(xy[0]), float(xy[1]))
        self.numVertices: int = max(3, int(numVertices))
        self.radius: float = float(radius)
        self.orientation: float = float(orientation)

    def get_verts(self) -> list[tuple[float, float]]:
        """Compute the ``numVertices`` counter-clockwise perimeter vertices.

        Returns
        -------
        list[tuple[float, float]]
            Ordered ``(x, y)`` coordinates of all polygon vertices.
        """
        cx, cy = self.xy
        n = self.numVertices
        r = self.radius
        base = 0.5 * math.pi + self.orientation
        step = 2.0 * math.pi / n
        return [
            (cx + r * math.cos(base + k * step), cy + r * math.sin(base + k * step))
            for k in range(n)
        ]


class Wedge(Patch):
    """Circular sector or annular ring wedge from ``theta1`` to ``theta2`` (degrees).

    Parameters
    ----------
    center : tuple[float, float]
        Center coordinates ``(cx, cy)`` of the circular sector.
    r : float
        Outer radius of the wedge.
    theta1 : float
        Starting angle in degrees measured counter-clockwise from ``+x``.
    theta2 : float
        Ending angle in degrees measured counter-clockwise from ``+x``.
    width : float, optional
        Optional radial thickness creating an annular ring sector spanning
        ``[r - width, r]`` when ``0 < width < r``. When ``None``, draws a full
        pie wedge meeting at ``center``.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.Wedge((0.0, 0.0), r=1.5, theta1=15.0, theta2=135.0, width=0.55, facecolor="#0ea5e9", alpha=0.55, edgecolor="#0369a1", linewidth=1.4))
    >>> ax.add_patch(plt.Wedge((0.0, 0.0), r=1.5, theta1=135.0, theta2=280.0, width=0.55, facecolor="#f97316", alpha=0.55, edgecolor="#c2410c", linewidth=1.4))
    >>> ax.format(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect=1.0, xlabel="East ($x$, km)", ylabel="North ($y$, km)", title="Radar Sweep Sectors")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        center: tuple[float, float],
        r: float,
        theta1: float,
        theta2: float,
        *,
        width: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.center: tuple[float, float] = (float(center[0]), float(center[1]))
        self.r: float = float(r)
        self.theta1: float = float(theta1)
        self.theta2: float = float(theta2)
        self.width: float | None = None if width is None else float(width)

    def get_center(self) -> tuple[float, float]:
        """Return the wedge center ``(cx, cy)``.

        Returns
        -------
        tuple[float, float]
            Center coordinates.
        """
        return self.center

    def set_center(self, center: tuple[float, float]) -> None:
        """Set the wedge center ``(cx, cy)``.

        Parameters
        ----------
        center : tuple[float, float]
            New center coordinates ``(cx, cy)``.
        """
        self.center = (float(center[0]), float(center[1]))

    def set_radius(self, r: float) -> None:
        """Set the outer radius of the wedge.

        Parameters
        ----------
        r : float
            New outer radius.
        """
        self.r = float(r)

    def set_theta1(self, theta1: float) -> None:
        """Set the starting angle ``theta1`` in degrees.

        Parameters
        ----------
        theta1 : float
            New start angle in degrees.
        """
        self.theta1 = float(theta1)

    def set_theta2(self, theta2: float) -> None:
        """Set the ending angle ``theta2`` in degrees.

        Parameters
        ----------
        theta2 : float
            New end angle in degrees.
        """
        self.theta2 = float(theta2)

    def set_width(self, width: float | None) -> None:
        """Set the annular ring thickness (or ``None`` for a full sector).

        Parameters
        ----------
        width : float or None
            Radial band width, or ``None`` for a solid wedge from the center.
        """
        self.width = None if width is None else float(width)

    def get_verts(self) -> list[tuple[float, float]]:
        """Compute polygon vertices approximating the wedge or annular sector.

        Returns
        -------
        list[tuple[float, float]]
            Ordered ``(x, y)`` vertices along the wedge boundary.
        """
        return _wedge_vertices(
            self.center[0],
            self.center[1],
            self.r,
            self.theta1,
            self.theta2,
            width=self.width,
        )


class Arc(Ellipse):
    """Open stroked elliptical arc from ``theta1`` to ``theta2`` (degrees).

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)`` of the underlying ellipse.
    width : float
        Total horizontal axis length of the ellipse.
    height : float
        Total vertical axis length of the ellipse.
    angle : float, default: 0.0
        Counter-clockwise ellipse rotation angle in degrees.
    theta1 : float, default: 0.0
        Starting arc angle in degrees.
    theta2 : float, default: 360.0
        Ending arc angle in degrees.
    **kwargs : Any
        Common ``Patch`` styling options (defaults to ``fill=False`` and
        ``edgecolor="#000000"`` when no stroke color is given).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.Arc((0.0, 0.0), width=3.0, height=2.0, angle=20.0, theta1=15.0, theta2=210.0, edgecolor="#2563eb", linewidth=2.0))
    >>> ax.format(xlim=(-2.0, 2.0), ylim=(-1.6, 1.6), aspect=1.0, xlabel="Axis ($x$)", ylabel="Axis ($y$)", title="Elliptical Orbital Arc")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        angle: float = 0.0,
        theta1: float = 0.0,
        theta2: float = 360.0,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("fill", False)
        if (
            kwargs.get("edgecolor") is None
            and kwargs.get("ec") is None
            and kwargs.get("color") is None
        ):
            kwargs["edgecolor"] = "#000000"
        super().__init__(xy, width, height, angle=angle, **kwargs)
        self.theta1: float = float(theta1)
        self.theta2: float = float(theta2)

    def get_verts(self) -> list[tuple[float, float]]:
        """Sample open polyline vertices along the elliptical arc from ``theta1`` to ``theta2``.

        Returns
        -------
        list[tuple[float, float]]
            Ordered ``(x, y)`` sample points along the arc.
        """
        return _ellipse_points(
            self._center[0],
            self._center[1],
            self._width,
            self._height,
            angle=self._angle,
            theta1=self.theta1,
            theta2=self.theta2,
            closed_full=False,
        )


class FancyBboxPatch(Patch):
    """Styled bounding-box patch supporting ``round``, ``square``, ``rarrow``, ``larrow``, ``darrow``, and ``circle``.

    Parameters
    ----------
    xy : tuple[float, float]
        Lower-left corner ``(x, y)`` of the inner unpadded box.
    width : float
        Inner box width before boxstyle padding.
    height : float
        Inner box height before boxstyle padding.
    boxstyle : str or BoxStyle, default: "round,pad=0.04,rounding_size=0.08"
        Box style specification string (for example ``"round,pad=0.1"``,
        ``"square"``, ``"rarrow"``, ``"larrow"``, ``"darrow"``, ``"circle"``)
        or duck-typed Matplotlib ``BoxStyle`` object.
    mutation_scale : float, default: 1.0
        Global scale multiplier applied to ``pad`` and ``rounding_size``.
    mutation_aspect : float, default: 1.0
        Vertical-to-horizontal scaling aspect ratio for padding and corner arcs.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.add_patch(plt.FancyBboxPatch((0.2, 0.3), 1.4, 0.5, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor="#dbeafe", edgecolor="#1d4ed8", linewidth=1.4))
    >>> ax.text(0.9, 0.55, "Encoder", ha="center", va="center")
    >>> ax.format(xlim=(0.0, 2.0), ylim=(0.0, 1.1), xlabel="Stage ($x$)", ylabel="Layer ($y$)", title="Rounded Module Box")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        boxstyle: str = "round,pad=0.04,rounding_size=0.08",
        mutation_scale: float = 1.0,
        mutation_aspect: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._x0: float = float(xy[0])
        self._y0: float = float(xy[1])
        self._width: float = float(width)
        self._height: float = float(height)
        self._boxstyle: Any = boxstyle
        self._mutation_scale: float = float(mutation_scale)
        self._mutation_aspect: float = float(mutation_aspect)

    def get_x(self) -> float:
        """Return the inner box lower-left x-coordinate.

        Returns
        -------
        float
            Lower-left x-coordinate.
        """
        return self._x0

    def set_x(self, x: float) -> None:
        """Set the inner box lower-left x-coordinate.

        Parameters
        ----------
        x : float
            New lower-left x-coordinate.
        """
        self._x0 = float(x)

    def get_y(self) -> float:
        """Return the inner box lower-left y-coordinate.

        Returns
        -------
        float
            Lower-left y-coordinate.
        """
        return self._y0

    def set_y(self, y: float) -> None:
        """Set the inner box lower-left y-coordinate.

        Parameters
        ----------
        y : float
            New lower-left y-coordinate.
        """
        self._y0 = float(y)

    def get_width(self) -> float:
        """Return the inner box width.

        Returns
        -------
        float
            Inner box width.
        """
        return self._width

    def set_width(self, width: float) -> None:
        """Set the inner box width.

        Parameters
        ----------
        width : float
            New inner box width.
        """
        self._width = float(width)

    def get_height(self) -> float:
        """Return the inner box height.

        Returns
        -------
        float
            Inner box height.
        """
        return self._height

    def set_height(self, height: float) -> None:
        """Set the inner box height.

        Parameters
        ----------
        height : float
            New inner box height.
        """
        self._height = float(height)

    def get_boxstyle(self) -> Any:
        """Return the box style specification string or object.

        Returns
        -------
        Any
            Configured boxstyle specification.
        """
        return self._boxstyle

    def set_boxstyle(self, boxstyle: Any) -> None:
        """Set the box style specification string or object.

        Parameters
        ----------
        boxstyle : str or BoxStyle
            New boxstyle specification (for example ``"round,pad=0.1"``).
        """
        self._boxstyle = boxstyle

    def get_mutation_scale(self) -> float:
        """Return the mutation scale multiplier for padding and rounding.

        Returns
        -------
        float
            Mutation scale factor.
        """
        return self._mutation_scale

    def set_mutation_scale(self, scale: float) -> None:
        """Set the mutation scale multiplier for padding and rounding.

        Parameters
        ----------
        scale : float
            New mutation scale factor.
        """
        self._mutation_scale = float(scale)

    def get_mutation_aspect(self) -> float:
        """Return the vertical-to-horizontal mutation aspect ratio.

        Returns
        -------
        float
            Mutation aspect ratio.
        """
        return self._mutation_aspect

    def set_mutation_aspect(self, aspect: float) -> None:
        """Set the vertical-to-horizontal mutation aspect ratio.

        Parameters
        ----------
        aspect : float
            New mutation aspect ratio.
        """
        self._mutation_aspect = float(aspect)

    def get_verts(self) -> list[tuple[float, float]]:
        """Compute polygon vertices for the styled bounding box.

        Returns
        -------
        list[tuple[float, float]]
            Counter-clockwise ``(x, y)`` outline vertices.
        """
        return _fancy_bbox_vertices(
            self._x0,
            self._y0,
            self._width,
            self._height,
            self._boxstyle,
            mutation_scale=self._mutation_scale,
            mutation_aspect=self._mutation_aspect,
        )


class FancyArrowPatch(Patch):
    """Straight or quadratic-Bezier curved arrow patch from ``posA`` to ``posB``.

    Parameters
    ----------
    posA : tuple[float, float]
        Start point ``(xA, yA)`` of the arrow.
    posB : tuple[float, float]
        End point ``(xB, yB)`` of the arrow.
    arrowstyle : str or ArrowStyle, default: "->"
        Arrowhead style (for example ``"->"``, ``"<-"``, ``"<->"``, ``"-|>"``,
        ``"<|-"``, ``"<|-|>"``, ``"-"``, ``"simple"``, ``"fancy"``, ``"wedge"``)
        with optional comma-separated ``head_length``/``head_width`` parameters.
    connectionstyle : str or ConnectionStyle, default: "arc3,rad=0.0"
        Shaft connection path (for example ``"arc3,rad=0.25"`` for a curved
        quadratic Bezier connector).
    mutation_scale : float, default: 1.0
        Scale factor in points multiplying ``head_length`` and ``head_width``.
    shrinkA : float, default: 0.0
        Arc-length trim in points at start point ``posA``.
    shrinkB : float, default: 0.0
        Arc-length trim in points at end point ``posB``.
    **kwargs : Any
        Common ``Patch`` styling options (``color``, ``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``label``, ``zorder``,
        ``transform``).

    Notes
    -----
    - ``mutation_scale`` defaults to ``1.0`` (matching Matplotlib). For curve
      arrow styles (``"->"``, ``"-|>"``, ``"<->"``, etc.), ``head_length`` and
      ``head_width`` are multiplied by ``mutation_scale`` in typographic points
      (with ``head_width`` as half-width on each side of the shaft).
    - ``simple``, ``fancy``, and ``wedge`` styles are approximated as filled
      triangular arrowheads scaled by ``mutation_scale``.
    - ``shrinkA`` and ``shrinkB`` default to ``0.0`` points (Matplotlib defaults
      to ``2`` points); when nonzero, endpoints are trimmed by exact arc length
      in points.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.scatter([0.5, 2.5], [0.8, 2.1], s=48, color="#1d4ed8")
    >>> arrow = plt.FancyArrowPatch((0.5, 0.8), (2.5, 2.1), arrowstyle="-|>", connectionstyle="arc3,rad=0.22", mutation_scale=14.0, shrinkA=6.0, shrinkB=6.0, color="#dc2626", linewidth=1.6)
    >>> ax.add_patch(arrow)
    >>> ax.format(xlim=(0.0, 3.0), ylim=(0.0, 2.8), xlabel="State ($x$)", ylabel="Energy ($E$, eV)", title="Curved Transition Arrow")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        posA: tuple[float, float],
        posB: tuple[float, float],
        *,
        arrowstyle: str = "->",
        connectionstyle: str = "arc3,rad=0.0",
        mutation_scale: float = 1.0,
        shrinkA: float = 0.0,
        shrinkB: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._posA: tuple[float, float] = (float(posA[0]), float(posA[1]))
        self._posB: tuple[float, float] = (float(posB[0]), float(posB[1]))
        self._posA_posB: tuple[tuple[float, float], tuple[float, float]] = (
            self._posA,
            self._posB,
        )
        self._arrowstyle: Any = arrowstyle
        self._connectionstyle: Any = connectionstyle
        self._mutation_scale: float = float(mutation_scale)
        self.shrinkA: float = float(shrinkA)
        self.shrinkB: float = float(shrinkB)

    def set_positions(
        self,
        posA: tuple[float, float] | None,
        posB: tuple[float, float] | None,
    ) -> None:
        """Update the start point ``posA`` and/or end point ``posB``.

        Parameters
        ----------
        posA : tuple[float, float] or None
            New start coordinates ``(xA, yA)``, or ``None`` to keep unchanged.
        posB : tuple[float, float] or None
            New end coordinates ``(xB, yB)``, or ``None`` to keep unchanged.
        """
        if posA is not None:
            self._posA = (float(posA[0]), float(posA[1]))
        if posB is not None:
            self._posB = (float(posB[0]), float(posB[1]))
        self._posA_posB = (self._posA, self._posB)

    def get_arrowstyle(self) -> Any:
        """Return the configured arrowhead style specification.

        Returns
        -------
        Any
            Arrowstyle string or object.
        """
        return self._arrowstyle

    def set_arrowstyle(self, arrowstyle: Any) -> None:
        """Set the arrowhead style specification.

        Parameters
        ----------
        arrowstyle : str or ArrowStyle
            New arrowstyle string (for example ``"-|>"``) or style object.
        """
        self._arrowstyle = arrowstyle

    def get_connectionstyle(self) -> Any:
        """Return the configured shaft connection style specification.

        Returns
        -------
        Any
            Connectionstyle string or object.
        """
        return self._connectionstyle

    def set_connectionstyle(self, connectionstyle: Any) -> None:
        """Set the shaft connection style specification.

        Parameters
        ----------
        connectionstyle : str or ConnectionStyle
            New connectionstyle string (for example ``"arc3,rad=0.2"``) or object.
        """
        self._connectionstyle = connectionstyle

    def get_mutation_scale(self) -> float:
        """Return the arrowhead mutation scale in points.

        Returns
        -------
        float
            Mutation scale factor.
        """
        return self._mutation_scale

    def set_mutation_scale(self, scale: float) -> None:
        """Set the arrowhead mutation scale in points.

        Parameters
        ----------
        scale : float
            New mutation scale factor.
        """
        self._mutation_scale = float(scale)


class Line2D:
    """Matplotlib-compatible 2D line artist for direct addition via ``ax.add_line`` or ``ax.add_artist``.

    Parameters
    ----------
    xdata : Sequence[float] or numpy.ndarray
        1D sequence of x-coordinates.
    ydata : Sequence[float] or numpy.ndarray
        1D sequence of y-coordinates matching ``xdata``.
    color : str or tuple[float, ...], optional
        Line stroke color (and default marker color).
    c : str or tuple[float, ...], optional
        Shorthand alias for ``color``.
    linewidth : float, optional
        Line stroke width in points.
    lw : float, optional
        Shorthand alias for ``linewidth``.
    linestyle : str or tuple, optional
        Line dash style (``"-"``, ``"--"``, ``":"``, ``"-."``, ``"none"``).
    ls : str or tuple, optional
        Shorthand alias for ``linestyle``.
    marker : str, optional
        Marker glyph drawn at each vertex (for example ``"o"``, ``"s"``, ``"^"``).
    markersize : float, optional
        Marker size in points.
    ms : float, optional
        Shorthand alias for ``markersize``.
    markerfacecolor : str or tuple[float, ...], optional
        Marker interior fill color.
    mfc : str or tuple[float, ...], optional
        Shorthand alias for ``markerfacecolor``.
    markeredgecolor : str or tuple[float, ...], optional
        Marker outline color.
    mec : str or tuple[float, ...], optional
        Shorthand alias for ``markeredgecolor``.
    markeredgewidth : float, optional
        Marker outline width in points.
    mew : float, optional
        Shorthand alias for ``markeredgewidth``.
    drawstyle : {"default", "steps", "steps-pre", "steps-mid", "steps-post"}, optional
        Interpolation style connecting consecutive vertices.
    ds : str, optional
        Shorthand alias for ``drawstyle``.
    alpha : float, optional
        Opacity in ``[0.0, 1.0]`` (defaults to ``1.0``).
    label : str, optional
        Legend label string.
    zorder : float, optional
        Drawing layer priority (defaults to ``2.0``).
    transform : Any, optional
        Optional coordinate transform proxy (defaults to data coordinates).
    visible : bool, default: True
        Whether the line artist is rendered.
    **extra_kwargs : Any
        Additional Matplotlib-compatible artist attributes preserved on the
        instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0 * np.pi, 80)
    >>> y = np.sin(x) * np.exp(-0.12 * x)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> line = plt.Line2D(x, y, color="#0f766e", linewidth=1.8, marker="o", markersize=3.5, label="Damped wave")
    >>> ax.add_line(line)
    >>> ax.format(xlabel="Phase ($t$, rad)", ylabel="Amplitude ($A$)", title="Explicit Line2D Artist")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xdata: Sequence[float] | np.ndarray,
        ydata: Sequence[float] | np.ndarray,
        *,
        color: Any = None,
        c: Any = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: Any = None,
        ls: Any = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        markerfacecolor: Any = None,
        mfc: Any = None,
        markeredgecolor: Any = None,
        mec: Any = None,
        markeredgewidth: float | None = None,
        mew: float | None = None,
        drawstyle: str | None = None,
        ds: str | None = None,
        alpha: float | None = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        transform: Any = None,
        visible: bool = True,
        **extra_kwargs: Any,
    ) -> None:
        if color is None and c is not None:
            color = c
        if linewidth is None and lw is not None:
            linewidth = lw
        if linestyle is None and ls is not None:
            linestyle = ls
        if markersize is None and ms is not None:
            markersize = ms
        if markerfacecolor is None and mfc is not None:
            markerfacecolor = mfc
        if markeredgecolor is None and mec is not None:
            markeredgecolor = mec
        if markeredgewidth is None and mew is not None:
            markeredgewidth = mew
        if drawstyle is None and ds is not None:
            drawstyle = ds

        self._xdata: np.ndarray = np.asarray(xdata, dtype=np.float64).ravel()
        self._ydata: np.ndarray = np.asarray(ydata, dtype=np.float64).ravel()
        self._color: Any = color
        self._linewidth: float | None = None if linewidth is None else float(linewidth)
        self._linestyle: Any = linestyle
        self._marker: str | None = marker
        self._markersize: float | None = (
            None if markersize is None else float(markersize)
        )
        self._markerfacecolor: Any = markerfacecolor
        self._markeredgecolor: Any = markeredgecolor
        self._markeredgewidth: float | None = (
            None if markeredgewidth is None else float(markeredgewidth)
        )
        self._drawstyle: str | None = drawstyle
        self._alpha: float | None = None if alpha is None else float(alpha)
        self._label: str = "" if label is None else str(label)
        self._zorder: float | None = 2.0 if zorder is None else float(zorder)
        self._transform: Any = transform
        self._visible: bool = bool(visible)
        self._extra_kwargs: dict[str, Any] = dict(extra_kwargs)

    def get_xdata(self) -> np.ndarray:
        """Return a copy of the 1D x-coordinate array.

        Returns
        -------
        numpy.ndarray
            1D ``float64`` x-coordinate array.
        """
        return self._xdata.copy()

    def set_xdata(self, xdata: Sequence[float] | np.ndarray) -> None:
        """Replace the 1D x-coordinate array.

        Parameters
        ----------
        xdata : Sequence[float] or numpy.ndarray
            New x-coordinate values (flattened to 1D ``float64``).
        """
        self._xdata = np.asarray(xdata, dtype=np.float64).ravel()

    def get_ydata(self) -> np.ndarray:
        """Return a copy of the 1D y-coordinate array.

        Returns
        -------
        numpy.ndarray
            1D ``float64`` y-coordinate array.
        """
        return self._ydata.copy()

    def set_ydata(self, ydata: Sequence[float] | np.ndarray) -> None:
        """Replace the 1D y-coordinate array.

        Parameters
        ----------
        ydata : Sequence[float] or numpy.ndarray
            New y-coordinate values (flattened to 1D ``float64``).
        """
        self._ydata = np.asarray(ydata, dtype=np.float64).ravel()

    def get_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Return copies of both ``(xdata, ydata)`` coordinate arrays.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Pair ``(xdata, ydata)`` of 1D ``float64`` arrays.
        """
        return (self.get_xdata(), self.get_ydata())

    def set_data(
        self,
        xdata: Sequence[float] | np.ndarray,
        ydata: Sequence[float] | np.ndarray,
    ) -> None:
        """Replace both ``xdata`` and ``ydata`` coordinate arrays.

        Parameters
        ----------
        xdata : Sequence[float] or numpy.ndarray
            New x-coordinate values.
        ydata : Sequence[float] or numpy.ndarray
            New y-coordinate values.
        """
        self.set_xdata(xdata)
        self.set_ydata(ydata)

    def get_color(self) -> Any:
        """Return the line stroke color specification.

        Returns
        -------
        Any
            Configured line color (string, tuple, or ``None``).
        """
        return self._color

    def set_color(self, color: Any) -> None:
        """Set the line stroke color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New line stroke color specification (hex string, named color, RGBA tuple, or ``None``).
        """
        self._color = color

    def get_linewidth(self) -> float | None:
        """Return the line stroke width in points.

        Returns
        -------
        float or None
            Line width in points.
        """
        return self._linewidth

    def set_linewidth(self, lw: float | None) -> None:
        """Set the line stroke width in points.

        Parameters
        ----------
        lw : float or None
            Line width in points (or ``None`` for default).
        """
        self._linewidth = None if lw is None else float(lw)

    set_lw = set_linewidth

    def get_linestyle(self) -> Any:
        """Return the line dash style specification.

        Returns
        -------
        Any
            Configured linestyle (string, dash tuple, or ``None``).
        """
        return self._linestyle

    def set_linestyle(self, ls: Any) -> None:
        """Set the line dash style specification.

        Parameters
        ----------
        ls : str, tuple, or None
            Dash style string or Matplotlib dash tuple.
        """
        self._linestyle = ls

    set_ls = set_linestyle

    def get_marker(self) -> str | None:
        """Return the vertex marker symbol, or ``None``.

        Returns
        -------
        str or None
            Marker symbol string.
        """
        return self._marker

    def set_marker(self, marker: str | None) -> None:
        """Set the vertex marker symbol.

        Parameters
        ----------
        marker : str or None
            Marker glyph code (for example ``"o"``, ``"s"``, ``"^"``) or ``None``.
        """
        self._marker = marker

    def get_markersize(self) -> float | None:
        """Return the marker size in points.

        Returns
        -------
        float or None
            Marker diameter in points.
        """
        return self._markersize

    def set_markersize(self, ms: float | None) -> None:
        """Set the marker size in points.

        Parameters
        ----------
        ms : float or None
            Marker diameter in points, or ``None`` for default.
        """
        self._markersize = None if ms is None else float(ms)

    set_ms = set_markersize

    def get_markerfacecolor(self) -> Any:
        """Return the marker interior fill color specification.

        Returns
        -------
        Any
            Configured marker fill color or ``None``.
        """
        return self._markerfacecolor

    def set_markerfacecolor(self, color: Any) -> None:
        """Set the marker interior fill color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New marker face color specification (hex string, named color, RGBA tuple, or ``None``).
        """
        self._markerfacecolor = color

    get_mfc = get_markerfacecolor
    set_mfc = set_markerfacecolor

    def get_markeredgecolor(self) -> Any:
        """Return the marker outline color specification.

        Returns
        -------
        Any
            Configured marker edge color or ``None``.
        """
        return self._markeredgecolor

    def set_markeredgecolor(self, color: Any) -> None:
        """Set the marker outline color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New marker edge color specification (hex string, named color, RGBA tuple, or ``None``).
        """
        self._markeredgecolor = color

    get_mec = get_markeredgecolor
    set_mec = set_markeredgecolor

    def get_markeredgewidth(self) -> float | None:
        """Return the marker outline stroke width in points.

        Returns
        -------
        float or None
            Marker edge width in points.
        """
        return self._markeredgewidth

    def set_markeredgewidth(self, ew: float | None) -> None:
        """Set the marker outline stroke width in points.

        Parameters
        ----------
        ew : float or None
            Marker edge width in points, or ``None`` for default.
        """
        self._markeredgewidth = None if ew is None else float(ew)

    get_mew = get_markeredgewidth
    set_mew = set_markeredgewidth

    def get_drawstyle(self) -> str | None:
        """Return the line connection drawstyle.

        Returns
        -------
        str or None
            Configured drawstyle string (for example ``"steps-post"``).
        """
        return self._drawstyle

    def set_drawstyle(self, drawstyle: str | None) -> None:
        """Set the line connection drawstyle.

        Parameters
        ----------
        drawstyle : str or None
            Interpolation mode (``"default"``, ``"steps"``, ``"steps-pre"``,
            ``"steps-mid"``, ``"steps-post"``).
        """
        self._drawstyle = drawstyle

    get_ds = get_drawstyle
    set_ds = set_drawstyle

    def get_alpha(self) -> float | None:
        """Return the line opacity in ``[0.0, 1.0]``.

        Returns
        -------
        float or None
            Opacity factor.
        """
        return self._alpha

    def set_alpha(self, alpha: float | None) -> None:
        """Set the line opacity in ``[0.0, 1.0]``.

        Parameters
        ----------
        alpha : float or None
            Opacity value in ``[0.0, 1.0]``, or ``None``.
        """
        self._alpha = None if alpha is None else float(alpha)

    def get_label(self) -> str:
        """Return the legend label string attached to this line.

        Returns
        -------
        str
            Legend label string (``""`` if unlabeled).
        """
        return self._label

    def set_label(self, label: Any) -> None:
        """Set the legend label string for this line.

        Parameters
        ----------
        label : Any
            Legend label value (converted to ``str``, or ``""`` when ``None``).
        """
        self._label = "" if label is None else str(label)

    def get_zorder(self) -> float | None:
        """Return the drawing layer ``zorder`` of this line.

        Returns
        -------
        float or None
            Layer priority (defaults to ``2.0``).
        """
        return self._zorder

    def set_zorder(self, zorder: float | None) -> None:
        """Set the drawing layer ``zorder`` of this line.

        Parameters
        ----------
        zorder : float or None
            Numeric drawing layer order.
        """
        self._zorder = None if zorder is None else float(zorder)

    def get_transform(self) -> Any:
        """Return the coordinate transform associated with this line.

        Returns
        -------
        Any
            Transform proxy or ``None`` for data coordinates.
        """
        return self._transform

    def set_transform(self, transform: Any) -> None:
        """Set the coordinate transform used when rendering this line.

        Parameters
        ----------
        transform : Any
            Plotato transform proxy, custom transform, or ``None``.
        """
        self._transform = transform

    def get_visible(self) -> bool:
        """Return whether this line artist is visible when drawn.

        Returns
        -------
        bool
            ``True`` if rendered, ``False`` if hidden.
        """
        return self._visible

    def set_visible(self, visible: bool) -> None:
        """Set visibility of this line artist.

        Parameters
        ----------
        visible : bool
            ``True`` to render the line, ``False`` to suppress it.
        """
        self._visible = bool(visible)

    def set(self, **kwargs: Any) -> None:
        """Apply multiple property setters via ``set_<key>(val)``.

        Parameters
        ----------
        **kwargs : Any
            Property name-value pairs dispatched to ``self.set_<key>(val)``
            when available, or assigned directly via ``setattr``.
        """
        for key, val in kwargs.items():
            setter = getattr(self, f"set_{key}", None)
            if callable(setter):
                setter(val)
            else:
                setattr(self, key, val)


# ---------------------------------------------------------------------------
# Style extraction and low-level backend emission
# ---------------------------------------------------------------------------


def _coerce_zorder(raw_z: Any) -> int | None:
    """Normalize a patch zorder to an integer layer (matching `SeriesSpec.zorder: i32`)."""
    if raw_z is None:
        return None
    try:
        z = float(raw_z)
        if math.isfinite(z):
            return round(z)
    except (TypeError, ValueError):
        pass
    return None


def _extract_artist_transform(artist: Any) -> Any:
    """Extract a user-configured coordinate transform from a Plotato or Matplotlib artist.

    Matplotlib ``Patch`` subclasses return an unset internal transform (e.g.
    ``CompositeGenericTransform`` / ``Affine2D`` / ``IdentityTransform``) from
    ``get_transform()`` even when ``is_transform_set()`` is ``False``, and compose
    ``get_patch_transform() + get_data_transform()`` when a transform IS set.
    Prefer ``get_data_transform()`` when available and treat unset or identity
    transforms as ``None`` (data coordinates).
    """
    is_tf_set = getattr(artist, "is_transform_set", None)
    if callable(is_tf_set) and not is_tf_set():
        return None
    get_data_tf = getattr(artist, "get_data_transform", None)
    if callable(get_data_tf):
        tf = get_data_tf()
    else:
        get_tf = getattr(artist, "get_transform", None)
        tf = get_tf() if callable(get_tf) else getattr(artist, "transform", None)
    if tf is None:
        return None
    if type(tf).__name__ == "IdentityTransform":
        return None
    return tf


def _extract_patch_style(patch: Any) -> dict[str, Any]:
    """Extract normalized styling from a Plotato Patch or duck-typed Matplotlib Patch."""
    get_fill = getattr(patch, "get_fill", None)
    fill = (
        bool(get_fill()) if callable(get_fill) else bool(getattr(patch, "fill", True))
    )

    get_fc = getattr(patch, "get_facecolor", None)
    raw_fc = get_fc() if callable(get_fc) else getattr(patch, "facecolor", None)
    fc = "none" if not fill else _coerce_color(raw_fc)

    get_ec = getattr(patch, "get_edgecolor", None)
    raw_ec = get_ec() if callable(get_ec) else getattr(patch, "edgecolor", None)
    ec = _coerce_color(raw_ec)

    get_lw = getattr(patch, "get_linewidth", None)
    raw_lw = get_lw() if callable(get_lw) else getattr(patch, "linewidth", None)
    lw = None if raw_lw is None else float(raw_lw)

    get_ls = getattr(patch, "get_linestyle", None)
    raw_ls = get_ls() if callable(get_ls) else getattr(patch, "linestyle", None)
    ls = _normalize_linestyle(raw_ls)

    get_alpha = getattr(patch, "get_alpha", None)
    raw_alpha = get_alpha() if callable(get_alpha) else getattr(patch, "alpha", None)
    alpha = 1.0 if raw_alpha is None else float(np.clip(raw_alpha, 0.0, 1.0))

    # Matplotlib `Patch.get_facecolor()` and `Patch.get_edgecolor()` already fold the
    # artist's scalar `alpha` into channel 3 of their RGBA 4-tuple return values.
    # Avoid multiplying alpha a second time in the Rust backend.
    if (
        not isinstance(patch, Patch)
        and callable(getattr(patch, "is_transform_set", None))
        and isinstance(raw_fc, (tuple, list, np.ndarray))
        and len(raw_fc) == 4
        and isinstance(raw_ec, (tuple, list, np.ndarray))
        and len(raw_ec) == 4
    ):
        alpha = 1.0

    get_hatch = getattr(patch, "get_hatch", None)
    raw_hatch = get_hatch() if callable(get_hatch) else getattr(patch, "hatch", None)
    hatch = _normalize_hatch(raw_hatch)

    get_zorder = getattr(patch, "get_zorder", None)
    raw_z = get_zorder() if callable(get_zorder) else getattr(patch, "zorder", None)
    zorder = _coerce_zorder(raw_z)
    if zorder is None:
        zorder = 1

    transform = _extract_artist_transform(patch)

    if ls == "none" or (lw is not None and lw <= 0.0):
        ec = "none"
        lw = 0.0

    return {
        "fill": fill,
        "facecolor": fc,
        "edgecolor": ec,
        "linewidth": lw,
        "linestyle": ls,
        "alpha": alpha,
        "hatch": hatch,
        "zorder": zorder,
        "transform": transform,
    }


def _next_patch_idx(ax: Any) -> int | None:
    handle = getattr(ax, "_handle", None)
    if handle is None or not (
        hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json")
    ):
        return None
    try:
        import json as _json

        raw_json = (
            handle.spec_meta_json()
            if hasattr(handle, "spec_meta_json")
            else handle.to_json()
        )
        cur_spec = _json.loads(raw_json)
        ax_entry, _, _ = _find_axes_spec_and_host(cur_spec, int(ax._id))
        if ax_entry is not None and isinstance(ax_entry.get("patches"), list):
            return len(ax_entry["patches"])
    except Exception:
        return None
    return None


def _next_series_idx(ax: Any) -> int | None:
    handle = getattr(ax, "_handle", None)
    if handle is None or not (
        hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json")
    ):
        return None
    try:
        import json as _json

        raw_json = (
            handle.spec_meta_json()
            if hasattr(handle, "spec_meta_json")
            else handle.to_json()
        )
        cur_spec = _json.loads(raw_json)
        ax_entry, _, _ = _find_axes_spec_and_host(cur_spec, int(ax._id))
        if ax_entry is not None and isinstance(ax_entry.get("series"), list):
            return len(ax_entry["series"])
    except Exception:
        return None
    return None


def _register_transformed_patch_record(ax: Any, record: dict[str, Any]) -> None:
    """Attach a live non-data-transform patch/line record on ``ax`` for post-layout sync."""
    if not hasattr(ax, "_transformed_patches"):
        ax._transformed_patches = []
    ax._transformed_patches.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_transformed_patch_axes", None)
        if tracked is None:
            tracked = []
            fig._transformed_patch_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _emit_closed_polygon(
    ax: Any,
    pts: Sequence[tuple[float, float]],
    style: dict[str, Any],
    *,
    raw_pts: Sequence[tuple[float, float]] | None = None,
    exclude_from_bounds: bool = False,
) -> None:
    if len(pts) < 3:
        return
    arr = np.asarray(pts, dtype=np.float64)
    ls = style["linestyle"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    fc = style["facecolor"]
    alpha = style["alpha"]
    hatch = style["hatch"]

    dashed = (
        ls not in (None, "-", "none")
        and not _is_none_color(ec)
        and (lw is None or lw > 0.0)
    )
    patch_idx: int | None = None
    line_idx: int | None = None
    if not dashed:
        if exclude_from_bounds and raw_pts is not None:
            patch_idx = _next_patch_idx(ax)
        ax._handle.add_polygon(
            ax._id,
            arr,
            facecolor=fc,
            edgecolor=ec,
            edgewidth=lw,
            alpha=alpha,
            hatch=hatch,
            zorder=style["zorder"],
            exclude_from_bounds=exclude_from_bounds,
        )
        if exclude_from_bounds and raw_pts is not None and patch_idx is not None:
            _register_transformed_patch_record(
                ax,
                {
                    "owner_handle": getattr(ax, "_handle", None),
                    "layout_key": None,
                    "raw_pts": [(float(p[0]), float(p[1])) for p in raw_pts],
                    "transform": style["transform"],
                    "patch_idx": patch_idx,
                    "line_idx": None,
                    "closed_line": False,
                },
            )
        return

    # Non-solid edge: draw fill-only polygon (if filled/hatched) + dashed closed border.
    if not _is_none_color(fc) or hatch is not None:
        if exclude_from_bounds and raw_pts is not None:
            patch_idx = _next_patch_idx(ax)
        ax._handle.add_polygon(
            ax._id,
            arr,
            facecolor=fc,
            edgecolor="none",
            edgewidth=0.0,
            alpha=alpha,
            hatch=hatch,
            zorder=style["zorder"],
            exclude_from_bounds=exclude_from_bounds,
        )
    closed_x = np.append(arr[:, 0], arr[0, 0])
    closed_y = np.append(arr[:, 1], arr[0, 1])
    line_idx = ax._handle.add_line(
        ax._id,
        closed_x,
        closed_y,
        label=None,
        color=ec if ec is not None else "#000000",
        linewidth=lw if lw is not None else 1.0,
        linestyle=ls,
        alpha=alpha,
        zorder=style["zorder"] if style["zorder"] is not None else 1,
        exclude_from_bounds=exclude_from_bounds,
    )
    if (
        exclude_from_bounds
        and raw_pts is not None
        and (patch_idx is not None or line_idx is not None)
    ):
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": [(float(p[0]), float(p[1])) for p in raw_pts],
                "transform": style["transform"],
                "patch_idx": patch_idx,
                "line_idx": line_idx,
                "closed_line": True,
            },
        )


def _record_label(ax: Any, artist: Any) -> None:
    get_lbl = getattr(artist, "get_label", None)
    lbl = get_lbl() if callable(get_lbl) else getattr(artist, "label", None)
    if (
        isinstance(lbl, str)
        and lbl
        and not lbl.startswith("_")
        and hasattr(ax, "_labeled_handles")
        and not any(existing is artist for existing in ax._labeled_handles)
    ):
        ax._labeled_handles.append(artist)


def _record_collection(ax: Any, artist: Any, *, is_line: bool = False) -> None:
    attr = "lines" if is_line else "patches"
    container = getattr(ax, attr, None)
    if isinstance(container, list) and not any(
        existing is artist for existing in container
    ):
        container.append(artist)


def _is_visible(artist: Any) -> bool:
    get_vis = getattr(artist, "get_visible", None)
    if callable(get_vis):
        return bool(get_vis())
    return bool(getattr(artist, "visible", True))


# ---------------------------------------------------------------------------
# Per-primitive renderers
# ---------------------------------------------------------------------------


def _draw_rectangle(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    if callable(getattr(patch, "get_xy", None)):
        rx, ry = patch.get_xy()
    else:
        rx, ry = getattr(patch, "xy", (0.0, 0.0))
    w = float(
        patch.get_width()
        if callable(getattr(patch, "get_width", None))
        else getattr(patch, "width", 0.0)
    )
    h = float(
        patch.get_height()
        if callable(getattr(patch, "get_height", None))
        else getattr(patch, "height", 0.0)
    )
    angle = float(
        patch.get_angle()
        if callable(getattr(patch, "get_angle", None))
        else getattr(patch, "angle", 0.0)
    )

    ls = style["linestyle"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    dashed = (
        ls not in (None, "-", "none")
        and not _is_none_color(ec)
        and (lw is None or lw > 0.0)
    )

    needs_tf = _needs_point_transform(ax, style["transform"])
    if abs(angle % 360.0) <= 1e-12 and not dashed and not needs_tf:
        p0, p1 = _transform_points(
            ax,
            [(float(rx), float(ry)), (float(rx) + w, float(ry) + h)],
            style["transform"],
        )
        ax._handle.add_rect(
            ax._id,
            p0[0],
            p0[1],
            p1[0] - p0[0],
            p1[1] - p0[1],
            facecolor=style["facecolor"],
            edgecolor=ec,
            edgewidth=lw,
            alpha=style["alpha"],
            hatch=style["hatch"],
            zorder=style["zorder"],
        )
        return

    if isinstance(patch, Rectangle):
        raw_corners = patch.get_corners()
    elif callable(getattr(patch, "get_corners", None)):
        raw_corners = [
            (float(pt[0]), float(pt[1]))
            for pt in np.asarray(patch.get_corners(), dtype=np.float64).reshape(-1, 2)
        ]
    else:
        x0, y0 = float(rx), float(ry)
        raw_pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        if abs(angle % 360.0) > 1e-12:
            rad = math.radians(angle)
            ca, sa = math.cos(rad), math.sin(rad)
            raw_corners = [
                (
                    x0 + (px - x0) * ca - (py - y0) * sa,
                    y0 + (px - x0) * sa + (py - y0) * ca,
                )
                for px, py in raw_pts
            ]
        else:
            raw_corners = raw_pts
    corners = _transform_points(ax, raw_corners, style["transform"])
    _emit_closed_polygon(
        ax,
        corners,
        style,
        raw_pts=raw_corners if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_circle(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = (
        patch.get_center()
        if callable(getattr(patch, "get_center", None))
        else getattr(patch, "center", (0.0, 0.0))
    )
    radius = float(
        patch.get_radius()
        if callable(getattr(patch, "get_radius", None))
        else getattr(patch, "radius", 5.0)
    )
    cx, cy = float(center[0]), float(center[1])
    ls = style["linestyle"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    dashed = (
        ls not in (None, "-", "none")
        and not _is_none_color(ec)
        and (lw is None or lw > 0.0)
    )
    needs_tf = _needs_point_transform(ax, style["transform"])

    if not dashed and not needs_tf:
        ax._handle.add_circle(
            ax._id,
            cx,
            cy,
            radius,
            facecolor=style["facecolor"],
            edgecolor=ec,
            edgewidth=lw,
            alpha=style["alpha"],
            hatch=style["hatch"],
            zorder=style["zorder"],
        )
        return

    raw_pts = _ellipse_points(cx, cy, 2.0 * radius, 2.0 * radius, closed_full=True)
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_ellipse(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = (
        patch.get_center()
        if callable(getattr(patch, "get_center", None))
        else getattr(patch, "center", (0.0, 0.0))
    )
    width = float(
        patch.get_width()
        if callable(getattr(patch, "get_width", None))
        else getattr(patch, "width", 1.0)
    )
    height = float(
        patch.get_height()
        if callable(getattr(patch, "get_height", None))
        else getattr(patch, "height", 1.0)
    )
    angle = float(
        patch.get_angle()
        if callable(getattr(patch, "get_angle", None))
        else getattr(patch, "angle", 0.0)
    )
    raw_pts = _ellipse_points(
        float(center[0]),
        float(center[1]),
        width,
        height,
        angle=angle,
        closed_full=True,
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_polygon(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    raw_xy = (
        patch.get_xy()
        if callable(getattr(patch, "get_xy", None))
        else getattr(patch, "xy", [])
    )
    arr = np.asarray(raw_xy, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] < 2:
        return
    closed = bool(
        patch.get_closed()
        if callable(getattr(patch, "get_closed", None))
        else getattr(patch, "closed", True)
    )

    raw_pts = [(float(row[0]), float(row[1])) for row in arr]
    # Matplotlib Polygon.get_xy() appends the closing vertex when closed=True.
    if (
        closed
        and len(raw_pts) > 3
        and math.hypot(raw_pts[-1][0] - raw_pts[0][0], raw_pts[-1][1] - raw_pts[0][1])
        <= 1e-12
    ):
        raw_pts.pop()
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])

    if closed:
        _emit_closed_polygon(
            ax,
            pts,
            style,
            raw_pts=raw_pts if needs_tf else None,
            exclude_from_bounds=needs_tf,
        )
        return

    # Open polygon: optionally fill interior (if fill=True) and stroke open polyline.
    fc = style["facecolor"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    ls = style["linestyle"]
    alpha = style["alpha"]
    patch_idx: int | None = None
    line_idx: int | None = None
    if len(pts) >= 3 and (not _is_none_color(fc) or style["hatch"] is not None):
        if needs_tf:
            patch_idx = _next_patch_idx(ax)
        ax._handle.add_polygon(
            ax._id,
            np.asarray(pts, dtype=np.float64),
            facecolor=fc,
            edgecolor="none",
            edgewidth=0.0,
            alpha=alpha,
            hatch=style["hatch"],
            zorder=style["zorder"],
            exclude_from_bounds=needs_tf,
        )
    if not _is_none_color(ec) and ls != "none" and (lw is None or lw > 0.0):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        line_idx = ax._handle.add_line(
            ax._id,
            xs,
            ys,
            label=None,
            color=ec if ec is not None else "#000000",
            linewidth=lw if lw is not None else 1.0,
            linestyle=ls,
            alpha=alpha,
            zorder=style["zorder"] if style["zorder"] is not None else 1,
            exclude_from_bounds=needs_tf,
        )
    if needs_tf and (patch_idx is not None or line_idx is not None):
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": raw_pts,
                "transform": style["transform"],
                "patch_idx": patch_idx,
                "line_idx": line_idx,
                "closed_line": False,
            },
        )


def _draw_regular_polygon(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    if isinstance(patch, RegularPolygon):
        raw_pts = patch.get_verts()
    else:
        xy = getattr(patch, "xy", (0.0, 0.0))
        n = max(3, int(getattr(patch, "numVertices", 5)))
        r = float(getattr(patch, "radius", 5.0))
        orient = float(getattr(patch, "orientation", 0.0))
        base = 0.5 * math.pi + orient
        step = 2.0 * math.pi / n
        raw_pts = [
            (
                float(xy[0]) + r * math.cos(base + k * step),
                float(xy[1]) + r * math.sin(base + k * step),
            )
            for k in range(n)
        ]
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_wedge(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = getattr(patch, "center", (0.0, 0.0))
    r = float(getattr(patch, "r", 1.0))
    theta1 = float(getattr(patch, "theta1", 0.0))
    theta2 = float(getattr(patch, "theta2", 360.0))
    width = getattr(patch, "width", None)
    raw_pts = _wedge_vertices(
        float(center[0]),
        float(center[1]),
        r,
        theta1,
        theta2,
        width=None if width is None else float(width),
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_arc(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = (
        patch.get_center()
        if callable(getattr(patch, "get_center", None))
        else getattr(patch, "center", (0.0, 0.0))
    )
    width = float(
        patch.get_width()
        if callable(getattr(patch, "get_width", None))
        else getattr(patch, "width", 1.0)
    )
    height = float(
        patch.get_height()
        if callable(getattr(patch, "get_height", None))
        else getattr(patch, "height", 1.0)
    )
    angle = float(
        patch.get_angle()
        if callable(getattr(patch, "get_angle", None))
        else getattr(patch, "angle", 0.0)
    )
    theta1 = float(getattr(patch, "theta1", 0.0))
    theta2 = float(getattr(patch, "theta2", 360.0))

    raw_pts = _ellipse_points(
        float(center[0]),
        float(center[1]),
        width,
        height,
        angle=angle,
        theta1=theta1,
        theta2=theta2,
        closed_full=False,
        polar_angles=True,
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    if len(pts) < 2:
        return

    ec = style["edgecolor"]
    if _is_none_color(ec):
        return
    ls = style["linestyle"]
    lw = style["linewidth"]
    if ls == "none" or (lw is not None and lw <= 0.0):
        return

    line_idx = ax._handle.add_line(
        ax._id,
        [p[0] for p in pts],
        [p[1] for p in pts],
        label=None,
        color=ec if ec is not None else "#000000",
        linewidth=lw if lw is not None else 1.2,
        linestyle=ls,
        alpha=style["alpha"],
        zorder=style["zorder"],
        exclude_from_bounds=needs_tf,
    )
    if needs_tf and line_idx is not None:
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": raw_pts,
                "transform": style["transform"],
                "patch_idx": None,
                "line_idx": line_idx,
                "closed_line": False,
            },
        )


def _draw_fancy_bbox(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    x = float(
        patch.get_x()
        if callable(getattr(patch, "get_x", None))
        else getattr(patch, "_x0", 0.0)
    )
    y = float(
        patch.get_y()
        if callable(getattr(patch, "get_y", None))
        else getattr(patch, "_y0", 0.0)
    )
    w = float(
        patch.get_width()
        if callable(getattr(patch, "get_width", None))
        else getattr(patch, "_width", 1.0)
    )
    h = float(
        patch.get_height()
        if callable(getattr(patch, "get_height", None))
        else getattr(patch, "_height", 1.0)
    )
    boxstyle = (
        patch.get_boxstyle()
        if callable(getattr(patch, "get_boxstyle", None))
        else getattr(patch, "_boxstyle", "round,pad=0.04,rounding_size=0.08")
    )
    mscale = float(
        patch.get_mutation_scale()
        if callable(getattr(patch, "get_mutation_scale", None))
        else getattr(patch, "_mutation_scale", 1.0)
    )
    maspect = float(
        patch.get_mutation_aspect()
        if callable(getattr(patch, "get_mutation_aspect", None))
        else getattr(patch, "_mutation_aspect", 1.0)
    )
    raw_pts = _fancy_bbox_vertices(
        x,
        y,
        w,
        h,
        boxstyle,
        mutation_scale=mscale,
        mutation_aspect=maspect,
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _scale_forward_scalar(v: float, scale_spec: Any) -> float:
    """Forward scale transform matching `plotato-core/src/scale.rs`."""
    if not math.isfinite(v):
        return math.nan
    if scale_spec is None or scale_spec == "Linear":
        return v
    if isinstance(scale_spec, dict):
        if "Log" in scale_spec:
            base = float(scale_spec["Log"].get("base", 10.0))
            if v <= 0.0 or not (math.isfinite(base) and base > 1.0):
                return math.nan
            return math.log(v) / math.log(base)
        if "Symlog" in scale_spec:
            cfg = scale_spec["Symlog"]
            lt = max(abs(float(cfg.get("linthresh", 1.0))), 1e-12)
            ls = float(cfg.get("linscale", 1.0))
            if not (math.isfinite(ls) and ls > 0.0):
                ls = 1.0
            b = float(cfg.get("base", 10.0))
            if not (math.isfinite(b) and b > 1.0 + 1e-9):
                b = 10.0
            if abs(v) <= lt:
                return (v / lt) * ls
            sign = 1.0 if v >= 0.0 else -1.0
            return sign * (ls + math.log(abs(v) / lt) / math.log(b))
        if "Power" in scale_spec:
            cfg = scale_spec["Power"]
            g = float(cfg.get("gamma", 1.0))
            if not (math.isfinite(g) and g > 0.0):
                return v
            if cfg.get("inverse", False):
                g = 1.0 / g
            if v == 0.0:
                return 0.0
            return math.copysign(abs(v) ** g, v)
        if "Asinh" in scale_spec:
            lw = max(abs(float(scale_spec["Asinh"].get("linear_width", 1.0))), 1e-12)
            return math.asinh(v / lw)
        if "MercatorLat" in scale_spec:
            th = max(
                1.0,
                min(89.9, abs(float(scale_spec["MercatorLat"].get("thresh", 85.0)))),
            )
            clamped = min(max(v, -th), th)
            return math.log(math.tan(0.25 * math.pi + 0.5 * math.radians(clamped)))
    if scale_spec == "Logit":
        p = min(max(v, 1e-12), 1.0 - 1e-12)
        return math.log(p / (1.0 - p))
    if scale_spec == "Inverse":
        if v <= 0.0:
            return math.nan
        return -1.0 / v
    if scale_spec == "SineLat":
        clamped = min(max(v, -90.0), 90.0)
        return math.sin(math.radians(clamped))
    return v


def _scale_inverse_scalar(t: float, scale_spec: Any) -> float:
    """Inverse scale transform matching `plotato-core/src/scale.rs`."""
    if not math.isfinite(t):
        return math.nan
    if scale_spec is None or scale_spec == "Linear":
        return t
    if isinstance(scale_spec, dict):
        if "Log" in scale_spec:
            base = float(scale_spec["Log"].get("base", 10.0))
            if not (math.isfinite(base) and base > 1.0):
                return math.nan
            # Clamp exponent to avoid overflow on extreme extrapolation
            exp_clamped = min(max(t, -300.0), 300.0)
            return base**exp_clamped
        if "Symlog" in scale_spec:
            cfg = scale_spec["Symlog"]
            lt = max(abs(float(cfg.get("linthresh", 1.0))), 1e-12)
            ls = float(cfg.get("linscale", 1.0))
            if not (math.isfinite(ls) and ls > 0.0):
                ls = 1.0
            b = float(cfg.get("base", 10.0))
            if not (math.isfinite(b) and b > 1.0 + 1e-9):
                b = 10.0
            if abs(t) <= ls:
                return (t / ls) * lt
            sign = 1.0 if t >= 0.0 else -1.0
            exp_clamped = min(abs(t) - ls, 300.0)
            return sign * lt * (b**exp_clamped)
        if "Power" in scale_spec:
            cfg = scale_spec["Power"]
            g = float(cfg.get("gamma", 1.0))
            if not (math.isfinite(g) and g > 0.0):
                return t
            if not cfg.get("inverse", False):
                g = 1.0 / g
            if t == 0.0:
                return 0.0
            return math.copysign(abs(t) ** g, t)
        if "Asinh" in scale_spec:
            lw = max(abs(float(scale_spec["Asinh"].get("linear_width", 1.0))), 1e-12)
            tc = min(max(t, -50.0), 50.0)
            return lw * math.sinh(tc)
        if "MercatorLat" in scale_spec:
            tc = min(max(t, -50.0), 50.0)
            return math.degrees(2.0 * math.atan(math.exp(tc)) - 0.5 * math.pi)
    if scale_spec == "Logit":
        tc = min(max(t, -50.0), 50.0)
        return 1.0 / (1.0 + math.exp(-tc))
    if scale_spec == "Inverse":
        if t >= 0.0:
            return math.nan
        return -1.0 / t
    if scale_spec == "SineLat":
        return math.degrees(math.asin(min(max(t, -1.0), 1.0)))
    return t


from ._spec_tree import (
    find_axes_layout_with_host as _find_axes_layout_with_host,
    find_axes_spec_with_host as _find_axes_spec_and_host,
    iter_live_axes as _iter_live_axes,
)


def _extract_cartesian_transform_state(
    spec_doc: dict[str, Any],
    layout_doc: dict[str, Any],
    axes_id: int,
) -> dict[str, Any] | None:
    """Build exact plot-box, scale, bounds, and inversion metadata for `axes_id`."""
    ax_spec, host_spec, spec_tw = _find_axes_spec_and_host(spec_doc, axes_id)
    if ax_spec is None:
        return None
    proj = ax_spec.get("projection", "Cartesian2D")
    if proj != "Cartesian2D":
        return None

    ax_lay, host_lay, lay_tw = _find_axes_layout_with_host(layout_doc, axes_id)
    if ax_lay is None:
        return None

    tw_kind = lay_tw or spec_tw
    cfg = ax_spec.get("config") or {}
    host_cfg = (host_spec.get("config") or {}) if host_spec is not None else {}

    if host_lay is not None and tw_kind in ("TwinX", "TwinY"):
        pb = host_lay.get("plot_box") or {}
        own_bounds = ax_lay.get("bounds")
        if tw_kind == "TwinX":
            xb = host_lay.get("x_bounds")
            yb = own_bounds
            xscale = host_cfg.get("xscale", "Linear")
            yscale = cfg.get("yscale", "Linear")
            invert_x = bool(host_cfg.get("invert_x", False))
            invert_y = bool(cfg.get("invert_y", False))
        else:
            xb = own_bounds
            yb = host_lay.get("y_bounds")
            xscale = cfg.get("xscale", "Linear")
            yscale = host_cfg.get("yscale", "Linear")
            invert_x = bool(cfg.get("invert_x", False))
            invert_y = bool(host_cfg.get("invert_y", False))
    else:
        pb = ax_lay.get("plot_box") or {}
        xb = ax_lay.get("x_bounds")
        yb = ax_lay.get("y_bounds")
        xscale = cfg.get("xscale", "Linear")
        yscale = cfg.get("yscale", "Linear")
        invert_x = bool(cfg.get("invert_x", False))
        invert_y = bool(cfg.get("invert_y", False))

    width_pt = float(pb.get("width", 0.0))
    height_pt = float(pb.get("height", 0.0))
    if not (
        math.isfinite(width_pt)
        and width_pt > 1.0
        and math.isfinite(height_pt)
        and height_pt > 1.0
        and isinstance(xb, (list, tuple))
        and len(xb) == 2
        and isinstance(yb, (list, tuple))
        and len(yb) == 2
    ):
        return None
    x0, x1 = float(xb[0]), float(xb[1])
    y0, y1 = float(yb[0]), float(yb[1])
    fx0 = _scale_forward_scalar(x0, xscale)
    fx1 = _scale_forward_scalar(x1, xscale)
    fy0 = _scale_forward_scalar(y0, yscale)
    fy1 = _scale_forward_scalar(y1, yscale)
    if not (
        math.isfinite(fx0)
        and math.isfinite(fx1)
        and abs(fx1 - fx0) > 1e-15
        and math.isfinite(fy0)
        and math.isfinite(fy1)
        and abs(fy1 - fy0) > 1e-15
    ):
        return None

    return {
        "width_pt": width_pt,
        "height_pt": height_pt,
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "fx0": fx0,
        "fx1": fx1,
        "fy0": fy0,
        "fy1": fy1,
        "xscale": xscale,
        "yscale": yscale,
        "invert_x": invert_x,
        "invert_y": invert_y,
        "layout_key": (
            round(width_pt, 4),
            round(height_pt, 4),
            round(x0, 9),
            round(x1, 9),
            round(y0, 9),
            round(y1, 9),
            repr(xscale),
            repr(yscale),
            invert_x,
            invert_y,
        ),
    }


def _display_to_data_pt(
    px: float, py: float, state: dict[str, Any]
) -> tuple[float, float]:
    """Map display Y-up point `(px, py)` in `[0, W] x [0, H]` back to data `(xd, yd)`."""
    ux = px / state["width_pt"]
    uy = py / state["height_pt"]
    if state["invert_x"]:
        ux = 1.0 - ux
    if state["invert_y"]:
        uy = 1.0 - uy
    fx = state["fx0"] + ux * (state["fx1"] - state["fx0"])
    fy = state["fy0"] + uy * (state["fy1"] - state["fy0"])
    return (
        _scale_inverse_scalar(fx, state["xscale"]),
        _scale_inverse_scalar(fy, state["yscale"]),
    )


def _data_to_display_pt(
    xd: float,
    yd: float,
    state: dict[str, Any],
    *,
    is_axes_transform: bool = False,
    transform: Any = None,
    ax: Any = None,
) -> tuple[float, float]:
    """Map data ``(xd, yd)`` (or axes/figure/blended transform coords) to display Y-up point ``(px, py)``."""
    if transform is not None and ax is not None and not is_axes_transform:
        conv = _transform_points_with_state(ax, [(xd, yd)], transform, state=state)
        xd, yd = conv[0]
    if is_axes_transform:
        return (xd * state["width_pt"], yd * state["height_pt"])
    fx = _scale_forward_scalar(xd, state["xscale"])
    fy = _scale_forward_scalar(yd, state["yscale"])
    ux = (fx - state["fx0"]) / (state["fx1"] - state["fx0"])
    uy = (fy - state["fy0"]) / (state["fy1"] - state["fy0"])
    if state["invert_x"]:
        ux = 1.0 - ux
    if state["invert_y"]:
        uy = 1.0 - uy
    return (ux * state["width_pt"], uy * state["height_pt"])


def _compute_fancy_arrow_display_geometry(
    *,
    pos_a: tuple[float, float],
    pos_b: tuple[float, float],
    is_axes_transform: bool,
    rad: float,
    head_a: bool,
    head_b: bool,
    filled: bool,
    hl_pt: float,
    hw_half_pt: float,
    shrink_a: float,
    shrink_b: float,
    state: dict[str, Any],
    transform: Any = None,
    ax: Any = None,
) -> dict[str, Any] | None:
    """Compute signed display-point Bezier shaft, exact arc-length shrink, and arrowheads."""
    pa = _data_to_display_pt(
        pos_a[0],
        pos_a[1],
        state,
        is_axes_transform=is_axes_transform,
        transform=transform,
        ax=ax,
    )
    pb = _data_to_display_pt(
        pos_b[0],
        pos_b[1],
        state,
        is_axes_transform=is_axes_transform,
        transform=transform,
        ax=ax,
    )
    if not (
        math.isfinite(pa[0])
        and math.isfinite(pa[1])
        and math.isfinite(pb[0])
        and math.isfinite(pb[1])
    ):
        return None

    dx_pt = pb[0] - pa[0]
    dy_pt = pb[1] - pa[1]
    chord_pt = math.hypot(dx_pt, dy_pt)
    if chord_pt <= 1e-9:
        return None

    # Matplotlib `arc3,rad=...` quadratic Bezier control point in display Y-up space:
    # rad > 0 bows clockwise/downward for left-to-right arrows, and upward when reversed/inverted.
    is_curved = abs(rad) > 1e-9
    ctrl = (
        0.5 * (pa[0] + pb[0]) + rad * dy_pt,
        0.5 * (pa[1] + pb[1]) - rad * dx_pt,
    )

    if is_curved:
        n_dense = 256
        t_dense = np.linspace(0.0, 1.0, n_dense + 1)
        u_dense = 1.0 - t_dense
        xs_d = (
            u_dense * u_dense * pa[0]
            + 2.0 * u_dense * t_dense * ctrl[0]
            + t_dense * t_dense * pb[0]
        )
        ys_d = (
            u_dense * u_dense * pa[1]
            + 2.0 * u_dense * t_dense * ctrl[1]
            + t_dense * t_dense * pb[1]
        )
        seg_lens = np.hypot(np.diff(xs_d), np.diff(ys_d))
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum[-1])
        if total_len <= 1e-9:
            return None
        sa = max(0.0, shrink_a)
        sb = max(0.0, shrink_b)
        if sa + sb > 0.85 * total_len:
            sc = (0.85 * total_len) / (sa + sb)
            sa *= sc
            sb *= sc
        s_start = sa
        s_end = total_len - sb
        trimmed_len = max(0.0, s_end - s_start)
        t_start = float(np.interp(s_start, cum, t_dense))
        t_end = float(np.interp(s_end, cum, t_dense))

        def _eval_pt(t_val: float) -> tuple[float, float]:
            u_val = 1.0 - t_val
            return (
                u_val * u_val * pa[0]
                + 2.0 * u_val * t_val * ctrl[0]
                + t_val * t_val * pb[0],
                u_val * u_val * pa[1]
                + 2.0 * u_val * t_val * ctrl[1]
                + t_val * t_val * pb[1],
            )

        tip_a_pt = _eval_pt(t_start)
        tip_b_pt = _eval_pt(t_end)
        tan_b_raw = _quadratic_bezier_tangent(pa, ctrl, pb, t_end)
        tan_a_raw = _quadratic_bezier_tangent(pa, ctrl, pb, t_start)
        tan_a_raw = (-tan_a_raw[0], -tan_a_raw[1])

        # For filled heads, pull shaft ends slightly back inside the head so line caps don't poke past the tip.
        s_shaft_start = s_start + (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_a) else 0.0
        )
        s_shaft_end = s_end - (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_b) else 0.0
        )
        if s_shaft_end > s_shaft_start + 1e-6:
            ts0 = float(np.interp(s_shaft_start, cum, t_dense))
            ts1 = float(np.interp(s_shaft_end, cum, t_dense))
            shaft_pts_pt = _quadratic_bezier_points(
                pa, ctrl, pb, n=48, t_start=ts0, t_end=ts1
            )
        else:
            shaft_pts_pt = [tip_a_pt, tip_b_pt]
    else:
        total_len = chord_pt
        sa = max(0.0, shrink_a)
        sb = max(0.0, shrink_b)
        if sa + sb > 0.85 * total_len:
            sc = (0.85 * total_len) / (sa + sb)
            sa *= sc
            sb *= sc
        t_start = sa / total_len
        t_end = 1.0 - sb / total_len
        trimmed_len = max(0.0, total_len - sa - sb)
        tip_a_pt = (pa[0] + dx_pt * t_start, pa[1] + dy_pt * t_start)
        tip_b_pt = (pa[0] + dx_pt * t_end, pa[1] + dy_pt * t_end)
        tan_b_raw = (dx_pt, dy_pt)
        tan_a_raw = (-dx_pt, -dy_pt)
        # For filled heads rendered via shaft+polygon, pull shaft ends slightly back inside
        # the head so line caps/edges do not poke past the tip or paint over head fill.
        s_shaft_start = sa + (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_a) else 0.0
        )
        s_shaft_end = (total_len - sb) - (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_b) else 0.0
        )
        if s_shaft_end > s_shaft_start + 1e-6:
            ts0 = s_shaft_start / total_len
            ts1 = s_shaft_end / total_len
            shaft_a_pt = (pa[0] + dx_pt * ts0, pa[1] + dy_pt * ts0)
            shaft_b_pt = (pa[0] + dx_pt * ts1, pa[1] + dy_pt * ts1)
        else:
            shaft_a_pt = tip_a_pt
            shaft_b_pt = tip_b_pt
        nonlinear = state["xscale"] not in (None, "Linear") or state["yscale"] not in (
            None,
            "Linear",
        )
        n_seg = 16 if nonlinear else 2
        shaft_pts_pt = [
            (
                shaft_a_pt[0] + (shaft_b_pt[0] - shaft_a_pt[0]) * (i / n_seg),
                shaft_a_pt[1] + (shaft_b_pt[1] - shaft_a_pt[1]) * (i / n_seg),
            )
            for i in range(n_seg + 1)
        ]

    def _head_pts_data(
        tip_pt: tuple[float, float], tan_raw: tuple[float, float]
    ) -> list[tuple[float, float]] | None:
        mag = math.hypot(tan_raw[0], tan_raw[1])
        if mag <= 1e-12:
            return None
        ux = tan_raw[0] / mag
        uy = tan_raw[1] / mag
        px = -uy
        py = ux
        left_pt = (
            tip_pt[0] - ux * hl_pt + px * hw_half_pt,
            tip_pt[1] - uy * hl_pt + py * hw_half_pt,
        )
        right_pt = (
            tip_pt[0] - ux * hl_pt - px * hw_half_pt,
            tip_pt[1] - uy * hl_pt - py * hw_half_pt,
        )
        pts_pt = [tip_pt, left_pt, right_pt] if filled else [left_pt, tip_pt, right_pt]
        pts_d = [_display_to_data_pt(p[0], p[1], state) for p in pts_pt]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts_d):
            return None
        return pts_d

    shaft_data = [_display_to_data_pt(p[0], p[1], state) for p in shaft_pts_pt]
    shaft_data = [
        (x, y) for x, y in shaft_data if math.isfinite(x) and math.isfinite(y)
    ]
    sa_data = _display_to_data_pt(tip_a_pt[0], tip_a_pt[1], state)
    sb_data = _display_to_data_pt(tip_b_pt[0], tip_b_pt[1], state)
    mid_pt = (0.5 * (tip_a_pt[0] + tip_b_pt[0]), 0.5 * (tip_a_pt[1] + tip_b_pt[1]))
    mid_data = _display_to_data_pt(mid_pt[0], mid_pt[1], state)

    return {
        "sa_data": sa_data,
        "sb_data": sb_data,
        "mid_data": mid_data,
        "shaft_data": shaft_data,
        "head_b_data": _head_pts_data(tip_b_pt, tan_b_raw) if head_b else None,
        "head_a_data": _head_pts_data(tip_a_pt, tan_a_raw) if head_a else None,
    }


def _register_fancy_arrow_record(ax: Any, record: dict[str, Any]) -> None:
    """Attach a live `FancyArrowPatch` record on `ax` and register `ax` on its parent figure."""
    if not hasattr(ax, "_fancy_arrows"):
        ax._fancy_arrows = []
    ax._fancy_arrows.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_fancy_arrow_axes", None)
        if tracked is None:
            tracked = []
            fig._fancy_arrow_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _collect_live_figure_axes(fig: Any) -> list[Any]:
    """Return all live Axes objects currently attached to `fig`'s active handle."""
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return []
    for attr, rec_attr in (
        ("_fancy_arrow_axes", "_fancy_arrows"),
        ("_transformed_patch_axes", "_transformed_patches"),
    ):
        tracked = getattr(fig, attr, None)
        if isinstance(tracked, list):
            setattr(
                fig,
                attr,
                [
                    a
                    for a in tracked
                    if getattr(a, "_handle", None) is fig_handle
                    and getattr(a, "_figure", None) is fig
                    and getattr(a, rec_attr, None)
                ],
            )
    return _iter_live_axes(
        fig,
        extra_fig_attrs=("_fancy_arrow_axes", "_transformed_patch_axes"),
        match_handle=True,
    )


def sync_transformed_patches_in_spec(fig: Any, spec_doc: dict[str, Any]) -> bool:
    """Recompute non-data-transform patch, line, and scatter vertices against solved limits and scales.

    Updates polygon, polyline, and scatter marker coordinates in ``spec_doc``
    for artists positioned in axes, figure, or blended transform coordinates
    after autoscale and layout settle.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` owning the axes with tracked transformed artists.
    spec_doc : dict[str, Any]
        Mutable serialized figure specification dictionary updated in place.

    Returns
    -------
    bool
        ``True`` if at least one artist geometry in ``spec_doc`` changed, else
        ``False``.
    """
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    candidates = [
        a
        for a in _collect_live_figure_axes(fig)
        if getattr(a, "_transformed_patches", None)
    ]
    if not candidates:
        return False

    import copy as _copy
    import json as _json

    # If any axes has transformed Scatter series (which lack a native exclude_from_bounds
    # flag in Rust), solve layout on a clean clone with those scatter coords blanked and
    # any temporary scatter-bounds pin lifted so transformed scatter markers NEVER pollute
    # autoscale even across repeated renders or late plot() calls.
    has_scatter_recs = any(
        any(
            rec.get("owner_handle") is fig_handle and rec.get("scatter_idx") is not None
            for rec in (getattr(ax, "_transformed_patches", None) or ())
        )
        for ax in candidates
    )

    clean_spec_for_layout: dict[str, Any] | None = None
    if has_scatter_recs and hasattr(fig_handle, "clone_handle"):
        clean_spec_for_layout = _copy.deepcopy(spec_doc)
        for ax in candidates:
            if getattr(ax, "_handle", None) is not fig_handle:
                continue
            records = getattr(ax, "_transformed_patches", None) or ()
            s_recs = [
                r
                for r in records
                if r.get("owner_handle") is fig_handle
                and r.get("scatter_idx") is not None
            ]
            if not s_recs:
                continue
            c_ax_spec, _, _ = _find_axes_spec_and_host(
                clean_spec_for_layout, int(ax._id)
            )
            if c_ax_spec is None:
                continue
            c_series = c_ax_spec.get("series")
            if isinstance(c_series, list):
                for rec in s_recs:
                    s_idx = rec.get("scatter_idx")
                    if (
                        isinstance(s_idx, int)
                        and 0 <= s_idx < len(c_series)
                        and isinstance(c_series[s_idx], dict)
                        and isinstance(c_series[s_idx].get("Scatter"), dict)
                    ):
                        sc_body = c_series[s_idx]["Scatter"]
                        n_sc = len(rec.get("raw_pts") or ())
                        sc_body["x"] = [None] * n_sc
                        sc_body["y"] = [None] * n_sc
            c_cfg = c_ax_spec.get("config")
            if isinstance(c_cfg, dict):
                pin_x = getattr(ax, "_scatter_pinned_xlim", None)
                if (
                    not getattr(ax, "_user_xlim", False)
                    and pin_x is not None
                    and c_cfg.get("xlim") == pin_x
                ):
                    c_cfg["xlim"] = None
                pin_y = getattr(ax, "_scatter_pinned_ylim", None)
                if (
                    not getattr(ax, "_user_ylim", False)
                    and pin_y is not None
                    and c_cfg.get("ylim") == pin_y
                ):
                    c_cfg["ylim"] = None

    try:
        if clean_spec_for_layout is not None:
            tmp_h = fig_handle.clone_handle()
            tmp_h.restore_from_json(_json.dumps(clean_spec_for_layout))
            layout_doc = _json.loads(tmp_h.layout_json())
        else:
            layout_doc = _json.loads(fig_handle.layout_json())
    except Exception:
        return False

    dirty = False
    for ax in candidates:
        if getattr(ax, "_handle", None) is not fig_handle:
            continue
        records = getattr(ax, "_transformed_patches", None)
        if not records:
            continue
        ax_id = int(ax._id)
        spec_for_state = (
            clean_spec_for_layout if clean_spec_for_layout is not None else spec_doc
        )
        state = _extract_cartesian_transform_state(spec_for_state, layout_doc, ax_id)
        if state is None:
            continue
        ax_spec, _, _ = _find_axes_spec_and_host(spec_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        ax_lay, host_lay, _ = _find_axes_layout_with_host(layout_doc, ax_id)
        pb_ref = (
            (host_lay.get("plot_box") if host_lay is not None else None)
            or (ax_lay.get("plot_box") if ax_lay is not None else None)
            or {}
        )
        cur_key = (
            state["layout_key"],
            round(float(layout_doc.get("figure_width_pt", 0.0)), 4),
            round(float(layout_doc.get("figure_height_pt", 0.0)), 4),
            round(float(pb_ref.get("x", 0.0)), 4),
            round(float(pb_ref.get("y", 0.0)), 4),
        )

        ax_has_scatter = False
        for rec in records:
            if rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("scatter_idx") is not None:
                ax_has_scatter = True
            if rec.get("layout_key") == cur_key:
                continue
            raw_pts = rec.get("raw_pts")
            tf = rec.get("transform")
            if not raw_pts:
                continue
            pts = _transform_points_with_state(
                ax, raw_pts, tf, state=state, layout_doc=layout_doc
            )
            if not all(math.isfinite(p[0]) and math.isfinite(p[1]) for p in pts):
                continue

            p_idx = rec.get("patch_idx")
            if (
                p_idx is not None
                and isinstance(patches_list, list)
                and 0 <= p_idx < len(patches_list)
                and isinstance(patches_list[p_idx], dict)
                and isinstance(patches_list[p_idx].get("Polygon"), dict)
            ):
                poly_body = patches_list[p_idx]["Polygon"]
                poly_body["points"] = [[float(p[0]), float(p[1])] for p in pts]
                dirty = True

            l_idx = rec.get("line_idx")
            if (
                l_idx is not None
                and isinstance(series_list, list)
                and 0 <= l_idx < len(series_list)
                and isinstance(series_list[l_idx], dict)
                and isinstance(series_list[l_idx].get("Line"), dict)
            ):
                line_body = series_list[l_idx]["Line"]
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                if rec.get("closed_line") and pts:
                    xs.append(float(pts[0][0]))
                    ys.append(float(pts[0][1]))
                line_body["x"] = xs
                line_body["y"] = ys
                dirty = True

            s_idx = rec.get("scatter_idx")
            if (
                s_idx is not None
                and isinstance(series_list, list)
                and 0 <= s_idx < len(series_list)
                and isinstance(series_list[s_idx], dict)
                and isinstance(series_list[s_idx].get("Scatter"), dict)
            ):
                sc_body = series_list[s_idx]["Scatter"]
                sc_body["x"] = [float(p[0]) for p in pts]
                sc_body["y"] = [float(p[1]) for p in pts]
                dirty = True

            rec["layout_key"] = cur_key

        if ax_has_scatter:
            cfg = ax_spec.get("config")
            if isinstance(cfg, dict):
                cur_xlim = cfg.get("xlim")
                pin_x = getattr(ax, "_scatter_pinned_xlim", None)
                if not getattr(ax, "_user_xlim", False) and (
                    cur_xlim is None or (pin_x is not None and cur_xlim == pin_x)
                ):
                    clean_xlim = [float(state["x0"]), float(state["x1"])]
                    if cur_xlim != clean_xlim:
                        cfg["xlim"] = clean_xlim
                        dirty = True
                    ax._scatter_pinned_xlim = clean_xlim
                cur_ylim = cfg.get("ylim")
                pin_y = getattr(ax, "_scatter_pinned_ylim", None)
                if not getattr(ax, "_user_ylim", False) and (
                    cur_ylim is None or (pin_y is not None and cur_ylim == pin_y)
                ):
                    clean_ylim = [float(state["y0"]), float(state["y1"])]
                    if cur_ylim != clean_ylim:
                        cfg["ylim"] = clean_ylim
                        dirty = True
                    ax._scatter_pinned_ylim = clean_ylim

    return dirty


def sync_fancy_arrows_in_spec(fig: Any, spec_doc: dict[str, Any]) -> bool:
    """Recompute live ``FancyArrowPatch`` shaft, head, and endpoint geometry against the solved layout.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` owning axes with tracked ``FancyArrowPatch`` artists.
    spec_doc : dict[str, Any]
        Mutable serialized figure specification dictionary updated in place.

    Returns
    -------
    bool
        ``True`` if any arrow geometry in ``spec_doc`` was modified, else ``False``.
    """
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    candidates = [
        a for a in _collect_live_figure_axes(fig) if getattr(a, "_fancy_arrows", None)
    ]
    if not candidates:
        return False

    try:
        import json as _json

        layout_doc = _json.loads(fig_handle.layout_json())
    except Exception:
        return False

    dirty = False
    for ax in candidates:
        if getattr(ax, "_handle", None) is not fig_handle:
            continue
        records = getattr(ax, "_fancy_arrows", None)
        if not records:
            continue
        ax_id = int(ax._id)
        state = _extract_cartesian_transform_state(spec_doc, layout_doc, ax_id)
        if state is None:
            continue
        ax_spec, _, _ = _find_axes_spec_and_host(spec_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        ax_lay, host_lay, _ = _find_axes_layout_with_host(layout_doc, ax_id)
        pb_ref = (
            (host_lay.get("plot_box") if host_lay is not None else None)
            or (ax_lay.get("plot_box") if ax_lay is not None else None)
            or {}
        )
        cur_key = (
            state["layout_key"],
            round(float(layout_doc.get("figure_width_pt", 0.0)), 4),
            round(float(layout_doc.get("figure_height_pt", 0.0)), 4),
            round(float(pb_ref.get("x", 0.0)), 4),
            round(float(pb_ref.get("y", 0.0)), 4),
        )

        for rec in records:
            if rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("layout_key") == cur_key:
                continue
            geom = _compute_fancy_arrow_display_geometry(
                pos_a=rec["pos_a"],
                pos_b=rec["pos_b"],
                is_axes_transform=rec["is_axes_transform"],
                rad=rec["rad"],
                head_a=rec["head_a"],
                head_b=rec["head_b"],
                filled=rec["filled"],
                hl_pt=rec["hl_pt"],
                hw_half_pt=rec["hw_half_pt"],
                shrink_a=rec["shrink_a"],
                shrink_b=rec["shrink_b"],
                state=state,
                transform=rec.get("transform"),
                ax=ax,
            )
            if geom is None:
                continue

            if rec["mode"] == "straight_arrow":
                sa_d = geom["sa_data"]
                sb_d = geom["sb_data"]
                mid_d = geom["mid_data"]
                p_b = rec.get("arrow_b_patch_idx")
                p_a = rec.get("arrow_a_patch_idx")
                if (
                    p_b is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_b < len(patches_list)
                    and isinstance(patches_list[p_b], dict)
                    and isinstance(patches_list[p_b].get("Arrow"), dict)
                ):
                    arr_body = patches_list[p_b]["Arrow"]
                    tail = mid_d if p_a is not None else sa_d
                    if all(math.isfinite(v) for v in (*sb_d, *tail)):
                        arr_body["x"] = float(sb_d[0])
                        arr_body["y"] = float(sb_d[1])
                        arr_body["xytext"] = [float(tail[0]), float(tail[1])]
                        dirty = True
                if (
                    p_a is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_a < len(patches_list)
                    and isinstance(patches_list[p_a], dict)
                    and isinstance(patches_list[p_a].get("Arrow"), dict)
                ):
                    arr_body = patches_list[p_a]["Arrow"]
                    tail = mid_d if p_b is not None else sb_d
                    if all(math.isfinite(v) for v in (*sa_d, *tail)):
                        arr_body["x"] = float(sa_d[0])
                        arr_body["y"] = float(sa_d[1])
                        arr_body["xytext"] = [float(tail[0]), float(tail[1])]
                        dirty = True
            else:
                s_idx = rec.get("shaft_series_idx")
                shaft_d = geom["shaft_data"]
                if (
                    s_idx is not None
                    and len(shaft_d) >= 2
                    and isinstance(series_list, list)
                    and 0 <= s_idx < len(series_list)
                    and isinstance(series_list[s_idx], dict)
                    and isinstance(series_list[s_idx].get("Line"), dict)
                ):
                    line_body = series_list[s_idx]["Line"]
                    if (
                        line_body.get("bounds_override") is not None
                        or line_body.get("exclude_from_bounds") is True
                    ):
                        line_body["x"] = [float(p[0]) for p in shaft_d]
                        line_body["y"] = [float(p[1]) for p in shaft_d]
                        dirty = True

                for key_patch, key_line, head_pts in (
                    ("head_b_patch_idx", "head_b_series_idx", geom["head_b_data"]),
                    ("head_a_patch_idx", "head_a_series_idx", geom["head_a_data"]),
                ):
                    if head_pts is None or len(head_pts) < 3:
                        continue
                    p_idx = rec.get(key_patch)
                    if (
                        p_idx is not None
                        and isinstance(patches_list, list)
                        and 0 <= p_idx < len(patches_list)
                        and isinstance(patches_list[p_idx], dict)
                        and isinstance(patches_list[p_idx].get("Polygon"), dict)
                    ):
                        poly_body = patches_list[p_idx]["Polygon"]
                        if poly_body.get("exclude_from_bounds") is True:
                            poly_body["points"] = [
                                [float(p[0]), float(p[1])] for p in head_pts
                            ]
                            dirty = True
                    l_idx = rec.get(key_line)
                    if (
                        l_idx is not None
                        and isinstance(series_list, list)
                        and 0 <= l_idx < len(series_list)
                        and isinstance(series_list[l_idx], dict)
                        and isinstance(series_list[l_idx].get("Line"), dict)
                    ):
                        head_line_body = series_list[l_idx]["Line"]
                        if head_line_body.get("exclude_from_bounds") is True:
                            head_line_body["x"] = [float(p[0]) for p in head_pts]
                            head_line_body["y"] = [float(p[1]) for p in head_pts]
                            dirty = True

            rec["layout_key"] = cur_key

    return dirty


def sync_fancy_arrows_in_handle(fig: Any, spec_meta_doc: dict[str, Any]) -> bool:
    """Recompute live ``FancyArrowPatch`` geometry directly in Rust without full JSON round-trips.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` whose native Rust handle is updated in place.
    spec_meta_doc : dict[str, Any]
        Specification metadata dictionary providing axis limits, scales, and
        inversion flags.

    Returns
    -------
    bool
        ``True`` if any arrow geometry was pushed to the Rust handle, else ``False``.
    """
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    candidates = [
        a for a in _collect_live_figure_axes(fig) if getattr(a, "_fancy_arrows", None)
    ]
    if not candidates:
        return False

    try:
        import json as _json

        layout_doc = _json.loads(fig_handle.layout_json())
    except Exception:
        return False

    dirty = False
    for ax in candidates:
        if getattr(ax, "_handle", None) is not fig_handle:
            continue
        records = getattr(ax, "_fancy_arrows", None)
        if not records:
            continue
        ax_id = int(ax._id)
        state = _extract_cartesian_transform_state(spec_meta_doc, layout_doc, ax_id)
        if state is None:
            continue
        ax_spec, _, _ = _find_axes_spec_and_host(spec_meta_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        ax_lay, host_lay, _ = _find_axes_layout_with_host(layout_doc, ax_id)
        pb_ref = (
            (host_lay.get("plot_box") if host_lay is not None else None)
            or (ax_lay.get("plot_box") if ax_lay is not None else None)
            or {}
        )
        cur_key = (
            state["layout_key"],
            round(float(layout_doc.get("figure_width_pt", 0.0)), 4),
            round(float(layout_doc.get("figure_height_pt", 0.0)), 4),
            round(float(pb_ref.get("x", 0.0)), 4),
            round(float(pb_ref.get("y", 0.0)), 4),
        )

        for rec in records:
            if rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("layout_key") == cur_key:
                continue
            geom = _compute_fancy_arrow_display_geometry(
                pos_a=rec["pos_a"],
                pos_b=rec["pos_b"],
                is_axes_transform=rec["is_axes_transform"],
                rad=rec["rad"],
                head_a=rec["head_a"],
                head_b=rec["head_b"],
                filled=rec["filled"],
                hl_pt=rec["hl_pt"],
                hw_half_pt=rec["hw_half_pt"],
                shrink_a=rec["shrink_a"],
                shrink_b=rec["shrink_b"],
                state=state,
                transform=rec.get("transform"),
                ax=ax,
            )
            if geom is None:
                continue

            if rec["mode"] == "straight_arrow":
                sa_d = geom["sa_data"]
                sb_d = geom["sb_data"]
                mid_d = geom["mid_data"]
                p_b = rec.get("arrow_b_patch_idx")
                p_a = rec.get("arrow_a_patch_idx")
                if (
                    p_b is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_b < len(patches_list)
                    and isinstance(patches_list[p_b], dict)
                    and isinstance(patches_list[p_b].get("Arrow"), dict)
                ):
                    tail = mid_d if p_a is not None else sa_d
                    if all(math.isfinite(v) for v in (*sb_d, *tail)):
                        fig_handle.patch_patch_geometry(
                            ax_id,
                            int(p_b),
                            arrow_xy=(float(sb_d[0]), float(sb_d[1])),
                            arrow_xytext=(float(tail[0]), float(tail[1])),
                        )
                        dirty = True
                if (
                    p_a is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_a < len(patches_list)
                    and isinstance(patches_list[p_a], dict)
                    and isinstance(patches_list[p_a].get("Arrow"), dict)
                ):
                    tail = mid_d if p_b is not None else sb_d
                    if all(math.isfinite(v) for v in (*sa_d, *tail)):
                        fig_handle.patch_patch_geometry(
                            ax_id,
                            int(p_a),
                            arrow_xy=(float(sa_d[0]), float(sa_d[1])),
                            arrow_xytext=(float(tail[0]), float(tail[1])),
                        )
                        dirty = True
            else:
                s_idx = rec.get("shaft_series_idx")
                shaft_d = geom["shaft_data"]
                if (
                    s_idx is not None
                    and len(shaft_d) >= 2
                    and isinstance(series_list, list)
                    and 0 <= s_idx < len(series_list)
                    and isinstance(series_list[s_idx], dict)
                    and isinstance(series_list[s_idx].get("Line"), dict)
                ):
                    line_body = series_list[s_idx]["Line"]
                    if (
                        line_body.get("bounds_override") is not None
                        or line_body.get("exclude_from_bounds") is True
                    ) and all(
                        math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
                        for p in shaft_d
                    ):
                        fig_handle.patch_series_data(
                            ax_id,
                            int(s_idx),
                            x=[float(p[0]) for p in shaft_d],
                            y=[float(p[1]) for p in shaft_d],
                        )
                        dirty = True

                for key_patch, key_line, head_pts in (
                    ("head_b_patch_idx", "head_b_series_idx", geom["head_b_data"]),
                    ("head_a_patch_idx", "head_a_series_idx", geom["head_a_data"]),
                ):
                    if head_pts is None or len(head_pts) < 3:
                        continue
                    if not all(
                        math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
                        for p in head_pts
                    ):
                        continue
                    p_idx = rec.get(key_patch)
                    if (
                        p_idx is not None
                        and isinstance(patches_list, list)
                        and 0 <= p_idx < len(patches_list)
                        and isinstance(patches_list[p_idx], dict)
                        and isinstance(patches_list[p_idx].get("Polygon"), dict)
                    ):
                        poly_body = patches_list[p_idx]["Polygon"]
                        if poly_body.get("exclude_from_bounds") is True:
                            fig_handle.patch_patch_geometry(
                                ax_id,
                                int(p_idx),
                                points=[[float(p[0]), float(p[1])] for p in head_pts],
                            )
                            dirty = True
                    l_idx = rec.get(key_line)
                    if (
                        l_idx is not None
                        and isinstance(series_list, list)
                        and 0 <= l_idx < len(series_list)
                        and isinstance(series_list[l_idx], dict)
                        and isinstance(series_list[l_idx].get("Line"), dict)
                    ):
                        head_line_body = series_list[l_idx]["Line"]
                        if head_line_body.get("exclude_from_bounds") is True:
                            fig_handle.patch_series_data(
                                ax_id,
                                int(l_idx),
                                x=[float(p[0]) for p in head_pts],
                                y=[float(p[1]) for p in head_pts],
                            )
                            dirty = True

            rec["layout_key"] = cur_key

    return dirty


def _fallback_cartesian_state(
    ax: Any,
    p_a: tuple[float, float],
    p_b: tuple[float, float],
) -> dict[str, Any]:
    """Fallback linear transform state for non-Cartesian projections (e.g. Taylor/polar)."""
    x0, x1 = _axes_limits(ax, "x")
    y0, y1 = _axes_limits(ax, "y")
    span_x = abs(x1 - x0)
    span_y = abs(y1 - y0)
    if span_x <= 1e-12:
        x0, x1 = min(p_a[0], p_b[0]), max(p_a[0], p_b[0])
        if abs(x1 - x0) <= 1e-12:
            x0, x1 = 0.0, 1.0
    if span_y <= 1e-12:
        y0, y1 = min(p_a[1], p_b[1]), max(p_a[1], p_b[1])
        if abs(y1 - y0) <= 1e-12:
            y0, y1 = 0.0, 1.0
    fig = getattr(ax, "_figure", None)
    w_pt, h_pt = 240.0, 180.0
    if fig is not None and callable(getattr(fig, "get_size_inches", None)):
        try:
            fw, fh = fig.get_size_inches()
            if math.isfinite(fw) and math.isfinite(fh) and fw > 0.0 and fh > 0.0:
                w_pt = max(36.0, float(fw) * 72.0 * 0.78)
                h_pt = max(36.0, float(fh) * 72.0 * 0.78)
        except Exception:
            pass
    lo_x, hi_x = min(x0, x1), max(x0, x1)
    lo_y, hi_y = min(y0, y1), max(y0, y1)
    return {
        "width_pt": w_pt,
        "height_pt": h_pt,
        "x0": lo_x,
        "x1": hi_x,
        "y0": lo_y,
        "y1": hi_y,
        "fx0": lo_x,
        "fx1": hi_x,
        "fy0": lo_y,
        "fy1": hi_y,
        "xscale": "Linear",
        "yscale": "Linear",
        "invert_x": x0 > x1,
        "invert_y": y0 > y1,
        "layout_key": None,
    }


def _draw_fancy_arrow(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    pair = getattr(patch, "_posA_posB", None)
    if pair is None or len(pair) < 2 or pair[0] is None or pair[1] is None:
        return
    raw_a = (float(pair[0][0]), float(pair[0][1]))
    raw_b = (float(pair[1][0]), float(pair[1][1]))
    is_axes_tf = _is_axes_transform(ax, style["transform"])
    needs_tf = is_axes_tf or _needs_point_transform(ax, style["transform"])

    if not needs_tf and math.hypot(raw_b[0] - raw_a[0], raw_b[1] - raw_a[1]) <= 1e-12:
        return
    if needs_tf and math.hypot(raw_b[0] - raw_a[0], raw_b[1] - raw_a[1]) <= 1e-12:
        return

    arrowstyle = (
        patch.get_arrowstyle()
        if callable(getattr(patch, "get_arrowstyle", None))
        else getattr(patch, "_arrowstyle", "->")
    )
    connstyle = (
        patch.get_connectionstyle()
        if callable(getattr(patch, "get_connectionstyle", None))
        else getattr(patch, "_connectionstyle", "arc3,rad=0.0")
    )
    mscale = float(
        patch.get_mutation_scale()
        if callable(getattr(patch, "get_mutation_scale", None))
        else getattr(patch, "_mutation_scale", 1.0)
    )
    shrink_a = max(0.0, float(getattr(patch, "shrinkA", 0.0)))
    shrink_b = max(0.0, float(getattr(patch, "shrinkB", 0.0)))

    head_a, head_b, filled, hl_scale, hw_scale = _parse_arrowstyle(arrowstyle)
    _conn_kind, rad = _parse_connectionstyle(connstyle)

    # Resolve arrow color: prefer edgecolor, then facecolor, then black.
    ec = style["edgecolor"]
    fc = style["facecolor"]
    if ec is not None and not _is_none_color(ec):
        col = ec
    elif fc is not None and not _is_none_color(fc):
        col = fc
    else:
        col = "#000000"

    # For filled arrowheads (e.g. "-|>", "fancy", "simple"), honor an explicit distinct
    # facecolor on the head polygon while keeping shaft/outline on `col`.
    has_explicit_fc = fc is not None and not _is_none_color(fc)
    if has_explicit_fc and not isinstance(patch, FancyArrowPatch):
        # Matplotlib Patch stores `_original_facecolor`; when None, `get_facecolor()` is
        # Matplotlib's default C0 blue rather than a user-specified fill color.
        orig_fc = getattr(patch, "_original_facecolor", "sentinel")
        if orig_fc is None:
            has_explicit_fc = False
    head_fc = fc if (filled and has_explicit_fc) else col
    head_ec = col

    alpha = style["alpha"]
    lw = style["linewidth"] if style["linewidth"] is not None else 1.2
    ls = style["linestyle"]
    if ls == "none" or lw <= 0.0:
        return

    is_curved = abs(rad) > 1e-9
    dashed = ls not in (None, "-", "none")
    hl_pt = max(0.5, mscale * hl_scale)
    hw_half_pt = max(0.25, mscale * hw_scale)
    hl_arrow_pt = max(1.0, hl_pt)
    hw_arrow_pt = max(1.0, 2.0 * hw_half_pt)

    # Straight, solid, uniform-color filled arrows with zero shrink in data coordinates
    # use native Rust `add_arrow` directly. Open chevron styles (`->`, `<-`, `<->`) and
    # distinct-facecolor filled heads route through the unified shaft + head path below so
    # straight and curved arrows share identical head fill and open/filled geometry.
    use_native_arrow = (
        not is_curved
        and not dashed
        and (head_a or head_b)
        and filled
        and head_fc == col
    )
    if use_native_arrow and shrink_a <= 0.0 and shrink_b <= 0.0 and not needs_tf:
        col_alpha = _apply_alpha_to_color(col, alpha)
        if head_b and not head_a:
            ax._handle.add_arrow(
                ax._id,
                raw_b[0],
                raw_b[1],
                [raw_a[0], raw_a[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            return
        if head_a and not head_b:
            ax._handle.add_arrow(
                ax._id,
                raw_a[0],
                raw_a[1],
                [raw_b[0], raw_b[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            return
        mx = 0.5 * (raw_a[0] + raw_b[0])
        my = 0.5 * (raw_a[1] + raw_b[1])
        ax._handle.add_arrow(
            ax._id,
            raw_b[0],
            raw_b[1],
            [mx, my],
            color=col_alpha,
            linewidth=lw,
            head_length=hl_arrow_pt,
            head_width=hw_arrow_pt,
            zorder=style["zorder"],
        )
        ax._handle.add_arrow(
            ax._id,
            raw_a[0],
            raw_a[1],
            [mx, my],
            color=col_alpha,
            linewidth=lw,
            head_length=hl_arrow_pt,
            head_width=hw_arrow_pt,
            zorder=style["zorder"],
        )
        return

    # Inspect live Cartesian transform state (falls back cleanly for non-Cartesian axes)
    state: dict[str, Any] | None = None
    is_live_cartesian = False
    patch_count_before: int | None = None
    handle = getattr(ax, "_handle", None)
    if (
        handle is not None
        and (hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json"))
        and hasattr(handle, "layout_json")
    ):
        try:
            import json as _json

            raw_json = (
                handle.spec_meta_json()
                if hasattr(handle, "spec_meta_json")
                else handle.to_json()
            )
            cur_spec = _json.loads(raw_json)
            ax_entry, _, _ = _find_axes_spec_and_host(cur_spec, int(ax._id))
            if ax_entry is not None and isinstance(ax_entry.get("patches"), list):
                patch_count_before = len(ax_entry["patches"])
            if (
                ax_entry is not None
                and ax_entry.get("projection", "Cartesian2D") == "Cartesian2D"
            ):
                is_live_cartesian = True
                cur_layout = _json.loads(handle.layout_json())
                state = _extract_cartesian_transform_state(
                    cur_spec, cur_layout, int(ax._id)
                )
        except Exception:
            state = None

    if state is None:
        state = _fallback_cartesian_state(ax, raw_a, raw_b)

    geom = _compute_fancy_arrow_display_geometry(
        pos_a=raw_a,
        pos_b=raw_b,
        is_axes_transform=is_axes_tf,
        rad=rad,
        head_a=head_a,
        head_b=head_b,
        filled=filled,
        hl_pt=hl_pt,
        hw_half_pt=hw_half_pt,
        shrink_a=shrink_a,
        shrink_b=shrink_b,
        state=state,
        transform=style["transform"] if needs_tf and not is_axes_tf else None,
        ax=ax,
    )
    if geom is None:
        # Placeholder geometry when coordinates are outside current default limits (e.g. log
        # scale or limits set after add_patch); sync_fancy_arrows_in_spec will recompute on render.
        sa_fb, sb_fb = _transform_points(ax, [raw_a, raw_b], style["transform"])
        geom = {
            "sa_data": sa_fb,
            "sb_data": sb_fb,
            "mid_data": (0.5 * (sa_fb[0] + sb_fb[0]), 0.5 * (sa_fb[1] + sb_fb[1])),
            "shaft_data": [sa_fb, sb_fb],
            "head_b_data": [sb_fb, sa_fb, sb_fb] if head_b else None,
            "head_a_data": [sa_fb, sb_fb, sa_fb] if head_a else None,
        }
        state_key = None
    else:
        state_key = state["layout_key"]

    # Straight solid uniform-color filled arrows with shrinkA/shrinkB or axes transform:
    # use PatchSpec::Arrow with live endpoint sync.
    if use_native_arrow:
        sa_d = geom["sa_data"]
        sb_d = geom["sb_data"]
        mid_d = geom["mid_data"]
        col_alpha = _apply_alpha_to_color(col, alpha)
        arrow_b_idx: int | None = None
        arrow_a_idx: int | None = None

        if head_b and not head_a:
            ax._handle.add_arrow(
                ax._id,
                sb_d[0],
                sb_d[1],
                [sa_d[0], sa_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            if patch_count_before is not None:
                arrow_b_idx = patch_count_before
        elif head_a and not head_b:
            ax._handle.add_arrow(
                ax._id,
                sa_d[0],
                sa_d[1],
                [sb_d[0], sb_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            if patch_count_before is not None:
                arrow_a_idx = patch_count_before
        else:
            ax._handle.add_arrow(
                ax._id,
                sb_d[0],
                sb_d[1],
                [mid_d[0], mid_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            ax._handle.add_arrow(
                ax._id,
                sa_d[0],
                sa_d[1],
                [mid_d[0], mid_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            if patch_count_before is not None:
                arrow_b_idx = patch_count_before
                arrow_a_idx = patch_count_before + 1

        if is_live_cartesian and (arrow_b_idx is not None or arrow_a_idx is not None):
            _register_fancy_arrow_record(
                ax,
                {
                    "mode": "straight_arrow",
                    "owner_handle": ax._handle,
                    "layout_key": None,
                    "pos_a": raw_a,
                    "pos_b": raw_b,
                    "is_axes_transform": is_axes_tf,
                    "transform": style["transform"]
                    if needs_tf and not is_axes_tf
                    else None,
                    "rad": rad,
                    "head_a": head_a,
                    "head_b": head_b,
                    "filled": filled,
                    "hl_pt": hl_pt,
                    "hw_half_pt": hw_half_pt,
                    "shrink_a": shrink_a,
                    "shrink_b": shrink_b,
                    "arrow_b_patch_idx": arrow_b_idx,
                    "arrow_a_patch_idx": arrow_a_idx,
                },
            )
        return

    # Curved shaft (arc3), headless "-", or dashed shaft.
    # Decouple autolimits from curved Bezier bulge and arrowhead polygons so repeated renders
    # converge in 1 pass to an exact fixed point (using only fixed user endpoints posA/posB).
    shaft_bounds_override: tuple[list[float], list[float]] | None = None
    shaft_exclude_bounds = needs_tf
    if not needs_tf:
        shaft_bounds_override = (
            [min(raw_a[0], raw_b[0]), max(raw_a[0], raw_b[0])],
            [min(raw_a[1], raw_b[1]), max(raw_a[1], raw_b[1])],
        )

    shaft_data = geom["shaft_data"]
    shaft_series_idx = ax._handle.add_line(
        ax._id,
        [p[0] for p in shaft_data],
        [p[1] for p in shaft_data],
        label=None,
        color=col,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=style["zorder"],
        bounds_override=shaft_bounds_override,
        exclude_from_bounds=shaft_exclude_bounds,
    )

    head_b_patch_idx: int | None = None
    head_b_series_idx: int | None = None
    head_a_patch_idx: int | None = None
    head_a_series_idx: int | None = None

    if head_b and geom["head_b_data"] is not None:
        hb = geom["head_b_data"]
        if filled:
            ax._handle.add_polygon(
                ax._id,
                np.asarray(hb, dtype=np.float64),
                facecolor=head_fc,
                edgecolor=head_ec,
                edgewidth=0.5,
                alpha=alpha,
                zorder=style["zorder"],
                exclude_from_bounds=True,
            )
            if patch_count_before is not None:
                head_b_patch_idx = patch_count_before
                patch_count_before += 1
        else:
            head_b_series_idx = ax._handle.add_line(
                ax._id,
                [p[0] for p in hb],
                [p[1] for p in hb],
                label=None,
                color=col,
                linewidth=lw,
                linestyle="-",
                alpha=alpha,
                zorder=style["zorder"],
                exclude_from_bounds=True,
            )

    if head_a and geom["head_a_data"] is not None:
        ha = geom["head_a_data"]
        if filled:
            ax._handle.add_polygon(
                ax._id,
                np.asarray(ha, dtype=np.float64),
                facecolor=head_fc,
                edgecolor=head_ec,
                edgewidth=0.5,
                alpha=alpha,
                zorder=style["zorder"],
                exclude_from_bounds=True,
            )
            if patch_count_before is not None:
                head_a_patch_idx = patch_count_before
                patch_count_before += 1
        else:
            head_a_series_idx = ax._handle.add_line(
                ax._id,
                [p[0] for p in ha],
                [p[1] for p in ha],
                label=None,
                color=col,
                linewidth=lw,
                linestyle="-",
                alpha=alpha,
                zorder=style["zorder"],
                exclude_from_bounds=True,
            )

    if is_live_cartesian:
        _register_fancy_arrow_record(
            ax,
            {
                "mode": "curved_poly",
                "owner_handle": ax._handle,
                "layout_key": None,
                "pos_a": raw_a,
                "pos_b": raw_b,
                "is_axes_transform": is_axes_tf,
                "transform": style["transform"]
                if needs_tf and not is_axes_tf
                else None,
                "rad": rad,
                "head_a": head_a,
                "head_b": head_b,
                "filled": filled,
                "hl_pt": hl_pt,
                "hw_half_pt": hw_half_pt,
                "shrink_a": shrink_a,
                "shrink_b": shrink_b,
                "shaft_series_idx": shaft_series_idx,
                "head_b_patch_idx": head_b_patch_idx,
                "head_b_series_idx": head_b_series_idx,
                "head_a_patch_idx": head_a_patch_idx,
                "head_a_series_idx": head_a_series_idx,
            },
        )


def _draw_line2d(ax: Any, line: Any) -> None:
    xdata = (
        line.get_xdata()
        if callable(getattr(line, "get_xdata", None))
        else getattr(line, "_xdata", [])
    )
    ydata = (
        line.get_ydata()
        if callable(getattr(line, "get_ydata", None))
        else getattr(line, "_ydata", [])
    )
    x_arr = np.asarray(xdata, dtype=np.float64).ravel()
    y_arr = np.asarray(ydata, dtype=np.float64).ravel()
    n = min(x_arr.size, y_arr.size)
    if n == 0:
        return
    x_arr = x_arr[:n]
    y_arr = y_arr[:n]

    transform = _extract_artist_transform(line)
    needs_tf = _needs_point_transform(ax, transform)
    raw_pts = [(float(xv), float(yv)) for xv, yv in zip(x_arr, y_arr)]
    if needs_tf:
        pts = _transform_points(ax, raw_pts, transform)
        x_arr = np.asarray([p[0] for p in pts], dtype=np.float64)
        y_arr = np.asarray([p[1] for p in pts], dtype=np.float64)

    get_col = getattr(line, "get_color", None)
    col = _coerce_color(
        get_col() if callable(get_col) else getattr(line, "color", None)
    )

    get_lw = getattr(line, "get_linewidth", None)
    raw_lw = get_lw() if callable(get_lw) else getattr(line, "linewidth", None)
    lw = None if raw_lw is None else float(raw_lw)

    get_ls = getattr(line, "get_linestyle", None)
    ls = _normalize_linestyle(
        get_ls() if callable(get_ls) else getattr(line, "linestyle", None)
    )

    get_mk = getattr(line, "get_marker", None)
    marker = _normalize_marker(
        get_mk() if callable(get_mk) else getattr(line, "marker", None)
    )

    get_ms = getattr(line, "get_markersize", None)
    raw_ms = get_ms() if callable(get_ms) else getattr(line, "markersize", None)
    ms = None if raw_ms is None else float(raw_ms)

    get_mfc = getattr(line, "get_markerfacecolor", None)
    mfc = _coerce_color(
        get_mfc() if callable(get_mfc) else getattr(line, "markerfacecolor", None)
    )

    get_mec = getattr(line, "get_markeredgecolor", None)
    mec = _coerce_color(
        get_mec() if callable(get_mec) else getattr(line, "markeredgecolor", None)
    )

    get_mew = getattr(line, "get_markeredgewidth", None)
    raw_mew = get_mew() if callable(get_mew) else getattr(line, "markeredgewidth", None)
    mew = None if raw_mew is None else float(raw_mew)

    get_ds = getattr(line, "get_drawstyle", None)
    raw_ds = get_ds() if callable(get_ds) else getattr(line, "drawstyle", None)
    step = None if raw_ds is None else str(raw_ds)

    get_alpha = getattr(line, "get_alpha", None)
    raw_alpha = get_alpha() if callable(get_alpha) else getattr(line, "alpha", 1.0)
    alpha = 1.0 if raw_alpha is None else float(np.clip(raw_alpha, 0.0, 1.0))

    get_z = getattr(line, "get_zorder", None)
    raw_z = get_z() if callable(get_z) else getattr(line, "zorder", None)
    zorder = _coerce_zorder(raw_z)

    get_lbl = getattr(line, "get_label", None)
    raw_lbl = get_lbl() if callable(get_lbl) else getattr(line, "label", None)
    lbl = (
        raw_lbl
        if isinstance(raw_lbl, str) and raw_lbl and not raw_lbl.startswith("_")
        else None
    )

    line_idx = ax._handle.add_line(
        ax._id,
        x_arr,
        y_arr,
        label=lbl,
        color=col,
        linewidth=lw,
        linestyle=ls,
        marker=marker,
        markersize=ms,
        markerfacecolor=mfc,
        markeredgecolor=mec,
        markeredgewidth=mew,
        alpha=alpha,
        step=step,
        zorder=zorder,
        exclude_from_bounds=needs_tf,
    )
    if needs_tf and line_idx is not None:
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": raw_pts,
                "transform": transform,
                "patch_idx": None,
                "line_idx": line_idx,
                "closed_line": False,
            },
        )


# ---------------------------------------------------------------------------
# Public dispatchers
# ---------------------------------------------------------------------------


def draw_patch(ax: Any, patch: Any) -> Any:
    """Render a Plotato ``Patch`` or duck-typed ``matplotlib.patches.*`` object onto ``ax``.

    Dispatches native Plotato patches (``Rectangle``, ``Circle``, ``Ellipse``,
    ``Polygon``, ``RegularPolygon``, ``Wedge``, ``Arc``, ``FancyBboxPatch``,
    ``FancyArrowPatch``), Matplotlib patches, and custom objects exposing
    ``get_verts()`` directly onto the Rust axes handle.

    Parameters
    ----------
    ax : Axes
        Destination Plotato ``Axes`` receiving the rendered patch geometry.
    patch : Patch or matplotlib.patches.Patch
        Native Plotato patch instance or duck-typed Matplotlib patch object.

    Returns
    -------
    Any
        The input ``patch`` instance (matching Matplotlib's ``ax.add_patch``).
    """
    _record_collection(ax, patch, is_line=False)
    _record_label(ax, patch)
    if not _is_visible(patch):
        return patch

    # Native Plotato types (ordered subclass-before-base).
    if isinstance(patch, FancyArrowPatch):
        _draw_fancy_arrow(ax, patch)
        return patch
    if isinstance(patch, FancyBboxPatch):
        _draw_fancy_bbox(ax, patch)
        return patch
    if isinstance(patch, Arc):
        _draw_arc(ax, patch)
        return patch
    if isinstance(patch, Wedge):
        _draw_wedge(ax, patch)
        return patch
    if isinstance(patch, Circle):
        _draw_circle(ax, patch)
        return patch
    if isinstance(patch, Ellipse):
        _draw_ellipse(ax, patch)
        return patch
    if isinstance(patch, RegularPolygon):
        _draw_regular_polygon(ax, patch)
        return patch
    if isinstance(patch, Polygon):
        _draw_polygon(ax, patch)
        return patch
    if isinstance(patch, Rectangle):
        _draw_rectangle(ax, patch)
        return patch

    # Exact class-name dispatch first (prevents Matplotlib 3.8+ Rectangle, which defines
    # `get_center()`/`get_width()`/`get_height()`, from falling into structural Ellipse checks).
    cls_name = type(patch).__name__
    if cls_name == "FancyArrowPatch":
        _draw_fancy_arrow(ax, patch)
        return patch
    if cls_name == "FancyBboxPatch":
        _draw_fancy_bbox(ax, patch)
        return patch
    if cls_name == "Arc":
        _draw_arc(ax, patch)
        return patch
    if cls_name == "Wedge":
        _draw_wedge(ax, patch)
        return patch
    if cls_name == "Circle":
        _draw_circle(ax, patch)
        return patch
    if cls_name == "Ellipse":
        _draw_ellipse(ax, patch)
        return patch
    if cls_name == "RegularPolygon":
        _draw_regular_polygon(ax, patch)
        return patch
    if cls_name == "Polygon":
        _draw_polygon(ax, patch)
        return patch
    if cls_name == "Rectangle":
        _draw_rectangle(ax, patch)
        return patch

    # Structural duck-typing fallback for custom/mock patch classes.
    if hasattr(patch, "_posA_posB"):
        _draw_fancy_arrow(ax, patch)
        return patch
    if callable(getattr(patch, "get_boxstyle", None)):
        _draw_fancy_bbox(ax, patch)
        return patch
    if (
        hasattr(patch, "r")
        and hasattr(patch, "theta1")
        and hasattr(patch, "theta2")
        and hasattr(patch, "center")
    ):
        _draw_wedge(ax, patch)
        return patch
    if callable(getattr(patch, "get_radius", None)) and callable(
        getattr(patch, "get_center", None)
    ):
        _draw_circle(ax, patch)
        return patch
    if hasattr(patch, "numVertices"):
        _draw_regular_polygon(ax, patch)
        return patch
    if callable(getattr(patch, "get_xy", None)) and callable(
        getattr(patch, "get_closed", None)
    ):
        _draw_polygon(ax, patch)
        return patch
    if (
        callable(getattr(patch, "get_xy", None))
        and callable(getattr(patch, "get_width", None))
        and callable(getattr(patch, "get_height", None))
    ):
        _draw_rectangle(ax, patch)
        return patch
    if (
        callable(getattr(patch, "get_center", None))
        and callable(getattr(patch, "get_width", None))
        and callable(getattr(patch, "get_height", None))
    ):
        _draw_ellipse(ax, patch)
        return patch

    # Generic fallback for any custom patch exposing `get_verts()`.
    get_verts = getattr(patch, "get_verts", None)
    if callable(get_verts):
        style = _extract_patch_style(patch)
        raw_verts = np.asarray(get_verts(), dtype=np.float64).reshape(-1, 2)
        raw_pts = [(float(r[0]), float(r[1])) for r in raw_verts]
        needs_tf = _needs_point_transform(ax, style["transform"])
        pts = _transform_points(ax, raw_pts, style["transform"])
        _emit_closed_polygon(
            ax,
            pts,
            style,
            raw_pts=raw_pts if needs_tf else None,
            exclude_from_bounds=needs_tf,
        )
    return patch


def draw_artist(ax: Any, artist: Any) -> Any:
    """Render a Plotato or duck-typed Matplotlib ``Line2D`` or ``Patch`` onto ``ax``.

    Parameters
    ----------
    ax : Axes
        Destination Plotato ``Axes`` receiving the rendered artist.
    artist : Line2D, Patch, or matplotlib.artist.Artist
        Native Plotato ``Line2D``/``Patch`` or duck-typed Matplotlib line/patch
        object.

    Returns
    -------
    Any
        The input ``artist`` instance (matching Matplotlib's ``ax.add_artist``).
    """
    cls_name = type(artist).__name__
    if (
        isinstance(artist, Line2D)
        or cls_name == "Line2D"
        or (
            callable(getattr(artist, "get_xdata", None))
            and callable(getattr(artist, "get_ydata", None))
        )
    ):
        _record_collection(ax, artist, is_line=True)
        _record_label(ax, artist)
        if _is_visible(artist):
            _draw_line2d(ax, artist)
        return artist

    if (
        isinstance(artist, Patch)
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
        return draw_patch(ax, artist)

    _record_label(ax, artist)
    return artist
