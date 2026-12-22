"""Native Matplotlib-compatible artist and patch primitives for Plotato.

Zero Matplotlib runtime dependency: provides clean, typed ``Patch`` subclasses,
``Line2D``, geometry helpers (including ``rounded_rect_vertices``), and the
``draw_patch`` / ``draw_artist`` dispatchers that render both Plotato primitives
and duck-typed ``matplotlib.patches.*`` / ``matplotlib.lines.Line2D`` instances
directly onto a Plotato ``Axes`` via its Rust backend handle.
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
    {"o", "s", "^", "v", "D", "d", "+", "x", "X", "*", "h", "H"}
)
_MARKER_ALIASES: dict[str, str] = {
    "circle": "o",
    "square": "s",
    "triangle_up": "^",
    "triangle_down": "v",
    "diamond": "D",
    "plus": "+",
    "cross": "x",
    "star": "*",
    "hexagon": "h",
    ".": "o",
    ",": "o",
    "p": "h",
    "P": "+",
    "<": "^",
    ">": "v",
    "1": "v",
    "2": "^",
    "3": "^",
    "4": "v",
    "8": "h",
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
        return transform.strip().lower() in ("axes", "ax", "axes_fraction")
    trans_axes = getattr(ax, "transAxes", None)
    return trans_axes is not None and transform is trans_axes


def _transform_points(
    ax: Any,
    points: Sequence[tuple[float, float]],
    transform: Any,
) -> list[tuple[float, float]]:
    if not _is_axes_transform(ax, transform):
        return [(float(px), float(py)) for px, py in points]
    x0, x1 = _axes_limits(ax, "x")
    y0, y1 = _axes_limits(ax, "y")
    dx = x1 - x0
    dy = y1 - y0
    return [(x0 + float(u) * dx, y0 + float(v) * dy) for u, v in points]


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
            rad_t1 = math.radians(t1)
            a_rad = math.radians(angle)
            ca, sa = math.cos(a_rad), math.sin(a_rad)
            lx, ly = rx * math.cos(rad_t1), ry * math.sin(rad_t1)
            return [(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)]

    n = max(12, math.ceil(n_full * min(sweep, 360.0) / 360.0))
    a_rad = math.radians(angle)
    ca, sa = math.cos(a_rad), math.sin(a_rad)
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
    """Return ``(head_start, head_end, filled, head_length_scale, head_width_scale)``."""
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
            return (
                False,
                True,
                True,
                params.get("head_length", 0.5),
                params.get("head_width", 0.4),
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
        return (False, True, True, hl, hw)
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
    """Base Matplotlib-compatible patch artist with common styling getters/setters."""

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
        self._zorder: float | None = None if zorder is None else float(zorder)
        self._transform: Any = transform
        self._visible: bool = bool(visible)
        self._extra_kwargs: dict[str, Any] = dict(extra_kwargs)

    # Getters / setters -----------------------------------------------------

    def get_facecolor(self) -> Any:
        return self._facecolor

    def set_facecolor(self, color: Any) -> None:
        self._facecolor = color

    set_fc = set_facecolor

    def get_edgecolor(self) -> Any:
        return self._edgecolor

    def set_edgecolor(self, color: Any) -> None:
        self._edgecolor = color

    set_ec = set_edgecolor

    def set_color(self, color: Any) -> None:
        self._facecolor = color
        self._edgecolor = color

    def get_linewidth(self) -> float | None:
        return self._linewidth

    def set_linewidth(self, lw: float | None) -> None:
        self._linewidth = None if lw is None else float(lw)

    set_lw = set_linewidth

    def get_linestyle(self) -> Any:
        return self._linestyle

    def set_linestyle(self, ls: Any) -> None:
        self._linestyle = ls

    set_ls = set_linestyle

    def get_alpha(self) -> float | None:
        return self._alpha

    def set_alpha(self, alpha: float | None) -> None:
        self._alpha = None if alpha is None else float(alpha)

    def get_hatch(self) -> str | None:
        return self._hatch

    def set_hatch(self, hatch: str | None) -> None:
        self._hatch = hatch

    def get_fill(self) -> bool:
        return self._fill

    def set_fill(self, fill: bool) -> None:
        self._fill = bool(fill)

    def get_label(self) -> str:
        return self._label

    def set_label(self, label: Any) -> None:
        self._label = "" if label is None else str(label)

    def get_zorder(self) -> float | None:
        return self._zorder

    def set_zorder(self, zorder: float | None) -> None:
        self._zorder = None if zorder is None else float(zorder)

    def get_transform(self) -> Any:
        return self._transform

    def set_transform(self, transform: Any) -> None:
        self._transform = transform

    def get_visible(self) -> bool:
        return self._visible

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)

    def set(self, **kwargs: Any) -> None:
        """Apply multiple property setters via ``set_<key>(val)``."""
        for key, val in kwargs.items():
            setter = getattr(self, f"set_{key}", None)
            if callable(setter):
                setter(val)
            else:
                setattr(self, key, val)


class Rectangle(Patch):
    """Axis-aligned or rotated rectangle anchored at lower-left corner ``xy``."""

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
        return (self._x0, self._y0)

    @xy.setter
    def xy(self, value: tuple[float, float]) -> None:
        self._x0 = float(value[0])
        self._y0 = float(value[1])

    def get_xy(self) -> tuple[float, float]:
        return (self._x0, self._y0)

    def set_xy(self, xy: tuple[float, float]) -> None:
        self.xy = xy

    def get_x(self) -> float:
        return self._x0

    def set_x(self, x: float) -> None:
        self._x0 = float(x)

    def get_y(self) -> float:
        return self._y0

    def set_y(self, y: float) -> None:
        self._y0 = float(y)

    def get_width(self) -> float:
        return self._width

    def set_width(self, width: float) -> None:
        self._width = float(width)

    def get_height(self) -> float:
        return self._height

    def set_height(self, height: float) -> None:
        self._height = float(height)

    def get_angle(self) -> float:
        return self._angle

    def set_angle(self, angle: float) -> None:
        self._angle = float(angle)

    def get_corners(self) -> list[tuple[float, float]]:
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
    """Circle centered at ``xy`` with radius ``radius``."""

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
        return self._center

    @center.setter
    def center(self, xy: tuple[float, float]) -> None:
        self._center = (float(xy[0]), float(xy[1]))

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, radius: float) -> None:
        self._radius = float(radius)

    def get_center(self) -> tuple[float, float]:
        return self._center

    def set_center(self, xy: tuple[float, float]) -> None:
        self.center = xy

    def get_radius(self) -> float:
        return self._radius

    def set_radius(self, radius: float) -> None:
        self.radius = radius


class Ellipse(Patch):
    """Ellipse centered at ``xy`` with total ``width``, ``height``, and ``angle`` (degrees)."""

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
        return self._center

    @center.setter
    def center(self, xy: tuple[float, float]) -> None:
        self._center = (float(xy[0]), float(xy[1]))

    @property
    def width(self) -> float:
        return self._width

    @width.setter
    def width(self, width: float) -> None:
        self._width = float(width)

    @property
    def height(self) -> float:
        return self._height

    @height.setter
    def height(self, height: float) -> None:
        self._height = float(height)

    @property
    def angle(self) -> float:
        return self._angle

    @angle.setter
    def angle(self, angle: float) -> None:
        self._angle = float(angle)

    def get_center(self) -> tuple[float, float]:
        return self._center

    def set_center(self, xy: tuple[float, float]) -> None:
        self.center = xy

    def get_width(self) -> float:
        return self._width

    def set_width(self, width: float) -> None:
        self.width = width

    def get_height(self) -> float:
        return self._height

    def set_height(self, height: float) -> None:
        self.height = height

    def get_angle(self) -> float:
        return self._angle

    def set_angle(self, angle: float) -> None:
        self.angle = angle


class Polygon(Patch):
    """General closed or open polygon defined by ``xy`` vertices."""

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
        return self._xy.copy()

    def set_xy(self, xy: Sequence[Sequence[float]] | np.ndarray) -> None:
        self._xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)

    def get_closed(self) -> bool:
        return self._closed

    def set_closed(self, closed: bool) -> None:
        self._closed = bool(closed)


class RegularPolygon(Patch):
    """Regular ``numVertices``-gon centered at ``xy`` with ``radius`` and ``orientation`` (rad)."""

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
    """Circular sector or annular ring wedge from ``theta1`` to ``theta2`` (degrees)."""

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
        return self.center

    def set_center(self, center: tuple[float, float]) -> None:
        self.center = (float(center[0]), float(center[1]))

    def set_radius(self, r: float) -> None:
        self.r = float(r)

    def set_theta1(self, theta1: float) -> None:
        self.theta1 = float(theta1)

    def set_theta2(self, theta2: float) -> None:
        self.theta2 = float(theta2)

    def set_width(self, width: float | None) -> None:
        self.width = None if width is None else float(width)

    def get_verts(self) -> list[tuple[float, float]]:
        return _wedge_vertices(
            self.center[0],
            self.center[1],
            self.r,
            self.theta1,
            self.theta2,
            width=self.width,
        )


class Arc(Ellipse):
    """Open stroked elliptical arc from ``theta1`` to ``theta2`` (degrees)."""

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
    """Styled bounding-box patch supporting ``round``, ``square``, ``rarrow``, ``larrow``."""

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
        return self._x0

    def set_x(self, x: float) -> None:
        self._x0 = float(x)

    def get_y(self) -> float:
        return self._y0

    def set_y(self, y: float) -> None:
        self._y0 = float(y)

    def get_width(self) -> float:
        return self._width

    def set_width(self, width: float) -> None:
        self._width = float(width)

    def get_height(self) -> float:
        return self._height

    def set_height(self, height: float) -> None:
        self._height = float(height)

    def get_boxstyle(self) -> Any:
        return self._boxstyle

    def set_boxstyle(self, boxstyle: Any) -> None:
        self._boxstyle = boxstyle

    def get_mutation_scale(self) -> float:
        return self._mutation_scale

    def set_mutation_scale(self, scale: float) -> None:
        self._mutation_scale = float(scale)

    def get_mutation_aspect(self) -> float:
        return self._mutation_aspect

    def set_mutation_aspect(self, aspect: float) -> None:
        self._mutation_aspect = float(aspect)

    def get_verts(self) -> list[tuple[float, float]]:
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
    """Straight or quadratic-Bezier curved arrow from ``posA`` to ``posB``."""

    def __init__(
        self,
        posA: tuple[float, float],
        posB: tuple[float, float],
        *,
        arrowstyle: str = "->",
        connectionstyle: str = "arc3,rad=0.0",
        mutation_scale: float = 10.0,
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
        if posA is not None:
            self._posA = (float(posA[0]), float(posA[1]))
        if posB is not None:
            self._posB = (float(posB[0]), float(posB[1]))
        self._posA_posB = (self._posA, self._posB)

    def get_arrowstyle(self) -> Any:
        return self._arrowstyle

    def set_arrowstyle(self, arrowstyle: Any) -> None:
        self._arrowstyle = arrowstyle

    def get_connectionstyle(self) -> Any:
        return self._connectionstyle

    def set_connectionstyle(self, connectionstyle: Any) -> None:
        self._connectionstyle = connectionstyle

    def get_mutation_scale(self) -> float:
        return self._mutation_scale

    def set_mutation_scale(self, scale: float) -> None:
        self._mutation_scale = float(scale)


class Line2D:
    """Matplotlib-compatible 2D line artist."""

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
        self._zorder: float | None = None if zorder is None else float(zorder)
        self._transform: Any = transform
        self._visible: bool = bool(visible)
        self._extra_kwargs: dict[str, Any] = dict(extra_kwargs)

    def get_xdata(self) -> np.ndarray:
        return self._xdata.copy()

    def set_xdata(self, xdata: Sequence[float] | np.ndarray) -> None:
        self._xdata = np.asarray(xdata, dtype=np.float64).ravel()

    def get_ydata(self) -> np.ndarray:
        return self._ydata.copy()

    def set_ydata(self, ydata: Sequence[float] | np.ndarray) -> None:
        self._ydata = np.asarray(ydata, dtype=np.float64).ravel()

    def get_data(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.get_xdata(), self.get_ydata())

    def set_data(
        self,
        xdata: Sequence[float] | np.ndarray,
        ydata: Sequence[float] | np.ndarray,
    ) -> None:
        self.set_xdata(xdata)
        self.set_ydata(ydata)

    def get_color(self) -> Any:
        return self._color

    def set_color(self, color: Any) -> None:
        self._color = color

    def get_linewidth(self) -> float | None:
        return self._linewidth

    def set_linewidth(self, lw: float | None) -> None:
        self._linewidth = None if lw is None else float(lw)

    set_lw = set_linewidth

    def get_linestyle(self) -> Any:
        return self._linestyle

    def set_linestyle(self, ls: Any) -> None:
        self._linestyle = ls

    set_ls = set_linestyle

    def get_marker(self) -> str | None:
        return self._marker

    def set_marker(self, marker: str | None) -> None:
        self._marker = marker

    def get_markersize(self) -> float | None:
        return self._markersize

    def set_markersize(self, ms: float | None) -> None:
        self._markersize = None if ms is None else float(ms)

    set_ms = set_markersize

    def get_markerfacecolor(self) -> Any:
        return self._markerfacecolor

    def set_markerfacecolor(self, color: Any) -> None:
        self._markerfacecolor = color

    get_mfc = get_markerfacecolor
    set_mfc = set_markerfacecolor

    def get_markeredgecolor(self) -> Any:
        return self._markeredgecolor

    def set_markeredgecolor(self, color: Any) -> None:
        self._markeredgecolor = color

    get_mec = get_markeredgecolor
    set_mec = set_markeredgecolor

    def get_markeredgewidth(self) -> float | None:
        return self._markeredgewidth

    def set_markeredgewidth(self, ew: float | None) -> None:
        self._markeredgewidth = None if ew is None else float(ew)

    get_mew = get_markeredgewidth
    set_mew = set_markeredgewidth

    def get_drawstyle(self) -> str | None:
        return self._drawstyle

    def set_drawstyle(self, drawstyle: str | None) -> None:
        self._drawstyle = drawstyle

    get_ds = get_drawstyle
    set_ds = set_drawstyle

    def get_alpha(self) -> float | None:
        return self._alpha

    def set_alpha(self, alpha: float | None) -> None:
        self._alpha = None if alpha is None else float(alpha)

    def get_label(self) -> str:
        return self._label

    def set_label(self, label: Any) -> None:
        self._label = "" if label is None else str(label)

    def get_zorder(self) -> float | None:
        return self._zorder

    def set_zorder(self, zorder: float | None) -> None:
        self._zorder = None if zorder is None else float(zorder)

    def get_transform(self) -> Any:
        return self._transform

    def set_transform(self, transform: Any) -> None:
        self._transform = transform

    def get_visible(self) -> bool:
        return self._visible

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)

    def set(self, **kwargs: Any) -> None:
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

    get_hatch = getattr(patch, "get_hatch", None)
    raw_hatch = get_hatch() if callable(get_hatch) else getattr(patch, "hatch", None)
    hatch = _normalize_hatch(raw_hatch)

    get_zorder = getattr(patch, "get_zorder", None)
    raw_z = get_zorder() if callable(get_zorder) else getattr(patch, "zorder", None)
    zorder = _coerce_zorder(raw_z)

    get_tf = getattr(patch, "get_transform", None)
    transform = get_tf() if callable(get_tf) else getattr(patch, "transform", None)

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


def _emit_closed_polygon(
    ax: Any,
    pts: Sequence[tuple[float, float]],
    style: dict[str, Any],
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
    if not dashed:
        ax._handle.add_polygon(
            ax._id,
            arr,
            facecolor=fc,
            edgecolor=ec,
            edgewidth=lw,
            alpha=alpha,
            hatch=hatch,
            zorder=style["zorder"],
        )
        return

    # Non-solid edge: draw fill-only polygon (if filled/hatched) + dashed closed border.
    if not _is_none_color(fc) or hatch is not None:
        ax._handle.add_polygon(
            ax._id,
            arr,
            facecolor=fc,
            edgecolor="none",
            edgewidth=0.0,
            alpha=alpha,
            hatch=hatch,
            zorder=style["zorder"],
        )
    closed_x = np.append(arr[:, 0], arr[0, 0])
    closed_y = np.append(arr[:, 1], arr[0, 1])
    ax._handle.add_line(
        ax._id,
        closed_x,
        closed_y,
        label=None,
        color=ec if ec is not None else "#000000",
        linewidth=lw if lw is not None else 1.0,
        linestyle=ls,
        alpha=alpha,
        zorder=style["zorder"],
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

    if abs(angle % 360.0) <= 1e-12 and not dashed:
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
        corners = patch.get_corners()
    else:
        x0, y0 = float(rx), float(ry)
        raw_pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        if abs(angle % 360.0) > 1e-12:
            rad = math.radians(angle)
            ca, sa = math.cos(rad), math.sin(rad)
            corners = [
                (
                    x0 + (px - x0) * ca - (py - y0) * sa,
                    y0 + (px - x0) * sa + (py - y0) * ca,
                )
                for px, py in raw_pts
            ]
        else:
            corners = raw_pts
    corners = _transform_points(ax, corners, style["transform"])
    _emit_closed_polygon(ax, corners, style)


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

    if not dashed and not _is_axes_transform(ax, style["transform"]):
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

    pts = _ellipse_points(cx, cy, 2.0 * radius, 2.0 * radius, closed_full=True)
    pts = _transform_points(ax, pts, style["transform"])
    _emit_closed_polygon(ax, pts, style)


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
    pts = _ellipse_points(
        float(center[0]),
        float(center[1]),
        width,
        height,
        angle=angle,
        closed_full=True,
    )
    pts = _transform_points(ax, pts, style["transform"])
    _emit_closed_polygon(ax, pts, style)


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

    pts = [(float(row[0]), float(row[1])) for row in arr]
    # Matplotlib Polygon.get_xy() appends the closing vertex when closed=True.
    if (
        closed
        and len(pts) > 3
        and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) <= 1e-12
    ):
        pts.pop()
    pts = _transform_points(ax, pts, style["transform"])

    if closed:
        _emit_closed_polygon(ax, pts, style)
        return

    # Open polygon: optionally fill interior (if fill=True) and stroke open polyline.
    fc = style["facecolor"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    ls = style["linestyle"]
    alpha = style["alpha"]
    if len(pts) >= 3 and (not _is_none_color(fc) or style["hatch"] is not None):
        ax._handle.add_polygon(
            ax._id,
            np.asarray(pts, dtype=np.float64),
            facecolor=fc,
            edgecolor="none",
            edgewidth=0.0,
            alpha=alpha,
            hatch=style["hatch"],
            zorder=style["zorder"],
        )
    if not _is_none_color(ec) and ls != "none" and (lw is None or lw > 0.0):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax._handle.add_line(
            ax._id,
            xs,
            ys,
            label=None,
            color=ec if ec is not None else "#000000",
            linewidth=lw if lw is not None else 1.0,
            linestyle=ls,
            alpha=alpha,
            zorder=style["zorder"],
        )


def _draw_regular_polygon(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    if isinstance(patch, RegularPolygon):
        pts = patch.get_verts()
    else:
        xy = getattr(patch, "xy", (0.0, 0.0))
        n = max(3, int(getattr(patch, "numVertices", 5)))
        r = float(getattr(patch, "radius", 5.0))
        orient = float(getattr(patch, "orientation", 0.0))
        base = 0.5 * math.pi + orient
        step = 2.0 * math.pi / n
        pts = [
            (
                float(xy[0]) + r * math.cos(base + k * step),
                float(xy[1]) + r * math.sin(base + k * step),
            )
            for k in range(n)
        ]
    pts = _transform_points(ax, pts, style["transform"])
    _emit_closed_polygon(ax, pts, style)


def _draw_wedge(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = getattr(patch, "center", (0.0, 0.0))
    r = float(getattr(patch, "r", 1.0))
    theta1 = float(getattr(patch, "theta1", 0.0))
    theta2 = float(getattr(patch, "theta2", 360.0))
    width = getattr(patch, "width", None)
    pts = _wedge_vertices(
        float(center[0]),
        float(center[1]),
        r,
        theta1,
        theta2,
        width=None if width is None else float(width),
    )
    pts = _transform_points(ax, pts, style["transform"])
    _emit_closed_polygon(ax, pts, style)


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

    pts = _ellipse_points(
        float(center[0]),
        float(center[1]),
        width,
        height,
        angle=angle,
        theta1=theta1,
        theta2=theta2,
        closed_full=False,
    )
    pts = _transform_points(ax, pts, style["transform"])
    if len(pts) < 2:
        return

    ec = style["edgecolor"]
    if _is_none_color(ec):
        return
    ls = style["linestyle"]
    lw = style["linewidth"]
    if ls == "none" or (lw is not None and lw <= 0.0):
        return

    ax._handle.add_line(
        ax._id,
        [p[0] for p in pts],
        [p[1] for p in pts],
        label=None,
        color=ec if ec is not None else "#000000",
        linewidth=lw if lw is not None else 1.2,
        linestyle=ls,
        alpha=style["alpha"],
        zorder=style["zorder"],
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
    pts = _fancy_bbox_vertices(
        x,
        y,
        w,
        h,
        boxstyle,
        mutation_scale=mscale,
        mutation_aspect=maspect,
    )
    pts = _transform_points(ax, pts, style["transform"])
    _emit_closed_polygon(ax, pts, style)


def _emit_curved_arrowhead(
    ax: Any,
    tip: tuple[float, float],
    tangent: tuple[float, float],
    *,
    chord_len: float,
    mutation_scale: float,
    head_length_scale: float,
    head_width_scale: float,
    filled: bool,
    color: str,
    linewidth: float,
    alpha: float,
    zorder: int | None,
) -> None:
    """Emit an aspect-aware arrowhead triangle or chevron at ``tip`` along ``tangent``."""
    x0, x1 = _axes_limits(ax, "x")
    y0, y1 = _axes_limits(ax, "y")
    span_x = abs(x1 - x0)
    span_y = abs(y1 - y0)
    # Fall back gracefully when limits are still default [0, 1] on a larger data range.
    if span_x <= 1e-12:
        span_x = max(chord_len, 1.0)
    if span_y <= 1e-12:
        span_y = max(chord_len, 1.0)
    ref_x = max(span_x, chord_len)
    ref_y = max(span_y, chord_len)

    # Normalize direction in visual/isotropic coordinates so arrowheads are not skewed.
    tx_v = tangent[0] / ref_x
    ty_v = tangent[1] / ref_y
    mag_v = math.hypot(tx_v, ty_v)
    if mag_v <= 1e-12:
        return
    ux_v = tx_v / mag_v
    uy_v = ty_v / mag_v
    px_v = -uy_v
    py_v = ux_v

    # Size relative to normalized visual span (~250 pt typical axes dimension).
    hl_pt = max(3.5, mutation_scale * head_length_scale * 1.5)
    hw_pt = max(2.5, mutation_scale * head_width_scale * 2.0)
    hl_v = min(0.08, hl_pt / 240.0)
    hw_v = min(0.05, 0.5 * hw_pt / 240.0)

    left = (
        tip[0] - (ux_v * hl_v - px_v * hw_v) * ref_x,
        tip[1] - (uy_v * hl_v - py_v * hw_v) * ref_y,
    )
    right = (
        tip[0] - (ux_v * hl_v + px_v * hw_v) * ref_x,
        tip[1] - (uy_v * hl_v + py_v * hw_v) * ref_y,
    )

    if filled:
        ax._handle.add_polygon(
            ax._id,
            np.asarray([tip, left, right], dtype=np.float64),
            facecolor=color,
            edgecolor=color,
            edgewidth=0.5,
            alpha=alpha,
            zorder=zorder,
        )
    else:
        ax._handle.add_line(
            ax._id,
            [left[0], tip[0], right[0]],
            [left[1], tip[1], right[1]],
            label=None,
            color=color,
            linewidth=linewidth,
            linestyle="-",
            alpha=alpha,
            zorder=zorder,
        )


def _draw_fancy_arrow(ax: Any, patch: Any) -> None:
    style = _extract_patch_style(patch)
    pair = getattr(patch, "_posA_posB", None)
    if pair is None or len(pair) < 2 or pair[0] is None or pair[1] is None:
        return
    p_a = (float(pair[0][0]), float(pair[0][1]))
    p_b = (float(pair[1][0]), float(pair[1][1]))
    p_a, p_b = _transform_points(ax, [p_a, p_b], style["transform"])

    dx = p_b[0] - p_a[0]
    dy = p_b[1] - p_a[1]
    chord = math.hypot(dx, dy)
    if chord <= 1e-12:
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
        else getattr(patch, "_mutation_scale", 10.0)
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

    alpha = style["alpha"]
    lw = style["linewidth"] if style["linewidth"] is not None else 1.2
    ls = style["linestyle"]
    if ls == "none" or lw <= 0.0:
        return

    # Convert shrinkA/shrinkB (points) into safe parametric trims along [0, 1].
    t0 = 0.0
    t1 = 1.0
    if shrink_a > 0.0 or shrink_b > 0.0:
        x0, x1 = _axes_limits(ax, "x")
        y0, y1 = _axes_limits(ax, "y")
        span = max(math.hypot(x1 - x0, y1 - y0), chord, 1e-9)
        data_per_pt = span / 300.0
        fa = (shrink_a * data_per_pt) / chord
        fb = (shrink_b * data_per_pt) / chord
        total_f = fa + fb
        if total_f > 0.8:
            scale_f = 0.8 / total_f
            fa *= scale_f
            fb *= scale_f
        t0 = fa
        t1 = 1.0 - fb

    is_curved = abs(rad) > 1e-9
    dashed = ls not in (None, "-", "none")

    # Straight, solid, headed arrows use the crisp native Rust `add_arrow`.
    if not is_curved and not dashed and (head_a or head_b):
        sa = (p_a[0] + dx * t0, p_a[1] + dy * t0)
        sb = (p_a[0] + dx * t1, p_a[1] + dy * t1)
        col_alpha = _apply_alpha_to_color(col, alpha)
        hl_pt = max(3.0, mscale * hl_scale * 1.5)
        hw_pt = max(2.5, mscale * hw_scale * 2.0)

        if head_b and not head_a:
            ax._handle.add_arrow(
                ax._id,
                sb[0],
                sb[1],
                [sa[0], sa[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_pt,
                head_width=hw_pt,
                zorder=style["zorder"],
            )
            return
        if head_a and not head_b:
            ax._handle.add_arrow(
                ax._id,
                sa[0],
                sa[1],
                [sb[0], sb[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_pt,
                head_width=hw_pt,
                zorder=style["zorder"],
            )
            return
        # Double-headed straight arrow `<->` / `<|-|>`: meet cleanly at midpoint.
        mx = 0.5 * (sa[0] + sb[0])
        my = 0.5 * (sa[1] + sb[1])
        ax._handle.add_arrow(
            ax._id,
            sb[0],
            sb[1],
            [mx, my],
            color=col_alpha,
            linewidth=lw,
            head_length=hl_pt,
            head_width=hw_pt,
            zorder=style["zorder"],
        )
        ax._handle.add_arrow(
            ax._id,
            sa[0],
            sa[1],
            [mx, my],
            color=col_alpha,
            linewidth=lw,
            head_length=hl_pt,
            head_width=hw_pt,
            zorder=style["zorder"],
        )
        return

    # Curved shaft (quadratic Bezier `arc3,rad=...`), headless `"-"`, or dashed shaft.
    ctrl = (
        0.5 * (p_a[0] + p_b[0]) + rad * dy,
        0.5 * (p_a[1] + p_b[1]) - rad * dx,
    )
    shaft_pts = _quadratic_bezier_points(
        p_a,
        ctrl,
        p_b,
        n=48 if is_curved else 2,
        t_start=t0,
        t_end=t1,
    )
    ax._handle.add_line(
        ax._id,
        [p[0] for p in shaft_pts],
        [p[1] for p in shaft_pts],
        label=None,
        color=col,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=style["zorder"],
    )

    if head_b:
        tan_b = _quadratic_bezier_tangent(p_a, ctrl, p_b, t1)
        _emit_curved_arrowhead(
            ax,
            shaft_pts[-1],
            tan_b,
            chord_len=chord,
            mutation_scale=mscale,
            head_length_scale=hl_scale,
            head_width_scale=hw_scale,
            filled=filled,
            color=col,
            linewidth=lw,
            alpha=alpha,
            zorder=style["zorder"],
        )
    if head_a:
        tan_a = _quadratic_bezier_tangent(p_a, ctrl, p_b, t0)
        _emit_curved_arrowhead(
            ax,
            shaft_pts[0],
            (-tan_a[0], -tan_a[1]),
            chord_len=chord,
            mutation_scale=mscale,
            head_length_scale=hl_scale,
            head_width_scale=hw_scale,
            filled=filled,
            color=col,
            linewidth=lw,
            alpha=alpha,
            zorder=style["zorder"],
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

    get_tf = getattr(line, "get_transform", None)
    transform = get_tf() if callable(get_tf) else getattr(line, "transform", None)
    if _is_axes_transform(ax, transform):
        pts = _transform_points(
            ax,
            [(float(xv), float(yv)) for xv, yv in zip(x_arr, y_arr)],
            transform,
        )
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

    ax._handle.add_line(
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
    )


# ---------------------------------------------------------------------------
# Public dispatchers
# ---------------------------------------------------------------------------


def draw_patch(ax: Any, patch: Any) -> Any:
    """Render a Plotato ``Patch`` or duck-typed ``matplotlib.patches.*`` object onto ``ax``."""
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

    # Duck-typed Matplotlib patches (check subclasses before base classes).
    cls_name = type(patch).__name__
    if cls_name == "FancyArrowPatch" or hasattr(patch, "_posA_posB"):
        _draw_fancy_arrow(ax, patch)
        return patch
    if cls_name == "FancyBboxPatch" or callable(getattr(patch, "get_boxstyle", None)):
        _draw_fancy_bbox(ax, patch)
        return patch
    if cls_name == "Arc":
        _draw_arc(ax, patch)
        return patch
    if cls_name == "Wedge" or (
        hasattr(patch, "r")
        and hasattr(patch, "theta1")
        and hasattr(patch, "theta2")
        and hasattr(patch, "center")
    ):
        _draw_wedge(ax, patch)
        return patch
    if cls_name == "Circle" or (
        callable(getattr(patch, "get_radius", None))
        and callable(getattr(patch, "get_center", None))
    ):
        _draw_circle(ax, patch)
        return patch
    if cls_name == "Ellipse" or (
        callable(getattr(patch, "get_center", None))
        and callable(getattr(patch, "get_width", None))
        and callable(getattr(patch, "get_height", None))
    ):
        _draw_ellipse(ax, patch)
        return patch
    if cls_name == "RegularPolygon" or hasattr(patch, "numVertices"):
        _draw_regular_polygon(ax, patch)
        return patch
    if cls_name == "Polygon" or (
        callable(getattr(patch, "get_xy", None))
        and callable(getattr(patch, "get_closed", None))
    ):
        _draw_polygon(ax, patch)
        return patch
    if cls_name == "Rectangle" or (
        callable(getattr(patch, "get_xy", None))
        and callable(getattr(patch, "get_width", None))
        and callable(getattr(patch, "get_height", None))
    ):
        _draw_rectangle(ax, patch)
        return patch

    # Generic fallback for any custom patch exposing `get_verts()`.
    get_verts = getattr(patch, "get_verts", None)
    if callable(get_verts):
        style = _extract_patch_style(patch)
        raw_verts = np.asarray(get_verts(), dtype=np.float64).reshape(-1, 2)
        pts = _transform_points(
            ax,
            [(float(r[0]), float(r[1])) for r in raw_verts],
            style["transform"],
        )
        _emit_closed_polygon(ax, pts, style)
    return patch


def draw_artist(ax: Any, artist: Any) -> Any:
    """Render a Plotato or duck-typed Matplotlib ``Line2D`` or ``Patch`` onto ``ax``."""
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
