"""Vertex generators and style/arrow/Bezier parsers for patch geometry."""

from __future__ import annotations

import logging

import math

_LOGGER = logging.getLogger("plotato")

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
            except ValueError as _exc:
                _LOGGER.debug(
                    "_patches_curves._parse_style_spec: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
    return (name, params)


def _parse_boxstyle(
    boxstyle: object,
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
    boxstyle: object,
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
    arrowstyle: object,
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


def _parse_arrowstyle_tail_width(arrowstyle: object) -> float | None:
    """Return ``tail_width`` scale for ``simple``/``fancy``/``wedge`` styles, else ``None``."""
    if isinstance(arrowstyle, str):
        name, params = _parse_style_spec(arrowstyle)
        if name == "simple":
            return float(params.get("tail_width", 0.2))
        if name == "fancy":
            return float(params.get("tail_width", 0.4))
        if name == "wedge":
            return float(params.get("tail_width", 0.3))
        return None
    cls_name = type(arrowstyle).__name__.lower()
    if cls_name in ("simple", "fancy", "wedge"):
        tw = getattr(arrowstyle, "tail_width", None)
        if tw is not None:
            return float(tw)
        return 0.2 if cls_name == "simple" else (0.4 if cls_name == "fancy" else 0.3)
    return None


def _parse_connectionstyle(connectionstyle: object) -> tuple[str, float]:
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
