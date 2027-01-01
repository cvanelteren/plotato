"""Scale transforms, color formatting, and coordinate helpers for the live editor."""

from __future__ import annotations

import math
from typing import Any

from .colors import rgba_to_hex

_SPEC_TO_LEGEND_LOC: dict[str, str] = {
    "UpperRight": "ur",
    "UpperLeft": "ul",
    "LowerLeft": "ll",
    "LowerRight": "lr",
    "UpperCenter": "uc",
    "LowerCenter": "lc",
    "CenterLeft": "cl",
    "CenterRight": "cr",
    "Center": "c",
    "OuterTop": "t",
    "OuterBottom": "b",
    "OuterLeft": "l",
    "OuterRight": "r",
}


def _rgba_dict_to_hex(color_obj: object) -> str | None:
    """Convert a serialized Rust RGBA dict into a CSS hex color string."""
    if isinstance(color_obj, str):
        return color_obj
    if not isinstance(color_obj, dict):
        return None
    r = float(color_obj.get("r", 0.0))
    g = float(color_obj.get("g", 0.0))
    b = float(color_obj.get("b", 0.0))
    a = float(color_obj.get("a", 1.0))
    return rgba_to_hex((r, g, b, a), include_alpha=(a < 0.999))


def _find_axes_layout(
    layout_doc: dict[str, Any], axes_id: int
) -> dict[str, Any] | None:
    """Find the layout dict for ``axes_id`` inside ``layout_json()``."""
    for ax_l in layout_doc.get("axes") or ():
        if isinstance(ax_l, dict) and int(ax_l.get("axes_id", -1)) == int(axes_id):
            return ax_l
    return None


def _scale_forward(v: float, scale: object) -> float | None:
    """Forward-transform a data scalar through a serialized Rust ``ScaleKind``."""
    if not math.isfinite(v):
        return None
    if scale is None or scale == "Linear":
        return v
    if isinstance(scale, dict):
        if "Log" in scale:
            if v <= 0.0:
                return None
            base = float(scale["Log"].get("base", 10.0))
            if base <= 0.0 or base == 1.0:
                return None
            return math.log(v, base)
        if "SymLog" in scale:
            cfg = scale["SymLog"]
            linthresh = abs(float(cfg.get("linthresh", 1.0)))
            base = float(cfg.get("base", 10.0))
            linscale = max(1e-12, float(cfg.get("linscale", 1.0)))
            if linthresh <= 0.0 or base <= 0.0 or base == 1.0:
                return v
            if abs(v) <= linthresh:
                return (v / linthresh) * linscale
            sign = 1.0 if v >= 0.0 else -1.0
            return sign * (linscale + math.log(abs(v) / linthresh, base))
        if "Logit" in scale:
            if v <= 0.0 or v >= 1.0:
                return None
            return math.log(v / (1.0 - v))
        if "Power" in scale:
            gamma = float(scale["Power"].get("gamma", 1.0))
            if v < 0.0:
                return -((-v) ** gamma)
            return v**gamma
        if "Asinh" in scale:
            lw = max(1e-12, abs(float(scale["Asinh"].get("linear_width", 1.0))))
            return math.asinh(v / lw)
    return v


def _scale_inverse(fv: float, scale: object) -> float | None:
    """Inverse-transform a scaled coordinate back to data space."""
    if not math.isfinite(fv):
        return None
    if scale is None or scale == "Linear":
        return fv
    if isinstance(scale, dict):
        if "Log" in scale:
            base = float(scale["Log"].get("base", 10.0))
            try:
                out = base**fv
            except OverflowError:
                return None
            return out if math.isfinite(out) else None
        if "SymLog" in scale:
            cfg = scale["SymLog"]
            linthresh = abs(float(cfg.get("linthresh", 1.0)))
            base = float(cfg.get("base", 10.0))
            linscale = max(1e-12, float(cfg.get("linscale", 1.0)))
            if abs(fv) <= linscale:
                return (fv / linscale) * linthresh
            sign = 1.0 if fv >= 0.0 else -1.0
            return sign * linthresh * (base ** (abs(fv) - linscale))
        if "Logit" in scale:
            try:
                return 1.0 / (1.0 + math.exp(-fv))
            except OverflowError:
                return 0.0 if fv < 0.0 else 1.0
        if "Power" in scale:
            gamma = float(scale["Power"].get("gamma", 1.0))
            if abs(gamma) < 1e-12:
                return None
            inv_g = 1.0 / gamma
            return -((-fv) ** inv_g) if fv < 0.0 else (fv**inv_g)
        if "Asinh" in scale:
            lw = max(1e-12, abs(float(scale["Asinh"].get("linear_width", 1.0))))
            return lw * math.sinh(fv)
    return fv


def _normalize_scaled(v: float, lo: float, hi: float, scale: object) -> float | None:
    flo = _scale_forward(lo, scale)
    fhi = _scale_forward(hi, scale)
    fv = _scale_forward(v, scale)
    if flo is None or fhi is None or fv is None:
        return None
    span = fhi - flo
    if abs(span) < 1e-12:
        return 0.5
    return (fv - flo) / span


def _unnormalize_scaled(t: float, lo: float, hi: float, scale: object) -> float | None:
    flo = _scale_forward(lo, scale)
    fhi = _scale_forward(hi, scale)
    if flo is None or fhi is None:
        return None
    return _scale_inverse(flo + t * (fhi - flo), scale)


def _data_to_svg_pt(
    x: float,
    y: float,
    *,
    coord_space: str,
    plot_box: dict[str, Any] | None,
    x_bounds: list[float] | None,
    y_bounds: list[float] | None,
    fig_w: float,
    fig_h: float,
    xscale: object = "Linear",
    yscale: object = "Linear",
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[float, float]:
    """Project an artist coordinate into SVG point coordinates, honoring scales and inversions."""
    if coord_space == "figure":
        return (float(x) * fig_w, (1.0 - float(y)) * fig_h)
    if plot_box is None:
        return (fig_w * 0.5, fig_h * 0.5)
    bx = float(plot_box["x"])
    by = float(plot_box["y"])
    bw = float(plot_box["width"])
    bh = float(plot_box["height"])
    if coord_space == "axes":
        return (bx + float(x) * bw, by + (1.0 - float(y)) * bh)
    if x_bounds and y_bounds and len(x_bounds) == 2 and len(y_bounds) == 2:
        x0, x1 = float(x_bounds[0]), float(x_bounds[1])
        y0, y1 = float(y_bounds[0]), float(y_bounds[1])
        u = _normalize_scaled(float(x), x0, x1, xscale)
        v = _normalize_scaled(float(y), y0, y1, yscale)
        if u is None:
            u = 0.5
        if v is None:
            v = 0.5
        if invert_x:
            u = 1.0 - u
        if invert_y:
            v = 1.0 - v
        return (bx + u * bw, by + (1.0 - v) * bh)
    return (bx + 0.5 * bw, by + 0.5 * bh)


def _svg_pt_to_data(
    px: float,
    py: float,
    *,
    plot_box: dict[str, Any],
    x_bounds: list[float],
    y_bounds: list[float],
    xscale: object = "Linear",
    yscale: object = "Linear",
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[float, float] | None:
    """Convert SVG point coordinates back to data coordinates honoring scales and inversions."""
    bw = float(plot_box["width"])
    bh = float(plot_box["height"])
    if bw <= 0.0 or bh <= 0.0:
        return None
    u = (px - float(plot_box["x"])) / bw
    v = 1.0 - (py - float(plot_box["y"])) / bh
    if invert_x:
        u = 1.0 - u
    if invert_y:
        v = 1.0 - v
    dx = _unnormalize_scaled(u, float(x_bounds[0]), float(x_bounds[1]), xscale)
    dy = _unnormalize_scaled(v, float(y_bounds[0]), float(y_bounds[1]), yscale)
    if dx is None or dy is None:
        return None
    return (dx, dy)


def _ordered_bounds(raw_bounds: object, *, inverted: bool) -> list[float]:
    """Return a 2-element axis limit list preserving inverted ordering."""
    if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 2:
        lo, hi = float(raw_bounds[0]), float(raw_bounds[1])
        if inverted and lo < hi:
            return [hi, lo]
        return [lo, hi]
    return [1.0, 0.0] if inverted else [0.0, 1.0]
