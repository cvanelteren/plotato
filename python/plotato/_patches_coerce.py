"""Color, linestyle, marker, hatch, and transform coercion helpers for patches."""

from __future__ import annotations

import logging

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING
from ._typing import TransformLike

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

_LOGGER = logging.getLogger("plotato")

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


def _coerce_color(value: object) -> str | None:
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


def _normalize_linestyle(ls: object) -> str | None:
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
        except (TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_patches_coerce._normalize_linestyle: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
        return "--"
    return "-"


def _normalize_marker(marker: object) -> str | None:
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


def _normalize_hatch(hatch: object, *, strict: bool = False) -> str | None:
    """Normalize Matplotlib hatch strings (preserving repeated/combined density tokens)."""
    if hatch is None:
        return None
    s = str(hatch).strip()
    if not s or s.lower() == "none":
        return None
    low = s.lower()
    if low in ("slash", "backslash", "cross", "plus", "horizontal", "vertical", "dots"):
        return low
    if strict:
        bad = [ch for ch in low if ch not in _SUPPORTED_HATCH_CHARS and ch != "*"]
        if bad:
            raise ValueError(
                f"Invalid hatch pattern {hatch!r}: unsupported character(s) {''.join(bad)!r}; "
                "allowed characters are / \\ | - + x X o O . *"
            )
    kept = "".join(
        "+" if ch == "*" else ch
        for ch in low
        if ch in _SUPPORTED_HATCH_CHARS or ch == "*"
    )
    return kept or None


def _is_axes_transform(ax: Axes | _AxesMixinHost, transform: TransformLike) -> bool:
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


def _is_geo_or_wcs_transform(transform: TransformLike) -> bool:
    if transform is None:
        return False
    if hasattr(transform, "proj4_init") or hasattr(transform, "to_proj4"):
        return True
    cls_name = type(transform).__name__
    if cls_name in ("WcsTransform", "Proj"):
        return True
    return False


def _needs_point_transform(ax: Axes | _AxesMixinHost, transform: TransformLike) -> bool:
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
    ax: Axes | _AxesMixinHost,
    points: Sequence[tuple[float, float]],
    transform: TransformLike,
    *,
    state: dict[str, Any] | None = None,
    layout_doc: dict[str, object] | None = None,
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
    ax: Axes | _AxesMixinHost,
    points: Sequence[tuple[float, float]],
    transform: TransformLike,
) -> list[tuple[float, float]]:
    return _transform_points_with_state(ax, points, transform)


def _axes_limits(ax: Axes | _AxesMixinHost, axis: str) -> tuple[float, float]:
    getter = getattr(ax, f"get_{axis}lim", None)
    if callable(getter):
        try:
            raw_lim = getter()
            if not (isinstance(raw_lim, (tuple, list)) and len(raw_lim) == 2):
                return (0.0, 1.0)
            lo, hi = raw_lim
            lo_f, hi_f = float(lo), float(hi)
            if math.isfinite(lo_f) and math.isfinite(hi_f) and abs(hi_f - lo_f) > 1e-12:
                return (lo_f, hi_f)
        except (ValueError, TypeError, RuntimeError):
            return (0.0, 1.0)
    return (0.0, 1.0)
