"""Geometry, theme detection, and text-wrapping helpers for Plotato cards."""

from __future__ import annotations

import contextlib
import json
import math
import textwrap
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

from ._bridge import axes_bridge

# Theme-aware palette tokens (warm editorial light & dark surfaces)
_LIGHT_FACE = "#faf8f5"
_LIGHT_EDGE = "#d6cfc7"
_LIGHT_TITLE = "#191411"
_LIGHT_BODY = "#443a33"
_LIGHT_SUBTITLE = "#7c6e63"
_LIGHT_DIVIDER = "#e3dbd2"

_DARK_FACE = "#211b17"
_DARK_EDGE = "#3d3129"
_DARK_TITLE = "#f6efe7"
_DARK_BODY = "#d6cabf"
_DARK_SUBTITLE = "#a8988b"
_DARK_DIVIDER = "#4b3d33"

_SHADOW_COLOR = "#000000"


@dataclass(frozen=True)
class CardHandle:
    """Lightweight handle storing geometry and metadata for a rendered card.

    Parameters
    ----------
    x : float
        Bottom-left horizontal origin in the requested coordinate system (``data`` or ``axes``).
    y : float
        Bottom-left vertical origin in the requested coordinate system (``data`` or ``axes``).
    width : float
        Positive card width in ``coords`` units.
    height : float
        Positive card height in ``coords`` units.
    coords : {'data', 'axes'}
        Coordinate space in which ``(x, y, width, height)`` were specified.
    data_bounds : tuple of (float, float, float, float)
        Resolved ``(xmin, ymin, xmax, ymax)`` bounding box of the card in data coordinates.
    title : str, optional
        Heading text displayed at the top of the card.
    subtitle : str, optional
        Secondary eyebrow/subtitle line displayed beside or beneath the title.
    body : str, optional
        Body copy text rendered inside the card.
    footer : str, optional
        Small footer attribution or note line rendered along the bottom edge.
    zorder : int, default 20
        Drawing order hint recorded for the card primitives.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 10.0, 50)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x))
    >>> handle = plt.draw_card(ax, 0.55, 0.62, 0.38, 0.30, coords="axes", title="Peak", body="Max amplitude near 1.0")
    >>> assert isinstance(handle, plt.CardHandle) and handle.title == "Peak"
    """

    x: float
    y: float
    width: float
    height: float
    coords: str
    data_bounds: tuple[float, float, float, float]
    title: str | None = None
    subtitle: str | None = None
    body: str | None = None
    footer: str | None = None
    zorder: int = 20


def _find_axes_layout(layout: dict[str, Any], axes_id: int) -> dict[str, Any] | None:
    """Recursively locate the layout entry for ``axes_id`` in ``layout_json()``."""
    from ._spec_tree import find_axes_layout

    return find_axes_layout(
        layout,
        axes_id,
        inherit_host_plot_box=True,
        require_plot_box=True,
    )


_LAYOUT_ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    RuntimeError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)


def _decode_layout(ax: Axes | _AxesMixinHost) -> dict[str, Any] | None:
    """Decode the solved axes layout dictionary once, returning ``None`` on failure."""
    with contextlib.suppress(*_LAYOUT_ERRORS):
        parsed = axes_bridge(ax).layout()
        if isinstance(parsed, dict):
            return parsed
    return None


def _is_dark_axes(
    ax: Axes | _AxesMixinHost, layout: dict[str, Any] | None = None
) -> bool:
    """Detect whether ``ax`` belongs to a dark-themed figure."""
    with contextlib.suppress(*_LAYOUT_ERRORS):
        fig = getattr(ax, "_figure", None)
        theme = getattr(fig, "_theme", None)
        if isinstance(theme, str) and "dark" in theme.lower():
            return True

    with contextlib.suppress(*_LAYOUT_ERRORS):
        if layout is None:
            layout = _decode_layout(ax)
        if layout is None:
            return False
        theme_obj = layout.get("theme") or {}
        name = theme_obj.get("name")
        if isinstance(name, str) and "dark" in name.lower():
            return True
        bg = theme_obj.get("axes_facecolor") or theme_obj.get("figure_facecolor")
        if isinstance(bg, dict) and {"r", "g", "b"}.issubset(bg):
            lum = (
                0.2126 * float(bg["r"])
                + 0.7152 * float(bg["g"])
                + 0.0722 * float(bg["b"])
            )
            return lum < 0.42
    return False


def _get_axes_geometry(
    ax: Axes | _AxesMixinHost,
    layout: dict[str, Any] | None = None,
) -> tuple[tuple[float, float], tuple[float, float], float, float, bool]:
    """Return ``(xlim, ylim, plot_w_pt, plot_h_pt, has_explicit_or_data_bounds)``."""
    xlim: tuple[float, float] = (0.0, 1.0)
    ylim: tuple[float, float] = (0.0, 1.0)
    pb_w = 240.0
    pb_h = 180.0
    has_bounds = False

    fmt_meta = getattr(ax, "_format_meta", None) or {}
    if "xlim" in fmt_meta or "ylim" in fmt_meta:
        has_bounds = True

    if layout is None:
        layout = _decode_layout(ax)

    ax_lay: dict[str, Any] | None = None
    if layout is not None:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            ax_lay = _find_axes_layout(layout, int(ax._id))

    resolved_x = False
    if "xlim" in fmt_meta:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            raw_x = fmt_meta["xlim"]
            if (
                len(raw_x) == 2
                and math.isfinite(float(raw_x[0]))
                and math.isfinite(float(raw_x[1]))
                and abs(float(raw_x[1]) - float(raw_x[0])) > 1e-15
            ):
                xlim = (float(raw_x[0]), float(raw_x[1]))
                resolved_x = True
    if not resolved_x and ax_lay is not None and "x_bounds" in ax_lay:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            raw_x = ax_lay["x_bounds"]
            if (
                len(raw_x) == 2
                and math.isfinite(float(raw_x[0]))
                and math.isfinite(float(raw_x[1]))
                and abs(float(raw_x[1]) - float(raw_x[0])) > 1e-15
            ):
                xlim = (float(raw_x[0]), float(raw_x[1]))
                resolved_x = True
    if not resolved_x:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            raw_x = ax.get_xlim()
            if (
                len(raw_x) == 2
                and math.isfinite(float(raw_x[0]))
                and math.isfinite(float(raw_x[1]))
                and abs(float(raw_x[1]) - float(raw_x[0])) > 1e-15
            ):
                xlim = (float(raw_x[0]), float(raw_x[1]))

    resolved_y = False
    if "ylim" in fmt_meta:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            raw_y = fmt_meta["ylim"]
            if (
                len(raw_y) == 2
                and math.isfinite(float(raw_y[0]))
                and math.isfinite(float(raw_y[1]))
                and abs(float(raw_y[1]) - float(raw_y[0])) > 1e-15
            ):
                ylim = (float(raw_y[0]), float(raw_y[1]))
                resolved_y = True
    if not resolved_y and ax_lay is not None and "y_bounds" in ax_lay:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            raw_y = ax_lay["y_bounds"]
            if (
                len(raw_y) == 2
                and math.isfinite(float(raw_y[0]))
                and math.isfinite(float(raw_y[1]))
                and abs(float(raw_y[1]) - float(raw_y[0])) > 1e-15
            ):
                ylim = (float(raw_y[0]), float(raw_y[1]))
                resolved_y = True
    if not resolved_y:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            raw_y = ax.get_ylim()
            if (
                len(raw_y) == 2
                and math.isfinite(float(raw_y[0]))
                and math.isfinite(float(raw_y[1]))
                and abs(float(raw_y[1]) - float(raw_y[0])) > 1e-15
            ):
                ylim = (float(raw_y[0]), float(raw_y[1]))

    if ax_lay is not None:
        with contextlib.suppress(*_LAYOUT_ERRORS):
            pb = ax_lay.get("plot_box") or {}
            w = float(pb.get("width", pb_w))
            h = float(pb.get("height", pb_h))
            if math.isfinite(w) and w > 1.0:
                pb_w = w
            if math.isfinite(h) and h > 1.0:
                pb_h = h
            xb = ax_lay.get("x_bounds")
            yb = ax_lay.get("y_bounds")
            if (
                isinstance(xb, list)
                and len(xb) == 2
                and (abs(float(xb[0])) > 1e-9 or abs(float(xb[1]) - 1.0) > 1e-9)
            ):
                has_bounds = True
            if (
                isinstance(yb, list)
                and len(yb) == 2
                and (abs(float(yb[0])) > 1e-9 or abs(float(yb[1]) - 1.0) > 1e-9)
            ):
                has_bounds = True

    return xlim, ylim, pb_w, pb_h, has_bounds


def _rounded_rect_points(
    x: float,
    y: float,
    width: float,
    height: float,
    rx: float,
    ry: float,
    *,
    n_arc: int = 12,
) -> list[list[float]]:
    """Generate counter-clockwise vertices for a rounded rectangle.

    Uses ``n_arc`` circular-arc segments per corner (yielding ``4 * (n_arc + 1)``
    vertices when rounded, or 4 vertices when ``rx`` or ``ry`` is zero).
    """
    rx = max(0.0, min(float(rx), float(width) * 0.45))
    ry = max(0.0, min(float(ry), float(height) * 0.45))
    if rx <= 1e-12 or ry <= 1e-12:
        return [
            [x, y],
            [x + width, y],
            [x + width, y + height],
            [x, y + height],
        ]

    steps = max(2, int(n_arc))
    corners = (
        (x + width - rx, y + ry, -0.5 * math.pi, 0.0),
        (x + width - rx, y + height - ry, 0.0, 0.5 * math.pi),
        (x + rx, y + height - ry, 0.5 * math.pi, math.pi),
        (x + rx, y + ry, math.pi, 1.5 * math.pi),
    )
    pts: list[list[float]] = []
    for cx, cy, a0, a1 in corners:
        for i in range(steps + 1):
            theta = a0 + (a1 - a0) * (i / steps)
            pts.append([cx + rx * math.cos(theta), cy + ry * math.sin(theta)])
    return pts


def _wrap_paragraphs(text: str, width: int) -> list[str]:
    """Word-wrap text while preserving explicit ``\\n`` line breaks."""
    width = max(1, int(width))
    out: list[str] = []
    for raw_line in str(text).split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            out.append("")
        else:
            wrapped = textwrap.wrap(
                stripped,
                width=width,
                break_long_words=True,
                break_on_hyphens=True,
            )
            out.extend(wrapped if wrapped else [""])
    return out
