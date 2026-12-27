"""Native rounded-rectangle editorial callout cards for Plotato.

Renders crisp rounded-corner callout cards directly through Plotato's native
polygon and text primitives (``ax._handle.add_polygon`` and
``ax._handle.add_annotation``), ensuring identical vector/raster output across
all five backends (``wgpu``, ``SVG``, ``PDF``, ``Typst``, and ``HTML``).
"""

from __future__ import annotations

import contextlib
import json
import math
import textwrap
from dataclasses import dataclass
from typing import Any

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


def _decode_layout(ax: Any) -> dict[str, Any] | None:
    """Decode ``ax._handle.layout_json()`` once, returning ``None`` on failure."""
    with contextlib.suppress(*_LAYOUT_ERRORS):
        parsed = json.loads(ax._handle.layout_json())
        if isinstance(parsed, dict):
            return parsed
    return None


def _is_dark_axes(ax: Any, layout: dict[str, Any] | None = None) -> bool:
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
    ax: Any,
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


def draw_card(
    ax: Any,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str | None = None,
    body: str | None = None,
    subtitle: str | None = None,
    footer: str | None = None,
    radius: float = 0.06,
    facecolor: str | None = None,
    edgecolor: str | None = None,
    accent: str | None = None,
    accent_side: str = "left",
    title_color: str | None = None,
    body_color: str | None = None,
    subtitle_color: str | None = None,
    title_size: float = 10.0,
    body_size: float = 8.6,
    subtitle_size: float = 7.6,
    pad: float = 0.09,
    divider: bool = True,
    shadow: bool = False,
    alpha: float = 0.96,
    linewidth: float = 0.95,
    coords: str = "data",
    wrap_chars: int | None = None,
    zorder: int = 20,
) -> CardHandle:
    """Draw a native rounded-rectangle editorial callout card on ``ax``.

    Parameters
    ----------
    ax : plotato.Axes
        Target axes on which to render the card.
    x, y : float
        Bottom-left corner of the card in data coordinates (``coords="data"``)
        or axes-fraction coordinates in ``[0, 1]`` (``coords="axes"``).
    width, height : float
        Positive card width and height in the selected coordinate system.
    title, body, subtitle, footer : str, optional
        Optional editorial text slots. ``body`` supports explicit ``\\n`` breaks
        and automatic word wrapping.
    radius : float, default 0.06
        Corner rounding fraction relative to card dimensions, safely clamped to
        ``0.45 * min(width, height)`` and aspect-compensated in points so
        corners remain visually circular.
    facecolor, edgecolor : str, optional
        Card background and border colors. Defaults adapt automatically to the
        active light or dark figure theme.
    accent : str, optional
        Optional highlight stripe color.
    accent_side : {"left", "top"}, default "left"
        Placement of the optional ``accent`` stripe inside the card edge.
    title_color, body_color, subtitle_color : str, optional
        Optional typography colors (defaulting to theme-aware inks).
    title_size, body_size, subtitle_size : float
        Font sizes in points for the heading, body copy, and subtitle/footer.
    pad : float, default 0.09
        Inner padding fraction relative to the card's minor visual dimension.
    divider : bool, default True
        Whether to draw a crisp hairline divider separating the header from
        body/footer content.
    shadow : bool, default False
        Whether to render a subtle offset drop shadow behind the card.
    alpha : float, default 0.96
        Card surface opacity in ``[0, 1]``.
    linewidth : float, default 0.95
        Card border stroke width in points.
    coords : {"data", "axes"}, default "data"
        Coordinate space for ``(x, y, width, height)``.
    wrap_chars : int, optional
        Explicit maximum characters per line for ``body`` text. When ``None``,
        inferred automatically from the card's inner point width.
    zorder : int, default 20
        Drawing order hint stored on the returned :class:`CardHandle`.

    Returns
    -------
    CardHandle
        Handle storing the card's logical bounds, resolved data bounds, and
        text metadata.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> t = np.linspace(0.0, 12.0, 80)
    >>> y = 2.4 * np.exp(-0.18 * t) + 0.08 * rng.standard_normal(t.size)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(t, y, color="#1f77b4")
    >>> ax.format(xlabel="Time ($t$, h)", ylabel="Concentration ($C$, mM)")
    >>> card = plt.draw_card(ax, 0.52, 0.58, 0.42, 0.34, coords="axes", title="Half-life", body="t_1/2 = 3.85 h", accent="#1f77b4")
    >>> assert card.coords == "axes" and len(fig.to_svg()) > 0
    """
    coord_mode = str(coords).strip().lower()
    if coord_mode not in ("data", "axes"):
        raise ValueError(f"coords must be 'data' or 'axes', got {coords!r}")

    side_mode = str(accent_side).strip().lower()
    if side_mode not in ("left", "top"):
        raise ValueError(f"accent_side must be 'left' or 'top', got {accent_side!r}")

    xf = float(x)
    yf = float(y)
    wf = float(width)
    hf = float(height)
    if not (
        math.isfinite(xf)
        and math.isfinite(yf)
        and math.isfinite(wf)
        and math.isfinite(hf)
    ):
        raise ValueError("Card x, y, width, and height must be finite numbers")
    if wf <= 0.0 or hf <= 0.0:
        raise ValueError(f"Card width and height must be positive, got ({wf}, {hf})")

    alpha_clamped = max(0.0, min(1.0, float(alpha)))
    lw_clamped = max(0.0, float(linewidth))
    decoded_layout = _decode_layout(ax)
    layout_arg = decoded_layout if decoded_layout is not None else {}
    xlim, ylim, pb_w, pb_h, has_bounds = _get_axes_geometry(ax, layout=layout_arg)
    x_lo, x_hi = xlim
    y_lo, y_hi = ylim
    x_span = x_hi - x_lo
    y_span = y_hi - y_lo

    if coord_mode == "axes":
        dx0 = x_lo + xf * x_span
        dx1 = x_lo + (xf + wf) * x_span
        dy0 = y_lo + yf * y_span
        dy1 = y_lo + (yf + hf) * y_span
        eff_span_x = abs(x_span)
        eff_span_y = abs(y_span)
    else:
        dx0 = xf
        dx1 = xf + wf
        dy0 = yf
        dy1 = yf + hf
        if has_bounds:
            eff_span_x = abs(x_span)
            eff_span_y = abs(y_span)
        else:
            # Empty axes with default (0, 1) bounds: estimate final autoscaled span
            eff_span_x = max(abs(x_span), wf * 1.12)
            eff_span_y = max(abs(y_span), hf * 1.12)

    pt_per_dx = pb_w / max(eff_span_x, 1e-12)
    pt_per_dy = pb_h / max(eff_span_y, 1e-12)

    # Delegate standard data-space cards directly to native Rust plotato-core when available
    native_add_card = getattr(ax._handle, "add_card", None)
    aspect_ratio = pt_per_dx / max(pt_per_dy, 1e-12)
    if (
        native_add_card is not None
        and coord_mode == "data"
        and x_span > 0.0
        and y_span > 0.0
        and 0.5 <= aspect_ratio <= 2.0
        and title_color is None
        and body_color is None
        and subtitle_color is None
        and wrap_chars is None
        and math.isclose(float(pad), 0.09, abs_tol=1e-9)
        and math.isclose(float(linewidth), 0.95, abs_tol=1e-9)
        and math.isclose(float(subtitle_size), 7.6, abs_tol=1e-9)
    ):
        raw_r = max(0.0, float(radius))
        r_data = min(raw_r * max(wf, hf), 0.45 * min(wf, hf)) if raw_r > 0.0 else 0.0
        native_add_card(
            ax._id,
            xf,
            yf,
            wf,
            hf,
            title=str(title) if title is not None else None,
            body=str(body) if body is not None else None,
            subtitle=str(subtitle) if subtitle is not None else None,
            footer=str(footer) if footer is not None else None,
            radius=float(r_data),
            facecolor=str(facecolor) if facecolor is not None else None,
            edgecolor=str(edgecolor) if edgecolor is not None else None,
            accent=(
                str(accent)
                if accent is not None and str(accent).strip().lower() != "none"
                else None
            ),
            accent_left=(side_mode == "left"),
            divider=bool(divider),
            shadow=bool(shadow),
            alpha=float(alpha_clamped),
            title_size=float(title_size),
            body_size=float(body_size),
        )
        return CardHandle(
            x=xf,
            y=yf,
            width=wf,
            height=hf,
            coords=coord_mode,
            data_bounds=(min(dx0, dx1), min(dy0, dy1), max(dx0, dx1), max(dy0, dy1)),
            title=title,
            subtitle=subtitle,
            body=body,
            footer=footer,
            zorder=int(zorder),
        )

    card_w_pt = max(1.0, abs(dx1 - dx0) * pt_per_dx)
    card_h_pt = max(1.0, abs(dy1 - dy0) * pt_per_dy)
    minor_pt = min(card_w_pt, card_h_pt)
    major_pt = max(card_w_pt, card_h_pt)

    # Visual left/bottom anchor in data space (respects inverted axes cleanly)
    vis_x0 = dx0 if x_span >= 0.0 else dx1
    vis_y0 = dy0 if y_span >= 0.0 else dy1
    vis_dx = dx1 - dx0 if x_span >= 0.0 else dx0 - dx1
    vis_dy = dy1 - dy0 if y_span >= 0.0 else dy0 - dy1

    def _pt_to_data(px_pt: float, py_pt: float) -> list[float]:
        return [
            vis_x0 + (px_pt / card_w_pt) * vis_dx,
            vis_y0 + (py_pt / card_h_pt) * vis_dy,
        ]

    def _poly_pt_to_data(pts_pt: list[list[float]]) -> list[list[float]]:
        return [_pt_to_data(px, py) for px, py in pts_pt]

    # Theme-aware defaults
    dark = _is_dark_axes(ax, layout=layout_arg)
    face_col = (
        str(facecolor)
        if facecolor is not None
        else (_DARK_FACE if dark else _LIGHT_FACE)
    )
    edge_col = (
        str(edgecolor)
        if edgecolor is not None
        else (_DARK_EDGE if dark else _LIGHT_EDGE)
    )
    t_col = (
        str(title_color)
        if title_color is not None
        else (_DARK_TITLE if dark else _LIGHT_TITLE)
    )
    b_col = (
        str(body_color)
        if body_color is not None
        else (_DARK_BODY if dark else _LIGHT_BODY)
    )
    s_col = (
        str(subtitle_color)
        if subtitle_color is not None
        else (_DARK_SUBTITLE if dark else _LIGHT_SUBTITLE)
    )
    div_col = _DARK_DIVIDER if dark else _LIGHT_DIVIDER

    # Corner radius in visual points (strictly circular, safely clamped <= 0.45 * minor)
    raw_radius = max(0.0, float(radius))
    if raw_radius <= 0.0:
        r_pt = 0.0
    else:
        r_pt = min(raw_radius * major_pt, 0.45 * minor_pt)

    card_poly_pt = _rounded_rect_points(
        0.0, 0.0, card_w_pt, card_h_pt, r_pt, r_pt, n_arc=12
    )

    # 1. Optional subtle drop shadow underneath the card
    if shadow and alpha_clamped > 0.0:
        sh_dx = max(1.4, min(3.2, 0.024 * minor_pt + 1.2))
        sh_dy = -max(1.6, min(3.4, 0.026 * minor_pt + 1.4))
        shadow_poly_pt = [[px + sh_dx, py + sh_dy] for px, py in card_poly_pt]
        shadow_alpha = (0.24 if dark else 0.14) * alpha_clamped
        ax._handle.add_polygon(
            ax._id,
            _poly_pt_to_data(shadow_poly_pt),
            facecolor=_SHADOW_COLOR,
            edgecolor="none",
            edgewidth=0.0,
            alpha=float(shadow_alpha),
        )

    # 2. Main rounded card surface + border
    no_edge = lw_clamped <= 0.0 or edge_col.strip().lower() == "none"
    ax._handle.add_polygon(
        ax._id,
        _poly_pt_to_data(card_poly_pt),
        facecolor=face_col,
        edgecolor="none" if no_edge else edge_col,
        edgewidth=0.0 if no_edge else lw_clamped,
        alpha=float(alpha_clamped),
    )

    # Compute inner padding in points
    pad_frac = max(0.0, min(0.35, float(pad)))
    pad_y_pt = pad_frac * minor_pt
    pad_x_pt = pad_frac * minor_pt * 1.15
    if pad_frac > 0.0:
        pad_y_pt = max(3.5, pad_y_pt)
        pad_x_pt = max(4.5, pad_x_pt)

    content_left_pt = pad_x_pt
    content_right_pt = card_w_pt - pad_x_pt
    content_top_pt = card_h_pt - pad_y_pt
    content_bottom_pt = pad_y_pt

    # 3. Optional accent stripe inside the left or top edge
    has_accent = bool(accent) and str(accent).strip().lower() != "none"
    if has_accent:
        accent_col = str(accent)
        if side_mode == "left":
            bar_w_pt = max(2.2, min(3.6, 0.032 * card_w_pt))
            bar_inset_x = max(3.6, min(6.5, r_pt * 0.62 + 1.8))
            bar_inset_y = max(4.2, min(9.5, r_pt * 0.85 + 2.0))
            if card_h_pt - 2.0 * bar_inset_y < 0.35 * card_h_pt:
                bar_inset_y = 0.2 * card_h_pt
            bar_h_pt = max(1.0, card_h_pt - 2.0 * bar_inset_y)
            bar_r = min(0.45 * bar_w_pt, 0.45 * bar_h_pt)
            accent_poly_pt = _rounded_rect_points(
                bar_inset_x,
                bar_inset_y,
                bar_w_pt,
                bar_h_pt,
                bar_r,
                bar_r,
                n_arc=6,
            )
            ax._handle.add_polygon(
                ax._id,
                _poly_pt_to_data(accent_poly_pt),
                facecolor=accent_col,
                edgecolor="none",
                edgewidth=0.0,
                alpha=float(min(1.0, alpha_clamped + 0.04)),
            )
            content_left_pt = max(
                content_left_pt,
                bar_inset_x + bar_w_pt + max(4.8, 0.72 * pad_x_pt),
            )
        else:
            bar_h_pt = max(2.2, min(3.6, 0.055 * card_h_pt))
            bar_inset_y = max(3.4, min(6.0, r_pt * 0.62 + 1.6))
            bar_inset_x = max(4.5, min(9.5, r_pt * 0.85 + 2.0))
            if card_w_pt - 2.0 * bar_inset_x < 0.35 * card_w_pt:
                bar_inset_x = 0.2 * card_w_pt
            bar_w_pt = max(1.0, card_w_pt - 2.0 * bar_inset_x)
            bar_r = min(0.45 * bar_h_pt, 0.45 * bar_w_pt)
            accent_poly_pt = _rounded_rect_points(
                bar_inset_x,
                card_h_pt - bar_inset_y - bar_h_pt,
                bar_w_pt,
                bar_h_pt,
                bar_r,
                bar_r,
                n_arc=6,
            )
            ax._handle.add_polygon(
                ax._id,
                _poly_pt_to_data(accent_poly_pt),
                facecolor=accent_col,
                edgecolor="none",
                edgewidth=0.0,
                alpha=float(min(1.0, alpha_clamped + 0.04)),
            )
            content_top_pt = min(
                content_top_pt,
                card_h_pt - bar_inset_y - bar_h_pt - max(4.2, 0.68 * pad_y_pt),
            )

    avail_w_pt = max(8.0, content_right_pt - content_left_pt)
    avail_h_pt = max(8.0, content_top_pt - content_bottom_pt)

    # Prepare text lines
    sub_size = max(4.0, float(subtitle_size))
    tit_size = max(4.0, float(title_size))
    bod_size = max(4.0, float(body_size))
    ftr_size = max(4.0, sub_size * 0.96)

    sub_lines = [ln.strip() for ln in str(subtitle).split("\n")] if subtitle else []
    sub_lines = [ln for ln in sub_lines if ln]
    tit_lines = [ln.strip() for ln in str(title).split("\n")] if title else []
    tit_lines = [ln for ln in tit_lines if ln]

    if body:
        if wrap_chars is not None:
            max_chars = max(1, int(wrap_chars))
        else:
            max_chars = max(10, int(avail_w_pt / max(1.0, bod_size * 0.54)))
        body_lines = _wrap_paragraphs(str(body), max_chars)
    else:
        body_lines = []

    ftr_lines = [ln.strip() for ln in str(footer).split("\n")] if footer else []
    ftr_lines = [ln for ln in ftr_lines if ln]

    has_header = bool(sub_lines or tit_lines)
    has_body = bool(body_lines)
    has_footer = bool(ftr_lines)
    show_divider = bool(divider) and has_header and (has_body or has_footer)

    # Measure natural vertical flow in points
    sub_lh = sub_size * 1.24
    tit_lh = tit_size * 1.22
    bod_lh = bod_size * 1.32
    ftr_lh = ftr_size * 1.22

    gap_sub_tit = sub_size * 0.22 if (sub_lines and tit_lines) else 0.0
    div_top_gap = max(2.8, bod_size * 0.36) if show_divider else 0.0
    div_h = 0.75 if show_divider else 0.0
    div_bot_gap = max(3.2, bod_size * 0.42) if show_divider else 0.0
    gap_hdr_bod = (
        max(2.6, bod_size * 0.34)
        if (has_header and has_body and not show_divider)
        else 0.0
    )
    gap_bod_ftr = (
        max(3.0, ftr_size * 0.45) if (has_footer and (has_body or has_header)) else 0.0
    )

    header_h = len(sub_lines) * sub_lh + gap_sub_tit + len(tit_lines) * tit_lh
    body_h = sum(bod_lh if ln else bod_lh * 0.52 for ln in body_lines)
    footer_h = len(ftr_lines) * ftr_lh
    divider_block_h = div_top_gap + div_h + div_bot_gap

    total_h = header_h + divider_block_h + gap_hdr_bod + body_h + gap_bod_ftr + footer_h

    # Gracefully scale spacing & text if card is compact
    text_scale = 1.0
    if total_h > avail_h_pt and total_h > 1e-6:
        fit = avail_h_pt / total_h
        if fit < 0.85:
            text_scale = max(0.62, fit / 0.85)
        sub_lh *= fit
        tit_lh *= fit
        bod_lh *= fit
        ftr_lh *= fit
        gap_sub_tit *= fit
        div_top_gap *= fit
        div_bot_gap *= fit
        gap_hdr_bod *= fit
        gap_bod_ftr *= fit
        header_h *= fit
        body_h *= fit
        footer_h *= fit
        divider_block_h = div_top_gap + div_h + div_bot_gap
        total_h = (
            header_h + divider_block_h + gap_hdr_bod + body_h + gap_bod_ftr + footer_h
        )

    eff_sub_size = sub_size * text_scale
    eff_tit_size = tit_size * text_scale
    eff_bod_size = bod_size * text_scale
    eff_ftr_size = ftr_size * text_scale

    # Optical vertical anchoring inside the content box
    slack_pt = max(0.0, avail_h_pt - total_h)
    if has_footer:
        cursor_pt = content_top_pt - 0.14 * slack_pt
    else:
        # Slightly above geometric center for clean editorial balance
        cursor_pt = content_top_pt - 0.42 * slack_pt

    def _emit_text(line: str, y_center_pt: float, color: str, size: float) -> None:
        tx, ty = _pt_to_data(content_left_pt, y_center_pt)
        ax._handle.add_annotation(
            ax._id,
            line,
            tx,
            ty,
            color=color,
            font_size=float(size),
            align="left",
        )

    # 4. Subtitle eyebrow
    for ln in sub_lines:
        _emit_text(ln, cursor_pt - 0.5 * sub_lh, s_col, eff_sub_size)
        cursor_pt -= sub_lh
    cursor_pt -= gap_sub_tit

    # 5. Title heading
    for ln in tit_lines:
        _emit_text(ln, cursor_pt - 0.5 * tit_lh, t_col, eff_tit_size)
        cursor_pt -= tit_lh

    # 6. Hairline divider rendered as a thin polygon so it always layers cleanly
    #    above the card surface across all five backends (wgpu, SVG, PDF, Typst, HTML).
    if show_divider:
        cursor_pt -= div_top_gap
        div_y0 = cursor_pt - div_h
        div_y1 = cursor_pt
        div_poly_pt = [
            [content_left_pt, div_y0],
            [content_right_pt, div_y0],
            [content_right_pt, div_y1],
            [content_left_pt, div_y1],
        ]
        ax._handle.add_polygon(
            ax._id,
            _poly_pt_to_data(div_poly_pt),
            facecolor=div_col,
            edgecolor="none",
            edgewidth=0.0,
            alpha=float(min(1.0, alpha_clamped * 0.9)),
        )
        cursor_pt -= div_h + div_bot_gap
    else:
        cursor_pt -= gap_hdr_bod

    # 7. Wrapped multi-line body copy
    for ln in body_lines:
        if not ln:
            cursor_pt -= bod_lh * 0.52
            continue
        _emit_text(ln, cursor_pt - 0.5 * bod_lh, b_col, eff_bod_size)
        cursor_pt -= bod_lh

    # 8. Optional muted footer pinned neatly near bottom edge
    if has_footer:
        ftr_top_pt = min(
            cursor_pt - gap_bod_ftr,
            content_bottom_pt + footer_h + 0.08 * slack_pt,
        )
        ftr_top_pt = max(ftr_top_pt, content_bottom_pt + footer_h)
        fcur = ftr_top_pt
        for ln in ftr_lines:
            _emit_text(ln, fcur - 0.5 * ftr_lh, s_col, eff_ftr_size)
            fcur -= ftr_lh

    return CardHandle(
        x=xf,
        y=yf,
        width=wf,
        height=hf,
        coords=coord_mode,
        data_bounds=(min(dx0, dx1), min(dy0, dy1), max(dx0, dx1), max(dy0, dy1)),
        title=title,
        subtitle=subtitle,
        body=body,
        footer=footer,
        zorder=int(zorder),
    )


__all__ = [
    "CardHandle",
    "draw_card",
]
