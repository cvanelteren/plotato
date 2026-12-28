"""Hawkeye inset and curved text plotting helpers for Plotato."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._extra_bio_geo_circos import _GEO_PROJECTION_ALIASES
from ._extra_helpers import _find_axes_bounds_from_layout, _find_axes_layout_entry


def _anchor_to_bounds(
    anchor: str | Sequence[float], size: float | Sequence[float]
) -> list[float]:
    if isinstance(size, Sequence) and not isinstance(size, (str, bytes)):
        w, h = float(size[0]), float(size[1])
    else:
        w = h = float(size)
    if isinstance(anchor, Sequence) and not isinstance(anchor, (str, bytes)):
        return [float(anchor[0]), float(anchor[1]), w, h]
    key = str(anchor).strip().lower()
    pad = 0.03
    if key in ("ur", "upper right"):
        return [1.0 - w - pad, 1.0 - h - pad, w, h]
    if key in ("ul", "upper left"):
        return [pad, 1.0 - h - pad, w, h]
    if key in ("ll", "lower left"):
        return [pad, pad, w, h]
    if key in ("lr", "lower right"):
        return [1.0 - w - pad, pad, w, h]
    if key in ("uc", "upper center"):
        return [0.5 - 0.5 * w, 1.0 - h - pad, w, h]
    if key in ("lc", "lower center"):
        return [0.5 - 0.5 * w, pad, w, h]
    return [1.0 - w - pad, 1.0 - h - pad, w, h]


def hawkeye(
    ax: Axes,
    extent: Sequence[float],
    bounds: Sequence[float] | None = None,
    proj: str = "pcarree",
    box_color: str = "#d62728",
    box_lw: float = 1.5,
    *,
    size: float | Sequence[float] = 0.25,
    anchor: str | Sequence[float] = "ur",
    connector: bool = True,
    shape: str = "box",
    target: str = "box",
    indicator_kw: Mapping[str, Any] | None = None,
    overview_extent: Sequence[float] | None = None,
) -> Any:
    """Add an inset geographic overview map highlighting a region or target point.

    Creates a cartographic inset axes inside ``ax`` showing global or regional
    context with coastlines and graticules, highlighting either a bounding box
    ``(lon0, lon1, lat0, lat1)`` or a single study coordinate ``(lon, lat)``.

    Parameters
    ----------
    ax : Axes
        Host Plotato axes onto which the geographic overview inset is placed.
    extent : sequence of float
        Either a 4-element bounding box ``(lon0, lon1, lat0, lat1)`` in degrees
        or a 2-element target coordinate ``(lon, lat)`` in degrees.
    bounds : sequence of float, optional
        Explicit inset position ``[x0, y0, width, height]`` in axes-fraction
        coordinates ``[0, 1]``. Overrides ``anchor`` and ``size`` when provided.
    proj : str, default 'pcarree'
        Geographic projection name or alias for the overview inset (for example
        ``'pcarree'``, ``'robinson'``, ``'orthographic'``, ``'mollweide'``,
        ``'equal_earth'``, ``'mercator'``, ``'npstere'``, ``'spstere'``).
    box_color : str, default '#d62728'
        Highlight color for the region indicator box/circle and optional connector.
    box_lw : float, default 1.5
        Stroke width in points for the region indicator outline.
    size : float or sequence of (float, float), default 0.25
        Inset width and height in axes-fraction units when ``bounds`` is ``None``
        and ``extent`` is a 2-tuple point.
    anchor : str or sequence of (float, float), default 'ur'
        Corner anchor string (``'ur'``, ``'ul'``, ``'ll'``, ``'lr'``, ``'uc'``,
        ``'lc'``) or ``(x0, y0)`` axes-fraction origin when ``bounds`` is ``None``.
    connector : bool, default True
        When ``extent`` is a 2-tuple ``(lon, lat)``, draw a dashed leader line
        from the host point to the overview inset.
    shape : {'box', 'circle'}, default 'box'
        Outer frame guide style for point-mode overview insets.
    target : {'box', 'circle'}, default 'box'
        Indicator marker geometry drawn inside the overview map to mark ``extent``.
    indicator_kw : Mapping of str to Any, optional
        Style overrides for the indicator geometry (keys ``color``/``edgecolor``
        and ``linewidth``/``lw``).
    overview_extent : sequence of float, optional
        Optional ``(lon0, lon1, lat0, lat1)`` framing limits for the overview
        map when ``extent`` is a 2-tuple point (defaults to global view).

    Returns
    -------
    Axes
        The newly created inset geographic :class:`Axes`.

    Raises
    ------
    ValueError
        If ``extent`` does not have length 2 or 4, or ``proj`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(41)
    >>> lon = rng.uniform(-12.0, 28.0, size=35)
    >>> lat = rng.uniform(36.0, 58.0, size=35)
    >>> fig, ax = plt.subplots(figsize=(6.0, 4.2))
    >>> ax.scatter(lon, lat, s=28.0, color="#0072B2")
    >>> ax.hawkeye((-12.0, 28.0, 36.0, 58.0), proj="robin", box_color="#D55E00")
    >>> ax.format(title="European Field Sampling Sites", xlabel="Longitude (deg)", ylabel="Latitude (deg)")
    >>> fig.save("hawkeye_overview.svg")
    """
    arg_vals = [float(v) for v in extent]
    if len(arg_vals) not in (2, 4):
        raise ValueError(
            f"hawkeye() expects a 4-tuple (lon0, lon1, lat0, lat1) or 2-tuple (lon, lat), got {extent!r}"
        )

    ind_kw = dict(indicator_kw) if indicator_kw is not None else {}
    ind_col = str(ind_kw.get("color", ind_kw.get("edgecolor", box_color)))
    ind_lw = float(ind_kw.get("linewidth", ind_kw.get("lw", box_lw)))

    proj_key = str(proj).strip().lower()
    canon_proj = _GEO_PROJECTION_ALIASES.get(proj_key)
    if canon_proj is None:
        raise ValueError(f"Unknown geo projection for hawkeye(): {proj!r}")

    if len(arg_vals) == 4:
        lon0, lon1, lat0, lat1 = arg_vals
        eff_bounds = list(bounds) if bounds is not None else [0.03, 0.03, 0.28, 0.24]
        center_lon = 0.5 * (lon0 + lon1) if canon_proj == "orthographic" else None
        center_lat = 0.5 * (lat0 + lat1) if canon_proj == "orthographic" else None
    else:
        tx, ty = arg_vals[0], arg_vals[1]
        eff_bounds = (
            list(bounds) if bounds is not None else _anchor_to_bounds(anchor, size)
        )
        center_lon = tx if canon_proj == "orthographic" else None
        center_lat = ty if canon_proj == "orthographic" else None

    inset = ax.inset_axes([float(b) for b in eff_bounds], indicate_zoom=False)
    axes_bridge(inset).set_projection_geo(
        projection=canon_proj,
        center_lon=center_lon,
        center_lat=center_lat,
        show_coastlines=True,
        show_graticules=True,
        ocean_color="#dcebf8",
        land_color="#ebe6dc",
        show_borders=False,
        show_rivers=False,
    )

    if len(arg_vals) == 4:
        lon0, lon1, lat0, lat1 = (
            float(arg_vals[0]),
            float(arg_vals[1]),
            float(arg_vals[2]),
            float(arg_vals[3]),
        )
        if str(target).strip().lower() == "circle":
            cx, cy = 0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)
            rx, ry = 0.5 * abs(lon1 - lon0), 0.5 * abs(lat1 - lat0)
            th = np.linspace(0.0, 2.0 * np.pi, 65)
            inset.plot(
                cx + rx * np.cos(th),
                cy + ry * np.sin(th),
                color=ind_col,
                linewidth=ind_lw,
            )
        else:
            n_edge = 24
            bottom_lon = np.linspace(lon0, lon1, n_edge)
            bottom_lat = np.full(n_edge, lat0)
            right_lon = np.full(n_edge, lon1)
            right_lat = np.linspace(lat0, lat1, n_edge)
            top_lon = np.linspace(lon1, lon0, n_edge)
            top_lat = np.full(n_edge, lat1)
            left_lon = np.full(n_edge, lon0)
            left_lat = np.linspace(lat1, lat0, n_edge)
            box_lon = np.concatenate(
                [bottom_lon, right_lon[1:], top_lon[1:], left_lon[1:]]
            )
            box_lat = np.concatenate(
                [bottom_lat, right_lat[1:], top_lat[1:], left_lat[1:]]
            )
            inset.plot(box_lon, box_lat, color=ind_col, linewidth=ind_lw)
    else:
        tx, ty = arg_vals[0], arg_vals[1]
        if overview_extent is not None and len(overview_extent) == 4:
            e0, e1, e2, e3 = (float(v) for v in overview_extent)
            inset.format(lonlim=(e0, e1), latlim=(e2, e3))
        else:
            inset.format(lonlim=(-180.0, 180.0), latlim=(-85.0, 85.0))

        if str(target).strip().lower() == "circle":
            th = np.linspace(0.0, 2.0 * np.pi, 49)
            inset.plot(
                tx + 8.0 * np.cos(th),
                ty + 8.0 * np.sin(th),
                color=ind_col,
                linewidth=ind_lw,
            )
            inset.scatter([tx], [ty], s=18.0, color=ind_col)
        else:
            dx, dy = 8.0, 6.0
            inset.plot(
                [tx - dx, tx + dx, tx + dx, tx - dx, tx - dx],
                [ty - dy, ty - dy, ty + dy, ty + dy, ty - dy],
                color=ind_col,
                linewidth=ind_lw,
            )
            inset.scatter([tx], [ty], s=16.0, color=ind_col)

        if str(shape).strip().lower() == "circle":
            th = np.linspace(0.0, 2.0 * np.pi, 65)
            inset.plot(
                tx + 170.0 * np.cos(th),
                np.clip(ty + 80.0 * np.sin(th), -85.0, 85.0),
                color="#6B7280",
                linewidth=0.7,
                alpha=0.5,
            )

        if connector:
            host_bounds = _find_axes_bounds_from_layout(ax)
            if host_bounds is not None:
                (hx0, hx1), (hy0, hy1) = host_bounds
                bx, by, bw, bh = (float(v) for v in eff_bounds)
                cx_box = hx0 + (bx + 0.5 * bw) * (hx1 - hx0)
                cy_box = hy0 + (by + 0.5 * bh) * (hy1 - hy0)
                ax.plot(
                    [tx, cx_box],
                    [ty, cy_box],
                    color=ind_col,
                    linewidth=max(0.7, ind_lw * 0.75),
                    linestyle="--",
                    alpha=0.7,
                )
            ax.scatter([tx], [ty], s=20.0, color=ind_col)

    return inset


def _find_axes_display_scale(
    ax: Axes | _AxesMixinHost,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> tuple[float, float]:
    """Return `(sx, sy)` mapping data `(dx, dy)` to canvas display deltas `(dx*sx, dy*sy)`."""
    found_entry = _find_axes_layout_entry(ax)
    if found_entry is None:
        return 1.0, -1.0

    pb = found_entry.get("plot_box") or {}
    xb = found_entry.get("x_bounds")
    yb = found_entry.get("y_bounds")
    pw = float(pb.get("width", 1.0))
    ph = float(pb.get("height", 1.0))
    if pw <= 0.0:
        pw = 1.0
    if ph <= 0.0:
        ph = 1.0

    x_span = float(xb[1]) - float(xb[0]) if xb is not None else 1.0
    y_span = float(yb[1]) - float(yb[0]) if yb is not None else 1.0
    if (
        xb is not None
        and yb is not None
        and xb == [0.0, 1.0]
        and yb == [0.0, 1.0]
        and (
            float(np.min(x_arr)) < 0.0
            or float(np.max(x_arr)) > 1.0
            or float(np.min(y_arr)) < 0.0
            or float(np.max(y_arr)) > 1.0
        )
    ):
        x_span = float(np.ptp(x_arr)) or 1.0
        y_span = float(np.ptp(y_arr)) or 1.0

    sx = pw / x_span if abs(x_span) > 1e-12 else 1.0
    sy = -ph / y_span if abs(y_span) > 1e-12 else -1.0
    return sx, sy


def _emit_curved_text_item(
    ax: Axes | _AxesMixinHost,
    px: float,
    py: float,
    text_str: str,
    fontsize: float,
    color: str,
    rotation_deg: float,
    border: bool,
    bordercolor: str,
    borderwidth: float,
) -> None:
    text_fn = ax.text
    try:
        params = inspect.signature(text_fn).parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        supports_rot = "rotation_deg" in params or has_varkw
        supports_border = "border" in params or has_varkw
    except (TypeError, ValueError):
        supports_rot = False
        supports_border = False

    if supports_rot:
        kw = {
            "fontsize": fontsize,
            "color": color,
            "ha": "center",
            "rotation_deg": rotation_deg,
        }
        if supports_border and border:
            kw["border"] = True
            kw["bordercolor"] = bordercolor
            kw["borderwidth"] = float(borderwidth)
        text_fn(px, py, text_str, **kw)
        return

    handle = getattr(ax, "_handle", None)
    if handle is not None and hasattr(handle, "add_annotation") and hasattr(ax, "_id"):
        handle.add_annotation(
            ax._id,
            text_str,
            px,
            py,
            color=color,
            font_size=fontsize,
            align="center",
            in_axes_fraction=False,
            rotation_deg=rotation_deg,
            border_color=bordercolor if border else None,
            border_width=float(borderwidth) if border else None,
        )
        return

    text_fn(px, py, text_str, fontsize=fontsize, color=color, ha="center")


def curvedtext(
    ax: Axes,
    x: Any,
    y: Any,
    text: str,
    fontsize: float = 8.5,
    color: str = "#22252A",
    offset: float = 0.0,
    upright: bool = True,
    border: bool = False,
    bordercolor: str = "#FFFFFF",
    borderwidth: float = 1.5,
    **kwargs: Any,
) -> Any:
    """Place tangent-rotated characters spaced by arc length along polyline ``(x, y)``.

    Computes cumulative arc length along the finite vertices of ``(x, y)``,
    centers the text string along the curve, rotates each glyph to match the
    display-space curve tangent, and optionally offsets glyphs along the curve
    normal with a contrast halo border.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the curved text glyphs are placed.
    x : array-like of float
        1D sequence or ndarray of x-coordinates defining the guide polyline
        (at least two finite points required).
    y : array-like of float
        1D sequence or ndarray of y-coordinates aligned with ``x``.
    text : str
        Label text rendered character-by-character along the polyline.
    fontsize : float, default 8.5
        Character font size in points.
    color : str, default '#22252A'
        Text fill color (hex string or named CSS color).
    offset : float, default 0.0
        Normal perpendicular offset in data units shifting text off the curve.
    upright : bool, default True
        When ``True``, flip angles outside ``[-90, 90]`` degrees by 180 degrees
        so characters remain right-side up.
    border : bool, default False
        Whether to stroke a contrast halo behind each rotated character.
    bordercolor : str, default '#FFFFFF'
        Halo outline color used when ``border=True``.
    borderwidth : float, default 1.5
        Halo stroke width in points used when ``border=True``.
    **kwargs : Any
        Optional extra keyword arguments; supports ``spacing`` (float) to set
        explicit inter-character arc-length spacing in data units.

    Returns
    -------
    Axes
        The target axes with the rotated character annotations added.

    Raises
    ------
    ValueError
        If ``x`` and ``y`` lengths disagree or fewer than 2 finite points exist.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> theta = np.linspace(0.15 * np.pi, 0.85 * np.pi, 80)
    >>> x = np.cos(theta) * 1.4
    >>> y = np.sin(theta) * 1.4
    >>> fig, ax = plt.subplots(figsize=(5.0, 3.6))
    >>> ax.plot(x, y, color="#0072B2", linewidth=1.6)
    >>> ax.curvedtext(x, y, "Isobaric Ridge (1024 hPa)", fontsize=9.0, offset=0.08, border=True)
    >>> ax.format(title="Curved Contour Labeling", xlabel=r"Position ($x$)", ylabel=r"Position ($y$)")
    >>> fig.save("curved_text_ridge.svg")
    """
    s_text = str(text)
    if not s_text:
        return ax
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"curvedtext() x length ({x_arr.size}) != y length ({y_arr.size})"
        )
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]
    if x_arr.size < 2:
        raise ValueError("curvedtext() requires at least 2 finite polyline points")

    ds = np.hypot(np.diff(x_arr), np.diff(y_arr))
    arc = np.concatenate([[0.0], np.cumsum(ds)])
    total_len = float(arc[-1])
    fs = float(fontsize)
    if total_len <= 1e-12:
        _emit_curved_text_item(
            ax,
            float(x_arr[0]),
            float(y_arr[0]),
            s_text,
            fs,
            color,
            0.0,
            bool(border),
            str(bordercolor),
            float(borderwidth),
        )
        return ax

    n_chars = len(s_text)
    # Keep character spacing balanced along the curve while staying inside endpoints.
    default_step = max(
        total_len * 0.015,
        min(total_len * 0.9 / max(1, n_chars), total_len * 0.045 * (fs / 8.5)),
    )
    step_len = float(kwargs.pop("spacing", default_step))
    total_text_len = step_len * max(0, n_chars - 1)
    if total_text_len > 0.94 * total_len and n_chars > 1:
        step_len = (0.94 * total_len) / float(n_chars - 1)
        total_text_len = step_len * float(n_chars - 1)

    start_s = 0.5 * (total_len - total_text_len)
    off = float(offset)
    sx, sy = _find_axes_display_scale(ax, x_arr, y_arr)

    for i, ch in enumerate(s_text):
        if ch.isspace():
            continue
        sk = start_s + float(i) * step_len
        seg = int(np.searchsorted(arc, sk, side="right")) - 1
        seg = max(0, min(x_arr.size - 2, seg))
        seg_len = float(ds[seg])
        frac = (sk - float(arc[seg])) / seg_len if seg_len > 1e-12 else 0.0
        dx = float(x_arr[seg + 1] - x_arr[seg])
        dy = float(y_arr[seg + 1] - y_arr[seg])
        px = float(x_arr[seg]) + frac * dx
        py = float(y_arr[seg]) + frac * dy
        if off != 0.0 and seg_len > 1e-12:
            tx = dx / seg_len
            ty = dy / seg_len
            px += -ty * off
            py += tx * off

        if seg_len > 1e-12:
            angle = math.degrees(math.atan2(dy * sy, dx * sx))
            if upright:
                if angle > 90.0:
                    angle -= 180.0
                elif angle < -90.0:
                    angle += 180.0
        else:
            angle = 0.0

        _emit_curved_text_item(
            ax,
            px,
            py,
            ch,
            fs,
            color,
            angle,
            bool(border),
            str(bordercolor),
            float(borderwidth),
        )
    return ax
