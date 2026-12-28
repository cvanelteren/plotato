"""Quiver key, broken_barh, eventplot, and axline plotting helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColorLike, ColorSequence

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import (
    _find_axes_bounds_from_layout,
    _is_color_sequence,
    _pick_colors,
)
from ._extra_stats import hlines, vlines
from .data import is_sequence_of_sequences


def quiverkey(
    ax: Axes,
    X: float,
    Y: float,
    U: float,
    label: str,
    *,
    coordinates: str = "axes",
    color: str = "k",
    angle: float = 0.0,
    labelpos: str = "E",
    fontproperties: Mapping[str, Any] | None = None,
    scale: float | None = None,
) -> Any:
    r"""Draw a reference quiver arrow and magnitude scale label on the axes.

    Places a calibrated reference arrow of magnitude ``U`` at position
    ``(X, Y)`` with accompanying text label so viewers can read physical vector
    speeds directly from a quiver plot.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes containing a quiver plot.
    X : float
        Horizontal anchor coordinate in ``coordinates`` units (typically
        ``[0, 1]`` for ``coordinates='axes'``).
    Y : float
        Vertical anchor coordinate in ``coordinates`` units.
    U : float
        Physical vector magnitude represented by the key arrow length.
    label : str
        Descriptive text shown next to the key arrow (e.g. ``'10 m/s'``).
    coordinates : {'axes', 'data'}, default 'axes'
        Coordinate system interpreting ``(X, Y)``: normalized axes fraction
        ``[0, 1]`` or data coordinates.
    color : str, default 'k'
        Color of the reference arrow and label text.
    angle : float, default 0.0
        Orientation angle of the key arrow in degrees counter-clockwise from
        east.
    labelpos : {'E', 'W', 'N', 'S'}, default 'E'
        Position of ``label`` relative to the reference arrow shaft.
    fontproperties : mapping of str to Any or None, optional
        Optional font properties dict (such as ``{'size': 8.5}``).
    scale : float or None, optional
        Explicit quiver scale divisor matching the plot's vector scaling;
        inferred from the axes' last quiver layer when ``None``.

    Returns
    -------
    Axes
        The target axes containing the rendered quiver key.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 10)
    >>> y = np.linspace(0.0, 4.0, 8)
    >>> X, Y = np.meshgrid(x, y)
    >>> U = 4.0 + 1.5 * np.cos(0.6 * X)
    >>> V = 1.2 * np.sin(0.8 * Y)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
    >>> ax.quiver(X, Y, U, V, color="#1e3a8a")
    >>> plt.extra_plots.quiverkey(ax, 0.82, 0.92, 5.0, "5 m/s", labelpos="E")
    >>> ax.format(xlabel="East ($x$, km)", ylabel="North ($y$, km)")
    >>> fig.save("quiverkey_wind_field.svg")
    """
    bounds = _find_axes_bounds_from_layout(ax)
    if bounds is not None:
        (x0, x1), (y0, y1) = bounds
    else:
        x0, x1, y0, y1 = 0.0, 1.0, 0.0, 1.0
    x_span = max(1e-12, x1 - x0)
    y_span = max(1e-12, y1 - y0)

    coord_norm = str(coordinates).strip().lower()
    if coord_norm in ("axes", "figure"):
        cx = x0 + float(X) * x_span
        cy = y0 + float(Y) * y_span
    elif coord_norm == "data":
        cx = float(X)
        cy = float(Y)
    else:
        raise ValueError(
            f"Unknown coordinates {coordinates!r}; expected 'axes', 'figure', or 'data'"
        )

    if scale is not None and float(scale) > 0.0:
        len_frac = max(0.02, min(0.35, abs(float(U)) / float(scale)))
    else:
        len_frac = 0.09
    rad = math.radians(float(angle))
    dx = len_frac * x_span * math.cos(rad)
    dy = len_frac * y_span * math.sin(rad)
    ax0, ay0 = cx - 0.5 * dx, cy - 0.5 * dy
    ax1, ay1 = cx + 0.5 * dx, cy + 0.5 * dy

    col = "#111111" if str(color).strip().lower() == "k" else str(color)
    ax.plot([ax0, ax1], [ay0, ay1], color=col, linewidth=1.6)

    # Crisp arrowhead triangle
    head_l = 0.022 * math.hypot(x_span, y_span)
    head_w = 0.45 * head_l
    ux, uy = math.cos(rad), math.sin(rad)
    nx, ny = -uy, ux
    tip = np.array([ax1 + 0.25 * head_l * ux, ay1 + 0.25 * head_l * uy])
    base = np.array([tip[0] - head_l * ux, tip[1] - head_l * uy])
    p1 = np.array([base[0] + head_w * nx, base[1] + head_w * ny])
    p2 = np.array([base[0] - head_w * nx, base[1] - head_w * ny])
    ax.add_polygon(
        np.vstack([tip, p1, p2]), facecolor=col, edgecolor=col, edgewidth=0.0
    )

    fp = dict(fontproperties) if fontproperties is not None else {}
    fs = float(fp.get("size", fp.get("fontsize", 8.5)))
    lp = str(labelpos).strip().upper()
    pad_x = 0.018 * x_span
    pad_y = 0.025 * y_span
    if lp == "E":
        tx, ty, ha = max(ax0, ax1) + pad_x, cy, "left"
    elif lp == "W":
        tx, ty, ha = min(ax0, ax1) - pad_x, cy, "right"
    elif lp == "N":
        tx, ty, ha = cx, max(ay0, ay1) + pad_y, "center"
    else:
        tx, ty, ha = cx, min(ay0, ay1) - pad_y, "center"

    ax.text(
        tx,
        ty,
        str(label),
        fontsize=fs,
        color=col,
        ha=ha,
        border=True,
        bordercolor="#FFFFFF",
        borderwidth=2.0,
    )
    return ax


def broken_barh(
    ax: Axes,
    xranges: Sequence[tuple[float, float]],
    yrange: tuple[float, float],
    *,
    facecolors: ColorLike | ColorSequence | None = None,
    color: ColorLike | ColorSequence | None = None,
    edgecolor: str = "none",
    alpha: float = 0.9,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    r"""Plot a horizontal sequence of filled rectangles across ``(x_start, x_width)`` intervals.

    Useful for Gantt timelines, operating-state schedules, and exon/domain
    interval tracks along a shared horizontal coordinate.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the interval rectangles.
    xranges : sequence of tuple of (float, float)
        Sequence of ``(xmin, xwidth)`` pairs defining each horizontal bar's
        left start coordinate and positive extent.
    yrange : tuple of (float, float)
        Two-tuple ``(ymin, yheight)`` specifying the vertical bottom edge and
        height shared by all bars in the row.
    facecolors : str or sequence of str or None, optional
        Single fill color or per-interval color sequence. Takes precedence over
        ``color`` when provided.
    color : str or sequence of str or None, optional
        Fallback fill color or sequence when ``facecolors`` is ``None``.
    edgecolor : str, default 'none'
        Border stroke color around each rectangle.
    alpha : float, default 0.9
        Fill opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the bar series.
    **kwargs : Any
        Additional rectangle styling keyword arguments (such as ``edgewidth``,
        ``linewidth``, or ``hatch``).

    Returns
    -------
    Axes
        The target axes containing the rendered horizontal interval bars.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.4)
    >>> plt.extra_plots.broken_barh(
    ...     ax, [(0.0, 3.5), (5.0, 4.2), (11.0, 2.8)], (0.6, 0.6),
    ...     facecolors="#0f766e", label="Acquire",
    ... )
    >>> plt.extra_plots.broken_barh(
    ...     ax, [(2.0, 4.0), (8.5, 5.0)], (1.6, 0.6),
    ...     facecolors="#d97706", label="Calibrate",
    ... )
    >>> ax.format(xlabel="Elapsed time ($t$, h)", yticks=[0.9, 1.9], yticklabels=["Node A", "Node B"])
    >>> ax.legend(loc="ur")
    >>> fig.save("broken_barh_schedule.svg")
    """
    ranges = [(float(x0), float(w)) for x0, w in xranges]
    if not ranges:
        return ax
    ymin, yheight = float(yrange[0]), float(yrange[1])
    raw_colors = facecolors if facecolors is not None else color
    if raw_colors is None:
        palette = _pick_colors(len(ranges))
    elif isinstance(raw_colors, str):
        palette = [raw_colors] * len(ranges)
    elif _is_color_sequence(raw_colors):
        seq = [str(c) for c in raw_colors]
        palette = [seq[i % len(seq)] for i in range(len(ranges))]
    else:
        palette = _pick_colors(len(ranges), colors=raw_colors)

    ew = float(
        kwargs.get(
            "edgewidth", kwargs.get("linewidth", 0.0 if edgecolor == "none" else 0.6)
        )
    )
    ec = "none" if edgecolor == "none" else str(edgecolor)
    hatch = kwargs.get("hatch")

    for (x0, w), col in zip(ranges, palette):
        if w <= 0.0:
            continue
        ax.add_rect(
            x0,
            ymin,
            w,
            yheight,
            facecolor=col,
            edgecolor=ec,
            edgewidth=ew,
            alpha=float(alpha),
            hatch=hatch,
        )

    if label is not None:
        ax.plot(
            [ranges[0][0], ranges[0][0]],
            [ymin + 0.5 * yheight, ymin + 0.5 * yheight],
            color=palette[0],
            linewidth=4.0,
            alpha=float(alpha),
            label=str(label),
        )
    return ax


def eventplot(
    ax: Axes,
    positions: ArrayLike,
    *,
    orientation: str = "horizontal",
    lineoffsets: float | Sequence[float] = 1.0,
    linelengths: float | Sequence[float] = 1.0,
    linewidths: float | Sequence[float] = 1.0,
    colors: ColorLike | ColorSequence | None = None,
    color: ColorLike | ColorSequence | None = None,
    linestyles: str | Sequence[str] = "solid",
    alpha: float = 1.0,
    label: str | Sequence[str] | None = None,
) -> Any:
    r"""Plot parallel tick-like event lines at specified timestamps or coordinates.

    Commonly used for neural spike rasters, seismic event catalogs, and
    discrete point-process timelines across one or more parallel tracks.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the event raster.
    positions : 1D array-like or sequence of 1D array-like
        Event coordinates for a single series (1D array) or multiple series
        (sequence of 1D arrays, one per row/column).
    orientation : {'horizontal', 'vertical'}, default 'horizontal'
        ``'horizontal'`` draws vertical ticks arranged along horizontal rows
        (standard spike raster); ``'vertical'`` swaps the axes.
    lineoffsets : float or sequence of float, default 1.0
        Center position of each series along the perpendicular axis.
    linelengths : float or sequence of float, default 1.0
        Length of each event tick line per series.
    linewidths : float or sequence of float, default 1.0
        Stroke width in points for each event tick per series.
    colors : str or sequence of str or None, optional
        Single color or per-series color list (takes precedence over ``color``).
    color : str or sequence of str or None, optional
        Fallback color or per-series color sequence when ``colors`` is ``None``.
    linestyles : str or sequence of str, default 'solid'
        Line style string or per-series sequence of line styles.
    alpha : float, default 1.0
        Opacity of event ticks in ``[0, 1]``.
    label : str or sequence of str or None, optional
        Legend label or per-series sequence of labels.

    Returns
    -------
    Axes
        The target axes containing the rendered event lines.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(4)
    >>> spikes = [np.sort(rng.uniform(0.0, 2.0, size=24)) for _ in range(4)]
    >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.4)
    >>> plt.extra_plots.eventplot(
    ...     ax, spikes, lineoffsets=[1.0, 2.0, 3.0, 4.0], linelengths=0.7,
    ...     colors=["#1d4ed8", "#0f766e", "#b45309", "#7c3aed"],
    ... )
    >>> ax.format(xlabel="Time ($t$, s)", ylabel="Neuron ID ($i$)")
    >>> fig.save("eventplot_spike_raster.svg")
    """
    if is_sequence_of_sequences(positions) or (
        isinstance(positions, np.ndarray) and positions.ndim == 2
    ):
        series_list = [np.asarray(p, dtype=np.float64).ravel() for p in positions]
    else:
        series_list = [np.asarray(positions, dtype=np.float64).ravel()]

    n_series = len(series_list)
    if n_series == 0:
        return ax

    def _expand(val: Any, default_fn: Any = None) -> list[Any]:
        if isinstance(val, (Sequence, np.ndarray)) and not isinstance(
            val, (str, bytes)
        ):
            seq = list(val)
            return [seq[i % len(seq)] for i in range(n_series)]
        if default_fn is not None:
            return [default_fn(i, val) for i in range(n_series)]
        return [val] * n_series

    if isinstance(lineoffsets, (Sequence, np.ndarray)) and not isinstance(
        lineoffsets, (str, bytes)
    ):
        offsets = [float(v) for v in _expand(lineoffsets)]
    else:
        base_off = float(lineoffsets)
        offsets = (
            [base_off + float(i) for i in range(n_series)]
            if n_series > 1 and base_off == 1.0
            else [base_off] * n_series
        )

    lengths = [float(v) for v in _expand(linelengths)]
    lws = [float(v) for v in _expand(linewidths)]
    ls_raw = _expand(linestyles)
    ls_map = {"solid": "-", "dashed": "--", "dashdot": "-.", "dotted": ":"}
    lss = [ls_map.get(str(s).strip().lower(), str(s)) for s in ls_raw]

    raw_col = colors if colors is not None else color
    if raw_col is None:
        palette = _pick_colors(n_series)
    elif isinstance(raw_col, str):
        palette = [raw_col] * n_series
    elif _is_color_sequence(raw_col):
        seq = [str(c) for c in raw_col]
        palette = [seq[i % len(seq)] for i in range(n_series)]
    else:
        palette = _pick_colors(n_series, colors=raw_col)

    if isinstance(label, (Sequence, np.ndarray)) and not isinstance(
        label, (str, bytes)
    ):
        lbls: list[str | None] = [str(v) for v in label]
    else:
        lbls = [
            str(label) if (label is not None and i == 0) else None
            for i in range(n_series)
        ]

    is_horiz = str(orientation).strip().lower().startswith("h")
    for idx, (pts, off, ln, lw_i, ls_i, col_i) in enumerate(
        zip(series_list, offsets, lengths, lws, lss, palette)
    ):
        pts_fin = pts[np.isfinite(pts)]
        if pts_fin.size == 0:
            continue
        half = 0.5 * ln
        lbl_i = lbls[idx] if idx < len(lbls) else None
        if is_horiz:
            vlines(
                ax,
                pts_fin,
                off - half,
                off + half,
                colors=col_i,
                linestyles=ls_i,
                linewidth=lw_i,
                alpha=float(alpha),
                label=lbl_i,
            )
        else:
            hlines(
                ax,
                pts_fin,
                off - half,
                off + half,
                colors=col_i,
                linestyles=ls_i,
                linewidth=lw_i,
                alpha=float(alpha),
                label=lbl_i,
            )
    return ax


def axline(
    ax: Axes,
    xy1: Sequence[float],
    xy2: Sequence[float] | None = None,
    *,
    slope: float | None = None,
    color: str | None = None,
    linewidth: float | None = None,
    linestyle: str | None = None,
    alpha: float = 1.0,
    label: str | None = None,
) -> Any:
    r"""Add an infinitely extended straight reference line through ``xy1`` and ``xy2`` or with ``slope``.

    Extends a straight line across the current axes bounds using either two
    distinct points ``(xy1, xy2)`` or one anchor point ``xy1`` plus a finite
    ``slope`` (emitting native vertical/horizontal reference lines when the
    line is axis-aligned).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the reference line.
    xy1 : sequence of 2 float
        First point ``(x1, y1)`` in data coordinates that the line passes
        through.
    xy2 : sequence of 2 float or None, optional
        Second point ``(x2, y2)`` defining the line direction. Mutually
        exclusive with ``slope``.
    slope : float or None, optional
        Line slope ``dy / dx`` at ``xy1``. Mutually exclusive with ``xy2``.
    color : str or None, optional
        Line stroke color string.
    linewidth : float or None, optional
        Line stroke width in points.
    linestyle : str or None, optional
        Line dash style (e.g. ``'--'``, ``':'``, ``'-.'``).
    alpha : float, default 1.0
        Line opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for the reference line.

    Returns
    -------
    Axes
        The target axes returned by the underlying line primitive.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(17)
    >>> obs = np.linspace(1.0, 10.0, 40)
    >>> pred = obs + rng.normal(0.0, 0.45, size=obs.size)
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.2)
    >>> ax.scatter(obs, pred, s=28.0, color="#0f766e", label="Predictions")
    >>> plt.extra_plots.axline(ax, (1.0, 1.0), slope=1.0, linestyle="--", color="#dc2626", label="1:1")
    >>> ax.format(xlabel="Observed ($y$)", ylabel="Predicted ($\\hat{y}$)")
    >>> ax.legend(loc="ul")
    >>> fig.save("axline_parity.svg")
    """
    x1, y1 = float(xy1[0]), float(xy1[1])
    if xy2 is not None and slope is not None:
        raise ValueError("axline() accepts either xy2 or slope, not both")
    if xy2 is None and slope is None:
        raise ValueError("axline() requires either xy2 or slope")

    if xy2 is not None:
        x2, y2 = float(xy2[0]), float(xy2[1])
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 1e-15 and abs(dy) < 1e-15:
            raise ValueError("axline() xy1 and xy2 must be distinct points")
    else:
        assert slope is not None
        m = float(slope)
        if not math.isfinite(m):
            dx, dy = 0.0, 1.0
        else:
            dx, dy = 1.0, m

    if abs(dx) < 1e-15:
        return ax.axvline(
            x1,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=float(alpha),
            label=label,
        )
    if abs(dy) < 1e-15:
        return ax.axhline(
            y1,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=float(alpha),
            label=label,
        )

    bounds = _find_axes_bounds_from_layout(ax)
    if bounds is not None:
        (bx0, bx1), (by0, by1) = bounds
        # Clip line p(t) = (x1 + t*dx, y1 + t*dy) to [bx0, bx1] x [by0, by1]
        t_min, t_max = -float("inf"), float("inf")
        for p0, d_axis, lo, hi in ((x1, dx, bx0, bx1), (y1, dy, by0, by1)):
            t1 = (lo - p0) / d_axis
            t2 = (hi - p0) / d_axis
            t_lo, t_hi = (t1, t2) if t1 <= t2 else (t2, t1)
            t_min = max(t_min, t_lo)
            t_max = min(t_max, t_hi)
        if t_min <= t_max and math.isfinite(t_min) and math.isfinite(t_max):
            px = [x1 + t_min * dx, x1 + t_max * dx]
            py = [y1 + t_min * dy, y1 + t_max * dy]
            return ax.plot(
                px,
                py,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                alpha=float(alpha),
                label=label,
            )

    px = [x1 - dx, x1 + dx] if xy2 is None else [x1, x1 + dx]
    py = [y1 - dy, y1 + dy] if xy2 is None else [y1, y1 + dy]
    return ax.plot(
        px,
        py,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=float(alpha),
        label=label,
    )
