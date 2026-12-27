"""Axis-swapped and statistical plot helpers (step, lollipop, beeswarm, ridgeline, bxp, spy) for :mod:`plotato.extra_plots`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import _plotato as _native
from ._extra_helpers import (
    _gaussian_kde,
    _is_color_sequence,
    _normalize_groups,
    _pick_colors,
    _step_vertices,
)
from .axes import Mappable
from .colors import Cycle, contrasting_text_color, resolve_cmap_name
from .data import (
    compute_dodged_offsets,
    is_sequence_of_sequences,
    to_numeric_or_categorical,
)
from .data import finite_runs as _finite_runs
from .data import split_negpos_runs as _split_negpos_runs
from .rc import rc

# ---------------------------------------------------------------------------
# 1. 1D/2D Axis-Swapped & Statistical Variants
# ---------------------------------------------------------------------------


def step(
    ax: Any,
    x: Any,
    y: Any = None,
    where: str = "pre",
    **kwargs: Any,
) -> Any:
    r"""Plot a piecewise-constant step line with exact ``'pre'``, ``'mid'``, or ``'post'`` vertices.

    Expands ``(x, y)`` into exact step-corner vertices and renders the resulting
    staircase polyline via ``ax.plot()``.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the step curve.
    x : 1D array-like
        Abscissa coordinates of length ``N``, or y-values when ``y`` is ``None``
        (in which case ``x`` defaults to ``0, 1, ..., N - 1``).
    y : 1D array-like or None, optional
        Ordinate step values matching the length of ``x`` (optional 1D array).
    where : {'pre', 'mid', 'post'}, default 'pre'
        Placement of vertical step transitions: ``'pre'`` holds ``y[i]`` on
        ``[x[i-1], x[i]]``, ``'post'`` holds ``y[i]`` on ``[x[i], x[i+1]]``,
        and ``'mid'`` transitions halfway between consecutive ``x`` points.
    **kwargs : Any
        Line styling keyword arguments forwarded to ``ax.plot()`` (such as
        ``color``, ``linewidth``, ``linestyle``, ``alpha``, or ``label``).

    Returns
    -------
    Axes
        The target axes containing the rendered step line.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> hours = np.arange(0, 12, dtype=float)
    >>> setpoint = np.array([20.0, 20.0, 22.5, 22.5, 25.0, 25.0, 24.0, 24.0, 21.0, 21.0, 19.5, 19.5])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.step(ax, hours, setpoint, where="post", color="#0f766e", linewidth=2.0)
    >>> ax.format(xlabel="Elapsed time ($t$, h)", ylabel="Chamber temp. ($T$, C)")
    >>> fig.save("step_thermal_profile.svg")
    """
    if y is None:
        y_arr = np.asarray(x, dtype=np.float64).ravel()
        x_arr = np.arange(y_arr.size, dtype=np.float64)
    else:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"step() x length ({x_arr.size}) != y length ({y_arr.size})")
    if x_arr.size == 0:
        return ax

    kwargs.pop("step", None)
    kwargs.pop("drawstyle", None)
    label = kwargs.pop("label", None)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    first = True
    for s_idx, e_idx in _finite_runs(valid):
        sx, sy = _step_vertices(x_arr[s_idx:e_idx], y_arr[s_idx:e_idx], where)
        ax.plot(sx, sy, label=label if first else None, **kwargs)
        first = False
    return ax


def stepx(
    ax: Any,
    y: Any,
    x: Any = None,
    where: str = "pre",
    **kwargs: Any,
) -> Any:
    r"""Plot an axis-swapped step line with piecewise-constant steps along ``y``.

    Horizontal counterpart to :func:`step` where ``y`` is the independent
    coordinate and horizontal jumps occur at ``'pre'``, ``'mid'``, or ``'post'``
    positions.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the horizontal step curve.
    y : 1D array-like
        Vertical coordinates of length ``N``, or x-values when ``x`` is ``None``
        (in which case ``y`` defaults to ``0, 1, ..., N - 1``).
    x : 1D array-like or None, optional
        Horizontal step values matching the length of ``y`` (optional 1D array).
    where : {'pre', 'mid', 'post'}, default 'pre'
        Location of horizontal step transitions relative to ``y`` coordinates.
    **kwargs : Any
        Line styling keyword arguments forwarded to ``ax.plot()`` (such as
        ``color``, ``linewidth``, ``linestyle``, or ``label``).

    Returns
    -------
    Axes
        The target axes containing the rendered step curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> depth_m = np.linspace(0.0, 50.0, 11)
    >>> salinity = np.array([33.1, 33.2, 33.6, 34.4, 34.9, 35.1, 35.2, 35.2, 35.3, 35.3, 35.4])
    >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
    >>> plt.extra_plots.stepx(ax, depth_m, salinity, where="mid", color="#1d4ed8", linewidth=1.8)
    >>> ax.format(xlabel="Salinity ($S$, PSU)", ylabel="Depth ($z$, m)", yreverse=True)
    >>> fig.save("stepx_salinity_profile.svg")
    """
    if x is None:
        x_arr = np.asarray(y, dtype=np.float64).ravel()
        y_arr = np.arange(x_arr.size, dtype=np.float64)
    else:
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        x_arr = np.asarray(x, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"stepx() y length ({y_arr.size}) != x length ({x_arr.size})")
    if y_arr.size == 0:
        return ax

    kwargs.pop("step", None)
    kwargs.pop("drawstyle", None)
    label = kwargs.pop("label", None)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    first = True
    for s_idx, e_idx in _finite_runs(valid):
        sy, sx = _step_vertices(y_arr[s_idx:e_idx], x_arr[s_idx:e_idx], where)
        ax.plot(sx, sy, label=label if first else None, **kwargs)
        first = False
    return ax


def fill_betweenx(
    ax: Any,
    y: Any,
    x1: Any,
    x2: Any = 0.0,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    **kwargs: Any,
) -> Any:
    r"""Fill the horizontal region between curves ``(x1, y)`` and ``(x2, y)``, skipping NaNs.

    Splits around non-finite gaps and optional boolean ``where`` masks, with
    optional exact crossover splitting into ``poscolor`` (``x1 >= x2``) and
    ``negcolor`` (``x1 < x2``) polygons.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to render the shaded horizontal band.
    y : 1D array-like
        Vertical coordinate array of length ``N`` along which the fill spans.
    x1 : float or 1D array-like
        First horizontal boundary curve (scalar or array broadcastable to ``y``).
    x2 : float or 1D array-like, default 0.0
        Second horizontal boundary curve (scalar or array broadcastable to ``y``).
    where : array-like of bool or None, optional
        Boolean mask broadcastable to ``y`` selecting intervals to fill.
    negpos : bool, default False
        If ``True``, split polygons where ``x1`` crosses ``x2`` and color
        positive/negative regions with ``poscolor`` and ``negcolor``.
    negcolor : str or None, optional
        Fill color where ``x1 < x2`` when ``negpos=True``.
    poscolor : str or None, optional
        Fill color where ``x1 >= x2`` when ``negpos=True``.
    **kwargs : Any
        Polygon styling keyword arguments such as ``color``, ``facecolor``,
        ``edgecolor``, ``edgewidth``, ``alpha``, ``hatch``, or ``label``.

    Returns
    -------
    Axes
        The target axes containing the filled horizontal band(s).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> alt = np.linspace(0.0, 20.0, 80)
    >>> mean_t = 15.0 - 5.5 * alt + 0.14 * alt ** 2
    >>> spread = 1.8 + 0.15 * alt
    >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
    >>> plt.extra_plots.fill_betweenx(
    ...     ax, alt, mean_t - spread, mean_t + spread, color="#0f766e", alpha=0.3
    ... )
    >>> ax.plot(mean_t, alt, color="#0f766e", linewidth=1.8)
    >>> ax.format(xlabel="Temperature ($T$, C)", ylabel="Altitude ($z$, km)")
    >>> fig.save("fill_betweenx_sounding.svg")
    """
    y_raw = np.asarray(y, dtype=np.float64).ravel()
    if y_raw.size == 0:
        return ax
    x1_b, x2_b, y_b = np.broadcast_arrays(
        np.asarray(x1, dtype=np.float64),
        np.asarray(x2, dtype=np.float64),
        y_raw,
    )
    x1_arr = x1_b.ravel()
    x2_arr = x2_b.ravel()
    y_arr = y_b.ravel()

    color = kwargs.pop("color", None)
    facecolor = kwargs.pop("facecolor", None)
    edgecolor = kwargs.pop("edgecolor", None)
    edgewidth = kwargs.pop("edgewidth", kwargs.pop("linewidth", kwargs.pop("lw", None)))
    alpha = float(kwargs.pop("alpha", 0.35))
    label = kwargs.pop("label", None)
    hatch = kwargs.pop("hatch", None)
    step = kwargs.pop("step", None)

    if step is not None and y_arr.size >= 2:
        mode = str(step).strip().lower()
        if mode in ("steps-pre", "pre"):
            mode = "pre"
        elif mode in ("steps-post", "post", "steps"):
            mode = "post"
        elif mode in ("steps-mid", "mid"):
            mode = "mid"
        elif mode in ("", "none", "default"):
            mode = ""
        else:
            raise ValueError(
                f"step must be 'pre', 'post', 'mid', or None; got {step!r}"
            )
        if mode == "pre":
            n = y_arr.size
            yn = np.empty(2 * n - 1, dtype=np.float64)
            yn[0::2] = y_arr
            yn[1::2] = y_arr[:-1]
            x1n = np.empty(2 * n - 1, dtype=np.float64)
            x1n[0] = x1_arr[0]
            x1n[1::2] = x1_arr[1:]
            x1n[2::2] = x1_arr[1:]
            x2n = np.empty(2 * n - 1, dtype=np.float64)
            x2n[0] = x2_arr[0]
            x2n[1::2] = x2_arr[1:]
            x2n[2::2] = x2_arr[1:]
            y_arr, x1_arr, x2_arr = yn, x1n, x2n
        elif mode == "post":
            n = y_arr.size
            yn = np.empty(2 * n - 1, dtype=np.float64)
            yn[0::2] = y_arr
            yn[1::2] = y_arr[1:]
            x1n = np.empty(2 * n - 1, dtype=np.float64)
            x1n[:-1:2] = x1_arr[:-1]
            x1n[1::2] = x1_arr[:-1]
            x1n[-1] = x1_arr[-1]
            x2n = np.empty(2 * n - 1, dtype=np.float64)
            x2n[:-1:2] = x2_arr[:-1]
            x2n[1::2] = x2_arr[:-1]
            x2n[-1] = x2_arr[-1]
            y_arr, x1_arr, x2_arr = yn, x1n, x2n
        elif mode == "mid":
            ym = 0.5 * (y_arr[:-1] + y_arr[1:])
            yn = np.empty(2 * y_arr.size, dtype=np.float64)
            yn[0] = y_arr[0]
            yn[1:-1:2] = ym
            yn[2:-1:2] = ym
            yn[-1] = y_arr[-1]
            y_arr = yn
            x1_arr = np.repeat(x1_arr, 2)
            x2_arr = np.repeat(x2_arr, 2)
        if where is not None:
            where = None

    fill_col = (
        facecolor
        if facecolor is not None
        else (color if color is not None else Cycle(rc["cycle"]).color_at(0))
    )
    ec = edgecolor if edgecolor is not None else "none"
    ew = float(edgewidth) if edgewidth is not None else (0.0 if ec == "none" else 0.8)

    valid = np.isfinite(y_arr) & np.isfinite(x1_arr) & np.isfinite(x2_arr)
    if where is not None:
        w_mask = np.broadcast_to(np.asarray(where, dtype=bool), y_b.shape).ravel()
        valid = valid & w_mask

    runs = _finite_runs(valid)
    labeled = False

    def _emit_poly(yr: np.ndarray, x1r: np.ndarray, x2r: np.ndarray, col: str) -> None:
        nonlocal labeled
        poly = np.vstack(
            [
                np.column_stack([x1r, yr]),
                np.column_stack([x2r[::-1], yr[::-1]]),
            ]
        )
        ax.add_polygon(
            poly,
            facecolor=col,
            edgecolor=ec,
            edgewidth=ew,
            alpha=alpha,
            hatch=hatch,
        )
        if label is not None and not labeled:
            if ec != "none" and ew > 0.0:
                ax.plot(x1r, yr, color=ec, linewidth=ew, alpha=alpha, label=label)
            else:
                ax.plot(
                    x1r[:1], yr[:1], color=col, linewidth=0.0, alpha=0.0, label=label
                )
            labeled = True

    if negpos:
        pos_col = str(poscolor) if poscolor is not None else "#d62728"
        neg_col = str(negcolor) if negcolor is not None else "#1f77b4"
        for s_idx, e_idx in runs:
            if e_idx - s_idx < 2:
                continue
            pos_segs, neg_segs = _split_negpos_runs(
                y_arr[s_idx:e_idx], x1_arr[s_idx:e_idx], x2_arr[s_idx:e_idx]
            )
            for yr, x1r, x2r in pos_segs:
                _emit_poly(yr, x1r, x2r, pos_col)
            for yr, x1r, x2r in neg_segs:
                _emit_poly(yr, x1r, x2r, neg_col)
    else:
        for s_idx, e_idx in runs:
            if e_idx - s_idx < 2:
                continue
            _emit_poly(
                y_arr[s_idx:e_idx], x1_arr[s_idx:e_idx], x2_arr[s_idx:e_idx], fill_col
            )
    return ax


def hlines(
    ax: Any,
    y: Any,
    xmin: Any,
    xmax: Any,
    colors: Any = None,
    color: Any = None,
    linestyles: str | Sequence[str] = "solid",
    lw: float = 1.2,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    linewidth: float | None = None,
    linestyle: str | Sequence[str] | None = None,
    ls: str | Sequence[str] | None = None,
    zorder: float | None = None,
    clip_on: bool | None = None,
    **extra_kwargs: Any,
) -> Any:
    r"""Plot horizontal line segments at each ``y`` from ``xmin`` to ``xmax``.

    Draws one horizontal segment per broadcasted ``(y, xmin, xmax)`` entry,
    optionally filtering by ``where`` or coloring segments by sign via
    ``negpos``.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the horizontal segments.
    y : float or 1D array-like
        Vertical y-coordinate(s) for each horizontal segment.
    xmin : float or 1D array-like
        Left endpoint x-coordinate(s) broadcastable with ``y``.
    xmax : float or 1D array-like
        Right endpoint x-coordinate(s) broadcastable with ``y``.
    colors : str or sequence of str or None, optional
        Single color or per-segment color sequence (takes precedence over
        ``color``).
    color : str or sequence of str or None, optional
        Fallback color or sequence when ``colors`` is ``None``.
    linestyles : str or sequence of str, default 'solid'
        Line style or per-segment sequence of line styles.
    lw : float, default 1.2
        Line stroke width in points (overridden by ``linewidth`` when set).
    alpha : float, default 1.0
        Stroke opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first plotted segment.
    where : array-like of bool or None, optional
        Boolean mask selecting which segments to draw.
    negpos : bool, default False
        If ``True``, color segments with ``xmax >= xmin`` using ``poscolor``
        and ``xmax < xmin`` using ``negcolor``.
    negcolor : str or None, optional
        Color for negative-direction segments when ``negpos=True``.
    poscolor : str or None, optional
        Color for positive-direction segments when ``negpos=True``.
    linewidth : float or None, optional
        Explicit stroke width in points overriding ``lw``.
    linestyle : str or sequence of str or None, optional
        Alias overriding ``linestyles`` when provided.
    ls : str or sequence of str or None, optional
        Short alias overriding ``linestyles`` when provided.
    zorder : float or None, optional
        Drawing order relative to other artists.
    clip_on : bool or None, optional
        Reserved clipping flag for Matplotlib API compatibility.
    **extra_kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the rendered horizontal segments.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> y = np.arange(5, dtype=float)
    >>> lo = np.array([1.2, 2.4, 0.8, 3.1, 2.0])
    >>> hi = np.array([4.5, 5.1, 3.6, 6.2, 4.9])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.hlines(ax, y, lo, hi, colors="#1d4ed8", linewidth=2.2, label="95% CI")
    >>> ax.scatter(0.5 * (lo + hi), y, s=36.0, color="#0f172a")
    >>> ax.format(xlabel="Effect estimate ($\\beta$)", ylabel="Cohort ($k$)")
    >>> fig.save("hlines_confidence_intervals.svg")
    """
    yb, x0b, x1b = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64),
        np.asarray(xmin, dtype=np.float64),
        np.asarray(xmax, dtype=np.float64),
    )
    y_arr, x0_arr, x1_arr = yb.ravel(), x0b.ravel(), x1b.ravel()
    n = y_arr.size
    if n == 0:
        return ax

    where_mask = (
        np.broadcast_to(np.asarray(where, dtype=bool), yb.shape).ravel()
        if where is not None
        else None
    )

    if negpos:
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"
        if np.any(x1_arr < x0_arr):
            is_neg = x1_arr < x0_arr
        elif np.ptp(x0_arr) == 0.0 and np.ptp(x1_arr) == 0.0 and np.any(y_arr < 0.0):
            is_neg = y_arr < 0.0
        else:
            is_neg = np.zeros(n, dtype=bool)
        col_list = [neg_c if bool(is_neg[i]) else pos_c for i in range(n)]
    elif _is_color_sequence(colors):
        col_list = _pick_colors(n, colors=colors)
    else:
        single = (
            colors
            if colors is not None
            else (color if color is not None else Cycle(rc["cycle"]).color_at(0))
        )
        col_list = [str(single)] * n

    eff_ls = (
        linestyle if linestyle is not None else (ls if ls is not None else linestyles)
    )
    if isinstance(eff_ls, str):
        ls_list = [eff_ls] * n
    else:
        seq = list(eff_ls)
        ls_list = [str(seq[i % len(seq)]) for i in range(n)] if seq else ["solid"] * n
    eff_lw = float(linewidth) if linewidth is not None else float(lw)

    first = True
    for i in range(n):
        if where_mask is not None and not bool(where_mask[i]):
            continue
        yi, x0, x1 = float(y_arr[i]), float(x0_arr[i]), float(x1_arr[i])
        if not (math.isfinite(yi) and math.isfinite(x0) and math.isfinite(x1)):
            continue
        plot_kw: dict[str, Any] = {
            "color": col_list[i],
            "linestyle": ls_list[i],
            "linewidth": eff_lw,
            "alpha": float(alpha),
            "label": label if first else None,
        }
        if zorder is not None:
            plot_kw["zorder"] = zorder
        if clip_on is not None:
            plot_kw["clip_on"] = clip_on
        ax.plot([x0, x1], [yi, yi], **plot_kw)
        first = False
    return ax


def vlines(
    ax: Any,
    x: Any,
    ymin: Any,
    ymax: Any,
    colors: Any = None,
    color: Any = None,
    linestyles: str | Sequence[str] = "solid",
    lw: float = 1.2,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    linewidth: float | None = None,
    linestyle: str | Sequence[str] | None = None,
    ls: str | Sequence[str] | None = None,
    zorder: float | None = None,
    clip_on: bool | None = None,
    **extra_kwargs: Any,
) -> Any:
    r"""Plot vertical line segments at each ``x`` from ``ymin`` to ``ymax``.

    Draws one vertical segment per broadcasted ``(x, ymin, ymax)`` entry, with
    optional ``where`` filtering and ``negpos`` sign-based coloring.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the vertical segments.
    x : float or 1D array-like
        Horizontal x-coordinate(s) for each vertical segment.
    ymin : float or 1D array-like
        Bottom endpoint y-coordinate(s) broadcastable with ``x``.
    ymax : float or 1D array-like
        Top endpoint y-coordinate(s) broadcastable with ``x``.
    colors : str or sequence of str or None, optional
        Single color or per-segment color sequence (takes precedence over
        ``color``).
    color : str or sequence of str or None, optional
        Fallback color or sequence when ``colors`` is ``None``.
    linestyles : str or sequence of str, default 'solid'
        Line style or per-segment sequence of line styles.
    lw : float, default 1.2
        Line stroke width in points (overridden by ``linewidth`` when set).
    alpha : float, default 1.0
        Stroke opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first plotted segment.
    where : array-like of bool or None, optional
        Boolean mask selecting which segments to draw.
    negpos : bool, default False
        If ``True``, color segments with ``ymax >= ymin`` using ``poscolor``
        and ``ymax < ymin`` using ``negcolor``.
    negcolor : str or None, optional
        Color for negative-direction segments when ``negpos=True``.
    poscolor : str or None, optional
        Color for positive-direction segments when ``negpos=True``.
    linewidth : float or None, optional
        Explicit stroke width in points overriding ``lw``.
    linestyle : str or sequence of str or None, optional
        Alias overriding ``linestyles`` when provided.
    ls : str or sequence of str or None, optional
        Short alias overriding ``linestyles`` when provided.
    zorder : float or None, optional
        Drawing order relative to other artists.
    clip_on : bool or None, optional
        Reserved clipping flag for Matplotlib API compatibility.
    **extra_kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the rendered vertical segments.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> mz = np.array([112.0, 148.0, 195.0, 241.0, 289.0, 332.0])
    >>> intensity = np.array([28.0, 64.0, 100.0, 42.0, 79.0, 35.0])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.vlines(ax, mz, 0.0, intensity, colors="#0f766e", linewidth=2.0)
    >>> ax.format(xlabel="Mass-to-charge ($m/z$)", ylabel="Rel. intensity ($I$, %)")
    >>> fig.save("vlines_mass_peaks.svg")
    """
    xb, y0b, y1b = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(ymin, dtype=np.float64),
        np.asarray(ymax, dtype=np.float64),
    )
    x_arr, y0_arr, y1_arr = xb.ravel(), y0b.ravel(), y1b.ravel()
    n = x_arr.size
    if n == 0:
        return ax

    where_mask = (
        np.broadcast_to(np.asarray(where, dtype=bool), xb.shape).ravel()
        if where is not None
        else None
    )

    if negpos:
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"
        if np.any(y1_arr < y0_arr):
            is_neg = y1_arr < y0_arr
        elif np.ptp(y0_arr) == 0.0 and np.ptp(y1_arr) == 0.0 and np.any(x_arr < 0.0):
            is_neg = x_arr < 0.0
        else:
            is_neg = np.zeros(n, dtype=bool)
        col_list = [neg_c if bool(is_neg[i]) else pos_c for i in range(n)]
    elif _is_color_sequence(colors):
        col_list = _pick_colors(n, colors=colors)
    else:
        single = (
            colors
            if colors is not None
            else (color if color is not None else Cycle(rc["cycle"]).color_at(0))
        )
        col_list = [str(single)] * n

    eff_ls = (
        linestyle if linestyle is not None else (ls if ls is not None else linestyles)
    )
    if isinstance(eff_ls, str):
        ls_list = [eff_ls] * n
    else:
        seq = list(eff_ls)
        ls_list = [str(seq[i % len(seq)]) for i in range(n)] if seq else ["solid"] * n
    eff_lw = float(linewidth) if linewidth is not None else float(lw)

    first = True
    for i in range(n):
        if where_mask is not None and not bool(where_mask[i]):
            continue
        xi, y0, y1 = float(x_arr[i]), float(y0_arr[i]), float(y1_arr[i])
        if not (math.isfinite(xi) and math.isfinite(y0) and math.isfinite(y1)):
            continue
        plot_kw: dict[str, Any] = {
            "color": col_list[i],
            "linestyle": ls_list[i],
            "linewidth": eff_lw,
            "alpha": float(alpha),
            "label": label if first else None,
        }
        if zorder is not None:
            plot_kw["zorder"] = zorder
        if clip_on is not None:
            plot_kw["clip_on"] = clip_on
        ax.plot([xi, xi], [y0, y1], **plot_kw)
        first = False
    return ax


def lollipop(
    ax: Any,
    x: Any,
    y: Any = None,
    baseline: float = 0.0,
    color: Any = None,
    linecolor: str | None = "#22252A",
    marker: str = "o",
    markersize: float = 5.6,
    linewidth: float = 0.95,
    label: Any = None,
    horizontal: bool = False,
    *,
    stemcolor: str | None = None,
    stemwidth: float | None = None,
    edgecolor: str | None = None,
    ec: str | None = None,
    edgewidth: float | None = None,
    linestyle: str = "solid",
    ls: str | None = None,
    width: float = 0.72,
) -> Any:
    r"""Plot a vertical or horizontal lollipop chart with stems from ``baseline`` and head markers.

    Supports single 1D series, grouped multi-series 2D arrays, mappings, and
    DataFrames (automatically offsetting grouped stems within ``width``).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the lollipop chart.
    x : array-like, 2D array, mapping, or DataFrame
        Category positions (or string labels), or the values themselves when
        ``y`` is ``None`` (in which case positions default to ``0, 1, ...``).
    y : array-like, 2D array, mapping, or DataFrame, optional
        Heights/values for each stem (single 1D series or multi-series 2D
        table matching ``x``).
    baseline : float, default 0.0
        Reference coordinate from which every lollipop stem originates.
    color : str, sequence of str, or Cycle, optional
        Marker fill color (or per-series color palette for multi-series data).
    linecolor : str or None, default '#22252A'
        Stem line color when ``stemcolor`` is not set.
    marker : str, default 'o'
        Marker glyph drawn at each lollipop head.
    markersize : float, default 5.6
        Marker diameter in points for lollipop heads.
    linewidth : float, default 0.95
        Stem stroke width in points (overridden by ``stemwidth`` when set).
    label : str or sequence of str or None, optional
        Legend label(s) for single or multi-series lollipops.
    horizontal : bool, default False
        If ``True``, orient stems horizontally along x against categories on y.
    stemcolor : str or None, optional
        Explicit stem color overriding ``linecolor``.
    stemwidth : float or None, optional
        Explicit stem width in points overriding ``linewidth``.
    edgecolor : str or None, optional
        Marker outline color (overridden by ``ec`` when set).
    ec : str or None, optional
        Short alias overriding ``edgecolor`` for marker outlines when set.
    edgewidth : float or None, optional
        Marker outline stroke width in points.
    linestyle : str, default 'solid'
        Stem dash pattern (overridden by ``ls`` when set).
    ls : str or None, optional
        Short alias overriding ``linestyle``.
    width : float, default 0.72
        Total horizontal/vertical cluster width allocated to grouped
        multi-series stems.

    Returns
    -------
    Axes
        The target axes containing the rendered lollipop chart.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> features = ["Temp", "Wind", "Humidity", "Pressure", "Solar"]
    >>> importance = np.array([0.34, 0.24, 0.19, 0.14, 0.09])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.lollipop(ax, features, importance, color="#0f766e", markersize=7.0)
    >>> ax.format(ylabel="Permutation importance ($\\Delta R^2$)", title="Forecast Feature Importance")
    >>> fig.save("lollipop_feature_importance.svg")
    """
    eff_lw = float(stemwidth) if stemwidth is not None else float(linewidth)
    eff_ls = str(ls) if ls is not None else str(linestyle)
    eff_ec = edgecolor if edgecolor is not None else ec
    eff_ew = (
        float(edgewidth)
        if edgewidth is not None
        else (
            0.8
            if (eff_ec is not None and str(eff_ec).strip().lower() != "none")
            else 0.0
        )
    )
    explicit_stem_col = stemcolor if stemcolor is not None else linecolor
    base = float(baseline)
    ms_area = float(markersize) ** 2

    def _next_cycle_spec() -> str:
        idx = int(getattr(ax, "_lollipop_cycle_idx", 0))
        ax._lollipop_cycle_idx = idx + 1
        return f"C{idx}"

    def _emit_single(
        pos_arr: np.ndarray,
        val_arr: np.ndarray,
        m_col: str | None,
        s_lbl: str | None,
        draw_base: bool,
    ) -> None:
        mask = np.isfinite(pos_arr) & np.isfinite(val_arr)
        p = pos_arr[mask]
        v = val_arr[mask]
        if p.size == 0:
            return
        head_col = m_col if m_col is not None else _next_cycle_spec()
        stem_col = explicit_stem_col if explicit_stem_col is not None else head_col
        if horizontal:
            if draw_base and math.isfinite(base) and base != 0.0:
                ax.axvline(base, color="#7a8288", linewidth=0.75, alpha=0.65)
            hlines(ax, p, base, v, color=stem_col, lw=eff_lw, linestyle=eff_ls)
            ax.scatter(
                v,
                p,
                s=ms_area,
                color=head_col,
                marker=marker,
                edgecolor=eff_ec,
                edgewidth=eff_ew,
                label=s_lbl,
            )
        else:
            if draw_base and math.isfinite(base) and base != 0.0:
                ax.axhline(base, color="#7a8288", linewidth=0.75, alpha=0.65)
            vlines(ax, p, base, v, color=stem_col, lw=eff_lw, linestyle=eff_ls)
            ax.scatter(
                p,
                v,
                s=ms_area,
                color=head_col,
                marker=marker,
                edgecolor=eff_ec,
                edgewidth=eff_ew,
                label=s_lbl,
            )

    tick_labels: list[str] | None = None
    axis_label: str | None = None
    col_labels: list[str | None] | None = None
    arr_2d: np.ndarray | None = None
    base_pos: np.ndarray | None = None

    if y is None:
        if hasattr(x, "columns") and hasattr(x, "to_numpy"):
            arr_2d = np.asarray(x.to_numpy(), dtype=np.float64)
            if arr_2d.ndim == 1:
                arr_2d = arr_2d[:, None]
            idx_obj = getattr(x, "index", None)
            if idx_obj is not None:
                base_pos_raw, cat_lbls, _ = to_numeric_or_categorical(idx_obj)
                base_pos = np.asarray(base_pos_raw, dtype=np.float64).ravel()
                if cat_lbls is not None:
                    tick_labels = [str(lbl) for lbl in cat_lbls]
                idx_name = getattr(idx_obj, "name", None)
                if idx_name is not None and str(idx_name) != "":
                    axis_label = str(idx_name)
            else:
                base_pos = np.arange(arr_2d.shape[0], dtype=np.float64)
            col_labels = [str(c) for c in x.columns]
        elif hasattr(x, "index") and hasattr(x, "to_numpy"):
            vals = np.asarray(x.to_numpy(), dtype=np.float64).ravel()
            base_pos_raw, cat_lbls, _ = to_numeric_or_categorical(x.index)
            pos = np.asarray(base_pos_raw, dtype=np.float64).ravel()
            if cat_lbls is not None:
                tick_labels = [str(lbl) for lbl in cat_lbls]
            idx_name = getattr(x.index, "name", None)
            if idx_name is not None and str(idx_name) != "":
                axis_label = str(idx_name)
            _emit_single(
                pos,
                vals,
                str(color) if isinstance(color, str) else None,
                str(label) if label is not None else None,
                True,
            )
            if tick_labels is not None:
                if horizontal:
                    ax.format(yticks=pos.tolist(), yticklabels=tick_labels)
                else:
                    ax.format(xticks=pos.tolist(), xticklabels=tick_labels)
            if axis_label is not None:
                if horizontal:
                    ax.format(ylabel=axis_label)
                else:
                    ax.format(xlabel=axis_label)
            return ax
        else:
            raw_arr = np.asarray(x, dtype=np.float64)
            if raw_arr.ndim == 2:
                arr_2d = raw_arr
                base_pos = np.arange(arr_2d.shape[0], dtype=np.float64)
            else:
                vals = raw_arr.ravel()
                pos = np.arange(vals.size, dtype=np.float64)
                _emit_single(
                    pos,
                    vals,
                    str(color) if isinstance(color, str) else None,
                    str(label) if label is not None else None,
                    True,
                )
                return ax
    else:
        y_is_df = hasattr(y, "columns") and hasattr(y, "to_numpy")
        y_arr = np.asarray(y.to_numpy() if y_is_df else y, dtype=np.float64)
        pos_raw, cat_lbls, _ = to_numeric_or_categorical(x)
        pos = np.asarray(pos_raw, dtype=np.float64).ravel()
        if cat_lbls is not None:
            tick_labels = [str(lbl) for lbl in cat_lbls]
        if y_arr.ndim == 2:
            arr_2d = y_arr
            base_pos = pos
            if y_is_df:
                col_labels = [str(c) for c in y.columns]
        else:
            vals = y_arr.ravel()
            if pos.size != vals.size:
                raise ValueError(
                    f"lollipop() length mismatch: {pos.size} vs {vals.size}"
                )
            _emit_single(
                pos,
                vals,
                str(color) if isinstance(color, str) else None,
                str(label) if label is not None else None,
                True,
            )
            if tick_labels is not None:
                if horizontal:
                    ax.format(yticks=pos.tolist(), yticklabels=tick_labels)
                else:
                    ax.format(xticks=pos.tolist(), xticklabels=tick_labels)
            return ax

    assert arr_2d is not None and base_pos is not None
    n_rows, n_cols = arr_2d.shape
    if base_pos.size != n_rows:
        raise ValueError(f"lollipop() row length mismatch: {base_pos.size} vs {n_rows}")
    if n_rows == 0 or n_cols == 0:
        return ax

    if n_cols > 1:
        sorted_pos = np.sort(base_pos[np.isfinite(base_pos)])
        diffs = np.diff(sorted_pos)
        pos_diffs = diffs[diffs > 1e-12]
        min_step = float(np.min(pos_diffs)) if pos_diffs.size > 0 else 1.0
        offsets, _ = compute_dodged_offsets(n_cols, float(width) * min_step)
    else:
        offsets = [0.0]

    color_seq: list[str] | None = None
    fixed_color: str | None = None
    if isinstance(color, str):
        fixed_color = color
    elif _is_color_sequence(color):
        color_seq = [str(c) for c in color]

    lbl_seq: list[str | None]
    if isinstance(label, (list, tuple)):
        lbl_seq = [str(l) if l is not None else None for l in label]
    elif label is not None:
        lbl_seq = [str(label)] + [None] * (n_cols - 1)
    elif col_labels is not None:
        lbl_seq = col_labels
    else:
        lbl_seq = [None] * n_cols

    for j in range(n_cols):
        if fixed_color is not None:
            col_j: str | None = fixed_color
        elif color_seq is not None and color_seq:
            col_j = color_seq[j % len(color_seq)]
        else:
            col_j = None
        lbl_j = lbl_seq[j] if j < len(lbl_seq) else None
        _emit_single(base_pos + offsets[j], arr_2d[:, j], col_j, lbl_j, j == 0)

    if tick_labels is not None:
        if horizontal:
            ax.format(yticks=base_pos.tolist(), yticklabels=tick_labels)
        else:
            ax.format(xticks=base_pos.tolist(), xticklabels=tick_labels)
    if axis_label is not None:
        if horizontal:
            ax.format(ylabel=axis_label)
        else:
            ax.format(xlabel=axis_label)
    return ax


def lollipoph(
    ax: Any,
    y: Any,
    x: Any = None,
    baseline: float = 0.0,
    color: Any = None,
    linecolor: str | None = "#22252A",
    marker: str = "o",
    markersize: float = 5.6,
    linewidth: float = 1.0,
    label: Any = None,
    **kwargs: Any,
) -> Any:
    r"""Plot a horizontal lollipop chart (convenience wrapper for ``lollipop(..., horizontal=True)``).

    Draws horizontal stems originating from ``baseline`` along the x-axis to
    marker heads positioned at category coordinates ``y``.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the horizontal lollipop chart.
    y : array-like, 2D array, mapping, or DataFrame
        Vertical category positions/labels, or horizontal values when ``x`` is
        ``None``.
    x : array-like, 2D array, mapping, or DataFrame, optional
        Horizontal stem lengths/values corresponding to ``y``.
    baseline : float, default 0.0
        Reference x-coordinate from which stems start.
    color : str, sequence of str, or Cycle, optional
        Head marker color or per-series palette.
    linecolor : str or None, default '#22252A'
        Stem stroke color.
    marker : str, default 'o'
        Marker symbol placed at each stem tip.
    markersize : float, default 5.6
        Marker diameter in points.
    linewidth : float, default 1.0
        Stem line width in points.
    label : str or sequence of str or None, optional
        Legend label(s) for single or multi-series data.
    **kwargs : Any
        Additional keyword options forwarded to :func:`lollipop` (such as
        ``stemcolor``, ``stemwidth``, ``edgecolor``, ``linestyle``, ``width``).

    Returns
    -------
    Axes
        The target axes containing the rendered horizontal lollipop chart.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> genes = ["TP53", "KRAS", "PIK3CA", "EGFR", "BRCA1"]
    >>> log2fc = np.array([2.4, 1.8, -1.5, 2.9, -2.1])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.lollipoph(ax, genes, log2fc, baseline=0.0, color="#1d4ed8", markersize=7.0)
    >>> ax.format(xlabel="Log2 fold change ($\\log_2 \\mathrm{FC}$)", title="Differential Expression")
    >>> fig.save("lollipoph_fold_change.svg")
    """
    kwargs.pop("horizontal", None)
    return lollipop(
        ax,
        y,
        x,
        baseline=baseline,
        color=color,
        linecolor=linecolor,
        marker=marker,
        markersize=markersize,
        linewidth=linewidth,
        label=label,
        horizontal=True,
        **kwargs,
    )


def _normalize_feature_groups(feature_values: Any, n_groups: int) -> list[np.ndarray]:
    if hasattr(feature_values, "to_numpy"):
        fv = np.asarray(feature_values.to_numpy(), dtype=np.float64)
        if fv.ndim == 2:
            return [fv[:, i].ravel() for i in range(fv.shape[1])]
        return [fv.ravel()]
    if isinstance(feature_values, Mapping):
        return [
            np.asarray(v, dtype=np.float64).ravel() for v in feature_values.values()
        ]
    if isinstance(feature_values, (list, tuple)) and is_sequence_of_sequences(
        feature_values
    ):
        return [np.asarray(g, dtype=np.float64).ravel() for g in feature_values]
    fv_arr = np.asarray(feature_values, dtype=np.float64)
    if fv_arr.ndim == 2:
        if fv_arr.shape[1] == n_groups:
            return [fv_arr[:, i].ravel() for i in range(fv_arr.shape[1])]
        if fv_arr.shape[0] == n_groups:
            return [fv_arr[i, :].ravel() for i in range(fv_arr.shape[0])]
        return [fv_arr[:, i].ravel() for i in range(fv_arr.shape[1])]
    if n_groups == 1:
        return [fv_arr.ravel()]
    raise ValueError("feature_values shape does not match dataset groups")


def beeswarm(
    ax: Any,
    dataset: Any,
    positions: Any = None,
    labels: Sequence[str] | None = None,
    orientation: str | None = None,
    colors: Any = None,
    s: float = 22.0,
    width: float = 0.72,
    alpha: float = 0.85,
    seed: int = 0,
    *,
    levels: Any = None,
    orient: str | None = None,
    vertical: bool | None = None,
    ss: float | None = None,
    feature_values: Any = None,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool | str | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    sort: bool | None = None,
    max_display: int | None = None,
    zero_line: bool = False,
    edgecolor: Any = None,
    ec: Any = None,
    linewidth: float | None = None,
    lw: float | None = None,
    edgewidth: float | None = None,
    facecolor: Any = None,
    fc: Any = None,
    color: Any = None,
) -> Any:
    r"""Plot a deterministic Clarke-Eklund beeswarm or SHAP-style feature-colored beeswarm.

    Places every observation point without overlap along the perpendicular
    swarmed axis using a deterministic packing algorithm. When
    ``feature_values`` (or ``cmap`` with 2D input) is supplied, switches into
    SHAP-style continuous feature-value coloring and returns a
    :class:`~plotato.axes.Mappable`.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the beeswarm plot.
    dataset : 1D/2D array-like, sequence of 1D arrays, mapping, or DataFrame
        Sample distributions to swarm. Accepts a 1D vector, a sequence of 1D
        arrays, a 2D array ``(n_samples, n_groups)``, a dict ``{label: vals}``,
        or a DataFrame.
    positions : 1D array-like, 2D levels array, or None, optional
        Explicit group center coordinates (or a 2D array of per-sample grouping
        levels matching ``dataset``).
    labels : sequence of str or None, optional
        Category tick labels (inferred from dict keys or DataFrame columns when
        omitted).
    orientation : {'vertical', 'horizontal', 'v', 'h'} or None, optional
        Swarm axis orientation. Defaults to horizontal in SHAP mode and
        vertical otherwise.
    colors : str, sequence of str, or Cycle, optional
        Per-group color palette (used when not in continuous SHAP colormap mode).
    s : float, default 22.0
        Marker area in points squared (overridden by ``ss`` when set).
    width : float, default 0.72
        Maximum swarm band width in category-axis units.
    alpha : float, default 0.85
        Marker opacity in ``[0, 1]``.
    seed : int, default 0
        Deterministic tie-breaking seed for symmetric swarm placement.
    levels : array-like or None, optional
        Explicit grouping level values aligned with ``dataset`` entries.
    orient : str or None, optional
        Seaborn-style alias for ``orientation``.
    vertical : bool or None, optional
        Explicit boolean orientation flag (``True`` for vertical, ``False`` for
        horizontal).
    ss : float or None, optional
        Alias overriding ``s`` (marker area in points squared).
    feature_values : 1D/2D array-like, sequence, mapping, or DataFrame, optional
        Secondary numeric feature values matching ``dataset`` shape used to
        color markers continuously via ``cmap`` (SHAP summary beeswarm mode).
    cmap : str or Colormap or None, optional
        Colormap used to map ``feature_values`` (or values in 2D SHAP mode).
    norm : Normalize, str, or None, optional
        Color normalizer applied to ``feature_values``.
    vmin : float or None, optional
        Lower color-mapping bound for ``feature_values``.
    vmax : float or None, optional
        Upper color-mapping bound for ``feature_values``.
    colorbar : bool, str, or None, optional
        Whether to attach a colorbar in SHAP/colormapped mode (or a location
        string like ``'r'``).
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()``.
    sort : bool or None, optional
        If ``True``, sort features by descending mean absolute value (default
        ``True`` in SHAP mode).
    max_display : int or None, optional
        Maximum number of top groups/features to display after sorting.
    zero_line : bool, default False
        If ``True``, draw a dashed reference line at value ``0.0``.
    edgecolor : str or None, optional
        Marker outline color (overridden by ``ec`` when provided).
    ec : str or None, optional
        Short alias overriding ``edgecolor`` for marker outlines when set.
    linewidth : float or None, optional
        Marker outline stroke width in points (used when ``edgewidth`` is
        ``None``).
    lw : float or None, optional
        Short alias for ``linewidth``.
    edgewidth : float or None, optional
        Explicit marker outline stroke width in points.
    facecolor : str or sequence of str or None, optional
        Alias for ``colors`` used when ``colors`` is ``None``.
    fc : str or sequence of str or None, optional
        Short alias for ``facecolor`` specifying fill color(s) when set.
    color : str or sequence of str or None, optional
        Fallback fill color or sequence when ``colors`` and ``facecolor`` are
        omitted.

    Returns
    -------
    Axes or Mappable
        Returns a :class:`~plotato.axes.Mappable` when feature-colormapped
        (SHAP mode), otherwise returns ``ax``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(10)
    >>> assays = {
    ...     "Control": rng.normal(12.0, 1.8, size=45),
    ...     "Dose 10 uM": rng.normal(16.5, 2.2, size=45),
    ...     "Dose 50 uM": rng.normal(21.0, 2.5, size=45),
    ... }
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
    >>> plt.extra_plots.beeswarm(ax, assays, s=24.0, alpha=0.88)
    >>> ax.format(ylabel="Activity ($A$, U/mL)", title="Enzyme Activity Beeswarm")
    >>> fig.save("beeswarm_enzyme_activity.svg")
    """
    eff_s = float(ss) if ss is not None else float(s)
    eff_colors = (
        colors
        if colors is not None
        else (facecolor if facecolor is not None else (fc if fc is not None else color))
    )
    eff_ec = edgecolor if ec is None else ec
    raw_ew = (
        edgewidth
        if edgewidth is not None
        else (linewidth if linewidth is not None else lw)
    )
    eff_ew = (
        float(raw_ew) if raw_ew is not None else (0.6 if eff_ec is not None else 0.0)
    )

    groups, auto_labels = _normalize_groups(dataset)
    if labels is None:
        labels = auto_labels
    n_groups = len(groups)
    if n_groups == 0:
        return ax

    is_2d_input = (isinstance(dataset, np.ndarray) and dataset.ndim == 2) or (
        hasattr(dataset, "columns") and hasattr(dataset, "to_numpy")
    )
    shap_mode = feature_values is not None or (
        is_2d_input and (cmap is not None or colorbar is not None)
    )

    fv_groups: list[np.ndarray] | None = None
    if shap_mode:
        if feature_values is not None:
            fv_groups = _normalize_feature_groups(feature_values, n_groups)
            if len(fv_groups) != n_groups:
                raise ValueError(
                    f"feature_values group count ({len(fv_groups)}) != dataset group count ({n_groups})"
                )
        else:
            fv_groups = [g.copy() for g in groups]

    # Resolve positional `positions` vs `levels` (either as kwarg or 2nd positional arg).
    raw_levels: Any = levels
    pos_arg: Any = None
    if levels is not None:
        pos_arg = positions
    elif positions is not None:
        pos_arr = np.asarray(positions)
        if (
            is_2d_input
            and pos_arr.ndim == 2
            and pos_arr.shape == np.asarray(dataset).shape
        ):
            raw_levels = positions
        elif (
            pos_arr.ndim == 1
            and n_groups == 1
            and pos_arr.size == groups[0].size
            and pos_arr.size != 1
        ):
            raw_levels = positions
        else:
            pos_arg = positions

    has_explicit_positions = (raw_levels is not None) or (pos_arg is not None)

    if raw_levels is not None:
        lvl_arr = np.asarray(raw_levels, dtype=np.float64)
        if (
            is_2d_input
            and lvl_arr.ndim == 2
            and lvl_arr.shape == np.asarray(dataset).shape
        ):
            # Check if each column has a constant finite level (standard UltraPlot 2D levels array).
            col_levels: list[float] = []
            uniform_cols = True
            for j in range(lvl_arr.shape[1]):
                col_fin = lvl_arr[:, j][np.isfinite(lvl_arr[:, j])]
                uniq = np.unique(col_fin)
                if uniq.size == 1:
                    col_levels.append(float(uniq[0]))
                else:
                    uniform_cols = False
                    break
            if uniform_cols and len(col_levels) == n_groups:
                pos_raw = col_levels
            else:
                flat_d = np.concatenate(groups)
                flat_l = (
                    lvl_arr.T.ravel()
                    if lvl_arr.shape[1] == n_groups
                    else lvl_arr.ravel()
                )
                uniq_lvls = np.unique(flat_l[np.isfinite(flat_l)])
                groups = [flat_d[flat_l == u] for u in uniq_lvls]
                if fv_groups is not None:
                    flat_fv = np.concatenate(fv_groups)
                    fv_groups = [flat_fv[flat_l == u] for u in uniq_lvls]
                n_groups = len(groups)
                pos_raw = [float(u) for u in uniq_lvls]
        elif (
            lvl_arr.ndim == 1
            and lvl_arr.size == n_groups
            and not (n_groups == 1 and groups[0].size > 1)
        ):
            pos_raw = [float(v) for v in lvl_arr]
        else:
            flat_d = np.concatenate(groups)
            flat_l = lvl_arr.ravel()
            if flat_l.size != flat_d.size:
                raise ValueError(
                    f"levels size ({flat_l.size}) != dataset size ({flat_d.size})"
                )
            uniq_lvls = np.unique(flat_l[np.isfinite(flat_l)])
            groups = [flat_d[flat_l == u] for u in uniq_lvls]
            if fv_groups is not None:
                flat_fv = np.concatenate(fv_groups)
                fv_groups = [flat_fv[flat_l == u] for u in uniq_lvls]
            n_groups = len(groups)
            pos_raw = [float(u) for u in uniq_lvls]
    elif pos_arg is not None:
        pos_raw = [float(p) for p in pos_arg]
    else:
        pos_raw = [float(i) for i in range(n_groups)]

    if len(pos_raw) != n_groups:
        raise ValueError(
            f"positions length ({len(pos_raw)}) != number of groups ({n_groups})"
        )

    # Sort / limit features in SHAP mode
    if shap_mode:
        eff_sort = (not has_explicit_positions) if sort is None else bool(sort)
        indices = list(range(n_groups))
        if eff_sort:

            def _importance(idx: int) -> float:
                arr = groups[idx]
                fin = arr[np.isfinite(arr)]
                return float(np.mean(np.abs(fin))) if fin.size > 0 else 0.0

            indices.sort(key=_importance)
        if (
            max_display is not None
            and int(max_display) > 0
            and len(indices) > int(max_display)
        ):
            indices = indices[-int(max_display) :]
        groups = [groups[i] for i in indices]
        if fv_groups is not None:
            fv_groups = [fv_groups[i] for i in indices]
        if labels is not None:
            lbl_src = list(labels)
            labels = [
                str(lbl_src[i]) if i < len(lbl_src) else f"Feature {i}" for i in indices
            ]
        elif is_2d_input and not has_explicit_positions:
            labels = [f"Feature {i}" for i in indices]
        pos_list = (
            [pos_raw[i] for i in indices]
            if has_explicit_positions
            else [float(i) for i in range(len(groups))]
        )
        n_groups = len(groups)
    else:
        pos_list = pos_raw

    finite_masks = [np.isfinite(g) for g in groups]
    finite_all = [g[m] for g, m in zip(groups, finite_masks)]
    non_empty = [g for g in finite_all if g.size > 0]
    if not non_empty:
        return ax

    g_min = min(float(np.min(g)) for g in non_empty)
    g_max = max(float(np.max(g)) for g in non_empty)
    val_span = max(1e-6, g_max - g_min)

    if orientation is not None:
        eff_orient = str(orientation)
    elif orient is not None:
        eff_orient = str(orient)
    elif vertical is not None:
        eff_orient = "v" if vertical else "h"
    else:
        eff_orient = "h"
    is_horiz = eff_orient.strip().lower().startswith("h")
    half_w = max(0.05, 0.5 * float(width))

    # Collision radii in (swarm_offset, data_value) coordinates.
    d_frac = max(0.015, min(0.085, math.sqrt(max(1.0, eff_s)) / 155.0))
    ry = d_frac * val_span * 1.15
    if len(pos_list) > 1:
        pos_span = max(1e-6, max(pos_list) - min(pos_list))
        rx_unit = pos_span / max(1, n_groups - 1)
    else:
        rx_unit = 1.0
    rx = min(half_w * 0.45, max(0.015, d_frac * rx_unit * max(1.3, 0.42 * n_groups)))

    if shap_mode and zero_line and is_horiz and g_min < 0.0 < g_max:
        ax.axvline(0.0, color="#9CA3AF", linewidth=0.9, linestyle="--", alpha=0.8)

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    palette = _pick_colors(n_groups, colors=eff_colors)

    if shap_mode and fv_groups is not None:
        raw_fv_list: list[np.ndarray] = []
        for g_idx, (m, fv_raw) in enumerate(zip(finite_masks, fv_groups)):
            fv_sub = (
                fv_raw[m]
                if fv_raw.size == m.size
                else np.resize(fv_raw, int(np.count_nonzero(m)))
            )
            raw_fv_list.append(fv_sub)

        fin_parts = [f[np.isfinite(f)] for f in raw_fv_list if np.any(np.isfinite(f))]
        all_fin = np.concatenate(fin_parts) if fin_parts else np.array([0.0, 1.0])
        eff_vmin = float(vmin) if vmin is not None else float(np.min(all_fin))
        eff_vmax = float(vmax) if vmax is not None else float(np.max(all_fin))
        if eff_vmax <= eff_vmin:
            eff_vmax = eff_vmin + 1.0

    base_seed = int(seed) & ((1 << 64) - 1)

    for g_idx, (vals, pos, col) in enumerate(zip(finite_all, pos_list, palette)):
        if vals.size == 0:
            continue
        order = np.argsort(vals, kind="mergesort")
        sorted_vals = vals[order]

        placed_off = np.asarray(
            _native.compute_beeswarm_offsets_elliptical(
                np.ascontiguousarray(sorted_vals, dtype=np.float64),
                float(half_w),
                float(rx),
                float(ry),
                (base_seed + g_idx) & ((1 << 64) - 1),
            ),
            dtype=np.float64,
        )

        xs_g = sorted_vals if is_horiz else (pos + placed_off)
        ys_g = (pos + placed_off) if is_horiz else sorted_vals

        if shap_mode and fv_groups is not None:
            fv_sorted = raw_fv_list[g_idx][order]
            c_vals = np.where(
                np.isfinite(fv_sorted), fv_sorted, 0.5 * (eff_vmin + eff_vmax)
            )
            all_x.append(xs_g)
            all_y.append(ys_g)
            all_c.append(c_vals)
        else:
            lbl = (
                str(labels[g_idx])
                if (labels is not None and g_idx < len(labels))
                else None
            )
            ax.scatter(
                xs_g,
                ys_g,
                s=eff_s,
                color=col,
                alpha=float(alpha),
                edgecolor=eff_ec,
                edgewidth=eff_ew,
                label=lbl,
            )

    if labels is not None:
        lbl_list = [str(l) for l in labels]
        if is_horiz:
            ax.format(yticks=pos_list, yticklabels=lbl_list)
        else:
            ax.format(xticks=pos_list, xticklabels=lbl_list)

    if shap_mode and all_x:
        eff_cmap = cmap if cmap is not None else "BuRd"
        fx = np.concatenate(all_x)
        fy = np.concatenate(all_y)
        fc = np.concatenate(all_c)
        eff_norm = norm
        eff_levels: list[float] | None = None
        if (
            eff_norm is None
            and vmin is None
            and vmax is None
            and eff_vmin < 0.0 < eff_vmax
        ):
            # UltraPlot default diverging auto-discretization for feature-value beeswarm (`BuRd`).
            abs_max = max(abs(eff_vmin), abs(eff_vmax))
            eff_vmin = -abs_max
            eff_vmax = abs_max
            eff_levels = np.linspace(eff_vmin, eff_vmax, 11).tolist()
        mappable = ax.scatter(
            fx,
            fy,
            s=eff_s,
            c=fc,
            cmap=eff_cmap,
            norm=eff_norm,
            levels=eff_levels,
            vmin=eff_vmin,
            vmax=eff_vmax,
            alpha=float(alpha),
            edgecolor=eff_ec,
            edgewidth=eff_ew,
        )
        want_cb = (
            (True if isinstance(colorbar, str) else bool(colorbar))
            if colorbar is not None
            else (colorbar_kw is not None)
        )
        if want_cb:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if isinstance(colorbar, str):
                cb_kw.setdefault("loc", colorbar)
            if "title" in cb_kw:
                title_val = cb_kw.pop("title")
                if "label" not in cb_kw:
                    cb_kw["label"] = title_val
            if "label" not in cb_kw:
                cb_kw["label"] = (
                    "Feature value" if feature_values is not None else "Value"
                )
            ax.colorbar(mappable, **cb_kw)
        return mappable

    return ax


def ridgeline(
    ax: Any,
    dataset: Any,
    labels: Sequence[str] | None = None,
    overlap: float = 0.65,
    colors: Any = None,
    alpha: float = 0.78,
    edgecolor: Any = "#22252A",
    linewidth: float = 0.9,
    horizontal: bool = False,
    bw: float | None = None,
    *,
    cmap: Any = None,
    facecolor: Any = None,
    fc: Any = None,
    ec: Any = None,
    lw: float | None = None,
    color: Any = None,
    linestyle: str | None = None,
    ls: str | None = None,
    hist: bool = False,
    bins: int | Sequence[float] = 20,
    histtype: str = "stepfilled",
    positions: Sequence[float] | None = None,
    height: float | Sequence[float] | None = None,
    fill: bool = True,
    points: int = 160,
    bw_method: str | float | None = None,
    kde_kw: Mapping[str, Any] | None = None,
    hist_kw: Mapping[str, Any] | None = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> list[Any]:
    r"""Plot stacked overlapping KDE or histogram ridgeline ("joy") distributions.

    Draws multiple 1D distributions offset vertically (or horizontally when
    ``horizontal=True``) with controllable ``overlap``, optional continuous
    ``positions``/``height`` scaling, and optional colormap encoding across
    ridges.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to render the ridgeline plot.
    dataset : sequence of 1D arrays, 2D array, mapping, or DataFrame
        Group distributions to plot. Accepts a list of 1D arrays, a 2D array
        ``(n_samples, n_groups)``, a dict ``{label: values}``, or a DataFrame.
    labels : sequence of str or None, optional
        Labels for each ridge (inferred from dict keys or DataFrame columns
        when omitted).
    overlap : float, default 0.65
        Fractional overlap in ``[0, 0.95]`` between consecutive ridges when
        ``positions`` is ``None``.
    colors : str, sequence of str, or Cycle, optional
        Fill colors assigned across ridges when ``cmap`` is ``None``.
    alpha : float, default 0.78
        Fill opacity of ridge polygons in ``[0, 1]``.
    edgecolor : str or sequence of str, default '#22252A'
        Outline stroke color along each ridge crest (overridden by ``ec``).
    linewidth : float, default 0.9
        Outline stroke width in points (overridden by ``lw``).
    horizontal : bool, default False
        If ``True``, orient ridges horizontally with baselines along x instead
        of stacked along y.
    bw : float or None, optional
        Explicit Gaussian KDE bandwidth in data units.
    cmap : str or Colormap or None, optional
        Colormap mapping ridge index or continuous ``positions`` to fill
        colors.
    facecolor : str or sequence of str or None, optional
        Explicit ridge fill color(s) taking precedence over ``colors``.
    fc : str or sequence of str or None, optional
        Short alias for ``facecolor`` specifying fill color(s) when set.
    ec : str or sequence of str or None, optional
        Short alias overriding ``edgecolor`` for ridge outlines when set.
    lw : float or None, optional
        Short alias overriding ``linewidth``.
    color : str or sequence of str or None, optional
        Fallback fill color(s) when ``colors`` and ``facecolor`` are ``None``.
    linestyle : str or None, optional
        Ridge outline dash style (overridden by ``ls`` when set).
    ls : str or None, optional
        Short alias overriding ``linestyle``.
    hist : bool, default False
        If ``True``, render binned histogram ridges instead of smooth Gaussian
        KDE curves.
    bins : int or sequence of float, default 20
        Bin count or explicit bin edges used when ``hist=True``.
    histtype : {'stepfilled', 'step'}, default 'stepfilled'
        Histogram ridge style when ``hist=True``.
    positions : sequence of float or None, optional
        Explicit continuous baseline coordinates for each ridge (length
        ``n_groups``).
    height : float or sequence of float or None, optional
        Peak amplitude of each ridge in baseline-axis units when ``positions``
        is supplied.
    fill : bool, default True
        Whether to fill beneath each ridge curve to its baseline.
    points : int, default 160
        Number of grid evaluation points per Gaussian KDE curve.
    bw_method : str, float, or None, optional
        Bandwidth rule or scalar multiplier passed to the KDE estimator when
        ``bw`` is ``None``.
    kde_kw : mapping of str to Any, optional
        Extra keyword arguments configuring KDE evaluation.
    hist_kw : mapping of str to Any, optional
        Extra keyword arguments forwarded to ``numpy.histogram`` when
        ``hist=True``.
    norm : Normalize, str, or None, optional
        Color normalizer used together with ``cmap``.
    vmin : float or None, optional
        Lower color-mapping bound when ``cmap`` is set.
    vmax : float or None, optional
        Upper color-mapping bound when ``cmap`` is set.
    colorbar : bool, str, or None, optional
        If truthy (or location string like ``'r'``), attach a colorbar when
        ``cmap`` is set.
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    list of Any
        List of rendered ridge artist handles.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(13)
    >>> months = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"]
    >>> means = [2.0, 8.5, 16.0, 23.5, 17.5, 7.0]
    >>> temps = {m: rng.normal(mu, 3.4, size=180) for m, mu in zip(months, means)}
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.4)
    >>> plt.extra_plots.ridgeline(ax, temps, overlap=0.55, cmap="coolwarm")
    >>> ax.format(xlabel="Daily mean temperature ($T$, C)", title="Seasonal Temperature Shift")
    >>> fig.save("ridgeline_seasonal_temp.svg")
    """
    from .plot_types import _build_colorbar_kw, _eval_norm_array, _resolve_color_mapping

    groups, auto_labels = _normalize_groups(dataset)
    if labels is None:
        labels = auto_labels
    n_groups = len(groups)
    if labels is not None:
        lbl_list = [str(l) for l in labels]
        if len(lbl_list) != n_groups:
            raise ValueError(
                f"Number of labels ({len(lbl_list)}) must match number of distributions ({n_groups})"
            )
    else:
        lbl_list = None

    finite_groups = [g[np.isfinite(g)] for g in groups]
    non_empty = [g for g in finite_groups if g.size > 0]
    if n_groups == 0 or not non_empty:
        raise ValueError("No valid distributions to plot")

    if positions is not None:
        pos_list = [float(p) for p in positions]
        if len(pos_list) != n_groups:
            raise ValueError(
                f"Number of positions ({len(pos_list)}) must match number of distributions ({n_groups})"
            )
        if height is None:
            if n_groups > 1:
                diffs = np.diff(np.sort(np.asarray(pos_list, dtype=np.float64)))
                pos_diffs = diffs[diffs > 0.0]
                auto_h = 0.85 * float(np.min(pos_diffs)) if pos_diffs.size > 0 else 1.0
            else:
                auto_h = 1.0
            heights = [auto_h] * n_groups
        elif isinstance(height, (int, float, np.number)):
            heights = [float(height)] * n_groups
        else:
            heights = [float(h) for h in height]
            if len(heights) != n_groups:
                raise ValueError(
                    f"Number of heights ({len(heights)}) must match number of distributions ({n_groups})"
                )
    else:
        clamped_overlap = min(0.95, max(0.0, float(overlap)))
        step_h = 1.0 - clamped_overlap
        if horizontal:
            pos_list = [float(i) * step_h for i in range(n_groups)]
        else:
            pos_list = [float(n_groups - 1 - i) * step_h for i in range(n_groups)]
        heights = [1.0] * n_groups

    eff_fc = facecolor if facecolor is not None else fc
    eff_ec = edgecolor if ec is None else ec
    eff_lw = float(lw) if lw is not None else float(linewidth)
    eff_ls = linestyle if linestyle is not None else ls

    mappable: Mappable | None = None
    ax_norm: Any = None
    if cmap is not None:
        c_vals = (
            np.asarray(pos_list, dtype=np.float64)
            if positions is not None
            else np.linspace(0.0, 1.0, max(1, n_groups))
        )
        cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = (
            _resolve_color_mapping(
                c_vals,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
            )
        )
        t_vals = _eval_norm_array(c_vals, eff_vmin, eff_vmax, eff_norm)
        palette = [cm.sample(float(tv)) for tv in t_vals]
        mappable = Mappable(
            cm.to_plotato_name(),
            eff_vmin,
            eff_vmax,
            ax._id,
            levels=resolved_levels,
            norm=eff_norm,
        )
        ax._last_mappable = mappable
    elif eff_fc is not None:
        palette = _pick_colors(n_groups, colors=eff_fc)
    elif colors is not None:
        palette = _pick_colors(n_groups, colors=colors)
    elif color is not None:
        palette = _pick_colors(n_groups, colors=color)
    else:
        palette = _pick_colors(n_groups)

    gmin = min(float(np.min(g)) for g in non_empty)
    gmax = max(float(np.max(g)) for g in non_empty)
    span = max(1e-6, gmax - gmin)
    pad = 0.14 * span

    kde_opts = dict(kde_kw) if kde_kw is not None else {}
    eff_points = max(4, int(kde_opts.pop("points", kde_opts.pop("stepsize", points))))
    eff_bw = kde_opts.pop("bw_method", bw_method if bw_method is not None else bw)
    kde_weights = kde_opts.pop("weights", None)
    line_col_override = kde_opts.pop("color", None)
    line_ls = kde_opts.pop("linestyle", kde_opts.pop("ls", eff_ls))
    line_lw = float(kde_opts.pop("linewidth", kde_opts.pop("lw", eff_lw)))

    hist_opts = dict(hist_kw) if hist_kw is not None else {}
    eff_bins = hist_opts.pop("bins", bins)
    eff_histtype = str(hist_opts.pop("histtype", histtype)).strip().lower()

    artists: list[Any] = [None] * n_groups
    draw_order = (
        sorted(range(n_groups), key=lambda idx: (pos_list[idx], idx))
        if horizontal
        else sorted(range(n_groups), key=lambda idx: (-pos_list[idx], idx))
    )

    if hist:
        if isinstance(eff_bins, (int, np.integer)):
            bin_edges = np.linspace(gmin, gmax, max(2, int(eff_bins)) + 1)
        else:
            bin_edges = np.asarray(eff_bins, dtype=np.float64)
        hists: list[np.ndarray] = []
        for g in finite_groups:
            if g.size == 0:
                hists.append(np.zeros(max(1, bin_edges.size - 1), dtype=np.float64))
            else:
                cnt, _ = np.histogram(g, bins=bin_edges, density=True)
                hists.append(np.asarray(cnt, dtype=np.float64))
        max_d = max((float(np.max(h)) for h in hists if h.size > 0), default=0.0)
        if max_d <= 0.0:
            max_d = 1.0

        for i in draw_order:
            base = pos_list[i]
            h_scale = heights[i] / max_d
            vals_i = hists[i] * h_scale
            line_col = (
                line_col_override
                if line_col_override is not None
                else (eff_ec if eff_ec not in (None, "none") else palette[i])
            )
            if eff_histtype == "bar":
                bar_handles: list[Any] = []
                for b_idx in range(vals_i.size):
                    e0 = float(bin_edges[b_idx])
                    e1 = float(bin_edges[b_idx + 1])
                    hv = float(vals_i[b_idx])
                    if horizontal:
                        bar_handles.append(
                            ax.add_rect(
                                (base, e0),
                                hv,
                                e1 - e0,
                                facecolor=palette[i] if fill else "none",
                                edgecolor=line_col,
                                edgewidth=line_lw,
                                alpha=float(alpha),
                            )
                        )
                    else:
                        bar_handles.append(
                            ax.add_rect(
                                (e0, base),
                                e1 - e0,
                                hv,
                                facecolor=palette[i] if fill else "none",
                                edgecolor=line_col,
                                edgewidth=line_lw,
                                alpha=float(alpha),
                            )
                        )
                artists[i] = bar_handles
            else:
                n_b = vals_i.size
                sx = np.empty(2 * n_b + 2, dtype=np.float64)
                sy = np.empty(2 * n_b + 2, dtype=np.float64)
                sx[0] = float(bin_edges[0])
                sy[0] = 0.0
                sx[1:-1:2] = bin_edges[:-1]
                sx[2:-1:2] = bin_edges[1:]
                sy[1:-1:2] = vals_i
                sy[2:-1:2] = vals_i
                sx[-1] = float(bin_edges[-1])
                sy[-1] = 0.0

                if horizontal:
                    if fill and eff_histtype != "step":
                        poly = np.column_stack([base + sy, sx])
                        ax.add_polygon(
                            poly,
                            facecolor=palette[i],
                            edgecolor="none",
                            edgewidth=0.0,
                            alpha=float(alpha),
                        )
                    res = ax.plot(
                        base + sy,
                        sx,
                        color=line_col,
                        linewidth=line_lw,
                        linestyle=line_ls,
                        **kde_opts,
                    )
                else:
                    if fill and eff_histtype != "step":
                        poly = np.column_stack([sx, base + sy])
                        ax.add_polygon(
                            poly,
                            facecolor=palette[i],
                            edgecolor="none",
                            edgewidth=0.0,
                            alpha=float(alpha),
                        )
                    res = ax.plot(
                        sx,
                        base + sy,
                        color=line_col,
                        linewidth=line_lw,
                        linestyle=line_ls,
                        **kde_opts,
                    )
                artists[i] = res
    else:
        grid = np.linspace(gmin - pad, gmax + pad, eff_points)
        densities: list[np.ndarray] = []
        for idx, g in enumerate(finite_groups):
            w_i = None
            if kde_weights is not None:
                w_arr = np.asarray(kde_weights)
                if w_arr.ndim == 2:
                    w_i = w_arr[:, idx] if w_arr.shape[1] == n_groups else w_arr[idx]
                elif (
                    is_sequence_of_sequences(kde_weights)
                    and len(kde_weights) == n_groups
                ):
                    w_i = np.asarray(kde_weights[idx], dtype=np.float64)
                else:
                    w_i = w_arr
            densities.append(_gaussian_kde(g, grid, bandwidth=eff_bw, weights=w_i))
        max_d = max((float(np.max(d)) for d in densities if d.size > 0), default=0.0)
        if max_d <= 0.0:
            max_d = 1.0

        for i in draw_order:
            base = pos_list[i]
            peak = (densities[i] / max_d) * heights[i]
            line_col = (
                line_col_override
                if line_col_override is not None
                else (eff_ec if eff_ec not in (None, "none") else palette[i])
            )
            if horizontal:
                if fill:
                    poly = np.vstack(
                        [
                            np.column_stack([np.full(grid.size, base), grid]),
                            np.column_stack([base + peak[::-1], grid[::-1]]),
                        ]
                    )
                    ax.add_polygon(
                        poly,
                        facecolor=palette[i],
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=float(alpha),
                    )
                res = ax.plot(
                    base + peak,
                    grid,
                    color=line_col,
                    linewidth=line_lw,
                    linestyle=line_ls,
                    **kde_opts,
                )
            else:
                if fill:
                    poly = np.vstack(
                        [
                            np.column_stack([grid, np.full(grid.size, base)]),
                            np.column_stack([grid[::-1], base + peak[::-1]]),
                        ]
                    )
                    ax.add_polygon(
                        poly,
                        facecolor=palette[i],
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=float(alpha),
                    )
                res = ax.plot(
                    grid,
                    base + peak,
                    color=line_col,
                    linewidth=line_lw,
                    linestyle=line_ls,
                    **kde_opts,
                )
            artists[i] = res

    if lbl_list is not None:
        if horizontal:
            ax.format(xticks=pos_list, xticklabels=lbl_list)
        else:
            ax.format(yticks=pos_list, yticklabels=lbl_list)

    if mappable is not None and colorbar:
        cb_kw = _build_colorbar_kw(colorbar_kw, levels=mappable.levels, norm=ax_norm)
        ax.colorbar(mappable, **cb_kw)

    return artists


def ridgelineh(
    ax: Any,
    dataset: Any,
    labels: Sequence[str] | None = None,
    overlap: float = 0.65,
    colors: Any = None,
    alpha: float = 0.78,
    edgecolor: Any = "#22252A",
    linewidth: float = 0.9,
    bw: float | None = None,
    **kwargs: Any,
) -> list[Any]:
    r"""Plot horizontal stacked KDE or histogram ridges (``ridgeline(..., horizontal=True)``).

    Convenience wrapper around :func:`ridgeline` that places ridge baselines
    along the horizontal axis and draws density curves vertically along y.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to render the horizontal ridgeline plot.
    dataset : sequence of 1D arrays, 2D array, mapping, or DataFrame
        Group distributions to plot (list of 1D arrays, 2D array, dict, or
        DataFrame).
    labels : sequence of str or None, optional
        Category labels for each ridge.
    overlap : float, default 0.65
        Fractional overlap in ``[0, 0.95]`` between consecutive ridges.
    colors : str, sequence of str, or Cycle, optional
        Fill color or per-ridge color palette (overridden when ``cmap`` is set).
    alpha : float, default 0.78
        Fill opacity in ``[0, 1]``.
    edgecolor : str or sequence of str, default '#22252A'
        Outline stroke color or per-ridge color sequence along each ridge.
    linewidth : float, default 0.9
        Outline stroke width in points.
    bw : float or None, optional
        Explicit Gaussian KDE bandwidth in data units.
    **kwargs : Any
        Additional keyword arguments forwarded to :func:`ridgeline` (such as
        ``cmap``, ``hist``, ``bins``, ``positions``, ``height``, ``colorbar``).

    Returns
    -------
    list of Any
        List of rendered ridge artist handles.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(27)
    >>> depth_bins = {f"{d} m": rng.normal(18.0 - 0.12 * d, 1.6, size=140) for d in [10, 30, 60, 100]}
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
    >>> plt.extra_plots.ridgelineh(ax, depth_bins, overlap=0.45, cmap="viridis")
    >>> ax.format(ylabel="Water temperature ($T$, C)", title="Thermocline Profiles")
    >>> fig.save("ridgelineh_thermocline.svg")
    """
    return ridgeline(
        ax,
        dataset,
        labels=labels,
        overlap=overlap,
        colors=colors,
        alpha=alpha,
        edgecolor=edgecolor,
        linewidth=linewidth,
        horizontal=True,
        bw=bw,
        **kwargs,
    )


def bxp(
    ax: Any,
    bxpstats: Sequence[Mapping[str, Any]],
    positions: Sequence[float] | None = None,
    vert: bool = True,
    widths: float | Sequence[float] = 0.5,
    color: Any = None,
    showfliers: bool = True,
) -> Any:
    r"""Render box-and-whisker plots directly from pre-computed summary statistics dicts.

    Matches Matplotlib's ``Axes.bxp`` interface by accepting dictionaries with
    pre-computed quartiles, whiskers, medians, and optional flier points rather
    than raw sample arrays.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the boxplots.
    bxpstats : sequence of mapping of str to Any
        Sequence of summary-statistic dicts, each requiring keys ``'med'``,
        ``'q1'``, ``'q3'``, ``'whislo'``, and ``'whishi'``, and optionally
        accepting ``'fliers'`` (1D array of outliers) and ``'label'`` (str).
    positions : sequence of float or None, optional
        Category-axis center coordinates for each box; defaults to
        ``1, 2, ..., len(bxpstats)``.
    vert : bool, default True
        If ``True``, draw vertical boxes; if ``False``, draw horizontal boxes.
    widths : float or sequence of float, default 0.5
        Width of each box in category-axis units.
    color : str, sequence of str, or Cycle, optional
        Fill color or per-box color sequence; defaults to the active cycle.
    showfliers : bool, default True
        Whether to scatter outlier points from each dict's ``'fliers'`` entry.

    Returns
    -------
    Axes
        The target axes containing the rendered boxplots.

    Examples
    --------
    >>> import plotato as plt
    >>> stats = [
    ...     {"label": "Lab A", "whislo": 4.1, "q1": 5.2, "med": 6.0, "q3": 6.8, "whishi": 7.9, "fliers": [8.7]},
    ...     {"label": "Lab B", "whislo": 4.8, "q1": 5.9, "med": 6.7, "q3": 7.4, "whishi": 8.5, "fliers": [3.9]},
    ...     {"label": "Lab C", "whislo": 4.5, "q1": 5.5, "med": 6.2, "q3": 7.1, "whishi": 8.2, "fliers": []},
    ... ]
    >>> fig, ax = plt.subplots(refwidth=4.0, refheight=2.8)
    >>> plt.extra_plots.bxp(ax, stats, widths=0.55, showfliers=True)
    >>> ax.format(ylabel="Measured concentration ($c$, mg/L)", title="Inter-Lab Assay Summary")
    >>> fig.save("bxp_interlab_summary.svg")
    """
    stats = list(bxpstats)
    n = len(stats)
    if n == 0:
        return ax

    pos_list = (
        [float(p) for p in positions]
        if positions is not None
        else [float(i + 1) for i in range(n)]
    )
    if len(pos_list) != n:
        raise ValueError(f"positions length ({len(pos_list)}) != bxpstats length ({n})")

    if isinstance(widths, (int, float, np.number)):
        w_list = [float(widths)] * n
    else:
        seq = list(widths)
        w_list = [float(seq[i % len(seq)]) for i in range(n)]

    col_list = _pick_colors(n, colors=color)
    tick_labels: list[str] = []
    has_labels = False

    for i, st in enumerate(stats):
        pos = pos_list[i]
        w = max(1e-6, w_list[i])
        col = col_list[i]
        med = float(st["med"])
        q1 = float(st["q1"])
        q3 = float(st["q3"])
        wlo = float(st.get("whislo", q1))
        whi = float(st.get("whishi", q3))
        cap_half = 0.25 * w
        box_span = max(1e-9, abs(q3 - q1))
        box_lo = min(q1, q3)
        med_col = contrasting_text_color(col)

        med_thick = max(1e-6, 0.012 * box_span)
        if vert:
            ax.plot([pos, pos], [wlo, q1], color="#22252A", linewidth=0.9)
            ax.plot([pos, pos], [q3, whi], color="#22252A", linewidth=0.9)
            ax.plot(
                [pos - cap_half, pos + cap_half],
                [wlo, wlo],
                color="#22252A",
                linewidth=0.9,
            )
            ax.plot(
                [pos - cap_half, pos + cap_half],
                [whi, whi],
                color="#22252A",
                linewidth=0.9,
            )
            ax.add_rect(
                pos - 0.5 * w,
                box_lo,
                w,
                box_span,
                facecolor=col,
                edgecolor="#22252A",
                edgewidth=0.8,
                alpha=0.92,
            )
            ax.add_rect(
                pos - 0.5 * w,
                med - 0.5 * med_thick,
                w,
                med_thick,
                facecolor="#22252A",
                edgecolor="#22252A",
                edgewidth=0.0,
                alpha=1.0,
            )
            if showfliers and "fliers" in st and st["fliers"] is not None:
                fl = np.asarray(st["fliers"], dtype=np.float64).ravel()
                fl = fl[np.isfinite(fl)]
                if fl.size > 0:
                    ax.scatter(
                        np.full(fl.size, pos),
                        fl,
                        s=16.0,
                        color=col,
                        edgecolor="#22252A",
                        edgewidth=0.6,
                        alpha=0.85,
                    )
        else:
            ax.plot([wlo, q1], [pos, pos], color="#22252A", linewidth=0.9)
            ax.plot([q3, whi], [pos, pos], color="#22252A", linewidth=0.9)
            ax.plot(
                [wlo, wlo],
                [pos - cap_half, pos + cap_half],
                color="#22252A",
                linewidth=0.9,
            )
            ax.plot(
                [whi, whi],
                [pos - cap_half, pos + cap_half],
                color="#22252A",
                linewidth=0.9,
            )
            ax.add_rect(
                box_lo,
                pos - 0.5 * w,
                box_span,
                w,
                facecolor=col,
                edgecolor="#22252A",
                edgewidth=0.8,
                alpha=0.92,
            )
            ax.add_rect(
                med - 0.5 * med_thick,
                pos - 0.5 * w,
                med_thick,
                w,
                facecolor="#22252A",
                edgecolor="#22252A",
                edgewidth=0.0,
                alpha=1.0,
            )
            if showfliers and "fliers" in st and st["fliers"] is not None:
                fl = np.asarray(st["fliers"], dtype=np.float64).ravel()
                fl = fl[np.isfinite(fl)]
                if fl.size > 0:
                    ax.scatter(
                        fl,
                        np.full(fl.size, pos),
                        s=16.0,
                        color=col,
                        edgecolor="#22252A",
                        edgewidth=0.6,
                        alpha=0.85,
                    )

        if "label" in st and st["label"] is not None:
            has_labels = True
            tick_labels.append(str(st["label"]))
        else:
            tick_labels.append(str(i + 1))

    if has_labels:
        if vert:
            ax.format(xticks=pos_list, xticklabels=tick_labels)
        else:
            ax.format(yticks=pos_list, yticklabels=tick_labels)
    return ax


def spy(
    ax: Any,
    Z: Any,
    precision: float = 0.0,
    markersize: float = 4.0,
    color: str = "#22252A",
    aspect: str | float = "equal",
) -> Any:
    r"""Plot the sparsity pattern of a 2D dense array or SciPy-like sparse matrix.

    Marks every matrix entry whose absolute magnitude strictly exceeds
    ``precision`` using matrix indexing (row ``0`` at top, column ``0`` at left)
    for inspecting banded, block-diagonal, and finite-element matrices.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the sparsity pattern.
    Z : 2D array-like or SciPy-like sparse matrix
        Matrix to inspect. Supports dense 2D NumPy arrays as well as sparse
        objects exposing ``.tocoo()`` or ``.toarray()``.
    precision : float, default 0.0
        Threshold magnitude: entries with ``abs(val) > precision`` are plotted
        as non-zeros.
    markersize : float, default 4.0
        Marker diameter in points for each non-zero entry.
    color : str, default '#22252A'
        Marker color string for non-zero entries.
    aspect : str or float, default 'equal'
        Axes aspect ratio passed to ``ax.format(aspect=...)``.

    Returns
    -------
    Axes
        The target axes containing the rendered sparsity pattern.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> n = 24
    >>> A = np.diag(np.full(n, 4.0)) + np.diag(np.full(n - 1, -1.0), 1) + np.diag(np.full(n - 1, -1.0), -1)
    >>> A += np.diag(np.full(n - 6, -0.5), 6) + np.diag(np.full(n - 6, -0.5), -6)
    >>> fig, ax = plt.subplots(refwidth=3.4, refheight=3.4)
    >>> plt.extra_plots.spy(ax, A, markersize=5.0, color="#1e3a8a")
    >>> ax.format(xlabel="Column ($j$)", ylabel="Row ($i$)", title="2D Laplacian Stencil")
    >>> fig.save("spy_laplacian_sparsity.svg")
    """
    prec = float(precision)
    if hasattr(Z, "tocoo"):
        coo = Z.tocoo()
        nrows, ncols = int(coo.shape[0]), int(coo.shape[1])
        mask = np.abs(np.asarray(coo.data, dtype=np.float64)) > prec
        rows = np.asarray(coo.row, dtype=np.float64)[mask]
        cols = np.asarray(coo.col, dtype=np.float64)[mask]
    else:
        arr = np.asarray(Z, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"spy() expects a 2D matrix, got {arr.ndim}D")
        nrows, ncols = arr.shape
        nz_r, nz_c = np.nonzero(np.abs(arr) > prec)
        rows = nz_r.astype(np.float64)
        cols = nz_c.astype(np.float64)

    if rows.size > 0:
        ax.scatter(
            cols,
            rows,
            s=float(markersize) ** 2,
            marker="s",
            color=color,
            edgewidth=0.0,
        )
    ax.format(
        xlim=(-0.5, max(0.5, ncols - 0.5)),
        ylim=(-0.5, max(0.5, nrows - 0.5)),
        yreverse=True,
        aspect=aspect,
        grid=False,
    )
    return ax


def matshow(
    ax: Any,
    Z: Any,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    aspect: str | float = "equal",
    colorbar: bool = False,
    **kwargs: Any,
) -> Mappable:
    r"""Display a 2D numeric matrix as a raster image with top-left origin.

    Renders ``Z`` via ``ax.imshow(..., origin='upper')`` so row ``0`` appears
    at the top edge and columns increase left-to-right, matching linear algebra
    and matrix-display conventions.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to display the matrix.
    Z : 2D array-like
        Numeric matrix of shape ``(nrows, ncols)`` to color-map.
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance.
    vmin : float or None, optional
        Lower bound of the color scale.
    vmax : float or None, optional
        Upper bound of the color scale.
    aspect : str or float, default 'equal'
        Axes aspect ratio (``'equal'`` renders square matrix cells).
    colorbar : bool, default False
        If ``True``, attach a colorbar next to the matrix image.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.imshow()`` (such as
        ``alpha``, ``norm``, ``interpolation``, or ``colorbar_kw``).

    Returns
    -------
    Mappable
        Color-mapping handle returned by ``ax.imshow()``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> idx = np.arange(16, dtype=float)
    >>> cov = np.exp(-0.22 * np.abs(idx[:, None] - idx[None, :]))
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
    >>> plt.extra_plots.matshow(ax, cov, cmap="viridis", colorbar=True)
    >>> ax.format(xlabel="Index ($j$)", ylabel="Index ($i$)", title="Exponential Covariance Matrix")
    >>> fig.save("matshow_covariance.svg")
    """
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"matshow() expects a 2D matrix, got {arr.ndim}D")
    nrows, ncols = arr.shape
    kwargs.pop("origin", None)
    kwargs.pop("extent", None)
    mappable = ax.imshow(
        arr,
        cmap=resolve_cmap_name(cmap),
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=[-0.5, ncols - 0.5, -0.5, nrows - 0.5],
        **kwargs,
    )
    ax.format(yreverse=True, aspect=aspect, grid=False)
    if colorbar:
        ax.colorbar(mappable)
    return mappable
