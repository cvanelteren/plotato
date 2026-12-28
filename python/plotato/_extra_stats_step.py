"""Step, horizontal fill_between, and horizontal line plotting helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING
from ._typing import NumericScalar
from ._typing import ArrayLike, ColorLike, ColorSequence

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import _is_color_sequence, _pick_colors, _step_vertices
from .colors import Cycle
from .data import finite_runs as _finite_runs
from .data import split_negpos_runs as _split_negpos_runs
from .rc import rc

# ---------------------------------------------------------------------------
# 1. 1D/2D Axis-Swapped & Statistical Variants
# ---------------------------------------------------------------------------


def step(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike | None = None,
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
    ax: Axes,
    y: ArrayLike,
    x: ArrayLike | None = None,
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
    ax: Axes,
    y: ArrayLike,
    x1: NumericScalar | ArrayLike,
    x2: NumericScalar | ArrayLike = 0.0,
    where: ArrayLike | None = None,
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
    ax: Axes,
    y: ArrayLike,
    xmin: NumericScalar | ArrayLike,
    xmax: NumericScalar | ArrayLike,
    colors: ColorLike | ColorSequence | None = None,
    color: ColorLike | ColorSequence | None = None,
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
