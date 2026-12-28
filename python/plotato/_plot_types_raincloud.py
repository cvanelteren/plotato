"""Raincloud plot and KDE distribution helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    CycleLike,
    DataContainer,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from .colors import Colormap, Cycle
from .data import is_sequence_of_sequences
from .rc import rc


def _pick_colors(
    n: int,
    colors: ColorLike | ColorSequence | CycleLike | None = None,
    cmap: ColormapLike | None = None,
) -> list[str]:
    if n <= 0:
        return []
    if colors is not None:
        cyc = Cycle(colors)
        return [cyc.color_at(i) for i in range(n)]
    if cmap is not None:
        cm = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
        return cm.colors(n)
    cyc = Cycle(rc["cycle"])
    return [cyc.color_at(i) for i in range(n)]


def _gaussian_kde(
    values: np.ndarray,
    grid: np.ndarray,
    bandwidth: float | None = None,
) -> np.ndarray:
    """Pure-NumPy Gaussian KDE with Silverman bandwidth selection (chunked for large arrays)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return np.zeros_like(grid, dtype=np.float64)
    if n == 1:
        bw = float(bandwidth) if bandwidth is not None and bandwidth > 0 else 1.0
        z = (grid - arr[0]) / bw
        return np.exp(-0.5 * z * z) / (bw * np.sqrt(2.0 * np.pi))

    if bandwidth is not None and bandwidth > 0:
        bw = float(bandwidth)
    else:
        std = float(np.std(arr, ddof=1))
        q25, q75 = np.percentile(arr, [25.0, 75.0])
        iqr = float(q75 - q25) / 1.34
        scale = min(std, iqr) if iqr > 0.0 and std > 0.0 else max(std, iqr)
        if scale <= 1e-12:
            span = max(1e-3, float(np.ptp(arr)))
            scale = span * 0.25
        bw = max(1e-6, 0.9 * scale * (n**-0.2))

    density = np.zeros(grid.size, dtype=np.float64)
    norm_factor = 1.0 / (n * bw * np.sqrt(2.0 * np.pi))
    chunk_size = 4096
    for start in range(0, n, chunk_size):
        chunk = arr[start : start + chunk_size]
        diff = (grid[:, None] - chunk[None, :]) / bw
        density += np.sum(np.exp(-0.5 * diff * diff), axis=1)
    return density * norm_factor


def _normalize_group_arrays(data: ArrayLike | DataContainer) -> list[np.ndarray]:
    if isinstance(data, np.ndarray) and data.ndim == 2:
        return [np.asarray(data[:, i], dtype=np.float64) for i in range(data.shape[1])]
    if is_sequence_of_sequences(data):
        return [np.asarray(g, dtype=np.float64).ravel() for g in data]
    if isinstance(data, Mapping):
        return [np.asarray(v, dtype=np.float64).ravel() for v in data.values()]
    return [np.asarray(data, dtype=np.float64).ravel()]


def raincloud(
    ax: Axes,
    data: ArrayLike | DataContainer,
    positions: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    colors: ColorLike | ColorSequence | None = None,
    orientation: str = "v",
    jitter: float = 0.075,
    width: float = 0.36,
    alpha: float = 0.45,
    seed: int = 42,
    show_box: bool = True,
    show_points: bool = True,
    point_size: float = 11.0,
    edgecolor: str = "#22252A",
    gridsize: int = 96,
) -> object:
    r"""Draw a raincloud plot combining a half-KDE cloud, slim boxplot, and jittered raw points.

    Renders three complementary views of each group's distribution side by
    side: a translucent Gaussian kernel density estimate ("cloud"), a slim
    interquartile boxplot with whiskers and median bar, and jittered raw
    observations ("rain").

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the raincloud plot.
    data : array-like, sequence of array-like, or mapping of str to array-like
        Distribution samples to plot. Accepts a 1D array (single group), a 2D
        array or sequence of 1D arrays (one group per entry), or a mapping
        ``{group_name: values}`` whose keys supply default category labels.
    positions : sequence of float or None, optional
        Explicit coordinate centers for each group along the category axis.
        Defaults to ``0, 1, ..., n_groups - 1``.
    labels : sequence of str or None, optional
        Tick labels for each group along the category axis. Defaults to the
        mapping keys when ``data`` is a dict-like object.
    colors : str, sequence of str, or Cycle, optional
        Fill colors for the KDE clouds, boxes, and jittered points. Accepts a
        single color string, a sequence of per-group colors, or a Plotato
        color cycle; defaults to the active property cycle.
    orientation : {'v', 'h', 'vertical', 'horizontal'}, default 'v'
        Orientation of the distribution axis. Values starting with ``'h'``
        draw horizontal clouds along the x-axis; otherwise vertical along y.
    jitter : float, default 0.075
        Half-width of uniform random jitter applied to the raw observation
        points in category-axis units.
    width : float, default 0.36
        Nominal width scaling the KDE cloud height, boxplot thickness, and
        offset between cloud, box, and rain points.
    alpha : float, default 0.45
        Opacity of the translucent KDE cloud polygons in ``[0, 1]``.
    seed : int, default 42
        Random seed used by ``numpy.random.default_rng`` for reproducible
        point jitter.
    show_box : bool, default True
        Whether to draw the slim interquartile boxplot with whiskers and
        median bar next to each cloud.
    show_points : bool, default True
        Whether to overlay the jittered raw observations alongside each box.
    point_size : float, default 11.0
        Marker area in points squared for the jittered scatter points.
    edgecolor : str, default '#22252A'
        Stroke color used for KDE outlines, boxplot borders, whiskers, and
        median bars.
    gridsize : int, default 96
        Number of evaluation points used for each Gaussian KDE curve across
        the finite data support.

    Returns
    -------
    Axes
        The target axes containing the rendered raincloud layers.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> reaction_ms = {
    ...     "Baseline": rng.normal(310.0, 28.0, size=90),
    ...     "Caffeine": rng.normal(278.0, 22.0, size=90),
    ...     "Sleep Deprived": rng.gamma(6.0, 14.0, size=90) + 280.0,
    ... }
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
    >>> plt.plot_types.raincloud(ax, reaction_ms, orientation="v", seed=7)
    >>> ax.format(ylabel="Reaction time ($t_r$, ms)", title="Psychomotor Vigilance")
    >>> fig.save("raincloud_reaction_time.svg")
    """
    if labels is None and isinstance(data, Mapping):
        labels = [str(k) for k in data.keys()]
    groups = _normalize_group_arrays(data)
    n_groups = len(groups)
    pos_list = (
        [float(p) for p in positions]
        if positions is not None
        else [float(i) for i in range(n_groups)]
    )
    if len(pos_list) != n_groups:
        raise ValueError(
            f"positions length ({len(pos_list)}) != number of groups ({n_groups})"
        )
    palette = _pick_colors(n_groups, colors=colors)
    is_horiz = str(orientation).strip().lower().startswith("h")
    w = float(width)
    rng = np.random.default_rng(int(seed))

    # Global data span for crisp pixel-consistent median bar thickness
    all_finite = [g[np.isfinite(g)] for g in groups if np.any(np.isfinite(g))]
    if all_finite:
        g_min = min(float(np.min(g)) for g in all_finite)
        g_max = max(float(np.max(g)) for g in all_finite)
        global_span = max(1e-6, g_max - g_min)
    else:
        global_span = 1.0
    med_thick = 0.0045 * global_span

    for i, (vals_raw, pos, col) in enumerate(zip(groups, pos_list, palette)):
        vals = vals_raw[np.isfinite(vals_raw)]
        if vals.size == 0:
            continue
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        # Clip KDE cleanly to observed data support (matching UltraPlot raincloud)
        grid = np.linspace(vmin, vmax, int(gridsize))
        dens = _gaussian_kde(vals, grid)
        dmax = float(np.max(dens))
        scaled = (dens / dmax) * (0.88 * w) if dmax > 0.0 else np.zeros_like(dens)

        # Clean air gap between the slim boxplot and the translucent KDE cloud
        base = pos + 0.22 * w
        offsets = np.concatenate([[base], base + scaled, [base]])
        coords = np.concatenate([[grid[0]], grid, [grid[-1]]])
        poly = (
            np.column_stack([coords, offsets])
            if is_horiz
            else np.column_stack([offsets, coords])
        )
        ax.add_polygon(
            poly,
            facecolor=col,
            edgecolor=edgecolor,
            edgewidth=0.6,
            alpha=float(alpha),
        )

        if show_box:
            q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
            iqr = q3 - q1
            lo_candidates = vals[vals >= q1 - 1.5 * iqr]
            hi_candidates = vals[vals <= q3 + 1.5 * iqr]
            w_lo = float(np.min(lo_candidates)) if lo_candidates.size > 0 else vmin
            w_hi = float(np.max(hi_candidates)) if hi_candidates.size > 0 else vmax
            box_w = max(0.04, 0.26 * w)
            cap_half = 0.28 * box_w
            b0 = pos - 0.5 * box_w
            if is_horiz:
                ax.plot([w_lo, q1], [pos, pos], color=edgecolor, linewidth=0.9)
                ax.plot([q3, w_hi], [pos, pos], color=edgecolor, linewidth=0.9)
                ax.plot(
                    [w_lo, w_lo],
                    [pos - cap_half, pos + cap_half],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.plot(
                    [w_hi, w_hi],
                    [pos - cap_half, pos + cap_half],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.add_rect(
                    q1,
                    b0,
                    max(1e-9, q3 - q1),
                    box_w,
                    facecolor=col,
                    edgecolor=edgecolor,
                    edgewidth=0.85,
                    alpha=0.96,
                )
                # Draw median bar as a patch AFTER box so it renders crisply on top in all backends
                ax.add_rect(
                    med - 0.5 * med_thick,
                    b0,
                    med_thick,
                    box_w,
                    facecolor=edgecolor,
                    edgecolor=edgecolor,
                    edgewidth=0.0,
                    alpha=1.0,
                )
            else:
                ax.plot([pos, pos], [w_lo, q1], color=edgecolor, linewidth=0.9)
                ax.plot([pos, pos], [q3, w_hi], color=edgecolor, linewidth=0.9)
                ax.plot(
                    [pos - cap_half, pos + cap_half],
                    [w_lo, w_lo],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.plot(
                    [pos - cap_half, pos + cap_half],
                    [w_hi, w_hi],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.add_rect(
                    b0,
                    q1,
                    box_w,
                    max(1e-9, q3 - q1),
                    facecolor=col,
                    edgecolor=edgecolor,
                    edgewidth=0.85,
                    alpha=0.96,
                )
                ax.add_rect(
                    b0,
                    med - 0.5 * med_thick,
                    box_w,
                    med_thick,
                    facecolor=edgecolor,
                    edgecolor=edgecolor,
                    edgewidth=0.0,
                    alpha=1.0,
                )

        if show_points:
            center_pts = pos - 0.44 * w
            jit = rng.uniform(-float(jitter), float(jitter), size=vals.size)
            pts_off = center_pts + jit
            if is_horiz:
                ax.scatter(
                    vals,
                    pts_off,
                    s=float(point_size),
                    color=col,
                    alpha=0.58,
                    edgewidth=0.0,
                )
            else:
                ax.scatter(
                    pts_off,
                    vals,
                    s=float(point_size),
                    color=col,
                    alpha=0.58,
                    edgewidth=0.0,
                )

    if labels is not None:
        lbl_list = [str(lbl) for lbl in labels]
        if is_horiz:
            ax.format(yticks=pos_list, yticklabels=lbl_list)
        else:
            ax.format(xticks=pos_list, xticklabels=lbl_list)
    return ax
