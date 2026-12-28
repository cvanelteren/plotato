"""Ridgeline density plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    DataContainer,
    GuidePlacement,
    NormLike,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import _gaussian_kde, _normalize_groups, _pick_colors
from .axes import Mappable
from .data import is_sequence_of_sequences


def ridgeline(
    ax: Axes,
    dataset: ArrayLike | DataContainer,
    labels: Sequence[str] | None = None,
    overlap: float = 0.65,
    colors: ColorLike | ColorSequence | None = None,
    alpha: float = 0.78,
    edgecolor: ColorLike | ColorSequence = "#22252A",
    linewidth: float = 0.9,
    horizontal: bool = False,
    bw: float | None = None,
    *,
    cmap: ColormapLike | None = None,
    facecolor: ColorLike | ColorSequence | None = None,
    fc: ColorLike | ColorSequence | None = None,
    ec: ColorLike | ColorSequence | None = None,
    lw: float | None = None,
    color: ColorLike | ColorSequence | None = None,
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
    norm: NormLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: GuidePlacement | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> list[object]:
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
    ax_norm = None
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

    artists: list[object] = [None] * n_groups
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
                bar_handles = []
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
                                edgecolor=str(line_col)
                                if line_col is not None
                                else None,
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
                                edgecolor=str(line_col)
                                if line_col is not None
                                else None,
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
    ax: Axes,
    dataset: ArrayLike | DataContainer,
    labels: Sequence[str] | None = None,
    overlap: float = 0.65,
    colors: ColorLike | ColorSequence | None = None,
    alpha: float = 0.78,
    edgecolor: ColorLike | ColorSequence = "#22252A",
    linewidth: float = 0.9,
    bw: float | None = None,
    **kwargs: Any,
) -> list[object]:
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
