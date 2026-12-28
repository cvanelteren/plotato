"""Vertical and horizontal area plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import NumericScalar
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    CycleLike,
    GuidePlacement,
    LabelLike,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._plot_types_heatmap import (
    _apply_area_df_ticks,
    _apply_area_guides,
    _is_multi_area_data,
    _unpack_area_series,
)
from ._plot_types_raincloud import _pick_colors
from .colors import Cycle
from .data import finite_runs, split_negpos_runs
from .rc import rc


def area(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    y2: NumericScalar | ArrayLike = 0.0,
    *,
    color: ColorLike | ColorSequence | None = None,
    colors: ColorLike | ColorSequence | None = None,
    alpha: float = 0.35,
    edgecolor: str | None = None,
    edgewidth: float | None = None,
    line: bool = True,
    linewidth: float | None = None,
    lw: float | None = None,
    label: LabelLike | None = None,
    labels: Sequence[str] | None = None,
    hatch: str | None = None,
    stacked: bool = False,
    stack: bool | None = None,
    where: ArrayLike | None = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    cycle: CycleLike | None = None,
    cycle_kw: Mapping[str, object] | None = None,
    zorder: int | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: Mapping[str, object] | None = None,
    colorbar: GuidePlacement | None = None,
    colorbar_kw: Mapping[str, object] | None = None,
) -> Any:
    r"""Fill vertical area between ``(x, y)`` and baseline ``(x, y2)`` with optional stacking or sign splitting.

    Supports single 1D series, multi-series 2D arrays/DataFrames/dicts,
    cumulative stacking across series or successive calls, boolean ``where``
    masks, and two-color positive/negative crossover splitting.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the filled area.
    x : array-like
        1D array or sequence of x-coordinates of length ``N`` along the
        horizontal axis (broadcast with ``y`` and ``y2``).
    y : array-like, 2D array, mapping, or DataFrame
        Upper curve values. Accepts a 1D array of length ``N``, a 2D array of
        shape ``(n_series, N)`` or ``(N, n_series)``, a mapping of
        ``{label: values}``, or a DataFrame whose columns define series.
    y2 : float or array-like, default 0.0
        Baseline scalar or 1D array broadcastable to ``x`` forming the lower
        boundary of the filled region.
    color : str, tuple, or sequence, optional
        Single fill color or color sequence for single or multi-series input.
    colors : sequence of str or Cycle, optional
        Explicit per-series color palette taking precedence over ``color``.
    alpha : float, default 0.35
        Opacity of the filled polygon region(s) in ``[0, 1]``.
    edgecolor : str or None, optional
        Outline stroke color for polygon borders and the optional top line.
    edgewidth : float or None, optional
        Outline stroke width in points for polygon borders.
    line : bool, default True
        Whether to draw a crisp polyline along the upper boundary ``(x, y)``.
    linewidth : float or None, optional
        Width in points of the upper boundary polyline (defaults to ``lw`` or
        ``1.4``).
    lw : float or None, optional
        Alias for ``linewidth`` in points.
    label : str or sequence of str, optional
        Legend label for a single series or per-series labels for multi-series
        data.
    labels : sequence of str or None, optional
        Explicit per-series legend labels overriding ``label``.
    hatch : str or None, optional
        Hatching pattern string applied to the filled polygon(s) (e.g.
        ``'///'``, ``'xx'``).
    stacked : bool, default False
        If ``True``, stack multi-series layers cumulatively (or stack
        successive single-series calls sharing the same ``x`` grid).
    stack : bool or None, optional
        Alias overriding ``stacked`` when provided.
    where : array-like of bool or None, optional
        Boolean mask broadcastable to ``x`` selecting finite runs to fill.
    negpos : bool, default False
        If ``True``, split regions where ``y >= y2`` and ``y < y2`` at exact
        linear crossings and fill them with ``poscolor`` and ``negcolor``.
    negcolor : str or None, optional
        Fill color used where ``y < y2`` when ``negpos=True`` (defaults to
        ``'#1f77b4'``).
    poscolor : str or None, optional
        Fill color used where ``y >= y2`` when ``negpos=True`` (defaults to
        ``'#d62728'``).
    cycle : str, sequence, or Cycle, optional
        Color cycle specification used when ``colors`` is not provided.
    cycle_kw : mapping of str to Any, optional
        Reserved keyword options for cycle customization.
    zorder : int or None, optional
        Drawing order determining layering relative to other artists.
    legend : bool, str, or None, optional
        If truthy (or a location string like ``'ur'``), automatically add a
        legend to ``ax``.
    legend_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.legend()``.
    colorbar : bool, str, or None, optional
        Optional colorbar directive forwarded to the axes guide helper.
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()`` when ``colorbar`` is
        requested.

    Returns
    -------
    Axes or list of LegendEntry
        Returns ``ax`` for single-series calls, or a list of
        :class:`~plotato.legends.LegendEntry` handles for multi-series inputs.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> year = np.linspace(1980.0, 2024.0, 120)
    >>> anomaly = 0.35 * np.sin(0.35 * (year - 1980.0)) + 0.018 * (year - 2000.0)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.plot_types.area(
    ...     ax, year, anomaly, y2=0.0, negpos=True,
    ...     poscolor="#d9483b", negcolor="#2b6cb0", alpha=0.45,
    ... )
    >>> ax.format(xlabel="Year ($t$)", ylabel="Temp. anomaly ($\\Delta T$, K)")
    >>> fig.save("area_temp_anomaly.svg")
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    if x_arr.size == 0:
        return ax

    eff_lw = (
        float(linewidth)
        if linewidth is not None
        else (float(lw) if lw is not None else 1.4)
    )
    eff_stacked = bool(stack) if stack is not None else bool(stacked)
    eff_label = labels if labels is not None else label
    is_multi = _is_multi_area_data(y)
    _apply_area_df_ticks(ax, y, x_arr.size, horizontal=False)

    created_handles: list[object] = []

    def _draw_single_area(
        xa: np.ndarray,
        ya: np.ndarray,
        y2a: Any,
        col: str | None,
        lbl: str | None,
    ) -> None:
        from .legends import LegendEntry

        if where is None and not negpos:
            ax.fill_between(
                xa,
                ya,
                y2a,
                color=col,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl,
                hatch=hatch,
                zorder=zorder,
            )
            if line:
                ax.plot(
                    xa,
                    ya,
                    color=edgecolor if edgecolor is not None else col,
                    linewidth=eff_lw,
                    zorder=zorder,
                )
            created_handles.append(
                LegendEntry(
                    label=lbl or "",
                    color=col or "#1f77b4",
                    kind="patch",
                    alpha=float(alpha),
                    edgecolor=edgecolor,
                    hatch=hatch,
                )
            )
            return

        xb, y1b, y2b = np.broadcast_arrays(xa, ya, np.asarray(y2a, dtype=np.float64))
        xf, y1f, y2f = xb.ravel(), y1b.ravel(), y2b.ravel()
        valid = np.isfinite(xf) & np.isfinite(y1f) & np.isfinite(y2f)
        if where is not None:
            valid = (
                valid & np.broadcast_to(np.asarray(where, dtype=bool), xb.shape).ravel()
            )

        labeled = False
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"

        def _emit(
            xr: np.ndarray, y1r: np.ndarray, y2r: np.ndarray, c_fill: str | None
        ) -> None:
            nonlocal labeled
            ax.fill_between(
                xr,
                y1r,
                y2r,
                color=c_fill,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl if not labeled else None,
                hatch=hatch,
                zorder=zorder,
            )
            if line:
                ax.plot(
                    xr,
                    y1r,
                    color=edgecolor if edgecolor is not None else c_fill,
                    linewidth=eff_lw,
                    zorder=zorder,
                )
            labeled = True

        for s_idx, e_idx in finite_runs(valid):
            if e_idx - s_idx < 2:
                continue
            if negpos:
                pos_segs, neg_segs = split_negpos_runs(
                    xf[s_idx:e_idx], y1f[s_idx:e_idx], y2f[s_idx:e_idx]
                )
                for xr, y1r, y2r in pos_segs:
                    _emit(xr, y1r, y2r, pos_c)
                for xr, y1r, y2r in neg_segs:
                    _emit(xr, y1r, y2r, neg_c)
            else:
                _emit(xf[s_idx:e_idx], y1f[s_idx:e_idx], y2f[s_idx:e_idx], col)

        created_handles.append(
            LegendEntry(
                label=lbl or "",
                color=col or pos_c,
                kind="patch",
                alpha=float(alpha),
                edgecolor=edgecolor,
                hatch=hatch,
            )
        )

    eff_colors = colors if colors is not None else (color if cycle is None else cycle)
    if eff_stacked:
        ys_list, s_labels = _unpack_area_series(x_arr.size, y, eff_label)
        palette = _pick_colors(len(ys_list), colors=eff_colors)
        if not is_multi and len(ys_list) == 1:
            prev = getattr(ax, "_plotato_area_stack", None)
            if (
                prev is not None
                and prev[0].shape == x_arr.shape
                and np.allclose(prev[0], x_arr, equal_nan=True)
            ):
                base = prev[1]
            else:
                base = np.broadcast_to(
                    np.asarray(y2, dtype=np.float64), x_arr.shape
                ).astype(np.float64, copy=True)
            top = base + ys_list[0]
            _draw_single_area(
                x_arr, top, base, color if isinstance(color, str) else None, s_labels[0]
            )
            ax._plotato_area_stack = (x_arr.copy(), top)
            _apply_area_guides(
                ax,
                legend=legend,
                legend_kw=legend_kw,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return ax

        cum = np.broadcast_to(np.asarray(y2, dtype=np.float64), x_arr.shape).astype(
            np.float64, copy=True
        )
        for idx, (layer, lbl) in enumerate(zip(ys_list, s_labels)):
            next_cum = cum + layer
            _draw_single_area(x_arr, next_cum, cum, palette[idx], lbl)
            cum = next_cum
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    if is_multi:
        ys_list, s_labels = _unpack_area_series(x_arr.size, y, eff_label)
        palette = _pick_colors(len(ys_list), colors=eff_colors)
        for idx, (layer, lbl) in enumerate(zip(ys_list, s_labels)):
            _draw_single_area(x_arr, layer, y2, palette[idx], lbl)
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    _draw_single_area(
        x_arr,
        np.asarray(y, dtype=np.float64).ravel(),
        y2,
        color if isinstance(color, str) or color is None else str(color),
        str(eff_label) if eff_label is not None else None,
    )
    _apply_area_guides(
        ax,
        legend=legend,
        legend_kw=legend_kw,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
    )
    return ax


def areax(
    ax: Axes,
    y: ArrayLike,
    x: ArrayLike,
    x2: NumericScalar | ArrayLike = 0.0,
    *,
    color: ColorLike | ColorSequence | None = None,
    colors: ColorLike | ColorSequence | None = None,
    alpha: float = 0.35,
    edgecolor: str | None = None,
    edgewidth: float | None = None,
    line: bool = True,
    linewidth: float | None = None,
    lw: float | None = None,
    label: LabelLike | None = None,
    labels: Sequence[str] | None = None,
    hatch: str | None = None,
    stacked: bool = False,
    stack: bool | None = None,
    where: ArrayLike | None = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    cycle: CycleLike | None = None,
    cycle_kw: Mapping[str, object] | None = None,
    zorder: int | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: Mapping[str, object] | None = None,
    colorbar: GuidePlacement | None = None,
    colorbar_kw: Mapping[str, object] | None = None,
) -> object:
    r"""Fill horizontal area between ``(x, y)`` and baseline ``(x2, y)`` along the y-axis.

    Horizontal counterpart to :func:`area`, filling between x-values and a
    reference baseline ``x2`` as a function of ``y`` with support for
    multi-series inputs, cumulative stacking, ``where`` masks, and ``negpos``
    crossover splitting.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the horizontal filled area.
    y : array-like
        1D array or sequence of y-coordinates of length ``N`` along the
        vertical axis (broadcast with ``x`` and ``x2``).
    x : array-like, 2D array, mapping, or DataFrame
        Primary horizontal curve values. Accepts a 1D array of length ``N``, a
        2D array of shape ``(n_series, N)`` or ``(N, n_series)``, a mapping of
        ``{label: values}``, or a DataFrame.
    x2 : float or array-like, default 0.0
        Horizontal reference baseline scalar or 1D array broadcastable to ``y``.
    color : str, tuple, or sequence, optional
        Single fill color or color sequence for single or multi-series input.
    colors : sequence of str or Cycle, optional
        Explicit per-series color palette taking precedence over ``color``.
    alpha : float, default 0.35
        Opacity of the filled polygon region(s) in ``[0, 1]``.
    edgecolor : str or None, optional
        Outline stroke color for polygon borders and the optional edge line.
    edgewidth : float or None, optional
        Outline stroke width in points for polygon borders.
    line : bool, default True
        Whether to draw a polyline along ``(x, y)``.
    linewidth : float or None, optional
        Stroke width in points for the boundary polyline (defaults to ``lw``
        or ``1.4``).
    lw : float or None, optional
        Alias for ``linewidth`` in points.
    label : str or sequence of str, optional
        Legend label for a single series or per-series labels for multi-series
        data.
    labels : sequence of str or None, optional
        Explicit per-series legend labels overriding ``label``.
    hatch : str or None, optional
        Hatching pattern string applied to the filled polygon(s).
    stacked : bool, default False
        If ``True``, stack multi-series layers horizontally (or stack
        successive single-series calls sharing the same ``y`` grid).
    stack : bool or None, optional
        Alias overriding ``stacked`` when provided.
    where : array-like of bool or None, optional
        Boolean mask broadcastable to ``y`` selecting finite runs to fill.
    negpos : bool, default False
        If ``True``, split regions where ``x >= x2`` and ``x < x2`` at exact
        crossings and color them with ``poscolor`` and ``negcolor``.
    negcolor : str or None, optional
        Fill color used where ``x < x2`` when ``negpos=True`` (defaults to
        ``'#1f77b4'``).
    poscolor : str or None, optional
        Fill color used where ``x >= x2`` when ``negpos=True`` (defaults to
        ``'#d62728'``).
    cycle : str, sequence, or Cycle, optional
        Color cycle specification used when ``colors`` is not provided.
    cycle_kw : mapping of str to Any, optional
        Reserved keyword options for cycle customization.
    zorder : int or None, optional
        Drawing order controlling artist layering.
    legend : bool, str, or None, optional
        If truthy (or a location string like ``'lr'``), add a legend to ``ax``.
    legend_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.legend()``.
    colorbar : bool, str, or None, optional
        Optional colorbar directive forwarded to the axes guide helper.
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    Axes or list of LegendEntry
        Returns ``ax`` for single-series calls, or a list of
        :class:`~plotato.legends.LegendEntry` handles for multi-series inputs.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> altitude_km = np.linspace(0.0, 25.0, 100)
    >>> zonal_wind = 32.0 * np.exp(-0.5 * ((altitude_km - 11.5) / 3.2) ** 2) - 6.0
    >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.8)
    >>> plt.plot_types.areax(
    ...     ax, altitude_km, zonal_wind, x2=0.0, negpos=True,
    ...     poscolor="#e07a5f", negcolor="#3d5a80", alpha=0.45,
    ... )
    >>> ax.format(xlabel="Zonal wind ($u$, m/s)", ylabel="Altitude ($z$, km)")
    >>> fig.save("areax_jet_profile.svg")
    """
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if y_arr.size == 0:
        return ax

    eff_lw = (
        float(linewidth)
        if linewidth is not None
        else (float(lw) if lw is not None else 1.4)
    )
    eff_stacked = bool(stack) if stack is not None else bool(stacked)
    eff_label = labels if labels is not None else label
    is_multi = _is_multi_area_data(x)
    _apply_area_df_ticks(ax, x, y_arr.size, horizontal=True)

    created_handles: list[object] = []

    def _draw_single_areax(
        ya: np.ndarray,
        xa: np.ndarray,
        x2a: object,
        col: str | None,
        lbl: str | None,
    ) -> None:
        from .legends import LegendEntry

        fill_col = col if col is not None else Cycle(rc["cycle"]).color_at(0)
        xb, x2b, yb = np.broadcast_arrays(xa, np.asarray(x2a, dtype=np.float64), ya)
        xf, x2f, yf = xb.ravel(), x2b.ravel(), yb.ravel()
        valid = np.isfinite(yf) & np.isfinite(xf) & np.isfinite(x2f)
        if where is not None:
            valid = (
                valid & np.broadcast_to(np.asarray(where, dtype=bool), yb.shape).ravel()
            )

        labeled = False
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"

        def _emit(
            yr: np.ndarray, x1r: np.ndarray, x2r: np.ndarray, c_fill: str
        ) -> None:
            nonlocal labeled
            poly = np.vstack(
                [
                    np.column_stack([x1r, yr]),
                    np.column_stack([x2r[::-1], yr[::-1]]),
                ]
            )
            ax.add_polygon(
                poly,
                facecolor=c_fill,
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                alpha=float(alpha),
                hatch=hatch,
            )
            if line:
                ax.plot(
                    x1r,
                    yr,
                    color=edgecolor if edgecolor is not None else c_fill,
                    linewidth=eff_lw,
                    label=lbl if not labeled else None,
                    zorder=zorder,
                )
                labeled = True
            elif lbl is not None and not labeled:
                ax.plot(
                    x1r[:1],
                    yr[:1],
                    color=c_fill,
                    linewidth=0.0,
                    alpha=0.0,
                    label=lbl,
                    zorder=zorder,
                )
                labeled = True

        for s_idx, e_idx in finite_runs(valid):
            if e_idx - s_idx < 2:
                continue
            if negpos:
                pos_segs, neg_segs = split_negpos_runs(
                    yf[s_idx:e_idx], xf[s_idx:e_idx], x2f[s_idx:e_idx]
                )
                for yr, x1r, x2r in pos_segs:
                    _emit(yr, x1r, x2r, pos_c)
                for yr, x1r, x2r in neg_segs:
                    _emit(yr, x1r, x2r, neg_c)
            else:
                _emit(yf[s_idx:e_idx], xf[s_idx:e_idx], x2f[s_idx:e_idx], fill_col)

        created_handles.append(
            LegendEntry(
                label=lbl or "",
                color=fill_col,
                kind="patch",
                alpha=float(alpha),
                edgecolor=edgecolor,
                hatch=hatch,
            )
        )

    eff_colors = colors if colors is not None else (color if cycle is None else cycle)
    if eff_stacked:
        xs_list, s_labels = _unpack_area_series(y_arr.size, x, eff_label)
        palette = _pick_colors(len(xs_list), colors=eff_colors)
        if not is_multi and len(xs_list) == 1:
            prev = getattr(ax, "_plotato_areax_stack", None)
            if (
                prev is not None
                and prev[0].shape == y_arr.shape
                and np.allclose(prev[0], y_arr, equal_nan=True)
            ):
                base = prev[1]
            else:
                base = np.broadcast_to(
                    np.asarray(x2, dtype=np.float64), y_arr.shape
                ).astype(np.float64, copy=True)
            top = base + xs_list[0]
            _draw_single_areax(
                y_arr, top, base, color if isinstance(color, str) else None, s_labels[0]
            )
            ax._plotato_areax_stack = (y_arr.copy(), top)
            _apply_area_guides(
                ax,
                legend=legend,
                legend_kw=legend_kw,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return ax

        cum = np.broadcast_to(np.asarray(x2, dtype=np.float64), y_arr.shape).astype(
            np.float64, copy=True
        )
        for idx, (layer, lbl) in enumerate(zip(xs_list, s_labels)):
            next_cum = cum + layer
            _draw_single_areax(y_arr, next_cum, cum, palette[idx], lbl)
            cum = next_cum
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    if is_multi:
        xs_list, s_labels = _unpack_area_series(y_arr.size, x, eff_label)
        palette = _pick_colors(len(xs_list), colors=eff_colors)
        for idx, (layer, lbl) in enumerate(zip(xs_list, s_labels)):
            _draw_single_areax(y_arr, layer, x2, palette[idx], lbl)
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    _draw_single_areax(
        y_arr,
        np.asarray(x, dtype=np.float64).ravel(),
        x2,
        color if isinstance(color, str) or color is None else str(color),
        str(eff_label) if eff_label is not None else None,
    )
    _apply_area_guides(
        ax,
        legend=legend,
        legend_kw=legend_kw,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
    )
    return ax
