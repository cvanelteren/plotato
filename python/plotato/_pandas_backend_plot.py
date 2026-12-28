"""Main plot and histogram entrypoints for the pandas backend."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ._pandas_backend_frame import (
    _VALID_KINDS,
    _apply_common_formatting,
    _extract_x_values,
    _is_dataframe,
    _plot_single_axes,
    _resolve_color_for_col,
    _resolve_layout,
    _select_df_columns,
)
from .data import _to_numpy_1d
from .figure import AxesGrid, subplots


def plot(
    data: Any,
    kind: str = "line",
    **kwargs: Any,
) -> Any:
    """Main entry point invoked by ``pandas.DataFrame.plot`` and ``pandas.Series.plot``.

    Configure with ``pandas.options.plotting.backend = "plotato"`` to route all
    standard pandas plotting calls through Plotato's native Rust renderer.

    Parameters
    ----------
    data : pandas.Series or pandas.DataFrame
        Input pandas Series or DataFrame providing index and numeric column values.
    kind : {'line', 'bar', 'barh', 'hist', 'box', 'kde', 'density', 'area', 'pie', 'scatter', 'hexbin'}, default 'line'
        Pandas plot kind to render.
    **kwargs : Any
        Standard pandas plotting options (``x``, ``y``, ``ax``, ``figsize``, ``title``,
        ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``legend``, ``grid``, ``color``,
        ``alpha``, ``stacked``, ``subplots``, ``layout``, ``sharex``, ``sharey``,
        ``logx``, ``logy``, ``loglog``, ``xticks``, ``yticks``, ``rot``, ``colormap``,
        ``bins``, ``gridsize``, ``s``, ``c``, ``label``).

    Returns
    -------
    Axes or AxesGrid
        Single :class:`Axes` (or :class:`AxesGrid` when ``subplots=True``).
    """
    kind_norm = str(kind).strip().lower()
    if kind_norm not in _VALID_KINDS:
        raise ValueError(
            f"{kind!r} is not a valid plot kind. Supported kinds: {sorted(_VALID_KINDS)}"
        )

    ax = kwargs.pop("ax", None)
    x = kwargs.pop("x", None)
    y = kwargs.pop("y", None)
    figsize = kwargs.pop("figsize", None)
    title = kwargs.pop("title", None)
    xlabel = kwargs.pop("xlabel", None)
    ylabel = kwargs.pop("ylabel", None)
    xlim = kwargs.pop("xlim", None)
    ylim = kwargs.pop("ylim", None)
    legend = kwargs.pop("legend", None)
    grid = kwargs.pop("grid", None)
    color = kwargs.pop("color", None)
    alpha = kwargs.pop("alpha", None)
    stacked_passed = "stacked" in kwargs
    stacked = bool(kwargs.pop("stacked", False))
    subplots_flag = bool(kwargs.pop("subplots", False))
    layout = kwargs.pop("layout", None)
    sharex = kwargs.pop("sharex", None)
    sharey = bool(kwargs.pop("sharey", False))
    logx = bool(kwargs.pop("logx", False))
    logy = bool(kwargs.pop("logy", False))
    loglog = bool(kwargs.pop("loglog", False))
    xticks = kwargs.pop("xticks", None)
    yticks = kwargs.pop("yticks", None)
    rot = kwargs.pop("rot", None)
    cmap = kwargs.pop("colormap", kwargs.pop("cmap", None))
    bins = kwargs.pop("bins", 10)
    gridsize = int(kwargs.pop("gridsize", 20))
    s = kwargs.pop("s", None)
    c = kwargs.pop("c", None)
    label_override = kwargs.pop("label", None)

    # Pandas defaults stacked=True for area plots unless explicitly set to False
    if kind_norm == "area" and not stacked_passed:
        stacked = True

    # Two-variable DataFrame-only kinds: scatter & hexbin
    if kind_norm in ("scatter", "hexbin"):
        if not _is_dataframe(data):
            raise ValueError(f"plot kind {kind_norm!r} can only be used for DataFrames")
        if x is None or y is None:
            raise ValueError(f"{kind_norm} requires both 'x' and 'y' column names")
        x_arr = _to_numpy_1d(data[x] if x in data.columns else data.iloc[:, int(x)])
        y_arr = _to_numpy_1d(data[y] if y in data.columns else data.iloc[:, int(y)])
        if ax is None:
            _, ax = subplots(figsize=figsize)
        eff_xlabel = xlabel if xlabel is not None else str(x)
        eff_ylabel = ylabel if ylabel is not None else str(y)
        if kind_norm == "scatter":
            skw: dict[str, Any] = {}
            if s is not None:
                if isinstance(s, str) and s in data.columns:
                    skw["s"] = _to_numpy_1d(data[s])
                else:
                    skw["s"] = s
            if c is not None:
                if isinstance(c, str) and c in data.columns:
                    skw["c"] = _to_numpy_1d(data[c])
                else:
                    skw["c"] = c
            if color is not None:
                skw["color"] = color
            if cmap is not None:
                skw["cmap"] = cmap
            if alpha is not None:
                skw["alpha"] = float(alpha)
            if label_override is not None:
                skw["label"] = label_override
            ax.scatter(x_arr, y_arr, **skw)
        else:
            hkw: dict[str, Any] = {"gridsize": gridsize}
            if cmap is not None:
                hkw["cmap"] = cmap
            if alpha is not None:
                hkw["alpha"] = float(alpha)
            if label_override is not None:
                hkw["label"] = label_override
            ax.hexbin(x_arr, y_arr, **hkw)
        _apply_common_formatting(
            ax,
            title=title,
            xlabel=eff_xlabel,
            ylabel=eff_ylabel,
            xlim=xlim,
            ylim=ylim,
            legend=legend,
            default_legend=False,
            grid=grid,
            logx=logx,
            logy=logy,
            loglog=loglog,
            xticks=xticks,
            yticks=yticks,
            rot=rot,
        )
        return ax

    # Build normalized (label, 1D array) list
    x_vals, auto_xlabel = _extract_x_values(data, x=x)
    series_items: list[tuple[str | None, np.ndarray]] = []
    if _is_dataframe(data):
        if kind_norm == "pie" and y is None and not subplots_flag:
            raise ValueError("pie requires either y column or 'subplots=True'")
        cols = _select_df_columns(data, x=x, y=y)
        for col_name in cols:
            lbl = (
                str(label_override)
                if (label_override is not None and len(cols) == 1)
                else str(col_name)
            )
            series_items.append((lbl, _to_numpy_1d(data[col_name])))
    else:
        raw_name = getattr(data, "name", None)
        lbl = (
            str(label_override)
            if label_override is not None
            else (str(raw_name) if raw_name is not None else None)
        )
        series_items.append((lbl, _to_numpy_1d(data)))

    if not series_items:
        raise ValueError("No numeric data to plot")

    # Multi-panel subplots=True
    if subplots_flag and len(series_items) >= 1:
        nrows, ncols = _resolve_layout(len(series_items), layout)
        eff_sharex = True if sharex is None else sharex
        _, axs = subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=figsize,
            sharex=eff_sharex,
            sharey=sharey,
        )
        if not isinstance(axs, AxesGrid):
            ax_list = [axs]
        else:
            ax_list = list(axs)
        is_title_seq = isinstance(title, Sequence) and not isinstance(
            title, (str, bytes)
        )
        for idx, (lbl, y_arr) in enumerate(series_items):
            if idx >= len(ax_list):
                break
            sub_ax = ax_list[idx]
            col_color = _resolve_color_for_col(color, lbl, idx)
            _plot_single_axes(
                sub_ax,
                kind_norm,
                [(lbl, y_arr)],
                x_vals,
                color=col_color,
                alpha=alpha,
                stacked=False,
                cmap=cmap,
                bins=bins,
                gridsize=gridsize,
                s=s,
                c=c,
                extra=kwargs,
            )
            sub_title = (
                title[idx]
                if (is_title_seq and isinstance(title, Sequence) and idx < len(title))
                else (lbl if (title is None and lbl is not None) else None)
            )
            sub_xlabel = (
                xlabel
                if xlabel is not None
                else (auto_xlabel if kind_norm in ("line", "bar", "area") else None)
            )
            _apply_common_formatting(
                sub_ax,
                title=sub_title,
                xlabel=sub_xlabel,
                ylabel=ylabel,
                xlim=xlim,
                ylim=ylim,
                legend=legend,
                default_legend=(legend is True),
                grid=grid,
                logx=logx,
                logy=logy,
                loglog=loglog,
                xticks=xticks,
                yticks=yticks,
                rot=rot,
            )
        if (
            isinstance(title, str)
            and hasattr(ax_list[0], "figure")
            and ax_list[0].figure is not None
        ):
            ax_list[0].figure.format(suptitle=title)
        return axs

    # Single Axes mode
    if ax is None:
        _, ax = subplots(figsize=figsize)

    default_legend = _plot_single_axes(
        ax,
        kind_norm,
        series_items,
        x_vals,
        color=color,
        alpha=alpha,
        stacked=stacked,
        cmap=cmap,
        bins=bins,
        gridsize=gridsize,
        s=s,
        c=c,
        extra=kwargs,
    )
    eff_xlabel = xlabel
    if (
        eff_xlabel is None
        and kind_norm in ("line", "bar", "area")
        and auto_xlabel is not None
    ):
        eff_xlabel = auto_xlabel
    _apply_common_formatting(
        ax,
        title=title,
        xlabel=eff_xlabel,
        ylabel=ylabel,
        xlim=xlim,
        ylim=ylim,
        legend=legend,
        default_legend=default_legend,
        grid=grid,
        logx=logx,
        logy=logy,
        loglog=loglog,
        xticks=xticks,
        yticks=yticks,
        rot=rot,
    )
    return ax


def hist_series(
    data: Any,
    by: Any = None,
    ax: object = None,
    grid: bool = True,
    xlabelsize: int | None = None,
    xrot: float | None = None,
    ylabelsize: int | None = None,
    yrot: float | None = None,
    figsize: tuple[float, float] | None = None,
    bins: object = 10,
    legend: bool = False,
    **kwargs: Any,
) -> object:
    """Pandas backend ``Series.hist`` implementation.

    Parameters
    ----------
    data : pandas.Series
        Numeric Series whose distribution is binned into a histogram.
    by : str, Series, or array-like, optional
        Optional grouping key partitioning ``data`` into per-group subplot panels.
    ax : Axes, optional
        Existing target :class:`Axes` (created automatically when omitted).
    grid : bool, default True
        Display background gridlines on the histogram axes.
    xlabelsize : int, optional
        Accepted for pandas ``Series.hist`` signature compatibility.
    xrot : float, optional
        Rotation angle in degrees for x-axis tick labels.
    ylabelsize : int, optional
        Accepted for pandas ``Series.hist`` signature compatibility.
    yrot : float, optional
        Accepted for pandas ``Series.hist`` signature compatibility.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    bins : int or sequence of float, default 10
        Number of histogram bins or explicit bin edge sequence.
    legend : bool, default False
        Show a legend on the histogram axes.
    **kwargs : Any
        Additional histogram styling options forwarded to :func:`plot`.

    Returns
    -------
    Axes or AxesGrid
        Rendered histogram :class:`Axes` (or :class:`AxesGrid` when ``by`` is set).
    """
    _ = (xlabelsize, ylabelsize, yrot)
    if by is not None and hasattr(data, "groupby"):
        grouped = list(data.groupby(by))
        nrows, ncols = _resolve_layout(len(grouped), kwargs.pop("layout", None))
        _, axs = subplots(nrows=nrows, ncols=ncols, figsize=figsize)
        ax_list = list(axs) if isinstance(axs, AxesGrid) else [axs]
        for idx, (grp_key, grp_series) in enumerate(grouped):
            if idx >= len(ax_list):
                break
            plot(
                grp_series,
                kind="hist",
                ax=ax_list[idx],
                bins=bins,
                grid=grid,
                legend=legend,
                title=str(grp_key),
                rot=xrot,
                **kwargs,
            )
        return axs
    return plot(
        data,
        kind="hist",
        ax=ax,
        figsize=figsize,
        bins=bins,
        grid=grid,
        legend=legend,
        rot=xrot,
        **kwargs,
    )


def hist_frame(
    data: Any,
    column: object = None,
    by: Any = None,
    grid: bool = True,
    xlabelsize: int | None = None,
    xrot: float | None = None,
    ylabelsize: int | None = None,
    yrot: float | None = None,
    ax: object = None,
    sharex: bool = False,
    sharey: bool = False,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    bins: object = 10,
    legend: bool = False,
    **kwargs: object,
) -> object:
    """Pandas backend ``DataFrame.hist`` implementation.

    Parameters
    ----------
    data : pandas.DataFrame
        Input DataFrame containing numeric columns to histogram.
    column : str or sequence of str, optional
        Specific column or subset of columns to plot (defaults to all numeric columns).
    by : str or sequence, optional
        Grouping column(s) splitting the DataFrame into per-group panels.
    grid : bool, default True
        Display background gridlines on each panel.
    xlabelsize : int, optional
        Accepted for pandas ``DataFrame.hist`` signature compatibility.
    xrot : float, optional
        Rotation angle in degrees for x-axis tick labels.
    ylabelsize : int, optional
        Accepted for pandas ``DataFrame.hist`` signature compatibility.
    yrot : float, optional
        Accepted for pandas ``DataFrame.hist`` signature compatibility.
    ax : Axes, optional
        Target :class:`Axes` when plotting a single column.
    sharex : bool, default False
        Share x-axis limits across histogram subplots.
    sharey : bool, default False
        Share y-axis limits across histogram subplots.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    layout : tuple of (int, int), optional
        Explicit ``(nrows, ncols)`` grid shape for multi-panel histograms.
    bins : int or sequence of float, default 10
        Number of histogram bins or explicit bin edges.
    legend : bool, default False
        Show a legend on each panel.
    **kwargs : Any
        Additional histogram styling options forwarded to :func:`plot`.

    Returns
    -------
    Axes or AxesGrid
        Single :class:`Axes` (one column) or :class:`AxesGrid` (multiple panels).
    """
    _ = (xlabelsize, ylabelsize, yrot)
    if by is not None and hasattr(data, "groupby"):
        grouped = list(data.groupby(by))
        nrows, ncols = _resolve_layout(len(grouped), layout)
        _, axs = subplots(
            nrows=nrows, ncols=ncols, figsize=figsize, sharex=sharex, sharey=sharey
        )
        ax_list = list(axs) if isinstance(axs, AxesGrid) else [axs]
        for idx, (grp_key, grp_df) in enumerate(grouped):
            if idx >= len(ax_list):
                break
            plot(
                grp_df,
                kind="hist",
                y=column,
                ax=ax_list[idx],
                bins=bins,
                grid=grid,
                legend=legend,
                title=str(grp_key),
                rot=xrot,
                **kwargs,
            )
        return axs
    cols = _select_df_columns(data, y=column)
    if len(cols) == 1:
        return plot(
            data,
            kind="hist",
            y=cols[0],
            ax=ax,
            figsize=figsize,
            bins=bins,
            grid=grid,
            legend=legend,
            title=str(cols[0]),
            rot=xrot,
            **kwargs,
        )
    return plot(
        data,
        kind="hist",
        y=cols,
        subplots=True,
        layout=layout,
        sharex=sharex,
        sharey=sharey,
        figsize=figsize,
        bins=bins,
        grid=grid,
        legend=legend,
        rot=xrot,
        **kwargs,
    )
