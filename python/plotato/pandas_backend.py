"""Pandas plotting backend powered by Plotato.

Enable via::

    import pandas as pd
    pd.options.plotting.backend = "plotato"
    df.plot(kind="line")
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .data import (
    _to_numpy_1d,
    compute_dodged_offsets,
    is_datetime_array,
    is_datetime_scalar,
    to_numeric_or_categorical,
)
from .figure import AxesGrid, subplots

_FALLBACK_CYCLE = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)

_VALID_KINDS = frozenset(
    {
        "line",
        "bar",
        "barh",
        "hist",
        "box",
        "kde",
        "density",
        "area",
        "pie",
        "scatter",
        "hexbin",
    }
)


def _is_dataframe(obj: Any) -> bool:
    return hasattr(obj, "columns") and hasattr(obj, "iloc")


def _resolve_layout(
    n_items: int,
    layout: tuple[int, int] | None,
) -> tuple[int, int]:
    n = max(1, int(n_items))
    if layout is None:
        return (n, 1)
    if not isinstance(layout, (tuple, list)) or len(layout) != 2:
        raise ValueError(f"layout must be a 2-tuple (nrows, ncols), got {layout!r}")
    nrows, ncols = int(layout[0]), int(layout[1])
    if nrows == -1 and ncols == -1:
        raise ValueError("At least one dimension in layout must be positive")
    if nrows == -1:
        if ncols <= 0:
            raise ValueError(f"layout ncols must be positive, got {ncols}")
        nrows = max(1, int(math.ceil(n / ncols)))
    elif ncols == -1:
        if nrows <= 0:
            raise ValueError(f"layout nrows must be positive, got {nrows}")
        ncols = max(1, int(math.ceil(n / nrows)))
    elif nrows <= 0 or ncols <= 0:
        raise ValueError(f"layout dimensions must be positive, got {layout!r}")
    return (nrows, ncols)


def _resolve_color_for_col(
    color: Any,
    col_name: Any,
    idx: int,
) -> Any:
    if color is None:
        return None
    if isinstance(color, str):
        return color
    if isinstance(color, Mapping):
        if col_name in color:
            return color[col_name]
        if str(col_name) in color:
            return color[str(col_name)]
        return None
    if isinstance(color, Sequence) and not isinstance(color, (str, bytes)):
        if len(color) == 0:
            return None
        return color[idx % len(color)]
    return color


def _select_df_columns(
    data: Any,
    x: Any = None,
    y: Any = None,
) -> list[Any]:
    cols = list(data.columns)
    if y is not None:
        try:
            if y in data.columns:
                return [y]
        except TypeError:
            pass
        if isinstance(y, (int, np.integer)) and not isinstance(y, bool):
            return [cols[int(y)]]
        if isinstance(y, (Sequence, np.ndarray)) and not isinstance(y, (str, bytes)):
            resolved: list[Any] = []
            for item in y:
                try:
                    in_cols = item in data.columns
                except TypeError:
                    in_cols = False
                if in_cols:
                    resolved.append(item)
                elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                    resolved.append(cols[int(item)])
                else:
                    raise KeyError(f"Column {item!r} not found in DataFrame")
            return resolved
        if hasattr(y, "__iter__") and not isinstance(y, (str, bytes)):
            return list(y)
        raise KeyError(f"Column {y!r} not found in DataFrame")

    if hasattr(data, "select_dtypes"):
        num_cols = list(data.select_dtypes(include="number").columns)
    else:
        num_cols = list(cols)
    chosen = num_cols if num_cols else list(cols)
    if x is not None and x in chosen:
        chosen = [c for c in chosen if c != x]
    return chosen


def _extract_x_values(
    data: Any,
    x: Any = None,
) -> tuple[np.ndarray, str | None]:
    if _is_dataframe(data):
        if x is not None:
            if x in data.columns:
                return _to_numpy_1d(data[x]), str(x)
            if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
                col_name = data.columns[int(x)]
                return _to_numpy_1d(data[col_name]), str(col_name)
            raise KeyError(f"Column {x!r} not found in DataFrame")
        idx_name = getattr(data.index, "name", None)
        return _to_numpy_1d(data.index), (
            str(idx_name) if idx_name is not None else None
        )
    idx_name = getattr(getattr(data, "index", None), "name", None)
    if hasattr(data, "index"):
        return _to_numpy_1d(data.index), (
            str(idx_name) if idx_name is not None else None
        )
    arr = _to_numpy_1d(data)
    return np.arange(len(arr), dtype=np.float64), None


def _is_non_numeric_labels(arr: np.ndarray) -> bool:
    if arr.dtype.kind in ("U", "S", "T"):
        return True
    if arr.dtype == object:
        for v in arr.ravel():
            if v is None:
                continue
            if isinstance(v, (bool, int, float, np.number)):
                return False
            if is_datetime_scalar(v):
                return False
            return True
    return False


def _apply_common_formatting(
    ax: Any,
    *,
    title: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[Any, Any] | None = None,
    ylim: tuple[Any, Any] | None = None,
    legend: Any = None,
    default_legend: bool = False,
    grid: bool | None = None,
    logx: bool = False,
    logy: bool = False,
    loglog: bool = False,
    xticks: Sequence[Any] | None = None,
    yticks: Sequence[Any] | None = None,
    rot: float | None = None,
) -> None:
    fmt_kw: dict[str, Any] = {}
    if title is not None:
        fmt_kw["title"] = str(title)
    if xlabel is not None:
        fmt_kw["xlabel"] = str(xlabel)
    if ylabel is not None:
        fmt_kw["ylabel"] = str(ylabel)
    if xlim is not None:
        fmt_kw["xlim"] = xlim
    if ylim is not None:
        fmt_kw["ylim"] = ylim
    if loglog:
        fmt_kw["xscale"] = "log"
        fmt_kw["yscale"] = "log"
    else:
        if logx:
            fmt_kw["xscale"] = "log"
        if logy:
            fmt_kw["yscale"] = "log"
    if xticks is not None:
        fmt_kw["xticks"] = list(xticks)
    if yticks is not None:
        fmt_kw["yticks"] = list(yticks)
    if rot is not None:
        fmt_kw["xrotation"] = float(rot)
    if fmt_kw:
        ax.format(**fmt_kw)
    if grid is not None:
        ax.grid(bool(grid))
    show_legend = default_legend if legend is None else bool(legend)
    if show_legend:
        loc = legend if isinstance(legend, str) and legend != "reverse" else None
        if loc is not None:
            ax.legend(loc=loc)
        else:
            ax.legend()


def _plot_single_axes(
    ax: Any,
    kind: str,
    series_items: list[tuple[str | None, np.ndarray]],
    x_vals: np.ndarray,
    *,
    color: Any = None,
    alpha: float | None = None,
    stacked: bool = False,
    cmap: Any = None,
    bins: Any = 10,
    gridsize: int = 20,
    s: Any = None,
    c: Any = None,
    extra: dict[str, Any],
) -> bool:
    """Plot `series_items` onto `ax` and return whether default legend should be shown."""
    n_series = len(series_items)
    eff_alpha = float(alpha) if alpha is not None else None

    if kind == "line":
        for idx, (lbl, y_arr) in enumerate(series_items):
            kw: dict[str, Any] = {}
            col = _resolve_color_for_col(color, lbl, idx)
            if col is not None:
                kw["color"] = col
            if eff_alpha is not None:
                kw["alpha"] = eff_alpha
            if lbl is not None:
                kw["label"] = lbl
            for pass_k in (
                "linewidth",
                "lw",
                "linestyle",
                "ls",
                "marker",
                "markersize",
                "ms",
            ):
                if pass_k in extra and extra[pass_k] is not None:
                    kw[pass_k] = extra[pass_k]
            ax.plot(x_vals, y_arr, **kw)
        return n_series > 1

    if kind in ("bar", "barh"):
        is_horiz = kind == "barh"
        bar_fn = ax.barh if is_horiz else ax.bar
        is_cat = _is_non_numeric_labels(x_vals) or is_datetime_array(x_vals)
        n_rows = len(x_vals)
        positions = (
            np.arange(n_rows, dtype=np.float64)
            if is_cat
            else np.asarray(x_vals, dtype=np.float64)
        )
        width_arg = float(extra.get("width", 0.8 if n_series > 1 else 0.5))

        if n_series == 1:
            lbl, y_arr = series_items[0]
            kw = {}
            col = _resolve_color_for_col(color, lbl, 0)
            if col is not None:
                kw["color"] = col
            if eff_alpha is not None:
                kw["alpha"] = eff_alpha
            if lbl is not None:
                kw["label"] = lbl
            if is_horiz:
                bar_fn(positions, y_arr, height=width_arg, **kw)
            else:
                bar_fn(positions, y_arr, width=width_arg, **kw)
        elif stacked:
            pos_acc = np.zeros(n_rows, dtype=np.float64)
            neg_acc = np.zeros(n_rows, dtype=np.float64)
            for idx, (lbl, y_arr) in enumerate(series_items):
                vals = np.asarray(y_arr, dtype=np.float64)
                base = np.where(vals >= 0.0, pos_acc, neg_acc)
                kw = {}
                col = _resolve_color_for_col(color, lbl, idx)
                if col is not None:
                    kw["color"] = col
                if eff_alpha is not None:
                    kw["alpha"] = eff_alpha
                if lbl is not None:
                    kw["label"] = lbl
                if is_horiz:
                    bar_fn(positions, vals, height=width_arg, left=base, **kw)
                else:
                    bar_fn(positions, vals, width=width_arg, bottom=base, **kw)
                pos_acc = np.where(vals >= 0.0, pos_acc + np.nan_to_num(vals), pos_acc)
                neg_acc = np.where(vals < 0.0, neg_acc + np.nan_to_num(vals), neg_acc)
        else:
            offsets, item_w = compute_dodged_offsets(n_series, total_width=width_arg)
            for idx, (lbl, y_arr) in enumerate(series_items):
                kw = {}
                col = _resolve_color_for_col(color, lbl, idx)
                if col is not None:
                    kw["color"] = col
                if eff_alpha is not None:
                    kw["alpha"] = eff_alpha
                if lbl is not None:
                    kw["label"] = lbl
                shifted = positions + offsets[idx]
                if is_horiz:
                    bar_fn(shifted, y_arr, height=item_w, **kw)
                else:
                    bar_fn(shifted, y_arr, width=item_w, **kw)

        if is_cat and n_rows > 0:
            tick_labels = [str(v) for v in x_vals]
            if is_horiz:
                ax.format(yticks=positions.tolist(), yticklabels=tick_labels)
            else:
                ax.format(xticks=positions.tolist(), xticklabels=tick_labels)
        return n_series > 1

    if kind == "hist":
        arrays = [np.asarray(y_arr, dtype=np.float64) for _, y_arr in series_items]
        labels = [lbl for lbl, _ in series_items]
        kw = {"bins": bins, "stacked": bool(stacked)}
        if eff_alpha is not None:
            kw["alpha"] = eff_alpha
        elif n_series > 1 and not stacked:
            kw["alpha"] = 0.65
        for pass_k in (
            "density",
            "cumulative",
            "orientation",
            "histtype",
            "range",
            "edgecolor",
        ):
            if pass_k in extra and extra[pass_k] is not None:
                kw[pass_k] = extra[pass_k]
        if n_series == 1:
            col = _resolve_color_for_col(color, labels[0], 0)
            if col is not None:
                kw["color"] = col
            if labels[0] is not None:
                kw["label"] = labels[0]
            ax.hist(arrays[0], **kw)
        else:
            cols = [
                _resolve_color_for_col(color, lbl, i) for i, lbl in enumerate(labels)
            ]
            has_custom_cols = any(c_item is not None for c_item in cols)
            if has_custom_cols and not stacked:
                for i, (arr, lbl) in enumerate(zip(arrays, labels)):
                    per_kw = dict(kw)
                    if cols[i] is not None:
                        per_kw["color"] = cols[i]
                    if lbl is not None:
                        per_kw["label"] = lbl
                    elif any(l_item is not None for l_item in labels):
                        per_kw["label"] = f"Series {i}"
                    ax.hist(arr, **per_kw)
            else:
                if has_custom_cols:
                    filled_cols = [
                        c_item
                        if c_item is not None
                        else _FALLBACK_CYCLE[i % len(_FALLBACK_CYCLE)]
                        for i, c_item in enumerate(cols)
                    ]
                    kw["cycle"] = filled_cols
                if any(lbl is not None for lbl in labels):
                    kw["label"] = [
                        lbl if lbl is not None else f"Series {i}"
                        for i, lbl in enumerate(labels)
                    ]
                ax.hist(arrays, **kw)
        return n_series > 1

    if kind == "box":
        arrays = [np.asarray(y_arr, dtype=np.float64) for _, y_arr in series_items]
        labels = [
            lbl if lbl is not None else str(i)
            for i, (lbl, _) in enumerate(series_items)
        ]
        kw = {"labels": labels}
        if color is not None and isinstance(color, str):
            kw["color"] = color
        if eff_alpha is not None:
            kw["alpha"] = eff_alpha
        for pass_k in ("vert", "showfliers", "showmeans", "notch", "whis", "widths"):
            if pass_k in extra and extra[pass_k] is not None:
                kw[pass_k] = extra[pass_k]
        ax.boxplot(arrays if n_series > 1 else arrays[0], **kw)
        return False

    if kind in ("kde", "density"):
        for idx, (lbl, y_arr) in enumerate(series_items):
            vals = np.asarray(y_arr, dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            kw = {}
            col = _resolve_color_for_col(color, lbl, idx)
            if col is not None:
                kw["color"] = col
            if eff_alpha is not None:
                kw["alpha"] = eff_alpha
            if lbl is not None:
                kw["label"] = lbl
            if "bw_method" in extra and isinstance(extra["bw_method"], (int, float)):
                kw["bandwidth"] = float(extra["bw_method"])
            if "bandwidth" in extra and extra["bandwidth"] is not None:
                kw["bandwidth"] = float(extra["bandwidth"])
            ax.kde(vals, **kw)
        return n_series > 1

    if kind == "area":
        area_alpha = eff_alpha if eff_alpha is not None else 0.45
        x_num, x_cats, x_dt = to_numeric_or_categorical(x_vals)
        if n_series == 1:
            lbl, y_arr = series_items[0]
            kw = {"alpha": area_alpha}
            col = _resolve_color_for_col(color, lbl, 0)
            if col is not None:
                kw["color"] = col
            if lbl is not None:
                kw["label"] = lbl
            ax.area(x_num, y_arr, **kw)
        else:
            y_mat = np.column_stack(
                [np.asarray(y_arr, dtype=np.float64) for _, y_arr in series_items]
            )
            labels = [
                lbl if lbl is not None else f"Series {i}"
                for i, (lbl, _) in enumerate(series_items)
            ]
            kw = {"stacked": bool(stacked), "alpha": area_alpha, "labels": labels}
            cols = [
                _resolve_color_for_col(color, lbl, i) for i, lbl in enumerate(labels)
            ]
            if any(c_item is not None for c_item in cols):
                kw["colors"] = [
                    c_item
                    if c_item is not None
                    else _FALLBACK_CYCLE[i % len(_FALLBACK_CYCLE)]
                    for i, c_item in enumerate(cols)
                ]
            ax.area(x_num, y_mat, **kw)
        if x_cats is not None:
            ax.format(
                xticks=list(range(len(x_cats))),
                xticklabels=x_cats,
            )
        elif x_dt:
            ax.format(xscale="datetime")
        return n_series > 1

    if kind == "pie":
        lbl, y_arr = series_items[0]
        vals = np.asarray(y_arr, dtype=np.float64)
        pie_labels = extra.get("labels")
        if pie_labels is None and len(x_vals) == len(vals):
            pie_labels = [str(v) for v in x_vals]
        kw = {}
        if pie_labels is not None:
            kw["labels"] = list(pie_labels)
        if (
            color is not None
            and isinstance(color, Sequence)
            and not isinstance(color, (str, bytes))
        ):
            kw["colors"] = list(color)
        elif "colors" in extra and extra["colors"] is not None:
            kw["colors"] = list(extra["colors"])
        if eff_alpha is not None:
            kw["alpha"] = eff_alpha
        for pass_k in ("explode", "autopct", "startangle"):
            if pass_k in extra and extra[pass_k] is not None:
                kw[pass_k] = extra[pass_k]
        ax.pie(vals, **kw)
        return False

    raise ValueError(f"Unsupported plot kind: {kind!r}")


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
                if (is_title_seq and idx < len(title))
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
    ax: Any = None,
    grid: bool = True,
    xlabelsize: int | None = None,
    xrot: float | None = None,
    ylabelsize: int | None = None,
    yrot: float | None = None,
    figsize: tuple[float, float] | None = None,
    bins: Any = 10,
    legend: bool = False,
    **kwargs: Any,
) -> Any:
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
    column: Any = None,
    by: Any = None,
    grid: bool = True,
    xlabelsize: int | None = None,
    xrot: float | None = None,
    ylabelsize: int | None = None,
    yrot: float | None = None,
    ax: Any = None,
    sharex: bool = False,
    sharey: bool = False,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    bins: Any = 10,
    legend: bool = False,
    **kwargs: Any,
) -> Any:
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


def boxplot(
    data: Any,
    column: Any = None,
    by: Any = None,
    ax: Any = None,
    fontsize: float | str | None = None,
    rot: float = 0,
    grid: bool = True,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    return_type: str | None = None,
    **kwargs: Any,
) -> Any:
    """Pandas backend ``boxplot`` implementation.

    Parameters
    ----------
    data : pandas.DataFrame or pandas.Series
        Tabular data source containing numeric values to summarize with boxplots.
    column : str or sequence of str, optional
        Column name(s) to include in the boxplot (defaults to all numeric columns).
    by : str or sequence, optional
        Grouping column(s) splitting ``data`` into per-group boxplot panels.
    ax : Axes, optional
        Existing target :class:`Axes` for single-panel boxplots.
    fontsize : float or str, optional
        Accepted for pandas ``boxplot`` signature compatibility.
    rot : float, default 0
        Rotation angle in degrees for x-axis tick labels.
    grid : bool, default True
        Display background gridlines on the boxplot axes.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    layout : tuple of (int, int), optional
        Explicit ``(nrows, ncols)`` layout when ``by`` creates multiple subplots.
    return_type : str, optional
        Accepted for pandas ``boxplot`` signature compatibility.
    **kwargs : Any
        Additional styling options forwarded to :func:`plot`.

    Returns
    -------
    Axes or AxesGrid
        Rendered boxplot :class:`Axes` (or :class:`AxesGrid` when ``by`` is set).
    """
    _ = (fontsize, return_type)
    if by is not None and hasattr(data, "groupby"):
        grouped = data.groupby(by)
        return boxplot_frame_groupby(
            grouped,
            subplots=True,
            column=column,
            rot=rot,
            grid=grid,
            ax=ax,
            figsize=figsize,
            layout=layout,
            **kwargs,
        )
    return plot(
        data,
        kind="box",
        y=column,
        ax=ax,
        figsize=figsize,
        grid=grid,
        rot=rot if rot else None,
        **kwargs,
    )


def boxplot_frame(
    data: Any,
    column: Any = None,
    by: Any = None,
    ax: Any = None,
    fontsize: float | str | None = None,
    rot: float = 0,
    grid: bool = True,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    return_type: str | None = None,
    **kwargs: Any,
) -> Any:
    """Pandas backend ``DataFrame.boxplot`` implementation.

    Parameters
    ----------
    data : pandas.DataFrame
        Input DataFrame containing numeric columns to summarize as boxplots.
    column : str or sequence of str, optional
        Column name(s) to include in the boxplot.
    by : str or sequence, optional
        Grouping column(s) splitting ``data`` into per-group boxplot panels.
    ax : Axes, optional
        Existing target :class:`Axes` for single-panel boxplots.
    fontsize : float or str, optional
        Accepted for pandas ``DataFrame.boxplot`` signature compatibility.
    rot : float, default 0
        Rotation angle in degrees for x-axis tick labels.
    grid : bool, default True
        Display background gridlines on the boxplot axes.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    layout : tuple of (int, int), optional
        Explicit ``(nrows, ncols)`` grid dimensions when ``by`` is set.
    return_type : str, optional
        Accepted for pandas signature compatibility.
    **kwargs : Any
        Additional styling options forwarded to :func:`boxplot`.

    Returns
    -------
    Axes or AxesGrid
        Rendered boxplot :class:`Axes` (or :class:`AxesGrid` when ``by`` is set).
    """
    return boxplot(
        data,
        column=column,
        by=by,
        ax=ax,
        fontsize=fontsize,
        rot=rot,
        grid=grid,
        figsize=figsize,
        layout=layout,
        return_type=return_type,
        **kwargs,
    )


def boxplot_frame_groupby(
    grouped: Any,
    subplots: bool = True,
    column: Any = None,
    fontsize: float | str | None = None,
    rot: float = 0,
    grid: bool = True,
    ax: Any = None,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    sharex: bool = False,
    sharey: bool = True,
    **kwargs: Any,
) -> Any:
    """Pandas backend ``DataFrameGroupBy.boxplot`` implementation.

    Parameters
    ----------
    grouped : pandas.core.groupby.DataFrameGroupBy
        Grouped DataFrame yielding ``(group_key, group_df)`` pairs.
    subplots : bool, default True
        When ``True``, draw one subplot per group; when ``False``, combine all groups
        onto a single axes.
    column : str or sequence of str, optional
        Column name(s) to plot from each group DataFrame.
    fontsize : float or str, optional
        Accepted for pandas signature compatibility.
    rot : float, default 0
        Rotation angle in degrees for x-axis tick labels.
    grid : bool, default True
        Display background gridlines on the boxplot axes.
    ax : Axes, optional
        Existing target :class:`Axes` when ``subplots=False``.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    layout : tuple of (int, int), optional
        Explicit ``(nrows, ncols)`` grid dimensions when ``subplots=True``.
    sharex : bool, default False
        Share x-axis limits across group panels.
    sharey : bool, default True
        Share y-axis limits across group panels.
    **kwargs : Any
        Additional boxplot styling options forwarded to :func:`plot`.

    Returns
    -------
    Axes or AxesGrid
        Rendered :class:`AxesGrid` (when ``subplots=True``) or single :class:`Axes`.
    """
    _ = fontsize
    groups = list(grouped)
    if not groups:
        raise ValueError("Cannot draw boxplot for empty groupby object")
    if subplots:
        nrows, ncols = _resolve_layout(len(groups), layout)
        _, axs = globals()["subplots"](
            nrows=nrows,
            ncols=ncols,
            figsize=figsize,
            sharex=sharex,
            sharey=sharey,
        )
        ax_list = list(axs) if isinstance(axs, AxesGrid) else [axs]
        for idx, (grp_key, grp_df) in enumerate(groups):
            if idx >= len(ax_list):
                break
            plot(
                grp_df,
                kind="box",
                y=column,
                ax=ax_list[idx],
                grid=grid,
                title=str(grp_key),
                rot=rot if rot else None,
                **kwargs,
            )
        return axs

    if ax is None:
        _, ax = globals()["subplots"](figsize=figsize)
    arrays: list[np.ndarray] = []
    labels: list[str] = []
    for grp_key, grp_df in groups:
        cols = _select_df_columns(grp_df, y=column)
        for col_name in cols:
            arrays.append(_to_numpy_1d(grp_df[col_name]))
            labels.append(f"{grp_key}, {col_name}" if len(cols) > 1 else str(grp_key))
    ax.boxplot(arrays, labels=labels)
    _apply_common_formatting(
        ax,
        grid=grid,
        rot=rot if rot else None,
    )
    return ax


__all__ = [
    "plot",
    "hist_series",
    "hist_frame",
    "boxplot",
    "boxplot_frame",
    "boxplot_frame_groupby",
]
