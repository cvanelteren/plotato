"""DataFrame layout, column selection, and single-axes helpers for the pandas backend."""

from __future__ import annotations

import logging

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from .data import (
    _to_numpy_1d,
    compute_dodged_offsets,
    is_datetime_array,
    is_datetime_scalar,
    to_numeric_or_categorical,
)

_LOGGER = logging.getLogger("plotato")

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


def _is_dataframe(obj: object) -> bool:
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
    color: object,
    col_name: object,
    idx: int,
) -> object:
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
    x: object = None,
    y: Any = None,
) -> list[object]:
    cols = list(data.columns)
    if y is not None:
        try:
            if y in data.columns:
                return [y]
        except TypeError as _exc:
            _LOGGER.debug(
                "_pandas_backend_frame._select_df_columns: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
        if isinstance(y, (int, np.integer)) and not isinstance(y, bool):
            return [cols[int(y)]]
        if isinstance(y, (Sequence, np.ndarray)) and not isinstance(y, (str, bytes)):
            resolved = []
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
        if isinstance(y, Iterable) and not isinstance(y, (str, bytes)):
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
    xticks: Sequence[object] | None = None,
    yticks: Sequence[object] | None = None,
    rot: float | None = None,
) -> None:
    fmt_kw = {}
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
    cmap: object = None,
    bins: Any = 10,
    gridsize: int = 20,
    s: object = None,
    c: object = None,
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
