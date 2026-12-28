"""Per-subset categorical, ECDF, regression, and bar plotting helpers."""

from __future__ import annotations

import logging

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike

import numpy as np

from . import colors as _colors
from . import data as _data
from ._facet_extract import (
    _NA_LABEL,
    _category_key,
    _iter_array_values,
    _missing_mask,
    _to_numeric_plot_array,
)
from ._facet_helpers import _ordered_unique_levels, _t_critical_95
from .axes import Axes
from .rc import rc

if TYPE_CHECKING:
    from .facet import FacetGrid

_LOGGER = logging.getLogger("plotato")

# ── Declarative kind dispatch helpers ───────────────────────────────────────


def _global_categories(arr: np.ndarray, *, dropna: bool) -> list[str] | None:
    """Return ordered category strings if `arr` is categorical (and not datetime/cftime)."""
    if _data.is_datetime_array(arr) or _data.is_cftime_array(arr):
        return None
    if not _data.is_categorical_array(arr):
        return None
    miss = _missing_mask(arr)
    cats: list[str] = []
    seen: set[str] = set()
    for idx, val in enumerate(_iter_array_values(arr)):
        if miss[idx]:
            if dropna:
                continue
            s = _NA_LABEL
        else:
            s = _category_key(val)
        if s not in seen:
            seen.add(s)
            cats.append(s)
    return cats


def _encode_axis_values(
    arr: np.ndarray,
    categories: list[str] | None,
) -> np.ndarray:
    """Encode a categorical slice using global `categories`, or normalize numeric/datetime array."""
    if categories is not None:
        index_map = {lbl: float(i) for i, lbl in enumerate(categories)}
        miss = _missing_mask(arr)
        positions = np.empty(int(arr.size), dtype=np.float64)
        for i, val in enumerate(_iter_array_values(arr)):
            if miss[i]:
                positions[i] = index_map.get(_NA_LABEL, np.nan)
            else:
                key = _category_key(val)
                positions[i] = index_map.get(key, np.nan)
        return positions
    return _to_numeric_plot_array(arr)


def _apply_category_ticks(
    ax: Axes,
    *,
    x_cats: list[str] | None = None,
    y_cats: list[str] | None = None,
) -> None:
    """Apply consistent global category ticks and labels on an axis."""
    if x_cats is not None and len(x_cats) > 0:
        ax.format(
            xticks=list(range(len(x_cats))),
            xticklabels=list(x_cats),
        )
    if y_cats is not None and len(y_cats) > 0:
        ax.format(
            yticks=list(range(len(y_cats))),
            yticklabels=list(y_cats),
        )


def _plot_ecdf_subset(
    ax: Axes,
    vals: np.ndarray,
    *,
    horizontal: bool,
    color: str | None,
    label: str | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot vertical or horizontal ECDF for a single subset."""
    kw = dict(plot_kwargs)
    if color is not None and "color" not in kw and "c" not in kw:
        kw["color"] = color
    if label is not None and "label" not in kw:
        kw["label"] = label

    clean_vals = _to_numeric_plot_array(vals)
    if not horizontal:
        ax.ecdf(clean_vals, **kw)
        return

    # Horizontal ECDF: probability on x-axis, sorted data on y-axis.
    complementary = bool(kw.pop("complementary", False))
    arr = np.asarray(clean_vals, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    arr.sort(kind="mergesort")
    uniq, counts = np.unique(arr, return_counts=True)
    cum = np.cumsum(counts) / float(arr.size)
    probs = (1.0 - cum) if complementary else cum
    start_p = 1.0 if complementary else 0.0
    ys = np.repeat(uniq, 2)
    xs = np.empty(2 * uniq.size, dtype=np.float64)
    xs[0] = start_p
    if uniq.size > 1:
        xs[1:-1:2] = probs[:-1]
        xs[2::2] = probs[:-1]
    xs[-1] = probs[-1]
    if "lw" not in kw and "linewidth" not in kw:
        kw["linewidth"] = 1.5
    ax.plot(xs, ys, **kw)


def _plot_reg_subset(
    ax: Axes,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    color: str | None,
    label: str | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot scatter + OLS regression line (with optional 95% CI band) for one subset."""
    kw = dict(plot_kwargs)
    order = int(kw.pop("order", 1))
    ci = kw.pop("ci", 95)
    scatter_kws = dict(kw.pop("scatter_kws", {}) or {})
    line_kws = dict(kw.pop("line_kws", {}) or {})

    x_clean_arr = _to_numeric_plot_array(x_arr)
    y_clean_arr = _to_numeric_plot_array(y_arr)
    x_num, _, is_dt_x = _data.to_numeric_or_categorical(x_clean_arr)
    y_num, _, _ = _data.to_numeric_or_categorical(y_clean_arr)
    x_f = np.asarray(x_num, dtype=np.float64)
    y_f = np.asarray(y_num, dtype=np.float64)
    mask = np.isfinite(x_f) & np.isfinite(y_f)
    if not np.any(mask):
        return
    x_f = x_f[mask]
    y_f = y_f[mask]
    x_raw_clean = x_clean_arr[mask]

    eff_color = kw.pop("color", kw.pop("c", color))
    eff_alpha = kw.pop("alpha", None)

    sc_kw = dict(kw)
    sc_kw.update(scatter_kws)
    if eff_color is not None:
        sc_kw.setdefault("color", eff_color)
    sc_kw.setdefault("alpha", eff_alpha if eff_alpha is not None else 0.7)
    if label is not None:
        sc_kw.setdefault("label", label)

    ax.scatter(x_raw_clean if is_dt_x else x_f, y_f, **sc_kw)

    n = int(x_f.size)
    deg = max(1, min(order, n - 1))
    if n >= 2 and float(np.ptp(x_f)) > 0.0:
        coeffs = np.polyfit(x_f, y_f, deg=deg)
        x_grid = np.linspace(float(x_f.min()), float(x_f.max()), 100)
        y_hat = np.polyval(coeffs, x_grid)

        if is_dt_x:
            # Convert unix seconds back to datetime64[us] for datetime axes.
            x_plot_grid: Any = (x_grid * 1e6).astype("int64").astype("datetime64[us]")
        else:
            x_plot_grid = x_grid

        ln_kw = dict(line_kws)
        if eff_color is not None:
            ln_kw.setdefault("color", eff_color)
        ln_kw.setdefault("linewidth", 1.8)
        ax.plot(x_plot_grid, y_hat, **ln_kw)

        # Analytical OLS confidence band for linear fit when ci is enabled.
        if ci and deg == 1 and n > 2:
            resid = y_f - np.polyval(coeffs, x_f)
            s_err = float(np.sqrt(np.sum(resid**2) / (n - 2)))
            x_mean = float(np.mean(x_f))
            sxx = float(np.sum((x_f - x_mean) ** 2))
            if sxx > 0.0 and math.isfinite(s_err):
                se_fit = s_err * np.sqrt((1.0 / n) + ((x_grid - x_mean) ** 2) / sxx)
                t_val = _t_critical_95(n - 2)
                half = t_val * se_fit
                ax.fill_between(
                    x_plot_grid,
                    y_hat - half,
                    y_hat + half,
                    color=eff_color,
                    alpha=0.18,
                    linewidth=0.0,
                )


def _plot_categorical_dist(
    grid: FacetGrid,
    *,
    kind: str,
    x: str | None,
    y: str | None,
    x_cats: list[str] | None,
    y_cats: list[str] | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot `box`, `violin`, or `strip` across every facet with consistent category/hue alignment."""
    kw_base = dict(plot_kwargs)
    jitter_val = float(kw_base.pop("jitter", 0.18)) if kind == "strip" else 0.0
    dodge = bool(kw_base.pop("dodge", True))
    seed = int(kw_base.pop("seed", 0)) if kind == "strip" else 0
    rng = np.random.default_rng(seed) if kind == "strip" else None

    has_hue = grid.hue_var is not None
    hue_iter: Sequence[Any] = grid.hue_names if has_hue else [None]
    n_hues = len(grid.hue_names) if has_hue else 1
    default_color = _colors.get_colors(str(rc["cycle"]), 1)[0]

    # Determine orientation and category/value roles.
    if x is not None and y is not None:
        # Horizontal when y is categorical and x is numeric.
        horizontal = (y_cats is not None) and (x_cats is None)
        cat_col = y if horizontal else x
        val_col = x if horizontal else y
        cat_list = y_cats if horizontal else x_cats
        if cat_list is None:
            # Numeric discrete categories -> use sorted unique finite values as category labels.
            raw_cat = grid._columns[cat_col]
            uniq_vals = _ordered_unique_levels(raw_cat, dropna=grid.dropna)
            try:
                uniq_vals = sorted(uniq_vals)
            except TypeError as _exc:
                _LOGGER.debug(
                    "_facet_subsets._plot_categorical_dist: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
            cat_list = [_category_key(v) for v in uniq_vals]
    else:
        # 1D distribution (`y` only -> vertical, `x` only -> horizontal).
        horizontal = y is None
        cat_col = None
        val_col = y if y is not None else x
        assert val_col is not None
        cat_list = None

    offsets, dodged_w = _data.compute_dodged_offsets(
        n_hues if (has_hue and dodge) else 1, total_width=0.76
    )

    for facet_key, ax in grid.axes_map.items():
        if cat_col is not None and cat_list is not None:
            cat_to_idx = {c: i for i, c in enumerate(cat_list)}
            for h_idx, hue_val in enumerate(hue_iter):
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [cat_col, val_col])
                if idx.size == 0:
                    continue

                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else kw_base.get("color", default_color)
                )
                offset = offsets[h_idx] if (has_hue and dodge) else 0.0
                c_arr = grid._columns[cat_col][idx]
                c_miss = _missing_mask(c_arr)
                v_arr = np.asarray(
                    _data.to_numeric_or_categorical(
                        _to_numeric_plot_array(grid._columns[val_col][idx])
                    )[0],
                    dtype=np.float64,
                )

                if kind == "strip":
                    assert rng is not None
                    pos_list: list[float] = []
                    val_list: list[float] = []
                    for i_row, (c_val, v_val) in enumerate(
                        zip(_iter_array_values(c_arr), v_arr.tolist())
                    ):
                        if not math.isfinite(v_val):
                            continue
                        ck = _NA_LABEL if c_miss[i_row] else _category_key(c_val)
                        ci = cat_to_idx.get(ck)
                        if ci is None:
                            continue
                        pos_list.append(float(ci) + offset)
                        val_list.append(v_val)
                    if not pos_list:
                        continue
                    pos = np.asarray(pos_list, dtype=np.float64)
                    vals_clean = np.asarray(val_list, dtype=np.float64)
                    spread = jitter_val * (dodged_w if (has_hue and dodge) else 1.0)
                    if spread > 0.0:
                        pos = pos + rng.uniform(-spread, spread, size=pos.size)
                    sc_kw = dict(kw_base)
                    sc_kw.setdefault("color", col_color)
                    sc_kw.setdefault("alpha", 0.75)
                    if has_hue:
                        sc_kw.setdefault("label", str(hue_val))
                    if horizontal:
                        ax.scatter(vals_clean, pos, **sc_kw)
                    else:
                        ax.scatter(pos, vals_clean, **sc_kw)
                else:
                    # Group numeric values by category position.
                    grouped: dict[int, list[float]] = {}
                    for i_row, (c_val, v_val) in enumerate(
                        zip(_iter_array_values(c_arr), v_arr.tolist())
                    ):
                        if not math.isfinite(v_val):
                            continue
                        ck = _NA_LABEL if c_miss[i_row] else _category_key(c_val)
                        ci = cat_to_idx.get(ck)
                        if ci is None:
                            continue
                        grouped.setdefault(ci, []).append(v_val)
                    if not grouped:
                        continue
                    sorted_cis = sorted(grouped.keys())
                    datasets = [grouped[ci] for ci in sorted_cis]
                    positions = [float(ci) + offset for ci in sorted_cis]
                    call_kw = dict(kw_base)
                    call_kw.setdefault("color", col_color)
                    eff_w = call_kw.pop("widths", call_kw.pop("width", None))
                    if eff_w is None:
                        eff_w = (dodged_w * 0.88) if (has_hue and dodge) else 0.6
                    if kind == "box":
                        ax.boxplot(
                            datasets,
                            positions=positions,
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )
                    else:
                        ax.violinplot(
                            datasets,
                            positions=positions,
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )

            if horizontal:
                _apply_category_ticks(ax, y_cats=cat_list)
            else:
                _apply_category_ticks(ax, x_cats=cat_list)
        else:
            # 1D categorical distribution (optionally split by hue across positions 0..n_hues-1).
            for h_idx, hue_val in enumerate(hue_iter):
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [val_col])
                if idx.size == 0:
                    continue
                v_arr = np.asarray(
                    _data.to_numeric_or_categorical(
                        _to_numeric_plot_array(grid._columns[val_col][idx])
                    )[0],
                    dtype=np.float64,
                )
                v_arr = v_arr[np.isfinite(v_arr)]
                if v_arr.size == 0:
                    continue

                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else kw_base.get("color", default_color)
                )
                pos_center = float(h_idx) if has_hue else 0.0

                if kind == "strip":
                    assert rng is not None
                    pos = np.full(v_arr.size, pos_center, dtype=np.float64)
                    if jitter_val > 0.0:
                        pos = pos + rng.uniform(
                            -jitter_val, jitter_val, size=v_arr.size
                        )
                    sc_kw = dict(kw_base)
                    sc_kw.setdefault("color", col_color)
                    sc_kw.setdefault("alpha", 0.75)
                    if has_hue:
                        sc_kw.setdefault("label", str(hue_val))
                    if horizontal:
                        ax.scatter(v_arr, pos, **sc_kw)
                    else:
                        ax.scatter(pos, v_arr, **sc_kw)
                else:
                    call_kw = dict(kw_base)
                    call_kw.setdefault("color", col_color)
                    eff_w = call_kw.pop("widths", call_kw.pop("width", 0.55))
                    if kind == "box":
                        ax.boxplot(
                            [v_arr],
                            positions=[pos_center],
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )
                    else:
                        ax.violinplot(
                            [v_arr],
                            positions=[pos_center],
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )

            if has_hue:
                hue_labels = [str(h) for h in grid.hue_names]
                if horizontal:
                    _apply_category_ticks(ax, y_cats=hue_labels)
                else:
                    _apply_category_ticks(ax, x_cats=hue_labels)


def _datetime_step_seconds(arr: np.ndarray) -> float:
    """Estimate positive spacing (in seconds) between unique non-missing datetime positions."""
    miss = _missing_mask(arr)
    clean = arr[~miss] if np.any(miss) else arr
    if clean.size == 0:
        return 86400.0
    secs = _data._datetime_array_to_unix_seconds(clean)
    fin = np.unique(secs[np.isfinite(secs)])
    if fin.size >= 2:
        diffs = np.diff(fin)
        pos_diffs = diffs[diffs > 0.0]
        if pos_diffs.size > 0:
            return float(pos_diffs.min())
    return 86400.0


def _plot_bar_or_barh(
    grid: FacetGrid,
    *,
    kind: str,
    x: ArrayLike,
    y: ArrayLike,
    x_cats: list[str] | None,
    y_cats: list[str] | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot `bar` or `barh` across facets with consistent category alignment & hue dodging."""
    horizontal = kind == "barh"
    pos_col = y if horizontal else x
    val_col = x if horizontal else y
    pos_cats = y_cats if horizontal else x_cats

    kw_base = dict(plot_kwargs)
    stacked = bool(kw_base.pop("stacked", False) or kw_base.pop("stack", False))
    total_width = float(kw_base.pop("height" if horizontal else "width", 0.8))
    has_hue = grid.hue_var is not None
    hue_iter: Sequence[Any] = grid.hue_names if has_hue else [None]
    n_hues = len(grid.hue_names) if has_hue else 1
    default_color = _colors.get_colors(str(rc["cycle"]), 1)[0]

    offsets, bar_thick = _data.compute_dodged_offsets(
        n_hues if (has_hue and not stacked) else 1,
        total_width=total_width,
    )

    # Derive datetime step strictly from surviving plotted rows (excluding dropped facets/hues and NaNs/pd.NA).
    active_idx = grid._active_row_indices()
    surviving_idx = grid._drop_missing_indices(active_idx, [pos_col, val_col])
    pos_surviving = (
        grid._columns[pos_col][surviving_idx]
        if surviving_idx.size > 0
        else grid._columns[pos_col]
    )
    is_dt_global = pos_cats is None and _data.is_datetime_array(pos_surviving)
    dt_step_s = _datetime_step_seconds(pos_surviving) if is_dt_global else 1.0

    for facet_key, ax in grid.axes_map.items():
        stack_accum: dict[float, float] = {}
        for h_idx, hue_val in enumerate(hue_iter):
            idx = grid._subset_indices(facet_key, hue_val)
            idx = grid._drop_missing_indices(idx, [pos_col, val_col])
            if idx.size == 0:
                continue

            raw_pos = grid._columns[pos_col][idx]
            raw_val = _to_numeric_plot_array(grid._columns[val_col][idx])
            val_num = np.asarray(
                _data.to_numeric_or_categorical(raw_val)[0], dtype=np.float64
            )
            col_color = (
                grid.palette[hue_val]
                if has_hue
                else kw_base.get("color", default_color)
            )
            call_kw = dict(kw_base)
            call_kw.setdefault("color", col_color)
            if has_hue:
                call_kw.setdefault("label", str(hue_val))

            if pos_cats is not None:
                base_pos_num = _encode_axis_values(raw_pos, pos_cats)
                is_dt_pos = False
            elif is_dt_global:
                base_pos_num = _data._datetime_array_to_unix_seconds(raw_pos)
                is_dt_pos = True
            else:
                base_pos_num = np.asarray(
                    _data.to_numeric_or_categorical(_to_numeric_plot_array(raw_pos))[0],
                    dtype=np.float64,
                )
                is_dt_pos = False

            if has_hue and not stacked:
                shifted_num = base_pos_num + offsets[h_idx] * (
                    dt_step_s if is_dt_pos else 1.0
                )
                if is_dt_pos:
                    draw_pos: Any = (
                        (shifted_num * 1e6).astype("int64").astype("datetime64[us]")
                    )
                else:
                    draw_pos = shifted_num
                eff_thick = bar_thick * dt_step_s if is_dt_pos else bar_thick
            else:
                draw_pos = raw_pos if is_dt_pos else base_pos_num
                eff_thick = total_width * dt_step_s if is_dt_pos else total_width

            if is_dt_pos:
                call_kw.setdefault("absolute_width", True)

            if stacked:
                bases = [stack_accum.get(float(p), 0.0) for p in base_pos_num]
                for p, v in zip(base_pos_num, val_num):
                    if math.isfinite(float(v)) and math.isfinite(float(p)):
                        stack_accum[float(p)] = stack_accum.get(float(p), 0.0) + float(
                            v
                        )
                if horizontal:
                    call_kw["left"] = bases
                else:
                    call_kw["bottom"] = bases

            if horizontal:
                ax.barh(draw_pos, val_num, height=eff_thick, **call_kw)
            else:
                ax.bar(draw_pos, val_num, width=eff_thick, **call_kw)

        if pos_cats is not None:
            if horizontal:
                _apply_category_ticks(ax, y_cats=pos_cats)
            else:
                _apply_category_ticks(ax, x_cats=pos_cats)
