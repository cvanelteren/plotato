"""Density-layer compilation and overlay helpers for Grammar+."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

import numpy as np

from ._grammar import Grammar
from ._grammar_plus_core import (
    _column_to_categories,
    _column_to_float_array,
    _compute_gaussian_kde,
    _extract_columns_dict,
)


def _compile_density_only_grammar(
    plot: Grammar,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile pure `geom_density` (plus optional hline/vline) into a native Rust `Area` spec + table."""
    cols = _extract_columns_dict(plot._data)
    spec = plot.to_spec_dict()
    base_aes = spec["aes"]
    facet = spec["facet"]

    # Determine facet columns so each panel gets its own KDE curve.
    facet_cols: list[str] = []
    if facet.get("kind") == "wrap" and facet.get("by"):
        facet_cols.append(str(facet["by"]))
    elif facet.get("kind") == "grid":
        if facet.get("rows"):
            facet_cols.append(str(facet["rows"]))
        if facet.get("cols"):
            facet_cols.append(str(facet["cols"]))

    first_dl = plot._density_layers[0]
    first_aes = {**base_aes, **(first_dl.get("aes") or {})}
    x_col = first_aes.get("x")
    if not x_col:
        raise ValueError("geom_density() requires an `x` aesthetic mapping")
    if x_col not in cols:
        raise KeyError(f"Column {x_col!r} not found in data")

    color_col = first_aes.get("color")
    group_col = first_aes.get("group")

    x_vals_all = _column_to_float_array(cols[x_col])
    finite_all = x_vals_all[np.isfinite(x_vals_all)]
    global_min = float(np.min(finite_all)) if finite_all.size > 0 else 0.0
    global_max = float(np.max(finite_all)) if finite_all.size > 0 else 1.0

    n_rows = len(x_vals_all)
    facet_arrays = {
        fc: _column_to_categories(cols[fc]) for fc in facet_cols if fc in cols
    }
    color_cats = (
        _column_to_categories(cols[color_col])
        if color_col and color_col in cols
        else None
    )
    group_cats = (
        _column_to_categories(cols[group_col])
        if group_col and group_col in cols
        else None
    )

    out_x: list[float] = []
    out_y: list[float] = []
    out_facets: dict[str, list[str]] = {fc: [] for fc in facet_arrays}
    out_color: list[str] = []
    out_group: list[str] = []

    # Partition row indices by (facet_values..., color_value, group_value) preserving first-seen order.
    buckets: dict[tuple[object, ...], list[int]] = {}
    for idx in range(n_rows):
        if not math.isfinite(float(x_vals_all[idx])):
            continue
        f_key = tuple(facet_arrays[fc][idx] for fc in facet_arrays)
        if any(v is None for v in f_key):
            continue
        c_val = color_cats[idx] if color_cats is not None else None
        if color_cats is not None and c_val is None:
            continue
        g_val = group_cats[idx] if group_cats is not None else None
        key = (*f_key, c_val, g_val)
        buckets.setdefault(key, []).append(idx)

    for dl in plot._density_layers:
        bw_adjust = float(dl.get("bw_adjust", 1.0))
        n_points = int(dl.get("n_points", 200))
        for key, row_idxs in buckets.items():
            grp_vals = x_vals_all[row_idxs]
            gx, gy = _compute_gaussian_kde(
                grp_vals,
                bw_adjust=bw_adjust,
                n_points=n_points,
                x_min=global_min,
                x_max=global_max,
            )
            if gx.size == 0:
                continue
            out_x.extend(gx.tolist())
            out_y.extend(gy.tolist())
            for fi, fc in enumerate(facet_arrays):
                out_facets[fc].extend([str(key[fi])] * gx.size)
            if color_cats is not None:
                out_color.extend([str(key[len(facet_arrays)])] * gx.size)
            if group_cats is not None:
                out_group.extend([str(key[len(facet_arrays) + 1])] * gx.size)

    y_col_name = "__plotato_density__"
    kde_table: dict[str, Any] = {
        x_col: np.asarray(out_x, dtype=np.float64),
        y_col_name: np.asarray(out_y, dtype=np.float64),
    }
    for fc, vals in out_facets.items():
        kde_table[fc] = vals
    if color_col and color_cats is not None:
        kde_table[color_col] = out_color
    if group_col and group_cats is not None:
        kde_table[group_col] = out_group

    compiled_spec = plot.to_spec_dict()
    compiled_spec["aes"]["x"] = x_col
    compiled_spec["aes"]["y"] = y_col_name
    if color_col:
        compiled_spec["aes"]["color"] = color_col
    if "ylabel" not in compiled_spec["labels"]:
        compiled_spec["labels"]["ylabel"] = "Density"

    # Keep any existing h_line / v_line layers alongside the compiled area layer.
    existing_ref_layers = list(compiled_spec["layers"])
    compiled_spec["layers"] = [
        {
            k: v
            for k, v in {
                "geom": "area",
                "position": "identity",
                "alpha": first_dl.get("alpha", 0.35),
                "color": first_dl.get("color"),
                "outline": bool(first_dl.get("outline", True)),
                "label": first_dl.get("label"),
            }.items()
            if v is not None
        }
    ] + existing_ref_layers
    return compiled_spec, kde_table


def _overlay_density_layers(plot: Grammar, fig: Figure | _FigureMixinHost) -> None:
    """Overlay `geom_density` KDE curves onto a compiled `Figure` containing other layers."""
    cols = _extract_columns_dict(plot._data)
    spec = plot.to_spec_dict()
    base_aes = spec["aes"]
    facet = spec["facet"]

    # Determine panel row index lists matching Rust's facet layout order.
    first_dl = plot._density_layers[0]
    first_aes = {**base_aes, **(first_dl.get("aes") or {})}
    x_col = first_aes.get("x")
    if not x_col or x_col not in cols:
        return
    x_vals_all = _column_to_float_array(cols[x_col])
    n_rows = len(x_vals_all)

    panel_rows_list: list[list[int]] = []
    if facet.get("kind") == "wrap" and facet.get("by") in cols:
        fcats = _column_to_categories(cols[facet["by"]])
        levels = list(
            facet.get("order") or dict.fromkeys(c for c in fcats if c is not None)
        )
        for lvl in levels:
            panel_rows_list.append([i for i, c in enumerate(fcats) if c == lvl])
    elif facet.get("kind") == "grid":
        rcol = facet.get("rows")
        ccol = facet.get("cols")
        rcats = _column_to_categories(cols[rcol]) if rcol and rcol in cols else None
        ccats = _column_to_categories(cols[ccol]) if ccol and ccol in cols else None
        r_levels = (
            list(
                facet.get("row_order")
                or dict.fromkeys(c for c in rcats if c is not None)
            )
            if rcats is not None
            else [None]
        )
        c_levels = (
            list(
                facet.get("col_order")
                or dict.fromkeys(c for c in ccats if c is not None)
            )
            if ccats is not None
            else [None]
        )
        for rl in r_levels:
            for cl in c_levels:
                idxs = [
                    i
                    for i in range(n_rows)
                    if (rcats is None or rcats[i] == rl)
                    and (ccats is None or ccats[i] == cl)
                ]
                panel_rows_list.append(idxs)
    else:
        panel_rows_list = [list(range(n_rows))]

    axes_list = list(fig.axes)
    for dl in plot._density_layers:
        eff_aes = {**base_aes, **(dl.get("aes") or {})}
        xc = eff_aes.get("x")
        if not xc or xc not in cols:
            continue
        x_vals = _column_to_float_array(cols[xc])
        color_col = eff_aes.get("color")
        c_cats = (
            _column_to_categories(cols[color_col])
            if color_col and color_col in cols
            else None
        )
        c_levels = (
            list(dict.fromkeys(c for c in c_cats if c is not None))
            if c_cats is not None
            else [None]
        )
        bw_adjust = float(dl.get("bw_adjust", 1.0))
        n_points = int(dl.get("n_points", 200))
        alpha = float(dl.get("alpha", 0.35)) if dl.get("alpha") is not None else 0.35
        fixed_color = dl.get("color")
        outline = bool(dl.get("outline", True))
        raw_lw = dl.get("linewidth")
        lw = float(raw_lw) if raw_lw is not None else 1.5

        for ax, p_rows in zip(axes_list, panel_rows_list):
            if not p_rows:
                continue
            for gi, lvl in enumerate(c_levels):
                idxs = (
                    p_rows
                    if lvl is None or c_cats is None
                    else [i for i in p_rows if c_cats[i] == lvl]
                )
                if not idxs:
                    continue
                gx, gy = _compute_gaussian_kde(
                    x_vals[idxs], bw_adjust=bw_adjust, n_points=n_points
                )
                if gx.size < 2:
                    continue
                col_kw = fixed_color if fixed_color is not None else f"C{gi}"
                ax.fill_between(gx, 0.0, gy, color=col_kw, alpha=alpha)
                if outline:
                    ax.plot(gx, gy, color=col_kw, linewidth=lw)
