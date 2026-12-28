"""Declarative DataFrame faceting (`facet` and `FacetGrid`) for Plotato.

Provides a zero-boilerplate, backend-agnostic faceting API inspired by seaborn's
``FacetGrid``/``relplot``/``catplot``/``displot`` and ggplot2's
``facet_wrap``/``facet_grid``, built directly on Plotato's UltraPlot-first grid
layout and Rust rendering engine.

Works natively across every tabular backend supported by :mod:`plotato.data`
(``dict`` of arrays, ``pandas``, ``polars``, ``pyarrow``, ``duckdb``,
``narwhals``, and ``xarray.Dataset`` / ``xarray.DataArray``) with zero required
dependencies beyond NumPy.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from ._typing import ArrayLike, DataContainer

import numpy as np

from . import colors as _colors
from . import data as _data
from ._facet_extract import _DATA_BEARING_KWARGS as _DATA_BEARING_KWARGS
from ._facet_extract import _FIGURE_FORMAT_KEYS as _FIGURE_FORMAT_KEYS
from ._facet_extract import _KIND_ALIASES as _KIND_ALIASES
from ._facet_extract import _KINDS_1D_DIST as _KINDS_1D_DIST
from ._facet_extract import _KINDS_CAT_DIST as _KINDS_CAT_DIST
from ._facet_extract import _KINDS_REQUIRE_XY as _KINDS_REQUIRE_XY
from ._facet_extract import _LEGEND_KIND_MAP as _LEGEND_KIND_MAP
from ._facet_extract import _NA_LABEL as _NA_LABEL
from ._facet_extract import _T_CRIT_95 as _T_CRIT_95
from ._facet_extract import _VALID_LEGEND_LOCS as _VALID_LEGEND_LOCS
from ._facet_extract import SUPPORTED_KINDS as SUPPORTED_KINDS
from ._facet_extract import _category_key as _category_key
from ._facet_extract import _extract_table as _extract_table
from ._facet_extract import _extract_xarray_dataarray as _extract_xarray_dataarray
from ._facet_extract import _extract_xarray_dataset as _extract_xarray_dataset
from ._facet_extract import _is_column_key as _is_column_key
from ._facet_extract import _is_missing_scalar as _is_missing_scalar
from ._facet_extract import _iter_array_values as _iter_array_values
from ._facet_extract import _LazyXarraySubset as _LazyXarraySubset
from ._facet_extract import _missing_mask as _missing_mask
from ._facet_extract import _normalize_1d_array as _normalize_1d_array
from ._facet_extract import _to_numeric_plot_array as _to_numeric_plot_array
from ._facet_extract import _to_python_scalar as _to_python_scalar
from ._facet_extract import _unwrap_data as _unwrap_data
from ._facet_extract import _validate_column_lengths as _validate_column_lengths
from ._facet_grid_core import _FacetGridCoreMixin as _FacetGridCoreMixin
from ._facet_grid_export import _FacetGridExportMixin as _FacetGridExportMixin
from ._facet_grid_map import _FacetGridMapMixin as _FacetGridMapMixin
from ._facet_grid_style import _FacetGridStyleMixin as _FacetGridStyleMixin
from ._facet_helpers import _callable_accepts as _callable_accepts
from ._facet_helpers import _format_abc_label as _format_abc_label
from ._facet_helpers import _index_groups as _index_groups
from ._facet_helpers import _index_to_letters as _index_to_letters
from ._facet_helpers import _is_bound_axes_method as _is_bound_axes_method
from ._facet_helpers import _is_unbound_axes_method as _is_unbound_axes_method
from ._facet_helpers import _ordered_unique_levels as _ordered_unique_levels
from ._facet_helpers import _resolve_hue_palette as _resolve_hue_palette
from ._facet_helpers import _share_is_disabled as _share_is_disabled
from ._facet_helpers import _t_critical_95 as _t_critical_95
from ._facet_subsets import _apply_category_ticks as _apply_category_ticks
from ._facet_subsets import _datetime_step_seconds as _datetime_step_seconds
from ._facet_subsets import _encode_axis_values as _encode_axis_values
from ._facet_subsets import _global_categories as _global_categories
from ._facet_subsets import _plot_bar_or_barh as _plot_bar_or_barh
from ._facet_subsets import _plot_categorical_dist as _plot_categorical_dist
from ._facet_subsets import _plot_ecdf_subset as _plot_ecdf_subset
from ._facet_subsets import _plot_reg_subset as _plot_reg_subset
from .rc import rc


class FacetGrid(
    _FacetGridCoreMixin, _FacetGridMapMixin, _FacetGridStyleMixin, _FacetGridExportMixin
):
    """Multi-panel figure grid that maps tabular subsets onto Plotato ``Axes``.

    Parameters
    ----------
    data : Mapping, pandas.DataFrame, polars.DataFrame, pyarrow.Table, duckdb relation, narwhals.DataFrame, xarray.Dataset, or xarray.DataArray
        Tidy (long-form) tabular data source.
    row, col, hue : str, optional
        Column names defining grid rows, grid columns, and color-coded subsets.
    col_wrap : int, optional
        Wrap the column facet variable at this width to form a multi-row grid.
        Cannot be combined with ``row``.
    row_order, col_order, hue_order : sequence, optional
        Explicit ordering of levels for the corresponding variable. Defaults to
        order of first appearance.
    palette, cycle : str, Cycle, Colormap, sequence, or mapping, optional
        Color palette for ``hue`` levels. Uses ``rc["cycle"]`` by default.
    share, sharex, sharey : bool, int, or {"row", "col", "all", "none"}, optional
        Axis sharing configuration forwarded to :func:`plotato.subplots`.
        Defaults to ``share=True``.
    margin_titles : bool, default False
        When ``True``, display column titles along the top margin and row titles
        along the right margin using Plotato's native grid super-labels instead
        of repeating ``row | col`` titles above every panel.
    dropna : bool, default True
        Drop missing values (``NaN``, ``None``, ``NaT``, ``pd.NA``) from facet
        and hue levels and plotted variables. When ``False``, missing facet or
        hue values are grouped into a ``"NaN"`` level.
    abc : bool or str, default False
        Panel lettering style (e.g. ``True``, ``"a."``, ``"(a)"``). Applied only
        to active facet panels (never to hidden trailing cells).
    suptitle : str, optional
        Optional figure-level super-title.
    figsize : tuple of (width, height), optional
        Explicit figure size (inches or Plotato unit strings).
    refwidth, axwidth, axheight : float or str, optional
        Per-panel reference width or height forwarded to :func:`plotato.subplots`.
    aspect : float, optional
        Panel aspect ratio (width / height) forwarded to :func:`plotato.subplots`.
    subplot_kw : dict of str to Any, optional
        Optional subplot creation keyword overrides forwarded to :func:`plotato.subplots`
        (for example ``{"proj": "polar"}``).
    gridspec_kw : dict of str to Any, optional
        Optional grid geometry overrides (``wspace``, ``hspace``, ``width_ratios``,
        ``height_ratios``) forwarded to :func:`plotato.subplots`.
    _preextracted : tuple, optional
        Internal pre-extracted ``(columns, n_rows, raw_data)`` tuple supplied by
        :func:`facet` to avoid re-scanning streaming tabular sources.
    **figure_kwargs : Any
        Additional figure creation options (``dpi``, ``theme``, ``facecolor``, ``backend``)
        forwarded to :func:`plotato.subplots`.
    """


def facet(
    data: ArrayLike | DataContainer,
    *,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    col: str | None = None,
    row: str | None = None,
    kind: str = "scatter",
    col_wrap: int | None = None,
    row_order: Sequence[Any] | None = None,
    col_order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    palette: Any = None,
    share: bool | int | str | None = True,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    legend: bool = True,
    legend_loc: str = "r",
    legend_title: str | None = None,
    title_template: str | None = None,
    margin_titles: bool = False,
    dropna: bool = True,
    abc: bool | str = False,
    suptitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    refwidth: float | str | None = None,
    axwidth: float | str | None = None,
    aspect: float | None = None,
    figsize: tuple[Any, Any] | None = None,
    **plot_kwargs: Any,
) -> FacetGrid:
    """Create a declarative multi-panel faceted plot directly from tabular data.

    Works across ``dict`` of arrays, ``pandas.DataFrame``, ``polars.DataFrame``,
    ``pyarrow.Table``, ``duckdb`` relations, ``narwhals.DataFrame``, and
    ``xarray.Dataset`` / ``xarray.DataArray`` with consistent ``hue`` colors and
    a single shared figure-level legend.

    Parameters
    ----------
    data : Mapping, pandas.DataFrame, polars.DataFrame, pyarrow.Table, duckdb relation, narwhals.DataFrame, or xarray object
        Tidy (long-form) tabular dataset providing columns referenced by ``x``, ``y``,
        ``hue``, ``col``, and ``row``.
    x : str, optional
        Column name mapped to the horizontal x-axis.
    y : str, optional
        Column name mapped to the vertical y-axis.
    hue : str, optional
        Column name mapped to consistent colors across every facet panel.
    col : str, optional
        Column name defining horizontal grid facet columns.
    row : str, optional
        Column name defining vertical grid facet rows.
    kind : str, default "scatter"
        Plot geometry. Supported kinds: ``"scatter"``, ``"line"``/``"plot"``,
        ``"bar"``, ``"barh"``, ``"hist"``, ``"kde"``, ``"box"``/``"boxplot"``,
        ``"violin"``/``"violinplot"``, ``"strip"``/``"stripplot"``, ``"ecdf"``,
        ``"hexbin"``, ``"reg"``/``"regplot"``, ``"area"``, ``"step"``,
        ``"stem"``.
    col_wrap : int, optional
        Wrap column facets after this many panels per row. Cannot be used with
        ``row``.
    row_order : sequence of Any, optional
        Explicit level ordering for the ``row`` facet dimension.
    col_order : sequence of Any, optional
        Explicit level ordering for the ``col`` facet dimension.
    hue_order : sequence of Any, optional
        Explicit level ordering for the ``hue`` color dimension.
    palette : str, Cycle, Colormap, sequence, or mapping, optional
        Color palette (name, :class:`Cycle`, :class:`Colormap`, sequence of colors,
        or ``{level: color}`` dict) applied to ``hue`` levels.
    share : bool, int, or {"row", "col", "all", "none"}, optional
        Unified axis sharing mode across rows and columns (defaults to ``True``).
    sharex : bool, int, or {"row", "col", "all", "none"}, optional
        Horizontal axis sharing override.
    sharey : bool, int, or {"row", "col", "all", "none"}, optional
        Vertical axis sharing override.
    legend : bool, default True
        Whether to add a single shared figure-level legend when ``hue`` is set.
    legend_loc : str, default "r"
        Location for the shared figure-level legend (e.g. ``"r"``, ``"b"``).
    legend_title : str, optional
        Custom title for the shared legend (defaults to ``hue``).
    title_template : str, optional
        Custom facet title template supporting ``{row_var}``, ``{row_name}``,
        ``{col_var}``, and ``{col_name}``.
    margin_titles : bool, default False
        Place row and column titles on the outer margins instead of above every
        panel.
    dropna : bool, default True
        Drop missing values from facet/hue levels and plotted data.
    abc : bool or str, default False
        Panel lettering style (e.g. ``True``, ``"a."``, ``"(a)"``).
    suptitle : str, optional
        Figure super-title.
    xlabel : str, optional
        Custom outer x-axis label (defaults to ``x`` or distribution summary label).
    ylabel : str, optional
        Custom outer y-axis label (defaults to ``y`` or ``"Count"``/``"Density"``).
    refwidth : float or str, optional
        Target reference panel width in inches or unit string.
    axwidth : float or str, optional
        UltraPlot alias for ``refwidth``.
    aspect : float, optional
        Target panel aspect ratio (width / height).
    figsize : tuple of (width, height), optional
        Explicit overall figure size in inches or unit strings.
    **plot_kwargs : Any
        Extra keyword arguments forwarded to the underlying ``Axes`` plotting
        method.

    Returns
    -------
    FacetGrid
        The constructed and populated :class:`FacetGrid`.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(23)
    >>> x = np.linspace(0.0, 6.0, 30)
    >>> data = {
    ...     "time": np.tile(x, 4),
    ...     "signal": np.concatenate([
    ...         np.exp(-0.2 * x) + 0.05 * rng.normal(size=30),
    ...         np.exp(-0.5 * x) + 0.05 * rng.normal(size=30),
    ...         np.exp(-0.3 * x) + 0.05 * rng.normal(size=30),
    ...         np.exp(-0.8 * x) + 0.05 * rng.normal(size=30),
    ...     ]),
    ...     "condition": (["Baseline"] * 30 + ["Inhibited"] * 30) * 2,
    ...     "tissue": ["Liver"] * 60 + ["Kidney"] * 60,
    ... }
    >>> g = plt.facet(
    ...     data,
    ...     x="time",
    ...     y="signal",
    ...     hue="condition",
    ...     col="tissue",
    ...     kind="line",
    ...     xlabel="Time ($t$, h)",
    ...     ylabel="Concentration ($C$)",
    ...     abc="a.",
    ... )
    >>> svg = g.to_svg()
    >>> assert "<svg" in svg
    """
    if not isinstance(kind, str) or kind.strip().lower() not in _KIND_ALIASES:
        supported_str = ", ".join(repr(k) for k in SUPPORTED_KINDS)
        raise ValueError(
            f"Unknown facet `kind={kind!r}`. Supported kinds: {supported_str}."
        )
    canon_kind = _KIND_ALIASES[kind.strip().lower()]

    # Validate required x/y columns for the chosen kind.
    if canon_kind in _KINDS_REQUIRE_XY:
        if x is None or y is None:
            raise ValueError(
                f"Facet kind={kind!r} requires both `x` and `y` column names."
            )
    elif canon_kind in _KINDS_1D_DIST:
        if x is None and y is None:
            raise ValueError(
                f"Facet kind={kind!r} requires at least `x` or `y` column name."
            )
        if x is not None and y is not None:
            raise ValueError(
                f"Facet kind={kind!r} is a 1D distribution plot and accepts either "
                "`x` or `y`, not both."
            )
    elif canon_kind in _KINDS_CAT_DIST and x is None and y is None:
        raise ValueError(
            f"Facet kind={kind!r} requires at least `x` or `y` column name."
        )

    # Validate hue encoding conflicts.
    if canon_kind == "hexbin" and hue is not None:
        raise ValueError(
            "Facet kind='hexbin' does not support `hue` (bin density is encoded via "
            "colormap); use `col`/`row` faceting instead."
        )
    if hue is not None and ("color" in plot_kwargs or "c" in plot_kwargs):
        raise ValueError(
            "Cannot specify explicit `color`/`c` together with `hue`; use `palette` "
            "to customize hue colors."
        )

    # Materialize/validate data ONCE (critical for DuckDB sequences/relations & exact xarray scoping).
    required_data_cols = [c for c in (x, y, hue, col, row) if c is not None]
    raw_unwrapped = _unwrap_data(data)
    if _data._is_xarray_dataset(raw_unwrapped):
        preextracted = _extract_xarray_dataset(
            raw_unwrapped, required_data_cols, exact=True
        )
    else:
        preextracted = _extract_table(data, required_cols=required_data_cols)

    # Build the FacetGrid shell reusing the validated table.
    grid = FacetGrid(
        data,
        row=row,
        col=col,
        hue=hue,
        col_wrap=col_wrap,
        row_order=row_order,
        col_order=col_order,
        hue_order=hue_order,
        palette=palette,
        share=share,
        sharex=sharex,
        sharey=sharey,
        margin_titles=margin_titles,
        dropna=dropna,
        abc=abc,
        suptitle=suptitle,
        figsize=figsize,
        refwidth=refwidth,
        axwidth=axwidth,
        aspect=aspect,
        _preextracted=preextracted,
    )

    if title_template is not None:
        grid.set_titles(template=title_template)

    # Pre-compute global categorical encodings over active rows so every facet shares tick order.
    active_idx = grid._active_row_indices()
    x_cats = (
        _global_categories(
            grid._columns[x][active_idx] if active_idx.size > 0 else grid._columns[x],
            dropna=dropna,
        )
        if x is not None
        else None
    )
    y_cats = (
        _global_categories(
            grid._columns[y][active_idx] if active_idx.size > 0 else grid._columns[y],
            dropna=dropna,
        )
        if y is not None
        else None
    )

    grid._update_legend_meta(canon_kind, plot_kwargs)
    has_hue = grid.hue_var is not None
    hue_iter: Sequence[Any] = grid.hue_names if has_hue else [None]
    default_color = _colors.get_colors(str(rc["cycle"]), 1)[0]

    # Dispatch plotting by canonical kind.
    if canon_kind in ("box", "violin", "strip"):
        _plot_categorical_dist(
            grid,
            kind=canon_kind,
            x=x,
            y=y,
            x_cats=x_cats,
            y_cats=y_cats,
            plot_kwargs=plot_kwargs,
        )
    elif canon_kind in ("bar", "barh"):
        assert x is not None and y is not None
        _plot_bar_or_barh(
            grid,
            kind=canon_kind,
            x=x,
            y=y,
            x_cats=x_cats,
            y_cats=y_cats,
            plot_kwargs=plot_kwargs,
        )
    elif canon_kind in ("hist", "kde", "ecdf"):
        horizontal = x is None and y is not None
        val_col = y if horizontal else x
        assert val_col is not None
        val_cats = y_cats if horizontal else x_cats

        # For shared histograms without an explicit `range`, compute bounds strictly
        # over surviving active rows (after facet, hue, and val_col dropna filtering).
        global_hist_range: tuple[float, float] | None = None
        if canon_kind == "hist" and "range" not in plot_kwargs:
            surviving = grid._drop_missing_indices(active_idx, [val_col])
            if surviving.size > 0:
                if val_cats is not None:
                    all_vals = _encode_axis_values(
                        grid._columns[val_col][surviving], val_cats
                    )
                else:
                    val_slice = _to_numeric_plot_array(
                        grid._columns[val_col][surviving]
                    )
                    all_vals = np.asarray(
                        _data.to_numeric_or_categorical(val_slice)[0],
                        dtype=np.float64,
                    )
                fin = all_vals[np.isfinite(all_vals)]
                if fin.size > 0:
                    vmin, vmax = float(fin.min()), float(fin.max())
                    if vmin < vmax:
                        global_hist_range = (vmin, vmax)

        for facet_key, ax in grid.axes_map.items():
            for hue_val in hue_iter:
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [val_col])
                if idx.size == 0:
                    continue
                if val_cats is not None:
                    vals = _encode_axis_values(grid._columns[val_col][idx], val_cats)
                else:
                    vals = _to_numeric_plot_array(grid._columns[val_col][idx])
                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else plot_kwargs.get("color", default_color)
                )
                lbl = str(hue_val) if has_hue else None
                kw = dict(plot_kwargs)
                if "color" not in kw and "c" not in kw:
                    kw["color"] = col_color
                if lbl is not None and "label" not in kw:
                    kw["label"] = lbl

                if canon_kind == "hist":
                    if horizontal:
                        kw.setdefault("horizontal", True)
                    if global_hist_range is not None and "range" not in kw:
                        kw["range"] = global_hist_range
                    if has_hue:
                        kw.setdefault("alpha", 0.55)
                    ax.hist(vals, **kw)
                elif canon_kind == "kde":
                    if horizontal:
                        kw.setdefault("horizontal", True)
                    ax.kde(vals, **kw)
                else:
                    _plot_ecdf_subset(
                        ax,
                        vals,
                        horizontal=horizontal,
                        color=col_color,
                        label=lbl,
                        plot_kwargs=plot_kwargs,
                    )

            if val_cats is not None:
                if horizontal:
                    _apply_category_ticks(ax, y_cats=val_cats)
                else:
                    _apply_category_ticks(ax, x_cats=val_cats)
    else:
        # 2D relational kinds: scatter, line, area, step, stem, hexbin, reg.
        assert x is not None and y is not None
        for facet_key, ax in grid.axes_map.items():
            for hue_val in hue_iter:
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [x, y])
                if idx.size == 0:
                    continue
                sx = _encode_axis_values(grid._columns[x][idx], x_cats)
                sy = _encode_axis_values(grid._columns[y][idx], y_cats)
                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else plot_kwargs.get("color", default_color)
                )
                lbl = str(hue_val) if has_hue else None

                if canon_kind == "reg":
                    _plot_reg_subset(
                        ax,
                        sx,
                        sy,
                        color=col_color,
                        label=lbl,
                        plot_kwargs=plot_kwargs,
                    )
                    continue

                if canon_kind == "hexbin":
                    hb_kw = dict(plot_kwargs)
                    if lbl is not None and "label" not in hb_kw:
                        hb_kw["label"] = lbl
                    ax.hexbin(sx, sy, **hb_kw)
                    continue

                kw = dict(plot_kwargs)
                if "color" not in kw and "c" not in kw:
                    kw["color"] = col_color
                if lbl is not None and "label" not in kw:
                    kw["label"] = lbl

                if canon_kind == "scatter":
                    ax.scatter(sx, sy, **kw)
                elif canon_kind == "line":
                    ax.plot(sx, sy, **kw)
                elif canon_kind == "area":
                    if has_hue:
                        kw.setdefault("alpha", 0.35)
                    ax.area(sx, sy, **kw)
                elif canon_kind == "step":
                    ax.step(sx, sy, **kw)
                elif canon_kind == "stem":
                    ax.stem(sx, sy, **kw)

            if x_cats is not None or y_cats is not None:
                _apply_category_ticks(ax, x_cats=x_cats, y_cats=y_cats)

    # Apply smart default axis labels.
    eff_xlabel = xlabel
    eff_ylabel = ylabel
    if eff_xlabel is None:
        if x is not None:
            eff_xlabel = str(x)
        elif canon_kind == "hist":
            eff_xlabel = "Density" if plot_kwargs.get("density") else "Count"
        elif canon_kind == "kde":
            eff_xlabel = "Density"
        elif canon_kind == "ecdf":
            eff_xlabel = "Proportion"
        elif canon_kind in ("box", "violin", "strip") and has_hue:
            eff_xlabel = str(grid.hue_var)

    if eff_ylabel is None:
        if y is not None:
            eff_ylabel = str(y)
        elif canon_kind == "hist":
            eff_ylabel = "Density" if plot_kwargs.get("density") else "Count"
        elif canon_kind == "kde":
            eff_ylabel = "Density"
        elif canon_kind == "ecdf":
            eff_ylabel = "Proportion"
        elif canon_kind in ("box", "violin", "strip") and has_hue:
            eff_ylabel = str(grid.hue_var)

    # When share=False, keep axis labels on every panel; otherwise clear inner redundant labels.
    clear_inner = not (share is False and sharex is None and sharey is None)
    grid.set_axis_labels(x_var=eff_xlabel, y_var=eff_ylabel, clear_inner=clear_inner)

    # Single shared figure-level legend for hue.
    if legend and has_hue:
        grid.add_legend(title=legend_title, loc=legend_loc)

    return grid


__all__ = ["FacetGrid", "facet"]
