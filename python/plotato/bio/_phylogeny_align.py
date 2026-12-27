"""Tip metadata and feature-matrix alignment utilities for phylogenetic trees."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data import _get_column, _is_pandas_dataframe, _to_numpy_1d
from ._common import (
    is_missing,
    is_pandas_series,
    is_tabular,
    pick_col,
    table_columns,
    unwrap_container,
)
from ._phylogeny_tree import _normalize_tip_names

_TIP_COL_CANDIDATES = (
    "tip",
    "tips",
    "taxon",
    "taxa",
    "species",
    "name",
    "label",
    "id",
)


def _extract_tip_index_and_column_names(
    data: Any, tip_col: str | None
) -> tuple[list[str] | None, list[str]]:
    cols = table_columns(data)
    resolved_tip_col = tip_col
    if resolved_tip_col is None and (
        not _is_pandas_dataframe(data)
        or (
            getattr(data.index, "name", None) is None
            and type(data.index).__name__ == "RangeIndex"
        )
    ):
        resolved_tip_col = pick_col(cols, _TIP_COL_CANDIDATES, case_insensitive=False)

    if resolved_tip_col is not None:
        if resolved_tip_col not in cols:
            raise KeyError(f"tip column {resolved_tip_col!r} not found in {cols!r}")
        raw_tips = _to_numpy_1d(_get_column(data, resolved_tip_col)).tolist()
        return (
            ["" if is_missing(v) else str(v) for v in raw_tips],
            [c for c in cols if c != resolved_tip_col],
        )
    if _is_pandas_dataframe(data):
        return [str(v) for v in data.index.tolist()], cols
    return None, cols


def _unpack_tip_coords(
    tip_coords: Mapping[str, tuple[float, float]],
) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
    ordered_tips = list(tip_coords.keys())
    xs = np.asarray([float(tip_coords[t][0]) for t in ordered_tips], dtype=np.float64)
    ys = np.asarray([float(tip_coords[t][1]) for t in ordered_tips], dtype=np.float64)
    return ordered_tips, xs, ys


def _resolve_row_tips(
    row_tips: list[str] | None,
    tips: Sequence[str] | NDArray[Any] | None,
    n_rows: int,
    ordered_tips: list[str],
    *,
    source_desc: str,
) -> list[str]:
    if row_tips is not None:
        return row_tips
    if tips is not None:
        tip_list = _normalize_tip_names(tips)
        if len(tip_list) != n_rows:
            raise ValueError(
                f"tips length ({len(tip_list)}) must match {source_desc} ({n_rows})"
            )
        return tip_list
    if n_rows == len(ordered_tips):
        return ordered_tips
    raise ValueError(
        f"Could not infer tip names ({source_desc}={n_rows}, tips={len(ordered_tips)}); "
        "specify tip_col or tips"
    )


def align_tip_values(
    tip_coords: Mapping[str, tuple[float, float]],
    values: Any,
    *,
    tips: Sequence[str] | NDArray[Any] | None = None,
    tip_col: str | None = None,
    value_col: str | None = None,
    fill_value: Any = float("nan"),
) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64], NDArray[Any]]:
    """Align a 1D NumPy/Pandas/Polars metadata vector to ``phylo_tree`` tip coordinates.

    Reorders trait values, genome sizes, or categorical metadata to match the
    exact tip order and ``(x, y)`` coordinates returned by :func:`phylo_tree`,
    filling missing tips with ``fill_value``.

    Parameters
    ----------
    tip_coords : Mapping of str to tuple of (float, float)
        Tip coordinate dictionary returned by :func:`phylo_tree`.
    values : Mapping, pandas.Series, DataFrame, or 1D array-like
        Per-tip metadata supplied as ``{tip: value}``, a pandas Series indexed
        by tip names, a pandas/Polars DataFrame (single value column or selected
        via ``value_col``), or a 1D array aligned with ``tips`` or ``tip_coords``.
    tips : sequence of str or ndarray, optional
        Explicit tip names corresponding to entries in a 1D ``values`` array or
        unindexed DataFrame.
    tip_col : str, optional
        Column name containing tip names when ``values`` is a DataFrame; auto-
        detected from common names (``'tip'``, ``'taxon'``, ``'species'``, etc.)
        when omitted.
    value_col : str, optional
        Value column to extract when ``values`` is a multi-column DataFrame.
    fill_value : Any, default nan
        Fallback value inserted for tree tips absent from ``values`` (for
        example ``float('nan')``, ``0.0``, or ``'Unknown'``).

    Returns
    -------
    tuple of (list of str, ndarray, ndarray, ndarray)
        ``(ordered_tips, xs, ys, aligned_values)`` ready for aligned scatter,
        bar, or bubble overlays beside the tree.

    Raises
    ------
    ValueError
        If ``value_col`` is omitted for a multi-column DataFrame or ``tips``
        length disagrees with ``values``.
    KeyError
        If ``tip_col`` or ``value_col`` is not found in a tabular ``values`` input.

    Examples
    --------
    >>> import plotato as plt
    >>> nwk = "((Human:0.10,Chimp:0.11)99:0.20,(Mouse:0.35,Rat:0.30)95:0.22);"
    >>> fig, ax = plt.subplots()
    >>> coords = plt.bio.phylo_tree(ax, nwk)
    >>> genome_gb = {"Human": 3.1, "Chimp": 3.0, "Mouse": 2.7, "Rat": 2.8}
    >>> tips, xs, ys, vals = plt.bio.align_tip_values(coords, genome_gb)
    >>> assert len(tips) == 4 and vals.shape == (4,)
    """
    ordered_tips, xs, ys = _unpack_tip_coords(tip_coords)
    if not ordered_tips:
        return [], xs, ys, np.empty(0, dtype=np.float64)

    values = unwrap_container(values, unwrap_pint=False)
    if isinstance(values, Mapping):
        lookup = {str(k): v for k, v in values.items()}
    elif is_pandas_series(values):
        lookup = dict(
            zip([str(k) for k in values.index.tolist()], _to_numpy_1d(values).tolist())
        )
    elif is_tabular(values):
        row_tips, value_cols = _extract_tip_index_and_column_names(values, tip_col)
        target_col = value_col
        if target_col is None:
            if len(value_cols) == 1:
                target_col = value_cols[0]
            else:
                raise ValueError(
                    f"value_col must be specified when table has multiple columns: {value_cols!r}"
                )
        elif target_col not in table_columns(values):
            raise KeyError(f"value column {target_col!r} not found in table")
        col_vals = _to_numpy_1d(_get_column(values, target_col)).tolist()
        resolved = _resolve_row_tips(
            row_tips, tips, len(col_vals), ordered_tips, source_desc="values length"
        )
        lookup = {t: v for t, v in zip(resolved, col_vals) if t}
    else:
        arr_vals = _to_numpy_1d(values).tolist()
        resolved = _resolve_row_tips(
            None, tips, len(arr_vals), ordered_tips, source_desc="values length"
        )
        lookup = dict(zip(resolved, arr_vals))

    vals = [lookup.get(tip, fill_value) for tip in ordered_tips]
    try:
        aligned: NDArray[Any] = np.asarray(vals, dtype=np.float64)
    except (TypeError, ValueError):
        aligned = np.asarray(vals)
    return ordered_tips, xs, ys, aligned


def align_tip_matrix(
    tip_coords: Mapping[str, tuple[float, float]],
    matrix: Any,
    *,
    tips: Sequence[str] | NDArray[Any] | None = None,
    tip_col: str | None = None,
    value_cols: Sequence[str] | None = None,
    fill_value: float = float("nan"),
) -> tuple[
    list[str],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    list[str],
]:
    """Align a 2D NumPy/Pandas/Polars feature matrix to ``phylo_tree`` tip coordinates.

    Reorders rows of a numeric feature matrix (such as gene presence/absence or
    expression profiles) to match the exact tip order returned by
    :func:`phylo_tree` so heatmaps or stacked strips align row-for-row with tree tips.

    Parameters
    ----------
    tip_coords : Mapping of str to tuple of (float, float)
        Tip coordinate dictionary returned by :func:`phylo_tree`.
    matrix : 2D ndarray, pandas.DataFrame, or polars.DataFrame
        Numeric feature table of shape ``(n_rows, n_features)`` indexed by tip
        names (via pandas index, ``tip_col``, or ``tips``).
    tips : sequence of str or ndarray, optional
        Explicit row tip names aligned with the rows of ``matrix`` when passing
        a plain NumPy array or unindexed DataFrame.
    tip_col : str, optional
        Column name containing tip names in a DataFrame; auto-detected when omitted.
    value_cols : sequence of str, optional
        Subset and display order of numeric columns to extract from a DataFrame,
        or custom column names when ``matrix`` is a 2D NumPy array.
    fill_value : float, default nan
        Numeric value inserted for tree tips absent from ``matrix``.

    Returns
    -------
    tuple of (list of str, ndarray, ndarray, ndarray, list of str)
        ``(ordered_tips, xs, ys, aligned_matrix, col_names)`` where
        ``aligned_matrix`` has shape ``(len(ordered_tips), len(col_names))``.

    Raises
    ------
    ValueError
        If a non-tabular ``matrix`` is not 2D or row tip alignment cannot be inferred.
    KeyError
        If ``tip_col`` or any name in ``value_cols`` is missing from a DataFrame.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> nwk = "((Human:0.10,Chimp:0.11)99:0.20,(Mouse:0.35,Rat:0.30)95:0.22);"
    >>> fig, ax = plt.subplots()
    >>> coords = plt.bio.phylo_tree(ax, nwk)
    >>> expr = np.array([[2.1, 0.4], [1.9, 0.5], [0.6, 2.4], [0.7, 2.2]])
    >>> tips, xs, ys, aligned, cols = plt.bio.align_tip_matrix(
    ...     coords, expr, tips=["Human", "Chimp", "Mouse", "Rat"], value_cols=["GeneA", "GeneB"]
    ... )
    >>> assert aligned.shape == (4, 2) and cols == ["GeneA", "GeneB"]
    """
    ordered_tips, xs, ys = _unpack_tip_coords(tip_coords)
    if not ordered_tips:
        return [], xs, ys, np.empty((0, 0), dtype=np.float64), []

    matrix = unwrap_container(matrix, unwrap_pint=False)
    if is_tabular(matrix):
        row_tips, default_cols = _extract_tip_index_and_column_names(matrix, tip_col)
        cols = list(value_cols) if value_cols is not None else default_cols
        all_cols = set(table_columns(matrix))
        for c in cols:
            if c not in all_cols:
                raise KeyError(f"column {c!r} not found in table")
        if not cols:
            return (
                ordered_tips,
                xs,
                ys,
                np.empty((len(ordered_tips), 0), dtype=np.float64),
                [],
            )
        mat = np.column_stack(
            [
                np.asarray(_to_numpy_1d(_get_column(matrix, c)), dtype=np.float64)
                for c in cols
            ]
        )
        row_source = _resolve_row_tips(
            row_tips, tips, mat.shape[0], ordered_tips, source_desc="matrix rows"
        )
    else:
        mat = np.asarray(matrix, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(f"matrix must be 2D, got shape {mat.shape}")
        cols = (
            list(value_cols)
            if value_cols is not None
            else [f"col_{i}" for i in range(mat.shape[1])]
        )
        row_source = _resolve_row_tips(
            None, tips, mat.shape[0], ordered_tips, source_desc="matrix rows"
        )

    row_index = {t: i for i, t in enumerate(row_source) if t}
    out = np.full(
        (len(ordered_tips), mat.shape[1]), float(fill_value), dtype=np.float64
    )
    for out_i, tip in enumerate(ordered_tips):
        if (src_i := row_index.get(tip)) is not None:
            out[out_i, :] = mat[src_i, :]
    return ordered_tips, xs, ys, out, cols
