"""Matrix extraction, scaling, result container, and clustering for clustermap."""

from __future__ import annotations

import logging

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .. import _plotato
from ..axes import Axes, Mappable
from ..data import (
    _is_pandas_dataframe,
    _is_polars_dataframe,
    _is_xarray_dataarray,
)
from ..figure import Figure
from ._common import (
    FigureResultMixin,
    unwrap_container,
)

_LOGGER = logging.getLogger("plotato")

# Okabe-Ito extended with Tableau muted accents for categorical annotation tracks.
_DEFAULT_CATEGORY_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14F",
    "#EDC948",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
)

_MISSING_TRACK_COLOR: str = "#D9D9D9"
_NON_EUCLIDEAN_METRIC_ALIASES: frozenset[str] = frozenset(
    {"correlation", "pearson", "corr", "cosine", "cos", "manhattan", "cityblock", "l1"}
)
_WARD_METHOD_ALIASES: frozenset[str] = frozenset({"ward", "ward.d2"})
_AxisSpec = int | Literal["row", "rows", "col", "cols", "column", "columns"]


def _validate_metric_method(metric: str, method: str) -> None:
    """Reject Ward linkage paired with non-Euclidean distance metrics (matching SciPy)."""
    if (
        str(method).strip().lower() in _WARD_METHOD_ALIASES
        and str(metric).strip().lower() in _NON_EUCLIDEAN_METRIC_ALIASES
    ):
        raise ValueError(
            f"method={method!r} (Ward linkage) requires metric='euclidean', got metric={metric!r}. "
            "Use method='average', 'complete', or 'single' for non-Euclidean metrics."
        )


@dataclass
class ClusterGrid(FigureResultMixin):
    """Container returned by :func:`clustermap` holding figure, axes, and cluster orderings.

    Parameters
    ----------
    fig : Figure
        Parent Plotato figure containing the heatmap, dendrograms, and color tracks.
    ax_heatmap : Axes
        Main heatmap axes displaying the clustered matrix ``data2d``.
    ax_row_dendrogram : Axes or None
        Left-side hierarchical row dendrogram axes, or ``None`` when ``row_cluster=False``.
    ax_col_dendrogram : Axes or None
        Top hierarchical column dendrogram axes, or ``None`` when ``col_cluster=False``.
    row_order : list of int
        Permutation of original row indices ordered by the row dendrogram leaves.
    col_order : list of int
        Permutation of original column indices ordered by the column dendrogram leaves.
    mappable : Mappable
        Color-mapped handle referencing the heatmap series for colorbar attachment.
    data : ndarray of float64
        Normalized 2D matrix in original row/column order prior to leaf permutation.
    data2d : ndarray of float64
        Clustered (and masked, if ``mask`` was given) 2D matrix rendered on ``ax_heatmap``.
    row_labels : list of str
        Row tick labels reordered according to ``row_order``.
    col_labels : list of str
        Column tick labels reordered according to ``col_order``.
    ax_row_colors : Axes or None, optional
        Side annotation strip axes for ``row_colors``, or ``None`` if omitted.
    ax_col_colors : Axes or None, optional
        Top annotation strip axes for ``col_colors``, or ``None`` if omitted.
    row_linkage : dict of str to Any or None, optional
        Raw hierarchical clustering linkage output returned by Rust for rows.
    col_linkage : dict of str to Any or None, optional
        Raw hierarchical clustering linkage output returned by Rust for columns.
    row_color_palettes : dict of str to dict, optional
        Mapping from row track name to ``{category: hex_color}`` for categorical tracks.
    col_color_palettes : dict of str to dict, optional
        Mapping from column track name to ``{category: hex_color}`` for categorical tracks.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(14)
    >>> block_a = rng.normal(1.5, 0.5, size=(6, 4))
    >>> block_b = rng.normal(-1.2, 0.5, size=(6, 4))
    >>> mat = np.vstack([np.hstack([block_a, block_b]), np.hstack([block_b, block_a])])
    >>> grid = plt.clustermap(mat, z_score="row", cmap="RdBu_r")
    >>> assert len(grid.row_order) == 12 and len(grid.col_order) == 8
    """

    fig: Figure
    ax_heatmap: Axes
    ax_row_dendrogram: Axes | None
    ax_col_dendrogram: Axes | None
    row_order: list[int]
    col_order: list[int]
    mappable: Mappable
    data: np.ndarray
    data2d: np.ndarray
    row_labels: list[str]
    col_labels: list[str]
    ax_row_colors: Axes | None = None
    ax_col_colors: Axes | None = None
    row_linkage: dict[str, Any] | None = None
    col_linkage: dict[str, Any] | None = None
    row_color_palettes: dict[str, dict[object, str]] = field(default_factory=dict)
    col_color_palettes: dict[str, dict[object, str]] = field(default_factory=dict)


@dataclass
class _ExtractedMatrix:
    values: np.ndarray
    row_labels: list[str]
    col_labels: list[str]
    row_index_keys: list[object] | None
    col_index_keys: list[object] | None
    default_xlabel: str | None
    default_ylabel: str | None


@dataclass
class _ColorTrack:
    name: str | None
    colors: list[str]
    palette: dict[object, str] | None = None


def _is_polars_numeric_dtype(dtype: object) -> bool:
    if dtype is None:
        return False
    is_num = getattr(dtype, "is_numeric", None)
    if callable(is_num):
        try:
            return bool(is_num())
        except (AttributeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_clustermap_data._is_polars_numeric_dtype: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    return str(dtype).startswith(("Int", "UInt", "Float", "Decimal"))


def _extract_2d_matrix(data: Any) -> _ExtractedMatrix:
    """Extract a contiguous float64 2D matrix and labels from NumPy, Pandas, Polars, or xarray."""
    data = unwrap_container(data, unwrap_pint=False)

    if _is_pandas_dataframe(data):
        row_keys, col_keys = list(data.index), list(data.columns)
        try:
            arr = np.asarray(
                data.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64
            )
        except TypeError:
            arr = np.asarray(data.to_numpy(), dtype=np.float64)
        idx_name = getattr(data.index, "name", None)
        col_name = getattr(data.columns, "name", None)
        return _ExtractedMatrix(
            values=np.ascontiguousarray(arr, dtype=np.float64),
            row_labels=[str(v) for v in row_keys],
            col_labels=[str(v) for v in col_keys],
            row_index_keys=row_keys,
            col_index_keys=col_keys,
            default_xlabel=str(col_name) if col_name else None,
            default_ylabel=str(idx_name) if idx_name else None,
        )

    if _is_polars_dataframe(data):
        cols = list(data.columns)
        if not cols:
            raise ValueError("clustermap data DataFrame has no columns")
        numeric_flags = [
            _is_polars_numeric_dtype(data.get_column(c).dtype) for c in cols
        ]
        if len(cols) >= 2 and (not numeric_flags[0]) and all(numeric_flags[1:]):
            id_col = cols[0]
            raw_ids = data.get_column(id_col).to_list()
            row_keys, row_labels = list(raw_ids), [str(v) for v in raw_ids]
            default_ylabel = str(id_col) or None
            val_cols, numeric_df = cols[1:], data.select(cols[1:])
        elif all(numeric_flags):
            val_cols, numeric_df = cols, data
            row_keys, default_ylabel = None, None
            row_labels = [str(i) for i in range(int(data.height))]
        else:
            bad = [c for c, ok in zip(cols, numeric_flags) if not ok]
            raise ValueError(
                "Polars DataFrame for clustermap must contain numeric columns "
                f"(or a single leading label column plus numeric columns); non-numeric columns: {bad}"
            )
        return _ExtractedMatrix(
            values=np.ascontiguousarray(numeric_df.to_numpy(), dtype=np.float64),
            row_labels=row_labels,
            col_labels=[str(c) for c in val_cols],
            row_index_keys=row_keys,
            col_index_keys=list(val_cols),
            default_xlabel=None,
            default_ylabel=default_ylabel,
        )

    if _is_xarray_dataarray(data):
        arr = np.asarray(data.values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"clustermap expects a 2D xarray DataArray, got {arr.ndim}D with shape {arr.shape}"
            )
        dims = tuple(getattr(data, "dims", ()))
        coords = getattr(data, "coords", {})
        nrows_xr, ncols_xr = arr.shape
        row_keys = col_keys = None
        default_xlabel = default_ylabel = None
        if len(dims) >= 2:
            dim_y, dim_x = str(dims[0]), str(dims[1])
            row_keys = (
                list(np.asarray(coords[dim_y].values).ravel())
                if dim_y in coords
                else None
            )
            col_keys = (
                list(np.asarray(coords[dim_x].values).ravel())
                if dim_x in coords
                else None
            )
            default_ylabel, default_xlabel = dim_y or None, dim_x or None
        row_labels = (
            [str(v) for v in row_keys]
            if row_keys is not None and len(row_keys) == nrows_xr
            else [str(i) for i in range(nrows_xr)]
        )
        col_labels = (
            [str(v) for v in col_keys]
            if col_keys is not None and len(col_keys) == ncols_xr
            else [str(j) for j in range(ncols_xr)]
        )
        return _ExtractedMatrix(
            values=np.ascontiguousarray(arr, dtype=np.float64),
            row_labels=row_labels,
            col_labels=col_labels,
            row_index_keys=row_keys,
            col_index_keys=col_keys,
            default_xlabel=default_xlabel,
            default_ylabel=default_ylabel,
        )

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"clustermap expects a 2D matrix, got {arr.ndim}D array with shape {arr.shape}"
        )
    nrows, ncols = arr.shape
    return _ExtractedMatrix(
        values=np.ascontiguousarray(arr, dtype=np.float64),
        row_labels=[str(i) for i in range(nrows)],
        col_labels=[str(j) for j in range(ncols)],
        row_index_keys=None,
        col_index_keys=None,
        default_xlabel=None,
        default_ylabel=None,
    )


def _normalize_axis_spec(axis: _AxisSpec, param_name: str) -> int:
    if isinstance(axis, bool):
        raise ValueError(  # noqa: TRY004
            f"{param_name} must be 0/'row' or 1/'col', got boolean {axis!r}"
        )
    if isinstance(axis, (int, np.integer)):
        iv = int(axis)
        if iv in (0, 1):
            return iv
        raise ValueError(f"{param_name} must be 0 (rows) or 1 (columns), got {iv}")
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key in ("0", "row", "rows", "index"):
            return 0
        if key in ("1", "col", "cols", "column", "columns"):
            return 1
    raise ValueError(f"{param_name} must be 0/'row' or 1/'col', got {axis!r}")


def _scale_along_axis(
    values: np.ndarray,
    axis: int,
    *,
    mode: Literal["zscore", "minmax"],
) -> np.ndarray:
    """Scale rows (axis=0) or columns (axis=1) while excluding non-finite entries."""
    clean = np.where(np.isfinite(values), values, np.nan)
    reduce_axis = 1 if axis == 0 else 0
    finite_mask = np.isfinite(clean)

    if mode == "zscore":
        counts = np.sum(finite_mask, axis=reduce_axis, keepdims=True)
        sums = np.sum(
            np.where(finite_mask, clean, 0.0), axis=reduce_axis, keepdims=True
        )
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        centered = np.where(finite_mask, clean - means, 0.0)
        sq_sum = np.sum(centered * centered, axis=reduce_axis, keepdims=True)
        stds = np.sqrt(
            np.divide(sq_sum, counts, out=np.zeros_like(sq_sum), where=counts > 0)
        )
        valid_denom = np.isfinite(stds) & (stds > 0.0)
        result = np.divide(
            centered, stds, out=np.zeros_like(centered), where=valid_denom
        )
    else:
        has_any = np.any(finite_mask, axis=reduce_axis, keepdims=True)
        mins = np.where(
            has_any,
            np.min(
                np.where(finite_mask, clean, np.inf), axis=reduce_axis, keepdims=True
            ),
            0.0,
        )
        maxs = np.where(
            has_any,
            np.max(
                np.where(finite_mask, clean, -np.inf), axis=reduce_axis, keepdims=True
            ),
            0.0,
        )
        spans = maxs - mins
        valid_denom = np.isfinite(spans) & (spans > 0.0)
        result = np.divide(
            np.where(finite_mask, clean - mins, 0.0),
            spans,
            out=np.zeros_like(clean),
            where=valid_denom,
        )

    return np.ascontiguousarray(np.where(finite_mask, result, np.nan), dtype=np.float64)


def hierarchical_cluster(
    data: object,
    *,
    metric: str = "euclidean",
    method: str = "ward",
) -> dict[str, object]:
    """Run pure-Rust hierarchical agglomerative clustering on a 2D observation matrix.

    Computes pairwise distances across rows using ``metric``, merges clusters via
    Lance-Williams linkage ``method``, and returns leaf ordering and dendrogram
    branch coordinates suitable for downstream clustering or reordering.

    Parameters
    ----------
    data : 2D ndarray, pandas.DataFrame, polars.DataFrame, or xarray.DataArray
        Numeric 2D matrix of shape ``(n_observations, n_features)``. For pandas
        or Polars DataFrames, numeric columns are extracted automatically (with a
        single leading non-numeric Polars ID column stripped automatically).
    metric : str, default 'euclidean'
        Pairwise row distance metric supported by the Rust clustering engine
        (for example ``'euclidean'``, ``'correlation'``/``'pearson'``,
        ``'cosine'``, or ``'manhattan'``/``'cityblock'``).
    method : str, default 'ward'
        Agglomerative linkage criterion (``'ward'``, ``'average'``,
        ``'complete'``, or ``'single'``). ``'ward'`` requires
        ``metric='euclidean'``.

    Returns
    -------
    dict of str to Any
        Dictionary containing ``leaf_order`` (list of int row indices),
        linkage merge tree metadata, and dendrogram coordinates.

    Raises
    ------
    ValueError
        If ``method='ward'`` is combined with a non-Euclidean ``metric``, or if
        ``data`` cannot be coerced to a 2D float64 matrix.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(3)
    >>> expr = np.vstack([
    ...     rng.normal(loc=2.0, scale=0.4, size=(5, 6)),
    ...     rng.normal(loc=-1.8, scale=0.4, size=(5, 6)),
    ... ])
    >>> res = plt.bio.hierarchical_cluster(expr, metric="euclidean", method="ward")
    >>> assert sorted(res["leaf_order"]) == list(range(10))
    """
    _validate_metric_method(metric, method)
    extracted = _extract_2d_matrix(data)
    return dict(
        _plotato.hierarchical_cluster_py(
            extracted.values, metric=str(metric), method=str(method)
        )
    )
