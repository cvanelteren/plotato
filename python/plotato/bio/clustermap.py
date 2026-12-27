"""Hierarchically clustered heatmaps (clustermaps) for Plotato.

Builds publication-ready clustered heatmaps using Plotato's ``GridSpec`` layout
engine, pure-Rust Lance-Williams hierarchical agglomerative clustering
(``hierarchical_cluster_py`` and ``FigureHandle.add_dendrogram``), and
pixel-aligned row and column annotation color tracks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .. import _plotato
from ..axes import Axes, Mappable
from ..colors import Colormap, contrasting_text_color, parse_color_rgba, to_hex
from ..data import (
    _is_pandas_dataframe,
    _is_polars_dataframe,
    _is_polars_series,
    _is_xarray_dataarray,
)
from ..figure import Figure, figure
from ..gridspec import GridSpec
from ..patches import Rectangle
from ._common import (
    FigureResultMixin,
    is_missing,
    is_pandas_series,
    unwrap_container,
    validate_finite_scalar,
)

__all__ = [
    "ClusterGrid",
    "clustermap",
    "hierarchical_cluster",
]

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
    row_color_palettes: dict[str, dict[Any, str]] = field(default_factory=dict)
    col_color_palettes: dict[str, dict[Any, str]] = field(default_factory=dict)


@dataclass
class _ExtractedMatrix:
    values: np.ndarray
    row_labels: list[str]
    col_labels: list[str]
    row_index_keys: list[Any] | None
    col_index_keys: list[Any] | None
    default_xlabel: str | None
    default_ylabel: str | None


@dataclass
class _ColorTrack:
    name: str | None
    colors: list[str]
    palette: dict[Any, str] | None = None


def _is_polars_numeric_dtype(dtype: Any) -> bool:
    if dtype is None:
        return False
    is_num = getattr(dtype, "is_numeric", None)
    if callable(is_num):
        try:
            return bool(is_num())
        except Exception:
            pass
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
        raise ValueError(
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


def _render_color_tracks(
    ax: Axes,
    tracks: list[_ColorTrack],
    order: list[int],
    n_items: int,
    edgecolor: str,
    *,
    is_row: bool,
) -> dict[str, dict[Any, str]]:
    """Render aligned row or column color tracks and return categorical palettes."""
    palettes: dict[str, dict[Any, str]] = {}
    n_tracks = len(tracks)
    lw = 0.35 if str(edgecolor).strip().lower() not in ("none", "") else 0.0
    for t_idx, track in enumerate(tracks):
        if track.palette is not None:
            palettes[track.name or f"track_{t_idx}"] = dict(track.palette)
        for disp_idx, orig_idx in enumerate(order):
            xy = (
                (float(t_idx), float(disp_idx) - 0.5)
                if is_row
                else (float(disp_idx) - 0.5, float(t_idx))
            )
            ax.add_patch(
                Rectangle(
                    xy,
                    1.0,
                    1.0,
                    facecolor=track.colors[orig_idx],
                    edgecolor=edgecolor,
                    linewidth=lw,
                )
            )

    has_labels = any(t.name is not None for t in tracks)
    track_ticks = [float(i) + 0.5 for i in range(n_tracks)] if has_labels else []
    track_lbls = [t.name or "" for t in tracks] if has_labels else []
    fmt_kw: dict[str, Any] = {
        "xlim": (0.0, float(n_tracks)) if is_row else (-0.5, float(n_items) - 0.5),
        "ylim": (-0.5, float(n_items) - 0.5) if is_row else (0.0, float(n_tracks)),
        "invert_y": True,
        "xmargin": 0.0,
        "ymargin": 0.0,
        "spines": "none",
        "xgrid": False,
        "ygrid": False,
        "xminor": False,
        "yminor": False,
        "xticks": track_ticks if is_row else [],
        "xticklabels": track_lbls if is_row else [],
        "yticks": [] if is_row else track_ticks,
        "yticklabels": [] if is_row else track_lbls,
    }
    if has_labels and is_row:
        fmt_kw["xrotation"] = 90.0
    elif has_labels:
        fmt_kw["ytickloc"] = "right"
    ax.format(**fmt_kw)
    return palettes


def _coerce_rgb_tuple_to_hex(val: Any) -> str | None:
    if isinstance(val, (str, bytes)) or not isinstance(val, (tuple, list, np.ndarray)):
        return None
    try:
        arr = np.asarray(val, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size not in (3, 4) or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        return None
    if np.max(arr) > 1.0:
        if np.max(arr) <= 255.0:
            arr = arr / 255.0
        else:
            return None
    rgba = (
        float(arr[0]),
        float(arr[1]),
        float(arr[2]),
        float(arr[3]) if arr.size == 4 else 1.0,
    )
    return to_hex(rgba, keep_alpha=arr.size == 4 and rgba[3] < 1.0)


def _try_parse_color(val: Any) -> str | None:
    if is_missing(val):
        return _MISSING_TRACK_COLOR
    rgb_hex = _coerce_rgb_tuple_to_hex(val)
    if rgb_hex is not None:
        return rgb_hex
    if isinstance(val, str) and (s := val.strip()):
        try:
            rgba = parse_color_rgba(s)
            return to_hex(rgba, keep_alpha=rgba[3] < 1.0)
        except Exception:
            return None
    return None


def _coerce_single_color_track(
    raw_values: Sequence[Any],
    expected_len: int,
    name: str | None,
    axis_label: str,
) -> _ColorTrack:
    vals = list(raw_values)
    if len(vals) != expected_len:
        raise ValueError(
            f"{axis_label} track{f' {name!r}' if name else ''} length ({len(vals)}) "
            f"does not match matrix {axis_label.split('_')[0]} count ({expected_len})"
        )

    parsed: list[str] = []
    for v in vals:
        c = _try_parse_color(v)
        if c is None:
            break
        parsed.append(c)
    else:
        return _ColorTrack(name=name, colors=parsed, palette=None)

    palette: dict[Any, str] = {}
    colors_out: list[str] = []
    for v in vals:
        if is_missing(v):
            colors_out.append(_MISSING_TRACK_COLOR)
            continue
        key = v.item() if isinstance(v, np.generic) else v
        if key not in palette:
            palette[key] = _DEFAULT_CATEGORY_PALETTE[
                len(palette) % len(_DEFAULT_CATEGORY_PALETTE)
            ]
        colors_out.append(palette[key])
    return _ColorTrack(name=name, colors=colors_out, palette=palette)


def _align_pandas_by_index(
    obj: Any, index_keys: list[Any] | None, expected_len: int
) -> Any:
    if index_keys is None or not hasattr(obj, "reindex"):
        return obj
    try:
        obj_index = list(obj.index)
        if len(obj_index) == expected_len and obj_index == index_keys:
            return obj
        if set(index_keys).issubset(set(obj_index)):
            return obj.reindex(index_keys)
    except Exception:
        pass
    return obj


def _series_to_track(
    item: Any,
    expected_len: int,
    index_keys: list[Any] | None,
    axis_label: str,
    explicit_name: str | None = None,
) -> _ColorTrack:
    if is_pandas_series(item):
        aligned = _align_pandas_by_index(item, index_keys, expected_len)
        name = explicit_name or (str(aligned.name) if aligned.name else None)
        return _coerce_single_color_track(
            aligned.tolist(), expected_len, name, axis_label
        )
    if _is_polars_series(item):
        name = explicit_name or (
            str(item.name) if getattr(item, "name", None) else None
        )
        return _coerce_single_color_track(
            item.to_list(), expected_len, name, axis_label
        )
    vals = item.tolist() if isinstance(item, np.ndarray) else list(item)
    return _coerce_single_color_track(vals, expected_len, explicit_name, axis_label)


def _parse_color_tracks(
    spec: Any,
    expected_len: int,
    index_keys: list[Any] | None,
    explicit_labels: Sequence[str] | None,
    axis_label: str,
) -> list[_ColorTrack]:
    """Normalize ``row_colors`` or ``col_colors`` into a list of aligned color tracks."""
    if spec is None:
        return []
    spec = unwrap_container(spec, unwrap_pint=False)
    tracks: list[_ColorTrack] = []

    if _is_pandas_dataframe(spec):
        aligned = _align_pandas_by_index(spec, index_keys, expected_len)
        tracks = [
            _coerce_single_color_track(
                aligned[col].tolist(), expected_len, str(col), axis_label
            )
            for col in aligned.columns
        ]
    elif is_pandas_series(spec) or _is_polars_series(spec):
        tracks = [_series_to_track(spec, expected_len, index_keys, axis_label)]
    elif _is_polars_dataframe(spec):
        tracks = [
            _coerce_single_color_track(
                spec.get_column(col).to_list(), expected_len, str(col), axis_label
            )
            for col in spec.columns
        ]
    elif isinstance(spec, Mapping):
        tracks = [
            _series_to_track(v, expected_len, index_keys, axis_label, str(k))
            for k, v in spec.items()
        ]
    elif isinstance(spec, np.ndarray):
        if spec.ndim == 1:
            tracks = [
                _coerce_single_color_track(
                    spec.tolist(), expected_len, None, axis_label
                )
            ]
        elif spec.ndim == 2:
            if (
                spec.shape[0] == expected_len
                and spec.shape[1] in (3, 4)
                and np.issubdtype(spec.dtype, np.number)
            ):
                tracks = [
                    _coerce_single_color_track(
                        [tuple(row) for row in spec], expected_len, None, axis_label
                    )
                ]
            elif spec.shape[0] == expected_len and spec.shape[1] != expected_len:
                tracks = [
                    _coerce_single_color_track(
                        spec[:, t].tolist(), expected_len, None, axis_label
                    )
                    for t in range(spec.shape[1])
                ]
            elif spec.shape[1] == expected_len:
                tracks = [
                    _coerce_single_color_track(
                        spec[t, :].tolist(), expected_len, None, axis_label
                    )
                    for t in range(spec.shape[0])
                ]
            else:
                raise ValueError(
                    f"{axis_label} 2D array with shape {spec.shape} does not match length {expected_len}"
                )
        else:
            raise ValueError(f"{axis_label} must be 1D or 2D, got {spec.ndim}D array")
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        items = list(spec)
        if not items:
            return []
        first = items[0]
        is_multi = (
            is_pandas_series(first)
            or _is_polars_series(first)
            or (
                isinstance(first, (list, tuple, np.ndarray))
                and not (
                    _coerce_rgb_tuple_to_hex(first) is not None
                    and len(items) == expected_len
                )
                and len(first) == expected_len
            )
        )
        tracks = (
            [
                _series_to_track(item, expected_len, index_keys, axis_label)
                for item in items
            ]
            if is_multi
            else [_coerce_single_color_track(items, expected_len, None, axis_label)]
        )
    else:
        raise TypeError(
            f"{axis_label} must be a sequence, mapping, array, Series, or DataFrame; "
            f"got {type(spec).__name__}"
        )

    if explicit_labels is not None:
        label_list = [str(lbl) for lbl in explicit_labels]
        if len(label_list) != len(tracks):
            raise ValueError(
                f"Expected {len(tracks)} track labels for {axis_label}, got {len(label_list)}"
            )
        for track, lbl in zip(tracks, label_list):
            track.name = lbl

    return tracks


def _parse_ratio_pair(
    ratio: float | tuple[float, float], name: str
) -> tuple[float, float]:
    if isinstance(ratio, (tuple, list)):
        if len(ratio) != 2:
            raise ValueError(
                f"{name} must be a float or 2-tuple (row, col), got {ratio!r}"
            )
        r0, r1 = float(ratio[0]), float(ratio[1])
    else:
        r0 = r1 = float(ratio)
    if (not np.isfinite(r0)) or (not np.isfinite(r1)) or r0 <= 0.0 or r1 <= 0.0:
        raise ValueError(f"{name} values must be finite and positive, got {ratio!r}")
    return (r0, r1)


def _resolve_ticks(
    spec: bool | int | Sequence[str] | Literal["auto"],
    default_labels: list[str],
    order: list[int],
    axis_name: str,
    auto_max_ticks: int = 40,
) -> tuple[list[int], list[str]]:
    n = len(order)
    if spec is False:
        return ([], [])
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        custom = [str(v) for v in spec]
        if len(custom) != n:
            raise ValueError(
                f"{axis_name} length ({len(custom)}) must match axis size ({n})"
            )
        return (list(range(n)), [custom[i] for i in order])

    ordered_labels = [default_labels[i] for i in order]
    if spec is True:
        return (list(range(n)), ordered_labels)
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        step = int(spec)
        if step < 1:
            raise ValueError(f"{axis_name} integer step must be >= 1, got {step}")
        idx = list(range(0, n, step))
        return (idx, [ordered_labels[i] for i in idx])
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        if n <= auto_max_ticks:
            return (list(range(n)), ordered_labels)
        step = max(1, int(np.ceil(n / 25.0)))
        idx = list(range(0, n, step))
        return (idx, [ordered_labels[i] for i in idx])
    raise ValueError(
        f"Invalid {axis_name} specification {spec!r}; expected 'auto', bool, int step, or sequence of labels"
    )


def _normalize_signed_zero_text(txt: str) -> str:
    """Strip negative sign from formatted zero strings like '-0.0', '-0.00', '-0', or '-0.0%'."""
    s = txt.strip()
    if len(s) >= 2 and s[0] in ("-", "\u2212"):
        body = s[1:]
        core = body[:-1] if body.endswith("%") else body
        try:
            if float(core) == 0.0:
                return txt.replace(s[0], "", 1)
        except ValueError:
            pass
    return txt


def _make_annot_formatter(eff_fmt: Any) -> Callable[[float], str]:
    """Build a cell-value formatter that prevents signed-zero outputs like '-0.0'."""
    from ..tickers import SimpleFormatter

    default_formatter = (
        SimpleFormatter(precision=2, zerotrim=True) if eff_fmt is None else None
    )

    def _fmt(val: float) -> str:
        v = 0.0 if val == 0.0 else float(val)
        if default_formatter is not None:
            txt = default_formatter(v)
        elif callable(eff_fmt):
            txt = str(eff_fmt(v))
        elif "%" in str(eff_fmt):
            txt = str(eff_fmt) % v
        else:
            txt = format(v, str(eff_fmt))
        return _normalize_signed_zero_text(txt)

    return _fmt


def _annotate_custom_2d(
    ax: Axes,
    labels_2d: np.ndarray,
    values_2d: np.ndarray,
    mappable: Mappable,
    *,
    alpha: float,
    fontsize: float,
    annot_kws: Mapping[str, Any] | None,
    mask_2d: np.ndarray | None = None,
) -> None:
    """Draw user-supplied per-cell string annotations with automatic contrast."""
    kw = dict(annot_kws) if annot_kws is not None else {}
    explicit_color = kw.pop("color", kw.pop("c", None))
    eff_fs = float(kw.pop("fontsize", kw.pop("size", fontsize)))
    eff_ha = str(kw.pop("ha", kw.pop("horizontalalignment", "center")))
    eff_va = str(kw.pop("va", kw.pop("verticalalignment", "center")))

    cm: Colormap | None = None
    if explicit_color is None:
        cm = ax._registered_cmaps.get(mappable.colormap) or Colormap(mappable.colormap)

    vmin, vmax = float(mappable.vmin), float(mappable.vmax)
    span = vmax - vmin
    nrows, ncols = labels_2d.shape
    for r in range(nrows):
        for c in range(ncols):
            if mask_2d is not None and bool(mask_2d[r, c]):
                continue
            raw = labels_2d[r, c]
            if is_missing(raw):
                continue
            txt = _normalize_signed_zero_text(
                str(
                    0.0 if isinstance(raw, (float, np.floating)) and raw == 0.0 else raw
                )
            )
            if not txt:
                continue
            if explicit_color is not None:
                txt_col = explicit_color
            else:
                val = float(values_2d[r, c])
                if cm is not None and np.isfinite(val):
                    t = (
                        (val - vmin) / span
                        if (np.isfinite(span) and span > 0.0)
                        else 0.5
                    )
                    rgba = cm.sample_rgba(float(np.clip(t, 0.0, 1.0)))
                    a_b = max(0.0, min(1.0, float(rgba[3]) * alpha))
                    txt_col = contrasting_text_color(
                        (
                            rgba[0] * a_b + (1.0 - a_b),
                            rgba[1] * a_b + (1.0 - a_b),
                            rgba[2] * a_b + (1.0 - a_b),
                        )
                    )
                else:
                    txt_col = "#111111"
            ax.text(
                float(c),
                float(r),
                txt,
                color=txt_col,
                fontsize=eff_fs,
                ha=eff_ha,
                va=eff_va,
                **kw,
            )


def hierarchical_cluster(
    data: Any,
    *,
    metric: str = "euclidean",
    method: str = "ward",
) -> dict[str, Any]:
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


def clustermap(
    data: Any,
    *,
    metric: str = "euclidean",
    method: str = "ward",
    row_cluster: bool = True,
    col_cluster: bool = True,
    row_colors: Any = None,
    col_colors: Any = None,
    z_score: _AxisSpec | None = None,
    standard_scale: _AxisSpec | None = None,
    cmap: Any = "RdBu_r",
    figsize: tuple[float, float] | None = None,
    center: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    robust: bool = False,
    annot: bool | Any = False,
    fmt: str | None = None,
    annot_fontsize: float = 7.5,
    annot_kws: Mapping[str, Any] | None = None,
    cbar: bool = True,
    cbar_label: str | None = None,
    cbar_loc: str = "r",
    cbar_kw: Mapping[str, Any] | None = None,
    dendrogram_ratio: float | tuple[float, float] = 0.2,
    colors_ratio: float | tuple[float, float] = 0.035,
    wspace: float | None = None,
    hspace: float | None = None,
    dendrogram_color: str | None = None,
    dendrogram_linewidth: float = 1.0,
    xticklabels: bool | int | Sequence[str] | Literal["auto"] = "auto",
    yticklabels: bool | int | Sequence[str] | Literal["auto"] = "auto",
    xlabel: str | None = None,
    ylabel: str | None = None,
    xrotation: float | None = None,
    yrotation: float | None = None,
    title: str | None = None,
    row_color_labels: Sequence[str] | None = None,
    col_color_labels: Sequence[str] | None = None,
    row_color_edgecolor: str = "none",
    col_color_edgecolor: str = "none",
    mask: Any = None,
    norm: Any = None,
    linewidths: float = 0.0,
    linecolor: str = "white",
    theme: str | None = None,
    dpi: float | None = None,
    tree_kws: Mapping[str, Any] | None = None,
    **heatmap_kwargs: Any,
) -> ClusterGrid:
    r"""Plot a hierarchically clustered matrix heatmap with aligned dendrograms and color tracks.

    Clusters rows and/or columns using pure-Rust Lance-Williams agglomerative
    clustering, optionally standardizes rows or columns via z-score or min-max
    scaling, and arranges dendrograms, categorical or color annotation strips,
    and the reordered heatmap in a synchronized :class:`GridSpec` layout.

    Parameters
    ----------
    data : 2D ndarray, pandas.DataFrame, polars.DataFrame, or xarray.DataArray
        Two-dimensional numeric matrix of shape ``(n_rows, n_cols)``. Pandas
        index/column labels, Polars leading string ID columns and column names,
        and xarray dimension coordinates are automatically used for tick labels
        and default axis titles.
    metric : str, default 'euclidean'
        Pairwise distance metric for hierarchical clustering (``'euclidean'``,
        ``'correlation'``/``'pearson'``, ``'cosine'``, ``'manhattan'``/``'cityblock'``).
    method : str, default 'ward'
        Linkage criterion (``'ward'``, ``'average'``, ``'complete'``, or
        ``'single'``). ``'ward'`` requires ``metric='euclidean'``.
    row_cluster : bool, default True
        Whether to hierarchically cluster rows and display the left dendrogram.
    col_cluster : bool, default True
        Whether to hierarchically cluster columns and display the top dendrogram.
    row_colors : sequence, Mapping, pandas.Series, pandas.DataFrame, or None, optional
        One or more side color/category annotation tracks aligned with matrix rows.
        Accepts raw color strings/RGB tuples (length ``n_rows``), categorical labels
        auto-mapped to a colorblind-safe palette, a sequence of tracks, a dict of
        ``{track_name: values}``, or a pandas Series/DataFrame aligned by index.
    col_colors : sequence, Mapping, pandas.Series, pandas.DataFrame, or None, optional
        One or more top color/category annotation tracks aligned with matrix columns,
        accepting the same formats as ``row_colors``.
    z_score : {0, 1, 'row', 'rows', 'col', 'cols', 'column', 'columns'} or None, optional
        Axis along which to apply mean-zero unit-variance z-score standardization
        before clustering. Mutually exclusive with ``standard_scale``.
    standard_scale : {0, 1, 'row', 'rows', 'col', 'cols', 'column', 'columns'} or None, optional
        Axis along which to linearly rescale values to ``[0, 1]`` before
        clustering. Mutually exclusive with ``z_score``.
    cmap : str or Colormap, default 'RdBu_r'
        Colormap name or Plotato :class:`Colormap` instance for the heatmap cells.
    figsize : tuple of (float, float), optional
        Explicit figure width and height in inches. Auto-sized from matrix
        dimensions, dendrograms, color tracks, and colorbar when ``None``.
    center : float, optional
        Data value at which to center a diverging color scale (for example ``0.0``).
    vmin : float, optional
        Lower bound of the heatmap color normalization.
    vmax : float, optional
        Upper bound of the heatmap color normalization.
    robust : bool, default False
        When ``True`` and ``vmin``/``vmax`` are omitted, compute robust color
        limits from the 2nd and 98th percentiles of finite heatmap values.
    annot : bool or 2D array-like, default False
        If ``True``, annotate every finite cell with its formatted numeric value.
        If a 2D array of shape ``(n_rows, n_cols)`` is passed, display those custom
        strings/values in the reordered cells.
    fmt : str, optional
        Python format specifier (for example ``'.2f'`` or ``'.1e'``) used when
        ``annot=True``.
    annot_fontsize : float, default 7.5
        Font size in points for cell text annotations.
    annot_kws : Mapping of str to Any, optional
        Extra keyword arguments forwarded to ``ax_heatmap.text`` for cell labels.
    cbar : bool, default True
        Whether to attach a colorbar to the heatmap axes.
    cbar_label : str, optional
        Title label displayed on the heatmap colorbar.
    cbar_loc : str, default 'r'
        Colorbar placement side (``'r'``, ``'l'``, ``'t'``, or ``'b'``).
    cbar_kw : Mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax_heatmap.colorbar``.
    dendrogram_ratio : float or tuple of (float, float), default 0.2
        Relative size of the dendrogram panels versus the heatmap, either as a
        single scalar or ``(row_dendrogram_ratio, col_dendrogram_ratio)``.
    colors_ratio : float or tuple of (float, float), default 0.035
        Relative thickness per annotation color track versus the heatmap, either
        as a scalar or ``(row_colors_ratio, col_colors_ratio)``.
    wspace : float, optional
        Horizontal GridSpec spacing between left panels and the heatmap
        (defaults to ``0.04``).
    hspace : float, optional
        Vertical GridSpec spacing between top panels and the heatmap
        (defaults to ``0.04``).
    dendrogram_color : str, optional
        Line color applied to both row and column dendrogram branches.
    dendrogram_linewidth : float, default 1.0
        Line width in points for dendrogram branches.
    xticklabels : bool, int, sequence of str, or 'auto', default 'auto'
        Controls column tick labels: ``'auto'`` shows labels when legible,
        ``True``/``False`` forces all or none, an integer ``k`` labels every
        ``k``-th column, or a sequence supplies custom labels.
    yticklabels : bool, int, sequence of str, or 'auto', default 'auto'
        Controls row tick labels with the same options as ``xticklabels``.
    xlabel : str, optional
        X-axis title for the heatmap (overrides DataFrame/xarray column name).
    ylabel : str, optional
        Y-axis title for the heatmap (overrides DataFrame/xarray row name).
    xrotation : float, optional
        Counter-clockwise rotation angle in degrees for column tick labels.
    yrotation : float, optional
        Counter-clockwise rotation angle in degrees for row tick labels.
    title : str, optional
        Figure suptitle placed above the clustermap.
    row_color_labels : sequence of str, optional
        Explicit names for ``row_colors`` tracks when passing unlabeled sequences.
    col_color_labels : sequence of str, optional
        Explicit names for ``col_colors`` tracks when passing unlabeled sequences.
    row_color_edgecolor : str, default 'none'
        Cell border color drawn around ``row_colors`` rectangles.
    col_color_edgecolor : str, default 'none'
        Cell border color drawn around ``col_colors`` rectangles.
    mask : 2D array-like of bool or None, optional
        Boolean array of shape ``(n_rows, n_cols)`` where ``True`` entries are
        masked to ``NaN`` in the displayed heatmap (after clustering).
    norm : Normalize or None, optional
        Optional Plotato color normalization object (for example ``DivergingNorm``)
        passed through to the heatmap renderer.
    linewidths : float, default 0.0
        Gridline stroke width separating adjacent heatmap cells.
    linecolor : str, default 'white'
        Stroke color for cell-separating gridlines when ``linewidths > 0``.
    theme : str, optional
        Named Plotato theme applied to the created figure.
    dpi : float, optional
        Figure resolution in dots per inch for raster exports.
    tree_kws : Mapping of str to Any, optional
        Additional keyword arguments forwarded to the dendrogram renderer.
    **heatmap_kwargs : Any
        Additional keyword arguments forwarded to ``ax_heatmap.heatmap`` (note
        that fixed ``aspect``, ``extent``, and ``transpose=True`` are rejected
        to preserve dendrogram alignment).

    Returns
    -------
    ClusterGrid
        Result object exposing ``fig``, ``ax_heatmap``, dendrogram/color-track
        axes, ``row_order``, ``col_order``, ``data2d``, and category palettes.

    Raises
    ------
    ValueError
        If both ``z_score`` and ``standard_scale`` are set, ``method='ward'``
        is paired with a non-Euclidean ``metric``, or array/mask/color-track
        shapes disagree with ``data``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(21)
    >>> genes = [f"GENE{i + 1}" for i in range(12)]
    >>> samples = [f"S{j + 1}" for j in range(10)]
    >>> base = rng.normal(0.0, 0.5, size=(12, 10))
    >>> base[:6, :5] += 2.2
    >>> base[6:, 5:] += 2.0
    >>> cohorts = ["Responder"] * 5 + ["Non-responder"] * 5
    >>> grid = plt.clustermap(
    ...     base,
    ...     z_score="row",
    ...     cmap="RdBu_r",
    ...     center=0.0,
    ...     col_colors={"Response": cohorts},
    ...     xticklabels=samples,
    ...     yticklabels=genes,
    ...     cbar_label=r"Expression ($z$-score)",
    ...     title="Differential Gene Module Clustermap",
    ... )
    >>> grid.fig.save("gene_clustermap.svg")
    """
    if z_score is not None and standard_scale is not None:
        raise ValueError("Cannot specify both 'z_score' and 'standard_scale'")
    if row_cluster or col_cluster:
        _validate_metric_method(metric, method)

    eff_vmin = validate_finite_scalar(vmin, "vmin")
    eff_vmax = validate_finite_scalar(vmax, "vmax")
    eff_center = validate_finite_scalar(center, "center")

    hm_kw: dict[str, Any] = dict(heatmap_kwargs)
    if "aspect" in hm_kw:
        aspect_val = hm_kw["aspect"]
        if aspect_val is None:
            hm_kw.pop("aspect")
        elif isinstance(aspect_val, str) and aspect_val.strip().lower() == "auto":
            hm_kw["aspect"] = "auto"
        else:
            raise ValueError(
                f"heatmap_kwargs['aspect']={aspect_val!r} is not supported in clustermap "
                "because a fixed heatmap aspect breaks dendrogram and color-track alignment; "
                "use figsize=(width, height) to control proportions instead."
            )
    if hm_kw.pop("extent", None) is not None:
        raise ValueError(
            "heatmap_kwargs['extent'] is not supported in clustermap "
            "because cell coordinates are locked to [-0.5, n - 0.5] for dendrogram alignment."
        )
    if bool(hm_kw.pop("transpose", False)):
        raise ValueError(
            "heatmap_kwargs['transpose']=True is not supported in clustermap; "
            "transpose the input data directly before calling clustermap()."
        )

    extracted = _extract_2d_matrix(data)
    raw_values = extracted.values
    nrows, ncols = raw_values.shape
    if nrows == 0 or ncols == 0:
        raise ValueError(
            f"clustermap data must be non-empty, got shape ({nrows}, {ncols})"
        )

    mask_arr: np.ndarray | None = None
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (nrows, ncols):
            raise ValueError(
                f"mask shape {mask_arr.shape} must match data shape ({nrows}, {ncols})"
            )

    custom_annot_arr: np.ndarray | None = None
    annot_numeric = False
    if isinstance(annot, (bool, np.bool_)):
        annot_numeric = bool(annot)
    elif annot is not None:
        custom_annot_arr = np.asarray(annot, dtype=object)
        if custom_annot_arr.shape != (nrows, ncols):
            raise ValueError(
                f"2D annot array shape {custom_annot_arr.shape} must match data shape ({nrows}, {ncols})"
            )

    if z_score is not None:
        processed = _scale_along_axis(
            raw_values, _normalize_axis_spec(z_score, "z_score"), mode="zscore"
        )
    elif standard_scale is not None:
        processed = _scale_along_axis(
            raw_values,
            _normalize_axis_spec(standard_scale, "standard_scale"),
            mode="minmax",
        )
    else:
        processed = np.ascontiguousarray(
            np.where(np.isfinite(raw_values), raw_values, np.nan), dtype=np.float64
        )

    row_tracks = _parse_color_tracks(
        row_colors, nrows, extracted.row_index_keys, row_color_labels, "row_colors"
    )
    col_tracks = _parse_color_tracks(
        col_colors, ncols, extracted.col_index_keys, col_color_labels, "col_colors"
    )

    row_linkage: dict[str, Any] | None = None
    if row_cluster:
        row_linkage = dict(
            _plotato.hierarchical_cluster_py(
                processed, metric=str(metric), method=str(method)
            )
        )
        row_order = [int(i) for i in row_linkage["leaf_order"]]
    else:
        row_order = list(range(nrows))

    col_linkage: dict[str, Any] | None = None
    if col_cluster:
        col_linkage = dict(
            _plotato.hierarchical_cluster_py(
                np.ascontiguousarray(processed.T),
                metric=str(metric),
                method=str(method),
            )
        )
        col_order = [int(j) for j in col_linkage["leaf_order"]]
    else:
        col_order = list(range(ncols))

    plot_source = (
        np.where(mask_arr, np.nan, processed) if mask_arr is not None else processed
    )
    data2d = np.ascontiguousarray(
        plot_source[np.ix_(row_order, col_order)], dtype=np.float64
    )

    row_dend_ratio, col_dend_ratio = _parse_ratio_pair(
        dendrogram_ratio, "dendrogram_ratio"
    )
    row_col_ratio, col_col_ratio = _parse_ratio_pair(colors_ratio, "colors_ratio")

    col_slots = (
        ([("row_dendrogram", row_dend_ratio)] if row_cluster else [])
        + ([("row_colors", row_col_ratio * len(row_tracks))] if row_tracks else [])
        + [("heatmap", 1.0)]
    )
    row_slots = (
        ([("col_dendrogram", col_dend_ratio)] if col_cluster else [])
        + ([("col_colors", col_col_ratio * len(col_tracks))] if col_tracks else [])
        + [("heatmap", 1.0)]
    )
    col_index = {name: idx for idx, (name, _) in enumerate(col_slots)}
    row_index = {name: idx for idx, (name, _) in enumerate(row_slots)}
    hm_row, hm_col = row_index["heatmap"], col_index["heatmap"]

    if figsize is not None:
        fw, fh = float(figsize[0]), float(figsize[1])
        if (not np.isfinite(fw)) or (not np.isfinite(fh)) or fw <= 0.0 or fh <= 0.0:
            raise ValueError(
                f"figsize entries must be finite and positive, got {figsize!r}"
            )
        eff_figsize = (fw, fh)
    else:
        extra_w = (
            (1.1 if row_cluster else 0.0)
            + 0.25 * len(row_tracks)
            + (0.8 if cbar else 0.0)
        )
        extra_h = (1.1 if col_cluster else 0.0) + 0.25 * len(col_tracks)
        eff_figsize = (
            float(np.clip(4.6 + 0.26 * ncols + extra_w, 5.8, 12.0)),
            float(np.clip(4.4 + 0.22 * nrows + extra_h, 5.2, 12.0)),
        )

    fig_kw: dict[str, Any] = {"figsize": eff_figsize, "share": False}
    if theme is not None:
        fig_kw["theme"] = theme
    if dpi is not None:
        fig_kw["dpi"] = dpi
    if title is not None:
        fig_kw["suptitle"] = title

    fig = figure(**fig_kw)
    gs = GridSpec(
        len(row_slots),
        len(col_slots),
        width_ratios=[r for _, r in col_slots],
        height_ratios=[r for _, r in row_slots],
        wspace=0.04 if wspace is None else float(wspace),
        hspace=0.04 if hspace is None else float(hspace),
    )

    ax_col_dendrogram = (
        fig.add_subplot(gs[row_index["col_dendrogram"], hm_col])
        if col_cluster
        else None
    )
    ax_col_colors = (
        fig.add_subplot(gs[row_index["col_colors"], hm_col]) if col_tracks else None
    )
    ax_row_dendrogram = (
        fig.add_subplot(gs[hm_row, col_index["row_dendrogram"]])
        if row_cluster
        else None
    )
    ax_row_colors = (
        fig.add_subplot(gs[hm_row, col_index["row_colors"]]) if row_tracks else None
    )
    ax_heatmap = fig.add_subplot(gs[hm_row, hm_col])

    used_cells = {(hm_row, hm_col)}
    if ax_col_dendrogram is not None:
        used_cells.add((row_index["col_dendrogram"], hm_col))
    if ax_col_colors is not None:
        used_cells.add((row_index["col_colors"], hm_col))
    if ax_row_dendrogram is not None:
        used_cells.add((hm_row, col_index["row_dendrogram"]))
    if ax_row_colors is not None:
        used_cells.add((hm_row, col_index["row_colors"]))

    if fig._grid is not None:
        for rr in range(len(row_slots)):
            for cc in range(len(col_slots)):
                if (rr, cc) not in used_cells and fig._grid[rr, cc] is not None:
                    fig.delaxes(fig._grid[rr, cc])

    eff_dend_color = dendrogram_color
    eff_dend_lw = float(dendrogram_linewidth)
    if tree_kws is not None:
        if (tc := tree_kws.get("color", tree_kws.get("c"))) is not None:
            eff_dend_color = str(tc)
        if (tlw := tree_kws.get("linewidth", tree_kws.get("lw"))) is not None:
            eff_dend_lw = float(tlw)

    if ax_row_dendrogram is not None and row_linkage is not None:
        fig._handle.add_dendrogram(
            ax_row_dendrogram._id,
            row_linkage,
            orientation="left",
            color=eff_dend_color,
            linewidth=eff_dend_lw,
            metric=str(metric),
            method=str(method),
        )
        ax_row_dendrogram.format(invert_y=True)

    if ax_col_dendrogram is not None and col_linkage is not None:
        fig._handle.add_dendrogram(
            ax_col_dendrogram._id,
            col_linkage,
            orientation="top",
            color=eff_dend_color,
            linewidth=eff_dend_lw,
            metric=str(metric),
            method=str(method),
        )

    if norm is None:
        if (
            z_score is not None
            and eff_center is None
            and eff_vmin is None
            and eff_vmax is None
        ):
            eff_center = 0.0
        elif (
            standard_scale is not None
            and eff_vmin is None
            and eff_vmax is None
            and not robust
        ):
            eff_vmin, eff_vmax = 0.0, 1.0

        finite_vals = data2d[np.isfinite(data2d)]
        if finite_vals.size > 0:
            data_lo, data_hi = (
                tuple(float(v) for v in np.percentile(finite_vals, [2.0, 98.0]))
                if robust
                else (float(np.min(finite_vals)), float(np.max(finite_vals)))
            )
            if eff_center is not None:
                if eff_vmin is None and eff_vmax is None:
                    half = max(abs(data_lo - eff_center), abs(data_hi - eff_center))
                    half = 1.0 if (not np.isfinite(half) or half == 0.0) else half
                    eff_vmin, eff_vmax = eff_center - half, eff_center + half
                else:
                    eff_vmin = (
                        min(data_lo, eff_center) if eff_vmin is None else eff_vmin
                    )
                    eff_vmax = (
                        max(data_hi, eff_center) if eff_vmax is None else eff_vmax
                    )
            elif robust:
                eff_vmin = data_lo if eff_vmin is None else eff_vmin
                eff_vmax = data_hi if eff_vmax is None else eff_vmax
            elif eff_vmin is None and eff_vmax is None and data_lo == data_hi:
                eff_vmin, eff_vmax = data_lo - 1.0, data_hi + 1.0
        else:
            eff_vmin = 0.0 if eff_vmin is None else eff_vmin
            eff_vmax = 1.0 if eff_vmax is None else eff_vmax
        if (
            eff_center is not None
            and eff_vmin is not None
            and eff_vmax is not None
            and eff_vmin < eff_center < eff_vmax
        ):
            hm_kw.setdefault("vcenter", eff_center)
    else:
        hm_kw["norm"] = norm

    eff_lw = float(linewidths)
    if (nrows * ncols <= 25_000) or (eff_lw > 0.0):
        hm_kw.pop("aspect", None)
        hm_kw.setdefault("discrete", False)
        if eff_lw > 0.0:
            hm_kw.setdefault("edgecolors", linecolor)
            hm_kw.setdefault("linewidth", eff_lw)
        mappable = ax_heatmap.pcolormesh(
            np.arange(ncols + 1, dtype=np.float64) - 0.5,
            np.arange(nrows + 1, dtype=np.float64) - 0.5,
            data2d,
            cmap=cmap,
            vmin=eff_vmin,
            vmax=eff_vmax,
            **hm_kw,
        )
    else:
        hm_kw.setdefault("origin", "upper")
        hm_kw.setdefault("aspect", "auto")
        hm_kw.setdefault("interpolation", "nearest")
        mappable = ax_heatmap.imshow(
            data2d, cmap=cmap, vmin=eff_vmin, vmax=eff_vmax, **hm_kw
        )

    xticks_pos, xticks_lbl = _resolve_ticks(
        xticklabels, extracted.col_labels, col_order, "xticklabels"
    )
    yticks_pos, yticks_lbl = _resolve_ticks(
        yticklabels, extracted.row_labels, row_order, "yticklabels"
    )
    eff_xlabel = xlabel if xlabel is not None else extracted.default_xlabel
    eff_ylabel = ylabel if ylabel is not None else extracted.default_ylabel
    has_left_panel = row_cluster or bool(row_tracks)

    if xrotation is not None:
        eff_xrot: float | None = float(xrotation)
    elif xticks_lbl and (
        len(xticks_lbl) > 8 or max((len(s) for s in xticks_lbl), default=0) > 4
    ):
        eff_xrot = 45.0
    else:
        eff_xrot = None

    hm_fmt: dict[str, Any] = {
        "xlim": (-0.5, float(ncols) - 0.5),
        "ylim": (-0.5, float(nrows) - 0.5),
        "invert_y": True,
        "xmargin": 0.0,
        "ymargin": 0.0,
        "xgrid": False,
        "ygrid": False,
        "xminor": False,
        "yminor": False,
        "xticks": xticks_pos,
        "xticklabels": xticks_lbl,
        "yticks": yticks_pos,
        "yticklabels": yticks_lbl,
        "ytickloc": "right" if has_left_panel else "left",
    }
    if eff_xlabel is not None:
        hm_fmt["xlabel"] = eff_xlabel
    if eff_ylabel is not None:
        if has_left_panel:
            leftmost = ax_row_dendrogram or ax_row_colors
            if leftmost is not None:
                leftmost.format(ylabel=eff_ylabel)
        else:
            hm_fmt["ylabel"] = eff_ylabel
    if eff_xrot is not None:
        hm_fmt["xrotation"] = eff_xrot
    if yrotation is not None:
        hm_fmt["yrotation"] = float(yrotation)
    ax_heatmap.format(**hm_fmt)

    eff_alpha = float(hm_kw.get("alpha", 1.0))
    if annot_numeric:
        kw_copy = dict(annot_kws) if annot_kws is not None else {}
        eff_fmt = kw_copy.pop("fmt", fmt)
        ax_heatmap._annotate_2d_cells(
            data2d,
            np.arange(ncols, dtype=np.float64),
            np.arange(nrows, dtype=np.float64),
            mappable,
            alpha=eff_alpha,
            fmt=_make_annot_formatter(eff_fmt),
            default_fontsize=float(annot_fontsize),
            labels=True,
            labels_kw=kw_copy or None,
        )
    elif custom_annot_arr is not None:
        _annotate_custom_2d(
            ax_heatmap,
            custom_annot_arr[np.ix_(row_order, col_order)],
            data2d,
            mappable,
            alpha=eff_alpha,
            fontsize=float(annot_fontsize),
            annot_kws=annot_kws,
            mask_2d=mask_arr[np.ix_(row_order, col_order)]
            if mask_arr is not None
            else None,
        )

    row_palettes = (
        _render_color_tracks(
            ax_row_colors,
            row_tracks,
            row_order,
            nrows,
            row_color_edgecolor,
            is_row=True,
        )
        if ax_row_colors is not None and row_tracks
        else {}
    )
    col_palettes = (
        _render_color_tracks(
            ax_col_colors,
            col_tracks,
            col_order,
            ncols,
            col_color_edgecolor,
            is_row=False,
        )
        if ax_col_colors is not None and col_tracks
        else {}
    )

    if cbar:
        eff_cbar_label = cbar_label
        if eff_cbar_label is None:
            eff_cbar_label = (
                "Z-score ($z$)"
                if z_score is not None
                else ("Scaled value" if standard_scale is not None else None)
            )
        cb_options: dict[str, Any] = dict(cbar_kw) if cbar_kw is not None else {}
        eff_loc = str(cb_options.pop("loc", cbar_loc)).strip().lower()
        if eff_cbar_label is not None:
            cb_options.setdefault("label", eff_cbar_label)
        if not any(
            k in cb_options for k in ("row", "rows", "col", "cols", "span", "ax")
        ):
            if eff_loc in ("r", "right", "l", "left"):
                cb_options["row"] = hm_row + 1
            elif eff_loc in ("t", "top", "b", "bottom"):
                cb_options["col"] = hm_col + 1
        fig.colorbar(mappable, loc=eff_loc, **cb_options)

    return ClusterGrid(
        fig=fig,
        ax_heatmap=ax_heatmap,
        ax_row_dendrogram=ax_row_dendrogram,
        ax_col_dendrogram=ax_col_dendrogram,
        ax_row_colors=ax_row_colors,
        ax_col_colors=ax_col_colors,
        row_order=row_order,
        col_order=col_order,
        mappable=mappable,
        data=processed,
        data2d=data2d,
        row_labels=[extracted.row_labels[i] for i in row_order],
        col_labels=[extracted.col_labels[j] for j in col_order],
        row_linkage=row_linkage,
        col_linkage=col_linkage,
        row_color_palettes=row_palettes,
        col_color_palettes=col_palettes,
    )
