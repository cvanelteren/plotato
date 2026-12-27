"""Facet constants, xarray subset proxy, and table extraction helpers."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from . import data as _data

# Canonical kind mapping (aliases -> canonical kind name).
_KIND_ALIASES: dict[str, str] = {
    "scatter": "scatter",
    "line": "line",
    "plot": "line",
    "bar": "bar",
    "barh": "barh",
    "hist": "hist",
    "kde": "kde",
    "kdeplot": "kde",
    "box": "box",
    "boxplot": "box",
    "violin": "violin",
    "violinplot": "violin",
    "strip": "strip",
    "stripplot": "strip",
    "ecdf": "ecdf",
    "hexbin": "hexbin",
    "reg": "reg",
    "regplot": "reg",
    "area": "area",
    "step": "step",
    "stem": "stem",
}


SUPPORTED_KINDS: tuple[str, ...] = (
    "scatter",
    "line",
    "plot",
    "bar",
    "barh",
    "hist",
    "kde",
    "box",
    "boxplot",
    "violin",
    "violinplot",
    "strip",
    "stripplot",
    "ecdf",
    "hexbin",
    "reg",
    "regplot",
    "area",
    "step",
    "stem",
)


_KINDS_REQUIRE_XY: frozenset[str] = frozenset(
    {"scatter", "line", "bar", "barh", "hexbin", "reg", "area", "step", "stem"}
)


_KINDS_1D_DIST: frozenset[str] = frozenset({"hist", "kde", "ecdf"})


_KINDS_CAT_DIST: frozenset[str] = frozenset({"box", "violin", "strip"})


# Legend entry kind associated with each canonical facet kind or Axes method name.
_LEGEND_KIND_MAP: dict[str, str] = {
    "scatter": "scatter",
    "strip": "scatter",
    "stripplot": "scatter",
    "line": "line",
    "plot": "line",
    "step": "line",
    "ecdf": "line",
    "kde": "line",
    "kdeplot": "line",
    "reg": "line",
    "regplot": "line",
    "stem": "line",
    "bar": "patch",
    "barh": "patch",
    "hist": "patch",
    "box": "patch",
    "boxplot": "patch",
    "violin": "patch",
    "violinplot": "patch",
    "area": "patch",
    "fill_between": "patch",
    "hexbin": "patch",
}


# Keyword arguments on Axes plotting methods that may reference a tabular column name.
# Style/metadata kwargs (e.g. `label`, `title`, `cmap`, `marker`, `color`) are intentionally
# excluded so a label like `label="aux"` never triggers xarray dimension selection.
_DATA_BEARING_KWARGS: frozenset[str] = frozenset(
    {
        "x",
        "y",
        "z",
        "s",
        "c",
        "u",
        "v",
        "y1",
        "y2",
        "x1",
        "x2",
        "xerr",
        "yerr",
        "weights",
        "bottom",
        "left",
        "height",
        "width",
        "sizes",
    }
)


class _LazyXarraySubset(Mapping[Any, np.ndarray]):
    """Read-only Mapping view over an ungrouped xarray Dataset without cross-dim broadcasting."""

    def __init__(self, ds: Any) -> None:
        self._ds = ds
        self._keys: tuple[Any, ...] = tuple(
            dict.fromkeys([*ds.data_vars.keys(), *ds.coords.keys()])
        )
        self._cache: dict[Any, np.ndarray] = {}

    def __getitem__(self, key: Any) -> np.ndarray:
        if key in self._cache:
            return self._cache[key]
        if key not in self._ds.data_vars and key not in self._ds.coords:
            raise KeyError(key)
        arr = _normalize_1d_array(self._ds[key].values)
        self._cache[key] = arr
        return arr

    def __iter__(self) -> Iterator[Any]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


# Valid normalized Plotato legend locations (for upfront atomic validation, even with queue=True).
_VALID_LEGEND_LOCS: frozenset[str] = frozenset(
    {"ur", "ul", "ll", "lr", "uc", "lc", "cl", "cr", "c", "t", "b", "l", "r"}
)


# Figure-level format keys (kept in sync with AxesGrid.format).
_FIGURE_FORMAT_KEYS: frozenset[str] = frozenset(
    {
        "suptitle",
        "figtitle",
        "suptitlesize",
        "suptitleweight",
        "suptitlepad",
        "suptitlecolor",
        "abc",
        "abcloc",
        "abc_loc",
        "abcborder",
        "abcbbox",
        "abcsize",
        "abcweight",
        "abccolor",
        "abcpad",
        "leftlabels",
        "rightlabels",
        "toplabels",
        "bottomlabels",
        "collabels",
        "rowlabels",
        "toplabelweight",
        "leftlabelweight",
        "rightlabelweight",
        "bottomlabelweight",
        "toplabelsize",
        "leftlabelsize",
        "rightlabelsize",
        "bottomlabelsize",
        "wspace",
        "hspace",
        "space",
        "left",
        "right",
        "top",
        "bottom",
        "outerpad",
        "innerpad",
        "panelpad",
        "includepanels",
        "align_row_titles",
        "theme",
        "dpi",
        "size_in",
        "figsize",
        "text_mode",
        "typst_preamble",
    }
)


# Two-sided 95% t-critical values for small degrees of freedom (used by kind="reg").
_T_CRIT_95: dict[int, float] = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    12: 2.179,
    15: 2.131,
    20: 2.086,
    25: 2.060,
    30: 2.042,
    40: 2.021,
    60: 2.000,
    120: 1.980,
}


_NA_LABEL = "NaN"


def _is_missing_scalar(val: Any) -> bool:
    """Return True if a scalar represents a missing value (None, NaN, NaT, pd.NA, masked)."""
    if val is None or val is np.ma.masked:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(math.isnan(float(val)))
    if isinstance(val, np.datetime64):
        return bool(np.isnat(val))
    if isinstance(val, np.timedelta64):
        return bool(np.isnat(val))
    cls_name = type(val).__name__
    return cls_name in ("NAType", "NaTType")


def _normalize_1d_array(raw_val: Any) -> np.ndarray:
    """Convert any 1D column/sequence to a plain NumPy array preserving missing values.

    - Preserves mixed string + missing lists (e.g. ``["A", np.nan, "B"]``) as
      ``object`` arrays so ``np.nan`` is never stringified into ``"nan"``.
    - Unwraps NumPy ``MaskedArray`` (e.g. from DuckDB ``fetchnumpy()``) so
      masked entries are represented as true missing values instead of fill
      values like ``0``.
    """
    if isinstance(raw_val, (list, tuple)):
        has_missing = False
        has_str_or_nonfloat_na = False
        for item in raw_val:
            if isinstance(item, (str, bytes)):
                has_str_or_nonfloat_na = True
            elif _is_missing_scalar(item):
                has_missing = True
                if not isinstance(item, (float, np.floating)):
                    has_str_or_nonfloat_na = True
        if has_missing and has_str_or_nonfloat_na:
            return np.array(raw_val, dtype=object)

    arr = _data._to_numpy_1d(raw_val)

    if np.ma.isMaskedArray(arr):
        mask = np.ma.getmaskarray(arr)
        base = np.asarray(arr.data)
        if not np.any(mask):
            return base
        if base.dtype.kind == "f":
            return np.where(mask, np.nan, base)
        if base.dtype.kind == "M":
            return np.where(mask, np.datetime64("NaT"), base)
        if base.dtype.kind == "m":
            return np.where(mask, np.timedelta64("NaT"), base)
        out = base.astype(object)
        out[mask] = None
        return out

    return arr


def _missing_mask(arr: np.ndarray) -> np.ndarray:
    """Return a boolean 1D mask where True indicates a missing value."""
    n = int(arr.size)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if np.ma.isMaskedArray(arr):
        ma_mask = np.asarray(np.ma.getmaskarray(arr), dtype=bool).ravel()
        base_mask = _missing_mask(np.asarray(arr.data).ravel())
        return ma_mask | base_mask
    kind = arr.dtype.kind
    if kind in ("f", "c"):
        return np.isnan(arr)
    if kind in ("M", "m"):
        return np.isnat(arr)
    if kind in ("i", "u", "b", "U", "S", "T"):
        return np.zeros(n, dtype=bool)
    # Object dtype: elementwise check.
    return np.fromiter(
        (_is_missing_scalar(v) for v in arr.tolist()), dtype=bool, count=n
    )


def _iter_array_values(arr: np.ndarray) -> list[Any]:
    """Iterate 1D array elements without converting ``datetime64[ns]`` to raw ints."""
    if arr.dtype.kind in ("M", "m"):
        return [arr[i] for i in range(int(arr.size))]
    return list(arr.tolist())


def _to_python_scalar(val: Any) -> Any:
    """Normalize NumPy scalar values to hashable scalars preserving datetime identity."""
    if _is_missing_scalar(val):
        return _NA_LABEL
    if isinstance(val, (np.datetime64, np.timedelta64)):
        return val
    if isinstance(val, np.generic):
        py_val = val.item()
        if _is_missing_scalar(py_val):
            return _NA_LABEL
        return py_val
    return val


def _category_key(val: Any) -> str:
    """Convert a scalar category value to its canonical string label (missing -> 'NaN')."""
    if _is_missing_scalar(val):
        return _NA_LABEL
    return str(val)


def _to_numeric_plot_array(arr: np.ndarray) -> np.ndarray:
    """Convert non-categorical, non-datetime object arrays (e.g. nullable ints) to float64."""
    if arr.dtype != object:
        return arr
    if _data.is_datetime_array(arr) or _data.is_cftime_array(arr):
        return arr
    if _data.is_categorical_array(arr):
        return arr
    out = np.empty(int(arr.size), dtype=np.float64)
    for i, item in enumerate(arr.tolist()):
        out[i] = np.nan if _is_missing_scalar(item) else float(item)
    return out


_unwrap_data = _data.unwrap_data


def _extract_table(
    data: Any,
    required_cols: Sequence[Any] = (),
) -> tuple[dict[Any, np.ndarray], int, Any]:
    """Normalize any Plotato-supported tabular object into `{col_key: 1D np.ndarray}`.

    Returns `(columns_dict, n_rows, unwrapped_raw_data)`.
    Preserves exact column keys (no string coercion collisions between `"1"` and `1`).
    """
    if data is None:
        raise TypeError(
            "`data` must be a tabular object (dict, DataFrame, Table, Dataset), not None."
        )

    raw = _unwrap_data(data)

    # Check specialized tabular backends before generic Mapping (xarray.Dataset is a Mapping!).
    # 1. DuckDB relation: materialize once via fetchnumpy()
    if _data._is_duckdb_relation(raw):
        fetched = raw.fetchnumpy()
        for col in required_cols:
            if col not in fetched:
                raise KeyError(
                    f"Column {col!r} not found in DuckDB relation (available: {sorted(fetched.keys())})"
                )
        cols: dict[Any, np.ndarray] = {
            k: _normalize_1d_array(v) for k, v in fetched.items()
        }
        n_rows = _validate_column_lengths(cols)
        return cols, n_rows, raw

    # 2. PyArrow Table
    if _data._is_pyarrow_table(raw):
        col_names = list(raw.column_names)
        for col in required_cols:
            if col not in col_names:
                raise KeyError(
                    f"Column {col!r} not found in PyArrow Table (available: {col_names})"
                )
        cols = {
            name: _normalize_1d_array(_data._get_column(raw, name))
            for name in col_names
        }
        n_rows = _validate_column_lengths(cols)
        return cols, n_rows, raw

    # 3. Polars DataFrame (real or duck-typed)
    if _data._is_polars_dataframe(raw):
        col_names = list(raw.columns)
        for col in required_cols:
            if col not in col_names:
                raise KeyError(
                    f"Column {col!r} not found in Polars DataFrame (available: {col_names})"
                )
        cols = {}
        for name in col_names:
            series = raw.get_column(name)
            cols[name] = _normalize_1d_array(series)
        n_rows = _validate_column_lengths(cols)
        return cols, n_rows, raw

    # 4. pandas DataFrame
    if _data._is_pandas_dataframe(raw):
        df_cols = list(raw.columns)
        idx_name = getattr(raw.index, "name", None)
        available = list(df_cols)
        if idx_name is not None and idx_name not in available:
            available.append(idx_name)
        for col in required_cols:
            if col not in raw.columns and idx_name != col:
                raise KeyError(
                    f"Column {col!r} not found in pandas DataFrame (available: {available})"
                )
        cols = {}
        for c in raw.columns:
            cols[c] = _normalize_1d_array(raw[c])
        if idx_name is not None and idx_name not in cols:
            cols[idx_name] = _normalize_1d_array(raw.index)
        n_rows = _validate_column_lengths(cols)
        return cols, n_rows, raw

    # 5. xarray Dataset
    if _data._is_xarray_dataset(raw):
        return _extract_xarray_dataset(raw, required_cols)

    # 6. xarray DataArray
    if _data._is_xarray_dataarray(raw):
        return _extract_xarray_dataarray(raw, required_cols)

    # 7. Mapping (dict of arrays/sequences)
    if isinstance(raw, Mapping):
        for col in required_cols:
            if col not in raw:
                raise KeyError(
                    f"Column {col!r} not found in data (available: {list(raw.keys())})"
                )
        cols = {}
        for k, v in raw.items():
            cols[k] = _normalize_1d_array(v)
        n_rows = _validate_column_lengths(cols)
        return cols, n_rows, raw

    # 8. Arrow-capable table (e.g. DuckDB/Ibis-like objects exposing .arrow())
    if (
        hasattr(raw, "columns")
        and hasattr(raw, "arrow")
        and callable(raw.arrow)
        and not hasattr(raw, "__getitem__")
    ):
        return _extract_table(raw.arrow(), required_cols)

    raise TypeError(
        f"Unsupported tabular data type {type(data).__name__!r}. "
        "Expected a dict of arrays, pandas/polars/narwhals DataFrame, "
        "pyarrow Table, DuckDB relation, or xarray Dataset/DataArray."
    )


def _is_column_key(val: Any, columns: Mapping[Any, Any]) -> bool:
    """Safely check whether `val` is a key in `columns` (handles unhashable args)."""
    try:
        return val in columns
    except TypeError:
        return False


def _extract_xarray_dataset(
    ds: Any,
    required_cols: Sequence[Any],
    *,
    exact: bool = False,
) -> tuple[dict[Any, np.ndarray], int, Any]:
    """Extract aligned 1D NumPy arrays from a 1D or N-D xarray Dataset.

    When ``exact=True`` and ``required_cols`` is non-empty, only the requested
    variables/coordinates are broadcast so unused variables on shared or
    disjoint dimensions never multiply observations.
    """
    all_keys = list(dict.fromkeys([*ds.data_vars.keys(), *ds.coords.keys()]))
    all_str = [str(k) for k in all_keys]
    for col in required_cols:
        if col not in ds.data_vars and col not in ds.coords:
            raise KeyError(
                f"Variable or coordinate {col!r} not found in xarray Dataset (available: {all_str})"
            )

    if not all_keys:
        raise ValueError("Cannot facet empty xarray Dataset (0 variables).")

    if required_cols:
        if exact:
            ordered_keys = list(dict.fromkeys(required_cols))
        else:
            req_dims: set[Any] = set()
            for k in required_cols:
                req_dims.update(getattr(ds[k], "dims", ()))
            selected: list[Any] = list(dict.fromkeys(required_cols))
            for k in all_keys:
                if k in selected:
                    continue
                k_dims = set(getattr(ds[k], "dims", ()))
                if k_dims.issubset(req_dims):
                    selected.append(k)
            ordered_keys = selected
    else:
        ordered_keys = all_keys

    das = [ds[k] for k in ordered_keys]

    # Fast path: all selected DataArrays are already 1D with identical length and dims.
    shapes = {da.shape for da in das}
    dims_set = {getattr(da, "dims", ()) for da in das}
    if len(shapes) == 1 and len(next(iter(shapes))) == 1 and len(dims_set) == 1:
        cols: dict[Any, np.ndarray] = {
            k: _normalize_1d_array(da.values) for k, da in zip(ordered_keys, das)
        }
    else:
        xr_mod = importlib.import_module("xarray")
        broadcasted = xr_mod.broadcast(*das)
        cols = {
            k: _normalize_1d_array(b_da.values)
            for k, b_da in zip(ordered_keys, broadcasted)
        }

    n_rows = _validate_column_lengths(cols)
    return cols, n_rows, ds


def _extract_xarray_dataarray(
    da: Any,
    required_cols: Sequence[Any],
) -> tuple[dict[Any, np.ndarray], int, Any]:
    """Extract aligned 1D NumPy arrays from an xarray DataArray and its coordinates."""
    raw_name = getattr(da, "name", None)
    val_name: Any = raw_name if raw_name is not None else "value"
    coord_names = [str(c) for c in da.coords]
    available = [val_name, *coord_names]
    for col in required_cols:
        if col != val_name and col not in da.coords:
            raise KeyError(
                f"Coordinate or value name {col!r} not found in xarray DataArray (available: {available})"
            )

    xr_mod = importlib.import_module("xarray")
    da_dims = set(getattr(da, "dims", ()))
    items: list[tuple[Any, Any]] = [(val_name, da)]
    for c_key in da.coords:
        if c_key == val_name:
            continue
        c_dims = set(getattr(da.coords[c_key], "dims", ()))
        if c_dims.issubset(da_dims):
            items.append((c_key, da.coords[c_key]))

    broadcasted = xr_mod.broadcast(*(item[1] for item in items))
    cols: dict[Any, np.ndarray] = {
        name: _normalize_1d_array(b_da.values)
        for (name, _), b_da in zip(items, broadcasted)
    }
    n_rows = _validate_column_lengths(cols)
    return cols, n_rows, da


def _validate_column_lengths(cols: Mapping[Any, np.ndarray]) -> int:
    """Validate non-empty table and consistent lengths across all columns."""
    if not cols:
        raise ValueError("Cannot facet empty data (0 columns).")
    lengths = {k: int(v.size) for k, v in cols.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) > 1:
        detail = ", ".join(f"{k!r}={n}" for k, n in lengths.items())
        raise ValueError(f"Inconsistent column lengths in tabular data: {detail}")
    n_rows = next(iter(unique_lengths))
    if n_rows == 0:
        raise ValueError("Cannot facet empty data (0 rows).")
    return n_rows
