"""Data-aware extraction helpers for NumPy, pandas, polars, xarray, and dicts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _is_pandas_dataframe(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return mod.startswith("pandas") and hasattr(obj, "columns") and hasattr(obj, "iloc")


def _is_polars_dataframe(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return mod.startswith("polars") and hasattr(obj, "columns") and hasattr(obj, "get_column")


def _is_xarray_dataset(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return mod.startswith("xarray") and hasattr(obj, "data_vars")


def _is_xarray_dataarray(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return (
        mod.startswith("xarray")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and not hasattr(obj, "data_vars")
    )


def _to_numpy_1d(val: Any) -> np.ndarray:
    """Convert a Series/DataArray/sequence/ndarray to a 1D NumPy array without unnecessary copies."""
    if isinstance(val, np.ndarray):
        return val if val.ndim == 1 else np.ravel(val)
    if hasattr(val, "to_numpy") and callable(val.to_numpy):
        arr = val.to_numpy()
        return arr if arr.ndim == 1 else np.ravel(arr)
    if hasattr(val, "values") and not isinstance(val, Mapping):
        arr = np.asarray(val.values)
        return arr if arr.ndim == 1 else np.ravel(arr)
    arr = np.asarray(val)
    return arr if arr.ndim == 1 else np.ravel(arr)


def _get_column(data: Any, key: Any) -> Any:
    """Extract a column/variable from pandas, polars, xarray, or dict-like data."""
    if key is None:
        return None
    if not isinstance(key, str):
        return key
    if isinstance(data, Mapping):
        return data[key]
    if _is_polars_dataframe(data):
        return data.get_column(key)
    if _is_pandas_dataframe(data):
        if key in data.columns:
            return data[key]
        if getattr(data.index, "name", None) == key:
            return data.index
        raise KeyError(f"Column {key!r} not found in pandas DataFrame")
    if _is_xarray_dataset(data):
        if key in data.data_vars:
            return data.data_vars[key].values
        if key in data.coords:
            return data.coords[key].values
        raise KeyError(f"Variable or coordinate {key!r} not found in xarray Dataset")
    if _is_xarray_dataarray(data):
        if key in data.coords:
            return data.coords[key].values
        if getattr(data, "name", None) == key:
            return data.values
        raise KeyError(f"Coordinate {key!r} not found in xarray DataArray")
    return data[key]


def is_datetime_array(arr: np.ndarray) -> bool:
    """Return True if the NumPy array holds datetime64 values."""
    return np.issubdtype(arr.dtype, np.datetime64)


def is_categorical_array(arr: np.ndarray) -> bool:
    """Return True if the NumPy array holds strings, bytes, or non-numeric objects."""
    if arr.dtype.kind in ("U", "S", "T"):
        return True
    if arr.dtype == object:
        for item in arr:
            if isinstance(item, (str, bytes)):
                return True
        return False
    return False


def to_numeric_or_categorical(
    val: Any,
) -> tuple[np.ndarray, list[str] | None, bool]:
    """Normalize a 1D input into `(numeric_array, category_labels_or_None, is_datetime)`.

    Preserves zero-copy `float64`, `float32`, `int64`, `int32` NumPy arrays when possible.
    """
    arr = _to_numpy_1d(val)
    if is_datetime_array(arr):
        ns = arr.astype("datetime64[ns]").astype(np.int64)
        secs = ns.astype(np.float64) / 1e9
        return secs, None, True
    if is_categorical_array(arr):
        labels = list(dict.fromkeys(str(v) for v in arr))
        index_map = {lbl: float(idx) for idx, lbl in enumerate(labels)}
        positions = np.array([index_map[str(v)] for v in arr], dtype=np.float64)
        return positions, labels, False
    if arr.dtype in (np.float64, np.float32, np.int64, np.int32):
        return arr, None, False
    return np.asarray(arr, dtype=np.float64), None, False


def encode_categories_with_order(
    val: Any,
    ordered_categories: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Encode a categorical or discrete 1D array to float positions using a shared category order."""
    arr = _to_numpy_1d(val)
    str_vals = [str(v) for v in arr]
    if ordered_categories is None:
        categories = list(dict.fromkeys(str_vals))
    else:
        categories = list(ordered_categories)
        known = set(categories)
        for s in str_vals:
            if s not in known:
                categories.append(s)
                known.add(s)
    index_map = {lbl: float(i) for i, lbl in enumerate(categories)}
    positions = np.array([index_map[s] for s in str_vals], dtype=np.float64)
    return positions, categories


def extract_xy(
    data: Any = None,
    x: Any = None,
    y: Any = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract `(x_array, y_array)` from NumPy arrays, dicts, pandas, polars, or xarray objects."""
    if data is not None:
        if _is_xarray_dataarray(data) and x is None and y is None:
            y_arr = _to_numpy_1d(data.values)
            if data.ndim == 1 and data.dims and data.dims[0] in data.coords:
                x_arr = _to_numpy_1d(data.coords[data.dims[0]].values)
            else:
                x_arr = np.arange(len(y_arr), dtype=np.float64)
            return x_arr, y_arr

        x_raw = _get_column(data, x)
        y_raw = _get_column(data, y)
        x_arr = _to_numpy_1d(x_raw) if x_raw is not None else None
        y_arr = _to_numpy_1d(y_raw) if y_raw is not None else None
        if x_arr is None and y_arr is not None:
            if _is_pandas_dataframe(data):
                x_arr = _to_numpy_1d(data.index)
            else:
                x_arr = np.arange(len(y_arr), dtype=np.float64)
        return x_arr, y_arr

    x_arr = _to_numpy_1d(x) if x is not None else None
    y_arr = _to_numpy_1d(y) if y is not None else None
    if x_arr is None and y_arr is not None:
        x_arr = np.arange(len(y_arr), dtype=np.float64)
    return x_arr, y_arr


def extract_grouped_hue(
    data: Any = None,
    x: Any = None,
    y: Any = None,
    hue: Any = None,
    by: Any = None,
) -> list[tuple[Any, dict[str, np.ndarray | None]]]:
    """Split `(x, y)` into ordered `(hue_label, group_data)` slices grouped by `hue` or `by`.

    Preserves order of first appearance of each hue level.
    """
    hue_key = hue if hue is not None else by
    x_arr, y_arr = extract_xy(data=data, x=x, y=y)

    if hue_key is None:
        return [(None, {"x": x_arr, "y": y_arr})]

    if data is not None and isinstance(hue_key, str):
        hue_raw = _get_column(data, hue_key)
    else:
        hue_raw = hue_key
    hue_arr = _to_numpy_1d(hue_raw)

    if x_arr is not None and len(x_arr) != len(hue_arr):
        raise ValueError(
            f"x length ({len(x_arr)}) does not match hue length ({len(hue_arr)})"
        )
    if y_arr is not None and len(y_arr) != len(hue_arr):
        raise ValueError(
            f"y length ({len(y_arr)}) does not match hue length ({len(hue_arr)})"
        )

    # Preserve order of first appearance
    hue_list = hue_arr.tolist()
    levels = list(dict.fromkeys(hue_list))

    groups: list[tuple[Any, dict[str, np.ndarray | None]]] = []
    for level in levels:
        if isinstance(level, float) and np.isnan(level):
            mask = np.array(
                [isinstance(v, float) and np.isnan(v) for v in hue_list],
                dtype=bool,
            )
        else:
            mask = np.array([v == level for v in hue_list], dtype=bool)
        grp_x = x_arr[mask] if x_arr is not None else None
        grp_y = y_arr[mask] if y_arr is not None else None
        groups.append((level, {"x": grp_x, "y": grp_y}))
    return groups


def compute_dodged_offsets(
    n_groups: int,
    total_width: float = 0.8,
) -> tuple[list[float], float]:
    """Compute center offsets and per-group width for `n_groups` dodged bars/boxes/violins.

    Matches `megaplot_core::compute_dodged_offsets`.
    """
    n = max(1, int(n_groups))
    w = float(total_width) / n
    offsets = [-0.5 * float(total_width) + (i + 0.5) * w for i in range(n)]
    return offsets, w * 0.9


def extract_1d_values(data: Any = None, key_or_values: Any = None) -> np.ndarray:
    """Extract a single 1D array from either a column name in `data` or direct array/sequence."""
    if data is not None and isinstance(key_or_values, str):
        return _to_numpy_1d(_get_column(data, key_or_values))
    return _to_numpy_1d(key_or_values)


def is_sequence_of_sequences(obj: Any) -> bool:
    """Check if `obj` is a 2D array or list/tuple of 1D sequences (not a string/bytes)."""
    if isinstance(obj, np.ndarray):
        return obj.ndim == 2
    if isinstance(obj, (str, bytes)):
        return False
    if isinstance(obj, Sequence) and len(obj) > 0:
        first = obj[0]
        return isinstance(first, (Sequence, np.ndarray)) and not isinstance(first, (str, bytes))
    return False
