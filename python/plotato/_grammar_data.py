"""Data preparation and axis-scale helpers for Plotato Grammar."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from ._typing import ArrayLike, DataContainer

import numpy as np

from . import data as _data
from .figure import Figure

_unwrap_data = _data.unwrap_data


def _has_arrow_c_stream(obj: Any) -> bool:
    """Return True if `obj` exposes the Apache Arrow PyCapsule stream interface."""
    return callable(getattr(obj, "__arrow_c_stream__", None))


def _prepare_native_data(data: ArrayLike | DataContainer) -> Any:
    """Prepare `data` for `_native.compile_grammar_py`.

    Prefers direct zero-copy Arrow C Stream ingestion (`__arrow_c_stream__`) for
    PyArrow, Polars, and DuckDB objects; normalizes pandas DataFrames, dicts,
    and other tabular objects into a `{str: np.ndarray}` column dict.
    """
    if data is None:
        return None
    raw = _unwrap_data(data)

    # Direct Arrow C Stream fast path (PyArrow Table/RecordBatch, Polars, DuckDB).
    if _has_arrow_c_stream(raw) and not _data._is_pandas_dataframe(raw):
        return raw

    # DuckDB relation fallback if older version lacks __arrow_c_stream__.
    if _data._is_duckdb_relation(raw):
        if hasattr(raw, "arrow") and callable(raw.arrow):
            arrow_tbl = raw.arrow()
            if _has_arrow_c_stream(arrow_tbl):
                return arrow_tbl
        fetched = raw.fetchnumpy()
        return {str(k): _normalize_col_array(v) for k, v in fetched.items()}

    # Polars DataFrame fallback.
    if _data._is_polars_dataframe(raw):
        if hasattr(raw, "to_arrow") and callable(raw.to_arrow):
            arrow_tbl = raw.to_arrow()
            if _has_arrow_c_stream(arrow_tbl):
                return arrow_tbl
        return {
            str(name): _normalize_col_array(raw.get_column(name))
            for name in raw.columns
        }

    # PyArrow Table fallback.
    if _data._is_pyarrow_table(raw):
        return {
            str(name): _normalize_col_array(_data._get_column(raw, name))
            for name in raw.column_names
        }

    # pandas DataFrame: convert each column cleanly to a typed 1D NumPy array.
    if _data._is_pandas_dataframe(raw):
        cols: dict[str, Any] = {}
        for col_name in raw.columns:
            cols[str(col_name)] = _normalize_col_array(raw[col_name])
        return cols

    # xarray Dataset.
    if _data._is_xarray_dataset(raw):
        cols = {}
        for k in list(raw.data_vars.keys()) + list(raw.coords.keys()):
            arr = np.asarray(raw[k].values)
            if arr.ndim == 1:
                cols[str(k)] = _normalize_col_array(arr)
        return cols

    # Dict / Mapping of column name -> 1D array/sequence.
    if isinstance(raw, Mapping):
        return {str(k): _normalize_col_array(v) for k, v in raw.items()}

    raise TypeError(
        f"Unsupported tabular data type {type(data).__name__!r}; expected a pandas DataFrame, "
        "Polars DataFrame, PyArrow Table, DuckDB relation, xarray Dataset, or dict of arrays"
    )


def _normalize_col_array(col: Any) -> Any:
    """Normalize a 1D column into a NumPy array or Python list compatible with Rust extraction."""
    arr = _data._to_numpy_1d(col)
    if np.ma.isMaskedArray(arr):
        mask = np.ma.getmaskarray(arr)
        base = np.asarray(arr.data)
        if not np.any(mask):
            arr = base
        elif base.dtype.kind == "f":
            arr = np.where(mask, np.nan, base)
        else:
            out = base.astype(object)
            out[mask] = None
            return out.tolist()
    if arr.dtype.kind in ("M",):
        # Convert datetime64 to Unix seconds float64.
        nat = np.isnat(arr)
        sec = arr.astype("datetime64[us]").astype(np.int64).astype(np.float64) / 1e6
        if np.any(nat):
            sec = np.where(nat, np.nan, sec)
        return np.ascontiguousarray(sec, dtype=np.float64)
    if arr.dtype.kind in ("f", "i", "u", "b"):
        return np.ascontiguousarray(arr)
    if arr.dtype.kind in ("U", "S"):
        return arr.tolist()
    # Object / nullable extension arrays: replace pd.NA / NaN cleanly.
    out_list: list[Any] = []
    for item in arr.tolist():
        if item is None:
            out_list.append(None)
        elif type(item).__name__ in ("NAType", "NaTType"):
            out_list.append(None)
        elif isinstance(item, (float, np.floating)) and np.isnan(float(item)):
            out_list.append(None)
        else:
            out_list.append(item)
    return out_list


def _figure_from_handle(handle: Any) -> Figure:
    """Wrap a native Rust `FigureHandle` into a live Python `Figure`."""
    return Figure._from_handle(handle)


def _build_axis_scale(
    kind: str,
    *,
    base: float,
    linthresh: float,
    linscale: float,
    linear_width: float,
) -> dict[str, Any]:
    k = str(kind).strip().lower()
    if k == "linear":
        return {"kind": "linear"}
    if k == "log":
        return {"kind": "log", "base": float(base)}
    if k == "symlog":
        return {
            "kind": "symlog",
            "linthresh": float(linthresh),
            "linscale": float(linscale),
            "base": float(base),
        }
    if k == "sqrt":
        return {"kind": "sqrt"}
    if k == "asinh":
        return {"kind": "asinh", "linear_width": float(linear_width)}
    raise ValueError(
        f"Unknown axis scale {kind!r}; expected 'linear', 'log', 'symlog', 'sqrt', or 'asinh'"
    )
