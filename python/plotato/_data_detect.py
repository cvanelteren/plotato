"""Tabular container detection and temporal/categorical array inspection for Plotato."""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

_PLAIN_NON_EXT_TYPES = (
    np.ndarray,
    list,
    tuple,
    dict,
    int,
    float,
    str,
    bytes,
    bool,
    type(None),
)
_NUMERIC_FAST_DTYPES = (
    np.dtype(np.float64),
    np.dtype(np.float32),
    np.dtype(np.int64),
    np.dtype(np.int32),
)


def _is_pandas_dataframe(obj: object) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    mod = getattr(type(obj), "__module__", "")
    return mod.startswith("pandas") and hasattr(obj, "columns") and hasattr(obj, "iloc")


def _is_polars_dataframe(obj: object) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    mod = getattr(type(obj), "__module__", "")
    return (
        mod.startswith("polars")
        and hasattr(obj, "columns")
        and hasattr(obj, "get_column")
    )


def _is_polars_series(obj: object) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    mod = getattr(type(obj), "__module__", "")
    return (
        mod.startswith("polars")
        and hasattr(obj, "dtype")
        and hasattr(obj, "to_numpy")
        and not hasattr(obj, "columns")
    )


def _is_polars_temporal_dtype(dtype: object) -> bool:
    if dtype is None:
        return False
    cls_name = type(dtype).__name__
    if cls_name in ("Date", "Datetime"):
        return True
    if isinstance(dtype, type) and dtype.__name__ in ("Date", "Datetime"):
        return True
    dtype_str = str(dtype)
    return dtype_str == "Date" or dtype_str.startswith("Datetime")


def _is_xarray_dataset(obj: object) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    mod = getattr(type(obj), "__module__", "")
    return mod.startswith("xarray") and hasattr(obj, "data_vars")


def _is_xarray_dataarray(obj: object) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    mod = getattr(type(obj), "__module__", "")
    return (
        mod.startswith("xarray")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and not hasattr(obj, "data_vars")
    )


def _is_pint_quantity(obj: object) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "magnitude")
        and hasattr(obj, "units")
    )


def _is_narwhals_object(obj: Any) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "to_native")
        and callable(obj.to_native)
    )


def _is_pyarrow_table(obj: Any) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "column_names")
        and hasattr(obj, "column")
        and callable(obj.column)
    )


def _is_duckdb_relation(obj: Any) -> bool:
    if type(obj) in _PLAIN_NON_EXT_TYPES:
        return False
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "fetchnumpy")
        and callable(obj.fetchnumpy)
    )


def _to_numpy_1d(val: Any) -> np.ndarray:
    """Convert a Series/DataArray/PyArrow/Narwhals/sequence/ndarray to a 1D NumPy array without unnecessary copies."""
    if type(val) is np.ndarray:
        return val if val.ndim == 1 else val.ravel()
    if _is_narwhals_object(val):
        native = val.to_native()
        if native is not val:
            return _to_numpy_1d(native)
    if _is_pint_quantity(val):
        val = val.magnitude
    if isinstance(val, np.ndarray):
        return val if val.ndim == 1 else np.ravel(val)
    if hasattr(val, "to_numpy") and callable(val.to_numpy):
        try:
            arr = val.to_numpy()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            try:
                arr = val.to_numpy(zero_copy_only=False)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                if hasattr(val, "to_list") and callable(val.to_list):
                    arr = np.asarray(val.to_list())
                else:
                    raise
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        return arr if arr.ndim == 1 else np.ravel(arr)
    if hasattr(val, "values") and not isinstance(val, Mapping):
        raw_vals = val.values
        if _is_pint_quantity(raw_vals):
            raw_vals = raw_vals.magnitude
        arr = np.asarray(raw_vals)
        return arr if arr.ndim == 1 else np.ravel(arr)
    arr = np.asarray(val)
    return arr if arr.ndim == 1 else np.ravel(arr)


def _get_column(data: Any, key: Any) -> Any:
    """Extract a column/variable from pandas, polars, pyarrow, duckdb, narwhals, xarray, or dict-like data."""
    if key is None:
        return None
    if not isinstance(key, str):
        return key
    if _is_narwhals_object(data):
        native = data.to_native()
        if native is not data:
            return _get_column(native, key)
    if isinstance(data, Mapping):
        return data[key]
    if _is_pyarrow_table(data):
        col = data.column(key)
        if hasattr(col, "to_numpy") and callable(col.to_numpy):
            try:
                return col.to_numpy(zero_copy_only=False)
            except TypeError:
                return col.to_numpy()
        return col
    if _is_duckdb_relation(data):
        fetched = data.fetchnumpy()
        if key in fetched:
            return fetched[key]
        raise KeyError(f"Column {key!r} not found in DuckDB relation")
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
    if (
        hasattr(data, "columns")
        and hasattr(data, "arrow")
        and callable(data.arrow)
        and not hasattr(data, "__getitem__")
    ):
        return _get_column(data.arrow(), key)
    return data[key]


def _is_cftime_scalar(obj: object) -> bool:
    """Return True if `obj` is a `cftime.datetime`-compatible scalar."""
    if obj is None or isinstance(
        obj, (bool, int, float, str, bytes, _dt.date, _dt.datetime, np.datetime64)
    ):
        return False
    if obj is np.ma.masked:
        return False
    mod = getattr(type(obj), "__module__", "")
    if mod.startswith("cftime"):
        return hasattr(obj, "year") and hasattr(obj, "month") and hasattr(obj, "day")
    return (
        hasattr(obj, "calendar")
        and hasattr(obj, "year")
        and hasattr(obj, "month")
        and hasattr(obj, "day")
        and hasattr(obj, "strftime")
    )


def is_datetime_scalar(obj: object) -> bool:
    """Return ``True`` if ``obj`` is a standard datetime scalar.

    Recognizes Python ``datetime.datetime``, ``datetime.date``,
    ``numpy.datetime64``, and ``pandas.Timestamp``/``NaTType``, while excluding
    booleans and ``cftime.datetime`` objects.

    Parameters
    ----------
    obj : Any
        Scalar candidate object (datetime, date, numeric, string, boolean, or
        ``None``) to inspect.

    Returns
    -------
    bool
        ``True`` if ``obj`` is a standard datetime/date scalar, else ``False``.
    """
    if obj is None or isinstance(obj, bool):
        return False
    if _is_cftime_scalar(obj):
        return False
    if isinstance(obj, (_dt.date, _dt.datetime, np.datetime64)):
        return True
    mod = getattr(type(obj), "__module__", "")
    cls_name = type(obj).__name__
    if mod.startswith("pandas") and cls_name in ("Timestamp", "NaTType"):
        return True
    return False


def datetime_scalar_to_unix_seconds(val: Any) -> float:
    """Convert a datetime scalar to Unix epoch seconds (``float``).

    Parameters
    ----------
    val : datetime.datetime, datetime.date, numpy.datetime64, or pandas.Timestamp
        Scalar temporal value to convert. ``NaT`` values map to ``float("nan")``.

    Returns
    -------
    float
        Seconds elapsed since ``1970-01-01T00:00:00Z`` (or ``NaN`` for ``NaT``).

    Raises
    ------
    TypeError
        If ``val`` is not a recognized datetime scalar.
    """
    if type(val).__name__ == "NaTType":
        return float("nan")
    if isinstance(val, np.datetime64):
        if np.isnat(val):
            return float("nan")
        if val.dtype == np.dtype("datetime64[ns]"):
            return float(val.astype(np.int64)) / 1e9
        return float(val.astype("datetime64[us]").astype(np.int64)) / 1e6
    epoch = _dt.datetime(1970, 1, 1)
    if isinstance(val, _dt.datetime):
        if val.tzinfo is not None:
            return float(val.timestamp())
        to_pydt = getattr(val, "to_pydatetime", None)
        py_dt: _dt.datetime = (
            cast("_dt.datetime", to_pydt()) if callable(to_pydt) else val
        )
        return float((py_dt - epoch).total_seconds())
    if isinstance(val, _dt.date):
        return float(
            (_dt.datetime(val.year, val.month, val.day) - epoch).total_seconds()
        )
    if hasattr(val, "to_pydatetime") and callable(val.to_pydatetime):
        raw_py_dt = val.to_pydatetime()
        if raw_py_dt is None or type(raw_py_dt).__name__ == "NaTType":
            return float("nan")
        return datetime_scalar_to_unix_seconds(raw_py_dt)
    raise TypeError(f"Expected a datetime scalar, got {type(val).__name__}: {val!r}")


def unwrap_coord_scalar(val: Any) -> Any:
    """Unwrap a single-element pandas Series/Index or NumPy array into its scalar value.

    Avoids pandas ``FutureWarning`` and ``TypeError`` when a 1-element Series of
    numeric or ``Timestamp`` values is passed to scalar reference-line APIs.

    Parameters
    ----------
    val : Any
        Scalar coordinate or single-element Series, Index, or NumPy array.

    Returns
    -------
    Any
        Unwrapped scalar value if ``val`` is a 1-element container, else ``val``.
    """
    if val is None or isinstance(val, (str, bytes, bool, int, float)):
        return val
    mod = getattr(type(val), "__module__", "")
    if mod.startswith("pandas") and hasattr(val, "iloc") and hasattr(val, "__len__"):
        if len(val) == 1:
            return val.iloc[0]
    elif (
        mod.startswith("pandas")
        and type(val).__name__.endswith("Index")
        and hasattr(val, "__len__")
    ):
        if len(val) == 1:
            return val[0]
    elif isinstance(val, np.ndarray) and val.size == 1:
        return val.ravel()[0]
    return val


def coerce_coord_scalar(val: Any) -> float:
    """Coerce a coordinate scalar (numeric or datetime) to ``float``.

    Parameters
    ----------
    val : int, float, numpy.number, datetime scalar, or 1-element Series/array
        Numeric coordinate or datetime scalar (converted to Unix seconds when
        temporal).

    Returns
    -------
    float
        Floating-point coordinate value suitable for axis bounds and ticks.
    """
    val = unwrap_coord_scalar(val)
    if is_datetime_scalar(val):
        return datetime_scalar_to_unix_seconds(val)
    return float(val)


def _is_stdlib_datetime_scalar(obj: object) -> bool:
    """Return True if `obj` is a Python `datetime.datetime`, `datetime.date`, `np.datetime64`, or `pd.Timestamp`."""
    return is_datetime_scalar(obj)


def _first_non_null_object(arr: np.ndarray) -> object:
    for item in arr.ravel():
        if item is None or item is np.ma.masked:
            continue
        if isinstance(item, float) and np.isnan(item):
            continue
        if isinstance(item, np.datetime64) and np.isnat(item):
            continue
        return item
    return None


def is_cftime_array(arr: Any) -> bool:
    """Return ``True`` if ``arr`` holds ``cftime.datetime`` objects (including ``xarray.CFTimeIndex``).

    Returns ``False`` for ``pandas.DatetimeIndex``, ``numpy.datetime64``, Python
    ``datetime``/``date``, numeric arrays, and string/categorical arrays.

    Parameters
    ----------
    arr : array-like, xarray.DataArray, pandas/Polars Series, or Sequence
        1D or N-D container whose first non-null element is inspected for
        CF-calendar datetime semantics.

    Returns
    -------
    bool
        ``True`` if ``arr`` contains ``cftime.datetime`` values, else ``False``.
    """
    if type(arr) is np.ndarray:
        if arr.dtype != object or arr.size == 0:
            return False
        first = _first_non_null_object(arr)
        return _is_cftime_scalar(first)
    if arr is None or isinstance(arr, (str, bytes, Mapping)):
        return False
    if _is_narwhals_object(arr):
        native = arr.to_native()
        if native is not arr:
            return is_cftime_array(native)
    cls_name = type(arr).__name__
    mod = getattr(type(arr), "__module__", "")
    if cls_name == "CFTimeIndex":
        return True
    if cls_name == "DatetimeIndex" and mod.startswith("pandas"):
        return False
    if isinstance(arr, np.ndarray):
        if arr.dtype != object or arr.size == 0:
            return False
        first = _first_non_null_object(arr)
        return _is_cftime_scalar(first)
    if _is_xarray_dataarray(arr):
        raw_vals = arr.values
        if isinstance(raw_vals, np.ndarray):
            return is_cftime_array(raw_vals)
    if hasattr(arr, "to_numpy") and callable(arr.to_numpy):
        try:
            np_arr = np.asarray(arr.to_numpy())
        except (AttributeError, RuntimeError, TypeError, ValueError):
            try:
                np_arr = np.asarray(arr.to_numpy(zero_copy_only=False))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                return False
        return is_cftime_array(np_arr)
    if hasattr(arr, "values") and not isinstance(arr, Mapping):
        try:
            np_arr = np.asarray(arr.values)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False
        return is_cftime_array(np_arr)
    if isinstance(arr, Sequence):
        for item in arr:
            if item is None or item is np.ma.masked:
                continue
            if isinstance(item, float) and np.isnan(item):
                continue
            return _is_cftime_scalar(item)
        return False
    return False


def is_datetime_array(arr: Any) -> bool:
    """Return ``True`` if ``arr`` holds standard datetime or date values.

    Recognizes ``numpy.datetime64``, ``pandas.DatetimeIndex``, Polars temporal
    ``Series``, and sequences of Python ``datetime.datetime`` or ``datetime.date``
    objects (excluding ``cftime`` calendars).

    Parameters
    ----------
    arr : array-like, pandas.Index, Polars Series, xarray.DataArray, or Sequence
        Container to inspect for standard temporal values.

    Returns
    -------
    bool
        ``True`` if ``arr`` contains standard datetime/date values, else ``False``.
    """
    if type(arr) is np.ndarray:
        kind = arr.dtype.kind
        if kind in "fiu":
            return False
        if kind == "M":
            return True
        if arr.dtype == object and arr.size > 0:
            first = _first_non_null_object(arr)
            return _is_stdlib_datetime_scalar(first)
        return False
    if arr is None or isinstance(arr, (str, bytes, Mapping)):
        return False
    if _is_narwhals_object(arr):
        native = arr.to_native()
        if native is not arr:
            return is_datetime_array(native)
    if _is_polars_series(arr) and _is_polars_temporal_dtype(
        getattr(arr, "dtype", None)
    ):
        return True
    cls_name = type(arr).__name__
    mod = getattr(type(arr), "__module__", "")
    if cls_name == "CFTimeIndex":
        return False
    if cls_name == "DatetimeIndex" and mod.startswith("pandas"):
        return True
    if isinstance(arr, np.ndarray):
        if np.issubdtype(arr.dtype, np.datetime64):
            return True
        if arr.dtype == object and arr.size > 0:
            first = _first_non_null_object(arr)
            return _is_stdlib_datetime_scalar(first)
        return False
    if _is_xarray_dataarray(arr):
        return is_datetime_array(np.asarray(arr.values))
    if hasattr(arr, "to_numpy") and callable(arr.to_numpy):
        try:
            np_arr = np.asarray(arr.to_numpy())
        except (AttributeError, RuntimeError, TypeError, ValueError):
            try:
                np_arr = np.asarray(arr.to_numpy(zero_copy_only=False))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                if hasattr(arr, "to_list") and callable(arr.to_list):
                    try:
                        np_arr = np.asarray(arr.to_list())
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        return False
                else:
                    return False
        return is_datetime_array(np_arr)
    if hasattr(arr, "values") and not isinstance(arr, Mapping):
        try:
            return is_datetime_array(np.asarray(arr.values))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False
    if isinstance(arr, Sequence):
        for item in arr:
            if item is None or item is np.ma.masked:
                continue
            if isinstance(item, float) and np.isnan(item):
                continue
            return _is_stdlib_datetime_scalar(item)
        return False
    return False


def is_categorical_array(arr: np.ndarray) -> bool:
    """Return ``True`` if the NumPy array holds strings, bytes, or text objects.

    Parameters
    ----------
    arr : numpy.ndarray
        NumPy array whose dtype and (for ``object`` arrays) elements are checked
        for string/bytes categorical values.

    Returns
    -------
    bool
        ``True`` for Unicode, byte-string, StringDType, or string-containing
        object arrays; ``False`` otherwise.
    """
    if arr.dtype.kind in ("U", "S", "T"):
        return True
    if arr.dtype == object:
        for item in arr:
            if isinstance(item, (str, bytes)):
                return True
        return False
    return False


def _datetime_array_to_unix_seconds(arr: np.ndarray) -> np.ndarray:
    """Convert a `datetime64` or Python `datetime`/`date` 1D array to Unix seconds (float64)."""
    if np.issubdtype(arr.dtype, np.datetime64):
        nat_mask = np.isnat(arr)
        if arr.dtype == np.dtype("datetime64[ns]"):
            ns = arr.astype(np.int64)
            secs = ns.astype(np.float64) / 1e9
        else:
            us = arr.astype("datetime64[us]").astype(np.int64)
            secs = us.astype(np.float64) / 1e6
        if np.any(nat_mask):
            secs = np.where(nat_mask, np.nan, secs)
        return secs
    epoch = _dt.datetime(1970, 1, 1)
    out = np.empty(arr.size, dtype=np.float64)
    for i, item in enumerate(arr.ravel()):
        if (
            item is None
            or item is np.ma.masked
            or type(item).__name__ == "NaTType"
            or (isinstance(item, (float, np.floating)) and math.isnan(item))
        ):
            out[i] = np.nan
        elif isinstance(item, np.datetime64):
            if np.isnat(item):
                out[i] = np.nan
            elif item.dtype == np.dtype("datetime64[ns]"):
                out[i] = float(item.astype(np.int64)) / 1e9
            else:
                out[i] = float(item.astype("datetime64[us]").astype(np.int64)) / 1e6
        elif isinstance(item, _dt.datetime):
            if item.tzinfo is not None:
                out[i] = float(item.timestamp())
            else:
                to_pydt = getattr(item, "to_pydatetime", None)
                py_dt: _dt.datetime = (
                    cast("_dt.datetime", to_pydt()) if callable(to_pydt) else item
                )
                out[i] = (py_dt - epoch).total_seconds()
        elif isinstance(item, _dt.date):
            out[i] = (
                _dt.datetime(item.year, item.month, item.day) - epoch
            ).total_seconds()
        else:
            out[i] = float(item)
    return out


def _cftime_array_to_day_offsets(arr: np.ndarray) -> np.ndarray:
    """Convert a 1D `cftime.datetime` object array to float64 day offsets from the first valid date."""
    flat = arr.ravel()
    t0 = _first_non_null_object(flat)
    if t0 is None:
        return np.full(flat.size, np.nan, dtype=np.float64)
    out = np.empty(flat.size, dtype=np.float64)
    for i, item in enumerate(flat):
        if item is None or item is np.ma.masked:
            out[i] = np.nan
        else:
            delta = item - t0
            out[i] = delta.days + (delta.seconds + delta.microseconds / 1e6) / 86400.0
    return out


def to_numeric_or_categorical(
    val: Any,
) -> tuple[np.ndarray, list[str] | None, bool]:
    """Normalize a 1D input into ``(numeric_array, category_labels_or_None, is_datetime)``.

    Preserves zero-copy ``float64``, ``float32``, ``int64``, and ``int32`` NumPy
    arrays when possible, converts standard datetimes to Unix seconds, converts
    ``cftime`` arrays to day offsets, and maps strings to integer positions with
    first-appearance category labels.

    Parameters
    ----------
    val : array-like, Series, DataArray, Narwhals object, or Sequence
        1D numeric, temporal, or categorical input sequence to normalize.

    Returns
    -------
    tuple[numpy.ndarray, list[str] | None, bool]
        Three-tuple ``(numeric_positions, category_labels, is_datetime)`` where
        ``category_labels`` is non-``None`` only for categorical inputs and
        ``is_datetime`` is ``True`` for standard datetime inputs.
    """
    if type(val) is np.ndarray:
        arr = val if val.ndim == 1 else val.ravel()
        if arr.dtype in _NUMERIC_FAST_DTYPES:
            return arr, None, False
        val_is_polars_dt = False
    else:
        if _is_narwhals_object(val):
            native = val.to_native()
            if native is not val:
                return to_numeric_or_categorical(native)
        val_is_polars_dt = _is_polars_series(val) and _is_polars_temporal_dtype(
            getattr(val, "dtype", None)
        )
        arr = _to_numpy_1d(val)
    if is_cftime_array(arr):
        return _cftime_array_to_day_offsets(arr), None, False
    if val_is_polars_dt or is_datetime_array(arr):
        return _datetime_array_to_unix_seconds(arr), None, True
    if is_categorical_array(arr):
        labels = list(dict.fromkeys(str(v) for v in arr))
        index_map = {lbl: float(idx) for idx, lbl in enumerate(labels)}
        positions = np.array([index_map[str(v)] for v in arr], dtype=np.float64)
        return positions, labels, False
    if arr.dtype in (np.float64, np.float32, np.int64, np.int32):
        return arr, None, False
    return np.asarray(arr, dtype=np.float64), None, False
