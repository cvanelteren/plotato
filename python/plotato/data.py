"""Data-aware extraction helpers for NumPy, pandas, polars, pyarrow, duckdb, narwhals, xarray, and dicts."""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _plotato as _native


def _is_pandas_dataframe(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return mod.startswith("pandas") and hasattr(obj, "columns") and hasattr(obj, "iloc")


def _is_polars_dataframe(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return (
        mod.startswith("polars")
        and hasattr(obj, "columns")
        and hasattr(obj, "get_column")
    )


def _is_polars_series(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return (
        mod.startswith("polars")
        and hasattr(obj, "dtype")
        and hasattr(obj, "to_numpy")
        and not hasattr(obj, "columns")
    )


def _is_polars_temporal_dtype(dtype: Any) -> bool:
    if dtype is None:
        return False
    cls_name = type(dtype).__name__
    if cls_name in ("Date", "Datetime"):
        return True
    if isinstance(dtype, type) and dtype.__name__ in ("Date", "Datetime"):
        return True
    dtype_str = str(dtype)
    return dtype_str == "Date" or dtype_str.startswith("Datetime")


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


def _is_pint_quantity(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "magnitude")
        and hasattr(obj, "units")
    )


def _is_narwhals_object(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "to_native")
        and callable(obj.to_native)
    )


def _is_pyarrow_table(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "column_names")
        and hasattr(obj, "column")
        and callable(obj.column)
    )


def _is_duckdb_relation(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "fetchnumpy")
        and callable(obj.fetchnumpy)
    )


def _to_numpy_1d(val: Any) -> np.ndarray:
    """Convert a Series/DataArray/PyArrow/Narwhals/sequence/ndarray to a 1D NumPy array without unnecessary copies."""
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
        except Exception:
            try:
                arr = val.to_numpy(zero_copy_only=False)
            except Exception:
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


def _is_cftime_scalar(obj: Any) -> bool:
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


def is_datetime_scalar(obj: Any) -> bool:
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
        py_dt = val.to_pydatetime() if hasattr(val, "to_pydatetime") else val
        return float((py_dt - epoch).total_seconds())
    if isinstance(val, _dt.date):
        return float(
            (_dt.datetime(val.year, val.month, val.day) - epoch).total_seconds()
        )
    if hasattr(val, "to_pydatetime") and callable(val.to_pydatetime):
        py_dt = val.to_pydatetime()
        if py_dt is None or type(py_dt).__name__ == "NaTType":
            return float("nan")
        return datetime_scalar_to_unix_seconds(py_dt)
    raise TypeError(f"Expected a datetime scalar, got {type(val).__name__}: {val!r}")


def coerce_coord_scalar(val: Any) -> float:
    """Coerce a coordinate scalar (numeric or datetime) to ``float``.

    Parameters
    ----------
    val : int, float, numpy.number, or datetime scalar
        Numeric coordinate or datetime scalar (converted to Unix seconds when
        temporal).

    Returns
    -------
    float
        Floating-point coordinate value suitable for axis bounds and ticks.
    """
    if is_datetime_scalar(val):
        return datetime_scalar_to_unix_seconds(val)
    return float(val)


def _is_stdlib_datetime_scalar(obj: Any) -> bool:
    """Return True if `obj` is a Python `datetime.datetime`, `datetime.date`, `np.datetime64`, or `pd.Timestamp`."""
    return is_datetime_scalar(obj)


def _first_non_null_object(arr: np.ndarray) -> Any:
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
        except Exception:
            try:
                np_arr = np.asarray(arr.to_numpy(zero_copy_only=False))
            except Exception:
                return False
        return is_cftime_array(np_arr)
    if hasattr(arr, "values") and not isinstance(arr, Mapping):
        try:
            np_arr = np.asarray(arr.values)
        except Exception:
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
        except Exception:
            try:
                np_arr = np.asarray(arr.to_numpy(zero_copy_only=False))
            except Exception:
                if hasattr(arr, "to_list") and callable(arr.to_list):
                    try:
                        np_arr = np.asarray(arr.to_list())
                    except Exception:
                        return False
                else:
                    return False
        return is_datetime_array(np_arr)
    if hasattr(arr, "values") and not isinstance(arr, Mapping):
        try:
            return is_datetime_array(np.asarray(arr.values))
        except Exception:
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
                py_dt = item.to_pydatetime() if hasattr(item, "to_pydatetime") else item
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


def encode_categories_with_order(
    val: Any,
    ordered_categories: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Encode a categorical or discrete 1D array to float positions using a shared category order.

    Parameters
    ----------
    val : array-like, Series, or Sequence
        1D sequence of categorical or discrete values to encode as strings.
    ordered_categories : list[str], optional
        Existing ordered category vocabulary to align indices against; any unseen
        labels encountered in ``val`` are appended in order of first appearance.

    Returns
    -------
    tuple[numpy.ndarray, list[str]]
        Pair ``(positions, categories)`` containing ``float64`` indices and the
        complete ordered category label list.
    """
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
    """Extract ``(x_array, y_array)`` from NumPy arrays, dicts, pandas, Polars, or xarray objects.

    Parameters
    ----------
    data : Mapping, DataFrame, Table, Relation, xarray.Dataset, xarray.DataArray, or None, optional
        Optional tabular or labeled container from which string column/variable
        keys ``x`` and ``y`` are extracted.
    x : str or array-like, optional
        Column name in ``data`` or direct 1D x-coordinate sequence. When omitted
        and ``y`` is given, defaults to a pandas index or ``0, 1, ..., N - 1``.
    y : str or array-like, optional
        Column name in ``data`` or direct 1D y-coordinate sequence.

    Returns
    -------
    tuple[numpy.ndarray | None, numpy.ndarray | None]
        Pair ``(x_array, y_array)`` of 1D NumPy arrays (or ``None`` when omitted).
    """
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
    include_indices: bool = False,
    values: Any = None,
) -> list[tuple[Any, dict[str, np.ndarray | None]]]:
    """Split ``(x, y)`` into ordered ``(hue_label, group_data)`` slices grouped by ``hue`` or ``by``.

    Preserves order of first appearance of each hue level and collapses all
    ``NaN`` group keys into a single group. Also supports slicing ``xarray``
    ``DataArray`` or ``Dataset`` objects along a named dimension.

    Parameters
    ----------
    data : Mapping, DataFrame, xarray.Dataset, xarray.DataArray, or None, optional
        Optional tabular or labeled container used to resolve string column or
        dimension keys.
    x : str or array-like, optional
        X-coordinate column name or direct 1D array.
    y : str or array-like, optional
        Y-coordinate column name or direct 1D array.
    hue : str or array-like, optional
        Grouping column/dimension name or direct 1D grouping sequence.
    by : str or array-like, optional
        Alias for ``hue`` used when ``hue`` is ``None``.
    include_indices : bool, default: False
        If ``True``, include an ``"indices"`` integer index array in each
        returned group dictionary.
    values : str or array-like, optional
        Optional auxiliary value variable/array sliced alongside ``x`` and ``y``
        for xarray dimension grouping.

    Returns
    -------
    list[tuple[Any, dict[str, numpy.ndarray | None]]]
        Ordered list of ``(hue_label, {"x": ..., "y": ...})`` pairs (plus
        optional ``"indices"`` and ``"values"`` entries).

    Raises
    ------
    ValueError
        If array lengths mismatch or xarray coordinate alignment fails.
    """
    hue_key = hue if hue is not None else by

    # Handle xarray DataArray / Dataset slicing along a dimension named `hue` / `by`
    if data is not None and hue_key is not None and isinstance(hue_key, str):
        xr_target: Any = None
        if _is_xarray_dataarray(data) and hue_key in getattr(data, "dims", ()):
            xr_target = data
        elif (
            _is_xarray_dataset(data)
            and isinstance(y, str)
            and y in data.data_vars
            and hue_key in getattr(data[y], "dims", ())
        ):
            xr_target = data[y]
        if xr_target is not None:
            xr_values: Any = None
            np_values_aligned: np.ndarray | None = None
            hue_axis: int | None = None
            if values is not None:
                if isinstance(values, str):
                    if _is_xarray_dataset(data) and (
                        values in data.data_vars or values in data.coords
                    ):
                        xr_values = data[values]
                    elif _is_xarray_dataarray(data) and values in getattr(
                        data, "coords", ()
                    ):
                        xr_values = data.coords[values]
                elif _is_xarray_dataarray(values):
                    xr_values = values
                else:
                    val_np = np.asarray(values)
                    if val_np.shape == xr_target.shape:
                        np_values_aligned = val_np
                        hue_axis = list(xr_target.dims).index(hue_key)
            has_hue_coord = hue_key in xr_target.coords
            hue_index = (
                xr_target.get_index(hue_key)
                if has_hue_coord and hasattr(xr_target, "get_index")
                else None
            )
            if has_hue_coord:
                coord_vals = xr_target.coords[hue_key].values.tolist()
            else:
                coord_vals = list(range(int(xr_target.sizes[hue_key])))
            if (
                xr_values is not None
                and has_hue_coord
                and hue_key in getattr(xr_values, "indexes", ())
                and not xr_values.indexes[hue_key].is_unique
            ):
                raise ValueError(
                    f"values has duplicate coordinate labels along dimension {hue_key!r}"
                )
            xr_groups: list[tuple[Any, dict[str, np.ndarray | None]]] = []
            for idx, lvl in enumerate(coord_vals):
                sub = xr_target.isel({hue_key: idx})
                sub_y = _to_numpy_1d(sub.values)
                if isinstance(x, str) and x in sub.coords:
                    sub_x = _to_numpy_1d(sub.coords[x].values)
                elif x is not None and not isinstance(x, str):
                    sub_x = _to_numpy_1d(x)
                elif sub.ndim == 1 and sub.dims and sub.dims[0] in sub.coords:
                    sub_x = _to_numpy_1d(sub.coords[sub.dims[0]].values)
                else:
                    sub_x = np.arange(len(sub_y), dtype=np.float64)
                entry: dict[str, np.ndarray | None] = {"x": sub_x, "y": sub_y}
                if xr_values is not None:
                    if hue_key in getattr(xr_values, "dims", ()):
                        if has_hue_coord and hue_key in getattr(
                            xr_values, "coords", ()
                        ):
                            sel_label = (
                                hue_index[idx]
                                if hue_index is not None
                                else xr_target.coords[hue_key].values[idx]
                            )
                            try:
                                sub_v_da = xr_values.sel({hue_key: sel_label})
                            except KeyError as exc:
                                raise ValueError(
                                    f"values is missing coordinate label {sel_label!r} along dimension {hue_key!r}"
                                ) from exc
                            if hue_key in getattr(sub_v_da, "dims", ()):
                                raise ValueError(
                                    f"values has non-unique coordinate label {sel_label!r} along dimension {hue_key!r}"
                                )
                        else:
                            if xr_values.sizes[hue_key] != xr_target.sizes[hue_key]:
                                raise ValueError(
                                    f"values size ({xr_values.sizes[hue_key]}) along dimension {hue_key!r} "
                                    f"does not match target size ({xr_target.sizes[hue_key]})"
                                )
                            sub_v_da = xr_values.isel({hue_key: idx})
                    else:
                        sub_v_da = xr_values
                    for dim in sub.dims:
                        if (
                            dim in getattr(sub, "coords", ())
                            and dim in getattr(sub_v_da, "dims", ())
                            and dim in getattr(sub_v_da, "coords", ())
                        ):
                            if (
                                dim in getattr(sub_v_da, "indexes", ())
                                and not sub_v_da.indexes[dim].is_unique
                            ):
                                raise ValueError(
                                    f"values has duplicate coordinate labels along dimension {dim!r}"
                                )
                            try:
                                sub_v_da = sub_v_da.sel({dim: sub.coords[dim]})
                            except KeyError as exc:
                                raise ValueError(
                                    f"values coordinate mismatch along dimension {dim!r}"
                                ) from exc
                    if (
                        sub.dims
                        and tuple(getattr(sub_v_da, "dims", ())) != tuple(sub.dims)
                        and set(getattr(sub_v_da, "dims", ())) == set(sub.dims)
                    ):
                        sub_v_da = sub_v_da.transpose(*sub.dims)
                    entry["values"] = _to_numpy_1d(sub_v_da.values)
                elif np_values_aligned is not None and hue_axis is not None:
                    entry["values"] = _to_numpy_1d(
                        np.take(np_values_aligned, idx, axis=hue_axis)
                    )
                xr_groups.append((lvl, entry))
            return xr_groups

    x_arr, y_arr = extract_xy(data=data, x=x, y=y)

    if hue_key is None:
        entry: dict[str, np.ndarray | None] = {"x": x_arr, "y": y_arr}
        if include_indices:
            n_pts = (
                len(y_arr)
                if y_arr is not None
                else (len(x_arr) if x_arr is not None else 0)
            )
            entry["indices"] = np.arange(n_pts, dtype=np.intp)
        return [(None, entry)]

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

    # Preserve order of first appearance in single-pass O(N) while collapsing all NaNs into one group
    nan_key = object()
    buckets: dict[Any, tuple[Any, list[int]]] = {}
    for idx, val in enumerate(hue_arr.tolist()):
        key = (
            nan_key
            if isinstance(val, (float, np.floating)) and math.isnan(val)
            else val
        )
        entry = buckets.get(key)
        if entry is None:
            buckets[key] = (val, [idx])
        else:
            entry[1].append(idx)

    groups: list[tuple[Any, dict[str, np.ndarray | None]]] = []
    for level, indices in buckets.values():
        idx_arr = np.asarray(indices, dtype=np.intp)
        grp_x = x_arr[idx_arr] if x_arr is not None else None
        grp_y = y_arr[idx_arr] if y_arr is not None else None
        gdict: dict[str, np.ndarray | None] = {"x": grp_x, "y": grp_y}
        if include_indices:
            gdict["indices"] = idx_arr
        groups.append((level, gdict))
    return groups


def compute_dodged_offsets(
    n_groups: int,
    total_width: float = 0.8,
) -> tuple[list[float], float]:
    """Compute center offsets and per-group width for ``n_groups`` dodged bars/boxes/violins.

    Delegates to ``plotato_core::compute_dodged_offsets``.

    Parameters
    ----------
    n_groups : int
        Number of side-by-side groups per category position (clamped to ``>= 1``).
    total_width : float, default: 0.8
        Total horizontal span occupied by all dodged items at a single tick.

    Returns
    -------
    tuple[list[float], float]
        Pair ``(offsets, item_width)`` giving each group's center offset around
        ``0.0`` and the width of an individual dodged bar/box/violin.
    """
    n = max(1, int(n_groups))
    w_tot = float(total_width)
    offsets, item_w = _native.compute_dodged_offsets(n, w_tot)
    return [float(v) for v in offsets], float(item_w)


def extract_1d_values(data: Any = None, key_or_values: Any = None) -> np.ndarray:
    """Extract a single 1D NumPy array from a column key in ``data`` or direct sequence.

    Parameters
    ----------
    data : Mapping, DataFrame, Table, xarray object, or None, optional
        Tabular container used when ``key_or_values`` is a column-name string.
    key_or_values : str or array-like, optional
        Column/variable name inside ``data``, or a direct 1D array/Series/sequence.

    Returns
    -------
    numpy.ndarray
        1D NumPy array containing the extracted values.
    """
    if data is not None and isinstance(key_or_values, str):
        return _to_numpy_1d(_get_column(data, key_or_values))
    return _to_numpy_1d(key_or_values)


def finite_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous ``[start, end)`` index slices where ``mask`` is ``True``.

    Parameters
    ----------
    mask : numpy.ndarray
        1D boolean validity mask (for example ``np.isfinite(x) & np.isfinite(y)``).

    Returns
    -------
    list[tuple[int, int]]
        Ordered list of half-open ``(start, end)`` index ranges of consecutive
        ``True`` entries.
    """
    runs: list[tuple[int, int]] = []
    n = int(mask.size)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j]:
            j += 1
        runs.append((i, j))
        i = j
    return runs


def split_negpos_runs(
    t_arr: np.ndarray,
    a_arr: np.ndarray,
    b_arr: np.ndarray,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    """Split a finite run ``(t, a, b)`` into positive and negative sub-runs with crossing interpolation.

    Where ``a - b`` changes sign between adjacent samples, inserts the exact
    linearly interpolated crossing point so filled positive (``a >= b``) and
    negative (``a < b``) polygons meet cleanly without gaps.

    Parameters
    ----------
    t_arr : numpy.ndarray
        1D independent coordinate array (length ``N``).
    a_arr : numpy.ndarray
        1D primary curve array (length ``N``).
    b_arr : numpy.ndarray
        1D reference/baseline curve array (length ``N``).

    Returns
    -------
    tuple[list[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]], list[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]]]
        Pair ``(pos_runs, neg_runs)``, each a list of ``(t, a, b)`` ``float64``
        arrays for contiguous ``a >= b`` and ``a < b`` intervals.
    """
    n = int(t_arr.size)
    if n < 2:
        return [], []

    d = a_arr - b_arr
    intervals: list[tuple[float, float, float, float, float, float, bool]] = []
    for i in range(n - 1):
        t0, t1 = float(t_arr[i]), float(t_arr[i + 1])
        a0, a1 = float(a_arr[i]), float(a_arr[i + 1])
        b0, b1 = float(b_arr[i]), float(b_arr[i + 1])
        d0, d1 = float(d[i]), float(d[i + 1])
        if (d0 > 0.0 and d1 < 0.0) or (d0 < 0.0 and d1 > 0.0):
            frac = abs(d0) / (abs(d0) + abs(d1))
            tc = t0 + frac * (t1 - t0)
            ac = a0 + frac * (a1 - a0)
            bc = b0 + frac * (b1 - b0)
            intervals.append((t0, a0, b0, tc, ac, bc, d0 > 0.0))
            intervals.append((tc, ac, bc, t1, a1, b1, d1 > 0.0))
        else:
            is_pos = (d0 >= 0.0) if (d0 != 0.0 or d1 == 0.0) else (d1 > 0.0)
            intervals.append((t0, a0, b0, t1, a1, b1, is_pos))

    pos_runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    neg_runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if not intervals:
        return pos_runs, neg_runs

    cur_pos = intervals[0][6]
    ts = [intervals[0][0], intervals[0][3]]
    as_ = [intervals[0][1], intervals[0][4]]
    bs_ = [intervals[0][2], intervals[0][5]]
    for t0, a0, b0, t1, a1, b1, is_pos in intervals[1:]:
        if is_pos == cur_pos and t0 == ts[-1] and a0 == as_[-1] and b0 == bs_[-1]:
            ts.append(t1)
            as_.append(a1)
            bs_.append(b1)
        else:
            seg = (
                np.asarray(ts, dtype=np.float64),
                np.asarray(as_, dtype=np.float64),
                np.asarray(bs_, dtype=np.float64),
            )
            (pos_runs if cur_pos else neg_runs).append(seg)
            cur_pos = is_pos
            ts = [t0, t1]
            as_ = [a0, a1]
            bs_ = [b0, b1]

    seg = (
        np.asarray(ts, dtype=np.float64),
        np.asarray(as_, dtype=np.float64),
        np.asarray(bs_, dtype=np.float64),
    )
    (pos_runs if cur_pos else neg_runs).append(seg)
    return pos_runs, neg_runs


def unwrap_data(data: Any) -> Any:
    """Recursively unwrap Narwhals containers to their native tabular object.

    Parameters
    ----------
    data : Any
        Narwhals ``DataFrame``/``Series`` wrapper or any native Python/tabular
        object (returned unchanged when not a Narwhals wrapper).

    Returns
    -------
    Any
        Underlying native container (for example pandas, Polars, or PyArrow).
    """
    seen: set[int] = set()
    cur = data
    while _is_narwhals_object(cur) and id(cur) not in seen:
        seen.add(id(cur))
        nxt = cur.to_native()
        if nxt is cur:
            break
        cur = nxt
    return cur


def unwrap_container(obj: Any, *, unwrap_pint: bool = True) -> Any:
    """Unwrap Narwhals wrappers and optionally Pint physical quantities.

    Parameters
    ----------
    obj : Any
        Input Narwhals wrapper, Pint ``Quantity``, array, Series, or scalar.
    unwrap_pint : bool, default: True
        If ``True``, extract ``.magnitude`` from Pint ``Quantity`` objects.

    Returns
    -------
    Any
        Unwrapped native object or raw numeric magnitude.
    """
    cur = unwrap_data(obj)
    if unwrap_pint and _is_pint_quantity(cur):
        return cur.magnitude
    return cur


def is_missing_scalar(val: Any, *, nonfinite_is_missing: bool = False) -> bool:
    """Return ``True`` for ``None``, ``NaN``, masked scalars, ``pd.NA``, or ``NaT``.

    Parameters
    ----------
    val : Any
        Scalar element to test (numeric, complex, temporal, boolean, masked, or
        ``None``). Booleans always return ``False``.
    nonfinite_is_missing : bool, default: False
        If ``True``, also classify ``+inf`` and ``-inf`` floats as missing.

    Returns
    -------
    bool
        ``True`` if ``val`` represents a missing scalar, else ``False``.
    """
    if val is None or val is np.ma.masked:
        return True
    if isinstance(val, (bool, np.bool_)):
        return False
    if type(val).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(val, np.datetime64):
        return bool(np.isnat(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return (not math.isfinite(fv)) if nonfinite_is_missing else math.isnan(fv)
    if isinstance(val, (complex, np.complexfloating)):
        return math.isnan(val.real) or math.isnan(val.imag)
    return False


def unwrap_raw(values: Any, *, data: Any = None, name: str = "values") -> Any:
    """Resolve optional ``data[values]`` columns and unwrap Narwhals/Pint containers.

    Parameters
    ----------
    values : str or array-like
        Column/variable name inside ``data`` when ``data`` is supplied, or a
        direct array, Series, Quantity, or sequence.
    data : Mapping, DataFrame, Table, xarray object, or None, optional
        Optional tabular container from which string ``values`` is extracted.
    name : str, default: "values"
        Parameter label included in error messages when validation fails.

    Returns
    -------
    Any
        Unwrapped raw array-like or Series ready for NumPy coercion.

    Raises
    ------
    TypeError
        If ``values`` is a ``str`` or ``bytes`` while ``data`` is ``None``.
    """
    if data is not None and isinstance(values, str):
        raw = _get_column(unwrap_container(data, unwrap_pint=False), values)
    elif isinstance(values, (str, bytes)):
        raise TypeError(
            f"{name} cannot be a string unless 'data' is provided (got {values!r})"
        )
    else:
        raw = values
    return unwrap_container(raw, unwrap_pint=True)


def raw_to_numpy_array(raw: Any, *, preserve_complex: bool = False) -> np.ndarray:
    """Convert a Series, DataArray, PyArrow Array, MaskedArray, or iterable to an ndarray.

    Parameters
    ----------
    raw : array-like, Series, DataArray, MaskedArray, or Iterable
        Input container to materialize as a NumPy ``ndarray``. Masked entries
        are filled with ``NaN``.
    preserve_complex : bool, default: False
        If ``True``, avoid forcing ``dtype=float64`` via ``to_numpy`` so complex
        dtypes remain detectable by downstream validators.

    Returns
    -------
    numpy.ndarray
        Materialized NumPy array preserving the input dimensionality.
    """
    if (
        not isinstance(raw, (np.ndarray, Sequence, Mapping))
        and not hasattr(raw, "to_numpy")
        and not hasattr(raw, "values")
        and isinstance(raw, Iterable)
    ):
        raw = list(raw)

    if isinstance(raw, np.ma.MaskedArray):
        fill = complex(np.nan, np.nan) if np.iscomplexobj(raw) else np.nan
        return np.asarray(np.ma.filled(raw, fill))

    if hasattr(raw, "to_numpy") and callable(raw.to_numpy):
        if not preserve_complex:
            try:
                return np.asarray(raw.to_numpy(dtype=np.float64, na_value=np.nan))
            except (TypeError, ValueError):
                pass
        try:
            arr = raw.to_numpy()
        except (TypeError, ValueError, RuntimeError):
            try:
                arr = raw.to_numpy(zero_copy_only=False)
            except (TypeError, ValueError, RuntimeError):
                if hasattr(raw, "to_list") and callable(raw.to_list):
                    arr = np.asarray(raw.to_list())
                else:
                    raise
        return np.asarray(arr)

    if hasattr(raw, "values") and not isinstance(raw, Mapping):
        return np.asarray(unwrap_container(raw.values, unwrap_pint=True))

    return np.asarray(raw)


def coerce_1d(
    values: Any,
    *,
    data: Any = None,
    name: str = "values",
    allow_scalar: bool = False,
    allow_none_empty: bool = False,
    reject_none_or_bool: bool = False,
    reject_bool_dtype: bool = False,
    reject_complex: bool = False,
    ravel_nd: bool = False,
    blank_str_as_nan: bool = False,
    missing_str_set: frozenset[str] | None = None,
    unparseable_as_nan: bool = False,
    nonfinite_is_missing: bool = False,
) -> npt.NDArray[np.float64]:
    """Coerce a 1D array-like, Series, or column key into contiguous ``float64``.

    Parameters
    ----------
    values : str, scalar, array-like, Series, DataArray, or None
        Direct numeric sequence or column name inside ``data`` to coerce.
    data : Mapping, DataFrame, Table, xarray object, or None, optional
        Optional tabular container used when ``values`` is a column-name string.
    name : str, default: "values"
        Parameter name used in validation error messages.
    allow_scalar : bool, default: False
        If ``True``, wrap a 0D numeric scalar into a length-1 ``float64`` array.
    allow_none_empty : bool, default: False
        If ``True``, convert ``values=None`` into an empty ``float64`` array
        instead of raising ``ValueError``.
    reject_none_or_bool : bool, default: False
        If ``True``, raise ``TypeError`` when the unwrapped value is ``None`` or
        a boolean scalar.
    reject_bool_dtype : bool, default: False
        If ``True``, raise ``TypeError`` for boolean-dtype arrays.
    reject_complex : bool, default: False
        If ``True``, raise ``TypeError`` for complex arrays or complex elements.
    ravel_nd : bool, default: False
        If ``True``, flatten arrays with ``ndim > 1`` instead of requiring 1D
        (or singleton-row/column 2D) shapes.
    blank_str_as_nan : bool, default: False
        If ``True``, coerce empty/whitespace-only strings to ``NaN``.
    missing_str_set : frozenset[str], optional
        Lowercase sentinel strings (for example ``{"na", "null"}``) mapped to
        ``NaN``.
    unparseable_as_nan : bool, default: False
        If ``True``, coerce non-numeric strings/objects to ``NaN`` rather than
        raising ``ValueError``.
    nonfinite_is_missing : bool, default: False
        If ``True``, convert infinite values in object arrays to ``NaN``.

    Returns
    -------
    numpy.ndarray
        C-contiguous 1D ``float64`` NumPy array.

    Raises
    ------
    ValueError
        If ``values`` is ``None`` (when disallowed), has unsupported dimensions,
        or contains unparseable elements.
    TypeError
        If rejected boolean, complex, or string-without-``data`` inputs are
        supplied.
    """
    if values is None:
        if allow_none_empty:
            return np.empty(0, dtype=np.float64)
        raise ValueError(f"{name} must not be None")

    raw = unwrap_raw(values, data=data, name=name)
    if reject_none_or_bool and (raw is None or isinstance(raw, (bool, np.bool_))):
        raise TypeError(
            f"{name} must be a 1D numeric sequence, got {type(raw).__name__}"
        )

    if (
        allow_scalar
        and isinstance(raw, (int, float, np.number))
        and not isinstance(raw, (bool, np.bool_))
    ):
        return np.array([float(raw)], dtype=np.float64)

    arr = raw_to_numpy_array(raw, preserve_complex=reject_complex)

    if reject_bool_dtype and np.issubdtype(arr.dtype, np.bool_):
        raise TypeError(f"boolean arrays are not valid numeric {name} inputs")

    if reject_complex and np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{name} must be real-valued, got complex dtype {arr.dtype}")

    if arr.ndim == 0:
        if allow_scalar:
            return np.array([float(arr)], dtype=np.float64)
        raise ValueError(f"{name} must be 1-dimensional, got a 0D scalar")

    if arr.ndim > 1:
        if ravel_nd or (arr.ndim == 2 and (arr.shape[0] == 1 or arr.shape[1] == 1)):
            arr = arr.reshape(-1)
        else:
            raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")

    if arr.size == 0:
        return np.empty(0, dtype=np.float64)

    if arr.dtype == object or (
        (blank_str_as_nan or missing_str_set is not None or unparseable_as_nan)
        and arr.dtype.kind in ("U", "S")
    ):
        items = arr.tolist()
        if reject_complex and any(
            isinstance(item, (complex, np.complexfloating)) for item in items
        ):
            raise TypeError(f"{name} must be real-valued, got complex elements")
        cleaned = np.empty(len(items), dtype=np.float64)
        for idx, item in enumerate(items):
            if is_missing_scalar(item, nonfinite_is_missing=nonfinite_is_missing):
                cleaned[idx] = math.nan
            elif isinstance(item, str) and (
                (blank_str_as_nan and not item.strip())
                or (
                    missing_str_set is not None
                    and item.strip().lower() in missing_str_set
                )
            ):
                cleaned[idx] = math.nan
            else:
                try:
                    cleaned[idx] = float(item)
                except (TypeError, ValueError) as exc:
                    if unparseable_as_nan:
                        cleaned[idx] = math.nan
                    else:
                        raise ValueError(
                            f"{name} contains non-numeric value at index {idx}: {item!r}"
                        ) from exc
        return np.ascontiguousarray(cleaned, dtype=np.float64)

    return np.ascontiguousarray(arr, dtype=np.float64)


def is_sequence_of_sequences(obj: Any) -> bool:
    """Check if ``obj`` is a 2D array or list/tuple of 1D sequences (excluding strings/bytes).

    Parameters
    ----------
    obj : Any
        Candidate container (2D ``ndarray``, nested lists/tuples, or sequence of
        1D Series/arrays) to inspect.

    Returns
    -------
    bool
        ``True`` if ``obj`` represents a collection of 1D sequences or a 2D
        NumPy array, else ``False``.
    """
    if isinstance(obj, np.ndarray):
        return obj.ndim == 2
    if isinstance(obj, (str, bytes)):
        return False
    if isinstance(obj, Sequence) and len(obj) > 0:
        first = obj[0]
        if isinstance(first, (str, bytes, Mapping)):
            return False
        if isinstance(first, (Sequence, np.ndarray)):
            return True
        if not hasattr(first, "columns") and (
            (hasattr(first, "to_numpy") and callable(first.to_numpy))
            or _is_narwhals_object(first)
        ):
            return True
    return False
