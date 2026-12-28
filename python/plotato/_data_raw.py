"""Raw array unwrapping and 1D coercion helpers for Plotato."""

from __future__ import annotations

import logging

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeGuard
from ._typing import ArrayLike, DataContainer

import numpy as np
import numpy.typing as npt

from ._data_categories import is_missing_scalar, unwrap_container, unwrap_raw
from ._data_detect import _is_narwhals_object

_LOGGER = logging.getLogger("plotato")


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

    if hasattr(raw, "to_numpy") and callable(getattr(raw, "to_numpy")):
        if not preserve_complex:
            try:
                return np.asarray(
                    getattr(raw, "to_numpy")(dtype=np.float64, na_value=np.nan)
                )
            except (TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_data_raw.raw_to_numpy_array: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        try:
            arr = getattr(raw, "to_numpy")()
        except (TypeError, ValueError, RuntimeError):
            try:
                arr = getattr(raw, "to_numpy")(zero_copy_only=False)
            except (TypeError, ValueError, RuntimeError):
                to_list_fn = getattr(raw, "to_list", None)
                if callable(to_list_fn):
                    arr = np.asarray(to_list_fn())
                else:
                    raise
        return np.asarray(arr)

    if hasattr(raw, "values") and not isinstance(raw, Mapping):
        return np.asarray(unwrap_container(getattr(raw, "values"), unwrap_pint=True))

    return np.asarray(raw)


def coerce_1d(
    values: object,
    *,
    data: ArrayLike | DataContainer | None = None,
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


def is_sequence_of_sequences(obj: object) -> TypeGuard[Sequence[object]]:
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
