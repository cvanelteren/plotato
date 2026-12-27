"""Categorical encoding, grouped hue extraction, and finite run splitting for Plotato."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _plotato as _native
from ._data_detect import (
    _get_column,
    _is_narwhals_object,
    _is_pandas_dataframe,
    _is_pint_quantity,
    _is_xarray_dataarray,
    _is_xarray_dataset,
    _to_numpy_1d,
)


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
