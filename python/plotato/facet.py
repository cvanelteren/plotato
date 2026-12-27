"""Declarative DataFrame faceting (`facet` and `FacetGrid`) for Plotato.

Provides a zero-boilerplate, backend-agnostic faceting API inspired by seaborn's
``FacetGrid``/``relplot``/``catplot``/``displot`` and ggplot2's
``facet_wrap``/``facet_grid``, built directly on Plotato's UltraPlot-first grid
layout and Rust rendering engine.

Works natively across every tabular backend supported by :mod:`plotato.data`
(``dict`` of arrays, ``pandas``, ``polars``, ``pyarrow``, ``duckdb``,
``narwhals``, and ``xarray.Dataset`` / ``xarray.DataArray``) with zero required
dependencies beyond NumPy.
"""

from __future__ import annotations

import importlib
import inspect
import itertools
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import colors as _colors
from . import data as _data
from .axes import Axes, _normalize_guide_loc
from .figure import AxesGrid, Figure, subplots
from .legends import LegendEntry
from .rc import rc

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["FacetGrid", "facet"]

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


def _ordered_unique_levels(
    arr: np.ndarray,
    *,
    order: Sequence[Any] | None = None,
    dropna: bool = True,
) -> list[Any]:
    """Return unique facet/hue levels in explicit `order` or order of first appearance."""
    if order is not None:
        seen: set[Any] = set()
        out: list[Any] = []
        for raw_val in order:
            val = _to_python_scalar(raw_val)
            if val not in seen:
                seen.add(val)
                out.append(val)
        return out

    miss = _missing_mask(arr)
    seen = set()
    out = []
    for idx, raw_val in enumerate(_iter_array_values(arr)):
        if miss[idx]:
            if dropna:
                continue
            val: Any = _NA_LABEL
        else:
            val = _to_python_scalar(raw_val)
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _index_groups(
    arr: np.ndarray,
    *,
    dropna: bool = True,
) -> dict[Any, list[int]]:
    """Group row indices by normalized scalar level in a single O(N) pass."""
    miss = _missing_mask(arr)
    groups: dict[Any, list[int]] = {}
    for idx, raw_val in enumerate(_iter_array_values(arr)):
        if miss[idx]:
            if dropna:
                continue
            key: Any = _NA_LABEL
        else:
            key = _to_python_scalar(raw_val)
        bucket = groups.get(key)
        if bucket is None:
            groups[key] = [idx]
        else:
            bucket.append(idx)
    return groups


def _resolve_hue_palette(
    hue_names: Sequence[Any],
    palette: Any = None,
    cycle: Any = None,
) -> dict[Any, str]:
    """Resolve a deterministic `{hue_level: hex_color}` mapping for all `hue_names`."""
    if not hue_names:
        return {}

    spec = palette if palette is not None else cycle
    n = len(hue_names)

    if isinstance(spec, Mapping):
        fallback = _colors.get_colors(str(rc["cycle"]), max(n, 1))
        out: dict[Any, str] = {}
        for idx, name in enumerate(hue_names):
            if name in spec:
                out[name] = _colors.to_hex(spec[name])
            elif str(name) in spec:
                out[name] = _colors.to_hex(spec[str(name)])
            else:
                out[name] = fallback[idx % len(fallback)]
        return out

    if spec is None:
        base_colors = _colors.get_colors(str(rc["cycle"]))
        if not base_colors:
            base_colors = [
                "#0072b2",
                "#d55e00",
                "#009e73",
                "#cc79a7",
                "#f0e442",
                "#56b4e9",
            ]
        return {
            name: base_colors[idx % len(base_colors)]
            for idx, name in enumerate(hue_names)
        }

    if isinstance(spec, (str, _colors.Cycle, _colors.Colormap)):
        resolved = _colors.get_colors(spec, n)
        return {
            name: resolved[idx % len(resolved)] for idx, name in enumerate(hue_names)
        }

    if isinstance(spec, Sequence):
        color_list = [_colors.to_hex(c) for c in spec]
        if not color_list:
            raise ValueError("`palette` sequence must contain at least one color.")
        return {
            name: color_list[idx % len(color_list)]
            for idx, name in enumerate(hue_names)
        }

    raise TypeError(
        f"Unsupported `palette` type {type(spec).__name__!r}. "
        "Expected a cycle/colormap name, Cycle, Colormap, sequence of colors, or mapping."
    )


def _format_abc_label(abc_spec: bool | str, index: int) -> str:
    """Format a panel letter for active subplot index `index` when trailing cells are hidden."""
    if abc_spec is True:
        rc_abc = rc["abc"]
        tmpl = str(rc_abc) if isinstance(rc_abc, str) and rc_abc else "a."
    else:
        tmpl = str(abc_spec)

    if "A" in tmpl:
        letter = _index_to_letters(index, uppercase=True)
        return tmpl.replace("A", letter, 1)
    if "a" in tmpl:
        letter = _index_to_letters(index, uppercase=False)
        return tmpl.replace("a", letter, 1)
    if "1" in tmpl:
        return tmpl.replace("1", str(index + 1), 1)
    return f"{_index_to_letters(index, uppercase=False)}{tmpl}"


def _index_to_letters(index: int, *, uppercase: bool = False) -> str:
    """Convert 0-based index to spreadsheet-style letters (a..z, aa..)."""
    base = ord("A") if uppercase else ord("a")
    n = index
    chars: list[str] = []
    while True:
        chars.append(chr(base + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _t_critical_95(df: int) -> float:
    """Approximate two-sided 95% Student-t critical value without requiring scipy."""
    if df <= 1:
        return _T_CRIT_95[1]
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 120:
        return 1.96
    keys = sorted(_T_CRIT_95)
    for lo, hi in itertools.pairwise(keys):
        if lo < df < hi:
            frac = (df - lo) / (hi - lo)
            return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])
    return 1.96


def _callable_accepts(func: Callable[..., Any]) -> tuple[bool, set[str], list[str]]:
    """Inspect a callable and return `(has_var_keyword, accepted_kw_names, pos_names)`."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return True, set(), []
    has_varkw = False
    kw_names: set[str] = set()
    pos_names: list[str] = []
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
        elif p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            kw_names.add(p.name)
            if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                pos_names.append(p.name)
        elif p.kind == inspect.Parameter.POSITIONAL_ONLY:
            pos_names.append(p.name)
    return has_varkw, kw_names, pos_names


def _is_unbound_axes_method(func: Any) -> bool:
    """Return True if `func` is an unbound method defined on :class:`plotato.Axes`."""
    name = getattr(func, "__name__", None)
    if not name or not callable(func):
        return False
    return getattr(Axes, name, None) is func


def _is_bound_axes_method(func: Any) -> bool:
    """Return True if `func` is a method bound to a specific :class:`plotato.Axes` instance."""
    return inspect.ismethod(func) and isinstance(getattr(func, "__self__", None), Axes)


def _share_is_disabled(val: Any) -> bool:
    """Return True if a share/sharex/sharey setting disables sharing."""
    if val is False or val == 0:
        return True
    return bool(
        isinstance(val, str) and val.strip().lower() in ("none", "false", "0", "off")
    )


class FacetGrid:
    """Multi-panel figure grid that maps tabular subsets onto Plotato ``Axes``.

    Parameters
    ----------
    data : Mapping, pandas.DataFrame, polars.DataFrame, pyarrow.Table, duckdb relation, narwhals.DataFrame, xarray.Dataset, or xarray.DataArray
        Tidy (long-form) tabular data source.
    row, col, hue : str, optional
        Column names defining grid rows, grid columns, and color-coded subsets.
    col_wrap : int, optional
        Wrap the column facet variable at this width to form a multi-row grid.
        Cannot be combined with ``row``.
    row_order, col_order, hue_order : sequence, optional
        Explicit ordering of levels for the corresponding variable. Defaults to
        order of first appearance.
    palette, cycle : str, Cycle, Colormap, sequence, or mapping, optional
        Color palette for ``hue`` levels. Uses ``rc["cycle"]`` by default.
    share, sharex, sharey : bool, int, or {"row", "col", "all", "none"}, optional
        Axis sharing configuration forwarded to :func:`plotato.subplots`.
        Defaults to ``share=True``.
    margin_titles : bool, default False
        When ``True``, display column titles along the top margin and row titles
        along the right margin using Plotato's native grid super-labels instead
        of repeating ``row | col`` titles above every panel.
    dropna : bool, default True
        Drop missing values (``NaN``, ``None``, ``NaT``, ``pd.NA``) from facet
        and hue levels and plotted variables. When ``False``, missing facet or
        hue values are grouped into a ``"NaN"`` level.
    abc : bool or str, default False
        Panel lettering style (e.g. ``True``, ``"a."``, ``"(a)"``). Applied only
        to active facet panels (never to hidden trailing cells).
    suptitle : str, optional
        Optional figure-level super-title.
    figsize : tuple of (width, height), optional
        Explicit figure size (inches or Plotato unit strings).
    refwidth, axwidth, axheight : float or str, optional
        Per-panel reference width or height forwarded to :func:`plotato.subplots`.
    aspect : float, optional
        Panel aspect ratio (width / height) forwarded to :func:`plotato.subplots`.
    subplot_kw : dict of str to Any, optional
        Optional subplot creation keyword overrides forwarded to :func:`plotato.subplots`
        (for example ``{"proj": "polar"}``).
    gridspec_kw : dict of str to Any, optional
        Optional grid geometry overrides (``wspace``, ``hspace``, ``width_ratios``,
        ``height_ratios``) forwarded to :func:`plotato.subplots`.
    _preextracted : tuple, optional
        Internal pre-extracted ``(columns, n_rows, raw_data)`` tuple supplied by
        :func:`facet` to avoid re-scanning streaming tabular sources.
    **figure_kwargs : Any
        Additional figure creation options (``dpi``, ``theme``, ``facecolor``, ``backend``)
        forwarded to :func:`plotato.subplots`.
    """

    def __init__(
        self,
        data: Any,
        *,
        row: str | None = None,
        col: str | None = None,
        hue: str | None = None,
        col_wrap: int | None = None,
        row_order: Sequence[Any] | None = None,
        col_order: Sequence[Any] | None = None,
        hue_order: Sequence[Any] | None = None,
        palette: Any = None,
        cycle: Any = None,
        share: bool | int | str | None = True,
        sharex: bool | int | str | None = None,
        sharey: bool | int | str | None = None,
        margin_titles: bool = False,
        dropna: bool = True,
        abc: bool | str = False,
        suptitle: str | None = None,
        figsize: tuple[Any, Any] | None = None,
        refwidth: float | str | None = None,
        axwidth: float | str | None = None,
        axheight: float | str | None = None,
        aspect: float | None = None,
        subplot_kw: dict[str, Any] | None = None,
        gridspec_kw: dict[str, Any] | None = None,
        _preextracted: tuple[dict[Any, np.ndarray], int, Any] | None = None,
        **figure_kwargs: Any,
    ) -> None:
        # Validate col_wrap combinations.
        if col_wrap is not None:
            if row is not None:
                raise ValueError("Cannot use `col_wrap` together with `row`.")
            if col is None:
                raise ValueError("`col_wrap` requires `col` to be specified.")
            if (
                isinstance(col_wrap, bool)
                or not isinstance(col_wrap, int)
                or col_wrap < 1
            ):
                raise ValueError(
                    f"`col_wrap` must be a positive integer, got {col_wrap!r}."
                )

        self._xr_dataset: Any = None
        if _preextracted is not None:
            self._columns, self._n_rows, self._raw_data = _preextracted
            if _data._is_xarray_dataset(self._raw_data):
                self._xr_dataset = self._raw_data
        else:
            raw_unwrapped = _unwrap_data(data)
            required_cols = [c for c in (row, col, hue) if c is not None]
            if _data._is_xarray_dataset(raw_unwrapped):
                self._xr_dataset = raw_unwrapped
                if required_cols:
                    # Include only vars/coords whose dims are a subset of the grouping dims
                    # (so same-dim columns like x/y/size are available to callbacks, while
                    # extra dims like aux(s, j) or extra(s, other) are never broadcast).
                    self._columns, self._n_rows, self._raw_data = (
                        _extract_xarray_dataset(
                            raw_unwrapped, required_cols, exact=False
                        )
                    )
                else:
                    if not raw_unwrapped.data_vars and not raw_unwrapped.coords:
                        raise ValueError(
                            "Cannot facet empty xarray Dataset (0 variables)."
                        )
                    self._columns, self._n_rows, self._raw_data = (
                        {},
                        0,
                        raw_unwrapped,
                    )
            else:
                self._columns, self._n_rows, self._raw_data = _extract_table(
                    data, required_cols=required_cols
                )

        self.row_var: str | None = row
        self.col_var: str | None = col
        self.hue_var: str | None = hue
        self.col_wrap: int | None = col_wrap
        self.margin_titles: bool = bool(margin_titles)
        self.dropna: bool = bool(dropna)
        self._abc: bool | str = abc

        # Determine ordered facet & hue levels.
        self.row_names: list[Any] = (
            _ordered_unique_levels(
                self._columns[row], order=row_order, dropna=self.dropna
            )
            if row is not None
            else []
        )
        self.col_names: list[Any] = (
            _ordered_unique_levels(
                self._columns[col], order=col_order, dropna=self.dropna
            )
            if col is not None
            else []
        )
        self.hue_names: list[Any] = (
            _ordered_unique_levels(
                self._columns[hue], order=hue_order, dropna=self.dropna
            )
            if hue is not None
            else []
        )

        if row is not None and not self.row_names:
            raise ValueError(
                f"Facet column `row={row!r}` has no valid levels after dropna={self.dropna}."
            )
        if col is not None and not self.col_names:
            raise ValueError(
                f"Facet column `col={col!r}` has no valid levels after dropna={self.dropna}."
            )

        # Resolve consistent global hue palette.
        self.palette: dict[Any, str] = _resolve_hue_palette(
            self.hue_names, palette=palette, cycle=cycle
        )

        # Compute grid geometry.
        if row is None and col is None:
            self.nrows, self.ncols = 1, 1
            facet_keys: list[tuple[Any, Any]] = [(None, None)]
        elif row is None and col is not None:
            n_cols_total = len(self.col_names)
            if col_wrap is not None:
                self.ncols = min(col_wrap, n_cols_total)
                self.nrows = math.ceil(n_cols_total / self.ncols)
            else:
                self.nrows = 1
                self.ncols = n_cols_total
            facet_keys = [(None, c) for c in self.col_names]
        elif row is not None and col is None:
            self.nrows = len(self.row_names)
            self.ncols = 1
            facet_keys = [(r, None) for r in self.row_names]
        else:
            self.nrows = len(self.row_names)
            self.ncols = len(self.col_names)
            facet_keys = [(r, c) for r in self.row_names for c in self.col_names]

        # Build Plotato figure + SubplotGrid.
        sp_kwargs: dict[str, Any] = dict(figure_kwargs)
        if share is not None:
            sp_kwargs["share"] = share
        if sharex is not None:
            sp_kwargs["sharex"] = sharex
        if sharey is not None:
            sp_kwargs["sharey"] = sharey

        if figsize is not None:
            sp_kwargs["figsize"] = figsize
        if refwidth is not None:
            sp_kwargs["refwidth"] = refwidth
        elif axwidth is not None:
            sp_kwargs["axwidth"] = axwidth
        elif figsize is None and "figwidth" not in sp_kwargs:
            # Sensible default panel width for multi-panel grids.
            sp_kwargs["refwidth"] = 2.6 if self.ncols > 1 else 3.4
        if axheight is not None:
            sp_kwargs["axheight"] = axheight
        if aspect is not None:
            sp_kwargs["aspect"] = aspect
        if suptitle is not None:
            sp_kwargs["suptitle"] = suptitle
        if subplot_kw is not None:
            sp_kwargs["subplot_kw"] = subplot_kw
        if gridspec_kw is not None:
            sp_kwargs["gridspec_kw"] = gridspec_kw

        has_unused = len(facet_keys) < (self.nrows * self.ncols)
        if has_unused:
            # Explicitly disable figure-level abc (overriding rc["abc"]) so blank
            # trailing cells never receive panel letters.
            sp_kwargs["abc"] = False
        elif abc:
            sp_kwargs["abc"] = abc

        fig, axs = subplots(self.nrows, self.ncols, squeeze=False, **sp_kwargs)
        self.fig: Figure = fig
        self.axs: AxesGrid = axs

        # On wrapped grids with trailing blank cells, keep x-tick labels visible on
        # active panels above blank cells while preserving explicit share modes (All/Row/Auto).
        eff_sharex = sharex if sharex is not None else share
        if has_unused and not _share_is_disabled(eff_sharex):
            self.fig._handle.set_share_levels(2, None)

        # Map each facet key to its Axes and grid (r, c) position.
        self.axes_map: dict[tuple[Any, Any], Axes] = {}
        self._facet_coords: dict[tuple[Any, Any], tuple[int, int]] = {}
        self._active_axes: list[Axes] = []
        self._unused_axes: list[Axes] = []

        all_axes = list(axs)
        for idx, ax in enumerate(all_axes):
            r_idx, c_idx = divmod(idx, self.ncols)
            if idx < len(facet_keys):
                key = facet_keys[idx]
                self.axes_map[key] = ax
                self._facet_coords[key] = (r_idx, c_idx)
                self._active_axes.append(ax)
                if abc and has_unused:
                    ax.format(abc=_format_abc_label(abc, idx))
            else:
                ax.format(
                    spines="none", xticks=[], yticks=[], grid=False, gridminor=False
                )
                ax.set_axis_off()
                self._unused_axes.append(ax)

        # Pre-compute row index arrays per (row_val, col_val) facet cell.
        self._facet_indices: dict[tuple[Any, Any], np.ndarray] = (
            self._build_facet_indices()
        )
        self._hue_indices: dict[Any, np.ndarray] = self._build_hue_indices()

        # Legend tracking metadata updated by map()/map_dataframe()/facet().
        self._legend_kind: str = "line"
        self._legend_marker: str | None = None
        self._legend_linestyle: str | None = None
        self._legend_alpha: float = 1.0
        self._legend_color_override: str | None = None
        self._facet_legend_index: int | None = None
        self._queued_facet_legend_key: Any = None
        self._queued_facet_slot: dict[str, Any] | None = None
        self._has_custom_xlabel: bool = False
        self._has_custom_ylabel: bool = False

        # Apply clean default facet titles right away.
        self.set_titles()

    def _build_facet_indices(self) -> dict[tuple[Any, Any], np.ndarray]:
        """Pre-compute integer index arrays for every `(row_val, col_val)` facet."""
        row_groups = (
            _index_groups(self._columns[self.row_var], dropna=self.dropna)
            if self.row_var is not None
            else None
        )
        col_groups = (
            _index_groups(self._columns[self.col_var], dropna=self.dropna)
            if self.col_var is not None
            else None
        )

        # Fast path: single facet
        if row_groups is None and col_groups is None:
            return {(None, None): np.arange(self._n_rows, dtype=np.intp)}

        if row_groups is None and col_groups is not None:
            return {
                (None, c): np.asarray(col_groups.get(c, []), dtype=np.intp)
                for c in self.col_names
            }

        if row_groups is not None and col_groups is None:
            return {
                (r, None): np.asarray(row_groups.get(r, []), dtype=np.intp)
                for r in self.row_names
            }

        assert row_groups is not None and col_groups is not None
        # Single-pass joint grouping for O(N) 2D faceting.
        row_arr = self._columns[self.row_var]  # type: ignore[index]
        col_arr = self._columns[self.col_var]  # type: ignore[index]
        row_miss = _missing_mask(row_arr)
        col_miss = _missing_mask(col_arr)
        valid_rows = set(self.row_names)
        valid_cols = set(self.col_names)
        buckets: dict[tuple[Any, Any], list[int]] = {
            (r, c): [] for r in self.row_names for c in self.col_names
        }
        for idx, (rv, cv) in enumerate(
            zip(_iter_array_values(row_arr), _iter_array_values(col_arr))
        ):
            if row_miss[idx]:
                if self.dropna:
                    continue
                rk: Any = _NA_LABEL
            else:
                rk = _to_python_scalar(rv)
            if col_miss[idx]:
                if self.dropna:
                    continue
                ck: Any = _NA_LABEL
            else:
                ck = _to_python_scalar(cv)
            if rk in valid_rows and ck in valid_cols:
                buckets[(rk, ck)].append(idx)
        return {k: np.asarray(v, dtype=np.intp) for k, v in buckets.items()}

    def _build_hue_indices(self) -> dict[Any, np.ndarray]:
        """Pre-compute integer index arrays for every hue level."""
        if self.hue_var is None:
            return {}
        hue_groups = _index_groups(self._columns[self.hue_var], dropna=self.dropna)
        return {
            h: np.asarray(hue_groups.get(h, []), dtype=np.intp) for h in self.hue_names
        }

    def _subset_indices(
        self, facet_key: tuple[Any, Any], hue_val: Any = None
    ) -> np.ndarray:
        """Return sorted row indices belonging to `facet_key` (and optionally `hue_val`)."""
        f_idx = self._facet_indices[facet_key]
        if self.hue_var is None:
            return f_idx
        h_idx = self._hue_indices.get(hue_val)
        if h_idx is None or f_idx.size == 0 or h_idx.size == 0:
            return np.empty(0, dtype=np.intp)
        return np.intersect1d(f_idx, h_idx, assume_unique=True)

    def _active_row_indices(self) -> np.ndarray:
        """Return sorted union of all row indices participating in active facets and hues."""
        hue_iter: Sequence[Any] = self.hue_names if self.hue_var is not None else [None]
        parts: list[np.ndarray] = []
        for facet_key in self.axes_map:
            for hue_val in hue_iter:
                idx = self._subset_indices(facet_key, hue_val)
                if idx.size > 0:
                    parts.append(idx)
        if not parts:
            return np.empty(0, dtype=np.intp)
        return np.unique(np.concatenate(parts))

    def _slice_dict(self, indices: np.ndarray) -> dict[Any, np.ndarray]:
        """Return a `{col: 1D array}` dict sliced to `indices`."""
        return {k: v[indices] for k, v in self._columns.items()}

    def _slice_dataframe(self, indices: np.ndarray) -> Any:
        """Return a subset preserving native DataFrame/Table type when cheap, else dict."""
        raw = self._raw_data
        if _data._is_pandas_dataframe(raw):
            return raw.iloc[indices]
        if _data._is_pyarrow_table(raw):
            return raw.take(indices)
        return self._slice_dict(indices)

    def _drop_missing_indices(
        self,
        indices: np.ndarray,
        col_names: Sequence[Any],
    ) -> np.ndarray:
        """Filter `indices` to rows with no missing values in `col_names` when `self.dropna` is True."""
        if not self.dropna or indices.size == 0 or not col_names:
            return indices
        keep = np.ones(indices.size, dtype=bool)
        for col in col_names:
            if col in self._columns:
                keep &= ~_missing_mask(self._columns[col][indices])
        return indices[keep]

    @property
    def figure(self) -> Figure:
        """Underlying :class:`plotato.Figure`."""
        return self.fig

    @property
    def axes(self) -> AxesGrid:
        """Underlying :class:`plotato.SubplotGrid` (``AxesGrid``)."""
        return self.axs

    @property
    def axes_dict(self) -> dict[Any, Axes]:
        """Mapping from facet level key to :class:`plotato.Axes`.

        - ``col`` only: ``{col_val: ax}``
        - ``row`` only: ``{row_val: ax}``
        - both ``row`` and ``col``: ``{(row_val, col_val): ax}``
        - neither: ``{None: ax}``
        """
        if self.row_var is not None and self.col_var is not None:
            return dict(self.axes_map)
        if self.col_var is not None:
            return {c: ax for (_, c), ax in self.axes_map.items()}
        if self.row_var is not None:
            return {r: ax for (r, _), ax in self.axes_map.items()}
        return {None: self.axes_map[(None, None)]}

    @property
    def hue_colors(self) -> dict[Any, str]:
        """Copy of the active `{hue_level: hex_color}` mapping."""
        return dict(self.palette)

    def facet_data(
        self,
    ) -> Iterator[tuple[tuple[Any, Any], Any, Axes, dict[Any, np.ndarray]]]:
        """Iterate over ``(facet_key, hue_val, ax, subset_dict)`` across all active panels.

        Yields
        ------
        tuple of (tuple[Any, Any], Any, Axes, dict[Any, numpy.ndarray])
            Four-tuple ``((row_val, col_val), hue_val, ax, subset)`` for each active
            facet panel and hue level.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 20)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "panel": ["A"] * 20 + ["B"] * 20}
        >>> g = plt.FacetGrid(data, col="panel")
        >>> subsets = list(g.facet_data())
        >>> assert len(subsets) == 2
        """
        hue_iter: Sequence[Any] = self.hue_names if self.hue_var is not None else [None]
        for facet_key, ax in self.axes_map.items():
            for hue_val in hue_iter:
                idx = self._subset_indices(facet_key, hue_val)
                yield facet_key, hue_val, ax, self._slice_dict(idx)

    def _update_legend_meta(
        self,
        func_name: str | None,
        kwargs: Mapping[str, Any],
    ) -> None:
        """Record legend glyph metadata from plotted kind / kwargs."""
        if func_name:
            mapped = _LEGEND_KIND_MAP.get(func_name.lower())
            if mapped is not None:
                self._legend_kind = mapped
        if "marker" in kwargs and kwargs["marker"] is not None:
            self._legend_marker = str(kwargs["marker"])
        elif self._legend_kind == "scatter" and self._legend_marker is None:
            self._legend_marker = "o"
        if "linestyle" in kwargs and kwargs["linestyle"] is not None:
            self._legend_linestyle = str(kwargs["linestyle"])
        elif "ls" in kwargs and kwargs["ls"] is not None:
            self._legend_linestyle = str(kwargs["ls"])
        if "alpha" in kwargs and kwargs["alpha"] is not None:
            try:
                self._legend_alpha = float(kwargs["alpha"])
            except (TypeError, ValueError):
                pass
        explicit_c = kwargs.get("color", kwargs.get("c"))
        if isinstance(explicit_c, str):
            try:
                self._legend_color_override = _colors.to_hex(explicit_c)
            except (TypeError, ValueError):
                self._legend_color_override = None
        else:
            self._legend_color_override = None

    def _apply_auto_axis_labels(
        self,
        x_var: str | None = None,
        y_var: str | None = None,
    ) -> None:
        """Apply default axis labels without clobbering user-supplied custom labels."""
        eff_x = x_var if (x_var is not None and not self._has_custom_xlabel) else None
        eff_y = y_var if (y_var is not None and not self._has_custom_ylabel) else None
        if eff_x is None and eff_y is None:
            return
        prev_x = self._has_custom_xlabel
        prev_y = self._has_custom_ylabel
        self.set_axis_labels(x_var=eff_x, y_var=eff_y, clear_inner=True)
        # Preserve custom-label flags so auto-labels don't masquerade as explicit overrides.
        self._has_custom_xlabel = prev_x
        self._has_custom_ylabel = prev_y

    def _rebind_xarray_columns(
        self,
        requested_cols: Sequence[Any],
        *,
        include_same_dims: bool = True,
    ) -> None:
        """For xarray.Dataset-backed FacetGrids, bind participating columns cleanly.

        When ``include_same_dims=True``, also includes other Dataset variables
        and coordinates whose dimensions are a subset of the participating
        dimensions (so callbacks can inspect sibling columns without ever
        broadcasting unrelated dimensions).
        """
        if self._xr_dataset is None:
            return
        ds = self._xr_dataset
        all_keys = [
            c
            for c in (self.row_var, self.col_var, self.hue_var, *requested_cols)
            if c is not None
        ]
        for col in requested_cols:
            if col not in ds.data_vars and col not in ds.coords:
                avail = [str(k) for k in [*ds.data_vars.keys(), *ds.coords.keys()]]
                raise KeyError(
                    f"Variable or coordinate {col!r} not found in xarray Dataset (available: {avail})"
                )
        if not all_keys:
            self._columns, self._n_rows, _ = _extract_xarray_dataset(
                ds, (), exact=False
            )
        else:
            self._columns, self._n_rows, _ = _extract_xarray_dataset(
                ds, all_keys, exact=not include_same_dims
            )
        self._facet_indices = self._build_facet_indices()
        self._hue_indices = self._build_hue_indices()

    def _validate_hue_conflicts(
        self,
        func_name: str | None,
        kwargs: Mapping[str, Any],
    ) -> None:
        """Raise ValueError if `hue` conflicts with `hexbin` or explicit `color`/`c`."""
        if self.hue_var is None:
            return
        if (func_name or "").strip().lower() == "hexbin":
            raise ValueError(
                "FacetGrid with `hue` does not support `hexbin` (bin density is encoded "
                "via colormap); use `col`/`row` faceting instead."
            )
        if "color" in kwargs or "c" in kwargs:
            raise ValueError(
                "Cannot specify explicit `color`/`c` together with `hue`; use `palette` "
                "on FacetGrid to customize hue colors."
            )

    def map(
        self,
        func: str | Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> FacetGrid:
        """Apply a plotting function to every `(facet, hue)` subset.

        Parameters
        ----------
        func : str or callable
            Either an :class:`~plotato.Axes` method name (e.g. ``"scatter"``,
            ``"plot"``, ``"hist"``), an unbound ``Axes`` method (e.g.
            ``Axes.scatter``), or a callable receiving ``(*column_arrays, ...)``
            (and ``ax=ax``, ``color=...``, ``label=...`` if accepted).
        *args : hashable
            Column names to extract from each subset and pass positionally to
            ``func``.
        **kwargs
            Additional keyword arguments forwarded to ``func``.

        Returns
        -------
        FacetGrid
            This grid for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(10)
        >>> x = rng.normal(0.0, 1.0, 60)
        >>> data = {"x": x, "y": 0.8 * x + rng.normal(0.0, 0.3, 60), "panel": ["A"] * 30 + ["B"] * 30}
        >>> g = plt.FacetGrid(data, col="panel").map("scatter", "x", "y", s=18)
        >>> assert len(g.to_svg()) > 0
        """
        if _is_bound_axes_method(func):
            raise TypeError(
                "Pass an Axes method name (e.g. 'scatter') or unbound Axes method "
                "(e.g. Axes.scatter), not a method bound to a single Axes instance."
            )

        func_name = func if isinstance(func, str) else getattr(func, "__name__", None)
        self._validate_hue_conflicts(func_name, kwargs)

        xr_snapshot: tuple[Any, ...] | None = None
        if self._xr_dataset is not None and args:
            xr_snapshot = (
                self._columns,
                self._n_rows,
                self._facet_indices,
                self._hue_indices,
            )

        try:
            if self._xr_dataset is not None and args:
                self._rebind_xarray_columns(args)

            for col_name in args:
                if not _is_column_key(col_name, self._columns):
                    raise KeyError(
                        f"Column {col_name!r} not found in FacetGrid data "
                        f"(available: {list(self._columns.keys())})"
                    )

            self._update_legend_meta(func_name, kwargs)

            hue_iter: Sequence[Any] = (
                self.hue_names if self.hue_var is not None else [None]
            )
            user_has_color = "color" in kwargs or "c" in kwargs
            user_has_label = "label" in kwargs

            # Inspect callable once outside the loop.
            is_str = isinstance(func, str)
            is_unbound_ax = (not is_str) and _is_unbound_axes_method(func)
            if not is_str and not is_unbound_ax:
                if not callable(func):
                    raise TypeError(
                        f"`func` must be a callable or Axes method name, got {type(func).__name__!r}"
                    )
                has_varkw, kw_names, pos_names = _callable_accepts(func)
            else:
                has_varkw, kw_names, pos_names = True, set(), []

            # Align categorical x/y consistently across hues/facets for Axes methods.
            active_idx = self._active_row_indices()
            col_cats: list[list[str] | None] = []
            if is_str or is_unbound_ax:
                for col_name in args:
                    base_arr = (
                        self._columns[col_name][active_idx]
                        if active_idx.size > 0
                        else self._columns[col_name]
                    )
                    col_cats.append(_global_categories(base_arr, dropna=self.dropna))
            else:
                col_cats = [None] * len(args)

            x_cats = col_cats[0] if len(col_cats) >= 1 else None
            y_cats = col_cats[1] if len(col_cats) >= 2 else None

            for facet_key, ax in self.axes_map.items():
                for hue_val in hue_iter:
                    idx = self._subset_indices(facet_key, hue_val)
                    idx = self._drop_missing_indices(idx, args)
                    if idx.size == 0:
                        continue

                    if is_str or is_unbound_ax:
                        col_arrays = [
                            _encode_axis_values(self._columns[col_name][idx], cats)
                            for col_name, cats in zip(args, col_cats)
                        ]
                    else:
                        col_arrays = [self._columns[col_name][idx] for col_name in args]

                    call_kw = dict(kwargs)
                    if self.hue_var is not None:
                        if not user_has_color and (has_varkw or "color" in kw_names):
                            call_kw["color"] = self.palette[hue_val]
                        if not user_has_label and (has_varkw or "label" in kw_names):
                            call_kw["label"] = str(hue_val)

                    if is_str:
                        method = getattr(ax, func)  # type: ignore[arg-type]
                        method(*col_arrays, **call_kw)
                    elif is_unbound_ax:
                        func(ax, *col_arrays, **call_kw)  # type: ignore[operator]
                    else:
                        if pos_names and pos_names[0] == "ax":
                            func(ax, *col_arrays, **call_kw)  # type: ignore[operator]
                        elif has_varkw or "ax" in kw_names:
                            call_kw.setdefault("ax", ax)
                            func(*col_arrays, **call_kw)  # type: ignore[operator]
                        else:
                            func(*col_arrays, **call_kw)  # type: ignore[operator]

                if x_cats is not None or y_cats is not None:
                    _apply_category_ticks(ax, x_cats=x_cats, y_cats=y_cats)
        finally:
            if xr_snapshot is not None:
                (
                    self._columns,
                    self._n_rows,
                    self._facet_indices,
                    self._hue_indices,
                ) = xr_snapshot

        if args:
            x_lbl = str(args[0]) if len(args) >= 1 else None
            y_lbl = str(args[1]) if len(args) >= 2 else None
            self._apply_auto_axis_labels(x_var=x_lbl, y_var=y_lbl)

        return self

    def map_dataframe(
        self,
        func: str | Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> FacetGrid:
        """Apply a plotting function to every `(facet, hue)` subset as ``data=subset``.

        Parameters
        ----------
        func : str or callable
            Either an :class:`~plotato.Axes` method name (e.g. ``"scatter"``,
            ``"boxplot"``), an unbound ``Axes`` method, or a callable accepting
            ``data=subset`` (plus ``ax=ax``, ``color=...``, ``label=...`` if
            accepted).
        *args
            Additional positional arguments forwarded to ``func`` (for example
            column names like ``x``, ``y``).
        **kwargs
            Additional keyword arguments forwarded to ``func``.

        Returns
        -------
        FacetGrid
            This grid for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> x = np.linspace(0.0, 5.0, 30)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]) + rng.normal(0.0, 0.1, 60), "grp": ["A"] * 30 + ["B"] * 30}
        >>> g = plt.FacetGrid(data, col="grp").map_dataframe("plot", x="x", y="y")
        >>> assert len(g.to_svg()) > 0
        """
        if _is_bound_axes_method(func):
            raise TypeError(
                "Pass an Axes method name (e.g. 'scatter') or unbound Axes method "
                "(e.g. Axes.scatter), not a method bound to a single Axes instance."
            )

        func_name = func if isinstance(func, str) else getattr(func, "__name__", None)
        self._validate_hue_conflicts(func_name, kwargs)
        self._update_legend_meta(func_name, kwargs)

        # For xarray.Dataset-backed grids, bind participating columns per-call without
        # mutating the grid's baseline columns so chained map_dataframe calls stay independent.
        use_lazy_xr_callback = False
        xr_snapshot: tuple[Any, ...] | None = None
        if self._xr_dataset is not None:
            xr_snapshot = (
                self._columns,
                self._n_rows,
                self._facet_indices,
                self._hue_indices,
            )

        try:
            if self._xr_dataset is not None:
                ds = self._xr_dataset
                xr_candidates: list[Any] = []
                for a in args:
                    try:
                        if a in ds.data_vars or a in ds.coords:
                            xr_candidates.append(a)
                    except TypeError:
                        pass
                for k, v in kwargs.items():
                    if k not in _DATA_BEARING_KWARGS:
                        continue
                    try:
                        if v in ds.data_vars or v in ds.coords:
                            xr_candidates.append(v)
                    except TypeError:
                        pass

                if xr_candidates:
                    self._rebind_xarray_columns(xr_candidates, include_same_dims=True)
                elif (isinstance(func, str) or _is_unbound_axes_method(func)) and (
                    args or "x" in kwargs or "y" in kwargs
                ):
                    # Explicit column names were supplied for an Axes method, but none
                    # matched the Dataset — validate so missing names raise KeyError
                    # instead of silently plotting zero rows.
                    avail = [str(k) for k in [*ds.data_vars.keys(), *ds.coords.keys()]]
                    for candidate in (
                        *args,
                        *(kwargs[k] for k in ("x", "y") if k in kwargs),
                    ):
                        if isinstance(candidate, str):
                            raise KeyError(
                                f"Variable or coordinate {candidate!r} not found in xarray Dataset (available: {avail})"
                            )
                elif (
                    self.row_var is None
                    and self.col_var is None
                    and self.hue_var is None
                ):
                    # Ungrouped FacetGrid(ds).map_dataframe(callback): always pass a fresh
                    # lazy per-key Mapping view so accessing any variable (`x`, `y`, `aux`)
                    # works independently of prior calls without cross-dim broadcasting.
                    use_lazy_xr_callback = True

            hue_iter: Sequence[Any] = (
                self.hue_names if self.hue_var is not None else [None]
            )
            user_has_color = "color" in kwargs or "c" in kwargs
            user_has_label = "label" in kwargs

            is_str = isinstance(func, str)
            is_unbound_ax = (not is_str) and _is_unbound_axes_method(func)
            if not is_str and not is_unbound_ax:
                if not callable(func):
                    raise TypeError(
                        f"`func` must be a callable or Axes method name, got {type(func).__name__!r}"
                    )
                has_varkw, kw_names, pos_names = _callable_accepts(func)
            else:
                has_varkw, kw_names, pos_names = True, set(), []

            # Collect column keys passed either positionally or via x=/y= (supports int/hashable keys!).
            pos_cols = [a for a in args if _is_column_key(a, self._columns)]
            kw_cols = [
                kwargs[k]
                for k in ("x", "y")
                if k in kwargs and _is_column_key(kwargs[k], self._columns)
            ]
            filter_cols = list(dict.fromkeys([*pos_cols, *kw_cols]))

            # Identify x and y columns for global categorical alignment on Axes methods.
            x_col = (
                kwargs["x"] if "x" in kwargs else (args[0] if len(args) >= 1 else None)
            )
            y_col = (
                kwargs["y"] if "y" in kwargs else (args[1] if len(args) >= 2 else None)
            )
            if not _is_column_key(x_col, self._columns):
                x_col = None
            if not _is_column_key(y_col, self._columns):
                y_col = None

            active_idx = self._active_row_indices()
            x_cats: list[str] | None = None
            y_cats: list[str] | None = None
            if is_str or is_unbound_ax:
                if x_col is not None:
                    base_x = (
                        self._columns[x_col][active_idx]
                        if active_idx.size > 0
                        else self._columns[x_col]
                    )
                    x_cats = _global_categories(base_x, dropna=self.dropna)
                if y_col is not None:
                    base_y = (
                        self._columns[y_col][active_idx]
                        if active_idx.size > 0
                        else self._columns[y_col]
                    )
                    y_cats = _global_categories(base_y, dropna=self.dropna)

            for facet_key, ax in self.axes_map.items():
                for hue_val in hue_iter:
                    if use_lazy_xr_callback:
                        subset: Any = _LazyXarraySubset(self._xr_dataset)
                    else:
                        idx = self._subset_indices(facet_key, hue_val)
                        if filter_cols:
                            idx = self._drop_missing_indices(idx, filter_cols)
                        if idx.size == 0:
                            continue

                        if is_str or is_unbound_ax:
                            sub_dict = self._slice_dict(idx)
                            if x_col is not None and x_cats is not None:
                                sub_dict[x_col] = _encode_axis_values(
                                    sub_dict[x_col], x_cats
                                )
                            if y_col is not None and y_cats is not None:
                                sub_dict[y_col] = _encode_axis_values(
                                    sub_dict[y_col], y_cats
                                )
                            for fc in filter_cols:
                                if fc in sub_dict and not (
                                    (fc == x_col and x_cats is not None)
                                    or (fc == y_col and y_cats is not None)
                                ):
                                    sub_dict[fc] = _to_numeric_plot_array(sub_dict[fc])
                            subset = sub_dict
                        else:
                            subset = self._slice_dataframe(idx)

                    call_kw = dict(kwargs)
                    if self.hue_var is not None:
                        if not user_has_color and (has_varkw or "color" in kw_names):
                            call_kw["color"] = self.palette[hue_val]
                        if not user_has_label and (has_varkw or "label" in kw_names):
                            call_kw["label"] = str(hue_val)

                    if is_str or is_unbound_ax:
                        # Resolve non-string column keys (e.g. int 0, 1) directly to arrays since
                        # plotato.data._get_column only resolves `str` keys from `data=`.
                        resolved_args = tuple(
                            subset[a]
                            if (not isinstance(a, str) and _is_column_key(a, subset))
                            else a
                            for a in args
                        )
                        for kw_key in ("x", "y"):
                            if (
                                kw_key in call_kw
                                and not isinstance(call_kw[kw_key], str)
                                and _is_column_key(call_kw[kw_key], subset)
                            ):
                                call_kw[kw_key] = subset[call_kw[kw_key]]

                        if is_str:
                            method = getattr(ax, func)  # type: ignore[arg-type]
                            method(*resolved_args, data=subset, **call_kw)
                        else:
                            func(ax, *resolved_args, data=subset, **call_kw)  # type: ignore[operator]
                    else:
                        if pos_names and pos_names[0] == "ax":
                            if len(pos_names) >= 2 and pos_names[1] == "data":
                                func(ax, subset, *args, **call_kw)  # type: ignore[operator]
                            elif has_varkw or "data" in kw_names:
                                call_kw.setdefault("data", subset)
                                func(ax, *args, **call_kw)  # type: ignore[operator]
                            else:
                                func(ax, subset, *args, **call_kw)  # type: ignore[operator]
                        elif pos_names and pos_names[0] == "data":
                            if len(pos_names) >= 2 and pos_names[1] == "ax":
                                func(subset, ax, *args, **call_kw)  # type: ignore[operator]
                            else:
                                if has_varkw or "ax" in kw_names:
                                    call_kw.setdefault("ax", ax)
                                func(subset, *args, **call_kw)  # type: ignore[operator]
                        else:
                            if has_varkw or "ax" in kw_names:
                                call_kw.setdefault("ax", ax)
                            if has_varkw or "data" in kw_names:
                                call_kw.setdefault("data", subset)
                                func(*args, **call_kw)  # type: ignore[operator]
                            else:
                                func(subset, *args, **call_kw)  # type: ignore[operator]

                if x_cats is not None or y_cats is not None:
                    _apply_category_ticks(ax, x_cats=x_cats, y_cats=y_cats)

            x_lbl = str(x_col) if x_col is not None else None
            y_lbl = str(y_col) if y_col is not None else None
        finally:
            if xr_snapshot is not None:
                (
                    self._columns,
                    self._n_rows,
                    self._facet_indices,
                    self._hue_indices,
                ) = xr_snapshot

        self._apply_auto_axis_labels(x_var=x_lbl, y_var=y_lbl)

        return self

    def set_titles(
        self,
        template: str | None = None,
        row_template: str | None = None,
        col_template: str | None = None,
    ) -> FacetGrid:
        """Set facet panel titles (or margin titles when ``margin_titles=True``).

        Supports ``{col_var}``, ``{col_name}``, ``{row_var}``, and
        ``{row_name}`` placeholders.

        Parameters
        ----------
        template : str, optional
            Combined panel title format string (for example ``"{col_var}: {col_name}"``).
        row_template : str, optional
            Row-only title format string used for row facets or right-margin super-labels.
        col_template : str, optional
            Column-only title format string used for column facets or top-margin super-labels.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.
        """
        use_margin = (
            self.margin_titles
            and self.col_wrap is None
            and (self.row_var is not None or self.col_var is not None)
        )

        if use_margin:
            # Clear individual panel titles and place clean outer super-labels.
            for ax in self._active_axes:
                ax.set_title("")
            fig_kw: dict[str, Any] = {}
            has_row = self.row_var is not None
            has_col = self.col_var is not None

            if has_col:
                if col_template is not None:
                    c_tmpl = col_template
                elif template is not None and (
                    not has_row
                    or ("{row_var}" not in template and "{row_name}" not in template)
                ):
                    c_tmpl = template
                else:
                    c_tmpl = "{col_var} = {col_name}"
                fig_kw["toplabels"] = [
                    c_tmpl.format(
                        col_var=self.col_var,
                        col_name=c,
                        row_var=self.row_var or "",
                        row_name="",
                    )
                    for c in self.col_names
                ]

            if has_row:
                if row_template is not None:
                    r_tmpl = row_template
                elif template is not None and (
                    not has_col
                    or ("{col_var}" not in template and "{col_name}" not in template)
                ):
                    r_tmpl = template
                else:
                    r_tmpl = "{row_var} = {row_name}"
                fig_kw["rightlabels"] = [
                    r_tmpl.format(
                        row_var=self.row_var,
                        row_name=r,
                        col_var=self.col_var or "",
                        col_name="",
                    )
                    for r in self.row_names
                ]
            if fig_kw:
                self.fig.format(**fig_kw)
            return self

        # Per-panel titles.
        if self.row_var is not None and self.col_var is not None:
            if template is not None:
                eff_template = template
            elif row_template is not None or col_template is not None:
                r_part = row_template or "{row_var} = {row_name}"
                c_part = col_template or "{col_var} = {col_name}"
                eff_template = f"{r_part} | {c_part}"
            else:
                eff_template = "{row_var} = {row_name} | {col_var} = {col_name}"
            for (r_val, c_val), ax in self.axes_map.items():
                ax.set_title(
                    eff_template.format(
                        row_var=self.row_var,
                        row_name=r_val,
                        col_var=self.col_var,
                        col_name=c_val,
                    )
                )
        elif self.col_var is not None:
            eff_template = col_template or template or "{col_var} = {col_name}"
            for (_, c_val), ax in self.axes_map.items():
                ax.set_title(
                    eff_template.format(
                        col_var=self.col_var,
                        col_name=c_val,
                        row_var="",
                        row_name="",
                    )
                )
        elif self.row_var is not None:
            eff_template = row_template or template or "{row_var} = {row_name}"
            for (r_val, _), ax in self.axes_map.items():
                ax.set_title(
                    eff_template.format(
                        row_var=self.row_var,
                        row_name=r_val,
                        col_var="",
                        col_name="",
                    )
                )
        elif template is not None:
            for ax in self._active_axes:
                ax.set_title(
                    template.format(row_var="", row_name="", col_var="", col_name="")
                )

        return self

    def set_axis_labels(
        self,
        x_var: str | None = None,
        y_var: str | None = None,
        clear_inner: bool = True,
    ) -> FacetGrid:
        """Set x- and y-axis labels across the facet grid.

        When ``clear_inner=True`` (default), x-axis labels are placed only on
        the bottom-most active panel in each column and y-axis labels only on
        the left-most panel in each row.

        Parameters
        ----------
        x_var : str, optional
            Horizontal x-axis label text applied to outer bottom panels (or all panels
            when ``clear_inner=False``).
        y_var : str, optional
            Vertical y-axis label text applied to outer left panels (or all panels
            when ``clear_inner=False``).
        clear_inner : bool, default True
            Suppress duplicate labels on interior panels when ``True``.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.
        """
        # Determine bottom-most active row per column (handles col_wrap trailing empty cells).
        bottom_row_for_col: dict[int, int] = {}
        left_col_for_row: dict[int, int] = {}
        for r_idx, c_idx in self._facet_coords.values():
            prev_r = bottom_row_for_col.get(c_idx, -1)
            if r_idx > prev_r:
                bottom_row_for_col[c_idx] = r_idx
            prev_c = left_col_for_row.get(r_idx, self.ncols + 1)
            if c_idx < prev_c:
                left_col_for_row[r_idx] = c_idx

        if x_var is not None:
            self._has_custom_xlabel = True
            for key, ax in self.axes_map.items():
                r_idx, c_idx = self._facet_coords[key]
                if not clear_inner or r_idx == bottom_row_for_col[c_idx]:
                    ax.set_xlabel(str(x_var))
                else:
                    ax.set_xlabel("")

        if y_var is not None:
            self._has_custom_ylabel = True
            for key, ax in self.axes_map.items():
                r_idx, c_idx = self._facet_coords[key]
                if not clear_inner or c_idx == left_col_for_row[r_idx]:
                    ax.set_ylabel(str(y_var))
                else:
                    ax.set_ylabel("")

        return self

    def format(self, **kwargs: Any) -> FacetGrid:
        """Format the facet grid (forwards to ``self.axs.format(**kwargs)``).

        Preserves hidden trailing axes when ``col_wrap`` leaves unused cells.

        Parameters
        ----------
        **kwargs : Any
            Figure-level options (``suptitle``, ``abc``, ``wspace``, ``hspace``) and
            axes-level formatting options broadcast across all active facet panels.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "grp": ["A"] * 25 + ["B"] * 25}
        >>> g = plt.facet(data, x="x", y="y", col="grp", kind="line").format(grid=True, abc="a.")
        >>> assert len(g.to_svg()) > 0
        """
        if not self._unused_axes:
            self.axs.format(**kwargs)
            return self

        kw = dict(kwargs)
        fig_kw: dict[str, Any] = {}
        abc_val = kw.pop("abc", None)
        for fk in list(kw.keys()):
            if fk in _FIGURE_FORMAT_KEYS:
                fig_kw[fk] = kw.pop(fk)

        if fig_kw:
            self.fig.format(**fig_kw)

        if abc_val is not None:
            self._abc = abc_val
            # Keep figure-level abc disabled so blank trailing cells never get letters.
            self.fig._handle.set_abc(None, str(rc["abcloc"]))
            for idx, ax in enumerate(self._active_axes):
                if abc_val is False:
                    ax.format(abc=False)
                else:
                    ax.format(abc=_format_abc_label(abc_val, idx))

        if kw:
            for ax in self._active_axes:
                ax.format(**kw)

        return self

    def add_legend(
        self,
        title: str | None = None,
        loc: str = "r",
        **kwargs: Any,
    ) -> FacetGrid:
        """Add (or atomically replace) this grid's shared figure-level legend.

        Replaces only the figure legend owned by this ``FacetGrid`` in-place via
        ``restore_from_json``, preserving unrelated axes legends, extra figure
        legends, colorbars, and live ``twinx``/``twiny`` handles. Invalid calls
        (such as an unsupported ``loc``) leave any prior legend untouched.

        Parameters
        ----------
        title : str, optional
            Legend title. Defaults to ``self.hue_var`` when ``hue`` is set.
        loc : str, default "r"
            Outer figure-legend location (e.g. ``"r"``, ``"b"``, ``"t"``, ``"l"``).
        **kwargs : Any
            Additional arguments forwarded to :meth:`plotato.Figure.legend`.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "arm": ["Ctrl"] * 25 + ["Drug"] * 25}
        >>> g = plt.FacetGrid(data, hue="arm").map("plot", "x", "y").add_legend(title="Treatment", loc="r")
        >>> assert len(g.to_svg()) > 0
        """
        eff_title = self.hue_var if title is None else title

        # Validate legend location upfront so even `queue=True` calls fail atomically
        # without disturbing any existing immediate or queued legend.
        norm_loc = _normalize_guide_loc(loc, "r")
        if norm_loc not in _VALID_LEGEND_LOCS:
            raise ValueError(f"Unsupported legend location: {loc!r}")

        # Snapshot existing guide count directly on `_handle` WITHOUT flushing
        # deferred `_guide_queue` entries, so queued user legends/colorbars stay
        # untouched and we know the exact index of the legend added below.
        n_before = len(json.loads(self.fig._handle.spec_meta_json()).get("guides", []))
        guide_queue = getattr(self.fig, "_guide_queue", None)
        prev_queued_slot: dict[str, Any] | None = None
        prev_queued_key = self._queued_facet_legend_key
        # Verify exact slot object identity before popping so we NEVER remove an
        # unrelated user legend that reused the same `loc` after a prior flush.
        if (
            isinstance(guide_queue, dict)
            and prev_queued_key is not None
            and self._queued_facet_slot is not None
            and guide_queue.get(prev_queued_key) is self._queued_facet_slot
        ):
            prev_queued_slot = guide_queue.pop(prev_queued_key)

        # Temporarily stash any user-queued legend slots at `norm_loc` so
        # `self.fig.legend(...)` neither merges into nor flushes unrelated user
        # queued legends sharing the same location.
        stashed_user_slots: dict[Any, Any] = {}
        if isinstance(guide_queue, dict):
            for qk in list(guide_queue.keys()):
                if (
                    isinstance(qk, tuple)
                    and len(qk) == 3
                    and qk[0] == "legend"
                    and qk[2] == norm_loc
                ):
                    stashed_user_slots[qk] = guide_queue.pop(qk)
        before_qkeys = (
            set(guide_queue.keys()) if isinstance(guide_queue, dict) else set()
        )

        # Build and add the new legend FIRST so argument/loc validation is atomic:
        # if fig.legend() raises, restore stashed user slots and any previously
        # queued facet legend while leaving immediate legends untouched.
        try:
            if "handles" in kwargs:
                self.fig.legend(loc=loc, title=eff_title, **kwargs)
            elif self.hue_names:
                entries: list[LegendEntry] = []
                for hue_val in self.hue_names:
                    color = (
                        self._legend_color_override
                        if self._legend_color_override is not None
                        else self.palette[hue_val]
                    )
                    entry_kw: dict[str, Any] = {
                        "label": str(hue_val),
                        "color": color,
                        "kind": self._legend_kind,
                        "alpha": self._legend_alpha,
                    }
                    if self._legend_kind == "scatter":
                        entry_kw["marker"] = self._legend_marker or "o"
                    elif self._legend_kind == "line":
                        if self._legend_linestyle is not None:
                            entry_kw["linestyle"] = self._legend_linestyle
                        if self._legend_marker is not None:
                            entry_kw["marker"] = self._legend_marker
                    entries.append(LegendEntry(**entry_kw))
                self.fig.legend(handles=entries, loc=loc, title=eff_title, **kwargs)
            else:
                self.fig.legend(loc=loc, title=eff_title, **kwargs)
        except Exception:
            if isinstance(guide_queue, dict):
                guide_queue.update(stashed_user_slots)
                if prev_queued_slot is not None and prev_queued_key is not None:
                    guide_queue[prev_queued_key] = prev_queued_slot
            raise

        # Move any newly queued facet legend slot to an isolated private queue key
        # before restoring stashed user slots so user and facet queued legends at
        # the same `loc` remain strictly independent.
        new_isolated_key: Any = None
        new_isolated_slot: dict[str, Any] | None = None
        if isinstance(guide_queue, dict):
            added_qkeys = [k for k in guide_queue if k not in before_qkeys]
            if added_qkeys:
                raw_qkey = added_qkeys[-1]
                raw_slot = guide_queue.pop(raw_qkey)
                if isinstance(raw_qkey, tuple) and len(raw_qkey) == 3:
                    iso_qkey: Any = (
                        raw_qkey[0],
                        raw_qkey[1],
                        ("facet", id(self), raw_qkey[2]),
                    )
                else:
                    iso_qkey = raw_qkey
                guide_queue[iso_qkey] = raw_slot
                new_isolated_key = iso_qkey
                new_isolated_slot = raw_slot if isinstance(raw_slot, dict) else None
            # Restore stashed user slots verbatim.
            guide_queue.update(stashed_user_slots)

        guides = json.loads(self.fig._handle.spec_meta_json()).get("guides", [])
        if len(guides) > n_before:
            # Immediate legend added at index `n_before`: replace prior immediate legend if any.
            self._queued_facet_legend_key = None
            self._queued_facet_slot = None
            new_idx = n_before
            if (
                self._facet_legend_index is not None
                and 0 <= self._facet_legend_index < new_idx
                and isinstance(guides[self._facet_legend_index], dict)
                and "Legend" in guides[self._facet_legend_index]
            ):
                full_doc = json.loads(self.fig._handle.to_json())
                full_guides = full_doc.get("guides", [])
                new_guide = full_guides.pop(new_idx)
                full_guides[self._facet_legend_index] = new_guide
                self.fig._handle.restore_from_json(json.dumps(full_doc))
            else:
                self._facet_legend_index = new_idx
        else:
            # Deferred (`queue=True`) legend added to `_guide_queue`: remove any prior
            # immediate facet legend so flushing never produces duplicates, and attach
            # an `on_flush` callback so we learn its emitted guide index upon flush.
            if (
                self._facet_legend_index is not None
                and 0 <= self._facet_legend_index < len(guides)
                and isinstance(guides[self._facet_legend_index], dict)
                and "Legend" in guides[self._facet_legend_index]
            ):
                full_doc = json.loads(self.fig._handle.to_json())
                full_guides = full_doc.get("guides", [])
                full_guides.pop(self._facet_legend_index)
                self.fig._handle.restore_from_json(json.dumps(full_doc))
                self._facet_legend_index = None
            self._queued_facet_legend_key = new_isolated_key
            self._queued_facet_slot = new_isolated_slot
            if self._queued_facet_slot is not None:
                tracked_slot = self._queued_facet_slot

                def _on_flush(
                    emitted_idx: int,
                    _slot: dict[str, Any] = tracked_slot,
                ) -> None:
                    if self._queued_facet_slot is _slot:
                        self._facet_legend_index = emitted_idx
                        self._queued_facet_legend_key = None
                        self._queued_facet_slot = None

                tracked_slot.setdefault("on_flush", []).append(_on_flush)

        return self

    # ── Display & export delegation ─────────────────────────────────────────

    def save(self, path: str | Path | Any, **kwargs: Any) -> Path | None:
        """Save the facet figure to disk or a buffer (delegates to :meth:`Figure.save`).

        Parameters
        ----------
        path : str, Path, or file-like
            Destination file path or writable buffer.
        **kwargs : Any
            Export options (``dpi``, ``format``, ``backend``, ``transparent``) forwarded
            to :meth:`Figure.save`.

        Returns
        -------
        Path or None
            Resolved output ``Path`` when writing to disk, or ``None`` for buffers.

        Examples
        --------
        >>> import io
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> buf = io.BytesIO()
        >>> plt.facet(data, x="x", y="y", col="p", kind="line").save(buf, format="svg")
        >>> assert b"<svg" in buf.getvalue()
        """
        return self.fig.save(path, **kwargs)

    def to_svg(self, **kwargs: Any) -> str:
        """Render the facet figure to SVG (delegates to :meth:`Figure.to_svg`).

        Parameters
        ----------
        **kwargs : Any
            Optional backend overrides forwarded to :meth:`Figure.to_svg`.

        Returns
        -------
        str
            UTF-8 vector SVG document string.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> svg = plt.facet(data, x="x", y="y", col="p", kind="line").to_svg()
        >>> assert "<svg" in svg
        """
        return self.fig.to_svg(**kwargs)

    def to_png(self, **kwargs: Any) -> bytes:
        """Render the facet figure to PNG bytes (delegates to :meth:`Figure.to_png`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``dpi`` and ``backend`` overrides forwarded to :meth:`Figure.to_png`.

        Returns
        -------
        bytes
            PNG-encoded image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> png = plt.facet(data, x="x", y="y", col="p", kind="line").to_png(dpi=72, backend="cpu")
        >>> assert png[1:4] == b"PNG"
        """
        return self.fig.to_png(**kwargs)

    def to_tiff(self, **kwargs: Any) -> bytes:
        """Render the facet figure to publication lossless TIFF bytes (delegates to :meth:`Figure.to_tiff`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``dpi``, ``compression``, ``backend``, and ``alpha`` overrides
            forwarded to :meth:`Figure.to_tiff`.

        Returns
        -------
        bytes
            Lossless TIFF-encoded image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> tiff = plt.facet(data, x="x", y="y", col="p", kind="line").to_tiff(dpi=72, backend="cpu")
        >>> assert tiff[:2] == b"II"
        """
        return self.fig.to_tiff(**kwargs)

    def to_pdf(self, **kwargs: Any) -> bytes:
        """Render the facet figure to vector PDF bytes (delegates to :meth:`Figure.to_pdf`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``backend`` and ``compress`` overrides forwarded to :meth:`Figure.to_pdf`.

        Returns
        -------
        bytes
            Raw PDF document bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> pdf = plt.facet(data, x="x", y="y", col="p", kind="line").to_pdf()
        >>> assert pdf.startswith(b"%PDF")
        """
        return self.fig.to_pdf(**kwargs)

    def to_embed_html(self, **kwargs: Any) -> str:
        """Render interactive embeddable HTML (delegates to :meth:`Figure.to_embed_html`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``include_js``, ``facecolor``, and ``linked_brush`` options
            forwarded to :meth:`Figure.to_embed_html`.

        Returns
        -------
        str
            Self-contained interactive HTML fragment string.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> html = plt.facet(data, x="x", y="y", col="p", kind="line").to_embed_html()
        >>> assert "<div" in html
        """
        return self.fig.to_embed_html(**kwargs)

    def to_json(self) -> str:
        """Serialize the figure specification to JSON (delegates to :meth:`Figure.to_json`).

        Returns
        -------
        str
            Canonical JSON string for the underlying ``FigureSpec``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> spec_json = plt.facet(data, x="x", y="y", col="p", kind="line").to_json()
        >>> assert len(spec_json) > 0
        """
        return self.fig.to_json()

    def show(self, **kwargs: Any) -> Figure | None:
        """Display the facet figure (delegates to :meth:`Figure.show`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``title``, ``window``, and ``block`` options forwarded to :meth:`Figure.show`.

        Returns
        -------
        Figure or None
            Parent :class:`Figure` (or ``None`` when rendered inline in a notebook).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> g = plt.facet(data, x="x", y="y", col="p", kind="line")
        >>> g.show(window=False)
        """
        return self.fig.show(**kwargs)

    def _repr_png_(self) -> bytes | None:
        return self.fig._repr_png_()

    def _repr_svg_(self) -> str | None:
        return self.fig._repr_svg_()

    def _repr_pdf_(self) -> bytes | None:
        return self.fig._repr_pdf_()

    def _repr_html_(self) -> str | None:
        return self.fig._repr_html_()

    def _repr_mimebundle_(
        self,
        include: Sequence[str] | set[str] | str | None = None,
        exclude: Sequence[str] | set[str] | str | None = None,
        dpi: float | None = None,
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        """Delegate rich notebook / Quarto MIME bundle rendering to ``self.fig``."""
        return self.fig._repr_mimebundle_(include=include, exclude=exclude, dpi=dpi)

    def __repr__(self) -> str:
        parts = [f"nrows={self.nrows}", f"ncols={self.ncols}"]
        if self.row_var is not None:
            parts.append(f"row={self.row_var!r}")
        if self.col_var is not None:
            parts.append(f"col={self.col_var!r}")
        if self.hue_var is not None:
            parts.append(f"hue={self.hue_var!r}")
        return f"FacetGrid({', '.join(parts)})"


# ── Declarative kind dispatch helpers ───────────────────────────────────────


def _global_categories(arr: np.ndarray, *, dropna: bool) -> list[str] | None:
    """Return ordered category strings if `arr` is categorical (and not datetime/cftime)."""
    if _data.is_datetime_array(arr) or _data.is_cftime_array(arr):
        return None
    if not _data.is_categorical_array(arr):
        return None
    miss = _missing_mask(arr)
    cats: list[str] = []
    seen: set[str] = set()
    for idx, val in enumerate(_iter_array_values(arr)):
        if miss[idx]:
            if dropna:
                continue
            s = _NA_LABEL
        else:
            s = _category_key(val)
        if s not in seen:
            seen.add(s)
            cats.append(s)
    return cats


def _encode_axis_values(
    arr: np.ndarray,
    categories: list[str] | None,
) -> np.ndarray:
    """Encode a categorical slice using global `categories`, or normalize numeric/datetime array."""
    if categories is not None:
        index_map = {lbl: float(i) for i, lbl in enumerate(categories)}
        miss = _missing_mask(arr)
        positions = np.empty(int(arr.size), dtype=np.float64)
        for i, val in enumerate(_iter_array_values(arr)):
            if miss[i]:
                positions[i] = index_map.get(_NA_LABEL, np.nan)
            else:
                key = _category_key(val)
                positions[i] = index_map.get(key, np.nan)
        return positions
    return _to_numeric_plot_array(arr)


def _apply_category_ticks(
    ax: Axes,
    *,
    x_cats: list[str] | None = None,
    y_cats: list[str] | None = None,
) -> None:
    """Apply consistent global category ticks and labels on an axis."""
    if x_cats is not None and len(x_cats) > 0:
        ax.format(
            xticks=list(range(len(x_cats))),
            xticklabels=list(x_cats),
        )
    if y_cats is not None and len(y_cats) > 0:
        ax.format(
            yticks=list(range(len(y_cats))),
            yticklabels=list(y_cats),
        )


def _plot_ecdf_subset(
    ax: Axes,
    vals: np.ndarray,
    *,
    horizontal: bool,
    color: str | None,
    label: str | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot vertical or horizontal ECDF for a single subset."""
    kw = dict(plot_kwargs)
    if color is not None and "color" not in kw and "c" not in kw:
        kw["color"] = color
    if label is not None and "label" not in kw:
        kw["label"] = label

    clean_vals = _to_numeric_plot_array(vals)
    if not horizontal:
        ax.ecdf(clean_vals, **kw)
        return

    # Horizontal ECDF: probability on x-axis, sorted data on y-axis.
    complementary = bool(kw.pop("complementary", False))
    arr = np.asarray(clean_vals, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    arr.sort(kind="mergesort")
    uniq, counts = np.unique(arr, return_counts=True)
    cum = np.cumsum(counts) / float(arr.size)
    probs = (1.0 - cum) if complementary else cum
    start_p = 1.0 if complementary else 0.0
    ys = np.repeat(uniq, 2)
    xs = np.empty(2 * uniq.size, dtype=np.float64)
    xs[0] = start_p
    if uniq.size > 1:
        xs[1:-1:2] = probs[:-1]
        xs[2::2] = probs[:-1]
    xs[-1] = probs[-1]
    if "lw" not in kw and "linewidth" not in kw:
        kw["linewidth"] = 1.5
    ax.plot(xs, ys, **kw)


def _plot_reg_subset(
    ax: Axes,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    color: str | None,
    label: str | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot scatter + OLS regression line (with optional 95% CI band) for one subset."""
    kw = dict(plot_kwargs)
    order = int(kw.pop("order", 1))
    ci = kw.pop("ci", 95)
    scatter_kws = dict(kw.pop("scatter_kws", {}) or {})
    line_kws = dict(kw.pop("line_kws", {}) or {})

    x_clean_arr = _to_numeric_plot_array(x_arr)
    y_clean_arr = _to_numeric_plot_array(y_arr)
    x_num, _, is_dt_x = _data.to_numeric_or_categorical(x_clean_arr)
    y_num, _, _ = _data.to_numeric_or_categorical(y_clean_arr)
    x_f = np.asarray(x_num, dtype=np.float64)
    y_f = np.asarray(y_num, dtype=np.float64)
    mask = np.isfinite(x_f) & np.isfinite(y_f)
    if not np.any(mask):
        return
    x_f = x_f[mask]
    y_f = y_f[mask]
    x_raw_clean = x_clean_arr[mask]

    eff_color = kw.pop("color", kw.pop("c", color))
    eff_alpha = kw.pop("alpha", None)

    sc_kw = dict(kw)
    sc_kw.update(scatter_kws)
    if eff_color is not None:
        sc_kw.setdefault("color", eff_color)
    sc_kw.setdefault("alpha", eff_alpha if eff_alpha is not None else 0.7)
    if label is not None:
        sc_kw.setdefault("label", label)

    ax.scatter(x_raw_clean if is_dt_x else x_f, y_f, **sc_kw)

    n = int(x_f.size)
    deg = max(1, min(order, n - 1))
    if n >= 2 and float(np.ptp(x_f)) > 0.0:
        coeffs = np.polyfit(x_f, y_f, deg=deg)
        x_grid = np.linspace(float(x_f.min()), float(x_f.max()), 100)
        y_hat = np.polyval(coeffs, x_grid)

        if is_dt_x:
            # Convert unix seconds back to datetime64[us] for datetime axes.
            x_plot_grid: Any = (x_grid * 1e6).astype("int64").astype("datetime64[us]")
        else:
            x_plot_grid = x_grid

        ln_kw = dict(line_kws)
        if eff_color is not None:
            ln_kw.setdefault("color", eff_color)
        ln_kw.setdefault("linewidth", 1.8)
        ax.plot(x_plot_grid, y_hat, **ln_kw)

        # Analytical OLS confidence band for linear fit when ci is enabled.
        if ci and deg == 1 and n > 2:
            resid = y_f - np.polyval(coeffs, x_f)
            s_err = float(np.sqrt(np.sum(resid**2) / (n - 2)))
            x_mean = float(np.mean(x_f))
            sxx = float(np.sum((x_f - x_mean) ** 2))
            if sxx > 0.0 and math.isfinite(s_err):
                se_fit = s_err * np.sqrt((1.0 / n) + ((x_grid - x_mean) ** 2) / sxx)
                t_val = _t_critical_95(n - 2)
                half = t_val * se_fit
                ax.fill_between(
                    x_plot_grid,
                    y_hat - half,
                    y_hat + half,
                    color=eff_color,
                    alpha=0.18,
                    linewidth=0.0,
                )


def _plot_categorical_dist(
    grid: FacetGrid,
    *,
    kind: str,
    x: str | None,
    y: str | None,
    x_cats: list[str] | None,
    y_cats: list[str] | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot `box`, `violin`, or `strip` across every facet with consistent category/hue alignment."""
    kw_base = dict(plot_kwargs)
    jitter_val = float(kw_base.pop("jitter", 0.18)) if kind == "strip" else 0.0
    dodge = bool(kw_base.pop("dodge", True))
    seed = int(kw_base.pop("seed", 0)) if kind == "strip" else 0
    rng = np.random.default_rng(seed) if kind == "strip" else None

    has_hue = grid.hue_var is not None
    hue_iter: Sequence[Any] = grid.hue_names if has_hue else [None]
    n_hues = len(grid.hue_names) if has_hue else 1
    default_color = _colors.get_colors(str(rc["cycle"]), 1)[0]

    # Determine orientation and category/value roles.
    if x is not None and y is not None:
        # Horizontal when y is categorical and x is numeric.
        horizontal = (y_cats is not None) and (x_cats is None)
        cat_col = y if horizontal else x
        val_col = x if horizontal else y
        cat_list = y_cats if horizontal else x_cats
        if cat_list is None:
            # Numeric discrete categories -> use sorted unique finite values as category labels.
            raw_cat = grid._columns[cat_col]
            uniq_vals = _ordered_unique_levels(raw_cat, dropna=grid.dropna)
            try:
                uniq_vals = sorted(uniq_vals)
            except TypeError:
                pass
            cat_list = [_category_key(v) for v in uniq_vals]
    else:
        # 1D distribution (`y` only -> vertical, `x` only -> horizontal).
        horizontal = y is None
        cat_col = None
        val_col = y if y is not None else x
        assert val_col is not None
        cat_list = None

    offsets, dodged_w = _data.compute_dodged_offsets(
        n_hues if (has_hue and dodge) else 1, total_width=0.76
    )

    for facet_key, ax in grid.axes_map.items():
        if cat_col is not None and cat_list is not None:
            cat_to_idx = {c: i for i, c in enumerate(cat_list)}
            for h_idx, hue_val in enumerate(hue_iter):
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [cat_col, val_col])
                if idx.size == 0:
                    continue

                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else kw_base.get("color", default_color)
                )
                offset = offsets[h_idx] if (has_hue and dodge) else 0.0
                c_arr = grid._columns[cat_col][idx]
                c_miss = _missing_mask(c_arr)
                v_arr = np.asarray(
                    _data.to_numeric_or_categorical(
                        _to_numeric_plot_array(grid._columns[val_col][idx])
                    )[0],
                    dtype=np.float64,
                )

                if kind == "strip":
                    assert rng is not None
                    pos_list: list[float] = []
                    val_list: list[float] = []
                    for i_row, (c_val, v_val) in enumerate(
                        zip(_iter_array_values(c_arr), v_arr.tolist())
                    ):
                        if not math.isfinite(v_val):
                            continue
                        ck = _NA_LABEL if c_miss[i_row] else _category_key(c_val)
                        ci = cat_to_idx.get(ck)
                        if ci is None:
                            continue
                        pos_list.append(float(ci) + offset)
                        val_list.append(v_val)
                    if not pos_list:
                        continue
                    pos = np.asarray(pos_list, dtype=np.float64)
                    vals_clean = np.asarray(val_list, dtype=np.float64)
                    spread = jitter_val * (dodged_w if (has_hue and dodge) else 1.0)
                    if spread > 0.0:
                        pos = pos + rng.uniform(-spread, spread, size=pos.size)
                    sc_kw = dict(kw_base)
                    sc_kw.setdefault("color", col_color)
                    sc_kw.setdefault("alpha", 0.75)
                    if has_hue:
                        sc_kw.setdefault("label", str(hue_val))
                    if horizontal:
                        ax.scatter(vals_clean, pos, **sc_kw)
                    else:
                        ax.scatter(pos, vals_clean, **sc_kw)
                else:
                    # Group numeric values by category position.
                    grouped: dict[int, list[float]] = {}
                    for i_row, (c_val, v_val) in enumerate(
                        zip(_iter_array_values(c_arr), v_arr.tolist())
                    ):
                        if not math.isfinite(v_val):
                            continue
                        ck = _NA_LABEL if c_miss[i_row] else _category_key(c_val)
                        ci = cat_to_idx.get(ck)
                        if ci is None:
                            continue
                        grouped.setdefault(ci, []).append(v_val)
                    if not grouped:
                        continue
                    sorted_cis = sorted(grouped.keys())
                    datasets = [grouped[ci] for ci in sorted_cis]
                    positions = [float(ci) + offset for ci in sorted_cis]
                    call_kw = dict(kw_base)
                    call_kw.setdefault("color", col_color)
                    eff_w = call_kw.pop("widths", call_kw.pop("width", None))
                    if eff_w is None:
                        eff_w = (dodged_w * 0.88) if (has_hue and dodge) else 0.6
                    if kind == "box":
                        ax.boxplot(
                            datasets,
                            positions=positions,
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )
                    else:
                        ax.violinplot(
                            datasets,
                            positions=positions,
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )

            if horizontal:
                _apply_category_ticks(ax, y_cats=cat_list)
            else:
                _apply_category_ticks(ax, x_cats=cat_list)
        else:
            # 1D categorical distribution (optionally split by hue across positions 0..n_hues-1).
            for h_idx, hue_val in enumerate(hue_iter):
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [val_col])
                if idx.size == 0:
                    continue
                v_arr = np.asarray(
                    _data.to_numeric_or_categorical(
                        _to_numeric_plot_array(grid._columns[val_col][idx])
                    )[0],
                    dtype=np.float64,
                )
                v_arr = v_arr[np.isfinite(v_arr)]
                if v_arr.size == 0:
                    continue

                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else kw_base.get("color", default_color)
                )
                pos_center = float(h_idx) if has_hue else 0.0

                if kind == "strip":
                    assert rng is not None
                    pos = np.full(v_arr.size, pos_center, dtype=np.float64)
                    if jitter_val > 0.0:
                        pos = pos + rng.uniform(
                            -jitter_val, jitter_val, size=v_arr.size
                        )
                    sc_kw = dict(kw_base)
                    sc_kw.setdefault("color", col_color)
                    sc_kw.setdefault("alpha", 0.75)
                    if has_hue:
                        sc_kw.setdefault("label", str(hue_val))
                    if horizontal:
                        ax.scatter(v_arr, pos, **sc_kw)
                    else:
                        ax.scatter(pos, v_arr, **sc_kw)
                else:
                    call_kw = dict(kw_base)
                    call_kw.setdefault("color", col_color)
                    eff_w = call_kw.pop("widths", call_kw.pop("width", 0.55))
                    if kind == "box":
                        ax.boxplot(
                            [v_arr],
                            positions=[pos_center],
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )
                    else:
                        ax.violinplot(
                            [v_arr],
                            positions=[pos_center],
                            widths=float(eff_w),
                            vert=not horizontal,
                            **call_kw,
                        )

            if has_hue:
                hue_labels = [str(h) for h in grid.hue_names]
                if horizontal:
                    _apply_category_ticks(ax, y_cats=hue_labels)
                else:
                    _apply_category_ticks(ax, x_cats=hue_labels)


def _datetime_step_seconds(arr: np.ndarray) -> float:
    """Estimate positive spacing (in seconds) between unique non-missing datetime positions."""
    miss = _missing_mask(arr)
    clean = arr[~miss] if np.any(miss) else arr
    if clean.size == 0:
        return 86400.0
    secs = _data._datetime_array_to_unix_seconds(clean)
    fin = np.unique(secs[np.isfinite(secs)])
    if fin.size >= 2:
        diffs = np.diff(fin)
        pos_diffs = diffs[diffs > 0.0]
        if pos_diffs.size > 0:
            return float(pos_diffs.min())
    return 86400.0


def _plot_bar_or_barh(
    grid: FacetGrid,
    *,
    kind: str,
    x: Any,
    y: Any,
    x_cats: list[str] | None,
    y_cats: list[str] | None,
    plot_kwargs: Mapping[str, Any],
) -> None:
    """Plot `bar` or `barh` across facets with consistent category alignment & hue dodging."""
    horizontal = kind == "barh"
    pos_col = y if horizontal else x
    val_col = x if horizontal else y
    pos_cats = y_cats if horizontal else x_cats

    kw_base = dict(plot_kwargs)
    stacked = bool(kw_base.pop("stacked", False) or kw_base.pop("stack", False))
    total_width = float(kw_base.pop("height" if horizontal else "width", 0.8))
    has_hue = grid.hue_var is not None
    hue_iter: Sequence[Any] = grid.hue_names if has_hue else [None]
    n_hues = len(grid.hue_names) if has_hue else 1
    default_color = _colors.get_colors(str(rc["cycle"]), 1)[0]

    offsets, bar_thick = _data.compute_dodged_offsets(
        n_hues if (has_hue and not stacked) else 1,
        total_width=total_width,
    )

    # Derive datetime step strictly from surviving plotted rows (excluding dropped facets/hues and NaNs/pd.NA).
    active_idx = grid._active_row_indices()
    surviving_idx = grid._drop_missing_indices(active_idx, [pos_col, val_col])
    pos_surviving = (
        grid._columns[pos_col][surviving_idx]
        if surviving_idx.size > 0
        else grid._columns[pos_col]
    )
    is_dt_global = pos_cats is None and _data.is_datetime_array(pos_surviving)
    dt_step_s = _datetime_step_seconds(pos_surviving) if is_dt_global else 1.0

    for facet_key, ax in grid.axes_map.items():
        stack_accum: dict[float, float] = {}
        for h_idx, hue_val in enumerate(hue_iter):
            idx = grid._subset_indices(facet_key, hue_val)
            idx = grid._drop_missing_indices(idx, [pos_col, val_col])
            if idx.size == 0:
                continue

            raw_pos = grid._columns[pos_col][idx]
            raw_val = _to_numeric_plot_array(grid._columns[val_col][idx])
            val_num = np.asarray(
                _data.to_numeric_or_categorical(raw_val)[0], dtype=np.float64
            )
            col_color = (
                grid.palette[hue_val]
                if has_hue
                else kw_base.get("color", default_color)
            )
            call_kw = dict(kw_base)
            call_kw.setdefault("color", col_color)
            if has_hue:
                call_kw.setdefault("label", str(hue_val))

            if pos_cats is not None:
                base_pos_num = _encode_axis_values(raw_pos, pos_cats)
                is_dt_pos = False
            elif is_dt_global:
                base_pos_num = _data._datetime_array_to_unix_seconds(raw_pos)
                is_dt_pos = True
            else:
                base_pos_num = np.asarray(
                    _data.to_numeric_or_categorical(_to_numeric_plot_array(raw_pos))[0],
                    dtype=np.float64,
                )
                is_dt_pos = False

            if has_hue and not stacked:
                shifted_num = base_pos_num + offsets[h_idx] * (
                    dt_step_s if is_dt_pos else 1.0
                )
                if is_dt_pos:
                    draw_pos: Any = (
                        (shifted_num * 1e6).astype("int64").astype("datetime64[us]")
                    )
                else:
                    draw_pos = shifted_num
                eff_thick = bar_thick * dt_step_s if is_dt_pos else bar_thick
            else:
                draw_pos = raw_pos if is_dt_pos else base_pos_num
                eff_thick = total_width * dt_step_s if is_dt_pos else total_width

            if is_dt_pos:
                call_kw.setdefault("absolute_width", True)

            if stacked:
                bases = [stack_accum.get(float(p), 0.0) for p in base_pos_num]
                for p, v in zip(base_pos_num, val_num):
                    if math.isfinite(float(v)) and math.isfinite(float(p)):
                        stack_accum[float(p)] = stack_accum.get(float(p), 0.0) + float(
                            v
                        )
                if horizontal:
                    call_kw["left"] = bases
                else:
                    call_kw["bottom"] = bases

            if horizontal:
                ax.barh(draw_pos, val_num, height=eff_thick, **call_kw)
            else:
                ax.bar(draw_pos, val_num, width=eff_thick, **call_kw)

        if pos_cats is not None:
            if horizontal:
                _apply_category_ticks(ax, y_cats=pos_cats)
            else:
                _apply_category_ticks(ax, x_cats=pos_cats)


def facet(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    col: str | None = None,
    row: str | None = None,
    kind: str = "scatter",
    col_wrap: int | None = None,
    row_order: Sequence[Any] | None = None,
    col_order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    palette: Any = None,
    share: bool | int | str | None = True,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    legend: bool = True,
    legend_loc: str = "r",
    legend_title: str | None = None,
    title_template: str | None = None,
    margin_titles: bool = False,
    dropna: bool = True,
    abc: bool | str = False,
    suptitle: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    refwidth: float | str | None = None,
    axwidth: float | str | None = None,
    aspect: float | None = None,
    figsize: tuple[Any, Any] | None = None,
    **plot_kwargs: Any,
) -> FacetGrid:
    """Create a declarative multi-panel faceted plot directly from tabular data.

    Works across ``dict`` of arrays, ``pandas.DataFrame``, ``polars.DataFrame``,
    ``pyarrow.Table``, ``duckdb`` relations, ``narwhals.DataFrame``, and
    ``xarray.Dataset`` / ``xarray.DataArray`` with consistent ``hue`` colors and
    a single shared figure-level legend.

    Parameters
    ----------
    data : Mapping, pandas.DataFrame, polars.DataFrame, pyarrow.Table, duckdb relation, narwhals.DataFrame, or xarray object
        Tidy (long-form) tabular dataset providing columns referenced by ``x``, ``y``,
        ``hue``, ``col``, and ``row``.
    x : str, optional
        Column name mapped to the horizontal x-axis.
    y : str, optional
        Column name mapped to the vertical y-axis.
    hue : str, optional
        Column name mapped to consistent colors across every facet panel.
    col : str, optional
        Column name defining horizontal grid facet columns.
    row : str, optional
        Column name defining vertical grid facet rows.
    kind : str, default "scatter"
        Plot geometry. Supported kinds: ``"scatter"``, ``"line"``/``"plot"``,
        ``"bar"``, ``"barh"``, ``"hist"``, ``"kde"``, ``"box"``/``"boxplot"``,
        ``"violin"``/``"violinplot"``, ``"strip"``/``"stripplot"``, ``"ecdf"``,
        ``"hexbin"``, ``"reg"``/``"regplot"``, ``"area"``, ``"step"``,
        ``"stem"``.
    col_wrap : int, optional
        Wrap column facets after this many panels per row. Cannot be used with
        ``row``.
    row_order : sequence of Any, optional
        Explicit level ordering for the ``row`` facet dimension.
    col_order : sequence of Any, optional
        Explicit level ordering for the ``col`` facet dimension.
    hue_order : sequence of Any, optional
        Explicit level ordering for the ``hue`` color dimension.
    palette : str, Cycle, Colormap, sequence, or mapping, optional
        Color palette (name, :class:`Cycle`, :class:`Colormap`, sequence of colors,
        or ``{level: color}`` dict) applied to ``hue`` levels.
    share : bool, int, or {"row", "col", "all", "none"}, optional
        Unified axis sharing mode across rows and columns (defaults to ``True``).
    sharex : bool, int, or {"row", "col", "all", "none"}, optional
        Horizontal axis sharing override.
    sharey : bool, int, or {"row", "col", "all", "none"}, optional
        Vertical axis sharing override.
    legend : bool, default True
        Whether to add a single shared figure-level legend when ``hue`` is set.
    legend_loc : str, default "r"
        Location for the shared figure-level legend (e.g. ``"r"``, ``"b"``).
    legend_title : str, optional
        Custom title for the shared legend (defaults to ``hue``).
    title_template : str, optional
        Custom facet title template supporting ``{row_var}``, ``{row_name}``,
        ``{col_var}``, and ``{col_name}``.
    margin_titles : bool, default False
        Place row and column titles on the outer margins instead of above every
        panel.
    dropna : bool, default True
        Drop missing values from facet/hue levels and plotted data.
    abc : bool or str, default False
        Panel lettering style (e.g. ``True``, ``"a."``, ``"(a)"``).
    suptitle : str, optional
        Figure super-title.
    xlabel : str, optional
        Custom outer x-axis label (defaults to ``x`` or distribution summary label).
    ylabel : str, optional
        Custom outer y-axis label (defaults to ``y`` or ``"Count"``/``"Density"``).
    refwidth : float or str, optional
        Target reference panel width in inches or unit string.
    axwidth : float or str, optional
        UltraPlot alias for ``refwidth``.
    aspect : float, optional
        Target panel aspect ratio (width / height).
    figsize : tuple of (width, height), optional
        Explicit overall figure size in inches or unit strings.
    **plot_kwargs : Any
        Extra keyword arguments forwarded to the underlying ``Axes`` plotting
        method.

    Returns
    -------
    FacetGrid
        The constructed and populated :class:`FacetGrid`.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(23)
    >>> x = np.linspace(0.0, 6.0, 30)
    >>> data = {
    ...     "time": np.tile(x, 4),
    ...     "signal": np.concatenate([
    ...         np.exp(-0.2 * x) + 0.05 * rng.normal(size=30),
    ...         np.exp(-0.5 * x) + 0.05 * rng.normal(size=30),
    ...         np.exp(-0.3 * x) + 0.05 * rng.normal(size=30),
    ...         np.exp(-0.8 * x) + 0.05 * rng.normal(size=30),
    ...     ]),
    ...     "condition": (["Baseline"] * 30 + ["Inhibited"] * 30) * 2,
    ...     "tissue": ["Liver"] * 60 + ["Kidney"] * 60,
    ... }
    >>> g = plt.facet(
    ...     data,
    ...     x="time",
    ...     y="signal",
    ...     hue="condition",
    ...     col="tissue",
    ...     kind="line",
    ...     xlabel="Time ($t$, h)",
    ...     ylabel="Concentration ($C$)",
    ...     abc="a.",
    ... )
    >>> svg = g.to_svg()
    >>> assert "<svg" in svg
    """
    if not isinstance(kind, str) or kind.strip().lower() not in _KIND_ALIASES:
        supported_str = ", ".join(repr(k) for k in SUPPORTED_KINDS)
        raise ValueError(
            f"Unknown facet `kind={kind!r}`. Supported kinds: {supported_str}."
        )
    canon_kind = _KIND_ALIASES[kind.strip().lower()]

    # Validate required x/y columns for the chosen kind.
    if canon_kind in _KINDS_REQUIRE_XY:
        if x is None or y is None:
            raise ValueError(
                f"Facet kind={kind!r} requires both `x` and `y` column names."
            )
    elif canon_kind in _KINDS_1D_DIST:
        if x is None and y is None:
            raise ValueError(
                f"Facet kind={kind!r} requires at least `x` or `y` column name."
            )
        if x is not None and y is not None:
            raise ValueError(
                f"Facet kind={kind!r} is a 1D distribution plot and accepts either "
                "`x` or `y`, not both."
            )
    elif canon_kind in _KINDS_CAT_DIST and x is None and y is None:
        raise ValueError(
            f"Facet kind={kind!r} requires at least `x` or `y` column name."
        )

    # Validate hue encoding conflicts.
    if canon_kind == "hexbin" and hue is not None:
        raise ValueError(
            "Facet kind='hexbin' does not support `hue` (bin density is encoded via "
            "colormap); use `col`/`row` faceting instead."
        )
    if hue is not None and ("color" in plot_kwargs or "c" in plot_kwargs):
        raise ValueError(
            "Cannot specify explicit `color`/`c` together with `hue`; use `palette` "
            "to customize hue colors."
        )

    # Materialize/validate data ONCE (critical for DuckDB sequences/relations & exact xarray scoping).
    required_data_cols = [c for c in (x, y, hue, col, row) if c is not None]
    raw_unwrapped = _unwrap_data(data)
    if _data._is_xarray_dataset(raw_unwrapped):
        preextracted = _extract_xarray_dataset(
            raw_unwrapped, required_data_cols, exact=True
        )
    else:
        preextracted = _extract_table(data, required_cols=required_data_cols)

    # Build the FacetGrid shell reusing the validated table.
    grid = FacetGrid(
        data,
        row=row,
        col=col,
        hue=hue,
        col_wrap=col_wrap,
        row_order=row_order,
        col_order=col_order,
        hue_order=hue_order,
        palette=palette,
        share=share,
        sharex=sharex,
        sharey=sharey,
        margin_titles=margin_titles,
        dropna=dropna,
        abc=abc,
        suptitle=suptitle,
        figsize=figsize,
        refwidth=refwidth,
        axwidth=axwidth,
        aspect=aspect,
        _preextracted=preextracted,
    )

    if title_template is not None:
        grid.set_titles(template=title_template)

    # Pre-compute global categorical encodings over active rows so every facet shares tick order.
    active_idx = grid._active_row_indices()
    x_cats = (
        _global_categories(
            grid._columns[x][active_idx] if active_idx.size > 0 else grid._columns[x],
            dropna=dropna,
        )
        if x is not None
        else None
    )
    y_cats = (
        _global_categories(
            grid._columns[y][active_idx] if active_idx.size > 0 else grid._columns[y],
            dropna=dropna,
        )
        if y is not None
        else None
    )

    grid._update_legend_meta(canon_kind, plot_kwargs)
    has_hue = grid.hue_var is not None
    hue_iter: Sequence[Any] = grid.hue_names if has_hue else [None]
    default_color = _colors.get_colors(str(rc["cycle"]), 1)[0]

    # Dispatch plotting by canonical kind.
    if canon_kind in ("box", "violin", "strip"):
        _plot_categorical_dist(
            grid,
            kind=canon_kind,
            x=x,
            y=y,
            x_cats=x_cats,
            y_cats=y_cats,
            plot_kwargs=plot_kwargs,
        )
    elif canon_kind in ("bar", "barh"):
        assert x is not None and y is not None
        _plot_bar_or_barh(
            grid,
            kind=canon_kind,
            x=x,
            y=y,
            x_cats=x_cats,
            y_cats=y_cats,
            plot_kwargs=plot_kwargs,
        )
    elif canon_kind in ("hist", "kde", "ecdf"):
        horizontal = x is None and y is not None
        val_col = y if horizontal else x
        assert val_col is not None
        val_cats = y_cats if horizontal else x_cats

        # For shared histograms without an explicit `range`, compute bounds strictly
        # over surviving active rows (after facet, hue, and val_col dropna filtering).
        global_hist_range: tuple[float, float] | None = None
        if canon_kind == "hist" and "range" not in plot_kwargs:
            surviving = grid._drop_missing_indices(active_idx, [val_col])
            if surviving.size > 0:
                if val_cats is not None:
                    all_vals = _encode_axis_values(
                        grid._columns[val_col][surviving], val_cats
                    )
                else:
                    val_slice = _to_numeric_plot_array(
                        grid._columns[val_col][surviving]
                    )
                    all_vals = np.asarray(
                        _data.to_numeric_or_categorical(val_slice)[0],
                        dtype=np.float64,
                    )
                fin = all_vals[np.isfinite(all_vals)]
                if fin.size > 0:
                    vmin, vmax = float(fin.min()), float(fin.max())
                    if vmin < vmax:
                        global_hist_range = (vmin, vmax)

        for facet_key, ax in grid.axes_map.items():
            for hue_val in hue_iter:
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [val_col])
                if idx.size == 0:
                    continue
                if val_cats is not None:
                    vals = _encode_axis_values(grid._columns[val_col][idx], val_cats)
                else:
                    vals = _to_numeric_plot_array(grid._columns[val_col][idx])
                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else plot_kwargs.get("color", default_color)
                )
                lbl = str(hue_val) if has_hue else None
                kw = dict(plot_kwargs)
                if "color" not in kw and "c" not in kw:
                    kw["color"] = col_color
                if lbl is not None and "label" not in kw:
                    kw["label"] = lbl

                if canon_kind == "hist":
                    if horizontal:
                        kw.setdefault("horizontal", True)
                    if global_hist_range is not None and "range" not in kw:
                        kw["range"] = global_hist_range
                    if has_hue:
                        kw.setdefault("alpha", 0.55)
                    ax.hist(vals, **kw)
                elif canon_kind == "kde":
                    if horizontal:
                        kw.setdefault("horizontal", True)
                    ax.kde(vals, **kw)
                else:
                    _plot_ecdf_subset(
                        ax,
                        vals,
                        horizontal=horizontal,
                        color=col_color,
                        label=lbl,
                        plot_kwargs=plot_kwargs,
                    )

            if val_cats is not None:
                if horizontal:
                    _apply_category_ticks(ax, y_cats=val_cats)
                else:
                    _apply_category_ticks(ax, x_cats=val_cats)
    else:
        # 2D relational kinds: scatter, line, area, step, stem, hexbin, reg.
        assert x is not None and y is not None
        for facet_key, ax in grid.axes_map.items():
            for hue_val in hue_iter:
                idx = grid._subset_indices(facet_key, hue_val)
                idx = grid._drop_missing_indices(idx, [x, y])
                if idx.size == 0:
                    continue
                sx = _encode_axis_values(grid._columns[x][idx], x_cats)
                sy = _encode_axis_values(grid._columns[y][idx], y_cats)
                col_color = (
                    grid.palette[hue_val]
                    if has_hue
                    else plot_kwargs.get("color", default_color)
                )
                lbl = str(hue_val) if has_hue else None

                if canon_kind == "reg":
                    _plot_reg_subset(
                        ax,
                        sx,
                        sy,
                        color=col_color,
                        label=lbl,
                        plot_kwargs=plot_kwargs,
                    )
                    continue

                if canon_kind == "hexbin":
                    hb_kw = dict(plot_kwargs)
                    if lbl is not None and "label" not in hb_kw:
                        hb_kw["label"] = lbl
                    ax.hexbin(sx, sy, **hb_kw)
                    continue

                kw = dict(plot_kwargs)
                if "color" not in kw and "c" not in kw:
                    kw["color"] = col_color
                if lbl is not None and "label" not in kw:
                    kw["label"] = lbl

                if canon_kind == "scatter":
                    ax.scatter(sx, sy, **kw)
                elif canon_kind == "line":
                    ax.plot(sx, sy, **kw)
                elif canon_kind == "area":
                    if has_hue:
                        kw.setdefault("alpha", 0.35)
                    ax.area(sx, sy, **kw)
                elif canon_kind == "step":
                    ax.step(sx, sy, **kw)
                elif canon_kind == "stem":
                    ax.stem(sx, sy, **kw)

            if x_cats is not None or y_cats is not None:
                _apply_category_ticks(ax, x_cats=x_cats, y_cats=y_cats)

    # Apply smart default axis labels.
    eff_xlabel = xlabel
    eff_ylabel = ylabel
    if eff_xlabel is None:
        if x is not None:
            eff_xlabel = str(x)
        elif canon_kind == "hist":
            eff_xlabel = "Density" if plot_kwargs.get("density") else "Count"
        elif canon_kind == "kde":
            eff_xlabel = "Density"
        elif canon_kind == "ecdf":
            eff_xlabel = "Proportion"
        elif canon_kind in ("box", "violin", "strip") and has_hue:
            eff_xlabel = str(grid.hue_var)

    if eff_ylabel is None:
        if y is not None:
            eff_ylabel = str(y)
        elif canon_kind == "hist":
            eff_ylabel = "Density" if plot_kwargs.get("density") else "Count"
        elif canon_kind == "kde":
            eff_ylabel = "Density"
        elif canon_kind == "ecdf":
            eff_ylabel = "Proportion"
        elif canon_kind in ("box", "violin", "strip") and has_hue:
            eff_ylabel = str(grid.hue_var)

    # When share=False, keep axis labels on every panel; otherwise clear inner redundant labels.
    clear_inner = not (share is False and sharex is None and sharey is None)
    grid.set_axis_labels(x_var=eff_xlabel, y_var=eff_ylabel, clear_inner=clear_inner)

    # Single shared figure-level legend for hue.
    if legend and has_hue:
        grid.add_legend(title=legend_title, loc=legend_loc)

    return grid
