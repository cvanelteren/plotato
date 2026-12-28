"""Internal shared helpers for ``plotato.bio`` plotting modules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ..axes import Axes
from ..colors import to_hex
from ..data import (
    _get_column,
    _is_duckdb_relation,
    _is_pandas_dataframe,
    _is_polars_dataframe,
    _is_pyarrow_table,
)
from ..figure import Figure, subplots
from ..sci_proj._common import (
    FigureResultMixin,
    MappingResultMixin,
    TupleResultMixin,
    coerce_1d_float64,
    coerce_palette_color,
    is_missing_scalar,
    is_pandas_series,
    normalize_color_str,
    unwrap_axes,
    unwrap_container,
)

__all__ = [
    "FigureResultMixin",
    "MappingResultMixin",
    "TupleResultMixin",
    "apply_axes_post",
    "coerce_1d_float64",
    "coerce_color_list",
    "coerce_palette_color",
    "column_to_list",
    "create_figure_axes",
    "dataframe_to_records",
    "extract_col",
    "is_axes",
    "is_dark_axes",
    "is_missing",
    "is_numeric_scalar",
    "is_pandas_series",
    "is_tabular",
    "normalize_color_str",
    "opt_float",
    "opt_int",
    "opt_str",
    "pandas_non_range_index_labels",
    "pick_col",
    "pick_first_present",
    "table_columns",
    "to_bool_list",
    "to_float_1d",
    "to_str_list",
    "to_str_opt_list",
    "unwrap_axes",
    "unwrap_container",
    "validate_finite_scalar",
]


def is_missing(val: object) -> bool:
    """Return True for None, NaN/Inf floats, masked scalars, or pandas NA/NaT."""
    return is_missing_scalar(val, nonfinite_is_missing=True)


def is_numeric_scalar(val: object) -> bool:
    """Return True for int/float/NumPy numeric scalars (excluding booleans)."""
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
        val, (bool, np.bool_)
    )


def opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def opt_int(val: Any) -> int | None:
    return int(val) if val is not None else None


def opt_str(val: object) -> str | None:
    return str(val) if val is not None else None


def validate_finite_scalar(val: float | None, name: str) -> float | None:
    """Convert an optional numeric bound to float and ensure it is finite."""
    if val is None:
        return None
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def is_axes(obj: object) -> bool:
    return isinstance(obj, Axes) or (
        obj is not None
        and hasattr(obj, "_handle")
        and hasattr(obj, "_id")
        and hasattr(obj, "panel")
        and hasattr(obj, "format")
    )


def is_dark_axes(ax: object) -> bool:
    fig = getattr(ax, "_figure", None)
    theme = getattr(fig, "_theme", None)
    return isinstance(theme, str) and "dark" in theme.lower()


def create_figure_axes(
    *,
    figsize: tuple[object, object] | None = None,
    refwidth: float | str | None = None,
    refaspect: float | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: str | None = None,
    journal: str | None = None,
) -> tuple[Figure, Axes]:
    """Create a single-axes Plotato figure forwarding only non-None kwargs."""
    fig_kw: dict[str, Any] = {
        k: v
        for k, v in (
            ("figsize", figsize),
            ("refwidth", refwidth),
            ("refaspect", refaspect),
            ("dpi", dpi),
            ("theme", theme),
            ("backend", backend),
            ("journal", journal),
        )
        if v is not None
    }
    return subplots(**fig_kw)


def is_tabular(obj: object, *, include_duckdb: bool = False) -> bool:
    """Return True if ``obj`` is a Pandas, Polars, PyArrow (or DuckDB) table."""
    if obj is None or isinstance(obj, (str, bytes)):
        return False
    obj = unwrap_container(obj, unwrap_pint=False)
    return (
        _is_pandas_dataframe(obj)
        or _is_polars_dataframe(obj)
        or _is_pyarrow_table(obj)
        or (include_duckdb and _is_duckdb_relation(obj))
    )


def table_columns(obj: Any) -> list[str]:
    obj = unwrap_container(obj, unwrap_pint=False)
    if _is_pyarrow_table(obj):
        return [str(c) for c in obj.column_names]
    if hasattr(obj, "columns"):
        return [str(c) for c in obj.columns]
    return []


def pick_col(
    columns: Sequence[str],
    candidates: Sequence[str],
    *,
    case_insensitive: bool = True,
) -> str | None:
    """Find the first matching candidate column name in ``columns``."""
    if not case_insensitive:
        col_set = set(columns)
        return next((c for c in candidates if c in col_set), None)
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        match = lower_map.get(cand.lower())
        if match is not None:
            return match
    return None


def pick_first_present(row: Mapping[str, object], keys: Sequence[str]) -> Any:
    """Return the value for the first present non-None key in ``row``."""
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def extract_col(data: Any, key_or_values: Any) -> object:
    """Resolve ``key_or_values`` from ``data`` when ``data`` is provided and key is str."""
    if data is None or not isinstance(key_or_values, str):
        return key_or_values
    src = unwrap_container(data, unwrap_pint=False)
    if _is_pandas_dataframe(src) and key_or_values not in src.columns:
        if getattr(src.index, "name", None) == key_or_values:
            return src.index
        raise KeyError(f"Column {key_or_values!r} not found in pandas DataFrame")
    return _get_column(src, key_or_values)


def column_to_list(col: Any) -> list[object]:
    """Convert a Series, Arrow column, ndarray, or iterable to a Python list."""
    col = unwrap_container(col, unwrap_pint=False)
    if isinstance(col, np.ndarray):
        return col.ravel().tolist()
    to_list_fn = getattr(col, "to_list", None)
    if callable(to_list_fn):
        return list(cast(Any, to_list_fn()))
    to_pylist_fn = getattr(col, "to_pylist", None)
    if callable(to_pylist_fn):
        return list(cast(Any, to_pylist_fn()))
    if hasattr(col, "tolist") and callable(col.tolist):
        vals = col.tolist()
        return (
            list(vals)
            if isinstance(vals, Iterable) and not isinstance(vals, str)
            else [vals]
        )
    if isinstance(col, Iterable) and not isinstance(col, (str, bytes, Mapping)):
        return list(col)
    raise TypeError(f"Expected a 1D sequence or column, got {type(col).__name__}")


def dataframe_to_records(obj: Any) -> list[dict[str, Any]] | None:
    """Convert a Pandas, Polars, PyArrow, or Narwhals table to row dicts if applicable."""
    obj = unwrap_container(obj, unwrap_pint=False)
    if _is_polars_dataframe(obj):
        to_dicts_fn = getattr(obj, "to_dicts", None)
        if callable(to_dicts_fn):
            return list(cast(Any, to_dicts_fn()))
        cols = list(obj.columns)
        if not cols:
            return []
        col_lists = [obj.get_column(c).to_list() for c in cols]
        return [dict(zip(cols, row)) for row in zip(*col_lists)]
    if _is_pandas_dataframe(obj):
        return list(obj.to_dict(orient="records"))
    if _is_pyarrow_table(obj) and hasattr(obj, "to_pylist"):
        return list(obj.to_pylist())
    return None


def pandas_non_range_index_labels(df_or_series: object) -> list[str] | None:
    """Return stringified Pandas index labels when the index carries meaningful labels."""
    idx = getattr(df_or_series, "index", None)
    if idx is None:
        return None
    if type(idx).__name__ == "RangeIndex" and getattr(idx, "name", None) is None:
        return None
    return [str(v) for v in idx.tolist()]


def to_float_1d(
    values: Any,
    *,
    data: Any = None,
    name: str = "values",
    allow_none_empty: bool = False,
    blank_str_as_nan: bool = False,
    missing_str_set: frozenset[str] | None = None,
    unparseable_as_nan: bool = False,
) -> NDArray[np.float64]:
    """Coerce a 1D array-like, Series, or column key to contiguous float64."""
    return coerce_1d_float64(
        values,
        data=data,
        name=name,
        allow_scalar=True,
        allow_none_empty=allow_none_empty,
        ravel_nd=True,
        blank_str_as_nan=blank_str_as_nan,
        missing_str_set=missing_str_set,
        unparseable_as_nan=unparseable_as_nan,
        nonfinite_is_missing=True,
    )


def to_str_list(
    values: object,
    *,
    data: object = None,
    prefix: str | None = None,
) -> list[str]:
    """Coerce a column/sequence to strings, optionally filling blanks with ``prefix + index``."""
    raw = extract_col(data, values)
    items = column_to_list(raw)
    out: list[str] = []
    for idx, item in enumerate(items):
        if is_missing(item):
            out.append(f"{prefix}{idx + 1}" if prefix is not None else "")
        elif isinstance(item, bytes):
            s = item.decode("utf-8", errors="replace")
            if prefix is not None:
                s = s.strip() or f"{prefix}{idx + 1}"
            out.append(s)
        else:
            s = str(item)
            if prefix is not None:
                s = s.strip() or f"{prefix}{idx + 1}"
            out.append(s)
    return out


def to_str_opt_list(values: object, *, data: object = None) -> list[str | None]:
    """Coerce a column/sequence into ``list[str | None]``."""
    items = column_to_list(extract_col(data, values))
    return [None if is_missing(item) else (str(item).strip() or None) for item in items]


def to_bool_list(values: object, *, data: object = None) -> list[bool]:
    """Coerce a boolean-like column/sequence into ``list[bool]``."""
    items = column_to_list(extract_col(data, values))
    out: list[bool] = []
    for item in items:
        if is_missing(item):
            out.append(False)
        elif isinstance(item, str):
            out.append(item.strip().lower() in ("1", "true", "t", "yes", "y"))
        else:
            out.append(bool(item))
    return out


def coerce_color_list(colors: Any) -> list[str] | None:
    """Normalize a single color, sequence of colors, or (N, 3|4) RGB array to hex strings."""
    if colors is None:
        return None
    if isinstance(colors, str):
        return [colors]
    if (
        isinstance(colors, np.ndarray)
        and colors.ndim == 2
        and colors.shape[1] in (3, 4)
    ):
        return [to_hex(tuple(float(v) for v in row), keep_alpha=True) for row in colors]
    out: list[str] = []
    for item in colors:
        c = normalize_color_str(item)
        if c is not None:
            out.append(c)
    return out


def apply_axes_post(
    ax: Any,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    legend: Any = None,
    legend_kw: Mapping[str, object] | None = None,
) -> None:
    """Apply optional axis labels, limits, title, and legend to ``ax``."""
    fmt_kw = {
        k: v
        for k, v in (
            ("title", title),
            ("xlabel", xlabel),
            ("ylabel", ylabel),
            ("xlim", xlim),
            ("ylim", ylim),
        )
        if v is not None
    }
    if fmt_kw:
        if hasattr(ax, "format"):
            ax.format(**fmt_kw)
        else:
            if xlabel is not None and hasattr(ax, "set_xlabel"):
                ax.set_xlabel(xlabel)
            if ylabel is not None and hasattr(ax, "set_ylabel"):
                ax.set_ylabel(ylabel)
            if title is not None and hasattr(ax, "set_title"):
                ax.set_title(title)
    if legend is not None and legend is not False:
        if hasattr(ax, "_maybe_add_guides") and legend_kw is not None:
            ax._maybe_add_guides(None, legend=legend, legend_kw=dict(legend_kw))
        elif hasattr(ax, "legend"):
            kw = dict(legend_kw) if legend_kw is not None else {}
            if isinstance(legend, str):
                kw.setdefault("loc", legend)
            ax.legend(**kw)
