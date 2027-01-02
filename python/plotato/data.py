"""Data-aware extraction helpers for NumPy, pandas, polars, pyarrow, duckdb, narwhals, xarray, and dicts."""

from __future__ import annotations

from ._data_categories import (
    compute_dodged_offsets as compute_dodged_offsets,
)
from ._data_categories import (
    encode_categories_with_order as encode_categories_with_order,
)
from ._data_categories import (
    extract_1d_values as extract_1d_values,
)
from ._data_categories import (
    extract_grouped_hue as extract_grouped_hue,
)
from ._data_categories import (
    extract_xy as extract_xy,
)
from ._data_categories import (
    finite_runs as finite_runs,
)
from ._data_categories import (
    is_missing_scalar as is_missing_scalar,
)
from ._data_categories import (
    split_negpos_runs as split_negpos_runs,
)
from ._data_categories import (
    unwrap_container as unwrap_container,
)
from ._data_categories import (
    unwrap_data as unwrap_data,
)
from ._data_categories import (
    unwrap_raw as unwrap_raw,
)
from ._data_detect import (
    _cftime_array_to_day_offsets as _cftime_array_to_day_offsets,
    unwrap_coord_scalar as unwrap_coord_scalar,
)
from ._data_detect import (
    _datetime_array_to_unix_seconds as _datetime_array_to_unix_seconds,
)
from ._data_detect import (
    _first_non_null_object as _first_non_null_object,
)
from ._data_detect import (
    _get_column as _get_column,
)
from ._data_detect import (
    _is_cftime_scalar as _is_cftime_scalar,
)
from ._data_detect import (
    _is_duckdb_relation as _is_duckdb_relation,
)
from ._data_detect import (
    _is_narwhals_object as _is_narwhals_object,
)
from ._data_detect import (
    _is_pandas_dataframe as _is_pandas_dataframe,
)
from ._data_detect import (
    _is_pint_quantity as _is_pint_quantity,
)
from ._data_detect import (
    _is_polars_dataframe as _is_polars_dataframe,
)
from ._data_detect import (
    _is_polars_series as _is_polars_series,
)
from ._data_detect import (
    _is_polars_temporal_dtype as _is_polars_temporal_dtype,
)
from ._data_detect import (
    _is_pyarrow_table as _is_pyarrow_table,
)
from ._data_detect import (
    _is_stdlib_datetime_scalar as _is_stdlib_datetime_scalar,
)
from ._data_detect import (
    _is_xarray_dataarray as _is_xarray_dataarray,
)
from ._data_detect import (
    _is_xarray_dataset as _is_xarray_dataset,
)
from ._data_detect import (
    _to_numpy_1d as _to_numpy_1d,
)
from ._data_detect import (
    coerce_coord_scalar as coerce_coord_scalar,
)
from ._data_detect import (
    datetime_scalar_to_unix_seconds as datetime_scalar_to_unix_seconds,
)
from ._data_detect import (
    is_categorical_array as is_categorical_array,
)
from ._data_detect import (
    is_cftime_array as is_cftime_array,
)
from ._data_detect import (
    is_datetime_array as is_datetime_array,
)
from ._data_detect import (
    is_datetime_scalar as is_datetime_scalar,
)
from ._data_detect import (
    to_numeric_or_categorical as to_numeric_or_categorical,
)
from ._data_raw import (
    coerce_1d as coerce_1d,
)
from ._data_raw import (
    is_sequence_of_sequences as is_sequence_of_sequences,
)
from ._data_raw import (
    raw_to_numpy_array as raw_to_numpy_array,
)
