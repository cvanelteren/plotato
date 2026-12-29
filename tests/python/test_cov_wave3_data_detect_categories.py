"""Wave 3 behavioral tests for _data_detect, _data_categories, and _grammar_data."""

from __future__ import annotations

import datetime as dt
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from plotato._data_categories import (
    encode_categories_with_order,
    extract_grouped_hue,
    extract_xy,
    is_missing_scalar,
    unwrap_container,
)
from plotato._data_detect import (
    _cftime_array_to_day_offsets,
    _datetime_array_to_unix_seconds,
    _first_non_null_object,
    _get_column,
    _is_cftime_scalar,
    _to_numpy_1d,
    coerce_coord_scalar,
    datetime_scalar_to_unix_seconds,
    is_cftime_array,
    is_datetime_array,
    is_datetime_scalar,
    to_numeric_or_categorical,
)
from plotato._grammar_data import (
    _build_axis_scale,
    _normalize_col_array,
    _prepare_native_data,
)


@pytest.fixture(autouse=True)
def _restore_current_figure():
    """Preserve plotato.figure._CURRENT_FIGURE identity across every test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_data_detect_duck_containers_temporal_and_cftime() -> None:
    """_data_detect handles duck-typed Polars/PyArrow/DuckDB/Narwhals/Pint containers and temporal scalars."""

    # Duck-typed Polars Series + DataFrame (no polars import required)
    class _FakePolarsSeries:
        __module__ = "polars.series"

        def __init__(self, vals: list, dtype: object) -> None:
            self._vals = vals
            self.dtype = dtype

        def to_numpy(self, zero_copy_only: bool = True):
            return np.asarray(self._vals)

    class _FakePolarsDF:
        __module__ = "polars.dataframe"
        columns = ["x", "y"]

        def __init__(self, cols: dict) -> None:
            self._cols = cols

        def get_column(self, k: str):
            return self._cols[k]

    pl_s = _FakePolarsSeries([dt.date(2025, 1, 1), dt.date(2025, 1, 2)], "Date")
    assert is_datetime_array(pl_s) is True
    nums, cats, is_dt = to_numeric_or_categorical(pl_s)
    assert is_dt is True and cats is None and nums[1] > nums[0]

    pl_df = _FakePolarsDF({"x": [1, 2], "y": [3, 4]})
    assert _get_column(pl_df, "x") == [1, 2]

    # _to_numpy_1d fallback paths: non-ndarray to_numpy, .values with Pint-like magnitude, error re-raise
    class _NonNdToNumpy:
        def to_numpy(self):
            return [10.0, 20.0]

    np.testing.assert_allclose(_to_numpy_1d(_NonNdToNumpy()), [10.0, 20.0])

    class _ValuesPintHolder:
        values = SimpleNamespace(
            magnitude=np.array([[1.0, 2.0], [3.0, 4.0]]), units="m"
        )

    np.testing.assert_allclose(_to_numpy_1d(_ValuesPintHolder()), [1.0, 2.0, 3.0, 4.0])

    class _BadToNumpy:
        def to_numpy(self, zero_copy_only: bool = True):
            raise RuntimeError("broken")

    with pytest.raises(RuntimeError, match="broken"):
        _to_numpy_1d(_BadToNumpy())

    # PyArrow-like table with custom column objects (TypeError fallback + raw return)
    class _ColNoKw:
        def to_numpy(self):
            return np.array([7, 8])

    class _FakeArrowTable:
        column_names = ["a", "b"]

        def column(self, name: str):
            return _ColNoKw() if name == "a" else [9, 10]

    np.testing.assert_allclose(_get_column(_FakeArrowTable(), "a"), [7, 8])
    assert _get_column(_FakeArrowTable(), "b") == [9, 10]

    # Object exposing .columns and .arrow() without __getitem__
    class _ArrowBridge:
        columns = ["a"]

        def arrow(self):
            return pa.table({"a": [5.0, 6.0]})

    np.testing.assert_allclose(_get_column(_ArrowBridge(), "a"), [5.0, 6.0])

    # Datetime scalars: pandas Timestamp/NaT, custom to_pydatetime, cftime masked, NaN/NaT skipping
    ts = pd.Timestamp("2025-06-01T12:00:00Z")
    assert is_datetime_scalar(ts) is True
    assert is_datetime_scalar(pd.NaT) is True
    assert math.isnan(datetime_scalar_to_unix_seconds(pd.NaT))
    assert coerce_coord_scalar(ts) > 1.7e9
    assert _is_cftime_scalar(np.ma.masked) is False

    class _CustomPyDt:
        def __init__(self, target):
            self._t = target

        def to_pydatetime(self):
            return self._t

    assert datetime_scalar_to_unix_seconds(_CustomPyDt(dt.datetime(2025, 1, 1))) > 1.7e9
    assert math.isnan(datetime_scalar_to_unix_seconds(_CustomPyDt(None)))

    # _first_non_null_object skips None, NaN, NaT
    obj_arr = np.array(
        [None, float("nan"), np.datetime64("NaT"), dt.date(2025, 3, 1)], dtype=object
    )
    assert _first_non_null_object(obj_arr) == dt.date(2025, 3, 1)

    # is_cftime_array & is_datetime_array edge cases (None/str/mapping, CFTimeIndex, duck values, sequences)
    assert is_cftime_array(None) is False
    assert is_cftime_array("2025-01-01") is False
    assert is_datetime_array({"a": 1}) is False

    class CFTimeIndex:
        pass

    assert is_cftime_array(CFTimeIndex()) is True
    assert is_datetime_array(CFTimeIndex()) is False

    class _BadToNumpyWithList:
        def to_numpy(self, zero_copy_only: bool = True):
            raise ValueError("nope")

        def to_list(self):
            return [dt.date(2025, 1, 1), dt.date(2025, 1, 2)]

    assert is_datetime_array(_BadToNumpyWithList()) is True
    assert is_cftime_array(_BadToNumpyWithList()) is False

    class _FailingArray:
        def __array__(self, *_a, **_kw):
            raise RuntimeError("no values")

    class _FailingValues:
        values = _FailingArray()

    assert is_cftime_array(_FailingValues()) is False
    assert is_datetime_array(_FailingValues()) is False
    assert is_cftime_array([float("nan"), None]) is False
    assert is_datetime_array([float("nan"), None]) is False
    assert is_cftime_array(123) is False
    assert is_datetime_array(123) is False

    # _datetime_array_to_unix_seconds with object array containing datetime64[D] and float fallback
    mixed_dt = np.array(
        [np.datetime64("2025-01-01", "D"), 42.0, np.datetime64("NaT")], dtype=object
    )
    sec_out = _datetime_array_to_unix_seconds(mixed_dt)
    assert sec_out[0] > 1.7e9 and sec_out[1] == 42.0 and math.isnan(sec_out[2])

    # _cftime_array_to_day_offsets with all-None array + real cftime array via to_numeric_or_categorical
    all_none = np.array([None, None], dtype=object)
    assert np.all(np.isnan(_cftime_array_to_day_offsets(all_none)))

    import cftime

    cf_arr = np.array(
        [cftime.DatetimeNoLeap(2025, 1, 1), cftime.DatetimeNoLeap(2025, 1, 4)],
        dtype=object,
    )
    cf_days, cf_cats, cf_is_dt = to_numeric_or_categorical(cf_arr)
    assert cf_cats is None and cf_is_dt is False
    np.testing.assert_allclose(cf_days, [0.0, 3.0])

    # bool/float16 array triggers final float64 cast path in to_numeric_or_categorical
    f16_out, _, _ = to_numeric_or_categorical(np.array([1.5, 2.5], dtype=np.float16))
    assert f16_out.dtype == np.float64


def test_data_categories_and_grammar_data_normalizers() -> None:
    """_data_categories and _grammar_data handle hue splitting, missing scalars, masked/datetime arrays, and scales."""
    df = pd.DataFrame(
        {"y": [10.0, 20.0, 30.0], "g": ["a", "b", "c"]}, index=[100, 200, 300]
    )
    x_ex, y_ex = extract_xy(df, None, "y")
    np.testing.assert_allclose(x_ex, [100, 200, 300])
    np.testing.assert_allclose(y_ex, [10.0, 20.0, 30.0])

    # encode_categories_with_order with unseen category appended + extract_grouped_hue
    _pos, cats = encode_categories_with_order(np.array(["a", "b", "c"]), ["b"])
    assert cats == ["b", "a", "c"]
    groups = extract_grouped_hue(
        x=[1.0, 2.0, 3.0],
        y=[4.0, 5.0, 6.0],
        hue=["a", "b", "c"],
        include_indices=True,
    )
    assert [lbl for lbl, _ in groups] == ["a", "b", "c"]
    assert groups[1][1]["indices"].tolist() == [1]

    with pytest.raises(ValueError, match="length"):
        extract_grouped_hue(x=[1.0, 2.0], y=[1.0, 2.0, 3.0], hue=["a", "b", "c"])
    with pytest.raises(ValueError, match="length"):
        extract_grouped_hue(x=[1.0, 2.0, 3.0], y=[1.0, 2.0], hue=["a", "b", "c"])

    # unwrap_container self-returning to_native + pint magnitude + is_missing_scalar
    class _SelfNative:
        def to_native(self):
            return self

    sn = _SelfNative()
    assert unwrap_container(sn) is sn
    q_duck = SimpleNamespace(magnitude=np.array([2.0, 3.0]), units="kg")
    np.testing.assert_allclose(unwrap_container(q_duck, unwrap_pint=True), [2.0, 3.0])
    assert is_missing_scalar(pd.NA) is True
    assert is_missing_scalar(pd.NaT) is True
    assert is_missing_scalar(np.datetime64("NaT")) is True

    # _grammar_data: None, pyarrow table, duck polars/duckdb, bad type, masked & datetime & object arrays
    assert _prepare_native_data(None) is None
    tbl = pa.table({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    prep_pa = _prepare_native_data(tbl)
    assert prep_pa is tbl or (isinstance(prep_pa, dict) and "x" in prep_pa)

    class _DuckRelOnlyNumpy:
        def fetchnumpy(self):
            return {"x": np.array([1.0, 2.0])}

    prep_duck = _prepare_native_data(_DuckRelOnlyNumpy())
    assert isinstance(prep_duck, dict) and "x" in prep_duck

    class _FakePolarsNoArrow:
        __module__ = "polars.dataframe"
        columns = ["a"]

        def get_column(self, k: str):
            return SimpleNamespace(to_numpy=lambda: np.array([1.0, 2.0]))

    prep_pl = _prepare_native_data(_FakePolarsNoArrow())
    assert isinstance(prep_pl, dict) and "a" in prep_pl

    with pytest.raises(TypeError, match="Unsupported"):
        _prepare_native_data(12345)

    # _normalize_col_array: masked float, masked int, unmasked, datetime64 with NaT, object with None/NaT/NaN
    m_flt = np.ma.array([1.0, 2.0, 3.0], mask=[False, True, False])
    norm_flt = _normalize_col_array(m_flt)
    assert math.isnan(norm_flt[1])
    m_int = np.ma.array([1, 2], mask=[False, True])
    assert _normalize_col_array(m_int) == [1, None]
    m_clean = np.ma.array([4.0, 5.0], mask=[False, False])
    np.testing.assert_allclose(_normalize_col_array(m_clean), [4.0, 5.0])
    dt_arr = np.array(["2025-01-01", "NaT"], dtype="datetime64[D]")
    norm_dt = _normalize_col_array(dt_arr)
    assert norm_dt[0] > 1.7e9 and math.isnan(norm_dt[1])
    obj_vals = np.array(["ok", None, pd.NaT, float("nan")], dtype=object)
    assert _normalize_col_array(obj_vals) == ["ok", None, None, None]

    # _build_axis_scale variants + invalid
    s_kw = {"base": 10.0, "linthresh": 1.0, "linscale": 1.0, "linear_width": 2.0}
    assert _build_axis_scale("linear", **s_kw) == {"kind": "linear"}
    assert _build_axis_scale("sqrt", **s_kw) == {"kind": "sqrt"}
    assert _build_axis_scale("asinh", **s_kw) == {"kind": "asinh", "linear_width": 2.0}
    with pytest.raises(ValueError):
        _build_axis_scale("not_a_scale", **s_kw)


def test_data_detect_xarray_dataset_and_hue_splitting() -> None:
    """xarray Dataset/DataArray branches in _data_detect, _data_categories, and _grammar_data."""
    xr = pytest.importorskip("xarray")

    ds = xr.Dataset(
        {"temp": ("t", [280.0, 285.0, 290.0])},
        coords={"t": [0.0, 1.0, 2.0]},
    )
    np.testing.assert_allclose(_get_column(ds, "temp"), [280.0, 285.0, 290.0])
    np.testing.assert_allclose(_get_column(ds, "t"), [0.0, 1.0, 2.0])
    with pytest.raises(KeyError, match="missing_var"):
        _get_column(ds, "missing_var")

    prep_xr = _prepare_native_data(ds)
    assert isinstance(prep_xr, dict) and "temp" in prep_xr and "t" in prep_xr

    da1d = xr.DataArray([5.0, 6.0, 7.0], dims=["x"], coords={"x": [10.0, 20.0, 30.0]})
    x1, y1 = extract_xy(da1d, None, None)
    np.testing.assert_allclose(x1, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(y1, [5.0, 6.0, 7.0])

    # 2D DataArray extract_grouped_hue without explicit hue coord values
    da2d = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=["run", "step"],
        coords={"step": [0.0, 1.0, 2.0]},
    )
    res_groups = extract_grouped_hue(data=da2d, hue="run", include_indices=True)
    assert len(res_groups) == 2 and res_groups[0][1]["y"].tolist() == [0.0, 1.0, 2.0]
