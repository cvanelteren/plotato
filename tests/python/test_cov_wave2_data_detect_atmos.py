"""Wave 2 behavioral coverage tests for data detection, temporal/cftime helpers, and geo_atmos."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato._data_detect import (
    _cftime_array_to_day_offsets,
    _datetime_array_to_unix_seconds,
    _get_column,
    _is_cftime_scalar,
    _is_polars_temporal_dtype,
    _to_numpy_1d,
    coerce_coord_scalar,
    datetime_scalar_to_unix_seconds,
    is_categorical_array,
    is_cftime_array,
    is_datetime_array,
    is_datetime_scalar,
    to_numeric_or_categorical,
)
from plotato._geo_atmos import _convert_time_coord, hovmoller, pressure_section


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_data_detect_containers_datetimes_cftime_and_categories() -> None:
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    cftime = pytest.importorskip("cftime")

    # _is_polars_temporal_dtype with fake dtype classes
    class Date:
        pass

    class Datetime:
        pass

    assert _is_polars_temporal_dtype(Date) is True
    assert _is_polars_temporal_dtype(Datetime()) is True
    assert _is_polars_temporal_dtype("Datetime(time_unit='us')") is True
    assert _is_polars_temporal_dtype(None) is False

    # Narwhals-like wrapper, Pint-like wrapper, PyArrow Table, pandas DataFrame
    class _FakeNarwhals:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def to_native(self) -> object:
            return self._inner

    class _FakePint:
        magnitude = np.array([1.0, 2.0, 3.0])
        units = "m"

    assert _to_numpy_1d(_FakeNarwhals(_FakePint())).tolist() == [1.0, 2.0, 3.0]

    tbl_pa = pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert _get_column(tbl_pa, "a").tolist() == [1, 2, 3]
    df = pd.DataFrame({"v": [10.0, 20.0]}, index=pd.Index(["r1", "r2"], name="idx"))
    assert list(_get_column(df, "idx")) == ["r1", "r2"]
    with pytest.raises(KeyError, match="pandas DataFrame"):
        _get_column(df, "missing")

    # Datetime scalars & arrays (tz-aware, naive, date, datetime64[ns]/[D], NaT, pandas Timestamp)
    assert is_datetime_scalar(dt.date(2025, 1, 1)) is True
    assert is_datetime_scalar(True) is False
    assert is_datetime_scalar(pd.Timestamp("2025-01-01")) is True
    assert np.isnan(datetime_scalar_to_unix_seconds(pd.NaT))
    assert np.isnan(datetime_scalar_to_unix_seconds(np.datetime64("NaT")))
    assert datetime_scalar_to_unix_seconds(
        dt.datetime(1970, 1, 2, tzinfo=dt.timezone.utc)
    ) == pytest.approx(86400.0)
    assert datetime_scalar_to_unix_seconds(dt.date(1970, 1, 2)) == pytest.approx(
        86400.0
    )
    assert datetime_scalar_to_unix_seconds(
        np.datetime64("1970-01-02T00:00:00", "ns")
    ) == pytest.approx(86400.0)
    assert coerce_coord_scalar(dt.date(1970, 1, 2)) == pytest.approx(86400.0)
    with pytest.raises(TypeError, match="Expected a datetime scalar"):
        datetime_scalar_to_unix_seconds("2025-01-01")

    dt_obj_arr = np.array(
        [
            dt.datetime(1970, 1, 2),
            dt.datetime(1970, 1, 3, tzinfo=dt.timezone.utc),
            dt.date(1970, 1, 4),
            None,
            np.datetime64("1970-01-05", "ns"),
            np.datetime64("NaT"),
        ],
        dtype=object,
    )
    secs = _datetime_array_to_unix_seconds(dt_obj_arr)
    assert secs[0] == pytest.approx(86400.0) and np.isnan(secs[3]) and np.isnan(secs[5])
    assert is_datetime_array(pd.date_range("2025-01-01", periods=3)) is True
    assert is_datetime_array([None, dt.date(2025, 1, 1)]) is True

    # cftime scalar & array detection + day offsets
    cf_vals = [
        cftime.DatetimeNoLeap(2025, 1, 1),
        cftime.DatetimeNoLeap(2025, 1, 6),
        None,
    ]
    assert _is_cftime_scalar(cf_vals[0]) is True
    assert is_cftime_array(cf_vals) is True
    assert is_cftime_array(np.array(cf_vals, dtype=object)) is True
    days_cf = _cftime_array_to_day_offsets(np.array(cf_vals, dtype=object))
    assert (
        days_cf[0] == 0.0 and days_cf[1] == pytest.approx(5.0) and np.isnan(days_cf[2])
    )
    assert is_categorical_array(np.array(["a", "b"], dtype=object)) is True
    pos, cats, is_dt = to_numeric_or_categorical(["B", "A", "B"])
    assert pos.tolist() == [0.0, 1.0, 0.0] and cats == ["B", "A"] and is_dt is False


def test_data_detect_xarray_get_column() -> None:
    xr = pytest.importorskip("xarray")

    ds = xr.Dataset({"temp": (("x",), [1.0, 2.0])}, coords={"x": [0, 1]})
    assert np.asarray(_get_column(ds, "temp")).tolist() == [1.0, 2.0]
    assert np.asarray(_get_column(ds, "x")).tolist() == [0, 1]
    with pytest.raises(KeyError):
        _get_column(ds, "missing")
    da = ds["temp"]
    assert _get_column(da, "x").tolist() == [0, 1]
    assert _get_column(da, "temp").tolist() == [1.0, 2.0]
    with pytest.raises(KeyError, match="xarray DataArray"):
        _get_column(da, "missing")


def test_geo_atmos_time_coord_and_validation_errors() -> None:
    cftime = pytest.importorskip("cftime")

    lat = np.linspace(-60.0, 60.0, 15)
    p_hpa = np.array([1000.0, 700.0, 500.0, 200.0, 50.0])
    LAT, _ = np.meshgrid(lat, p_hpa)
    jet = 30.0 * np.exp(-((LAT / 30.0) ** 2))
    fig, axs = plt.subplots(ncols=2, refwidth=3.0)

    # pressure_section error checks
    with pytest.raises(TypeError, match="expects either"):
        pressure_section(axs[0], lat, None, None)
    with pytest.raises(ValueError, match="strictly positive"):
        pressure_section(axs[0], lat, np.array([-10.0, 500.0]), np.zeros((2, lat.size)))
    with pytest.raises(ValueError, match="kind must be"):
        pressure_section(axs[0], lat, p_hpa, jet, kind="hexbin")
    with pytest.raises(ValueError, match="wind_kind"):
        pressure_section(axs[0], lat, p_hpa, jet, u=jet, w=jet, wind_kind="arrows")
    with pytest.raises(ValueError, match="strictly less"):
        pressure_section(axs[0], lat, p_hpa, jet, p_min=800.0, p_max=500.0)

    # _convert_time_coord for datetime64, cftime, python date, ISO strings, non-ISO strings, empty
    assert (
        _convert_time_coord(
            np.arange("2025-01-01", "2025-01-06", dtype="datetime64[D]")
        )[0].size
        == 5
    )
    assert (
        _convert_time_coord([cftime.DatetimeNoLeap(2025, 1, d) for d in range(1, 6)])[
            0
        ].size
        == 5
    )
    assert _convert_time_coord([dt.date(2025, 1, d) for d in range(1, 6)])[0].size == 5
    assert _convert_time_coord(["2025-01-01", "2025-01-02", "2025-01-03"])[0].size == 3
    assert _convert_time_coord(["T1", "T2", "T3"])[2] == ["T1", "T2", "T3"]
    with pytest.raises(ValueError, match="cannot be empty"):
        _convert_time_coord([])

    lon = np.linspace(0.0, 360.0, 12)
    t_dates = np.arange("2025-01-01", "2025-01-11", dtype="datetime64[D]")
    LON, T = np.meshgrid(lon, np.arange(t_dates.size, dtype=float))
    anom = 20.0 * np.sin(np.deg2rad(LON) - 0.5 * T)
    with pytest.raises(ValueError, match="orientation"):
        hovmoller(axs[1], lon, t_dates, anom, orientation="diagonal")
    with pytest.raises(ValueError, match="kind must be"):
        hovmoller(axs[1], lon, t_dates, anom, kind="scatter")


def test_geo_atmos_pressure_section_and_hovmoller_xarray() -> None:
    xr = pytest.importorskip("xarray")

    lat = np.linspace(-60.0, 60.0, 15)
    p_pa = np.array([100000.0, 70000.0, 50000.0, 20000.0, 5000.0])  # Pa -> auto hPa
    LAT, _ = np.meshgrid(lat, p_pa / 100.0)
    jet = 30.0 * np.exp(-((LAT / 30.0) ** 2))
    theta = 300.0 + 0.1 * LAT

    # pressure_section with DataArray (Pa units), pcolormesh, contours, barbs, altitude axis
    da_p = xr.DataArray(
        jet.T,
        dims=("lat", "plev"),
        coords={
            "lat": ("lat", lat, {"units": "degrees_north", "long_name": "Latitude"}),
            "plev": ("plev", p_pa, {"units": "Pa", "axis": "Z"}),
        },
        name="u_wind",
        attrs={"long_name": "Zonal Wind", "units": "m s-1"},
    )
    fig, axs = plt.subplots(ncols=2, refwidth=3.0)
    m_p = pressure_section(
        axs[0],
        da_p,
        kind="pcolormesh",
        contours=theta.T,
        u=np.ones_like(jet) * 10.0,
        w=np.ones_like(jet) * 0.5,
        wind_kind="barbs",
        wind_stride=(2, 3),
        altitude_axis=True,
    )
    assert m_p is not None

    # hovmoller horizontal orientation with xarray DataArray & diverging auto-detection + contours
    lon = np.linspace(0.0, 360.0, 12)
    t_dates = np.arange("2025-01-01", "2025-01-11", dtype="datetime64[D]")
    LON, T = np.meshgrid(lon, np.arange(t_dates.size, dtype=float))
    anom = 20.0 * np.sin(np.deg2rad(LON) - 0.5 * T)
    da_h = xr.DataArray(
        anom.T,
        dims=("lon", "time"),
        coords={"lon": lon, "time": t_dates},
        name="olr_anom",
        attrs={"long_name": "OLR Anomaly", "units": "W m-2"},
    )
    m_h = hovmoller(
        axs[1],
        da_h,
        orientation="horizontal",
        kind="pcolormesh",
        contours=anom.T,
        title="Hov",
    )
    assert m_h is not None
    assert "Hov" in fig.to_svg()
