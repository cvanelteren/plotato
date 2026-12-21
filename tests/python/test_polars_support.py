"""Comprehensive Python Polars duck-typing tests (zero-dep mocks + real Polars when installed)."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pytest

import plotato as plt
from plotato.data import (
    _get_column,
    _is_polars_dataframe,
    _is_polars_series,
    _to_numpy_1d,
    extract_grouped_hue,
    extract_xy,
    is_datetime_array,
    to_numeric_or_categorical,
)


# ----------------------------------------------------------------------
# Realistic Polars & Narwhals Duck-Typing Mocks (zero external deps)
# ----------------------------------------------------------------------


class _MockPolarsDtype:
    __module__ = "polars.datatypes.classes"

    def __init__(self, name: str) -> None:
        self._name = name

    def __str__(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return self._name


class _MockPolarsDate(_MockPolarsDtype):
    __module__ = "polars.datatypes.classes"

    def __init__(self) -> None:
        super().__init__("Date")


class _MockPolarsDatetime(_MockPolarsDtype):
    __module__ = "polars.datatypes.classes"

    def __init__(self, time_unit: str = "us", time_zone: str | None = None) -> None:
        self.time_unit = time_unit
        self.time_zone = time_zone
        tz_part = f", time_zone='{time_zone}'" if time_zone else ""
        super().__init__(f"Datetime(time_unit='{time_unit}'{tz_part})")


class _MockPolarsSeries:
    """Realistic duck-typed stand-in for `polars.Series`."""

    __module__ = "polars.series.series"

    def __init__(
        self,
        name: str,
        values: list[Any] | np.ndarray,
        *,
        dtype: Any = None,
        require_zero_copy_false: bool = False,
        numpy_raises_use_list: bool = False,
    ) -> None:
        self.name = name
        self._values = list(values) if not isinstance(values, np.ndarray) else values
        self.dtype = dtype if dtype is not None else _MockPolarsDtype("Float64")
        self._require_zero_copy_false = require_zero_copy_false
        self._numpy_raises_use_list = numpy_raises_use_list

    def __len__(self) -> int:
        return len(self._values)

    def to_list(self) -> list[Any]:
        if isinstance(self._values, np.ndarray):
            return self._values.tolist()
        return list(self._values)

    def to_numpy(
        self, *, zero_copy_only: bool = True, allow_copy: bool = True
    ) -> np.ndarray:
        if self._numpy_raises_use_list:
            raise RuntimeError("cannot convert directly to numpy")
        if self._require_zero_copy_false and zero_copy_only:
            raise RuntimeError(
                "zero_copy_only=True failed for chunked/null Polars Series"
            )
        if isinstance(self._values, np.ndarray):
            return self._values
        if isinstance(self.dtype, _MockPolarsDate):
            if all(v is None for v in self._values):
                return np.array([None] * len(self._values), dtype=object)
            return np.array(
                [
                    np.datetime64("NaT", "D") if v is None else np.datetime64(v, "D")
                    for v in self._values
                ],
                dtype="datetime64[D]",
            )
        if isinstance(self.dtype, _MockPolarsDatetime):
            if self.dtype.time_zone is not None:
                # Simulate tz-aware Polars Datetime returning object array of tz-aware datetimes
                return np.array(self._values, dtype=object)
            unit = self.dtype.time_unit
            if all(v is None for v in self._values):
                return np.array([None] * len(self._values), dtype=object)
            return np.array(
                [
                    np.datetime64("NaT", unit) if v is None else np.datetime64(v, unit)
                    for v in self._values
                ],
                dtype=f"datetime64[{unit}]",
            )
        if any(v is None for v in self._values) and all(
            v is None or isinstance(v, (int, float)) for v in self._values
        ):
            return np.array(
                [np.nan if v is None else float(v) for v in self._values],
                dtype=np.float64,
            )
        return np.asarray(self._values)


class _MockPolarsDataFrame:
    """Realistic duck-typed stand-in for `polars.DataFrame`."""

    __module__ = "polars.dataframe.frame"

    def __init__(self, cols: dict[str, _MockPolarsSeries | list[Any]]) -> None:
        self._cols: dict[str, _MockPolarsSeries] = {}
        for k, v in cols.items():
            if isinstance(v, _MockPolarsSeries):
                self._cols[k] = v
            else:
                self._cols[k] = _MockPolarsSeries(k, v)

    @property
    def columns(self) -> list[str]:
        return list(self._cols.keys())

    def get_column(self, name: str) -> _MockPolarsSeries:
        if name not in self._cols:
            raise KeyError(f"ColumnNotFoundError: {name}")
        return self._cols[name]

    def __getitem__(self, name: str) -> _MockPolarsSeries:
        return self.get_column(name)


class _MockNarwhalsWrapper:
    """Realistic duck-typed stand-in for `narwhals.DataFrame` / `narwhals.Series`."""

    __module__ = "narwhals.dataframe"

    def __init__(self, native: Any) -> None:
        self._native = native

    def to_native(self) -> Any:
        return self._native


# ----------------------------------------------------------------------
# 1. Low-Level Data Extraction & Type Detection (Mock Polars + Narwhals)
# ----------------------------------------------------------------------


def test_mock_polars_detection_and_column_extraction():
    s_x = _MockPolarsSeries("x", [1.0, 2.0, 3.0])
    s_y = _MockPolarsSeries("y", [10, None, 30], dtype=_MockPolarsDtype("Int64"))
    df = _MockPolarsDataFrame({"x": s_x, "y": s_y})

    assert _is_polars_dataframe(df) is True
    assert _is_polars_series(s_x) is True
    assert _is_polars_series(df) is False

    assert _get_column(df, "x") is s_x
    with pytest.raises(KeyError):
        _get_column(df, "nonexistent")

    x_arr, y_arr = extract_xy(data=df, x="x", y="y")
    np.testing.assert_allclose(x_arr, [1.0, 2.0, 3.0])
    assert y_arr[0] == pytest.approx(10.0)
    assert math.isnan(y_arr[1])
    assert y_arr[2] == pytest.approx(30.0)


def test_mock_polars_series_fallbacks_zero_copy_and_to_list():
    s_zc = _MockPolarsSeries("zc", [2.0, 4.0, 6.0], require_zero_copy_false=True)
    np.testing.assert_allclose(_to_numpy_1d(s_zc), [2.0, 4.0, 6.0])

    s_list = _MockPolarsSeries("lst", [1.5, 2.5, 3.5], numpy_raises_use_list=True)
    np.testing.assert_allclose(_to_numpy_1d(s_list), [1.5, 2.5, 3.5])


def test_mock_polars_date_and_datetime_conversion():
    expected_2020 = 1577836800.0  # 2020-01-01T00:00:00Z

    # pl.Date with null
    s_date = _MockPolarsSeries(
        "d",
        [dt.date(2020, 1, 1), None, dt.date(2020, 1, 2)],
        dtype=_MockPolarsDate(),
    )
    assert is_datetime_array(s_date) is True
    arr_d, cats_d, is_dt_d = to_numeric_or_categorical(s_date)
    assert cats_d is None
    assert is_dt_d is True
    assert arr_d[0] == pytest.approx(expected_2020)
    assert math.isnan(arr_d[1])
    assert arr_d[2] == pytest.approx(expected_2020 + 86400.0)

    # pl.Datetime(us), pl.Datetime(ms), pl.Datetime(ns)
    for unit in ("ms", "us", "ns"):
        s_dt = _MockPolarsSeries(
            f"ts_{unit}",
            [dt.datetime(2020, 1, 1, 0, 0, 0), dt.datetime(2020, 1, 1, 1, 0, 0)],
            dtype=_MockPolarsDatetime(unit),
        )
        assert is_datetime_array(s_dt) is True
        vals, cats, is_dt = to_numeric_or_categorical(s_dt)
        assert cats is None
        assert is_dt is True
        assert vals[0] == pytest.approx(expected_2020)
        assert vals[1] == pytest.approx(expected_2020 + 3600.0)

    # Timezone-aware pl.Datetime (object array with tzinfo + None)
    tz_plus2 = dt.timezone(dt.timedelta(hours=2))
    s_tz = _MockPolarsSeries(
        "ts_tz",
        [
            dt.datetime(2020, 1, 1, 2, 0, 0, tzinfo=tz_plus2),
            None,
            dt.datetime(2020, 1, 1, 3, 0, 0, tzinfo=tz_plus2),
        ],
        dtype=_MockPolarsDatetime("us", time_zone="Etc/GMT-2"),
    )
    assert is_datetime_array(s_tz) is True
    vals_tz, _, is_dt_tz = to_numeric_or_categorical(s_tz)
    assert is_dt_tz is True
    assert vals_tz[0] == pytest.approx(expected_2020)
    assert math.isnan(vals_tz[1])
    assert vals_tz[2] == pytest.approx(expected_2020 + 3600.0)

    # All-null Polars Datetime series still recognized as datetime via dtype
    s_all_null = _MockPolarsSeries(
        "empty_dt", [None, None], dtype=_MockPolarsDatetime("us")
    )
    assert is_datetime_array(s_all_null) is True
    vals_null, _, is_dt_null = to_numeric_or_categorical(s_all_null)
    assert is_dt_null is True
    assert np.all(np.isnan(vals_null))


# ----------------------------------------------------------------------
# 2. End-to-End Plotting API with Mock Polars DataFrames & Series
# ----------------------------------------------------------------------


def test_polars_plot_scatter_bar_hist_and_violinplot_with_mocks():
    # Line & Scatter via data=df + pl.Datetime x-axis
    df_ts = _MockPolarsDataFrame(
        {
            "time": _MockPolarsSeries(
                "time",
                [
                    dt.datetime(2024, 1, 1),
                    dt.datetime(2024, 1, 2),
                    dt.datetime(2024, 1, 3),
                    dt.datetime(2024, 1, 4),
                ],
                dtype=_MockPolarsDatetime("us"),
            ),
            "signal": _MockPolarsSeries("signal", [1.2, 2.5, 1.9, 3.4]),
            "size": _MockPolarsSeries("size", [25.0, 50.0, 35.0, 60.0]),
            "group": _MockPolarsSeries(
                "group", ["A", "A", "B", "B"], dtype=_MockPolarsDtype("String")
            ),
        }
    )

    fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(12, 6), share=False)

    # 1. ax.plot with data=pl_df + Datetime column
    axs[0].plot(x="time", y="signal", data=df_ts, label="Sensor")
    axs[0].format(title="Polars Datetime Line", xformatter="%Y-%m-%d")
    assert axs[0]._is_datetime_x is True

    # 2. ax.plot directly with pl.Series (including nulls)
    s_x = _MockPolarsSeries("x", [0.0, 1.0, 2.0, 3.0])
    s_y = _MockPolarsSeries(
        "y", [1.0, None, 2.5, 4.0], dtype=_MockPolarsDtype("Float64")
    )
    axs[1].plot(s_x, s_y, label="Direct Series")
    axs[1].scatter(s_x, s_y, label="Direct Scatter")
    axs[1].format(title="Polars Direct Series")

    # 3. ax.scatter with data=pl_df + hue + size column + 1-arg scatter(Series)
    axs[2].scatter(x="time", y="signal", s="size", hue="group", data=df_ts)
    axs[2].format(title="Polars Grouped Scatter")

    # 4. ax.bar with categorical String x column
    df_bar = _MockPolarsDataFrame(
        {
            "region": _MockPolarsSeries(
                "region",
                ["North", "South", "East", "West"],
                dtype=_MockPolarsDtype("String"),
            ),
            "revenue": _MockPolarsSeries("revenue", [45.0, 62.0, 38.0, 51.0]),
        }
    )
    axs[3].bar(x="region", height="revenue", data=df_bar, label="FY24")
    axs[3].format(title="Polars Categorical Bar")

    # 5. ax.violinplot(x=..., y=..., hue=..., data=pl_df)
    rng = np.random.default_rng(42)
    cats = ["Ctrl"] * 24 + ["Treat"] * 24
    hues = (["Batch 1"] * 12 + ["Batch 2"] * 12) * 2
    vals = np.concatenate(
        [
            rng.normal(0.0, 0.8, 12),
            rng.normal(0.5, 0.8, 12),
            rng.normal(1.2, 0.9, 12),
            rng.normal(1.8, 0.9, 12),
        ]
    ).tolist()
    df_violin = _MockPolarsDataFrame(
        {
            "condition": _MockPolarsSeries(
                "condition", cats, dtype=_MockPolarsDtype("String")
            ),
            "response": _MockPolarsSeries("response", vals),
            "batch": _MockPolarsSeries("batch", hues, dtype=_MockPolarsDtype("String")),
        }
    )
    axs[4].violinplot(x="condition", y="response", hue="batch", data=df_violin)
    axs[4].format(title="Polars Grouped Violin")

    # 6. ax.hist with data=pl_df + direct Series + list of Series
    df_hist = _MockPolarsDataFrame(
        {
            "samples": _MockPolarsSeries("samples", rng.normal(0, 1, 60).tolist()),
            "split": _MockPolarsSeries(
                "split", ["Train"] * 30 + ["Val"] * 30, dtype=_MockPolarsDtype("String")
            ),
        }
    )
    axs[5].hist(x="samples", hue="split", data=df_hist, bins=10, alpha=0.6)
    axs[5].format(title="Polars Grouped Hist")

    svg = fig.to_svg()
    assert svg.startswith("<svg ")
    assert "Polars Datetime Line" in svg
    assert "2024-01" in svg
    assert "North" in svg
    assert "West" in svg
    assert "Ctrl" in svg
    assert "Treat" in svg

    # Also verify 1-arg scatter(Series) and multi-series hist([s1, s2])
    fig2, (ax_s1, ax_h2) = plt.subplots(ncols=2, share=False)
    ax_s1.scatter(_MockPolarsSeries("v", [2.0, 5.0, 3.0, 7.0]))
    ax_h2.hist(
        [
            _MockPolarsSeries("a", rng.normal(0, 1, 30).tolist()),
            _MockPolarsSeries("b", rng.normal(1, 1, 30).tolist()),
        ],
        bins=8,
        label=["A", "B"],
    )
    assert len(fig2.to_svg()) > 200


# ----------------------------------------------------------------------
# 3. Narwhals-Wrapped Polars DataFrames & Series
# ----------------------------------------------------------------------


def test_narwhals_wrapped_polars_objects():
    pl_dates = _MockPolarsSeries(
        "date",
        [dt.date(2023, 6, 1), dt.date(2023, 6, 2), dt.date(2023, 6, 3)],
        dtype=_MockPolarsDate(),
    )
    pl_vals = _MockPolarsSeries("val", [3.0, 5.5, 4.2])
    pl_cats = _MockPolarsSeries(
        "cat", ["Alpha", "Beta", "Gamma"], dtype=_MockPolarsDtype("String")
    )
    pl_df = _MockPolarsDataFrame({"date": pl_dates, "val": pl_vals, "cat": pl_cats})

    nw_df = _MockNarwhalsWrapper(pl_df)
    nw_dates = _MockNarwhalsWrapper(pl_dates)
    nw_vals = _MockNarwhalsWrapper(pl_vals)

    # Low-level Narwhals unwrapping
    assert is_datetime_array(nw_dates) is True
    nums_dt, cats_dt, is_dt = to_numeric_or_categorical(nw_dates)
    assert cats_dt is None
    assert is_dt is True
    assert nums_dt.size == 3

    gx, gy = extract_xy(data=nw_df, x="date", y="val")
    assert gx is not None and gy is not None
    np.testing.assert_allclose(gy, [3.0, 5.5, 4.2])

    groups = extract_grouped_hue(data=nw_df, x="cat", y="val", hue="cat")
    assert [g[0] for g in groups] == ["Alpha", "Beta", "Gamma"]

    # End-to-end plotting with Narwhals-wrapped Polars objects
    fig, axs = plt.subplots(ncols=3, figsize=(11, 3.5), share=False)
    axs[0].plot(nw_dates, nw_vals, label="NW Direct")
    axs[0].format(xformatter="%Y-%m-%d")
    assert axs[0]._is_datetime_x is True

    axs[1].bar(x="cat", height="val", data=nw_df)
    axs[2].hist(nw_vals, bins=4)

    svg = fig.to_svg()
    assert svg.startswith("<svg ")
    assert "2023-06" in svg
    assert "Alpha" in svg
    assert "Gamma" in svg


# ----------------------------------------------------------------------
# 4. Real Polars Integration Tests (executed whenever `polars` is installed)
# ----------------------------------------------------------------------


def test_real_polars_end_to_end():
    pl = pytest.importorskip("polars")

    df = pl.DataFrame(
        {
            "date": [
                dt.date(2024, 3, 1),
                dt.date(2024, 3, 2),
                dt.date(2024, 3, 3),
                dt.date(2024, 3, 4),
            ],
            "ts": [
                dt.datetime(2024, 3, 1, 0, 0),
                dt.datetime(2024, 3, 1, 6, 0),
                dt.datetime(2024, 3, 1, 12, 0),
                dt.datetime(2024, 3, 1, 18, 0),
            ],
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [10.0, None, 25.0, 30.0],
            "cat": ["A", "B", "A", "B"],
            "hue": ["G1", "G1", "G2", "G2"],
        }
    )

    assert _is_polars_dataframe(df) is True
    assert _is_polars_series(df["ts"]) is True
    assert is_datetime_array(df["date"]) is True
    assert is_datetime_array(df["ts"]) is True

    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(9, 6), share=False)
    axs[0].plot(x="date", y="y", data=df, label="Date Line")
    axs[0].format(xformatter="%Y-%m-%d")
    assert axs[0]._is_datetime_x is True

    axs[1].scatter(df["ts"], df["x"], label="Datetime Scatter")
    assert axs[1]._is_datetime_x is True

    axs[2].bar(x="cat", height="x", data=df)
    axs[3].hist(df["x"], bins=4)

    svg = fig.to_svg()
    assert svg.startswith("<svg ")
    assert "2024-03" in svg

    # Grouped violinplot with real Polars DataFrame
    rng = np.random.default_rng(7)
    df_v = pl.DataFrame(
        {
            "cat": ["X"] * 20 + ["Y"] * 20,
            "val": rng.normal(0, 1, 40).tolist(),
            "grp": (["H1"] * 10 + ["H2"] * 10) * 2,
        }
    )
    fig_v, ax_v = plt.subplots()
    ax_v.violinplot(x="cat", y="val", hue="grp", data=df_v)
    svg_v = fig_v.to_svg()
    assert "X" in svg_v and "Y" in svg_v
