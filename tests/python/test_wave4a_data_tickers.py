"""Wave 4A tests: datetime scalars, PyArrow/DuckDB/Narwhals data, pandas backend, datetime tickers, norms, and nested GridSpec."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

import plotato as plt
from plotato.axes import Axes
from plotato.data import (
    _get_column,
    _to_numpy_1d,
    coerce_coord_scalar,
    datetime_scalar_to_unix_seconds,
    extract_xy,
    is_datetime_scalar,
)
from plotato.figure import AxesGrid
from plotato.gridspec import GridSpec
from plotato.norms import LogNorm, TwoSlopeNorm
from plotato.tickers import (
    AutoLocator,
    ConciseDateFormatter,
    DateFormatter,
    DateLocator,
    Formatter,
    LogFormatter,
)


# ----------------------------------------------------------------------
# 1. Scalar DateTime Coercion
# ----------------------------------------------------------------------


class _FakeCFTime:
    calendar = "noleap"
    year = 2000
    month = 1
    day = 1

    def strftime(self, fmt: str) -> str:
        return "2000-01-01"


def test_is_datetime_scalar():
    assert is_datetime_scalar(dt.datetime(2020, 1, 1, 12, 0, 0)) is True
    assert is_datetime_scalar(dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)) is True
    assert is_datetime_scalar(dt.date(2020, 1, 1)) is True
    assert is_datetime_scalar(np.datetime64("2020-01-01")) is True
    assert is_datetime_scalar(np.datetime64("NaT")) is True

    assert is_datetime_scalar(True) is False
    assert is_datetime_scalar(False) is False
    assert is_datetime_scalar(0) is False
    assert is_datetime_scalar(3.14) is False
    assert is_datetime_scalar("2020-01-01") is False
    assert is_datetime_scalar(None) is False
    assert is_datetime_scalar(_FakeCFTime()) is False


def test_datetime_scalar_to_unix_seconds_and_coerce():
    expected_2020 = 1577836800.0  # 2020-01-01T00:00:00Z

    assert datetime_scalar_to_unix_seconds(
        dt.datetime(2020, 1, 1, 0, 0, 0)
    ) == pytest.approx(expected_2020)
    assert datetime_scalar_to_unix_seconds(
        dt.datetime(2020, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
    ) == pytest.approx(expected_2020)
    # 02:00 at UTC+2 == 00:00 UTC
    tz_plus2 = dt.timezone(dt.timedelta(hours=2))
    assert datetime_scalar_to_unix_seconds(
        dt.datetime(2020, 1, 1, 2, 0, 0, tzinfo=tz_plus2)
    ) == pytest.approx(expected_2020)
    assert datetime_scalar_to_unix_seconds(dt.date(2020, 1, 1)) == pytest.approx(
        expected_2020
    )
    assert datetime_scalar_to_unix_seconds(
        np.datetime64("2020-01-01")
    ) == pytest.approx(expected_2020)
    assert datetime_scalar_to_unix_seconds(
        np.datetime64("2020-01-01T00:00:00", "ns")
    ) == pytest.approx(expected_2020)
    assert math.isnan(datetime_scalar_to_unix_seconds(np.datetime64("NaT")))

    assert coerce_coord_scalar(dt.date(2020, 1, 1)) == pytest.approx(expected_2020)
    assert coerce_coord_scalar(42) == 42.0
    assert coerce_coord_scalar(3.5) == 3.5


def test_datetime_scalar_pandas_timestamp():
    pd = pytest.importorskip("pandas")
    expected_2020 = 1577836800.0

    ts_naive = pd.Timestamp("2020-01-01 00:00:00")
    ts_utc = pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
    ts_tz = pd.Timestamp("2020-01-01 02:00:00", tz="Etc/GMT-2")

    assert is_datetime_scalar(ts_naive) is True
    assert is_datetime_scalar(ts_utc) is True
    assert is_datetime_scalar(pd.NaT) is True

    assert datetime_scalar_to_unix_seconds(ts_naive) == pytest.approx(expected_2020)
    assert datetime_scalar_to_unix_seconds(ts_utc) == pytest.approx(expected_2020)
    assert datetime_scalar_to_unix_seconds(ts_tz) == pytest.approx(expected_2020)
    assert math.isnan(datetime_scalar_to_unix_seconds(pd.NaT))
    assert coerce_coord_scalar(ts_utc) == pytest.approx(expected_2020)


# ----------------------------------------------------------------------
# 2. Duck-Typed PyArrow / Narwhals / DuckDB Support
# ----------------------------------------------------------------------


class _MockArrowArray:
    def __init__(
        self, values: list[float | str], require_zero_copy_false: bool = True
    ) -> None:
        self._values = values
        self._require = require_zero_copy_false

    def to_numpy(self, zero_copy_only: bool = True) -> np.ndarray:
        if self._require and zero_copy_only:
            raise TypeError("zero-copy conversion failed")
        return np.asarray(self._values)


class _MockArrowTable:
    def __init__(self, cols: dict[str, list[float | str]]) -> None:
        self._cols = {k: _MockArrowArray(v) for k, v in cols.items()}

    @property
    def column_names(self) -> list[str]:
        return list(self._cols.keys())

    def column(self, key: str) -> _MockArrowArray:
        return self._cols[key]


class _MockNarwhalsNativeFrame:
    def __init__(self, native: object) -> None:
        self._native = native

    def to_native(self) -> object:
        return self._native


class _MockNarwhalsDirectFrame:
    def __init__(self, cols: dict[str, list[float]]) -> None:
        self._cols = cols

    @property
    def columns(self) -> list[str]:
        return list(self._cols.keys())

    def __getitem__(self, key: str) -> _MockArrowArray:
        return _MockArrowArray(self._cols[key], require_zero_copy_false=False)


class _MockDuckDBRelation:
    def __init__(self, cols: dict[str, list[float]]) -> None:
        self._cols = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}

    @property
    def columns(self) -> list[str]:
        return list(self._cols.keys())

    def fetchnumpy(self) -> dict[str, np.ndarray]:
        return dict(self._cols)


def test_duck_typed_pyarrow_narwhals_duckdb():
    # PyArrow Table & Array (with zero_copy_only=False fallback)
    pa_tbl = _MockArrowTable({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    np.testing.assert_allclose(_get_column(pa_tbl, "x"), [1.0, 2.0, 3.0])
    x_pa, y_pa = extract_xy(data=pa_tbl, x="x", y="y")
    np.testing.assert_allclose(x_pa, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(y_pa, [4.0, 5.0, 6.0])

    pa_arr = _MockArrowArray(["a", "b", "c"], require_zero_copy_false=True)
    assert _to_numpy_1d(pa_arr).tolist() == ["a", "b", "c"]

    # Narwhals via to_native() wrapping a PyArrow table
    nw_wrapped = _MockNarwhalsNativeFrame(pa_tbl)
    x_nw, y_nw = extract_xy(data=nw_wrapped, x="x", y="y")
    np.testing.assert_allclose(x_nw, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(y_nw, [4.0, 5.0, 6.0])

    # Narwhals Series via to_native()
    nw_series = _MockNarwhalsNativeFrame(_MockArrowArray([10.0, 20.0]))
    np.testing.assert_allclose(_to_numpy_1d(nw_series), [10.0, 20.0])

    # Narwhals direct columns + __getitem__
    nw_direct = _MockNarwhalsDirectFrame({"t": [0.0, 1.0], "v": [2.0, 4.0]})
    x_nd, y_nd = extract_xy(data=nw_direct, x="t", y="v")
    np.testing.assert_allclose(x_nd, [0.0, 1.0])
    np.testing.assert_allclose(y_nd, [2.0, 4.0])

    # DuckDB relation via fetchnumpy()
    ddb = _MockDuckDBRelation({"a": [1.0, 2.0, 3.0], "b": [9.0, 8.0, 7.0]})
    x_db, y_db = extract_xy(data=ddb, x="a", y="b")
    np.testing.assert_allclose(x_db, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(y_db, [9.0, 8.0, 7.0])
    with pytest.raises(KeyError):
        _get_column(ddb, "missing")


# ----------------------------------------------------------------------
# 3. Pandas Plotting Backend
# ----------------------------------------------------------------------


def test_pandas_backend_all_kinds():
    pd = pytest.importorskip("pandas")
    from plotato import pandas_backend

    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "a": [1.0, 2.5, 3.0, 4.5, 5.0],
            "b": [2.0, 1.5, 3.5, 2.5, 4.0],
            "grp": ["x", "x", "y", "y", "y"],
        },
        index=["r1", "r2", "r3", "r4", "r5"],
    )
    series = pd.Series(
        [3.0, 1.0, 4.0, 1.5, 5.9], index=["a", "b", "c", "d", "e"], name="vals"
    )

    # Line (DataFrame + Series + common formatting kwargs)
    ax_line = pandas_backend.plot(
        df,
        kind="line",
        title="Line Demo",
        xlabel="Row",
        ylabel="Value",
        xlim=(0, 4),
        ylim=(0, 6),
        legend=True,
        grid=True,
        color=["#1f77b4", "#ff7f0e"],
        alpha=0.9,
        figsize=(5, 3),
    )
    assert isinstance(ax_line, Axes)
    assert len(ax_line.figure.to_svg()) > 100

    ax_s = pandas_backend.plot(series, kind="line", logy=True)
    assert isinstance(ax_s, Axes)

    # Bar & Barh (dodged and stacked)
    ax_bar = pandas_backend.plot(df, kind="bar", stacked=False)
    assert isinstance(ax_bar, Axes)
    ax_bar_st = pandas_backend.plot(df, kind="bar", stacked=True)
    assert isinstance(ax_bar_st, Axes)
    ax_barh = pandas_backend.plot(df, kind="barh", stacked=True)
    assert isinstance(ax_barh, Axes)

    # Hist
    df_dist = pd.DataFrame({"x": rng.normal(0, 1, 60), "y": rng.normal(1, 1.2, 60)})
    ax_hist = pandas_backend.plot(df_dist, kind="hist", bins=12, alpha=0.6)
    assert isinstance(ax_hist, Axes)
    ax_h_s = pandas_backend.hist_series(df_dist["x"], bins=10)
    assert isinstance(ax_h_s, Axes)
    axs_h_f = pandas_backend.hist_frame(df_dist, bins=10)
    assert isinstance(axs_h_f, AxesGrid)
    assert len(axs_h_f) == 2

    # Box & boxplot helpers
    ax_box = pandas_backend.plot(df_dist, kind="box")
    assert isinstance(ax_box, Axes)
    ax_bf = pandas_backend.boxplot_frame(df_dist, column=["x", "y"])
    assert isinstance(ax_bf, Axes)
    axs_bg = pandas_backend.boxplot_frame_groupby(df.groupby("grp"), column=["a", "b"])
    assert isinstance(axs_bg, AxesGrid)
    assert len(axs_bg) == 2

    # KDE & Density
    ax_kde = pandas_backend.plot(df_dist, kind="kde")
    assert isinstance(ax_kde, Axes)
    ax_dens = pandas_backend.plot(df_dist["x"], kind="density")
    assert isinstance(ax_dens, Axes)

    # Area (default stacked=True and explicit stacked=False)
    ax_area = pandas_backend.plot(df, kind="area", alpha=0.5)
    assert isinstance(ax_area, Axes)
    ax_area_un = pandas_backend.plot(df, kind="area", stacked=False)
    assert isinstance(ax_area_un, Axes)

    # Pie
    ax_pie = pandas_backend.plot(series, kind="pie")
    assert isinstance(ax_pie, Axes)
    ax_pie_col = pandas_backend.plot(df, kind="pie", y="a")
    assert isinstance(ax_pie_col, Axes)
    with pytest.raises(ValueError, match="pie requires"):
        pandas_backend.plot(df, kind="pie")

    # Scatter & Hexbin
    ax_sc = pandas_backend.plot(df_dist, kind="scatter", x="x", y="y", alpha=0.7)
    assert isinstance(ax_sc, Axes)
    ax_hb = pandas_backend.plot(df_dist, kind="hexbin", x="x", y="y", gridsize=10)
    assert isinstance(ax_hb, Axes)
    with pytest.raises(ValueError, match="DataFrames"):
        pandas_backend.plot(series, kind="scatter", x="a", y="b")

    # Subplots=True -> AxesGrid
    axs_sub = pandas_backend.plot(
        df,
        kind="line",
        subplots=True,
        sharex=True,
        sharey=False,
        title=["Panel A", "Panel B"],
    )
    assert isinstance(axs_sub, AxesGrid)
    assert len(axs_sub) == 2
    assert len(axs_sub[0].figure.to_svg()) > 100

    # End-to-end via pandas `.plot(backend="plotato.pandas_backend")`
    ax_pd = df.plot(kind="line", backend="plotato.pandas_backend", title="Via Pandas")
    assert isinstance(ax_pd, Axes)

    # Invalid kind
    with pytest.raises(ValueError, match="not a valid plot kind"):
        pandas_backend.plot(df, kind="not_a_kind")


# ----------------------------------------------------------------------
# 4. DateTime Tickers & Tickers Parity
# ----------------------------------------------------------------------


def test_date_formatter_and_concise_date_formatter():
    ts_jan1 = 1577836800.0  # 2020-01-01 00:00:00 UTC
    ts_feb1 = 1580515200.0  # 2020-02-01 00:00:00 UTC
    ts_mar1 = 1583020800.0  # 2020-03-01 00:00:00 UTC

    fmt = DateFormatter("%Y-%m-%d")
    assert fmt(ts_jan1) == "2020-01-01"
    assert fmt(float("nan")) == ""
    assert fmt(float("inf")) == ""
    assert fmt(1e30) == ""
    assert fmt.to_plotato_spec() == {
        "kind": "datetime",
        "format": "%Y-%m-%d",
        "tz_offset_secs": 0,
    }

    # Timezone offset (+2 hours -> 02:00)
    fmt_tz = DateFormatter("%Y-%m-%d %H:%M", tz_offset_secs=7200)
    assert fmt_tz(ts_jan1) == "2020-01-01 02:00"
    assert fmt_tz.to_plotato_spec() == {
        "kind": "datetime",
        "format": "%Y-%m-%d %H:%M",
        "tz_offset_secs": 7200,
    }

    # Adaptive format when fmt=None
    fmt_auto = DateFormatter()
    assert fmt_auto(ts_jan1) == "2020-01-01"
    assert fmt_auto(ts_jan1 + 3660.0) == "2020-01-01 01:01"
    assert fmt_auto.format_ticks([ts_jan1, ts_feb1, ts_mar1]) == [
        "2020-01",
        "2020-02",
        "2020-03",
    ]
    assert fmt_auto.to_plotato_spec() == {
        "kind": "datetime",
        "format": None,
        "tz_offset_secs": 0,
    }

    # ConciseDateFormatter
    cfmt = ConciseDateFormatter(tz_offset_secs=3600)
    assert cfmt.to_plotato_spec() == {
        "kind": "datetime",
        "format": None,
        "tz_offset_secs": 3600,
    }
    cfmt_utc = ConciseDateFormatter()
    assert cfmt_utc(ts_jan1) == "2020"
    assert cfmt_utc(ts_feb1) == "Feb"
    assert cfmt_utc(float("nan")) == ""
    labels = cfmt_utc.format_ticks([ts_jan1, ts_feb1, ts_mar1])
    assert labels == ["Jan 2020", "Feb", "Mar"]


def test_date_locator_and_formatter_factory():
    loc_auto = DateLocator()
    assert loc_auto.to_plotato_spec() == {
        "kind": "datetime",
        "interval": None,
        "count": None,
    }
    loc_day = DateLocator("day", count=2)
    assert loc_day.to_plotato_spec() == {
        "kind": "datetime",
        "interval": "day",
        "count": 2,
    }

    t0 = 1577836800.0  # 2020-01-01 UTC
    t1 = t0 + 10.0 * 86400.0  # 2020-01-11 UTC
    ticks = loc_day.tick_values(t0, t1)
    assert len(ticks) == 6
    assert ticks[0] == pytest.approx(t0)
    assert ticks[1] - ticks[0] == pytest.approx(2.0 * 86400.0)

    # Formatter(spec) detects strftime format strings -> DateFormatter
    f_ym = Formatter("%Y-%m")
    assert isinstance(f_ym, DateFormatter)
    assert f_ym(t0) == "2020-01"
    assert f_ym.to_plotato_spec() == {
        "kind": "datetime",
        "format": "%Y-%m",
        "tz_offset_secs": 0,
    }

    f_hms = Formatter("%H:%M:%S")
    assert isinstance(f_hms, DateFormatter)
    assert f_hms(t0 + 3661.0) == "01:01:01"

    # Regular printf/brace numeric templates still work
    f_num = Formatter("%.2f")
    assert not isinstance(f_num, DateFormatter)
    assert f_num(3.14159) == "3.14"

    f_brace = Formatter("{:.1f}m")
    assert f_brace(2.5) == "2.5m"


def test_auto_locator_and_log_formatter_parity():
    assert AutoLocator().to_plotato_spec() == {"kind": "auto"}
    assert AutoLocator(nbins=4).to_plotato_spec() == {"kind": "maxn", "nbins": 4}

    # Default LogFormatter keeps fast Rust sci spec
    lf_default = LogFormatter()
    assert lf_default.to_plotato_spec() == {"kind": "sci", "precision": 1}
    assert lf_default(100.0) == "10²"

    # Base 2 + labelOnlyBase
    lf_base2 = LogFormatter(base=2, labelOnlyBase=True)
    assert lf_base2.to_plotato_spec() is None
    assert lf_base2(1.0) == "1"
    assert lf_base2(2.0) == "2¹"
    assert lf_base2(8.0) == "2³"
    assert lf_base2(3.0) == ""
    assert lf_base2(5.0) == ""

    # tickrange
    lf_range = LogFormatter(tickrange=(1.0, 100.0))
    assert lf_range.to_plotato_spec() is None
    assert lf_range(0.1) == ""
    assert lf_range(10.0) == "10¹"
    assert lf_range(1000.0) == ""

    # linthresh
    lf_sym = LogFormatter(linthresh=1.0, labelOnlyBase=True)
    assert lf_sym.to_plotato_spec() is None
    assert lf_sym(0.0) == "0"
    assert lf_sym(0.5) == "0.5"
    assert lf_sym(10.0) == "10¹"
    assert lf_sym(20.0) == ""

    # minor_thresholds
    lf_minor_none = LogFormatter(minor_thresholds=(0.0, 0.0))
    assert lf_minor_none.to_plotato_spec() is None
    assert lf_minor_none(10.0) == "10¹"
    assert lf_minor_none(20.0) == ""

    lf_minor_ctx = LogFormatter(minor_thresholds=(2.0, 0.5))
    assert lf_minor_ctx.to_plotato_spec() is None
    # 1 decade span (0.5 < 1.0 <= 2.0): labels 1, 2, 5, 10; hides 3
    ticks_1dec = lf_minor_ctx.format_ticks([1.0, 2.0, 3.0, 5.0, 10.0])
    assert ticks_1dec == ["1", "2", "", "5", "10¹"]


def test_lazy_top_level_exports():
    assert plt.DateFormatter is DateFormatter
    assert plt.ConciseDateFormatter is ConciseDateFormatter
    assert plt.DateLocator is DateLocator
    assert hasattr(plt.pandas_backend, "plot")


# ----------------------------------------------------------------------
# 5. Norms Parity
# ----------------------------------------------------------------------


def test_norms_to_plotato_spec_and_rust_compat():
    assert LogNorm().to_plotato_spec() == "log"
    assert LogNorm(vmin=1, vmax=100).to_plotato_spec() == {
        "kind": "log",
        "vmin": 1.0,
        "vmax": 100.0,
        "clip": False,
    }
    assert LogNorm(clip=True).to_plotato_spec() == {
        "kind": "log",
        "vmin": None,
        "vmax": None,
        "clip": True,
    }

    assert TwoSlopeNorm(vcenter=0).to_plotato_spec() == {
        "kind": "twoslope",
        "vcenter": 0.0,
    }
    assert TwoSlopeNorm(vcenter=0, vmin=-2, vmax=5).to_plotato_spec() == {
        "kind": "twoslope",
        "vcenter": 0.0,
        "vmin": -2.0,
        "vmax": 5.0,
    }

    # Verify Rust parse_color_norm_inner accepts both dict specs end-to-end
    fig, axs = plt.subplots(ncols=2)
    z_pos = np.array([[1.0, 10.0], [50.0, 100.0]])
    z_div = np.array([[-2.0, -0.5], [1.0, 5.0]])
    axs[0].imshow(z_pos, norm=LogNorm(vmin=1, vmax=100))
    axs[1].imshow(z_div, norm=TwoSlopeNorm(vcenter=0, vmin=-2, vmax=5))
    assert len(fig.to_svg()) > 100


# ----------------------------------------------------------------------
# 6. Nested GridSpec.subgridspec Fraction Resolution
# ----------------------------------------------------------------------


def test_nested_gridspec_resolve_nested_fraction():
    # Equal 2x2 root grid
    gs_eq = GridSpec(2, 2)
    assert gs_eq[0, 0].resolve_nested_fraction() == pytest.approx((0.0, 0.5, 0.5, 0.5))
    assert gs_eq[1, 0].resolve_nested_fraction() == pytest.approx((0.0, 0.0, 0.5, 0.5))
    assert gs_eq[0, 1].resolve_nested_fraction() == pytest.approx((0.5, 0.5, 0.5, 0.5))
    assert gs_eq[1, 1].resolve_nested_fraction() == pytest.approx((0.5, 0.0, 0.5, 0.5))
    assert gs_eq[:, 0].resolve_nested_fraction() == pytest.approx((0.0, 0.0, 0.5, 1.0))

    # Non-uniform ratios + 2-level nesting
    gs = GridSpec(2, 2, width_ratios=[1, 3], height_ratios=[1, 3])
    parent = gs[1, 1]
    assert parent.resolve_nested_fraction() == pytest.approx((0.25, 0.0, 0.75, 0.75))

    sub = parent.subgridspec(2, 1, height_ratios=[2, 1])
    assert sub[0, 0].resolve_nested_fraction() == pytest.approx(
        (0.25, 0.25, 0.75, 0.50)
    )
    assert sub[1, 0].resolve_nested_fraction() == pytest.approx((0.25, 0.0, 0.75, 0.25))

    # 3-level nesting
    sub2 = sub[0, 0].subgridspec(1, 3, width_ratios=[1, 2, 3])
    assert sub2[0, 0].resolve_nested_fraction() == pytest.approx(
        (0.25, 0.25, 0.125, 0.50)
    )
    assert sub2[0, 1].resolve_nested_fraction() == pytest.approx(
        (0.375, 0.25, 0.25, 0.50)
    )
    assert sub2[0, 2].resolve_nested_fraction() == pytest.approx(
        (0.625, 0.25, 0.375, 0.50)
    )

    # GridSpec.subgridspec propagates _parent_subplotspec when already nested
    sub_clone = sub.subgridspec(1, 2)
    assert sub_clone[0, 0].resolve_nested_fraction() == pytest.approx(
        (0.25, 0.0, 0.375, 0.75)
    )
    assert sub_clone[0, 1].resolve_nested_fraction() == pytest.approx(
        (0.625, 0.0, 0.375, 0.75)
    )
