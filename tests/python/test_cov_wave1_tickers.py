"""Wave 1 behavioral tests for datetime, calendar, linear, and geographic tickers."""

from __future__ import annotations

import datetime as dt
import math

import cftime
import numpy as np
import pandas as pd
import pytest

from plotato._tickers_date_fmt import (
    CFDatetimeFormatter,
    ConciseDateFormatter,
    DateFormatter,
    _is_strftime_format,
)
from plotato._tickers_date_locator import CFDatetimeLocator, DateLocator, Locator
from plotato._tickers_datetime_ticks import (
    _recommend_datetime_rotation,
    _unwrap_raw_datetime_array,
    compute_datetime_axis_ticks,
)
from plotato._tickers_linear import (
    AutoLocator,
    BaseLocator,
    DiscreteLocator,
    LinearLocator,
    MaxNLocator,
    MultipleLocator,
    _normalize_bounds,
)
from plotato._tickers_log_geo import (
    DegreeLocator,
    IndexLocator,
    LatitudeLocator,
    LogLocator,
    LongitudeLocator,
    NullLocator,
    _make_calendar_dt,
    _parse_cf_units,
)


class TestComputeDatetimeAxisTicks:
    def test_unwrap_rotation_and_empty_inputs(self) -> None:
        assert (
            _unwrap_raw_datetime_array(pd.date_range("2025-01-01", periods=3)).size == 3
        )
        assert _unwrap_raw_datetime_array(pd.Series([1, 2])).size == 2
        assert _unwrap_raw_datetime_array([1, 2]).size == 2

        assert _recommend_datetime_rotation(["2025"]) == 0.0
        assert _recommend_datetime_rotation(["2025", "2026"]) == 0.0
        assert (
            _recommend_datetime_rotation(["2025-01", "2025-02", "2025-03", "2025-04"])
            == 30.0
        )
        assert (
            _recommend_datetime_rotation(
                ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01"]
            )
            == 45.0
        )
        assert _recommend_datetime_rotation(["2025-01-01", "2025-01-02"]) == 0.0

        assert compute_datetime_axis_ticks(None, np.array([0.0])) == ([], [], 0.0)
        assert compute_datetime_axis_ticks([], np.array([])) == ([], [], 0.0)
        assert compute_datetime_axis_ticks(
            np.array([1.0, 2.0]), np.array([1.0, 2.0])
        ) == ([], [], 0.0)
        assert compute_datetime_axis_ticks(
            np.array([None, float("nan"), np.datetime64("NaT")], dtype=object),
            np.array([0.0, 1.0, 2.0]),
        ) == ([], [], 0.0)
        assert compute_datetime_axis_ticks(
            np.array(["not_a_date"], dtype=object), np.array([0.0])
        ) == ([], [], 0.0)

    def test_all_span_regimes_datetime64_python_datetime_and_cftime(self) -> None:
        # 1. Multi-year span (numpy datetime64) -> Jan 1 year ticks
        yrs = np.array(["2020-01-01", "2025-06-01"], dtype="datetime64[D]")
        pos, lbls, rot = compute_datetime_axis_ticks(yrs, np.array([0.0, 1978.0]))
        assert len(pos) >= 3 and all(len(l) == 4 and l.isdigit() for l in lbls)
        assert rot == 0.0

        # 2. Multi-month span (pandas DatetimeIndex) -> YYYY-MM ticks
        months = pd.date_range("2025-01-01", "2025-10-15", freq="15D")
        pos_m, lbls_m, _ = compute_datetime_axis_ticks(
            months, np.linspace(0.0, 100.0, len(months))
        )
        assert len(pos_m) >= 2 and all("-" in l for l in lbls_m)

        # 3. Multi-day span (object array with date, tz-aware datetime, datetime64, NaT, None)
        mixed = np.array(
            [
                dt.date(2025, 3, 1),
                None,
                dt.datetime(2025, 3, 5, 12, 0, tzinfo=dt.timezone.utc),
                np.datetime64("NaT"),
                np.datetime64("2025-03-10T00:00"),
                "ignored",
            ],
            dtype=object,
        )
        pos_d, lbls_d, _ = compute_datetime_axis_ticks(
            mixed, np.array([0.0, 1.0, 4.5, 5.0, 9.0, 10.0])
        )
        assert len(pos_d) >= 2 and all(l.startswith("2025-03-") for l in lbls_d)

        # 4. Hours span (same-day and cross-day)
        h_same = np.array(
            ["2025-05-01T02:00", "2025-05-01T14:00"], dtype="datetime64[m]"
        )
        pos_h, lbls_h, _ = compute_datetime_axis_ticks(h_same, np.array([0.0, 12.0]))
        assert len(pos_h) >= 2 and all(":" in l for l in lbls_h)

        # 5. Minutes span (2 min to 3 h)
        m_span = np.array(
            ["2025-05-01T10:00", "2025-05-01T10:45"], dtype="datetime64[m]"
        )
        pos_min, lbls_min, _ = compute_datetime_axis_ticks(
            m_span, np.array([0.0, 45.0])
        )
        assert len(pos_min) >= 2 and lbls_min[0] == "10:00"

        # 6. Seconds span (< 2 min) and sub-second fallback
        s_span = np.array(
            ["2025-05-01T10:00:00", "2025-05-01T10:00:40"], dtype="datetime64[s]"
        )
        pos_s, lbls_s, _ = compute_datetime_axis_ticks(s_span, np.array([0.0, 40.0]))
        assert len(pos_s) >= 2 and lbls_s[0].startswith("10:00:")

        sub_s = np.array(
            ["2025-05-01T10:00:00.000", "2025-05-01T10:00:00.500"],
            dtype="datetime64[ms]",
        )
        pos_sub, lbls_sub, _ = compute_datetime_axis_ticks(sub_s, np.array([0.0, 0.5]))
        assert len(pos_sub) >= 1

        # 7. Zero-span single-point (with & without time-of-day, with explicit fmt)
        p0, l0, _ = compute_datetime_axis_ticks(
            np.array(["2025-01-01"], dtype="datetime64[D]"), np.array([5.0])
        )
        assert p0 == [5.0] and l0 == ["2025-01-01"]
        p1, l1, _ = compute_datetime_axis_ticks(
            np.array(["2025-01-01T12:30"], dtype="datetime64[m]"), np.array([5.0])
        )
        assert p1 == [5.0] and l1 == ["2025-01-01 12:30"]
        p2, l2, _ = compute_datetime_axis_ticks(
            np.array(["2025-01-01"], dtype="datetime64[D]"),
            np.array([5.0]),
            fmt="%Y/%m",
        )
        assert l2 == ["2025/01"]

        # 8. Mismatched length fallback pairing
        pos_mm, lbls_mm, _ = compute_datetime_axis_ticks(
            np.array(["2025-01-01", "2025-06-01", "2025-12-01"], dtype="datetime64[D]"),
            np.array([0.0, 334.0]),
        )
        assert len(pos_mm) >= 2

        # 9. cftime noleap & 360_day calendars
        cf_arr = np.array(
            [
                cftime.DatetimeNoLeap(2000, 1, 1),
                None,
                cftime.DatetimeNoLeap(2005, 1, 1),
            ],
            dtype=object,
        )
        pos_cf, lbls_cf, _ = compute_datetime_axis_ticks(
            cf_arr, np.array([0.0, 500.0, 1825.0])
        )
        assert len(pos_cf) >= 3 and "2000" in lbls_cf and "2005" in lbls_cf


class TestDateLocatorAndFactory:
    def test_date_locator_all_units_and_bounds(self) -> None:
        utc = dt.timezone.utc
        t0 = dt.datetime(2020, 1, 1, tzinfo=utc).timestamp()

        with pytest.raises(ValueError):
            DateLocator(count=0)

        loc = DateLocator()
        assert loc.to_plotato_spec() == {
            "kind": "datetime",
            "interval": None,
            "count": None,
        }
        assert "DateLocator" in repr(loc)
        assert loc.tick_values(t0, t0) == [t0]

        # Auto spans: years, months, days, hours, minutes, seconds
        for delta_s in (
            5 * 365 * 86400.0,
            200 * 86400.0,
            10 * 86400.0,
            12 * 3600.0,
            1800.0,
            45.0,
        ):
            ticks = loc.tick_values(t0, t0 + delta_s)
            assert len(ticks) >= 2
            assert all(t0 - 1.0 <= v <= t0 + delta_s + 1.0 for v in ticks)

        # Explicit intervals including week
        wk_loc = DateLocator(interval="week", count=2)
        wk_ticks = wk_loc.tick_values(t0, t0 + 60 * 86400.0)
        assert len(wk_ticks) >= 3
        assert np.allclose(np.diff(wk_ticks), 14 * 86400.0)

        assert (
            len(
                DateLocator(interval="year", count=2).tick_values(
                    t0, t0 + 6 * 365 * 86400.0
                )
            )
            >= 3
        )
        assert (
            len(
                DateLocator(interval="month", count=3).tick_values(
                    t0, t0 + 365 * 86400.0
                )
            )
            >= 3
        )
        assert (
            len(DateLocator(interval="day", count=2).tick_values(t0, t0 + 10 * 86400.0))
            >= 4
        )
        assert (
            len(DateLocator(interval="hour", count=6).tick_values(t0, t0 + 24 * 3600.0))
            >= 4
        )
        assert (
            len(DateLocator(interval="minute", count=15).tick_values(t0, t0 + 3600.0))
            >= 4
        )
        assert (
            len(DateLocator(interval="second", count=10).tick_values(t0, t0 + 50.0))
            >= 4
        )

        # Overflow timestamp falls back cleanly to MaxNLocator
        ov_ticks = loc.tick_values(1e20, 1e20 + 100.0)
        assert len(ov_ticks) >= 1

    def test_cf_locator_and_locator_factory_all_aliases(self) -> None:
        cf1 = CFDatetimeLocator("days since 2000-01-01", calendar="noleap")
        assert cf1.units == "days since 2000-01-01" and cf1.nbins == 7
        assert cf1.to_plotato_spec() == {"kind": "auto"}
        assert "CFDatetimeLocator" in repr(cf1)

        base = AutoLocator()
        assert Locator(base) is base
        assert isinstance(Locator(None), AutoLocator)
        assert isinstance(Locator(True), AutoLocator)
        assert isinstance(Locator(False), NullLocator)
        assert isinstance(Locator(("multiple", 2.5)), MultipleLocator)
        assert isinstance(Locator(2.5), MultipleLocator)
        assert isinstance(Locator([]), NullLocator)
        assert isinstance(Locator([1.0, 2.0, 3.0]), DiscreteLocator)

        expected = {
            "auto": AutoLocator,
            "null": NullLocator,
            "maxn": MaxNLocator,
            "multiple": MultipleLocator,
            "discrete": DiscreteLocator,
            "discreteminor": DiscreteLocator,
            "linear": LinearLocator,
            "log": LogLocator,
            "logminor": LogLocator,
            "index": IndexLocator,
            "cfdatetime": CFDatetimeLocator,
            "deg": DegreeLocator,
            "dms": DegreeLocator,
            "lon": LongitudeLocator,
            "dmslon": LongitudeLocator,
            "lat": LatitudeLocator,
            "dmslat": LatitudeLocator,
            "e": MultipleLocator,
            "tau": MultipleLocator,
            "pi": MultipleLocator,
        }
        for key, cls in expected.items():
            inst = Locator(key)
            assert isinstance(inst, cls), f"{key} -> {inst!r}"
        assert Locator("pi").base == pytest.approx(math.pi)  # type: ignore[attr-defined]
        assert Locator("tau").base == pytest.approx(math.tau)  # type: ignore[attr-defined]
        assert Locator("e").base == pytest.approx(math.e)  # type: ignore[attr-defined]

        with pytest.raises(ValueError):
            Locator("unknown_locator_xyz")
        with pytest.raises(TypeError):
            Locator(object())


class TestLinearLogGeoAndDateFormatters:
    def test_linear_log_index_and_geo_locators(self) -> None:
        with pytest.raises(NotImplementedError):
            BaseLocator().tick_values(0.0, 1.0)
        assert repr(BaseLocator()) == "BaseLocator()"
        with pytest.raises(ValueError):
            _normalize_bounds(float("nan"), 1.0)
        assert _normalize_bounds(5.0, 1.0) == (1.0, 5.0)

        # MaxNLocator options: auto, string int, steps, integer, symmetric, prune, min_n_ticks
        assert MaxNLocator("auto").nbins == 7
        assert MaxNLocator("5").nbins == 5
        with pytest.raises(ValueError):
            MaxNLocator(0)
        with pytest.raises(ValueError):
            MaxNLocator(prune="middle")

        m_int = MaxNLocator(
            nbins=4,
            integer=True,
            symmetric=True,
            prune="both",
            min_n_ticks=3,
            steps=[1.0, 2.0, 5.0],
        )
        ticks = m_int(0.0, 5.0)
        assert len(ticks) >= 3 and all(float(t).is_integer() for t in ticks)
        assert m_int.to_plotato_spec() is None
        assert "integer=True" in repr(m_int) and "prune='both'" in repr(m_int)
        assert MaxNLocator(integer=True).tick_values(3.4, 3.4) == [3.0]
        assert MaxNLocator().tick_values(2.5, 2.5) == [2.5]
        assert AutoLocator(5).to_plotato_spec() == {"kind": "maxn", "nbins": 5}
        assert AutoLocator(7).to_plotato_spec() == {"kind": "auto"}

        # MultipleLocator, DiscreteLocator, LinearLocator
        with pytest.raises(ValueError):
            MultipleLocator(0.0)
        ml = MultipleLocator(0.5, offset=0.1)
        assert ml.to_plotato_ticks(0.0, 1.2) == [0.1, 0.6, 1.1]
        assert "MultipleLocator" in repr(ml)

        dl = DiscreteLocator(np.arange(0.0, 50.0, 1.0), nbins=5, minor=True)
        sub_t = dl.tick_values(0.0, 49.0)
        assert 2 <= len(sub_t) < 50
        assert dl.to_plotato_spec()["kind"] == "discrete"  # type: ignore[index]
        assert DiscreteLocator([1.0, 2.0]).to_plotato_spec()["kind"] == "fixed"  # type: ignore[index]
        assert "DiscreteLocator" in repr(dl)

        with pytest.raises(ValueError):
            LinearLocator(0)
        assert LinearLocator(1).tick_values(2.0, 6.0) == [4.0]
        assert LinearLocator(3).to_plotato_spec() == {"kind": "linear", "numticks": 3}
        assert "LinearLocator" in repr(LinearLocator(3))

        # LogLocator, NullLocator, IndexLocator, Degree/Lon/LatLocator
        with pytest.raises(ValueError):
            LogLocator(base=1.0)
        assert LogLocator().tick_values(-10.0, -1.0) == []
        assert LogLocator(base=10.0, subs=(1.0,)).tick_values(1.0, 1000.0) == [
            1.0,
            10.0,
            100.0,
            1000.0,
        ]
        assert LogLocator().to_plotato_spec() == {"kind": "log", "base": 10.0}
        assert "LogLocator" in repr(LogLocator())
        assert NullLocator().tick_values(0.0, 1.0) == []
        assert NullLocator().to_plotato_spec() == {"kind": "null"}

        with pytest.raises(ValueError):
            IndexLocator(base=-1.0)
        assert IndexLocator(base=2.0, offset=1.0).tick_values(-5.0, 5.0) == [
            1.0,
            3.0,
            5.0,
        ]
        assert IndexLocator(base=2.0, offset=10.0).tick_values(0.0, 5.0) == []
        assert "IndexLocator" in repr(IndexLocator())

        with pytest.raises(ValueError):
            DegreeLocator(step=0.0)
        assert DegreeLocator(dms=True).tick_values(0.0, 0.05) != []
        assert DegreeLocator(step=30.0).tick_values(0.0, 90.0) == [
            0.0,
            30.0,
            60.0,
            90.0,
        ]
        assert "DegreeLocator" in repr(DegreeLocator(step=15.0))
        assert LongitudeLocator().tick_values(0.0, 360.0)[-1] <= 360.0
        assert LongitudeLocator().tick_values(-200.0, 200.0)[0] >= -180.0
        assert LatitudeLocator().tick_values(-100.0, 100.0)[0] >= -90.0
        assert LatitudeLocator().tick_values(100.0, 120.0) == []
        assert LatitudeLocator().tick_values(45.0, 45.0) == [45.0]

        # CF helpers
        assert _parse_cf_units("hours since 2020-01-01")[0] == 3600.0
        assert _parse_cf_units("minutes since 2020-01-01")[0] == 60.0
        assert _parse_cf_units("seconds since 2020-01-01")[0] == 1.0
        with pytest.raises(ValueError):
            _parse_cf_units("not_valid_units")
        assert (
            _make_calendar_dt(
                2020,
                2,
                30,
                is_cftime=False,
                calendar=None,
                cftime_cls=None,
                cftime_mod=None,
            )
            is None
        )
        assert (
            _make_calendar_dt(
                2020,
                2,
                30,
                is_cftime=True,
                calendar="360_day",
                cftime_cls=None,
                cftime_mod=cftime,
            )
            is not None
        )

    def test_date_concise_and_cf_formatters(self) -> None:
        assert _is_strftime_format("%Y-%m-%d") is True
        assert _is_strftime_format("%d %a") is True
        assert _is_strftime_format("%d") is False

        utc = dt.timezone.utc
        t_jan = dt.datetime(2025, 1, 1, tzinfo=utc).timestamp()
        t_mar = dt.datetime(2025, 3, 1, tzinfo=utc).timestamp()
        t_mid = dt.datetime(2025, 3, 15, 12, 30, 45, tzinfo=utc).timestamp()

        df = DateFormatter(tz_offset_secs=0)
        assert df.format_data(float("nan")) == ""
        assert df.format_data("bad") == ""  # type: ignore[arg-type]
        assert df.format_data(1e20) == ""
        assert df.format_data(t_jan) == "2025-01-01"
        assert df.format_data(t_mid) == "2025-03-15 12:30:45"
        assert df.format_ticks([t_jan]) == ["2025-01-01"]
        assert df.format_ticks(
            [t_jan, dt.datetime(2030, 1, 1, tzinfo=utc).timestamp()]
        ) == ["2025", "2030"]
        assert df.format_ticks([t_jan, t_mar]) == ["2025-01", "2025-03"]
        assert df.format_ticks([t_jan, t_jan + 5 * 86400.0]) == [
            "2025-01-01",
            "2025-01-06",
        ]
        assert df.format_ticks([t_jan, t_jan + 3600.0]) == ["00:00", "01:00"]
        assert df.format_ticks([t_jan, t_jan + 30.0]) == ["00:00:00", "00:00:30"]
        assert df.to_plotato_spec()["kind"] == "datetime"  # type: ignore[index]
        assert "DateFormatter" in repr(df)

        cdf = ConciseDateFormatter()
        assert cdf.format_data(t_jan) == "2025"
        assert cdf.format_data(t_mar) == "Mar"
        assert (
            cdf.format_data(dt.datetime(2025, 3, 15, tzinfo=utc).timestamp())
            == "Mar 15"
        )
        assert (
            cdf.format_data(dt.datetime(2025, 3, 15, 12, 30, tzinfo=utc).timestamp())
            == "12:30"
        )
        assert cdf.format_data(t_mid) == "12:30:45"
        assert cdf.format_ticks(
            [t_jan, dt.datetime(2030, 1, 1, tzinfo=utc).timestamp()]
        ) == ["2025", "2030"]
        assert cdf.format_ticks([t_jan, t_mar]) == ["Jan 2025", "Mar"]
        assert cdf.format_ticks([t_jan, t_jan + 3 * 86400.0]) == ["Jan 01", "4"]
        assert cdf.format_ticks([t_jan, t_jan + 3600.0]) == ["Jan 01 00:00", "01:00"]
        assert cdf.format_ticks([t_jan, t_jan + 20.0]) == ["00:00:00", "00:00:20"]
        assert cdf.to_plotato_spec()["format"] is None  # type: ignore[index]
        assert "ConciseDateFormatter" in repr(cdf)

        cff = CFDatetimeFormatter("days since 2024-01-01", calendar="360_day")
        assert cff.format_data(0.0) == "2024-01-01"
        assert cff.format_data(dt.date(2024, 5, 2)) == "2024-05-02"
        assert cff.format_data(dt.datetime(2024, 5, 2, 12, 0)) == "2024-05-02"
        assert cff.format_data(np.datetime64("2024-05-02")) == "2024-05-02"
        assert cff.format_data(np.datetime64("NaT")) == ""
        assert cff.format_data(float("nan")) == ""
        assert cff.format_data(cftime.Datetime360Day(2024, 2, 30)) == "2024-02-30"
        assert "CFDatetimeFormatter" in repr(cff)
        # Non-ISO 360_day reference date validated via cftime fallback
        cff_360 = CFDatetimeFormatter(
            "%Y-%m-%d", units="days since 2024-02-30", calendar="360_day"
        )
        assert cff_360.format_data(0.0) == "2024-02-30"
