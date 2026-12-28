"""Automatic datetime axis tick placement and rotation helpers."""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from ._tickers_linear import _clean_float
from ._tickers_log_geo import (
    _add_months,
    _dt_diff_days,
    _generate_year_steps,
    _import_cftime,
    _make_calendar_dt,
    _pick_best_tick_candidates,
)
from .data import _is_cftime_scalar as _is_cftime_obj


def _unwrap_raw_datetime_array(raw_values: Any) -> np.ndarray:
    """Extract a 1D NumPy array from xarray/pandas/numpy/sequence datetime inputs."""
    if isinstance(raw_values, np.ndarray):
        return raw_values.ravel()
    if hasattr(raw_values, "to_numpy") and callable(raw_values.to_numpy):
        return np.asarray(raw_values.to_numpy()).ravel()
    if hasattr(raw_values, "values") and not isinstance(raw_values, dict):
        return np.asarray(raw_values.values).ravel()
    return np.asarray(raw_values).ravel()


def _recommend_datetime_rotation(labels: Sequence[str]) -> float:
    """Recommend tick label rotation in degrees (0.0, 30.0, or 45.0) to prevent horizontal overlap."""
    if len(labels) <= 1:
        return 0.0
    max_len = max(len(lbl) for lbl in labels)
    total_chars = sum(len(lbl) for lbl in labels)
    if max_len <= 5 and total_chars <= 36:
        return 0.0
    if (max_len >= 10 and len(labels) >= 4) or total_chars >= 48:
        return 45.0
    if (max_len >= 7 and len(labels) >= 4) or total_chars >= 30:
        return 30.0
    return 0.0


def compute_datetime_axis_ticks(
    raw_values: Any,
    numeric_values: np.ndarray,
    *,
    target_ticks: int = 6,
    fmt: str | None = None,
) -> tuple[list[float], list[str], float]:
    """Compute human-readable tick positions, concise labels, and recommended rotation for datetime axes.

    Supports ``cftime.datetime`` arrays across all CF calendars (``standard``,
    ``gregorian``, ``proleptic_gregorian``, ``noleap``, ``365_day``,
    ``all_leap``, ``366_day``, ``360_day``, ``julian``), ``xarray.CFTimeIndex``,
    ``numpy.datetime64`` arrays, ``pandas.DatetimeIndex``, and Python
    ``datetime``/``date`` sequences.

    Parameters
    ----------
    raw_values : array-like, pandas.Index, xarray.DataArray, or Sequence
        Original temporal values paired with ``numeric_values``.
    numeric_values : numpy.ndarray
        1D numeric axis coordinates corresponding to ``raw_values`` (for
        example Unix seconds or day offsets).
    target_ticks : int, default: 6
        Preferred number of calendar-aligned major ticks to place.
    fmt : str, optional
        Explicit ``strftime`` format string overriding automatic span-based
        format selection.

    Returns
    -------
    tuple[list[float], list[str], float]
        Three-tuple ``(tick_positions, tick_labels, recommended_rotation_deg)``
        where ``tick_positions`` lie in ``numeric_values`` coordinates and
        ``recommended_rotation_deg`` is ``0.0``, ``30.0``, or ``45.0``.
    """
    if raw_values is None:
        return [], [], 0.0

    raw_arr = _unwrap_raw_datetime_array(raw_values)
    num_arr = np.asarray(numeric_values, dtype=np.float64).ravel()
    if raw_arr.size == 0 or num_arr.size == 0:
        return [], [], 0.0

    # Classify raw_values and convert into uniform comparable datetime objects
    is_cftime = False
    calendar: str | None = None
    cftime_cls = None
    cftime_mod = None
    raw_dts = []

    if np.issubdtype(raw_arr.dtype, np.datetime64):
        try:
            obj_arr = raw_arr.astype("datetime64[us]").astype(object)
            raw_dts = [
                item if isinstance(item, _dt.datetime) else None for item in obj_arr
            ]
        except (OverflowError, TypeError, ValueError):
            return [], [], 0.0
    elif raw_arr.dtype == object:
        first_valid = None
        for item in raw_arr:
            if item is None or item is np.ma.masked:
                continue
            if isinstance(item, float) and math.isnan(item):
                continue
            if isinstance(item, np.datetime64) and np.isnat(item):
                continue
            first_valid = item
            break
        if first_valid is None:
            return [], [], 0.0

        if _is_cftime_obj(first_valid):
            is_cftime = True
            calendar = getattr(first_valid, "calendar", "standard")
            cftime_cls = type(first_valid)
            cftime_mod = _import_cftime()
            for item in raw_arr:
                if _is_cftime_obj(item):
                    raw_dts.append(item)
                else:
                    raw_dts.append(None)
        elif isinstance(first_valid, (_dt.datetime, _dt.date, np.datetime64)):
            for item in raw_arr:
                if item is None or item is np.ma.masked:
                    raw_dts.append(None)
                elif isinstance(item, np.datetime64):
                    if np.isnat(item):
                        raw_dts.append(None)
                    else:
                        dt_obj = item.astype("datetime64[us]").astype(object)
                        raw_dts.append(
                            dt_obj if isinstance(dt_obj, _dt.datetime) else None
                        )
                elif isinstance(item, _dt.datetime):
                    to_pydt = getattr(item, "to_pydatetime", None)
                    py_dt: _dt.datetime = (
                        cast("_dt.datetime", to_pydt()) if callable(to_pydt) else item
                    )
                    raw_dts.append(
                        py_dt.replace(tzinfo=None)
                        if py_dt.tzinfo is not None
                        else py_dt
                    )
                elif isinstance(item, _dt.date):
                    raw_dts.append(_dt.datetime(item.year, item.month, item.day))
                else:
                    raw_dts.append(None)
        else:
            return [], [], 0.0
    else:
        return [], [], 0.0

    # Pair valid datetimes with finite numeric coordinates
    pairs = []
    if len(raw_dts) == num_arr.size:
        for dt_item, num_val in zip(raw_dts, num_arr):
            if dt_item is not None and math.isfinite(float(num_val)):
                pairs.append((dt_item, float(num_val)))
    else:
        valid_dts = [d for d in raw_dts if d is not None]
        valid_nums = [float(v) for v in num_arr if math.isfinite(float(v))]
        if not valid_dts or not valid_nums:
            return [], [], 0.0
        pairs.append((valid_dts[0], valid_nums[0]))
        if len(valid_dts) >= 2 and len(valid_nums) >= 2:
            pairs.append((valid_dts[-1], valid_nums[-1]))

    if not pairs:
        return [], [], 0.0

    # Locate chronological start and end with their corresponding numeric axis coordinates
    t_start, num_at_start = min(pairs, key=lambda p: p[0])
    t_end, num_at_end = max(pairs, key=lambda p: p[0])
    total_days = _dt_diff_days(t_end, t_start)
    d_num = num_at_end - num_at_start

    # Single-point or zero-span axis
    if total_days <= 0.0 or abs(d_num) <= 0.0:
        if fmt is not None:
            single_fmt = fmt
        elif t_start.hour != 0 or t_start.minute != 0 or t_start.second != 0:
            single_fmt = "%Y-%m-%d %H:%M"
        else:
            single_fmt = "%Y-%m-%d"
        lbl = t_start.strftime(single_fmt)
        return [_clean_float(num_at_start)], [lbl], _recommend_datetime_rotation([lbl])

    units_per_day = d_num / total_days
    n_target = max(2, int(target_ticks))
    total_seconds = total_days * 86400.0
    same_day = (
        t_start.year == t_end.year
        and t_start.month == t_end.month
        and t_start.day == t_end.day
    )

    def _make_dt(
        year: int,
        month: int = 1,
        day: int = 1,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
    ) -> Any:
        return _make_calendar_dt(
            year,
            month,
            day,
            hour,
            minute,
            second,
            is_cftime=is_cftime,
            calendar=calendar,
            cftime_cls=cftime_cls,
            cftime_mod=cftime_mod,
        )

    def _dt_to_num(dt_obj: object) -> float:
        return _clean_float(
            num_at_start + _dt_diff_days(dt_obj, t_start) * units_per_day
        )

    tick_dts = []
    auto_fmt: str

    if total_days >= 360.0 * 3.0:
        # Multi-year span -> clean year ticks on Jan 1
        auto_fmt = "%Y"
        span_years = max(1.0, float(t_end.year - t_start.year))
        candidates = []
        for step in _generate_year_steps(span_years):
            y0 = (t_start.year // step) * step
            cand = []
            y = y0
            iters = 0
            while y <= t_end.year + step and iters < 5000:
                iters += 1
                dt_c = _make_dt(y, 1, 1)
                if dt_c is not None:
                    if dt_c > t_end:
                        break
                    if dt_c >= t_start:
                        cand.append(dt_c)
                y += step
            if cand:
                candidates.append(cand)
        tick_dts = _pick_best_tick_candidates(candidates, n_target)

    elif total_days >= 45.0:
        # Multi-month span (1.5 months to 3 years) -> clean first-of-month ticks
        auto_fmt = "%Y-%m"
        candidates = []
        for m_step in (1, 2, 3, 4, 6, 12):
            aligned_m = ((t_start.month - 1) // m_step) * m_step + 1
            y, m = t_start.year, aligned_m
            cand = []
            iters = 0
            while iters < 5000:
                iters += 1
                dt_c = _make_dt(y, m, 1)
                if dt_c is not None:
                    if dt_c > t_end:
                        break
                    if dt_c >= t_start:
                        cand.append(dt_c)
                y, m = _add_months(y, m, m_step)
                if y > t_end.year + 2:
                    break
            if cand:
                candidates.append(cand)
        tick_dts = _pick_best_tick_candidates(candidates, n_target)

    elif total_days >= 2.0:
        # Multi-day / weeks span -> clean midnight day ticks
        auto_fmt = "%Y-%m-%d"
        day_base = _make_dt(t_start.year, t_start.month, t_start.day, 0, 0, 0)
        if day_base is not None and day_base < t_start:
            day_base = day_base + _dt.timedelta(days=1)
        candidates = []
        if day_base is not None:
            for d_step in (1, 2, 3, 4, 5, 7, 10, 14):
                cand = []
                cur = day_base
                iters = 0
                while cur <= t_end and iters < 5000:
                    iters += 1
                    if cur >= t_start:
                        cand.append(cur)
                    cur = cur + _dt.timedelta(days=d_step)
                if cand:
                    candidates.append(cand)
        tick_dts = _pick_best_tick_candidates(candidates, n_target)

    elif total_seconds >= 3600.0 * 3.0:
        # Hours span (3 hours to 48 hours) -> clean on-the-hour ticks
        auto_fmt = "%H:%M" if same_day else "%m-%d %H:%M"
        candidates = []
        for h_step in (1, 2, 3, 4, 6, 8, 12):
            start_h = (t_start.hour // h_step) * h_step
            cur = _make_dt(t_start.year, t_start.month, t_start.day, start_h, 0, 0)
            if cur is None:
                continue
            cand = []
            iters = 0
            while cur <= t_end and iters < 5000:
                iters += 1
                if cur >= t_start:
                    cand.append(cur)
                cur = cur + _dt.timedelta(hours=h_step)
            if cand:
                candidates.append(cand)
        tick_dts = _pick_best_tick_candidates(candidates, n_target)

    elif total_seconds >= 120.0:
        # Minutes span (2 minutes to 3 hours) -> clean on-the-minute ticks
        auto_fmt = "%H:%M" if same_day else "%m-%d %H:%M"
        candidates = []
        for min_step in (1, 2, 5, 10, 15, 20, 30):
            start_min = (t_start.minute // min_step) * min_step
            cur = _make_dt(
                t_start.year, t_start.month, t_start.day, t_start.hour, start_min, 0
            )
            if cur is None:
                continue
            cand = []
            iters = 0
            while cur <= t_end and iters < 5000:
                iters += 1
                if cur >= t_start:
                    cand.append(cur)
                cur = cur + _dt.timedelta(minutes=min_step)
            if cand:
                candidates.append(cand)
        tick_dts = _pick_best_tick_candidates(candidates, n_target)

    else:
        # Seconds span (< 2 minutes) -> clean on-the-second ticks
        auto_fmt = "%H:%M:%S"
        candidates = []
        for s_step in (1, 2, 5, 10, 15, 20, 30):
            start_s = (t_start.second // s_step) * s_step
            cur = _make_dt(
                t_start.year,
                t_start.month,
                t_start.day,
                t_start.hour,
                t_start.minute,
                start_s,
            )
            if cur is None:
                continue
            cand = []
            iters = 0
            while cur <= t_end and iters < 5000:
                iters += 1
                if cur >= t_start:
                    cand.append(cur)
                cur = cur + _dt.timedelta(seconds=s_step)
            if cand:
                candidates.append(cand)
        tick_dts = _pick_best_tick_candidates(candidates, n_target)

    # Fallback if aligned ticks produced fewer than 2 ticks (e.g. sub-second or tight bounds)
    if len(tick_dts) < 2:
        n_fb = max(2, min(n_target, 6))
        tick_dts = [
            t_start + _dt.timedelta(days=total_days * (i / float(n_fb - 1)))
            for i in range(n_fb)
        ]

    eff_fmt = fmt if fmt is not None else auto_fmt
    num_lo = min(num_at_start, num_at_end)
    num_hi = max(num_at_start, num_at_end)
    eps = max(1e-9, (num_hi - num_lo) * 1e-9)

    positioned: list[tuple[float, str]] = []
    seen_pos: set[float] = set()
    for dt_obj in tick_dts:
        pos = _dt_to_num(dt_obj)
        if not math.isfinite(pos):
            continue
        if pos < num_lo - eps or pos > num_hi + eps:
            continue
        if pos in seen_pos:
            continue
        seen_pos.add(pos)
        positioned.append((pos, dt_obj.strftime(eff_fmt)))

    positioned.sort(key=lambda item: item[0])
    tick_positions = [p for p, _ in positioned]
    tick_labels = [lbl for _, lbl in positioned]
    rotation_deg = _recommend_datetime_rotation(tick_labels)
    return tick_positions, tick_labels, rotation_deg
