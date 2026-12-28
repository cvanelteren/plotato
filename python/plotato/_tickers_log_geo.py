"""Logarithmic, null, index, degree/geo locators and CF/calendar helpers."""

from __future__ import annotations

import datetime as _dt
import math
import re
from collections.abc import Sequence
from typing import Any

from ._tickers_linear import BaseLocator, _clean_float, _normalize_bounds


class LogLocator(BaseLocator):
    """Logarithmic tick locator placing ticks at ``sub * base**exp``.

    Parameters
    ----------
    base : float, default: 10.0
        Logarithm base (must be finite and ``> 1.0``).
    subs : Sequence[float], default: (1.0,)
        Multipliers within each decade (for example ``(1.0,)`` for major ticks
        or ``tuple(range(1, 10))`` for minor logarithmic ticks).

    Raises
    ------
    ValueError
        If ``base`` is non-finite or ``<= 1.0``.
    """

    def __init__(self, base: float = 10.0, subs: Sequence[float] = (1.0,)) -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 1.0:
            raise ValueError(f"LogLocator base must be > 1, got {base!r}")
        self.base = b
        self.subs = tuple(float(s) for s in subs)

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Return sorted logarithmic tick locations ``sub * base**exp`` within ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            Sorted positive logarithmic tick coordinates (empty if ``vmax <= 0``).
        """
        lo, hi = _normalize_bounds(vmin, vmax)
        if hi <= 0.0:
            return []
        lo = max(lo, 1e-300)
        e0 = math.floor(math.log(lo, self.base)) - 1
        e1 = math.ceil(math.log(hi, self.base)) + 1
        ticks: list[float] = []
        tol = 1e-9
        for exp in range(e0, e1 + 1):
            pow_val = self.base**exp
            for sub in self.subs:
                val = sub * pow_val
                if lo * (1.0 - tol) <= val <= hi * (1.0 + tol):
                    ticks.append(_clean_float(val))
        return sorted(set(ticks))

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this logarithmic locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "log", "base": self.base}``.
        """
        return {"kind": "log", "base": self.base}

    def __repr__(self) -> str:
        return f"LogLocator(base={self.base!r}, subs={self.subs!r})"


class NullLocator(BaseLocator):
    """Locator returning no ticks (hides axis ticks entirely)."""

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Return an empty tick list regardless of bounds.

        Parameters
        ----------
        vmin : float
            Lower axis bound (ignored).
        vmax : float
            Upper axis bound (ignored).

        Returns
        -------
        list[float]
            Always an empty list ``[]``.
        """
        return []

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this null locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "null"}``.
        """
        return {"kind": "null"}


class IndexLocator(BaseLocator):
    """Place ticks at ``offset + k * base`` starting at ``offset`` for non-negative ``k``.

    Parameters
    ----------
    base : float, default: 1.0
        Strictly positive finite spacing between consecutive index ticks.
    offset : float, default: 0.0
        Starting coordinate for the ``k = 0`` tick.

    Raises
    ------
    ValueError
        If ``base`` is non-finite or ``<= 0``.
    """

    def __init__(self, base: float = 1.0, offset: float = 0.0) -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 0.0:
            raise ValueError(f"IndexLocator base must be finite and > 0, got {base!r}")
        self.base = b
        self.offset = float(offset)

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Return non-negative indexed tick positions ``offset + k * base`` in ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            Ordered tick coordinates ``>= offset`` inside ``[vmin, vmax]``.
        """
        lo, hi = _normalize_bounds(vmin, vmax)
        eps = self.base * 1e-9
        k0 = max(0, math.ceil((lo - self.offset - eps) / self.base))
        k1 = math.floor((hi - self.offset + eps) / self.base)
        if k1 < k0:
            return []
        return [_clean_float(self.offset + k * self.base) for k in range(k0, k1 + 1)]

    def __repr__(self) -> str:
        return f"IndexLocator(base={self.base!r}, offset={self.offset!r})"


_DEGREE_STEPS = (
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
    60.0,
    90.0,
)


_DMS_STEPS = (
    1.0 / 3600.0,
    2.0 / 3600.0,
    5.0 / 3600.0,
    10.0 / 3600.0,
    15.0 / 3600.0,
    30.0 / 3600.0,
    1.0 / 60.0,
    2.0 / 60.0,
    5.0 / 60.0,
    10.0 / 60.0,
    15.0 / 60.0,
    20.0 / 60.0,
    30.0 / 60.0,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
    60.0,
    90.0,
)


class DegreeLocator(BaseLocator):
    """Geographic degree tick locator picking clean degree or DMS intervals.

    Parameters
    ----------
    step : float, optional
        Explicit strictly positive tick spacing in degrees. When ``None``, an
        appropriate step is chosen automatically from nice degree or
        degrees-minutes-seconds ladders.
    nbins : int, default: 7
        Maximum target number of intervals when selecting ``step`` automatically.
    dms : bool, default: False
        If ``True``, select candidate intervals from a degrees-minutes-seconds
        ladder (down to 1 arcsecond) instead of decimal degrees.

    Raises
    ------
    ValueError
        If ``step`` is provided and is non-finite or ``<= 0``.
    """

    _min_bound: float | None = None
    _max_bound: float | None = None

    def __init__(
        self, step: float | None = None, nbins: int = 7, dms: bool = False
    ) -> None:
        if step is not None:
            st = float(step)
            if not math.isfinite(st) or st <= 0.0:
                raise ValueError(f"step must be finite and > 0, got {step!r}")
            self.step: float | None = st
        else:
            self.step = None
        self.nbins = max(1, int(nbins))
        self.dms = bool(dms)

    def _choose_step(self, span: float) -> float:
        if self.step is not None:
            return self.step
        target = span / float(self.nbins)
        steps = _DMS_STEPS if self.dms else _DEGREE_STEPS
        for cand in steps:
            if cand >= target - 1e-12:
                return cand
        return steps[-1]

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Compute clean geographic degree tick positions across ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite angle bound in degrees.
        vmax : float
            Upper finite angle bound in degrees.

        Returns
        -------
        list[float]
            Ordered degree tick locations clamped to any subclass bounds.
        """
        lo, hi = _normalize_bounds(vmin, vmax)
        if self._min_bound is not None:
            lo = max(lo, self._min_bound)
        if self._max_bound is not None:
            hi = min(hi, self._max_bound)
        if lo > hi:
            return []
        if lo == hi:
            return [_clean_float(lo)]
        step = self._choose_step(hi - lo)
        eps = step * 1e-9
        k0 = math.ceil((lo - eps) / step)
        k1 = math.floor((hi + eps) / step)
        return [_clean_float(k * step) for k in range(k0, k1 + 1)]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(step={self.step!r})"


class LongitudeLocator(DegreeLocator):
    """Geographic longitude locator clamped to ``[-180, 180]`` (or ``[0, 360]`` when ``vmin >= 0, vmax > 180``)."""

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Compute longitude tick locations in ``[-180, 180]`` or ``[0, 360]``.

        Parameters
        ----------
        vmin : float
            Lower finite longitude bound in degrees.
        vmax : float
            Upper finite longitude bound in degrees.

        Returns
        -------
        list[float]
            Ordered longitude tick coordinates in degrees.
        """
        lo, hi = _normalize_bounds(vmin, vmax)
        if lo >= 0.0 and hi > 180.0:
            lo = max(lo, 0.0)
            hi = min(hi, 360.0)
        else:
            lo = max(lo, -180.0)
            hi = min(hi, 180.0)
        return super().tick_values(lo, hi)


class LatitudeLocator(DegreeLocator):
    """Geographic latitude locator clamped to ``[-90, 90]`` degrees."""

    _min_bound = -90.0
    _max_bound = 90.0


_CF_UNITS_RE = re.compile(
    r"^\s*(days?|hours?|minutes?|mins?|seconds?|secs?)\s+since\s+(.+?)\s*$",
    re.IGNORECASE,
)


def _parse_cf_units(units_str: str) -> tuple[float, _dt.datetime]:
    m = _CF_UNITS_RE.match(units_str)
    if not m:
        raise ValueError(f"Unsupported CF time units string: {units_str!r}")
    unit_word, ref_str = m.groups()
    uw = unit_word.lower()
    if uw.startswith("day"):
        sec_per_unit = 86400.0
    elif uw.startswith("hour"):
        sec_per_unit = 3600.0
    elif uw.startswith("min"):
        sec_per_unit = 60.0
    else:
        sec_per_unit = 1.0
    ref_clean = ref_str.strip().rstrip("Z")
    ref_dt = _dt.datetime.fromisoformat(ref_clean)
    return sec_per_unit, ref_dt


def _import_cftime() -> Any:
    """Lazily import `cftime` if installed, returning None otherwise."""
    try:
        import cftime  # type: ignore[import-not-found]

        return cftime
    except ImportError:
        return None


def _pick_best_tick_candidates(
    candidates: Sequence[Sequence[float]],
    target_ticks: int,
) -> list[Any]:
    """Pick the candidate tick list whose length best matches `target_ticks`."""
    best: list[float] = []
    best_score: tuple[int, int, int] | None = None
    max_preferred = max(2, target_ticks + 1)
    for ticks in candidates:
        n = len(ticks)
        if n == 0:
            continue
        if 2 <= n <= max_preferred:
            tier = 0
        elif n >= 2:
            tier = 1
        else:
            tier = 2
        score = (tier, abs(n - target_ticks), n)
        if best_score is None or score < best_score:
            best_score = score
            best = list(ticks)
    return best


def _generate_year_steps(span_years: float) -> list[int]:
    """Return nice integer year step candidates spanning `span_years`."""
    steps: list[int] = [1, 2, 5]
    mag = 10
    limit = max(100, int(math.ceil(max(1.0, span_years) * 2.0)))
    while mag <= limit:
        for mult in (1, 2, 2.5, 5):
            cand = int(round(mult * mag))
            if cand > steps[-1]:
                steps.append(cand)
        mag *= 10
    return steps


def _add_months(year: int, month: int, step: int) -> tuple[int, int]:
    total = year * 12 + (month - 1) + step
    new_year, rem = divmod(total, 12)
    return new_year, rem + 1


def _make_calendar_dt(
    year: int,
    month: int = 1,
    day: int = 1,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
    *,
    is_cftime: bool,
    calendar: str | None,
    cftime_cls: Any,
    cftime_mod: Any,
) -> object:
    """Safely construct a calendar-aware datetime object, returning None if invalid (e.g. year 0)."""
    try:
        if is_cftime:
            if cftime_mod is not None and calendar is not None:
                return cftime_mod.datetime(
                    year, month, day, hour, minute, second, calendar=calendar
                )
            if cftime_cls is not None:
                return cftime_cls(year, month, day, hour, minute, second)
            return None
        return _dt.datetime(year, month, day, hour, minute, second)
    except (ValueError, OverflowError, TypeError):
        return None


def _dt_diff_days(dt_a: Any, dt_b: Any) -> float:
    delta = dt_a - dt_b
    return delta.days + (delta.seconds + delta.microseconds / 1e6) / 86400.0
