"""Date, CF datetime locators and the Locator constructor factory."""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._tickers_linear import (
    AutoLocator,
    BaseLocator,
    DiscreteLocator,
    LinearLocator,
    MaxNLocator,
    MultipleLocator,
    _clean_float,
    _normalize_bounds,
)
from ._tickers_log_geo import (
    DegreeLocator,
    IndexLocator,
    LatitudeLocator,
    LogLocator,
    LongitudeLocator,
    NullLocator,
    _add_months,
    _generate_year_steps,
    _pick_best_tick_candidates,
)


class DateLocator(BaseLocator):
    """Calendar-aware Unix-seconds datetime tick locator.

    Automatically aligns ticks on clean calendar boundaries (years, months,
    weeks, days, hours, minutes, or seconds) for axes expressed in Unix epoch
    seconds.

    Parameters
    ----------
    interval : {"year", "month", "week", "day", "hour", "minute", "second"}, optional
        Explicit calendar interval unit. When ``None``, the unit is chosen
        automatically from the axis time span.
    count : int, optional
        Target tick count when ``interval`` is ``None``, or explicit step
        multiplier (for example ``interval="month", count=3`` for quarterly
        ticks) when ``interval`` is set. Must be ``>= 1``.

    Raises
    ------
    ValueError
        If ``count`` is provided and ``< 1``.

    Examples
    --------
    >>> import datetime as dt
    >>> import numpy as np
    >>> import plotato as plt
    >>> t0 = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp()
    >>> secs = t0 + np.arange(0, 180) * 86400.0
    >>> temp_c = 12.0 + 9.5 * np.sin(2.0 * np.pi * np.arange(180) / 365.0)
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> ax.plot(secs, temp_c)
    >>> ax.format(xlocator=plt.DateLocator(interval="month", count=1), xformatter=plt.ConciseDateFormatter(), xlabel="Date ($t$)", ylabel="Temperature ($T$, C)")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        interval: str | None = None,
        *,
        count: int | None = None,
    ) -> None:
        self.interval: str | None = str(interval) if interval is not None else None
        if count is not None:
            cnt = int(count)
            if cnt < 1:
                raise ValueError(f"DateLocator count must be >= 1, got {count!r}")
            self.count: int | None = cnt
        else:
            self.count = None

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Compute calendar-aligned Unix-second tick timestamps across ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite Unix timestamp in seconds.
        vmax : float
            Upper finite Unix timestamp in seconds.

        Returns
        -------
        list[float]
            Ordered calendar-aligned Unix epoch timestamps in seconds.
        """
        lo, hi = _normalize_bounds(vmin, vmax)
        if lo == hi:
            return [_clean_float(lo)]
        target = self.count if self.count is not None else 6
        utc = _dt.timezone.utc
        try:
            t_start = _dt.datetime.fromtimestamp(lo, tz=utc)
            t_end = _dt.datetime.fromtimestamp(hi, tz=utc)
        except (OverflowError, OSError, ValueError):
            return MaxNLocator(nbins=max(1, target)).tick_values(lo, hi)

        span = hi - lo
        unit = self.interval.strip().lower() if self.interval is not None else None

        if unit is None:
            if span >= 360.0 * 86400.0 * 3.0:
                unit = "year"
            elif span >= 45.0 * 86400.0:
                unit = "month"
            elif span >= 2.0 * 86400.0:
                unit = "day"
            elif span >= 3.0 * 3600.0:
                unit = "hour"
            elif span >= 120.0:
                unit = "minute"
            else:
                unit = "second"

        def _collect_years(step: int) -> list[float]:
            y0 = (t_start.year // step) * step
            out: list[float] = []
            y = y0
            iters = 0
            while y <= t_end.year + step and iters < 5000:
                iters += 1
                try:
                    dt_c = _dt.datetime(y, 1, 1, tzinfo=utc)
                except ValueError:
                    y += step
                    continue
                ts = dt_c.timestamp()
                if ts > hi + 1e-6:
                    break
                if ts >= lo - 1e-6:
                    out.append(_clean_float(ts))
                y += step
            return out

        def _collect_months(step: int) -> list[float]:
            aligned_m = ((t_start.month - 1) // step) * step + 1
            y, m = t_start.year, aligned_m
            out: list[float] = []
            iters = 0
            while iters < 5000:
                iters += 1
                try:
                    dt_c = _dt.datetime(y, m, 1, tzinfo=utc)
                except ValueError:
                    y, m = _add_months(y, m, step)
                    continue
                ts = dt_c.timestamp()
                if ts > hi + 1e-6:
                    break
                if ts >= lo - 1e-6:
                    out.append(_clean_float(ts))
                y, m = _add_months(y, m, step)
                if y > t_end.year + 2:
                    break
            return out

        def _collect_fixed_delta(
            base_dt: _dt.datetime, delta_secs: float
        ) -> list[float]:
            out: list[float] = []
            cur = base_dt.timestamp()
            if cur < lo - 1e-6:
                k = math.ceil((lo - cur - 1e-6) / delta_secs)
                cur += k * delta_secs
            iters = 0
            while cur <= hi + 1e-6 and iters < 5000:
                iters += 1
                out.append(_clean_float(cur))
                cur += delta_secs
            return out

        candidates: list[list[float]] = []
        explicit = self.interval is not None
        explicit_step = self.count if (explicit and self.count is not None) else None

        if unit in ("year", "years", "y"):
            steps = (
                [explicit_step]
                if explicit_step is not None
                else _generate_year_steps(max(1.0, float(t_end.year - t_start.year)))
            )
            for s in steps:
                cand = _collect_years(s)
                if cand:
                    candidates.append(cand)
        elif unit in ("month", "months", "m", "mo"):
            steps = (
                [explicit_step] if explicit_step is not None else [1, 2, 3, 4, 6, 12]
            )
            for s in steps:
                cand = _collect_months(s)
                if cand:
                    candidates.append(cand)
        elif unit in ("week", "weeks", "w"):
            base = _dt.datetime(t_start.year, t_start.month, t_start.day, tzinfo=utc)
            base -= _dt.timedelta(days=base.weekday())
            steps = [explicit_step] if explicit_step is not None else [1, 2, 4]
            for s in steps:
                cand = _collect_fixed_delta(base, s * 7.0 * 86400.0)
                if cand:
                    candidates.append(cand)
        elif unit in ("day", "days", "d"):
            base = _dt.datetime(t_start.year, t_start.month, t_start.day, tzinfo=utc)
            steps = (
                [explicit_step]
                if explicit_step is not None
                else [1, 2, 3, 4, 5, 7, 10, 14]
            )
            for s in steps:
                cand = _collect_fixed_delta(base, s * 86400.0)
                if cand:
                    candidates.append(cand)
        elif unit in ("hour", "hours", "h"):
            base = _dt.datetime(t_start.year, t_start.month, t_start.day, tzinfo=utc)
            steps = (
                [explicit_step] if explicit_step is not None else [1, 2, 3, 4, 6, 8, 12]
            )
            for s in steps:
                cand = _collect_fixed_delta(base, s * 3600.0)
                if cand:
                    candidates.append(cand)
        elif unit in ("minute", "minutes", "min"):
            base = _dt.datetime(
                t_start.year, t_start.month, t_start.day, t_start.hour, tzinfo=utc
            )
            steps = (
                [explicit_step]
                if explicit_step is not None
                else [1, 2, 5, 10, 15, 20, 30]
            )
            for s in steps:
                cand = _collect_fixed_delta(base, s * 60.0)
                if cand:
                    candidates.append(cand)
        else:
            base = _dt.datetime(
                t_start.year,
                t_start.month,
                t_start.day,
                t_start.hour,
                t_start.minute,
                tzinfo=utc,
            )
            steps = (
                [explicit_step]
                if explicit_step is not None
                else [1, 2, 5, 10, 15, 20, 30]
            )
            for s in steps:
                cand = _collect_fixed_delta(base, float(s))
                if cand:
                    candidates.append(cand)

        chosen = _pick_best_tick_candidates(candidates, max(2, target))
        if chosen:
            return chosen
        return MaxNLocator(nbins=max(1, target)).tick_values(lo, hi)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this datetime locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="datetime"``, ``interval``, and ``count``.
        """
        return {
            "kind": "datetime",
            "interval": self.interval,
            "count": self.count,
        }

    def __repr__(self) -> str:
        return f"DateLocator(interval={self.interval!r}, count={self.count!r})"


class CFDatetimeLocator(MaxNLocator):
    """CF-convention datetime tick locator compatible with numeric time coordinates.

    Parameters
    ----------
    nbins : int or str, default: 7
        Maximum target number of intervals, or a CF units string (such as
        ``"days since 2000-01-01"``) when passed positionally as the first arg.
    units : str, default: "days since 1970-01-01"
        CF-convention time units string (``"<unit> since <reference-date>"``).
    calendar : str, default: "standard"
        CF calendar name (for example ``"standard"``, ``"noleap"``, ``"360_day"``).
    **kwargs : Any
        Optional extra keyword arguments (for example ``nbins`` when a CF units
        string was passed as the first positional argument).
    """

    def __init__(
        self,
        nbins: int | str = 7,
        units: str = "days since 1970-01-01",
        calendar: str = "standard",
        **kwargs: Any,
    ) -> None:
        if isinstance(nbins, str):
            units = nbins
            eff_nbins = int(kwargs.pop("nbins", 7))
        else:
            eff_nbins = int(nbins)
        super().__init__(nbins=eff_nbins)
        self.units = str(units)
        self.calendar = str(calendar)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this CF datetime locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "auto"}``.
        """
        return {"kind": "auto"}

    def __repr__(self) -> str:
        return (
            f"CFDatetimeLocator(nbins={self.nbins!r}, units={self.units!r}, "
            f"calendar={self.calendar!r})"
        )


AutoCFDatetimeLocator = CFDatetimeLocator


def Locator(spec: object, *args: Any, **kwargs: Any) -> BaseLocator:
    """Factory returning a Plotato ``BaseLocator`` from a name, number, tuple, sequence, or instance.

    Parameters
    ----------
    spec : str, float, int, bool, Sequence[float], tuple, BaseLocator, or None
        Locator specification: ``None``/``True``/``"auto"`` for ``AutoLocator``,
        ``False``/``"null"``/``"none"`` for ``NullLocator``, a positive number
        for ``MultipleLocator(spec)``, a numeric sequence for ``DiscreteLocator``,
        a tuple ``(name, *params)``, a named locator (``"maxn"``, ``"multiple"``,
        ``"discrete"``, ``"fixed"``, ``"linear"``, ``"log"``, ``"logminor"``,
        ``"index"``, ``"date"``, ``"cfdatetime"``, ``"deg"``, ``"dms"``,
        ``"lon"``, ``"lat"``, ``"pi"``, ``"tau"``, ``"e"``), or an existing
        ``BaseLocator`` instance.
    *args : Any
        Positional arguments forwarded to the resolved locator class.
    **kwargs : Any
        Keyword arguments forwarded to the resolved locator class.

    Returns
    -------
    BaseLocator
        Instantiated or passed-through tick locator.

    Raises
    ------
    ValueError
        If ``spec`` is an unrecognized string locator name.
    TypeError
        If ``spec`` has an unsupported type.
    """
    if isinstance(spec, BaseLocator):
        return spec
    if spec is None or spec is True:
        return AutoLocator(*args, **kwargs)
    if spec is False:
        return NullLocator()
    if (
        isinstance(spec, (tuple, list))
        and len(spec) >= 1
        and (isinstance(spec[0], (str, BaseLocator, bool)) or spec[0] is None)
    ):
        return Locator(spec[0], *spec[1:], *args, **kwargs)
    if isinstance(spec, (int, float, np.number)) and not isinstance(spec, bool):
        return MultipleLocator(float(spec), *args, **kwargs)
    if isinstance(spec, (Sequence, np.ndarray)) and not isinstance(spec, (str, bytes)):
        if len(spec) == 0:
            return NullLocator()
        return DiscreteLocator(spec)
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ("auto", ""):
            return AutoLocator(*args, **kwargs)
        if key in ("null", "none"):
            return NullLocator()
        if key == "maxn":
            return MaxNLocator(*args, **kwargs)
        if key in ("multiple", "mult"):
            return MultipleLocator(*args, **kwargs)
        if key in ("discrete", "fixed"):
            return DiscreteLocator(*args, **kwargs)
        if key == "discreteminor":
            kwargs.setdefault("minor", True)
            return DiscreteLocator(*args, **kwargs)
        if key == "linear":
            return LinearLocator(*args, **kwargs)
        if key == "log":
            return LogLocator(*args, **kwargs)
        if key == "logminor":
            kwargs.setdefault("subs", tuple(range(1, 10)))
            return LogLocator(*args, **kwargs)
        if key == "index":
            return IndexLocator(*args, **kwargs)
        if key in ("date", "datetime", "cf", "cfdatetime"):
            return CFDatetimeLocator(*args, **kwargs)
        if key in ("deg", "degree", "degrees"):
            return DegreeLocator(*args, **kwargs)
        if key == "dms":
            kwargs.setdefault("dms", True)
            return DegreeLocator(*args, **kwargs)
        if key in ("lon", "longitude", "deglon"):
            return LongitudeLocator(*args, **kwargs)
        if key == "dmslon":
            kwargs.setdefault("dms", True)
            return LongitudeLocator(*args, **kwargs)
        if key in ("lat", "latitude", "deglat"):
            return LatitudeLocator(*args, **kwargs)
        if key == "dmslat":
            kwargs.setdefault("dms", True)
            return LatitudeLocator(*args, **kwargs)
        if key == "e":
            return MultipleLocator(math.e, *args, **kwargs)
        if key == "tau":
            return MultipleLocator(math.tau, *args, **kwargs)
        if key == "pi":
            return MultipleLocator(math.pi, *args, **kwargs)
        raise ValueError(f"Unknown locator specification: {spec!r}")
    raise TypeError(f"Unsupported locator specification type: {type(spec).__name__}")
