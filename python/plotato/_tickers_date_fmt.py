"""Datetime, concise date, and CF datetime tick formatters."""

from __future__ import annotations

import datetime as _dt
import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._tickers_log_geo import _import_cftime, _parse_cf_units
from ._tickers_numeric_fmt import BaseFormatter

_UNAMBIGUOUS_STRFTIME_RE = re.compile(r"%(?:[-#])?[YymbBHIMSpAjJZzFT]")


_ALL_STRFTIME_RE = re.compile(r"%(?:[-#])?[YymbBdHIMSpAaJjZzFTcXx]")


def _is_strftime_format(spec: str) -> bool:
    """Return True if `spec` looks like a strftime date/time format string.

    Bare numeric printf directives (`%d`, `%x`, `%X`, `%c`, `%a`) stay on
    `_TemplateFormatter` so `Formatter("%d")(42)` formats `'42'` rather than
    treating `42` as a Unix timestamp.
    """
    cleaned = spec.replace("%%", "")
    if _UNAMBIGUOUS_STRFTIME_RE.search(cleaned) is not None:
        return True
    # Allow ambiguous directives like %d/%a/%x only when paired with another date/time directive.
    return len(_ALL_STRFTIME_RE.findall(cleaned)) >= 2


class DateFormatter(BaseFormatter):
    """Unix-seconds datetime tick formatter with optional ``strftime`` format and timezone offset.

    Parameters
    ----------
    fmt : str, optional
        Explicit ``strftime`` format pattern (for example ``"%Y-%m-%d"`` or
        ``"%H:%M"``). When ``None``, adapts precision automatically to the
        displayed time span.
    tz_offset_secs : int, default: 0
        Fixed UTC timezone offset in seconds applied prior to formatting (for
        example ``3600`` for UTC+1).

    Examples
    --------
    >>> import datetime as dt
    >>> import numpy as np
    >>> import plotato as plt
    >>> t0 = dt.datetime(2025, 6, 1, tzinfo=dt.timezone.utc).timestamp()
    >>> secs = t0 + np.arange(0, 48) * 3600.0
    >>> pressure = 1013.0 + 4.5 * np.cos(2.0 * np.pi * np.arange(48) / 24.0)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> ax.plot(secs, pressure)
    >>> ax.format(xlocator=plt.DateLocator(interval="hour", count=12), xformatter=plt.DateFormatter("%m-%d %H:%M"), xlabel="Time ($t$, UTC)", ylabel="Pressure ($p$, hPa)")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        fmt: str | None = None,
        *,
        tz_offset_secs: int = 0,
    ) -> None:
        self.fmt: str | None = str(fmt) if fmt is not None else None
        self.tz_offset_secs: int = int(tz_offset_secs)
        self._tz = _dt.timezone(_dt.timedelta(seconds=self.tz_offset_secs))

    def _to_datetime(self, val: Any) -> _dt.datetime | None:
        try:
            v = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v):
            return None
        try:
            return _dt.datetime.fromtimestamp(v, tz=self._tz)
        except (OverflowError, OSError, ValueError):
            return None

    def _adaptive_single_fmt(self, dt_obj: _dt.datetime) -> str:
        if dt_obj.hour == 0 and dt_obj.minute == 0 and dt_obj.second == 0:
            return "%Y-%m-%d"
        if dt_obj.second == 0:
            return "%Y-%m-%d %H:%M"
        return "%Y-%m-%d %H:%M:%S"

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Format a single Unix-epoch timestamp ``val`` into a date/time label.

        Parameters
        ----------
        val : float
            Unix epoch timestamp in seconds.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Formatted date/time string, or ``""`` if ``val`` cannot be converted.
        """
        dt_obj = self._to_datetime(val)
        if dt_obj is None:
            return ""
        eff_fmt = (
            self.fmt if self.fmt is not None else self._adaptive_single_fmt(dt_obj)
        )
        return dt_obj.strftime(eff_fmt)

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        """Format a sequence of Unix timestamps using span-adaptive precision when ``fmt is None``.

        Parameters
        ----------
        values : Sequence[float]
            Ordered Unix epoch timestamps in seconds.

        Returns
        -------
        list[str]
            Formatted date/time tick labels for each entry in ``values``.
        """
        if self.fmt is not None:
            return [self.format_data(float(v), pos=i) for i, v in enumerate(values)]
        dts = [self._to_datetime(v) for v in values]
        valid = [d for d in dts if d is not None]
        if len(valid) < 2:
            return [
                d.strftime(self._adaptive_single_fmt(d)) if d is not None else ""
                for d in dts
            ]
        lo_ts = min(d.timestamp() for d in valid)
        hi_ts = max(d.timestamp() for d in valid)
        span = hi_ts - lo_ts
        if span >= 360.0 * 86400.0 * 3.0:
            all_jan1 = all(
                d.month == 1 and d.day == 1 and d.hour == 0 and d.minute == 0
                for d in valid
            )
            eff_fmt = "%Y" if all_jan1 else "%Y-%m"
        elif span >= 45.0 * 86400.0:
            eff_fmt = "%Y-%m"
        elif span >= 2.0 * 86400.0:
            eff_fmt = "%Y-%m-%d"
        elif span >= 120.0:
            same_day = len({(d.year, d.month, d.day) for d in valid}) == 1
            eff_fmt = "%H:%M" if same_day else "%m-%d %H:%M"
        else:
            eff_fmt = "%H:%M:%S"
        return [d.strftime(eff_fmt) if d is not None else "" for d in dts]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this datetime formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="datetime"``, ``format``, and
            ``tz_offset_secs``.
        """
        return {
            "kind": "datetime",
            "format": self.fmt,
            "tz_offset_secs": int(self.tz_offset_secs),
        }

    def __repr__(self) -> str:
        return (
            f"DateFormatter(fmt={self.fmt!r}, tz_offset_secs={self.tz_offset_secs!r})"
        )


class ConciseDateFormatter(DateFormatter):
    """Concise calendar-aware Unix-seconds datetime tick formatter.

    Omits redundant year, month, or date prefixes on consecutive ticks while
    re-introducing them whenever a calendar boundary changes.

    Parameters
    ----------
    tz_offset_secs : int, default: 0
        Fixed UTC timezone offset in seconds applied before formatting.
    """

    def __init__(self, *, tz_offset_secs: int = 0) -> None:
        super().__init__(fmt=None, tz_offset_secs=tz_offset_secs)

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Format a single Unix timestamp concisely based on calendar alignment.

        Parameters
        ----------
        val : float
            Unix epoch timestamp in seconds.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Concise label (for example ``"2025"``, ``"Mar"``, ``"Mar 15"``, or
            ``"12:00"``).
        """
        dt_obj = self._to_datetime(val)
        if dt_obj is None:
            return ""
        if (
            dt_obj.month == 1
            and dt_obj.day == 1
            and dt_obj.hour == 0
            and dt_obj.minute == 0
            and dt_obj.second == 0
        ):
            return dt_obj.strftime("%Y")
        if (
            dt_obj.day == 1
            and dt_obj.hour == 0
            and dt_obj.minute == 0
            and dt_obj.second == 0
        ):
            return dt_obj.strftime("%b")
        if dt_obj.hour == 0 and dt_obj.minute == 0 and dt_obj.second == 0:
            return dt_obj.strftime("%b %d")
        if dt_obj.second == 0:
            return dt_obj.strftime("%H:%M")
        return dt_obj.strftime("%H:%M:%S")

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        """Format a sequence of Unix timestamps suppressing repeated calendar prefixes.

        Parameters
        ----------
        values : Sequence[float]
            Ordered Unix epoch timestamps in seconds.

        Returns
        -------
        list[str]
            Concise context-aware date/time labels.
        """
        dts = [self._to_datetime(v) for v in values]
        valid = [d for d in dts if d is not None]
        if len(valid) < 2:
            return [self.format_data(v, pos=i) for i, v in enumerate(values)]
        lo_ts = min(d.timestamp() for d in valid)
        hi_ts = max(d.timestamp() for d in valid)
        span = hi_ts - lo_ts
        labels: list[str] = []
        prev: _dt.datetime | None = None
        for dt_obj in dts:
            if dt_obj is None:
                labels.append("")
                continue
            if span >= 360.0 * 86400.0 * 3.0:
                lbl = dt_obj.strftime("%Y")
            elif span >= 45.0 * 86400.0:
                if prev is None or dt_obj.year != prev.year:
                    lbl = dt_obj.strftime("%b %Y")
                else:
                    lbl = dt_obj.strftime("%b")
            elif span >= 2.0 * 86400.0:
                if prev is None or (dt_obj.year, dt_obj.month) != (
                    prev.year,
                    prev.month,
                ):
                    lbl = dt_obj.strftime("%b %d")
                else:
                    lbl = dt_obj.strftime("%d").lstrip("0") or "0"
            elif span >= 120.0:
                if prev is None or (dt_obj.year, dt_obj.month, dt_obj.day) != (
                    prev.year,
                    prev.month,
                    prev.day,
                ):
                    lbl = dt_obj.strftime("%b %d %H:%M")
                else:
                    lbl = dt_obj.strftime("%H:%M")
            else:
                lbl = dt_obj.strftime("%H:%M:%S")
            labels.append(lbl)
            prev = dt_obj
        return labels

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this concise datetime formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "datetime", "format": None, "tz_offset_secs": ...}``.
        """
        return {
            "kind": "datetime",
            "format": None,
            "tz_offset_secs": int(self.tz_offset_secs),
        }

    def __repr__(self) -> str:
        return f"ConciseDateFormatter(tz_offset_secs={self.tz_offset_secs!r})"


class CFDatetimeFormatter(BaseFormatter):
    """CF-convention numeric datetime formatter supporting ``cftime`` calendars and stdlib ``datetime``.

    Converts numeric climate/NetCDF time offsets (such as ``"days since 2000-01-01"``)
    or direct datetime/``cftime`` scalars into formatted calendar strings across
    standard, ``noleap``, ``360_day``, and other CF calendars.

    Parameters
    ----------
    fmt : str, default: "%Y-%m-%d"
        ``strftime`` format pattern (or a CF units string containing
        ``" since "`` when passed positionally as the sole argument).
    units : str, default: "days since 1970-01-01"
        CF-convention time units specification (``"<days|hours|minutes|seconds> since <ISO-date>"``).
    calendar : str, default: "standard"
        CF calendar name passed to ``cftime.num2date`` when ``cftime`` is
        installed (for example ``"standard"``, ``"noleap"``, ``"360_day"``).
    **kwargs : Any
        Additional keyword arguments accepted for Matplotlib/UltraPlot compatibility.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> days = np.linspace(0.0, 360.0, 90)
    >>> sst = 18.5 + 4.2 * np.sin(2.0 * np.pi * days / 365.0 - 1.1)
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> ax.plot(days, sst)
    >>> fmt = plt.CFDatetimeFormatter("%b %Y", units="days since 2024-01-01", calendar="standard")
    >>> ax.format(xlocator=plt.MultipleLocator(60.0), xformatter=fmt, xlabel="Model date ($t$)", ylabel="SST ($T$, C)")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        fmt: str = "%Y-%m-%d",
        units: str = "days since 1970-01-01",
        calendar: str = "standard",
        **kwargs: Any,
    ) -> None:
        if (
            isinstance(fmt, str)
            and " since " in fmt.lower()
            and units == "days since 1970-01-01"
        ):
            units = fmt
            fmt = "%Y-%m-%d"
        self.fmt = str(fmt)
        self.units = str(units)
        self.calendar = str(calendar)
        try:
            self._sec_per_unit: float | None
            self._ref_dt: _dt.datetime | None
            self._sec_per_unit, self._ref_dt = _parse_cf_units(self.units)
        except ValueError:
            cftime = _import_cftime()
            if cftime is None:
                raise
            # Validate units/calendar via cftime for non-standard reference dates (e.g. 360_day Feb 30)
            cftime.num2date(0.0, self.units, calendar=self.calendar)
            self._sec_per_unit = None
            self._ref_dt = None

    def format_data(self, val: Any, pos: int | None = None) -> str:
        """Format a CF numeric offset or datetime scalar according to ``self.fmt``.

        Parameters
        ----------
        val : float, datetime.datetime, datetime.date, numpy.datetime64, or cftime.datetime
            Numeric time offset expressed in ``self.units`` or a direct
            datetime-like scalar.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Formatted calendar string, or ``""`` for non-finite/``NaT`` inputs.
        """
        if isinstance(val, _dt.datetime):
            dt: Any = val
        elif isinstance(val, _dt.date):
            dt = _dt.datetime(val.year, val.month, val.day)
        elif isinstance(val, np.datetime64):
            if np.isnat(val):
                return ""
            dt = val.astype("datetime64[us]").astype(object)
            if dt is None:
                return ""
        elif (
            hasattr(val, "strftime")
            and hasattr(val, "year")
            and hasattr(val, "month")
            and hasattr(val, "day")
        ):
            dt = val
        else:
            v = float(val)
            if not math.isfinite(v):
                return ""
            cftime = _import_cftime()
            dt = None
            if cftime is not None:
                try:
                    dt = cftime.num2date(v, self.units, calendar=self.calendar)
                except (
                    AttributeError,
                    OverflowError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ):
                    dt = None
            if dt is None:
                if self._ref_dt is None or self._sec_per_unit is None:
                    return ""
                dt = self._ref_dt + _dt.timedelta(seconds=v * self._sec_per_unit)
        return dt.strftime(self.fmt)

    def __repr__(self) -> str:
        return (
            f"CFDatetimeFormatter(fmt={self.fmt!r}, units={self.units!r}, "
            f"calendar={self.calendar!r})"
        )
