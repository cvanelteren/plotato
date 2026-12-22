"""Pure-Python/NumPy tick locators and formatters for Plotato."""

from __future__ import annotations

import datetime as _dt
import math
import re
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import numpy as np

_SUPERSCRIPTS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _clean_float(v: float) -> float:
    if abs(v) < 1e-14:
        return 0.0
    return float(round(v, 12))


def _normalize_bounds(vmin: float, vmax: float) -> tuple[float, float]:
    lo = float(vmin)
    hi = float(vmax)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(
            f"Locator bounds must be finite, got vmin={vmin!r}, vmax={vmax!r}"
        )
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


# ----------------------------------------------------------------------
# Locators
# ----------------------------------------------------------------------


class BaseLocator:
    """Base callable tick locator: ``locator(vmin, vmax) -> list[float]``."""

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        raise NotImplementedError

    def __call__(self, vmin: float, vmax: float) -> list[float]:
        return self.tick_values(vmin, vmax)

    def to_plotato_ticks(self, vmin: float, vmax: float) -> list[float]:
        return self.tick_values(vmin, vmax)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


_DEFAULT_MAXN_STEPS: tuple[float, ...] = (1.0, 2.0, 2.5, 5.0, 10.0)


class MaxNLocator(BaseLocator):
    """Wilkinson-style nice-number tick locator targeting at most `nbins` intervals."""

    def __init__(
        self,
        nbins: int | str = 7,
        steps: Sequence[float] | None = None,
        *,
        integer: bool = False,
        symmetric: bool = False,
        prune: str | None = None,
        min_n_ticks: int = 2,
    ) -> None:
        if isinstance(nbins, str):
            nb_tok = nbins.strip().lower()
            if nb_tok == "auto":
                nb = 7
            else:
                nb = int(nbins)
        else:
            nb = int(nbins)
        if nb < 1:
            raise ValueError(f"nbins must be >= 1, got {nbins!r}")
        self.nbins = nb
        if steps is None:
            self.steps: tuple[float, ...] = _DEFAULT_MAXN_STEPS
        else:
            parsed_steps = tuple(
                sorted(
                    {
                        float(s)
                        for s in steps
                        if math.isfinite(float(s)) and float(s) > 0.0
                    }
                )
            )
            self.steps = parsed_steps if parsed_steps else _DEFAULT_MAXN_STEPS
        self.integer = bool(integer)
        self.symmetric = bool(symmetric)
        if prune is not None:
            p_norm = str(prune).strip().lower()
            if p_norm not in ("lower", "upper", "both"):
                raise ValueError(
                    f"prune must be 'lower', 'upper', 'both', or None; got {prune!r}"
                )
            self.prune: str | None = p_norm
        else:
            self.prune = None
        self.min_n_ticks = max(1, int(min_n_ticks))

    def _apply_prune(self, ticks: list[float]) -> list[float]:
        if not self.prune or not ticks:
            return ticks
        out = list(ticks)
        if self.prune in ("lower", "both") and len(out) > 1:
            out = out[1:]
        if self.prune in ("upper", "both") and len(out) > 1:
            out = out[:-1]
        return out

    def _ticks_for_step(
        self, lo: float, hi: float, step: float, *, enforce_integer: bool = False
    ) -> list[float]:
        eps = step * 1e-9
        start = math.ceil((lo - eps) / step) * step
        stop = math.floor((hi + eps) / step) * step
        if enforce_integer:
            start = float(round(start))
            stop = float(round(stop))
        if stop < start - eps:
            return []
        n_ticks = int(round((stop - start) / step)) + 1
        return [_clean_float(start + i * step) for i in range(max(0, n_ticks))]

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        lo, hi = _normalize_bounds(vmin, vmax)
        if self.symmetric:
            bound = max(abs(lo), abs(hi))
            lo, hi = -bound, bound
        if lo == hi:
            if self.integer:
                return [_clean_float(float(round(lo)))]
            return [_clean_float(lo)]

        span = hi - lo
        raw_step = span / float(self.nbins)
        base_exp = math.floor(math.log10(raw_step))

        # Match Matplotlib MaxNLocator: only enforce integer steps (>= 1) when the
        # interval actually contains at least `min_n_ticks` integers; otherwise fall
        # back to nice fractional steps so sub-integer intervals like [0.2, 0.8]
        # never return an empty tick list.
        enforce_integer = self.integer and (
            math.floor(hi + 1e-12) - math.ceil(lo - 1e-12) >= self.min_n_ticks - 1
        )

        candidates: list[float] = []
        exp_min = max(0, base_exp - 2) if enforce_integer else (base_exp - 2)
        exp_max = max(exp_min + 3, base_exp + 2)
        for exp in range(exp_min, exp_max + 1):
            mag = 10.0**exp
            for s in self.steps:
                cand = s * mag
                if enforce_integer:
                    if cand < 1.0 - 1e-12:
                        continue
                    rc = round(cand)
                    if abs(cand - rc) < 1e-9 and rc >= 1:
                        candidates.append(float(rc))
                elif cand > 0.0 and math.isfinite(cand):
                    candidates.append(cand)
        if enforce_integer:
            candidates.append(1.0)
        candidates = sorted(set(candidates))

        if not enforce_integer and self.prune is None and self.min_n_ticks <= 2:
            mag = 10.0**base_exp
            norm = raw_step / mag
            chosen = self.steps[-1]
            for s in self.steps:
                if s >= norm - 1e-12:
                    chosen = s
                    break
            step = chosen * mag
            ticks = self._ticks_for_step(lo, hi, step, enforce_integer=False)
            if len(ticks) >= self.min_n_ticks:
                return ticks

        # Pick the smallest step >= raw_step that produces enough ticks (<= nbins intervals)
        best_ticks: list[float] | None = None
        for step in candidates:
            if step < raw_step - 1e-12:
                continue
            ticks = self._apply_prune(
                self._ticks_for_step(lo, hi, step, enforce_integer=enforce_integer)
            )
            if len(ticks) >= self.min_n_ticks:
                best_ticks = ticks
                break

        if best_ticks is None:
            # Relax step downward to satisfy min_n_ticks if possible
            for step in reversed(candidates):
                if step >= raw_step - 1e-12:
                    continue
                ticks = self._apply_prune(
                    self._ticks_for_step(lo, hi, step, enforce_integer=enforce_integer)
                )
                if len(ticks) >= self.min_n_ticks:
                    best_ticks = ticks
                    break

        if best_ticks is None:
            # Fallback: use smallest valid candidate step
            fallback_step = candidates[0] if candidates else max(1e-12, raw_step)
            best_ticks = self._apply_prune(
                self._ticks_for_step(
                    lo, hi, fallback_step, enforce_integer=enforce_integer
                )
            )
        return best_ticks

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        if (
            self.integer
            or self.symmetric
            or self.prune is not None
            or self.steps != _DEFAULT_MAXN_STEPS
            or self.min_n_ticks != 2
        ):
            return None
        return {"kind": "maxn", "nbins": self.nbins}

    def __repr__(self) -> str:
        parts = [f"nbins={self.nbins!r}"]
        if self.integer:
            parts.append("integer=True")
        if self.symmetric:
            parts.append("symmetric=True")
        if self.prune is not None:
            parts.append(f"prune={self.prune!r}")
        if self.min_n_ticks != 2:
            parts.append(f"min_n_ticks={self.min_n_ticks!r}")
        return f"MaxNLocator({', '.join(parts)})"


class AutoLocator(MaxNLocator):
    """Default automatic nice-number tick locator."""

    def __init__(self, nbins: int = 7) -> None:
        super().__init__(nbins=nbins)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        if self.nbins != 7:
            return {"kind": "maxn", "nbins": int(self.nbins)}
        return {"kind": "auto"}


class MultipleLocator(BaseLocator):
    """Place ticks at integer multiples of `base` (shifted by `offset`)."""

    def __init__(self, base: float = 1.0, offset: float = 0.0) -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 0.0:
            raise ValueError(
                f"MultipleLocator base must be finite and > 0, got {base!r}"
            )
        self.base = b
        self.offset = float(offset)

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        lo, hi = _normalize_bounds(vmin, vmax)
        eps = self.base * 1e-9
        k0 = math.ceil((lo - self.offset - eps) / self.base)
        k1 = math.floor((hi - self.offset + eps) / self.base)
        return [_clean_float(self.offset + k * self.base) for k in range(k0, k1 + 1)]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "multiple", "base": self.base, "offset": self.offset}

    def __repr__(self) -> str:
        return f"MultipleLocator(base={self.base!r}, offset={self.offset!r})"


class DiscreteLocator(BaseLocator):
    """UltraPlot-style discrete tick locator with nice index steps and zero alignment."""

    def __init__(
        self,
        values: Sequence[float] | np.ndarray = (),
        nbins: int | None = None,
        *,
        minor: bool = False,
        steps: Sequence[int] = (1, 2, 3, 4, 5, 6, 8, 10),
        min_n_ticks: int = 2,
    ) -> None:
        self.values = [float(v) for v in values]
        self.nbins = int(nbins) if nbins is not None else None
        self.minor = bool(minor)
        self.steps = tuple(
            sorted({1, 10, *(int(s) for s in steps if 1 <= int(s) <= 10)})
        )
        self.min_n_ticks = max(1, int(min_n_ticks))

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        lo, hi = _normalize_bounds(vmin, vmax)
        tol = max(1e-12, (hi - lo) * 1e-9)
        locs = [v for v in self.values if (lo - tol) <= v <= (hi + tol)]
        if self.nbins is None or len(locs) <= max(self.min_n_ticks, self.nbins):
            return locs
        nbins = max(1, self.min_n_ticks - 1, self.nbins)
        raw_step = max(1, int(math.ceil(len(locs) / nbins)))
        dec = max(0, int(math.floor(math.log10(raw_step)))) if raw_step >= 10 else 0
        fact = 10**dec
        scaled = raw_step / fact
        chosen = self.steps[-1]
        for s in self.steps:
            if s >= scaled - 1e-9:
                chosen = s
                break
        step = max(1, int(round(chosen * fact)))
        if self.minor and step > 1:
            for div in (4, 3, 2):
                if step % div == 0:
                    step //= div
                    break
        if step < len(locs):
            diff = abs(locs[step] - locs[0])
            if diff > 0:
                matches = [
                    i
                    for i, v in enumerate(locs)
                    if abs(v / diff - round(v / diff)) < 1e-6
                ]
                offset = matches[0] if matches else int(np.argmin(np.abs(locs)))
            else:
                offset = int(np.argmin(np.abs(locs)))
        else:
            offset = int(np.argmin(np.abs(locs)))
        return locs[offset % step :: step]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        if self.nbins is None:
            return {"kind": "fixed", "values": list(self.values)}
        return {"kind": "discrete", "values": list(self.values), "nbins": self.nbins}

    def __repr__(self) -> str:
        return f"DiscreteLocator({self.values!r}, nbins={self.nbins!r})"


FixedLocator = DiscreteLocator


class LinearLocator(BaseLocator):
    """Place exactly `numticks` evenly spaced ticks across `[vmin, vmax]`."""

    def __init__(self, numticks: int = 5) -> None:
        n = int(numticks)
        if n < 1:
            raise ValueError(f"numticks must be >= 1, got {numticks!r}")
        self.numticks = n

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        lo, hi = _normalize_bounds(vmin, vmax)
        if self.numticks == 1:
            return [_clean_float(0.5 * (lo + hi))]
        return [_clean_float(v) for v in np.linspace(lo, hi, self.numticks)]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "linear", "numticks": self.numticks}

    def __repr__(self) -> str:
        return f"LinearLocator(numticks={self.numticks!r})"


class LogLocator(BaseLocator):
    """Logarithmic tick locator placing ticks at `sub * base**exp`."""

    def __init__(self, base: float = 10.0, subs: Sequence[float] = (1.0,)) -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 1.0:
            raise ValueError(f"LogLocator base must be > 1, got {base!r}")
        self.base = b
        self.subs = tuple(float(s) for s in subs)

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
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
        return {"kind": "log", "base": self.base}

    def __repr__(self) -> str:
        return f"LogLocator(base={self.base!r}, subs={self.subs!r})"


class NullLocator(BaseLocator):
    """Locator returning no ticks."""

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        return []

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "null"}


class IndexLocator(BaseLocator):
    """Place ticks at `offset + k * base` starting at `offset` (`k >= 0`)."""

    def __init__(self, base: float = 1.0, offset: float = 0.0) -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 0.0:
            raise ValueError(f"IndexLocator base must be finite and > 0, got {base!r}")
        self.base = b
        self.offset = float(offset)

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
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
    """Geographic degree tick locator picking clean degree (or DMS) intervals."""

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
    """Geographic longitude locator in `[-180, 180]` (or `[0, 360]` when `vmin >= 0, vmax > 180`)."""

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        lo, hi = _normalize_bounds(vmin, vmax)
        if lo >= 0.0 and hi > 180.0:
            lo = max(lo, 0.0)
            hi = min(hi, 360.0)
        else:
            lo = max(lo, -180.0)
            hi = min(hi, 180.0)
        return super().tick_values(lo, hi)


class LatitudeLocator(DegreeLocator):
    """Geographic latitude locator clamped to `[-90, 90]`."""

    _min_bound = -90.0
    _max_bound = 90.0


class DateLocator(BaseLocator):
    """Calendar-aware Unix-seconds datetime tick locator."""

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
        return {
            "kind": "datetime",
            "interval": self.interval,
            "count": self.count,
        }

    def __repr__(self) -> str:
        return f"DateLocator(interval={self.interval!r}, count={self.count!r})"


class CFDatetimeLocator(MaxNLocator):
    """CF-convention datetime tick locator compatible with numeric time coordinates."""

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
        return {"kind": "auto"}

    def __repr__(self) -> str:
        return (
            f"CFDatetimeLocator(nbins={self.nbins!r}, units={self.units!r}, "
            f"calendar={self.calendar!r})"
        )


AutoCFDatetimeLocator = CFDatetimeLocator


def Locator(spec: Any, *args: Any, **kwargs: Any) -> BaseLocator:
    """Factory returning a Plotato `BaseLocator` from a string, number, tuple, sequence, or instance."""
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


# ----------------------------------------------------------------------
# Formatters
# ----------------------------------------------------------------------


def _trim_decimal_str(s: str) -> str:
    if "." in s and "e" not in s and "E" not in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "-0.0", "") else s


class BaseFormatter:
    """Base callable tick formatter: ``formatter(val, pos=None) -> str``."""

    def format_data(self, val: float, pos: int | None = None) -> str:
        raise NotImplementedError

    def __call__(self, val: float, pos: int | None = None) -> str:
        return self.format_data(val, pos=pos)

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        return [self.format_data(float(v), pos=i) for i, v in enumerate(values)]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class AutoFormatter(BaseFormatter):
    """Clean general numeric formatter matching UltraPlot's `AutoFormatter`."""

    def __init__(
        self,
        zerotrim: bool = True,
        precision: int | None = None,
        prefix: str = "",
        suffix: str = "",
    ) -> None:
        self.zerotrim = bool(zerotrim)
        self.precision = int(precision) if precision is not None else None
        self.prefix = str(prefix)
        self.suffix = str(suffix)

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-14:
            v = 0.0
        if self.precision is not None:
            text = f"{v:.{self.precision}f}"
            if self.zerotrim:
                text = _trim_decimal_str(text)
        else:
            if v == 0.0:
                text = "0"
            elif abs(v) < 1e-4 or abs(v) >= 1e5:
                text = f"{v:.6g}"
            else:
                text = f"{round(v, 10):.10g}"
                if self.zerotrim:
                    text = _trim_decimal_str(text)
        if text == "-0":
            text = "0"
        return f"{self.prefix}{text}{self.suffix}"

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {
            "kind": "auto",
            "zerotrim": self.zerotrim,
            "prefix": self.prefix,
            "suffix": self.suffix,
        }

    def __repr__(self) -> str:
        return (
            f"AutoFormatter(zerotrim={self.zerotrim!r}, precision={self.precision!r}, "
            f"prefix={self.prefix!r}, suffix={self.suffix!r})"
        )


class SimpleFormatter(BaseFormatter):
    """Plain decimal formatter without automatic scientific notation switching."""

    def __init__(
        self,
        precision: int | None = None,
        zerotrim: bool = True,
        prefix: str = "",
        suffix: str = "",
    ) -> None:
        self.precision = int(precision) if precision is not None else None
        self.zerotrim = bool(zerotrim)
        self.prefix = str(prefix)
        self.suffix = str(suffix)

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-14:
            v = 0.0
        if self.precision is not None:
            text = f"{v:.{self.precision}f}"
        else:
            text = f"{round(v, 10):.10f}"
        if self.zerotrim:
            text = _trim_decimal_str(text)
        if text == "-0":
            text = "0"
        return f"{self.prefix}{text}{self.suffix}"

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {
            "kind": "simple",
            "precision": self.precision,
            "zerotrim": self.zerotrim,
            "prefix": self.prefix,
            "suffix": self.suffix,
        }

    def __repr__(self) -> str:
        return f"SimpleFormatter(precision={self.precision!r})"


class SciFormatter(BaseFormatter):
    """Scientific notation formatter rendering ``a×10ᵇ`` with Unicode superscripts."""

    def __init__(self, precision: int = 1) -> None:
        p = int(precision)
        if p < 0:
            raise ValueError(f"precision must be >= 0, got {precision!r}")
        self.precision = p

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-15:
            return "0"
        sign = "-" if v < 0.0 else ""
        av = abs(v)
        exp = int(math.floor(math.log10(av)))
        mant = av / (10.0**exp)
        if round(mant, self.precision) >= 10.0:
            mant /= 10.0
            exp += 1
        mant_str = _trim_decimal_str(f"{mant:.{self.precision}f}")
        if exp == 0:
            return f"{sign}{mant_str}"
        exp_sup = str(exp).translate(_SUPERSCRIPTS)
        if mant_str == "1":
            return f"{sign}10{exp_sup}"
        return f"{sign}{mant_str}×10{exp_sup}"

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "sci", "precision": self.precision}

    def __repr__(self) -> str:
        return f"SciFormatter(precision={self.precision!r})"


class LogFormatter(SciFormatter):
    """Logarithmic tick formatter rendering powers of `base` cleanly."""

    def __init__(
        self,
        base: float = 10.0,
        labelOnlyBase: bool = False,
        minor_thresholds: tuple[float, float] | None = None,
        linthresh: float | None = None,
        precision: int = 1,
        tickrange: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(precision=precision)
        b = float(base)
        if not math.isfinite(b) or b <= 1.0:
            raise ValueError(f"LogFormatter base must be > 1, got {base!r}")
        self.base = b
        self.labelOnlyBase = bool(labelOnlyBase)
        self.minor_thresholds = minor_thresholds
        self.linthresh = float(linthresh) if linthresh is not None else None
        self.tickrange = tickrange
        self._numdec: float | None = None
        self._linear_fmt = AutoFormatter()

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        prev_numdec = self._numdec
        try:
            if self.minor_thresholds is not None:
                pos_vals = [
                    abs(float(v))
                    for v in values
                    if math.isfinite(float(v)) and abs(float(v)) > 0.0
                ]
                if len(pos_vals) >= 2:
                    lo = min(pos_vals)
                    hi = max(pos_vals)
                    self._numdec = (
                        math.log(hi, self.base) - math.log(lo, self.base)
                        if hi > lo
                        else 0.0
                    )
                else:
                    self._numdec = 0.0
            return [self.format_data(float(v), pos=i) for i, v in enumerate(values)]
        finally:
            self._numdec = prev_numdec

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if self.tickrange is not None:
            r0, r1 = float(self.tickrange[0]), float(self.tickrange[1])
            lo, hi = (r0, r1) if r0 <= r1 else (r1, r0)
            if v < lo - 1e-12 or v > hi + 1e-12:
                return ""
        if self.linthresh is not None and abs(v) < self.linthresh - 1e-12:
            return self._linear_fmt.format_data(v, pos=pos)
        if abs(v) < 1e-15:
            return "" if (self.labelOnlyBase and self.linthresh is None) else "0"
        sign = "-" if v < 0.0 else ""
        av = abs(v)
        exp = math.log(av, self.base)
        nearest = round(exp)
        is_decade = abs(exp - nearest) < 1e-6
        if is_decade:
            if nearest == 0:
                return f"{sign}1"
            base_str = _trim_decimal_str(f"{self.base:g}")
            exp_sup = str(int(nearest)).translate(_SUPERSCRIPTS)
            return f"{sign}{base_str}{exp_sup}"
        if self.labelOnlyBase:
            return ""
        if self.minor_thresholds is not None:
            t_all, t_few = (
                float(self.minor_thresholds[0]),
                float(self.minor_thresholds[1]),
            )
            if t_all <= 0.0 and t_few <= 0.0:
                return ""
            if self._numdec is not None:
                if self._numdec > t_all:
                    return ""
                if self._numdec > t_few:
                    floor_exp = math.floor(exp + 1e-9)
                    mant = av / (self.base**floor_exp)
                    nearest_m = round(mant)
                    if abs(mant - nearest_m) > 1e-6:
                        return ""
                    allowed = (2, 5) if self.base == 10.0 else (2,)
                    if nearest_m not in allowed:
                        return ""
            elif t_all <= 0.0:
                return ""
        if self.base == 10.0:
            return super().format_data(v, pos=pos)
        return self._linear_fmt.format_data(v, pos=pos)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        if (
            self.base != 10.0
            or self.labelOnlyBase
            or self.minor_thresholds is not None
            or self.linthresh is not None
            or self.tickrange is not None
        ):
            return None
        return super().to_plotato_spec()

    def __repr__(self) -> str:
        return (
            f"LogFormatter(base={self.base!r}, labelOnlyBase={self.labelOnlyBase!r}, "
            f"precision={self.precision!r})"
        )


class SigFigFormatter(BaseFormatter):
    """UltraPlot-style significant-figure numeric formatter with optional rounding `base`."""

    def __init__(
        self,
        sigfig: int = 3,
        zerotrim: bool = True,
        base: float = 1.0,
    ) -> None:
        sf = int(sigfig)
        if sf < 1:
            raise ValueError(f"sigfig must be >= 1, got {sigfig!r}")
        b = float(base)
        if not math.isfinite(b) or b <= 0.0:
            raise ValueError(f"base must be finite and > 0, got {base!r}")
        self.sigfig = sf
        self.zerotrim = bool(zerotrim)
        self.base = b

    @staticmethod
    def _decimal_place(x: float) -> int:
        if x == 0.0:
            return 0
        return -int(math.floor(math.log10(abs(x))))

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-15:
            return "0"
        digits = self._decimal_place(v) + self.sigfig - 1
        scale = self.base * (10.0 ** (-digits))
        rounded = scale * round(v / scale)
        precision = max(0, digits) + max(0, self._decimal_place(self.base))
        text = f"{rounded:.{precision}f}"
        if self.zerotrim:
            text = _trim_decimal_str(text)
        if text == "-0":
            text = "0"
        return text

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {
            "kind": "sigfig",
            "sigfig": self.sigfig,
            "base": self.base,
            "zerotrim": self.zerotrim,
        }

    def __repr__(self) -> str:
        return f"SigFigFormatter(sigfig={self.sigfig!r}, base={self.base!r})"


class FracFormatter(BaseFormatter):
    """Rational multiple formatter (defaulting to multiples of ``π``)."""

    def __init__(
        self,
        symbol: str = "\\pi",
        number: float = float(np.pi),
        denom_limit: int = 12,
    ) -> None:
        num = float(number)
        if not math.isfinite(num) or num == 0.0:
            raise ValueError(f"number must be finite and non-zero, got {number!r}")
        self.symbol = str(symbol)
        self.number = num
        self.denom_limit = max(1, int(denom_limit))
        self._fallback = AutoFormatter()

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-12:
            return "0"
        ratio = v / self.number
        frac = Fraction(ratio).limit_denominator(self.denom_limit)
        if abs(ratio - float(frac)) > 1e-5 * max(1.0, abs(ratio)):
            return self._fallback.format_data(v, pos=pos)
        p, q = frac.numerator, frac.denominator
        if p == 0:
            return "0"
        sym_map = {
            "\\pi": "π",
            r"\pi": "π",
            "\\tau": "τ",
            r"\tau": "τ",
        }
        sym = sym_map.get(self.symbol, self.symbol)
        sign = "-" if p < 0 else ""
        ap = abs(p)
        num_str = sym if (ap == 1 and sym) else f"{ap}{sym}"
        return f"{sign}{num_str}" if q == 1 else f"{sign}{num_str}/{q}"

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "frac", "symbol": self.symbol, "number": self.number}

    def __repr__(self) -> str:
        return f"FracFormatter(symbol={self.symbol!r}, number={self.number!r})"


def _format_dms(abs_deg: float) -> str:
    d = int(math.floor(abs_deg + 1e-12))
    rem_m = max(0.0, (abs_deg - d) * 60.0)
    m = int(math.floor(rem_m + 1e-10))
    s = int(round((rem_m - m) * 60.0))
    if s >= 60:
        s -= 60
        m += 1
    if m >= 60:
        m -= 60
        d += 1
    if s == 0 and m == 0:
        return f"{d}°"
    if s == 0:
        return f"{d}°{m:02d}'"
    return f"{d}°{m:02d}'{s:02d}\""


class DegreeFormatter(BaseFormatter):
    """Geographic degree formatter with optional degrees-minutes-seconds (`dms=True`)."""

    def __init__(self, dms: bool = False) -> None:
        self.dms = bool(dms)
        self._num = AutoFormatter()

    def _format_mag(self, abs_deg: float) -> str:
        if self.dms:
            return _format_dms(abs_deg)
        return f"{self._num.format_data(abs_deg)}°"

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-12:
            return "0°"
        if self.dms:
            sign = "-" if v < 0.0 else ""
            return f"{sign}{_format_dms(abs(v))}"
        return f"{self._num.format_data(v)}°"

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "deg", "dms": self.dms}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(dms={self.dms!r})"


class LongitudeFormatter(DegreeFormatter):
    """Geographic longitude formatter appending `E`/`W` hemispheres."""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return "dmslon" if self.dms else "lon"

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        # Normalize to [-180, 180] preserving +180
        wrapped = ((v + 180.0) % 360.0) - 180.0
        if abs(v - 180.0) < 1e-9 or abs(v + 180.0) < 1e-9:
            return f"{self._format_mag(180.0)}"
        if abs(wrapped) < 1e-12:
            return "0°"
        hemi = "E" if wrapped > 0.0 else "W"
        return f"{self._format_mag(abs(wrapped))}{hemi}"


class LatitudeFormatter(DegreeFormatter):
    """Geographic latitude formatter appending `N`/`S` hemispheres."""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return "dmslat" if self.dms else "lat"

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-12:
            return "0°"
        hemi = "N" if v > 0.0 else "S"
        return f"{self._format_mag(abs(v))}{hemi}"


class IndexFormatter(BaseFormatter):
    """Lookup formatter mapping integer positions to string `labels`."""

    def __init__(self, labels: Sequence[Any]) -> None:
        self.labels = [str(lbl) for lbl in labels]

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        idx = int(round(v))
        if abs(v - idx) < 1e-6 and 0 <= idx < len(self.labels):
            return self.labels[idx]
        return ""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "fixed", "labels": list(self.labels)}

    def __repr__(self) -> str:
        return f"IndexFormatter({self.labels!r})"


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
    except Exception:
        return None


def _is_cftime_obj(obj: Any) -> bool:
    """Return True if `obj` is a `cftime.datetime`-like object (not stdlib datetime/date)."""
    if obj is None or isinstance(
        obj, (bool, int, float, str, bytes, _dt.date, _dt.datetime, np.datetime64)
    ):
        return False
    if obj is np.ma.masked:
        return False
    mod = getattr(type(obj), "__module__", "")
    if mod.startswith("cftime"):
        return hasattr(obj, "year") and hasattr(obj, "month") and hasattr(obj, "day")
    return (
        hasattr(obj, "calendar")
        and hasattr(obj, "year")
        and hasattr(obj, "month")
        and hasattr(obj, "day")
        and hasattr(obj, "strftime")
    )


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
    """Unix-seconds datetime tick formatter with optional `strftime` format and timezone offset."""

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
        dt_obj = self._to_datetime(val)
        if dt_obj is None:
            return ""
        eff_fmt = (
            self.fmt if self.fmt is not None else self._adaptive_single_fmt(dt_obj)
        )
        return dt_obj.strftime(eff_fmt)

    def format_ticks(self, values: Sequence[float]) -> list[str]:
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
    """Concise calendar-aware Unix-seconds datetime tick formatter."""

    def __init__(self, *, tz_offset_secs: int = 0) -> None:
        super().__init__(fmt=None, tz_offset_secs=tz_offset_secs)

    def format_data(self, val: float, pos: int | None = None) -> str:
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
        return {
            "kind": "datetime",
            "format": None,
            "tz_offset_secs": int(self.tz_offset_secs),
        }

    def __repr__(self) -> str:
        return f"ConciseDateFormatter(tz_offset_secs={self.tz_offset_secs!r})"


class CFDatetimeFormatter(BaseFormatter):
    """CF-convention numeric datetime formatter supporting `cftime` calendars and stdlib `datetime`."""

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
                except Exception:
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


def _pick_best_tick_candidates(
    candidates: Sequence[list[Any]],
    target_ticks: int,
) -> list[Any]:
    """Pick the candidate tick list whose length best matches `target_ticks`."""
    best: list[Any] = []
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
            best = ticks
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
) -> Any:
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


def compute_datetime_axis_ticks(
    raw_values: Any,
    numeric_values: np.ndarray,
    *,
    target_ticks: int = 6,
    fmt: str | None = None,
) -> tuple[list[float], list[str], float]:
    """Compute human-readable tick positions, concise labels, and recommended rotation for datetime axes.

    Supports:
    - `cftime.datetime` arrays across all calendars (`standard`, `gregorian`, `proleptic_gregorian`,
      `noleap`, `365_day`, `all_leap`, `366_day`, `360_day`, `julian`), including `xarray.CFTimeIndex`.
    - `numpy.datetime64` arrays (including `pandas.DatetimeIndex` and `xarray.DataArray`).
    - Python `datetime.datetime` and `datetime.date` arrays.

    Returns `(tick_positions, tick_labels, recommended_rotation_deg)` where `tick_positions`
    lie in the exact coordinate space of `numeric_values` and `recommended_rotation_deg` is
    `0.0` for short labels (e.g. `"2000"`, `"2002"`) or `30.0`/`45.0` when longer labels would
    collide horizontally.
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
    cftime_cls: Any = None
    cftime_mod: Any = None
    raw_dts: list[Any] = []

    if np.issubdtype(raw_arr.dtype, np.datetime64):
        try:
            obj_arr = raw_arr.astype("datetime64[us]").astype(object)
            raw_dts = [
                item if isinstance(item, _dt.datetime) else None for item in obj_arr
            ]
        except Exception:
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
                    py_dt = (
                        item.to_pydatetime() if hasattr(item, "to_pydatetime") else item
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
    pairs: list[tuple[Any, float]] = []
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

    def _dt_to_num(dt_obj: Any) -> float:
        return _clean_float(
            num_at_start + _dt_diff_days(dt_obj, t_start) * units_per_day
        )

    tick_dts: list[Any] = []
    auto_fmt: str

    if total_days >= 360.0 * 3.0:
        # Multi-year span -> clean year ticks on Jan 1
        auto_fmt = "%Y"
        span_years = max(1.0, float(t_end.year - t_start.year))
        candidates: list[list[Any]] = []
        for step in _generate_year_steps(span_years):
            y0 = (t_start.year // step) * step
            cand: list[Any] = []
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


class NullFormatter(BaseFormatter):
    """Formatter returning empty strings for all ticks."""

    def format_data(self, val: float, pos: int | None = None) -> str:
        return ""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {"kind": "null"}


class PercentFormatter(BaseFormatter):
    """Percentage tick formatter scaling values by `100 / xmax`."""

    def __init__(
        self,
        xmax: float = 100.0,
        decimals: int | None = None,
        symbol: str = "%",
    ) -> None:
        xm = float(xmax)
        if not math.isfinite(xm) or xm == 0.0:
            raise ValueError(f"xmax must be finite and non-zero, got {xmax!r}")
        self.xmax = xm
        self.decimals = int(decimals) if decimals is not None else None
        self.symbol = str(symbol)
        self._auto = AutoFormatter(precision=self.decimals)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        return {
            "kind": "percent",
            "xmax": self.xmax,
            "decimals": self.decimals,
            "symbol": self.symbol,
        }

    def format_data(self, val: float, pos: int | None = None) -> str:
        v = float(val)
        if not math.isfinite(v):
            return ""
        pct = 100.0 * v / self.xmax
        return f"{self._auto.format_data(pct)}{self.symbol}"


class FuncFormatter(BaseFormatter):
    """Matplotlib-compatible tick formatter wrapping a callable ``func(x, pos)`` or ``func(x)``."""

    def __init__(self, func: Callable[..., str]) -> None:
        if not callable(func):
            raise TypeError(
                f"FuncFormatter expects a callable, got {type(func).__name__}"
            )
        self.func = func

    def format_data(self, val: float, pos: int | None = None) -> str:
        try:
            return str(self.func(val, pos))
        except TypeError:
            return str(self.func(val))

    def __repr__(self) -> str:
        name = getattr(self.func, "__name__", repr(self.func))
        return f"FuncFormatter({name})"


_CallableFormatter = FuncFormatter


class _TemplateFormatter(BaseFormatter):
    def __init__(self, template: str) -> None:
        self.template = template

    def format_data(self, val: float, pos: int | None = None) -> str:
        if "%" in self.template:
            return self.template % val
        return self.template.format(val, pos=pos)


_FORMATTER_KEYS = frozenset(
    {
        "auto",
        "",
        "null",
        "none",
        "simple",
        "sci",
        "scientific",
        "log",
        "logformatter",
        "logformatterscinotation",
        "logit",
        "sigfig",
        "frac",
        "pi",
        "e",
        "tau",
        "deg",
        "degree",
        "degrees",
        "dms",
        "lon",
        "longitude",
        "deglon",
        "dmslon",
        "lat",
        "latitude",
        "deglat",
        "dmslat",
        "discreteminor",
        "index",
        "date",
        "datetime",
        "concise",
        "concisedate",
        "cf",
        "cfdatetime",
        "%",
        "percent",
        "pct",
    }
)


def _construct_formatter(
    cls: type[BaseFormatter], *f_args: Any, **f_kwargs: Any
) -> BaseFormatter:
    try:
        return cls(*f_args, **f_kwargs)
    except TypeError:
        if "tickrange" in f_kwargs:
            trimmed = dict(f_kwargs)
            trimmed.pop("tickrange", None)
            return cls(*f_args, **trimmed)
        raise


def Formatter(spec: Any, *args: Any, **kwargs: Any) -> BaseFormatter:
    """Factory returning a Plotato `BaseFormatter` from a name, tuple, format string, sequence, or callable."""
    if isinstance(spec, BaseFormatter):
        return spec
    if spec is None or spec is True:
        return _construct_formatter(AutoFormatter, *args, **kwargs)
    if spec is False:
        return NullFormatter()
    if (
        isinstance(spec, (tuple, list))
        and len(spec) >= 1
        and (
            (isinstance(spec[0], str) and spec[0].strip().lower() in _FORMATTER_KEYS)
            or not all(isinstance(item, str) for item in spec)
            or isinstance(spec[0], (BaseFormatter, bool))
            or callable(spec[0])
            or spec[0] is None
        )
    ):
        return Formatter(spec[0], *spec[1:], *args, **kwargs)
    if isinstance(spec, (Sequence, np.ndarray)) and not isinstance(spec, (str, bytes)):
        return IndexFormatter(spec)
    if callable(spec):
        return _CallableFormatter(spec)
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ("auto", ""):
            return _construct_formatter(AutoFormatter, *args, **kwargs)
        if key in ("null", "none"):
            return NullFormatter()
        if key == "simple":
            return _construct_formatter(SimpleFormatter, *args, **kwargs)
        if key in ("sci", "scientific"):
            return _construct_formatter(SciFormatter, *args, **kwargs)
        if key in ("log", "logformatter", "logformatterscinotation"):
            return _construct_formatter(LogFormatter, *args, **kwargs)
        if key == "logit":
            return _construct_formatter(AutoFormatter, *args, **kwargs)
        if key == "sigfig":
            return _construct_formatter(SigFigFormatter, *args, **kwargs)
        if key in ("frac", "pi"):
            return _construct_formatter(FracFormatter, *args, **kwargs)
        if key == "e":
            kwargs.setdefault("symbol", "e")
            kwargs.setdefault("number", math.e)
            return _construct_formatter(FracFormatter, *args, **kwargs)
        if key == "tau":
            kwargs.setdefault("symbol", "τ")
            kwargs.setdefault("number", math.tau)
            return _construct_formatter(FracFormatter, *args, **kwargs)
        if key in ("deg", "degree", "degrees"):
            return _construct_formatter(DegreeFormatter, *args, **kwargs)
        if key == "dms":
            kwargs.setdefault("dms", True)
            return _construct_formatter(DegreeFormatter, *args, **kwargs)
        if key in ("lon", "longitude", "deglon"):
            return _construct_formatter(LongitudeFormatter, *args, **kwargs)
        if key == "dmslon":
            kwargs.setdefault("dms", True)
            return _construct_formatter(LongitudeFormatter, *args, **kwargs)
        if key in ("lat", "latitude", "deglat"):
            return _construct_formatter(LatitudeFormatter, *args, **kwargs)
        if key == "dmslat":
            kwargs.setdefault("dms", True)
            return _construct_formatter(LatitudeFormatter, *args, **kwargs)
        if key == "discreteminor":
            return _construct_formatter(AutoFormatter, *args, **kwargs)
        if key == "index":
            return _construct_formatter(IndexFormatter, *args, **kwargs)
        if key in ("concise", "concisedate"):
            return _construct_formatter(ConciseDateFormatter, *args, **kwargs)
        if key in ("date", "datetime", "cf", "cfdatetime"):
            return _construct_formatter(CFDatetimeFormatter, *args, **kwargs)
        if key in ("%", "percent", "pct"):
            return _construct_formatter(PercentFormatter, *args, **kwargs)
        if _is_strftime_format(spec):
            return _construct_formatter(DateFormatter, spec, *args, **kwargs)
        if "%" in spec or "{" in spec:
            return _TemplateFormatter(spec)
        raise ValueError(f"Unknown formatter specification: {spec!r}")
    raise TypeError(f"Unsupported formatter specification type: {type(spec).__name__}")


__all__ = [
    "BaseLocator",
    "AutoLocator",
    "MaxNLocator",
    "MultipleLocator",
    "DiscreteLocator",
    "FixedLocator",
    "LinearLocator",
    "LogLocator",
    "NullLocator",
    "IndexLocator",
    "DegreeLocator",
    "LongitudeLocator",
    "LatitudeLocator",
    "DateLocator",
    "CFDatetimeLocator",
    "AutoCFDatetimeLocator",
    "Locator",
    "BaseFormatter",
    "AutoFormatter",
    "SimpleFormatter",
    "SciFormatter",
    "LogFormatter",
    "SigFigFormatter",
    "FracFormatter",
    "DegreeFormatter",
    "LongitudeFormatter",
    "LatitudeFormatter",
    "IndexFormatter",
    "DateFormatter",
    "ConciseDateFormatter",
    "CFDatetimeFormatter",
    "compute_datetime_axis_ticks",
    "NullFormatter",
    "PercentFormatter",
    "FuncFormatter",
    "Formatter",
]
