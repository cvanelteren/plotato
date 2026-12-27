"""Base and linear/discrete tick locators for Plotato."""

from __future__ import annotations

import math
from collections.abc import Sequence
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
    """Base callable tick locator: ``locator(vmin, vmax) -> list[float]``.

    Subclasses implement ``tick_values`` to compute tick positions across an
    axis data interval and optionally ``to_plotato_spec`` to serialize native
    locator configuration for the Rust renderer.
    """

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Compute tick positions spanning ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            Ordered tick locations in data coordinates.
        """
        raise NotImplementedError

    def __call__(self, vmin: float, vmax: float) -> list[float]:
        return self.tick_values(vmin, vmax)

    def to_plotato_ticks(self, vmin: float, vmax: float) -> list[float]:
        """Return concrete Plotato tick coordinates for ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            Evaluated tick locations in data coordinates.
        """
        return self.tick_values(vmin, vmax)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this locator to a native Plotato specification, or ``None``.

        Returns
        -------
        dict[str, Any], str, or None
            Native locator specification understood by Plotato's Rust engine,
            or ``None`` when ticks must be pre-evaluated in Python.
        """
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


_DEFAULT_MAXN_STEPS: tuple[float, ...] = (1.0, 2.0, 2.5, 5.0, 10.0)


class MaxNLocator(BaseLocator):
    """Wilkinson-style nice-number tick locator targeting at most ``nbins`` intervals.

    Parameters
    ----------
    nbins : int or str, default: 7
        Maximum target number of intervals (``"auto"`` resolves to ``7``). Must
        be ``>= 1``.
    steps : Sequence[float], optional
        Positive candidate step mantissas (defaults to ``(1.0, 2.0, 2.5, 5.0, 10.0)``).
    integer : bool, default: False
        If ``True``, restrict tick positions to integers whenever the interval
        contains at least ``min_n_ticks`` integers.
    symmetric : bool, default: False
        If ``True``, symmetrize ``[vmin, vmax]`` around zero before selecting
        tick locations.
    prune : {"lower", "upper", "both"}, optional
        Optionally drop the lowest, highest, or both boundary ticks to avoid
        label collisions in shared-axis grids.
    min_n_ticks : int, default: 2
        Minimum number of ticks to return when possible.

    Raises
    ------
    ValueError
        If ``nbins < 1`` or ``prune`` is unrecognized.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 10.0, 120)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(x, np.sin(x) * np.exp(-0.15 * x))
    >>> ax.format(xlocator=plt.MaxNLocator(nbins=5, integer=True), xlabel="Cycle ($n$)", ylabel="Response ($y$)")
    >>> svg = fig.to_svg()
    """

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
        """Compute up to ``nbins + 1`` nice-number tick locations across ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            Ordered tick locations satisfying step, integer, and pruning rules.
        """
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
        """Serialize standard ``MaxNLocator`` settings to a native Plotato spec.

        Returns
        -------
        dict[str, Any] or None
            ``{"kind": "maxn", "nbins": self.nbins}`` when using default step
            and pruning options, otherwise ``None``.
        """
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
    """Default automatic nice-number tick locator.

    Parameters
    ----------
    nbins : int, default: 7
        Maximum target number of intervals between major ticks.
    """

    def __init__(self, nbins: int = 7) -> None:
        super().__init__(nbins=nbins)

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this automatic locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            ``{"kind": "auto"}`` for the default ``nbins=7``, or
            ``{"kind": "maxn", "nbins": self.nbins}`` otherwise.
        """
        if self.nbins != 7:
            return {"kind": "maxn", "nbins": int(self.nbins)}
        return {"kind": "auto"}


class MultipleLocator(BaseLocator):
    """Place ticks at integer multiples of ``base`` shifted by ``offset``.

    Parameters
    ----------
    base : float, default: 1.0
        Strictly positive finite tick spacing interval.
    offset : float, default: 0.0
        Constant phase offset added to every integer multiple of ``base``.

    Raises
    ------
    ValueError
        If ``base`` is non-finite or ``<= 0``.
    """

    def __init__(self, base: float = 1.0, offset: float = 0.0) -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 0.0:
            raise ValueError(
                f"MultipleLocator base must be finite and > 0, got {base!r}"
            )
        self.base = b
        self.offset = float(offset)

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Return all ``offset + k * base`` values inside ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            Ordered multiples falling inside ``[vmin, vmax]``.
        """
        lo, hi = _normalize_bounds(vmin, vmax)
        eps = self.base * 1e-9
        k0 = math.ceil((lo - self.offset - eps) / self.base)
        k1 = math.floor((hi - self.offset + eps) / self.base)
        return [_clean_float(self.offset + k * self.base) for k in range(k0, k1 + 1)]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this multiple locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "multiple", "base": self.base, "offset": self.offset}``.
        """
        return {"kind": "multiple", "base": self.base, "offset": self.offset}

    def __repr__(self) -> str:
        return f"MultipleLocator(base={self.base!r}, offset={self.offset!r})"


class DiscreteLocator(BaseLocator):
    """UltraPlot-style discrete tick locator with nice index subsampling and zero alignment.

    Parameters
    ----------
    values : Sequence[float] or numpy.ndarray, default: ()
        Explicit candidate tick coordinates (for example discrete colorbar
        boundaries or categorical indices).
    nbins : int, optional
        Maximum target number of intervals when subsampling dense ``values``.
        When ``None``, all in-range ``values`` are returned verbatim.
    minor : bool, default: False
        If ``True``, divide the chosen subsample stride by a clean divisor
        (``4``, ``3``, or ``2``) for minor-tick placement.
    steps : Sequence[int], default: (1, 2, 3, 4, 5, 6, 8, 10)
        Allowed integer index-subsampling mantissas in ``[1, 10]``.
    min_n_ticks : int, default: 2
        Minimum number of ticks to preserve when subsampling.
    """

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
        """Filter and optionally subsample ``values`` within ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            Selected subset of ``values`` lying within ``[vmin, vmax]``.
        """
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
        """Serialize this discrete locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            ``{"kind": "fixed", "values": ...}`` when ``nbins is None``, or
            ``{"kind": "discrete", "values": ..., "nbins": ...}`` otherwise.
        """
        if self.nbins is None:
            return {"kind": "fixed", "values": list(self.values)}
        return {"kind": "discrete", "values": list(self.values), "nbins": self.nbins}

    def __repr__(self) -> str:
        return f"DiscreteLocator({self.values!r}, nbins={self.nbins!r})"


FixedLocator = DiscreteLocator


class LinearLocator(BaseLocator):
    """Place exactly ``numticks`` evenly spaced ticks across ``[vmin, vmax]``.

    Parameters
    ----------
    numticks : int, default: 5
        Exact number of evenly spaced ticks to generate (must be ``>= 1``).

    Raises
    ------
    ValueError
        If ``numticks < 1``.
    """

    def __init__(self, numticks: int = 5) -> None:
        n = int(numticks)
        if n < 1:
            raise ValueError(f"numticks must be >= 1, got {numticks!r}")
        self.numticks = n

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        """Compute ``numticks`` linearly spaced tick locations across ``[vmin, vmax]``.

        Parameters
        ----------
        vmin : float
            Lower finite axis bound.
        vmax : float
            Upper finite axis bound.

        Returns
        -------
        list[float]
            List of ``numticks`` evenly spaced coordinates (or midpoint when
            ``numticks == 1``).
        """
        lo, hi = _normalize_bounds(vmin, vmax)
        if self.numticks == 1:
            return [_clean_float(0.5 * (lo + hi))]
        return [_clean_float(v) for v in np.linspace(lo, hi, self.numticks)]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this linear locator to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "linear", "numticks": self.numticks}``.
        """
        return {"kind": "linear", "numticks": self.numticks}

    def __repr__(self) -> str:
        return f"LinearLocator(numticks={self.numticks!r})"
