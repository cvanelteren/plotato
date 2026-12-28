"""Fractional, geographic degree, and index tick formatters."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from ._tickers_numeric_fmt import AutoFormatter, BaseFormatter


class FracFormatter(BaseFormatter):
    r"""Rational multiple formatter (defaulting to multiples of ``π``).

    Approximates ``val / number`` as a reduced fraction ``p / q`` with
    ``q <= denom_limit`` and formats values such as ``-π/2``, ``π``, or ``3π/4``.

    Parameters
    ----------
    symbol : str, default: "\\pi"
        Symbol string appended to the numerator (``"\\pi"`` renders ``"π"`` and
        ``"\\tau"`` renders ``"τ"``).
    number : float, default: numpy.pi
        Non-zero finite unit constant divided out of tick values.
    denom_limit : int, default: 12
        Maximum allowed fraction denominator before falling back to
        ``AutoFormatter``.

    Raises
    ------
    ValueError
        If ``number`` is non-finite or zero.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> theta = np.linspace(-np.pi, np.pi, 160)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> ax.plot(theta, np.cos(theta), label="cos")
    >>> ax.format(xlocator=plt.MultipleLocator(np.pi / 2.0), xformatter=plt.FracFormatter(), xlabel=r"Phase ($\theta$, rad)", ylabel="Amplitude ($A$)")
    >>> svg = fig.to_svg()
    """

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
        """Format ``val`` as a reduced rational multiple of ``number``.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format.
        pos : int, optional
            Tick index passed to the fallback formatter when irrational.

        Returns
        -------
        str
            Rational multiple string (for example ``"π/2"``) or fallback decimal.
        """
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
        """Serialize this rational multiple formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "frac", "symbol": self.symbol, "number": self.number}``.
        """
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
    """Geographic degree formatter with optional degrees-minutes-seconds (``dms=True``).

    Parameters
    ----------
    dms : bool, default: False
        If ``True``, render angles as degrees, minutes, and seconds
        (for example ``45°30'``) instead of decimal degrees (``45.5°``).
    """

    def __init__(self, dms: bool = False) -> None:
        self.dms = bool(dms)
        self._num = AutoFormatter()

    def _format_mag(self, abs_deg: float) -> str:
        if self.dms:
            return _format_dms(abs_deg)
        return f"{self._num.format_data(abs_deg)}°"

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Format an angle ``val`` in decimal degrees or degrees-minutes-seconds.

        Parameters
        ----------
        val : float
            Angle value in degrees.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Formatted degree string (or ``""`` if non-finite).
        """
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
        """Serialize this degree formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "deg", "dms": self.dms}``.
        """
        return {"kind": "deg", "dms": self.dms}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(dms={self.dms!r})"


class LongitudeFormatter(DegreeFormatter):
    """Geographic longitude formatter appending ``E`` / ``W`` hemisphere suffixes."""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this longitude formatter to ``"lon"`` or ``"dmslon"``.

        Returns
        -------
        str
            ``"dmslon"`` when ``self.dms`` is ``True``, otherwise ``"lon"``.
        """
        return "dmslon" if self.dms else "lon"

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Format longitude ``val`` wrapped to ``[-180, 180]`` with ``E``/``W`` suffix.

        Parameters
        ----------
        val : float
            Longitude coordinate in degrees.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Formatted longitude string (for example ``"120°W"`` or ``"0°"``).
        """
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
    """Geographic latitude formatter appending ``N`` / ``S`` hemisphere suffixes."""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this latitude formatter to ``"lat"`` or ``"dmslat"``.

        Returns
        -------
        str
            ``"dmslat"`` when ``self.dms`` is ``True``, otherwise ``"lat"``.
        """
        return "dmslat" if self.dms else "lat"

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Format latitude ``val`` in degrees with ``N``/``S`` suffix.

        Parameters
        ----------
        val : float
            Latitude coordinate in degrees.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Formatted latitude string (for example ``"35°N"`` or ``"0°"``).
        """
        v = float(val)
        if not math.isfinite(v):
            return ""
        if abs(v) < 1e-12:
            return "0°"
        hemi = "N" if v > 0.0 else "S"
        return f"{self._format_mag(abs(v))}{hemi}"


class IndexFormatter(BaseFormatter):
    """Lookup formatter mapping integer positions to string ``labels``.

    Parameters
    ----------
    labels : Sequence[object]
        Ordered sequence of labels (converted to ``str``) indexed by rounded
        integer tick coordinates ``0, 1, ..., len(labels) - 1``.
    """

    def __init__(self, labels: Sequence[object]) -> None:
        self.labels = [str(lbl) for lbl in labels]

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Return ``labels[int(val)]`` for in-range integer tick positions.

        Parameters
        ----------
        val : float
            Tick coordinate (returns ``""`` if non-integer or out of bounds).
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Matching label from ``labels`` or ``""``.
        """
        v = float(val)
        if not math.isfinite(v):
            return ""
        idx = int(round(v))
        if abs(v - idx) < 1e-6 and 0 <= idx < len(self.labels):
            return self.labels[idx]
        return ""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this index formatter to a native Plotato fixed-label spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "fixed", "labels": list(self.labels)}``.
        """
        return {"kind": "fixed", "labels": list(self.labels)}

    def __repr__(self) -> str:
        return f"IndexFormatter({self.labels!r})"
