"""Base and numeric/scientific/logarithmic tick formatters."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ._tickers_linear import _SUPERSCRIPTS

# ----------------------------------------------------------------------
# Formatters
# ----------------------------------------------------------------------


def _trim_decimal_str(s: str) -> str:
    if "." in s and "e" not in s and "E" not in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "-0.0", "") else s


class BaseFormatter:
    """Base callable tick formatter: ``formatter(val, pos=None) -> str``.

    Subclasses implement ``format_data`` to convert numeric tick values into
    rendered tick labels and optionally ``to_plotato_spec`` for native Rust
    formatting.
    """

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Format a single tick value ``val`` into a display label string.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format.
        pos : int, optional
            Zero-based tick index along the axis, if available.

        Returns
        -------
        str
            Formatted tick label string.
        """
        raise NotImplementedError

    def __call__(self, val: float, pos: int | None = None) -> str:
        return self.format_data(val, pos=pos)

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        """Format a sequence of tick coordinates into corresponding label strings.

        Parameters
        ----------
        values : Sequence[float]
            Ordered tick coordinates along an axis.

        Returns
        -------
        list[str]
            Formatted tick label string for each entry in ``values``.
        """
        return [self.format_data(float(v), pos=i) for i, v in enumerate(values)]

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this formatter to a native Plotato spec, or ``None``.

        Returns
        -------
        dict[str, Any], str, or None
            Native formatter specification for Plotato's Rust engine, or
            ``None`` when formatting must be evaluated in Python.
        """
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class AutoFormatter(BaseFormatter):
    """Clean general numeric formatter matching UltraPlot's ``AutoFormatter``.

    Parameters
    ----------
    zerotrim : bool, default: True
        If ``True``, strip redundant trailing fractional zeros (and trailing
        decimal point) from formatted numbers.
    precision : int, optional
        Fixed number of decimal places. When ``None``, switches automatically
        between compact general decimal and scientific notation.
    prefix : str, default: ""
        Literal prefix prepended to every formatted label (for example ``"$"``).
    suffix : str, default: ""
        Literal suffix appended to every formatted label (for example ``" K"``).
    """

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
        """Format ``val`` using automatic decimal or general notation.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Formatted string with optional ``prefix`` and ``suffix``, or ``""``
            for non-finite inputs.
        """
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
        """Serialize this automatic formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="auto"``, ``zerotrim``, ``prefix``,
            and ``suffix``.
        """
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
    """Plain decimal formatter without automatic scientific notation switching.

    Parameters
    ----------
    precision : int, optional
        Fixed number of decimal digits; defaults to up to 10 trimmed digits.
    zerotrim : bool, default: True
        If ``True``, strip trailing fractional zeros.
    prefix : str, default: ""
        Literal prefix prepended to each label.
    suffix : str, default: ""
        Literal suffix appended to each label.
    """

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
        """Format ``val`` as a plain fixed-point decimal string.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Decimal string with ``prefix``/``suffix``, or ``""`` if non-finite.
        """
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
        """Serialize this simple formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="simple"``, ``precision``,
            ``zerotrim``, ``prefix``, and ``suffix``.
        """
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
    """Scientific notation formatter rendering ``a×10ᵇ`` with Unicode superscripts.

    Parameters
    ----------
    precision : int, default: 1
        Number of fractional digits retained in the normalized mantissa
        (must be ``>= 0``).

    Raises
    ------
    ValueError
        If ``precision < 0``.
    """

    def __init__(self, precision: int = 1) -> None:
        p = int(precision)
        if p < 0:
            raise ValueError(f"precision must be >= 0, got {precision!r}")
        self.precision = p

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Format ``val`` in base-10 scientific notation with Unicode superscripts.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Scientific notation label (for example ``"2.5×10⁻³"`` or ``"10⁴"``).
        """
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
        """Serialize this scientific formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "sci", "precision": self.precision}``.
        """
        return {"kind": "sci", "precision": self.precision}

    def __repr__(self) -> str:
        return f"SciFormatter(precision={self.precision!r})"


class LogFormatter(SciFormatter):
    """Logarithmic tick formatter rendering powers of ``base`` cleanly.

    Parameters
    ----------
    base : float, default: 10.0
        Logarithm base (must be finite and ``> 1.0``).
    labelOnlyBase : bool, default: False
        If ``True``, suppress labels for non-integer powers of ``base``.
    minor_thresholds : tuple[float, float], optional
        Pair ``(t_all, t_few)`` of decade-span thresholds controlling when
        minor sub-decade ticks receive labels.
    linthresh : float, optional
        Threshold for symmetrical-log axes below which values use
        ``AutoFormatter`` linear formatting.
    precision : int, default: 1
        Mantissa decimal precision inherited by ``SciFormatter`` for non-decade
        base-10 ticks.
    tickrange : tuple[float, float], optional
        Optional inclusive ``(lo, hi)`` value range outside which tick labels
        are suppressed.
    **kwargs : Any
        Additional Matplotlib-compatible keyword arguments accepted and ignored.

    Raises
    ------
    ValueError
        If ``base`` is non-finite or ``<= 1.0``.
    """

    def __init__(
        self,
        base: float = 10.0,
        labelOnlyBase: bool = False,
        minor_thresholds: tuple[float, float] | None = None,
        linthresh: float | None = None,
        precision: int = 1,
        tickrange: tuple[float, float] | None = None,
        **kwargs: object,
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
        """Format all tick values with decade-span awareness for ``minor_thresholds``.

        Parameters
        ----------
        values : Sequence[float]
            Ordered tick coordinates along a logarithmic axis.

        Returns
        -------
        list[str]
            Formatted logarithmic tick labels (empty strings for suppressed
            minor ticks).
        """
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
        """Format a single logarithmic tick value according to base and thresholds.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format.
        pos : int, optional
            Tick index along the axis.

        Returns
        -------
        str
            Formatted power-of-``base`` label, linear label inside
            ``linthresh``, or ``""`` when suppressed.
        """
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
        """Serialize default base-10 ``LogFormatter`` settings to a native Plotato spec.

        Returns
        -------
        dict[str, Any] or None
            Native ``SciFormatter`` spec when all extended options are default,
            otherwise ``None``.
        """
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
    """UltraPlot-style significant-figure numeric formatter with optional rounding ``base``.

    Parameters
    ----------
    sigfig : int, default: 3
        Number of significant digits to preserve (must be ``>= 1``).
    zerotrim : bool, default: True
        If ``True``, strip trailing fractional zeros.
    base : float, default: 1.0
        Strictly positive finite rounding base applied to the least significant
        digit (for example ``base=5.0`` rounds to multiples of 5 at that place).

    Raises
    ------
    ValueError
        If ``sigfig < 1`` or ``base`` is non-finite or ``<= 0``.
    """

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
        """Format ``val`` rounded to ``sigfig`` significant figures.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Significant-figure formatted string, or ``""`` for non-finite inputs.
        """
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
        """Serialize this significant-figure formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="sigfig"``, ``sigfig``, ``base``, and
            ``zerotrim``.
        """
        return {
            "kind": "sigfig",
            "sigfig": self.sigfig,
            "base": self.base,
            "zerotrim": self.zerotrim,
        }

    def __repr__(self) -> str:
        return f"SigFigFormatter(sigfig={self.sigfig!r}, base={self.base!r})"
