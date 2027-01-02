"""Null, percent, callable, template formatters and Formatter factory."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from ._tickers_date_fmt import (
    CFDatetimeFormatter,
    ConciseDateFormatter,
    DateFormatter,
    _is_strftime_format,
)
from ._tickers_geo_fmt import (
    DegreeFormatter,
    FracFormatter,
    IndexFormatter,
    LatitudeFormatter,
    LongitudeFormatter,
)
from ._tickers_numeric_fmt import (
    AutoFormatter,
    BaseFormatter,
    LogFormatter,
    SciFormatter,
    SigFigFormatter,
    SimpleFormatter,
)


class NullFormatter(BaseFormatter):
    """Formatter returning empty strings for all ticks (hides tick labels)."""

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Return an empty string for every tick coordinate.

        Parameters
        ----------
        val : float
            Numeric tick coordinate (ignored).
        pos : int, optional
            Tick index (ignored).

        Returns
        -------
        str
            Always the empty string ``""``.
        """
        return ""

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        """Serialize this null formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "null"}``.
        """
        return {"kind": "null"}


class PercentFormatter(BaseFormatter):
    """Percentage tick formatter scaling values by ``100 / xmax``.

    Parameters
    ----------
    xmax : float, default: 100.0
        Non-zero finite data value representing 100% (use ``xmax=1.0`` for
        fractional proportions in ``[0, 1]``).
    decimals : int, optional
        Fixed number of fractional digits to display; automatic when ``None``.
    symbol : str, default: "%"
        Suffix appended after the scaled numeric percentage.

    Raises
    ------
    ValueError
        If ``xmax`` is non-finite or zero.
    """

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
        """Serialize this percentage formatter to a native Plotato spec.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="percent"``, ``xmax``, ``decimals``,
            and ``symbol``.
        """
        return {
            "kind": "percent",
            "xmax": self.xmax,
            "decimals": self.decimals,
            "symbol": self.symbol,
        }

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Scale ``val`` by ``100 / xmax`` and append ``symbol``.

        Parameters
        ----------
        val : float
            Numeric tick coordinate to format as a percentage.
        pos : int, optional
            Tick index (unused).

        Returns
        -------
        str
            Formatted percentage label (for example ``"75%"``) or ``""``.
        """
        v = float(val)
        if not math.isfinite(v):
            return ""
        pct = 100.0 * v / self.xmax
        return f"{self._auto.format_data(pct)}{self.symbol}"


class FuncFormatter(BaseFormatter):
    r"""Matplotlib-compatible tick formatter wrapping a callable ``func(x, pos)`` or ``func(x)``.

    Parameters
    ----------
    func : Callable[..., str]
        User-defined formatting function accepting ``(val, pos)`` or ``(val,)``
        and returning the formatted tick label string.

    Raises
    ------
    TypeError
        If ``func`` is not callable.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> wl_nm = np.linspace(400.0, 700.0, 120)
    >>> trans = np.exp(-((wl_nm - 532.0) / 38.0) ** 2)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(wl_nm, trans)
    >>> fmt = plt.FuncFormatter(lambda x, pos: f"{x:.0f} nm")
    >>> ax.format(xformatter=fmt, xlabel=r"Wavelength ($\lambda$)", ylabel="Transmission ($T$)")
    >>> svg = fig.to_svg()
    """

    def __init__(self, func: Callable[..., str]) -> None:
        if not callable(func):
            raise TypeError(
                f"FuncFormatter expects a callable, got {type(func).__name__}"
            )
        self.func = func

    def format_data(self, val: float, pos: int | None = None) -> str:
        """Invoke the wrapped callable on ``(val, pos)`` (falling back to ``(val,)``).

        Parameters
        ----------
        val : float
            Numeric tick coordinate passed to ``self.func``.
        pos : int, optional
            Tick index passed as the second argument when accepted.

        Returns
        -------
        str
            Stringified return value of ``self.func``.
        """
        try:
            return str(self.func(val, pos))
        except TypeError:
            return str(self.func(val))

    def __repr__(self) -> str:
        name = getattr(self.func, "__name__", repr(self.func))
        return f"FuncFormatter({name})"


_CallableFormatter = FuncFormatter


_BRACE_PERCENT_RE = re.compile(r"^\{(?:x|0)?:(?:\.(\d+))?%\}$")


class _TemplateFormatter(BaseFormatter):
    def __init__(self, template: str) -> None:
        self.template = template

    def to_plotato_spec(self) -> dict[str, Any] | str | None:
        match = _BRACE_PERCENT_RE.match(self.template)
        if match is not None:
            dec_str = match.group(1)
            decimals = int(dec_str) if dec_str is not None else 6
            return {
                "kind": "percent",
                "xmax": 1.0,
                "decimals": decimals,
                "symbol": "%",
            }
        return None

    def format_data(self, val: float, pos: int | None = None) -> str:
        if "{" in self.template and "}" in self.template:
            return self.template.format(val, x=val, pos=pos)
        if "%" in self.template:
            return self.template % val
        return self.template.format(val, x=val, pos=pos)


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
    cls: type[BaseFormatter], *f_args: object, **f_kwargs: object
) -> BaseFormatter:
    try:
        return cls(*f_args, **f_kwargs)
    except TypeError:
        if "tickrange" in f_kwargs:
            trimmed = dict(f_kwargs)
            trimmed.pop("tickrange", None)
            return cls(*f_args, **trimmed)
        raise


def Formatter(spec: object, *args: object, **kwargs: object) -> BaseFormatter:
    """Factory returning a Plotato ``BaseFormatter`` from a name, tuple, format string, sequence, or callable.

    Parameters
    ----------
    spec : str, bool, Sequence[str], tuple, Callable, BaseFormatter, or None
        Formatter specification: ``None``/``True``/``"auto"`` for
        ``AutoFormatter``, ``False``/``"null"``/``"none"`` for ``NullFormatter``,
        a named formatter (``"simple"``, ``"sci"``, ``"log"``, ``"sigfig"``,
        ``"frac"``, ``"pi"``, ``"e"``, ``"tau"``, ``"deg"``, ``"dms"``,
        ``"lon"``, ``"dmslon"``, ``"lat"``, ``"dmslat"``, ``"index"``,
        ``"concise"``, ``"date"``, ``"cfdatetime"``, ``"%"``/``"percent"``), a
        ``strftime`` pattern (for example ``"%Y-%m"``), a ``%`` or ``{}`` format
        template string, a sequence of string labels for ``IndexFormatter``, a
        callable for ``FuncFormatter``, a tuple ``(name, *params)``, or an
        existing ``BaseFormatter`` instance.
    *args : Any
        Positional arguments forwarded to the resolved formatter class.
    **kwargs : Any
        Keyword arguments forwarded to the resolved formatter class.

    Returns
    -------
    BaseFormatter
        Instantiated or passed-through tick formatter.

    Raises
    ------
    ValueError
        If ``spec`` is an unrecognized string formatter specification.
    TypeError
        If ``spec`` has an unsupported type.
    """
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
        return IndexFormatter(spec.tolist() if isinstance(spec, np.ndarray) else spec)
    if callable(spec):
        return _CallableFormatter(cast(Any, spec))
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
        if "{" in spec and "}" in spec:
            return _TemplateFormatter(spec)
        if _is_strftime_format(spec):
            return _construct_formatter(DateFormatter, spec, *args, **kwargs)
        if "%" in spec or "{" in spec:
            return _TemplateFormatter(spec)
        raise ValueError(f"Unknown formatter specification: {spec!r}")
    raise TypeError(f"Unsupported formatter specification type: {type(spec).__name__}")
