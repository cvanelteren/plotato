"""Core linear, logarithmic, symlog, asinh, logit, and power axis scale descriptors."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any
from ._typing import ArrayLike, NumericScalar

import numpy as np


def _apply_array_or_scalar(
    x: NumericScalar | ArrayLike, fn: Callable[[np.ndarray], np.ndarray]
) -> object:
    is_scalar = np.isscalar(x)
    res = fn(np.asarray(x, dtype=np.float64))
    return float(res.item()) if is_scalar else res


class BaseScale:
    """Base descriptor for axis coordinate transformations.

    Subclasses implement ``forward`` (data coordinates to display-scaled
    coordinates), ``inverse`` (display-scaled coordinates back to data
    coordinates), and ``to_plotato_spec`` for Rust engine serialization.
    """

    kind: str = "linear"
    name: str = "linear"

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Transform data coordinates ``x`` into axis-scale space.

        Parameters
        ----------
        x : float or array-like of float
            Scalar or array of data-space values to transform.

        Returns
        -------
        float or numpy.ndarray
            Transformed coordinate(s) in scale space (identity for ``BaseScale``).
        """
        return _apply_array_or_scalar(x, lambda a: a)

    def inverse(self, y: ArrayLike) -> Any:
        """Transform scaled coordinates ``y`` back into data space.

        Parameters
        ----------
        y : float or array-like of float
            Scalar or array of scale-space values to invert.

        Returns
        -------
        float or numpy.ndarray
            Recovered data-space coordinate(s) (identity for ``BaseScale``).
        """
        return _apply_array_or_scalar(y, lambda a: a)

    def to_plotato_spec(self) -> str | dict[str, Any]:
        """Return a string or dict compatible with Plotato's Rust ``parse_scale_kind``.

        Returns
        -------
        str or dict[str, Any]
            Scale identifier string or parameterized scale specification dict.
        """
        return self.kind

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class LinearScale(BaseScale):
    """Identity linear axis scale."""

    kind = "linear"
    name = "linear"

    def to_plotato_spec(self) -> str:
        """Serialize this linear scale to the ``"linear"`` specification string.

        Returns
        -------
        str
            The literal specification identifier ``"linear"``.
        """
        return "linear"


class LogScale(BaseScale):
    """Logarithmic axis scale ``log_base(x)`` with configurable ``base``.

    Maps strictly positive values ``x > 0`` logarithmically; non-positive values
    evaluate to ``NaN``.

    Parameters
    ----------
    base : float, default: 10.0
        Logarithm base (must be finite, strictly positive, and not equal to 1).
    nonpositive : str, default: "mask"
        Handling policy for non-positive coordinates (for example ``"mask"`` or
        ``"clip"``).

    Raises
    ------
    ValueError
        If ``base`` is non-finite, ``<= 0``, or equal to ``1``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> freq_hz = np.geomspace(1.0, 1e4, 120)
    >>> psd = 1.0 / (1.0 + (freq_hz / 120.0) ** 2)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(freq_hz, psd)
    >>> ax.format(xscale=plt.LogScale(base=10.0), yscale="log", xlabel="Frequency ($f$, Hz)", ylabel="Power density ($S$)")
    >>> svg = fig.to_svg()
    """

    kind = "log"
    name = "log"

    def __init__(self, base: float = 10.0, nonpositive: str = "mask") -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 0.0 or b == 1.0:
            raise ValueError(
                f"LogScale base must be finite, > 0, and != 1, got {base!r}"
            )
        self.base = b
        self.nonpositive = str(nonpositive)

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Compute ``log_base(x)`` with non-positive values mapped to ``NaN``.

        Parameters
        ----------
        x : float or array-like of float
            Positive data coordinate(s) to transform.

        Returns
        -------
        float or numpy.ndarray
            Base-``base`` logarithm(s), or ``NaN`` where ``x <= 0``.
        """
        denom = math.log(self.base)

        def _fwd(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                safe = np.where(arr > 0.0, arr, np.nan)
                return np.log(safe) / denom

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: ArrayLike) -> Any:
        """Compute ``base ** y`` to invert the logarithmic transform.

        Parameters
        ----------
        y : float or array-like of float
            Scalar or array of log-scaled coordinate(s) to invert back to data space.

        Returns
        -------
        float or numpy.ndarray
            Data-space coordinate(s) ``base ** y``.
        """
        return _apply_array_or_scalar(y, lambda a: np.power(self.base, a))

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this logarithmic scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "log", "base": self.base}``.
        """
        return {"kind": "log", "base": self.base}

    def __repr__(self) -> str:
        return f"LogScale(base={self.base!r})"


class SymmetricalLogScale(BaseScale):
    """Symmetrical logarithmic scale linear within ``[-linthresh, linthresh]``.

    Displays signed quantities spanning several orders of magnitude smoothly
    across zero by combining a linear band around zero with logarithmic tails.

    Parameters
    ----------
    linthresh : float, default: 1.0
        Strictly positive finite threshold delimiting the linear region
        ``[-linthresh, linthresh]``.
    base : float, default: 10.0
        Logarithm base for values outside ``[-linthresh, linthresh]`` (must be
        finite and ``> 1.0``).
    linscale : float, default: 1.0
        Strictly positive finite scaling factor controlling the visual decade
        span allotted to the linear band around zero.

    Raises
    ------
    ValueError
        If ``linthresh <= 0``, ``base <= 1``, ``linscale <= 0``, or any parameter
        is non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(-4.0, 4.0, 200)
    >>> current = np.sinh(t) * 1.5
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(t, current)
    >>> ax.format(yscale=plt.SymmetricalLogScale(linthresh=1.0, base=10.0, linscale=0.8), xlabel="Bias ($V$, V)", ylabel="Current ($I$, mA)", title="Bipolar Diode I-V Curve")
    >>> svg = fig.to_svg()
    """

    kind = "symlog"
    name = "symlog"

    def __init__(
        self,
        linthresh: float = 1.0,
        base: float = 10.0,
        linscale: float = 1.0,
    ) -> None:
        lt = float(linthresh)
        b = float(base)
        ls = float(linscale)
        if not math.isfinite(lt) or lt <= 0.0:
            raise ValueError(f"linthresh must be finite and > 0, got {linthresh!r}")
        if not math.isfinite(b) or b <= 1.0:
            raise ValueError(f"base must be finite and > 1, got {base!r}")
        if not math.isfinite(ls) or ls <= 0.0:
            raise ValueError(f"linscale must be finite and > 0, got {linscale!r}")
        self.linthresh = lt
        self.base = b
        self.linscale = ls

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Apply the forward symmetrical-log transformation to ``x``.

        Parameters
        ----------
        x : float or array-like of float
            Scalar or array of signed data coordinate(s) to transform into scale space.

        Returns
        -------
        float or numpy.ndarray
            Transformed coordinate(s) in symmetrical-log space.
        """
        lt = self.linthresh
        log_b = math.log(self.base)
        lin_adj = self.linscale / (1.0 - 1.0 / self.base)

        def _fwd(arr: np.ndarray) -> np.ndarray:
            abs_a = np.abs(arr)
            sign = np.sign(arr)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_part = lt * (lin_adj + np.log(np.maximum(abs_a, lt) / lt) / log_b)
            lin_part = abs_a * lin_adj
            return sign * np.where(abs_a <= lt, lin_part, log_part)

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: ArrayLike) -> Any:
        """Invert the symmetrical-log transformation from scale space ``y``.

        Parameters
        ----------
        y : float or array-like of float
            Symmetrical-log coordinate(s) to invert.

        Returns
        -------
        float or numpy.ndarray
            Recovered signed data-space coordinate(s).
        """
        lt = self.linthresh
        lin_adj = self.linscale / (1.0 - 1.0 / self.base)
        thresh_y = lt * lin_adj

        def _inv(arr: np.ndarray) -> np.ndarray:
            abs_y = np.abs(arr)
            sign = np.sign(arr)
            exp_part = lt * np.power(self.base, (abs_y - thresh_y) / lt)
            lin_part = abs_y / lin_adj
            return sign * np.where(abs_y <= thresh_y, lin_part, exp_part)

        return _apply_array_or_scalar(y, _inv)

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this symmetrical-log scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind``, ``linthresh``, ``base``, and ``linscale``.
        """
        return {
            "kind": "symlog",
            "linthresh": self.linthresh,
            "base": self.base,
            "linscale": self.linscale,
        }

    def __repr__(self) -> str:
        return (
            f"SymmetricalLogScale(linthresh={self.linthresh!r}, "
            f"base={self.base!r}, linscale={self.linscale!r})"
        )


SymlogScale = SymmetricalLogScale


class AsinhScale(BaseScale):
    """Inverse hyperbolic sine scale ``linear_width * arcsinh(x / linear_width)``.

    Provides a smooth C-infinity alternative to ``SymmetricalLogScale`` that
    transitions continuously from linear near zero to logarithmic in both tails.

    Parameters
    ----------
    linear_width : float, default: 1.0
        Strictly positive finite scale width controlling the linear-to-log
        crossover magnitude around zero.

    Raises
    ------
    ValueError
        If ``linear_width`` is non-finite or ``<= 0``.
    """

    kind = "asinh"
    name = "asinh"

    def __init__(self, linear_width: float = 1.0) -> None:
        lw = float(linear_width)
        if not math.isfinite(lw) or lw <= 0.0:
            raise ValueError(
                f"linear_width must be finite and > 0, got {linear_width!r}"
            )
        self.linear_width = lw

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Transform data coordinates ``x`` via ``linear_width * arcsinh(x / linear_width)``.

        Parameters
        ----------
        x : float or array-like of float
            Scalar or array of signed data coordinate(s) to transform into scale space.

        Returns
        -------
        float or numpy.ndarray
            Inverse-hyperbolic-sine scaled coordinate(s).
        """
        lw = self.linear_width
        return _apply_array_or_scalar(x, lambda a: lw * np.arcsinh(a / lw))

    def inverse(self, y: ArrayLike) -> Any:
        """Invert ``AsinhScale`` via ``linear_width * sinh(y / linear_width)``.

        Parameters
        ----------
        y : float or array-like of float
            Scalar or array of scaled coordinate(s) to invert back into data space.

        Returns
        -------
        float or numpy.ndarray
            Data-space coordinate(s).
        """
        lw = self.linear_width
        return _apply_array_or_scalar(y, lambda a: lw * np.sinh(a / lw))

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this asinh scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "asinh", "linear_width": self.linear_width}``.
        """
        return {"kind": "asinh", "linear_width": self.linear_width}

    def __repr__(self) -> str:
        return f"AsinhScale(linear_width={self.linear_width!r})"


class LogitScale(BaseScale):
    """Logit axis scale mapping probabilities in ``(0, 1)`` to ``(-inf, +inf)``."""

    kind = "logit"
    name = "logit"

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Apply the log-odds transform ``ln(x / (1 - x))`` on ``(0, 1)``.

        Parameters
        ----------
        x : float or array-like of float
            Probability coordinate(s) strictly between ``0`` and ``1``. Values
            outside ``(0, 1)`` evaluate to ``NaN``.

        Returns
        -------
        float or numpy.ndarray
            Log-odds value(s) corresponding to ``x``.
        """

        def _fwd(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                valid = (arr > 0.0) & (arr < 1.0)
                safe = np.where(valid, arr, np.nan)
                return np.log(safe / (1.0 - safe))

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: ArrayLike) -> Any:
        """Apply the logistic sigmoid ``1 / (1 + exp(-y))`` to invert logit coordinates.

        Parameters
        ----------
        y : float or array-like of float
            Log-odds coordinate(s) to map back into ``(0, 1)``.

        Returns
        -------
        float or numpy.ndarray
            Probability coordinate(s) in ``[0, 1]``.
        """
        return _apply_array_or_scalar(
            y, lambda a: 1.0 / (1.0 + np.exp(-np.clip(a, -700.0, 700.0)))
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this logit scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "logit"}``.
        """
        return {"kind": "logit"}


class PowerScale(BaseScale):
    """Power-law axis scale ``sign(x) * |x| ** power`` (or ``1/power`` when ``inverse=True``).

    Parameters
    ----------
    power : float, optional
        Strictly positive finite exponent (defaults to ``1.0`` when both
        ``power`` and ``gamma`` are ``None``).
    gamma : float, optional
        Alias for ``power``. Must not conflict with ``power`` if both are given.
    inverse : bool, default: False
        If ``True``, apply the reciprocal exponent ``1 / power`` in ``forward``.

    Raises
    ------
    ValueError
        If ``power`` and ``gamma`` disagree, or if the exponent is non-finite or
        ``<= 0``.
    """

    kind = "power"
    name = "power"

    def __init__(
        self,
        power: float | None = None,
        *,
        gamma: float | None = None,
        inverse: bool = False,
    ) -> None:
        if power is not None and gamma is not None and float(power) != float(gamma):
            raise ValueError(
                f"Specify either power or gamma, not conflicting values ({power!r}, {gamma!r})"
            )
        raw_g = power if power is not None else (gamma if gamma is not None else 1.0)
        g = float(raw_g)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"power/gamma must be finite and > 0, got {raw_g!r}")
        self.power = g
        self.gamma = g
        self.inverse_mode = bool(inverse)
        self.inverse_flag = self.inverse_mode

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Apply the signed power transform ``sign(x) * |x| ** exp``.

        Parameters
        ----------
        x : float or array-like of float
            Scalar or array of data coordinate(s) to transform into scale space.

        Returns
        -------
        float or numpy.ndarray
            Power-scaled coordinate(s).
        """
        exp = (1.0 / self.gamma) if self.inverse_mode else self.gamma
        return _apply_array_or_scalar(
            x, lambda a: np.sign(a) * np.power(np.abs(a), exp)
        )

    def inverse(self, y: ArrayLike) -> Any:
        """Invert the signed power transform from scaled coordinate(s) ``y``.

        Parameters
        ----------
        y : float or array-like of float
            Scalar or array of power-scaled coordinate(s) to invert back into data space.

        Returns
        -------
        float or numpy.ndarray
            Data-space coordinate(s).
        """
        exp = self.gamma if self.inverse_mode else (1.0 / self.gamma)
        return _apply_array_or_scalar(
            y, lambda a: np.sign(a) * np.power(np.abs(a), exp)
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this power scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="power"``, ``gamma``, and optionally
            ``inverse=True``.
        """
        spec: dict[str, object] = {"kind": "power", "gamma": self.gamma}
        if self.inverse_mode:
            spec["inverse"] = True
        return spec

    def __repr__(self) -> str:
        return f"PowerScale(power={self.power!r}, inverse={self.inverse_mode!r})"
