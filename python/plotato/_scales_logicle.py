"""Logicle biexponential scale, scale registry, presets, and ``Scale`` factory."""

from __future__ import annotations

import math
from typing import Any
from ._typing import ArrayLike, NumericScalar

import numpy as np

from ._scales_advanced import (
    CutoffScale,
    DatetimeScale,
    ExpScale,
    FuncScale,
    InverseScale,
    MercatorLatitudeScale,
    SineLatitudeScale,
)
from ._scales_basic import (
    AsinhScale,
    BaseScale,
    LinearScale,
    LogitScale,
    LogScale,
    PowerScale,
    SymmetricalLogScale,
    _apply_array_or_scalar,
)


def _solve_logicle_d(b: float, w_norm: float) -> float:
    """Solve Moore & Parks' equation `2*(ln(d)-ln(b)) + w*(b+d) = 0` on `(0, b]`."""
    if w_norm <= 0.0:
        return b
    lo = 0.0
    hi = b
    d = 0.5 * b
    ln_b = math.log(b)
    for _ in range(80):
        f = 2.0 * (math.log(d) - ln_b) + w_norm * (b + d)
        if abs(f) <= 1e-15:
            break
        if f < 0.0:
            lo = d
        else:
            hi = d
        df = 2.0 / d + w_norm
        cand = d - f / df
        if lo < cand < hi and math.isfinite(cand):
            d = cand
        else:
            d = 0.5 * (lo + hi)
        if (hi - lo) <= 1e-15 * b:
            break
    return d


class LogicleScale(BaseScale):
    r"""Parks / Moore / Roederer Logicle biexponential axis scale for flow cytometry.

    Maps compensated fluorescence intensities spanning negative background noise
    through zero and multiple positive decades into ``[0, 1]`` display units,
    matching the Gating-ML 2.0 / Bioconductor ``flowCore`` parameterization.

    Parameters
    ----------
    t : float, default: 262144.0
        Top of scale (maximum expected fluorescence intensity, typically
        ``2 ** 18 = 262144`` for 18-bit cytometers). Must be finite and ``> 0``.
    w : float, default: 0.5
        Linearization width in asymptotic decades controlling the breadth of the
        near-linear transition around zero. Must satisfy ``0 <= w < m`` and
        ``2 * w < m + a``.
    m : float, default: 4.5
        Full positive display width in asymptotic decades (must be finite and
        ``> 0``).
    a : float, default: 0.0
        Additional negative display decades below zero (must satisfy
        ``a >= -w`` and ``m + a > 0``).

    Raises
    ------
    ValueError
        If parameters violate the Logicle domain constraints or overflow
        biexponential coefficients.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> neg_pop = rng.normal(0.0, 120.0, 400)
    >>> pos_pop = 10.0 ** rng.normal(3.6, 0.35, 400)
    >>> cd4 = np.concatenate([neg_pop, pos_pop])
    >>> cd8 = np.concatenate([10.0 ** rng.normal(3.4, 0.35, 400), rng.normal(20.0, 110.0, 400)])
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.scatter(cd4, cd8, s=8, alpha=0.45)
    >>> sc = plt.LogicleScale(t=262144.0, w=0.5, m=4.5, a=0.0)
    >>> ax.format(xscale=sc, yscale=sc, xlabel=r"CD4-FITC ($I_{\mathrm{CD4}}$, a.u.)", ylabel=r"CD8-PE ($I_{\mathrm{CD8}}$, a.u.)", title="Flow Cytometry Logicle Scatter")
    >>> svg = fig.to_svg()
    """

    kind = "logicle"
    name = "logicle"

    def __init__(
        self,
        t: float = 262_144.0,
        w: float = 0.5,
        m: float = 4.5,
        a: float = 0.0,
    ) -> None:
        ft = float(t)
        fw = float(w)
        fm = float(m)
        fa = float(a)
        if not math.isfinite(ft) or ft <= 0.0:
            raise ValueError(f"LogicleScale t must be finite and > 0, got {t!r}")
        if not math.isfinite(fm) or fm <= 0.0:
            raise ValueError(f"LogicleScale m must be finite and > 0, got {m!r}")
        if not math.isfinite(fw) or fw < 0.0:
            raise ValueError(f"LogicleScale w must be finite and >= 0, got {w!r}")
        if not math.isfinite(fa):
            raise ValueError(f"LogicleScale a must be finite, got {a!r}")
        m_plus_a = fm + fa
        if m_plus_a <= 0.0 or fa < -fw or fw >= fm or (2.0 * fw) >= m_plus_a:
            raise ValueError(
                f"Invalid LogicleScale parameters (t={t!r}, w={w!r}, m={m!r}, a={a!r}): "
                "require m+a > 0, a >= -w, w < m, and 2*w < m+a"
            )

        w_norm = fw / m_plus_a
        x1 = (fw + fa) / m_plus_a
        b = m_plus_a * math.log(10.0)
        d = _solve_logicle_d(b, w_norm)
        ratio = math.exp(w_norm * (b + d))
        u_top = 1.0 - x1
        denom = math.expm1(b * u_top) - ratio * math.expm1(-d * u_top)
        if not math.isfinite(denom) or denom <= 0.0:
            raise ValueError("LogicleScale parameter overflow computing scale factor")
        a0 = ft / denom
        c0 = a0 * ratio
        if not math.isfinite(a0) or not math.isfinite(c0) or a0 <= 0.0 or c0 <= 0.0:
            raise ValueError("LogicleScale parameter overflow computing coefficients")

        self.t = ft
        self.w = fw
        self.m = fm
        self.a = fa
        self._x1 = x1
        self._b = b
        self._d = d
        self._a0 = a0
        self._c0 = c0

    def _eval_u(self, u: float) -> tuple[float, float]:
        bu = self._b * u
        neg_du = -self._d * u
        if bu > 709.0:
            return (math.inf, math.inf)
        if neg_du > 709.0:
            return (-math.inf, math.inf)
        val = self._a0 * math.expm1(bu) - self._c0 * math.expm1(neg_du)
        deriv = self._a0 * self._b * math.exp(bu) + self._c0 * self._d * math.exp(
            neg_du
        )
        return (val, deriv)

    def _forward_scalar(self, x: float) -> float:
        if not math.isfinite(x):
            return math.nan
        if x == 0.0:
            return self._x1
        slope0 = self._a0 * self._b + self._c0 * self._d
        if x > 0.0:
            ratio = x / self._a0
            u_asym = (
                math.log1p(ratio) / self._b
                if math.isfinite(ratio)
                else (math.log(x) - math.log(self._a0)) / self._b
            )
            if self._b * u_asym > 690.0:
                return self._x1 + (math.log(x) - math.log(self._a0)) / self._b
            u_lin = x / slope0
            upper = max(min(u_lin, u_asym), 1e-15)
            while self._eval_u(upper)[0] < x and upper < 700.0 / self._b:
                upper *= 2.0
            lo, hi, u = 0.0, upper, min(upper, u_asym)
        else:
            neg_x = -x
            ratio = neg_x / self._c0
            u_asym = (
                -math.log1p(ratio) / self._d
                if math.isfinite(ratio)
                else -(math.log(neg_x) - math.log(self._c0)) / self._d
            )
            if -self._d * u_asym > 690.0:
                return self._x1 - (math.log(neg_x) - math.log(self._c0)) / self._d
            u_lin = -neg_x / slope0
            lower = min(max(u_lin, u_asym), -1e-15)
            while self._eval_u(lower)[0] > x and (-lower) < 700.0 / self._d:
                lower *= 2.0
            lo, hi, u = lower, 0.0, max(lower, u_asym)

        tol_x = 1e-13 * (1.0 + abs(x))
        for _ in range(80):
            val, deriv = self._eval_u(u)
            err = val - x
            if abs(err) <= tol_x:
                break
            if err < 0.0:
                lo = u
            else:
                hi = u
            if math.isfinite(deriv) and deriv > 0.0:
                cand = u - err / deriv
                nxt = (
                    cand
                    if (lo < cand < hi and math.isfinite(cand))
                    else 0.5 * (lo + hi)
                )
            else:
                nxt = 0.5 * (lo + hi)
            if abs(nxt - u) <= 1e-14 * (1.0 + abs(u)):
                u = nxt
                break
            u = nxt
        return self._x1 + u

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Transform fluorescence data value(s) ``x`` into Logicle display coordinates.

        Parameters
        ----------
        x : float or array-like of float
            Signed fluorescence intensity value(s) to transform.

        Returns
        -------
        float or numpy.ndarray
            Logicle-scaled coordinate(s) (approximately in ``[0, 1]`` for data
            within the nominal scale range; ``NaN`` for non-finite inputs).
        """

        def _fwd(arr: np.ndarray) -> np.ndarray:
            out = np.full(arr.shape, np.nan, dtype=np.float64)
            finite = np.isfinite(arr)
            if np.any(finite):
                out[finite] = np.fromiter(
                    (self._forward_scalar(float(v)) for v in arr[finite]),
                    dtype=np.float64,
                    count=int(np.count_nonzero(finite)),
                )
            return out

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: ArrayLike) -> Any:
        """Invert Logicle display coordinate(s) ``y`` back into data space.

        Parameters
        ----------
        y : float or array-like of float
            Scalar or array of Logicle-scaled coordinate(s) to invert back into data space.

        Returns
        -------
        float or numpy.ndarray
            Recovered fluorescence intensity value(s) in data units.
        """
        x1 = self._x1
        b = self._b
        d = self._d
        a0 = self._a0
        c0 = self._c0

        def _inv(arr: np.ndarray) -> np.ndarray:
            out = np.full(arr.shape, np.nan, dtype=np.float64)
            finite = np.isfinite(arr)
            if np.any(finite):
                u = arr[finite] - x1
                bu = b * u
                neg_du = -d * u
                vals = np.empty_like(u, dtype=np.float64)
                hi_mask = bu > 709.0
                lo_mask = (~hi_mask) & (neg_du > 709.0)
                mid_mask = ~(hi_mask | lo_mask)
                vals[hi_mask] = np.inf
                vals[lo_mask] = -np.inf
                if np.any(mid_mask):
                    vals[mid_mask] = a0 * np.expm1(bu[mid_mask]) - c0 * np.expm1(
                        neg_du[mid_mask]
                    )
                out[finite] = vals
            return out

        return _apply_array_or_scalar(y, _inv)

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this Logicle scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="logicle"``, ``t``, ``w``, ``m``, and ``a``.
        """
        return {
            "kind": "logicle",
            "t": self.t,
            "w": self.w,
            "m": self.m,
            "a": self.a,
        }

    def __repr__(self) -> str:
        return f"LogicleScale(t={self.t!r}, w={self.w!r}, m={self.m!r}, a={self.a!r})"


_SCALE_REGISTRY: dict[str, type[BaseScale]] = {
    "linear": LinearScale,
    "log": LogScale,
    "symlog": SymmetricalLogScale,
    "symmetricallog": SymmetricalLogScale,
    "asinh": AsinhScale,
    "logit": LogitScale,
    "power": PowerScale,
    "exp": ExpScale,
    "exponential": ExpScale,
    "inverse": InverseScale,
    "reciprocal": InverseScale,
    "cutoff": CutoffScale,
    "function": FuncScale,
    "func": FuncScale,
    "mercator": MercatorLatitudeScale,
    "sine": SineLatitudeScale,
    "datetime": DatetimeScale,
    "date": DatetimeScale,
    "logicle": LogicleScale,
    "biexponential": LogicleScale,
    "biexp": LogicleScale,
}

SCALES_PRESETS: dict[str, tuple[Any, ...]] = {
    "quadratic": ("power", 2.0),
    "cubic": ("power", 3.0),
    "quartic": ("power", 4.0),
    "height": ("exp", math.e, -1.0 / 7.0, 1013.25, True),
    "pressure": ("exp", math.e, -1.0 / 7.0, 1013.25, False),
    "db": ("exp", 10.0, 1.0, 0.1, True),
    "idb": ("exp", 10.0, 1.0, 0.1, False),
    "np": ("exp", math.e, 1.0, 1.0, True),
    "inp": ("exp", math.e, 1.0, 1.0, False),
}


def Scale(
    scale: str | BaseScale | tuple[Any, ...], *args: object, **kwargs: object
) -> BaseScale:
    """Factory returning a Plotato ``BaseScale`` descriptor from a name, preset, tuple, or instance.

    Parameters
    ----------
    scale : str, BaseScale, or tuple
        Scale name (for example ``"linear"``, ``"log"``, ``"symlog"``,
        ``"asinh"``, ``"logit"``, ``"power"``, ``"exp"``, ``"inverse"``,
        ``"cutoff"``, ``"mercator"``, ``"sine"``, ``"datetime"``, ``"logicle"``),
        a preset name from ``SCALES_PRESETS`` (such as ``"quadratic"``,
        ``"pressure"``, ``"db"``), a tuple ``(name, *params)``, or an existing
        ``BaseScale`` instance.
    *args : Any
        Positional constructor arguments forwarded to the resolved scale class.
    **kwargs : Any
        Keyword constructor arguments forwarded to the resolved scale class.

    Returns
    -------
    BaseScale
        Instantiated or passed-through scale descriptor.

    Raises
    ------
    ValueError
        If ``scale`` is an unknown string name.
    TypeError
        If ``scale`` is not a string, tuple, or ``BaseScale``.
    """
    if isinstance(scale, BaseScale):
        return scale
    if isinstance(scale, tuple) and len(scale) >= 1 and isinstance(scale[0], str):
        return Scale(scale[0], *scale[1:], *args, **kwargs)
    if isinstance(scale, str):
        key = scale.strip().lower()
        if key in SCALES_PRESETS:
            preset_name, *preset_args = SCALES_PRESETS[key]
            cls = _SCALE_REGISTRY[preset_name]
            return cls(*preset_args)
        cls = _SCALE_REGISTRY.get(key)
        if cls is None:
            from .plugins import _ensure_default_plugins_loaded

            _ensure_default_plugins_loaded()
            cls = _SCALE_REGISTRY.get(key)
        if cls is None:
            available = sorted((*_SCALE_REGISTRY.keys(), *SCALES_PRESETS.keys()))
            raise ValueError(
                f"Unknown scale name: {scale!r}. Available: {', '.join(available)}"
            )
        return cls(*args, **kwargs)
    raise TypeError(
        f"Scale expects a string name, tuple, or BaseScale instance, got {type(scale).__name__}"
    )
