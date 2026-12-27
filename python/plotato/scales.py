"""Scale and color normalization descriptors for Plotato."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .norms import (
    BoundaryNorm,
    CenteredNorm,
    LogNorm,
    NoNorm,
    PowerNorm,
    SeaLevelNorm,
    SymLogNorm,
    TwoSlopeNorm,
)


def _apply_array_or_scalar(
    x: Any,
    fn: Callable[[np.ndarray], np.ndarray],
) -> Any:
    is_scalar = np.isscalar(x)
    arr = np.asarray(x, dtype=np.float64)
    res = fn(arr)
    if is_scalar:
        return float(res.item())
    return res


class BaseScale:
    """Base descriptor for axis coordinate transformations."""

    kind: str = "linear"
    name: str = "linear"

    def forward(self, x: Any) -> Any:
        return _apply_array_or_scalar(x, lambda a: a)

    def inverse(self, y: Any) -> Any:
        return _apply_array_or_scalar(y, lambda a: a)

    def to_plotato_spec(self) -> str | dict[str, Any]:
        """Return a string or dict compatible with Plotato's Rust `parse_scale_kind`."""
        return self.kind

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class LinearScale(BaseScale):
    """Identity linear axis scale."""

    kind = "linear"
    name = "linear"

    def to_plotato_spec(self) -> str:
        return "linear"


class LogScale(BaseScale):
    """Logarithmic axis scale with configurable `base`."""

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

    def forward(self, x: Any) -> Any:
        denom = math.log(self.base)

        def _fwd(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                safe = np.where(arr > 0.0, arr, np.nan)
                return np.log(safe) / denom

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: Any) -> Any:
        return _apply_array_or_scalar(y, lambda a: np.power(self.base, a))

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "log", "base": self.base}

    def __repr__(self) -> str:
        return f"LogScale(base={self.base!r})"


class SymmetricalLogScale(BaseScale):
    """Symmetrical logarithmic scale linear within `[-linthresh, linthresh]`."""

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

    def forward(self, x: Any) -> Any:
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

    def inverse(self, y: Any) -> Any:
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
    """Inverse hyperbolic sine scale `linear_width * arcsinh(x / linear_width)`."""

    kind = "asinh"
    name = "asinh"

    def __init__(self, linear_width: float = 1.0) -> None:
        lw = float(linear_width)
        if not math.isfinite(lw) or lw <= 0.0:
            raise ValueError(
                f"linear_width must be finite and > 0, got {linear_width!r}"
            )
        self.linear_width = lw

    def forward(self, x: Any) -> Any:
        lw = self.linear_width
        return _apply_array_or_scalar(x, lambda a: lw * np.arcsinh(a / lw))

    def inverse(self, y: Any) -> Any:
        lw = self.linear_width
        return _apply_array_or_scalar(y, lambda a: lw * np.sinh(a / lw))

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "asinh", "linear_width": self.linear_width}

    def __repr__(self) -> str:
        return f"AsinhScale(linear_width={self.linear_width!r})"


class LogitScale(BaseScale):
    """Logit axis scale mapping `(0, 1)` probabilities to `(-inf, +inf)`."""

    kind = "logit"
    name = "logit"

    def forward(self, x: Any) -> Any:
        def _fwd(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                valid = (arr > 0.0) & (arr < 1.0)
                safe = np.where(valid, arr, np.nan)
                return np.log(safe / (1.0 - safe))

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: Any) -> Any:
        return _apply_array_or_scalar(
            y, lambda a: 1.0 / (1.0 + np.exp(-np.clip(a, -700.0, 700.0)))
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "logit"}


class PowerScale(BaseScale):
    """Power-law axis scale `sign(x) * |x| ** power` (or `1/power` when `inverse=True`)."""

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

    def forward(self, x: Any) -> Any:
        exp = (1.0 / self.gamma) if self.inverse_mode else self.gamma
        return _apply_array_or_scalar(
            x, lambda a: np.sign(a) * np.power(np.abs(a), exp)
        )

    def inverse(self, y: Any) -> Any:
        exp = self.gamma if self.inverse_mode else (1.0 / self.gamma)
        return _apply_array_or_scalar(
            y, lambda a: np.sign(a) * np.power(np.abs(a), exp)
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"kind": "power", "gamma": self.gamma}
        if self.inverse_mode:
            spec["inverse"] = True
        return spec

    def __repr__(self) -> str:
        return f"PowerScale(power={self.power!r}, inverse={self.inverse_mode!r})"


class ExpScale(BaseScale):
    """Exponential axis scale `c * a ** (b * x)` (or its inverse when `inverse=True`)."""

    kind = "exp"
    name = "exp"

    def __init__(
        self,
        a: float = math.e,
        b: float = 1.0,
        c: float = 1.0,
        inverse: bool = False,
    ) -> None:
        fa = float(a)
        fb = float(b)
        fc = float(c)
        if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fc)):
            raise ValueError("ExpScale parameters must be finite")
        if fa <= 0.0:
            raise ValueError(f"ExpScale base 'a' must be > 0, got {a!r}")
        if fb == 0.0 or fc == 0.0:
            raise ValueError("ExpScale parameters 'b' and 'c' must be non-zero")
        self.a = fa
        self.b = fb
        self.c = fc
        self.inverse_mode = bool(inverse)

    def _eff_base(self) -> float:
        return math.e if self.a == 1.0 else self.a

    def _fwd_exp(self, x: Any) -> Any:
        base = self._eff_base()
        return _apply_array_or_scalar(
            x, lambda arr: self.c * np.power(base, self.b * arr)
        )

    def _inv_exp(self, y: Any) -> Any:
        base = self._eff_base()
        log_b = math.log(base)

        def _inv(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = arr / self.c
                safe = np.where(ratio > 0.0, ratio, np.nan)
                return np.log(safe) / (self.b * log_b)

        return _apply_array_or_scalar(y, _inv)

    def forward(self, x: Any) -> Any:
        return self._inv_exp(x) if self.inverse_mode else self._fwd_exp(x)

    def inverse(self, y: Any) -> Any:
        return self._fwd_exp(y) if self.inverse_mode else self._inv_exp(y)

    def to_plotato_spec(self) -> dict[str, Any]:
        return {
            "kind": "exp",
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "inverse": self.inverse_mode,
        }

    def __repr__(self) -> str:
        return f"ExpScale(a={self.a!r}, b={self.b!r}, c={self.c!r}, inverse={self.inverse_mode!r})"


class InverseScale(BaseScale):
    """Reciprocal axis scale `1 / x`."""

    kind = "inverse"
    name = "inverse"

    def forward(self, x: Any) -> Any:
        def _fwd(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(arr != 0.0, 1.0 / arr, np.nan)

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: Any) -> Any:
        return self.forward(y)

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "inverse"}


class CutoffScale(BaseScale):
    """Piecewise cutoff scale supporting UltraPlot `(thresh1, scale1, ...)` or `(thresholds, scales)`."""

    kind = "cutoff"
    name = "cutoff"

    def __init__(self, *args: Any) -> None:
        if len(args) == 0:
            raise ValueError("CutoffScale requires at least 1 threshold argument")

        # Backward-compat: CutoffScale(thresholds_seq, scales_seq) where scales_seq holds BaseScale or len==len+1
        if (
            len(args) == 2
            and isinstance(args[0], Sequence)
            and not isinstance(args[0], (str, bytes))
            and isinstance(args[1], Sequence)
            and not isinstance(args[1], (str, bytes))
        ):
            th = [float(v) for v in args[0]]
            if len(th) == 0:
                raise ValueError("CutoffScale requires at least 1 threshold")
            if any(th[i] >= th[i + 1] for i in range(len(th) - 1)):
                raise ValueError("CutoffScale thresholds must be strictly increasing")
            raw_scales = list(args[1])
            if len(raw_scales) == len(th) + 1 and any(
                isinstance(s, (BaseScale, str)) for s in raw_scales
            ):
                self._legacy_scales: list[BaseScale] | None = [
                    Scale(s) for s in raw_scales
                ]
                self.thresholds = th
                self.scales: list[Any] = list(self._legacy_scales)
                self._dists = np.array([], dtype=np.float64)
                return

        self._legacy_scales = None
        flat = list(args)
        if len(flat) % 2 == 1:
            flat.append(1.0)
        th = [float(v) for v in flat[::2]]
        sc_vals = [float(s) for s in flat[1::2]]
        if any(s < 0.0 for s in sc_vals):
            raise ValueError("CutoffScale scales must be non-negative")
        if not math.isfinite(sc_vals[-1]) or sc_vals[-1] == 0.0:
            raise ValueError("Final CutoffScale scale must be finite and > 0")
        if any(th[i] > th[i + 1] for i in range(len(th) - 1)):
            raise ValueError(
                "CutoffScale thresholds must be monotonically non-decreasing"
            )

        self.thresholds = th
        self.scales = sc_vals
        diffs = np.diff(np.asarray(th, dtype=np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            seg_dists = diffs / np.asarray(sc_vals[:-1], dtype=np.float64)
        self._dists = np.concatenate((np.asarray([th[0]], dtype=np.float64), seg_dists))

    def forward(self, x: Any) -> Any:
        if self._legacy_scales is not None:

            def _fwd_legacy(arr: np.ndarray) -> np.ndarray:
                out = np.empty_like(arr, dtype=np.float64)
                offset = 0.0
                for idx, sc in enumerate(self._legacy_scales or []):
                    lo = -np.inf if idx == 0 else self.thresholds[idx - 1]
                    hi = (
                        np.inf
                        if idx == len(self._legacy_scales or []) - 1
                        else self.thresholds[idx]
                    )
                    if idx == 0:
                        mask = arr <= hi
                    elif idx == len(self._legacy_scales or []) - 1:
                        mask = arr > lo
                    else:
                        mask = (arr > lo) & (arr <= hi)
                    anchor_lo = 0.0 if idx == 0 else float(sc.forward(lo))
                    if np.any(mask):
                        vals = np.asarray(sc.forward(arr[mask]), dtype=np.float64)
                        out[mask] = offset + (vals - anchor_lo)
                    if idx < len(self.thresholds):
                        anchor_hi = float(sc.forward(hi))
                        offset += anchor_hi - anchor_lo
                return out

            return _apply_array_or_scalar(x, _fwd_legacy)

        threshs = np.asarray(self.thresholds, dtype=np.float64)
        scales = np.asarray(self.scales, dtype=np.float64)
        cum_dists = np.cumsum(self._dists)

        def _fwd(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            j = np.asarray(np.searchsorted(threshs, arr))
            mask = j > 0
            if np.any(mask):
                idx = j[mask] - 1
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[mask] = (
                        cum_dists[idx] + (arr[mask] - threshs[idx]) / scales[idx]
                    )
            return out

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: Any) -> Any:
        if self._legacy_scales is not None:
            y_thresh: list[float] = []
            offset = 0.0
            for idx in range(len(self.thresholds)):
                sc = self._legacy_scales[idx]
                lo = 0.0 if idx == 0 else float(sc.forward(self.thresholds[idx - 1]))
                hi = float(sc.forward(self.thresholds[idx]))
                offset += hi - lo
                y_thresh.append(offset)

            def _inv_legacy(arr: np.ndarray) -> np.ndarray:
                out = np.empty_like(arr, dtype=np.float64)
                seg_offset = 0.0
                for idx, sc in enumerate(self._legacy_scales or []):
                    lo_y = -np.inf if idx == 0 else y_thresh[idx - 1]
                    hi_y = (
                        np.inf
                        if idx == len(self._legacy_scales or []) - 1
                        else y_thresh[idx]
                    )
                    if idx == 0:
                        mask = arr <= hi_y
                    elif idx == len(self._legacy_scales or []) - 1:
                        mask = arr > lo_y
                    else:
                        mask = (arr > lo_y) & (arr <= hi_y)
                    anchor_x = (
                        0.0 if idx == 0 else float(sc.forward(self.thresholds[idx - 1]))
                    )
                    if np.any(mask):
                        local = (arr[mask] - seg_offset) + anchor_x
                        out[mask] = np.asarray(sc.inverse(local), dtype=np.float64)
                    if idx < len(y_thresh):
                        seg_offset = y_thresh[idx]
                return out

            return _apply_array_or_scalar(y, _inv_legacy)

        y_thresh = np.cumsum(self._dists)
        inv_scales = 1.0 / np.asarray(self.scales, dtype=np.float64)
        orig_thresh = np.asarray(self.thresholds, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_diffs = np.diff(y_thresh) / inv_scales[:-1]
        # Preserve exact jumps when a forward scale was infinite
        for i, sc_val in enumerate(self.scales[:-1]):
            if not math.isfinite(sc_val):
                inv_diffs[i] = orig_thresh[i + 1] - orig_thresh[i]
        inv_dists = np.concatenate(
            (np.asarray([y_thresh[0]], dtype=np.float64), inv_diffs)
        )
        cum_inv_dists = np.cumsum(inv_dists)

        def _inv(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            j = np.asarray(np.searchsorted(y_thresh, arr))
            mask = j > 0
            if np.any(mask):
                idx = j[mask] - 1
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[mask] = (
                        cum_inv_dists[idx]
                        + (arr[mask] - y_thresh[idx]) / inv_scales[idx]
                    )
            return out

        return _apply_array_or_scalar(y, _inv)

    def to_plotato_spec(self) -> dict[str, Any]:
        return {
            "kind": "cutoff",
            "thresholds": list(self.thresholds),
            "scales": [
                s.to_plotato_spec() if isinstance(s, BaseScale) else float(s)
                for s in self.scales
            ],
        }

    def __repr__(self) -> str:
        return f"CutoffScale(thresholds={self.thresholds!r}, scales={self.scales!r})"


class FuncScale(BaseScale):
    """User-defined arbitrary forward/inverse function axis scale."""

    kind = "function"
    name = "function"

    def __init__(
        self, functions: tuple[Callable[[Any], Any], Callable[[Any], Any]]
    ) -> None:
        if not isinstance(functions, (tuple, list)) or len(functions) != 2:
            raise ValueError(
                "FuncScale expects a 2-tuple (forward, inverse) of callables"
            )
        fwd, inv = functions
        if not callable(fwd) or not callable(inv):
            raise TypeError("FuncScale forward and inverse functions must be callable")
        self._forward_fn = fwd
        self._inverse_fn = inv
        self.functions = (fwd, inv)

    def forward(self, x: Any) -> Any:
        return self._forward_fn(x)

    def inverse(self, y: Any) -> Any:
        return self._inverse_fn(y)

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "function"}

    def __repr__(self) -> str:
        return f"FuncScale(({self._forward_fn!r}, {self._inverse_fn!r}))"


class MercatorLatitudeScale(BaseScale):
    """Mercator latitude scale `ln(tan(pi/4 + lat/2))` for degrees in `(-thresh, thresh)`."""

    kind = "mercator"
    name = "mercator"

    def __init__(self, thresh: float = 85.0) -> None:
        t = float(thresh)
        if not (0.0 < t < 90.0):
            raise ValueError(f"thresh must be in (0, 90), got {thresh!r}")
        self.thresh = t

    def forward(self, x: Any) -> Any:
        t = self.thresh

        def _fwd(arr: np.ndarray) -> np.ndarray:
            clipped = np.clip(arr, -t, t)
            return np.log(np.tan(np.pi / 4.0 + np.deg2rad(clipped) / 2.0))

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: Any) -> Any:
        return _apply_array_or_scalar(
            y, lambda a: np.rad2deg(2.0 * np.arctan(np.exp(a)) - np.pi / 2.0)
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "mercator", "thresh": self.thresh}

    def __repr__(self) -> str:
        return f"MercatorLatitudeScale(thresh={self.thresh!r})"


class SineLatitudeScale(BaseScale):
    """Equal-area sine latitude scale `sin(deg2rad(lat))`."""

    kind = "sine"
    name = "sine"

    def forward(self, x: Any) -> Any:
        return _apply_array_or_scalar(
            x, lambda a: np.sin(np.deg2rad(np.clip(a, -90.0, 90.0)))
        )

    def inverse(self, y: Any) -> Any:
        return _apply_array_or_scalar(
            y, lambda a: np.rad2deg(np.arcsin(np.clip(a, -1.0, 1.0)))
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "sine"}


class DatetimeScale(BaseScale):
    """Datetime axis scale descriptor."""

    kind = "datetime"
    name = "datetime"

    def to_plotato_spec(self) -> str:
        return "datetime"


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
    """Parks / Moore / Roederer Logicle biexponential axis scale for flow cytometry."""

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

    def forward(self, x: Any) -> Any:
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

    def inverse(self, y: Any) -> Any:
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
    scale: str | BaseScale | tuple[Any, ...], *args: Any, **kwargs: Any
) -> BaseScale:
    """Factory returning a Plotato `BaseScale` descriptor from a scale name, preset, tuple, or instance."""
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
            available = sorted((*_SCALE_REGISTRY.keys(), *SCALES_PRESETS.keys()))
            raise ValueError(
                f"Unknown scale name: {scale!r}. Available: {', '.join(available)}"
            )
        return cls(*args, **kwargs)
    raise TypeError(
        f"Scale expects a string name, tuple, or BaseScale instance, got {type(scale).__name__}"
    )


# ----------------------------------------------------------------------
# Color Normalization Descriptors
# ----------------------------------------------------------------------


class LinearNorm:
    """Linear scalar normalization mapping `[vmin, vmax]` to `[0, 1]`."""

    kind: str = "linear"

    def __init__(
        self,
        vmin: float | None = None,
        vmax: float | None = None,
        clip: bool = False,
    ) -> None:
        self.kind = "linear"
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None
        self.clip = bool(clip)

    def __call__(self, value: Any) -> Any:
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        lo = self.vmin if self.vmin is not None else float(np.nanmin(arr))
        hi = self.vmax if self.vmax is not None else float(np.nanmax(arr))
        span = hi - lo
        res = np.zeros_like(arr) if span == 0.0 else (arr - lo) / span
        if self.clip:
            res = np.clip(res, 0.0, 1.0)
        return float(res.item()) if is_scalar else res

    def to_plotato_spec(self) -> str:
        return "linear"

    def __repr__(self) -> str:
        return f"LinearNorm(vmin={self.vmin!r}, vmax={self.vmax!r}, clip={self.clip!r})"


Normalize = LinearNorm


class DiscreteNorm:
    """Discrete meta-normalizer binning values across `levels` with optional inner `norm`."""

    kind: str = "boundary"

    def __init__(
        self,
        levels: Sequence[float] | int,
        norm: Any = None,
        unique: str | None = None,
        step: float | None = None,
        clip: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        if unique is not None and unique not in ("neither", "min", "max", "both"):
            raise ValueError(
                f"unique must be None or one of 'neither', 'min', 'max', 'both', got {unique!r}"
            )
        self.unique = unique
        self.step = float(step) if step is not None else 0.5
        self.clip = bool(clip)

        if isinstance(levels, (int, np.integer)):
            n = int(levels)
            if n < 2:
                raise ValueError("DiscreteNorm requires at least 2 levels")
            lo = 0.0 if vmin is None else float(vmin)
            hi = 1.0 if vmax is None else float(vmax)
            raw_levels = [float(v) for v in np.linspace(lo, hi, n)]
        else:
            raw_levels = [float(v) for v in levels]
            if len(raw_levels) < 2:
                raise ValueError("DiscreteNorm requires at least 2 level boundaries")

        self.descending = raw_levels[0] > raw_levels[-1]
        ordered = list(reversed(raw_levels)) if self.descending else raw_levels
        if any(ordered[i] >= ordered[i + 1] for i in range(len(ordered) - 1)):
            raise ValueError("DiscreteNorm levels must be strictly monotonic")

        self.levels = ordered
        self.boundaries = list(self.levels)
        self.vmin = float(vmin) if vmin is not None else self.levels[0]
        self.vmax = float(vmax) if vmax is not None else self.levels[-1]

        resolved_norm = Norm(norm) if norm is not None else None
        if resolved_norm is not None:
            self.norm: Any = resolved_norm
            self.kind = "discrete"
            try:
                if getattr(self.norm, "vmin", None) is None:
                    self.norm.vmin = self.levels[0]
            except AttributeError:
                pass
            try:
                if getattr(self.norm, "vmax", None) is None:
                    self.norm.vmax = self.levels[-1]
            except AttributeError:
                pass
            levels_arr = np.asarray(self.levels, dtype=np.float64)
            binned_levels = np.asarray(
                np.ma.filled(self.norm(levels_arr), np.nan), dtype=np.float64
            )
            self._bins = np.sort(binned_levels)
            mids = np.zeros(levels_arr.size + 1, dtype=np.float64)
            mids[1:-1] = 0.5 * (levels_arr[1:] + levels_arr[:-1])
            mids[0], mids[-1] = mids[1], mids[-2]
            if self.unique in ("min", "both") and mids.size >= 3:
                mids[0] += self.step * (mids[1] - mids[2])
            if self.unique in ("max", "both") and mids.size >= 3:
                mids[-1] += self.step * (mids[-2] - mids[-3])
            mmin, mmax = float(np.min(mids)), float(np.max(mids))
            if mmax > mmin:
                mids = self.vmin + (mids - mmin) / (mmax - mmin) * (
                    self.vmax - self.vmin
                )
            self._dest = np.asarray(
                np.ma.filled(self.norm(mids), np.nan), dtype=np.float64
            )
        else:
            self.norm = None
            self.kind = "boundary"
            self._bins = np.asarray(self.levels, dtype=np.float64)
            self._dest = np.array([], dtype=np.float64)

    def __call__(self, value: Any) -> Any:
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        if self.norm is not None:
            xq = np.asarray(np.ma.filled(self.norm(arr), np.nan), dtype=np.float64)
            idx = np.clip(
                np.searchsorted(self._bins, xq, side="right"), 0, len(self._dest) - 1
            )
            res = self._dest[idx]
        else:
            edges_arr = np.asarray(self.levels, dtype=np.float64)
            nbins = len(edges_arr) - 1
            idx = np.searchsorted(edges_arr, arr, side="right") - 1
            idx = np.clip(idx, 0, nbins - 1)
            res = idx / float(max(1, nbins - 1)) if nbins > 1 else np.zeros_like(arr)
        if self.descending:
            res = 1.0 - res
        if self.clip:
            res = np.clip(res, 0.0, 1.0)
        return float(res.item()) if is_scalar else res

    def to_plotato_spec(self) -> dict[str, Any]:
        if self.norm is not None:
            inner_spec = (
                self.norm.to_plotato_spec()
                if hasattr(self.norm, "to_plotato_spec")
                else getattr(self.norm, "kind", "linear")
            )
            spec: dict[str, Any] = {
                "kind": "discrete",
                "boundaries": list(self.boundaries),
                "inner": inner_spec,
            }
            if self.unique is not None:
                spec["unique"] = self.unique
            return spec
        return {"kind": "boundary", "boundaries": list(self.boundaries)}

    def __repr__(self) -> str:
        return (
            f"DiscreteNorm(levels={self.levels!r}, norm={self.norm!r}, "
            f"unique={self.unique!r}, clip={self.clip!r})"
        )


class DivergingNorm:
    """Diverging normalization centered around `vcenter` with optional symmetric `fair` scaling."""

    kind: str = "diverging"

    def __init__(
        self,
        vcenter: float = 0.0,
        vmin: float | None = None,
        vmax: float | None = None,
        fair: bool = True,
        clip: bool = False,
    ) -> None:
        vc = float(vcenter)
        if not math.isfinite(vc):
            raise ValueError(f"vcenter must be finite, got {vcenter!r}")
        self.kind = "diverging"
        self.vcenter = vc
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None
        self.fair = bool(fair)
        self.clip = bool(clip)

    def __call__(self, value: Any) -> Any:
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        lo = self.vmin if self.vmin is not None else float(np.nanmin(arr))
        hi = self.vmax if self.vmax is not None else float(np.nanmax(arr))
        vc = self.vcenter
        if lo > hi:
            raise ValueError(f"vmin ({lo}) must be <= vmax ({hi})")
        if lo == hi:
            res = np.zeros_like(arr)
        elif vc >= hi:
            res = 0.5 * (arr - lo) / (vc - lo)
        elif vc <= lo:
            res = 0.5 + 0.5 * (arr - vc) / (hi - vc)
        elif self.fair:
            offset = max(abs(vc - lo), abs(hi - vc))
            res = 0.5 + (arr - vc) / (2.0 * offset)
        else:
            below = 0.5 * (arr - lo) / (vc - lo)
            above = 0.5 + 0.5 * (arr - vc) / (hi - vc)
            res = np.where(arr <= vc, below, above)
        if self.clip:
            res = np.clip(res, 0.0, 1.0)
        return float(res.item()) if is_scalar else res

    def to_plotato_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "kind": "diverging",
            "vcenter": self.vcenter,
            "fair": self.fair,
        }
        if self.vmin is not None:
            spec["vmin"] = self.vmin
        if self.vmax is not None:
            spec["vmax"] = self.vmax
        if self.clip:
            spec["clip"] = self.clip
        return spec

    def __repr__(self) -> str:
        return (
            f"DivergingNorm(vcenter={self.vcenter!r}, vmin={self.vmin!r}, "
            f"vmax={self.vmax!r}, fair={self.fair!r}, clip={self.clip!r})"
        )


class SegmentedNorm:
    """Piecewise linear normalization across uneven `levels` into `[0, 1]`."""

    kind: str = "segmented"

    def __init__(
        self,
        levels: Sequence[float],
        vmin: float | None = None,
        vmax: float | None = None,
        clip: bool = False,
        vcenter: float | None = None,
        fair: bool = False,
    ) -> None:
        self.kind = "segmented"
        raw_levels = [float(v) for v in levels]
        if len(raw_levels) < 2:
            raise ValueError("SegmentedNorm requires at least 2 level values")
        self.descending = raw_levels[0] > raw_levels[-1]
        ordered = list(reversed(raw_levels)) if self.descending else raw_levels
        if any(ordered[i] >= ordered[i + 1] for i in range(len(ordered) - 1)):
            raise ValueError("SegmentedNorm levels must be strictly monotonic")
        self.levels = ordered
        self.boundaries = list(self.levels)
        self.vmin = float(vmin) if vmin is not None else self.levels[0]
        self.vmax = float(vmax) if vmax is not None else self.levels[-1]
        self.clip = bool(clip)
        self.fair = bool(fair)

        xp_arr = np.asarray(self.levels, dtype=np.float64)
        n = len(self.levels)
        if vcenter is not None:
            vc = float(vcenter)
            if not math.isfinite(vc):
                raise ValueError(f"vcenter must be finite, got {vcenter!r}")
            self.vcenter: float | None = vc
            if vc <= self.levels[0]:
                self._xp = xp_arr
                self._fp = 0.5 + 0.5 * np.linspace(0.0, 1.0, n)
            elif vc >= self.levels[-1]:
                self._xp = xp_arr
                self._fp = 0.5 * np.linspace(0.0, 1.0, n)
            else:
                idx_arr = np.arange(n, dtype=np.float64)
                idx_c = float(np.interp(vc, xp_arr, idx_arr))
                if self.fair:
                    offset = max(idx_c, float(n - 1) - idx_c)
                    fp_arr = 0.5 + (idx_arr - idx_c) / (2.0 * offset)
                else:
                    fp_arr = np.where(
                        idx_arr <= idx_c,
                        0.5 * idx_arr / idx_c,
                        0.5 + 0.5 * (idx_arr - idx_c) / (float(n - 1) - idx_c),
                    )
                if not np.any(np.isclose(xp_arr, vc, rtol=0.0, atol=1e-12)):
                    ins = int(np.searchsorted(xp_arr, vc))
                    self._xp = np.insert(xp_arr, ins, vc)
                    self._fp = np.insert(fp_arr, ins, 0.5)
                else:
                    self._xp = xp_arr
                    self._fp = fp_arr
        else:
            self.vcenter = None
            self._xp = xp_arr
            self._fp = np.linspace(0.0, 1.0, n)

    def __call__(self, value: Any) -> Any:
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        res = np.interp(arr, self._xp, self._fp)
        if self.clip:
            res = np.clip(res, 0.0, 1.0)
        return float(res.item()) if is_scalar else res

    def inverse(self, value: Any) -> Any:
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        res = np.interp(arr, self._fp, self._xp)
        return float(res.item()) if is_scalar else res

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "segmented", "levels": list(self.levels)}

    def __repr__(self) -> str:
        return (
            f"SegmentedNorm(levels={self.levels!r}, vmin={self.vmin!r}, "
            f"vmax={self.vmax!r}, vcenter={self.vcenter!r})"
        )


def _coerce_mpl_norm(norm: Any) -> Any | None:
    """Convert a `matplotlib.colors.Normalize` instance to a Plotato norm when applicable."""
    try:
        import matplotlib.colors as mcolors
    except ImportError:
        return None
    if not isinstance(norm, mcolors.Normalize):
        return None
    clip = bool(getattr(norm, "clip", False))
    if isinstance(norm, mcolors.NoNorm):
        return NoNorm()
    if isinstance(norm, mcolors.LogNorm):
        return LogNorm(vmin=norm.vmin, vmax=norm.vmax, clip=clip)
    if isinstance(norm, mcolors.PowerNorm):
        return PowerNorm(gamma=norm.gamma, vmin=norm.vmin, vmax=norm.vmax, clip=clip)
    if isinstance(norm, mcolors.SymLogNorm):
        return SymLogNorm(
            linthresh=norm.linthresh,
            linscale=getattr(norm, "linscale", 1.0),
            vmin=norm.vmin,
            vmax=norm.vmax,
            base=getattr(norm, "base", 10.0),
            clip=clip,
        )
    if isinstance(norm, mcolors.TwoSlopeNorm):
        return TwoSlopeNorm(vcenter=norm.vcenter, vmin=norm.vmin, vmax=norm.vmax)
    if isinstance(norm, mcolors.CenteredNorm):
        return CenteredNorm(
            vcenter=norm.vcenter,
            halfrange=getattr(norm, "halfrange", None),
            clip=clip,
        )
    if isinstance(norm, mcolors.BoundaryNorm):
        return BoundaryNorm(norm.boundaries, ncolors=getattr(norm, "Ncmap", None))
    if type(norm) is mcolors.Normalize:
        return LinearNorm(vmin=norm.vmin, vmax=norm.vmax, clip=clip)
    return norm


_NORM_TYPES = (
    LinearNorm,
    DiscreteNorm,
    DivergingNorm,
    SegmentedNorm,
    LogNorm,
    TwoSlopeNorm,
    SeaLevelNorm,
    BoundaryNorm,
    PowerNorm,
    SymLogNorm,
    CenteredNorm,
    NoNorm,
)


def Norm(norm: Any, *args: Any, **kwargs: Any) -> Any:
    """Factory returning a color normalization descriptor from a name, tuple, levels, or instance."""
    if isinstance(norm, _NORM_TYPES):
        return norm
    mpl_norm = _coerce_mpl_norm(norm)
    if mpl_norm is not None:
        return mpl_norm
    if norm is None:
        return LinearNorm(*args, **kwargs)
    if isinstance(norm, tuple) and len(norm) >= 1 and isinstance(norm[0], str):
        return Norm(norm[0], *norm[1:], *args, **kwargs)
    if isinstance(norm, str):
        key = norm.strip().lower()
        if key == "linear":
            return LinearNorm(*args, **kwargs)
        if key in ("none", "null"):
            return NoNorm(*args, **kwargs)
        if key == "log":
            return LogNorm(*args, **kwargs)
        if key in ("discrete", "boundary"):
            return DiscreteNorm(*args, **kwargs)
        if key in ("diverging", "div", "twoslope", "two_slope", "two-slope"):
            return DivergingNorm(*args, **kwargs)
        if key in ("sealevel", "sea_level", "sea-level"):
            return SeaLevelNorm(*args, **kwargs)
        if key in ("segmented", "segments"):
            return SegmentedNorm(*args, **kwargs)
        if key == "power":
            return PowerNorm(*args, **kwargs)
        if key == "symlog":
            if not args and "linthresh" not in kwargs:
                kwargs = {**kwargs, "linthresh": 1.0}
            return SymLogNorm(*args, **kwargs)
        if key == "centered":
            return CenteredNorm(*args, **kwargs)
        raise ValueError(f"Unknown norm name: {norm!r}")
    if isinstance(norm, (Sequence, np.ndarray)):
        return DiscreteNorm(norm, *args, **kwargs)
    raise TypeError(
        f"Norm expects a string, tuple, sequence of levels, or norm instance, got {type(norm).__name__}"
    )


__all__ = [
    "BaseScale",
    "LinearScale",
    "LogScale",
    "SymmetricalLogScale",
    "SymlogScale",
    "AsinhScale",
    "LogitScale",
    "PowerScale",
    "ExpScale",
    "InverseScale",
    "CutoffScale",
    "FuncScale",
    "MercatorLatitudeScale",
    "SineLatitudeScale",
    "DatetimeScale",
    "LogicleScale",
    "SCALES_PRESETS",
    "Scale",
    "LinearNorm",
    "Normalize",
    "DiscreteNorm",
    "DivergingNorm",
    "SegmentedNorm",
    "LogNorm",
    "TwoSlopeNorm",
    "SeaLevelNorm",
    "BoundaryNorm",
    "PowerNorm",
    "SymLogNorm",
    "CenteredNorm",
    "NoNorm",
    "Norm",
]
