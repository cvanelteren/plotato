"""Color normalization classes for Plotato."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def _apply_norm_scalar_or_array(
    value: Any,
    fn: Any,
) -> Any:
    is_scalar = np.isscalar(value)
    arr = np.asarray(value, dtype=np.float64)
    res = fn(arr)
    return float(res.item()) if is_scalar else res


class LogNorm:
    """Logarithmic color normalization mapping positive values to `[0, 1]`."""

    kind: str = "log"

    def __init__(
        self,
        vmin: float | None = None,
        vmax: float | None = None,
        clip: bool = False,
    ) -> None:
        self.kind = "log"
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None
        self.clip = bool(clip)

    def __call__(self, value: Any) -> Any:
        def _eval(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                pos = arr[arr > 0.0]
                lo = (
                    self.vmin
                    if self.vmin is not None
                    else (float(np.nanmin(pos)) if pos.size else 1.0)
                )
                hi = (
                    self.vmax
                    if self.vmax is not None
                    else (float(np.nanmax(pos)) if pos.size else 10.0)
                )
                log_lo = math.log10(max(lo, 1e-300))
                log_hi = math.log10(max(hi, 1e-300))
                span = log_hi - log_lo
                safe = np.where(arr > 0.0, arr, np.nan)
                res = (
                    np.zeros_like(arr)
                    if span == 0.0
                    else (np.log10(safe) - log_lo) / span
                )
                if self.clip:
                    res = np.clip(res, 0.0, 1.0)
                return res

        return _apply_norm_scalar_or_array(value, _eval)

    def to_plotato_spec(self) -> str | dict[str, Any]:
        if self.vmin is None and self.vmax is None and not self.clip:
            return "log"
        return {
            "kind": "log",
            "vmin": self.vmin,
            "vmax": self.vmax,
            "clip": bool(self.clip),
        }

    def __repr__(self) -> str:
        return f"LogNorm(vmin={self.vmin!r}, vmax={self.vmax!r})"


class TwoSlopeNorm:
    """Diverging two-slope color normalization centered at `vcenter`."""

    kind: str = "twoslope"

    def __init__(
        self,
        vcenter: float = 0.0,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        self.kind = "twoslope"
        self.vcenter = float(vcenter)
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None

    def __call__(self, value: Any) -> Any:
        def _eval(arr: np.ndarray) -> np.ndarray:
            lo = self.vmin if self.vmin is not None else float(np.nanmin(arr))
            hi = self.vmax if self.vmax is not None else float(np.nanmax(arr))
            vc = self.vcenter
            lo_span = vc - lo if vc > lo else 1.0
            hi_span = hi - vc if hi > vc else 1.0
            below = 0.5 * (arr - lo) / lo_span
            above = 0.5 + 0.5 * (arr - vc) / hi_span
            return np.where(arr <= vc, below, above)

        return _apply_norm_scalar_or_array(value, _eval)

    def to_plotato_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"kind": "twoslope", "vcenter": self.vcenter}
        if self.vmin is not None:
            spec["vmin"] = self.vmin
        if self.vmax is not None:
            spec["vmax"] = self.vmax
        return spec

    def __repr__(self) -> str:
        return (
            f"TwoSlopeNorm(vcenter={self.vcenter!r}, "
            f"vmin={self.vmin!r}, vmax={self.vmax!r})"
        )


class BoundaryNorm:
    """Discrete interval color normalization over monotonic `boundaries`."""

    kind: str = "boundary"

    def __init__(
        self,
        boundaries: Sequence[float],
        ncolors: int | None = None,
    ) -> None:
        self.kind = "boundary"
        self.boundaries = [float(b) for b in boundaries]
        if len(self.boundaries) < 2:
            raise ValueError("BoundaryNorm requires at least 2 boundary values")
        self.ncolors = int(ncolors) if ncolors is not None else None

    @property
    def vmin(self) -> float:
        return self.boundaries[0]

    @property
    def vmax(self) -> float:
        return self.boundaries[-1]

    def __call__(self, value: Any) -> Any:
        edges = np.asarray(self.boundaries, dtype=np.float64)
        nbins = len(edges) - 1

        def _eval(arr: np.ndarray) -> np.ndarray:
            idx = np.searchsorted(edges, arr, side="right") - 1
            idx = np.clip(idx, 0, nbins - 1)
            res = (
                idx / float(max(1, nbins - 1))
                if nbins > 1
                else np.zeros_like(arr, dtype=np.float64)
            )
            return np.where(np.isnan(arr), np.nan, res)

        return _apply_norm_scalar_or_array(value, _eval)

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "boundary", "boundaries": list(self.boundaries)}

    def __repr__(self) -> str:
        return f"BoundaryNorm(boundaries={self.boundaries!r})"


class PowerNorm:
    """Power-law color normalization `((x - vmin) / (vmax - vmin)) ** gamma`."""

    kind: str = "power"

    def __init__(
        self,
        gamma: float,
        vmin: float | None = None,
        vmax: float | None = None,
        clip: bool = False,
    ) -> None:
        g = float(gamma)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"PowerNorm gamma must be finite and > 0, got {gamma!r}")
        self.kind = "power"
        self.gamma = g
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None
        self.clip = bool(clip)

    def __call__(self, value: Any) -> Any:
        def _eval(arr: np.ndarray) -> np.ndarray:
            nan_mask = np.isnan(arr)
            with np.errstate(invalid="ignore"):
                if self.vmin is not None:
                    lo = self.vmin
                else:
                    lo = float(np.nanmin(arr)) if not np.all(nan_mask) else np.nan
                if self.vmax is not None:
                    hi = self.vmax
                else:
                    hi = float(np.nanmax(arr)) if not np.all(nan_mask) else np.nan
                span = hi - lo
                u = (
                    np.zeros_like(arr, dtype=np.float64)
                    if span == 0.0
                    else (arr - lo) / span
                )
                if self.clip:
                    u = np.clip(u, 0.0, 1.0)
                powered = np.where(
                    u >= 0.0, np.power(np.maximum(u, 0.0), self.gamma), 0.0
                )
            return np.where(nan_mask | np.isnan(u), np.nan, powered)

        return _apply_norm_scalar_or_array(value, _eval)

    def to_plotato_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"kind": "power", "gamma": self.gamma}
        if self.vmin is not None:
            spec["vmin"] = self.vmin
        if self.vmax is not None:
            spec["vmax"] = self.vmax
        if self.clip:
            spec["clip"] = self.clip
        return spec

    def __repr__(self) -> str:
        return f"PowerNorm(gamma={self.gamma!r}, vmin={self.vmin!r}, vmax={self.vmax!r}, clip={self.clip!r})"


class SymLogNorm:
    """Symmetrical logarithmic color normalization linear inside `[-linthresh, linthresh]`."""

    kind: str = "symlog"

    def __init__(
        self,
        linthresh: float,
        linscale: float = 1.0,
        vmin: float | None = None,
        vmax: float | None = None,
        base: float = 10.0,
        clip: bool = False,
    ) -> None:
        lt = float(linthresh)
        ls = float(linscale)
        b = float(base)
        if not math.isfinite(lt) or lt <= 0.0:
            raise ValueError(f"linthresh must be finite and > 0, got {linthresh!r}")
        if not math.isfinite(ls) or ls <= 0.0:
            raise ValueError(f"linscale must be finite and > 0, got {linscale!r}")
        if not math.isfinite(b) or b <= 1.0:
            raise ValueError(f"base must be finite and > 1, got {base!r}")
        self.kind = "symlog"
        self.linthresh = lt
        self.linscale = ls
        self.base = b
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None
        self.clip = bool(clip)

    def _transform(self, arr: np.ndarray) -> np.ndarray:
        lt = self.linthresh
        log_b = math.log(self.base)
        lin_adj = self.linscale / (1.0 - 1.0 / self.base)
        abs_a = np.abs(arr)
        sign = np.sign(arr)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_part = lt * (lin_adj + np.log(np.maximum(abs_a, lt) / lt) / log_b)
        lin_part = abs_a * lin_adj
        return sign * np.where(abs_a <= lt, lin_part, log_part)

    def __call__(self, value: Any) -> Any:
        def _eval(arr: np.ndarray) -> np.ndarray:
            lo = self.vmin if self.vmin is not None else float(np.nanmin(arr))
            hi = self.vmax if self.vmax is not None else float(np.nanmax(arr))
            t_arr = self._transform(arr)
            t_lo = float(self._transform(np.asarray([lo], dtype=np.float64))[0])
            t_hi = float(self._transform(np.asarray([hi], dtype=np.float64))[0])
            span = t_hi - t_lo
            res = np.zeros_like(arr) if span == 0.0 else (t_arr - t_lo) / span
            if self.clip:
                res = np.clip(res, 0.0, 1.0)
            return res

        return _apply_norm_scalar_or_array(value, _eval)

    def to_plotato_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "kind": "symlog",
            "linthresh": self.linthresh,
            "linscale": self.linscale,
            "base": self.base,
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
            f"SymLogNorm(linthresh={self.linthresh!r}, linscale={self.linscale!r}, "
            f"vmin={self.vmin!r}, vmax={self.vmax!r}, base={self.base!r}, clip={self.clip!r})"
        )


class CenteredNorm:
    """Symmetric color normalization centered on `vcenter` with optional `halfrange`."""

    kind: str = "centered"

    def __init__(
        self,
        vcenter: float = 0.0,
        halfrange: float | None = None,
        clip: bool = False,
    ) -> None:
        vc = float(vcenter)
        if not math.isfinite(vc):
            raise ValueError(f"vcenter must be finite, got {vcenter!r}")
        if halfrange is not None:
            hr = float(halfrange)
            if not math.isfinite(hr) or hr < 0.0:
                raise ValueError(
                    f"halfrange must be finite and >= 0, got {halfrange!r}"
                )
            self.halfrange: float | None = hr
        else:
            self.halfrange = None
        self.kind = "centered"
        self.vcenter = vc
        self.clip = bool(clip)

    @property
    def vmin(self) -> float | None:
        return None if self.halfrange is None else self.vcenter - self.halfrange

    @vmin.setter
    def vmin(self, value: float | None) -> None:
        if value is not None:
            self.halfrange = abs(self.vcenter - float(value))

    @property
    def vmax(self) -> float | None:
        return None if self.halfrange is None else self.vcenter + self.halfrange

    @vmax.setter
    def vmax(self, value: float | None) -> None:
        if value is not None:
            self.halfrange = abs(float(value) - self.vcenter)

    def __call__(self, value: Any) -> Any:
        def _eval(arr: np.ndarray) -> np.ndarray:
            hr = (
                self.halfrange
                if self.halfrange is not None
                else float(np.nanmax(np.abs(arr - self.vcenter)))
            )
            if hr == 0.0:
                return np.full_like(arr, 0.5)
            res = 0.5 + (arr - self.vcenter) / (2.0 * hr)
            if self.clip:
                res = np.clip(res, 0.0, 1.0)
            return res

        return _apply_norm_scalar_or_array(value, _eval)

    def to_plotato_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"kind": "centered", "vcenter": self.vcenter}
        if self.halfrange is not None:
            spec["halfrange"] = self.halfrange
        if self.clip:
            spec["clip"] = self.clip
        return spec

    def __repr__(self) -> str:
        return f"CenteredNorm(vcenter={self.vcenter!r}, halfrange={self.halfrange!r}, clip={self.clip!r})"


class NoNorm:
    """Identity pass-through normalization."""

    kind: str = "none"

    def __init__(
        self,
        vmin: float | None = None,
        vmax: float | None = None,
        clip: bool = False,
    ) -> None:
        self.kind = "none"
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None
        self.clip = bool(clip)

    def __call__(self, value: Any) -> Any:
        return _apply_norm_scalar_or_array(
            value, lambda arr: np.clip(arr, 0.0, 1.0) if self.clip else arr
        )

    def to_plotato_spec(self) -> str:
        return "none"

    def __repr__(self) -> str:
        return "NoNorm()"


__all__ = [
    "LogNorm",
    "TwoSlopeNorm",
    "BoundaryNorm",
    "PowerNorm",
    "SymLogNorm",
    "CenteredNorm",
    "NoNorm",
]
