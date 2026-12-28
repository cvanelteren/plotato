"""Discrete boundary, power-law, symmetric-log, and identity color normalizations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._norms_linear_log import _apply_norm_scalar_or_array


class BoundaryNorm:
    """Discrete interval color normalization over monotonic ``boundaries``.

    Bins data values into ``len(boundaries) - 1`` contiguous intervals and maps
    each interval index uniformly onto ``[0.0, 1.0]`` for quantized choropleths,
    precipitation classes, and discrete contour colorbars.

    Parameters
    ----------
    boundaries : Sequence[float]
        Monotonically increasing bin edges (at least 2 values) defining the
        discrete color intervals.
    ncolors : int, optional
        Optional target number of discrete colormap levels (retained for
        Matplotlib API compatibility).

    Raises
    ------
    ValueError
        If fewer than 2 boundary values are supplied.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 10.0, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> rain_mm = 42.0 * np.exp(-((X - 5.0) ** 2 + (Y - 5.0) ** 2) / 14.0)
    >>> bounds = [0.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0]
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> m = ax.pcolormesh(X, Y, rain_mm, cmap="Blues", norm=plt.BoundaryNorm(bounds))
    >>> ax.colorbar(m, label="Precipitation ($P$, mm/h)")
    >>> ax.format(xlabel="East ($x$, km)", ylabel="North ($y$, km)", title="Discrete Rainfall Classes")
    >>> svg = fig.to_svg()
    """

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
        """Lower bound given by the first entry of ``boundaries``."""
        return self.boundaries[0]

    @property
    def vmax(self) -> float:
        """Upper bound given by the final entry of ``boundaries``."""
        return self.boundaries[-1]

    def __call__(self, value: object) -> object:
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
        """Serialize this boundary normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="boundary"`` and the list of
            float ``boundaries``.
        """
        return {"kind": "boundary", "boundaries": list(self.boundaries)}

    def __repr__(self) -> str:
        return f"BoundaryNorm(boundaries={self.boundaries!r})"


class PowerNorm:
    r"""Power-law color normalization ``((x - vmin) / (vmax - vmin)) ** gamma``.

    Enhances contrast in low-intensity features when ``gamma < 1`` (for example
    astronomical fluxes or microscopy counts) or highlights upper-tail peaks
    when ``gamma > 1``.

    Parameters
    ----------
    gamma : float
        Strictly positive finite power-law exponent. Values ``< 1`` expand dark
        / low-end contrast; values ``> 1`` compress low values.
    vmin : float, optional
        Lower data bound mapped to ``0.0``. Inferred from data minimum when
        ``None``.
    vmax : float, optional
        Upper data bound mapped to ``1.0``. Inferred from data maximum when
        ``None``.
    clip : bool, default: False
        If ``True``, clamp normalized inputs to ``[0.0, 1.0]`` prior to
        exponentiation.

    Raises
    ------
    ValueError
        If ``gamma`` is not finite or ``gamma <= 0``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-2.5, 2.5, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> counts = 120.0 * np.exp(-(X**2 + Y**2) / 0.9) + 4.0 * np.exp(-((X - 1.4) ** 2 + Y**2) / 0.25)
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> m = ax.pcolormesh(X, Y, counts, cmap="magma", norm=plt.PowerNorm(gamma=0.45, vmin=0.0, vmax=125.0))
    >>> ax.colorbar(m, label="Photon counts ($N$)")
    >>> ax.format(xlabel="Detector ($x$, mm)", ylabel="Detector ($y$, mm)", title=r"Gamma-Stretched PSF ($\gamma = 0.45$)")
    >>> svg = fig.to_svg()
    """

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

    def __call__(self, value: object) -> object:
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
        """Serialize this power-law normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="power"``, ``gamma``, and
            optional ``vmin``, ``vmax``, and ``clip`` entries.
        """
        spec: dict[str, object] = {"kind": "power", "gamma": self.gamma}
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
    """Symmetrical logarithmic color normalization linear inside ``[-linthresh, linthresh]``.

    Combines a linear region around zero with logarithmic tails on both positive
    and negative sides, ideal for signed quantities spanning multiple orders of
    magnitude (such as vorticity, residuals, or current density).

    Parameters
    ----------
    linthresh : float
        Strictly positive finite threshold inside which mapping is linear.
    linscale : float, default: 1.0
        Strictly positive finite factor controlling how many decades of visual
        space the linear band ``[-linthresh, linthresh]`` occupies.
    vmin : float, optional
        Lower data bound mapped to ``0.0``. Inferred from data minimum when
        ``None``.
    vmax : float, optional
        Upper data bound mapped to ``1.0``. Inferred from data maximum when
        ``None``.
    base : float, default: 10.0
        Logarithm base (must be finite and ``> 1.0``).
    clip : bool, default: False
        If ``True``, clamp normalized outputs to ``[0.0, 1.0]``.

    Raises
    ------
    ValueError
        If ``linthresh <= 0``, ``linscale <= 0``, ``base <= 1``, or any parameter
        is non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-3.0, 3.0, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> signed_flux = (X * np.exp(-(X**2 + Y**2) / 2.2)) * 250.0
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> norm = plt.SymLogNorm(linthresh=5.0, linscale=0.8, vmin=-120.0, vmax=120.0)
    >>> m = ax.pcolormesh(X, Y, signed_flux, cmap="RdBu_r", norm=norm)
    >>> ax.colorbar(m, label="Signed flux ($J$, A/m$^2$)")
    >>> ax.format(xlabel="Position ($x$, cm)", ylabel="Position ($y$, cm)", title="Symmetric-Log Dipole Field")
    >>> svg = fig.to_svg()
    """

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

    def __call__(self, value: object) -> object:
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
        """Serialize this symmetric-log normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="symlog"``, ``linthresh``,
            ``linscale``, ``base``, and optional ``vmin``, ``vmax``, ``clip``.
        """
        spec: dict[str, object] = {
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


class NoNorm:
    """Identity pass-through normalization leaving pre-scaled values unchanged.

    Useful when integer or ``[0, 1]`` data already represent direct colormap
    indices or pre-normalized intensities.

    Parameters
    ----------
    vmin : float, optional
        Stored lower reference bound (not applied to values).
    vmax : float, optional
        Stored upper reference bound (not applied to values).
    clip : bool, default: False
        If ``True``, clamp pass-through outputs to ``[0.0, 1.0]``.
    """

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

    def __call__(self, value: object) -> object:
        return _apply_norm_scalar_or_array(
            value, lambda arr: np.clip(arr, 0.0, 1.0) if self.clip else arr
        )

    def to_plotato_spec(self) -> str:
        """Serialize this identity normalization to a Plotato specification string.

        Returns
        -------
        str
            The literal specification identifier ``"none"``.
        """
        return "none"

    def __repr__(self) -> str:
        return "NoNorm()"
