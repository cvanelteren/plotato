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
    """Logarithmic color normalization mapping strictly positive values to ``[0, 1]``.

    Maps ``x > 0`` via ``(log10(x) - log10(vmin)) / (log10(vmax) - log10(vmin))``.
    Non-positive values evaluate to ``NaN``; when ``vmin`` or ``vmax`` is omitted,
    bounds are inferred from the positive finite data entries.

    Parameters
    ----------
    vmin : float, optional
        Positive lower data bound mapped to ``0.0``. Inferred from data when
        ``None``.
    vmax : float, optional
        Positive upper data bound mapped to ``1.0``. Inferred from data when
        ``None``.
    clip : bool, default: False
        If ``True``, clamp out-of-range normalized outputs to ``[0.0, 1.0]``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-3.0, 3.0, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> intensity = 10.0 ** (2.5 * np.exp(-(X**2 + Y**2) / 3.0))
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> m = ax.pcolormesh(X, Y, intensity, cmap="viridis", norm=plt.LogNorm(vmin=1.0, vmax=300.0))
    >>> ax.colorbar(m, label="Spectral flux ($I$)")
    >>> ax.format(xlabel="Offset ($x$, mm)", ylabel="Offset ($y$, mm)", title="Log-Normalized Beam Intensity")
    >>> svg = fig.to_svg()
    """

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
        """Serialize this logarithmic normalization to a Plotato specification value.

        Returns
        -------
        str or dict[str, Any]
            ``"log"`` when all bounds/clipping options are default, otherwise a
            dictionary with ``kind``, ``vmin``, ``vmax``, and ``clip`` keys.
        """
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
    r"""Diverging two-slope color normalization centered at ``vcenter``.

    Linearly maps ``[vmin, vcenter]`` to ``[0.0, 0.5]`` and ``[vcenter, vmax]``
    to ``[0.5, 1.0]``, allowing asymmetric positive and negative data ranges to
    share a single neutral midpoint color.

    Parameters
    ----------
    vcenter : float, default: 0.0
        Data value anchored at the colormap midpoint (``0.5``).
    vmin : float, optional
        Lower data bound mapped to ``0.0``. Inferred from data minimum when
        ``None``.
    vmax : float, optional
        Upper data bound mapped to ``1.0``. Inferred from data maximum when
        ``None``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-2.0, 2.0, 36)
    >>> X, Y = np.meshgrid(x, x)
    >>> anomaly = 3.2 * np.exp(-((X - 0.5) ** 2 + Y**2)) - 1.1 * np.exp(-((X + 0.7) ** 2 + Y**2))
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> norm = plt.TwoSlopeNorm(vcenter=0.0, vmin=-1.2, vmax=3.2)
    >>> m = ax.pcolormesh(X, Y, anomaly, cmap="coolwarm", norm=norm)
    >>> ax.colorbar(m, label=r"Temperature anomaly ($\Delta T$, K)")
    >>> ax.format(xlabel="East ($x$, km)", ylabel="North ($y$, km)", title="Asymmetric Thermal Anomaly")
    >>> svg = fig.to_svg()
    """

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
        """Serialize this two-slope normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="twoslope"``, ``vcenter``, and
            optional ``vmin`` and ``vmax`` entries.
        """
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


class SeaLevelNorm:
    """Split bathymetric/hypsometric normalization anchored at sea level (``0 m`` by default).

    Values strictly below ``sea_level`` map into ``[0, 127/255]`` (the bathymetric
    half of split 256-entry colormaps such as ``"topo_hypsometric"``,
    ``"swiss_relief"``, ``"ocean_bathy"``, and ``"etopo_editorial"``) and values
    at or above ``sea_level`` map into ``[128/255, 1]`` (the hypsometric land
    half), preserving a crisp shoreline break with zero cross-boundary color
    bleeding.

    Parameters
    ----------
    sea_level : float, default: 0.0
        Elevation threshold separating bathymetric (``< sea_level``) and
        terrestrial (``>= sea_level``) halves of the colormap. Must be finite.
    vmin : float, optional
        Deepest bathymetric elevation mapped to ``0.0``. Inferred from the
        minimum finite data value when ``None``.
    vmax : float, optional
        Highest terrestrial elevation mapped to ``1.0``. Inferred from the
        maximum finite data value when ``None``.
    clip : bool, default: False
        If ``True``, clamp normalized outputs to ``[0.0, 1.0]``.

    Raises
    ------
    ValueError
        If ``sea_level`` is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-100.0, 100.0, 48)
    >>> X, Y = np.meshgrid(x, x)
    >>> elev_m = 2600.0 * np.exp(-((X - 25.0) ** 2 + Y**2) / 1400.0) - 3800.0 * np.exp(-((X + 40.0) ** 2 + Y**2) / 1800.0)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> norm = plt.SeaLevelNorm(sea_level=0.0, vmin=-4000.0, vmax=2800.0)
    >>> m = ax.pcolormesh(X, Y, elev_m, cmap="topo_hypsometric", norm=norm)
    >>> ax.colorbar(m, label="Elevation ($z$, m)")
    >>> ax.format(xlabel="Cross-shelf ($x$, km)", ylabel="Along-shelf ($y$, km)", title="Coastal Bathymetry & Relief")
    >>> svg = fig.to_svg()
    """

    kind: str = "sealevel"

    def __init__(
        self,
        sea_level: float = 0.0,
        vmin: float | None = None,
        vmax: float | None = None,
        *,
        clip: bool = False,
    ) -> None:
        sl = float(sea_level)
        if not math.isfinite(sl):
            raise ValueError(f"sea_level must be finite, got {sea_level!r}")
        self.kind = "sealevel"
        self.sea_level = sl
        self.vcenter = sl
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None
        self.clip = bool(clip)

    def __call__(self, value: Any) -> Any:
        ocean_top = 127.0 / 255.0
        land_base = 128.0 / 255.0

        def _eval(arr: np.ndarray) -> np.ndarray:
            nan_mask = np.isnan(arr)
            finite = arr[np.isfinite(arr)]
            lo = (
                self.vmin
                if self.vmin is not None
                else (float(np.min(finite)) if finite.size else self.sea_level - 1.0)
            )
            hi = (
                self.vmax
                if self.vmax is not None
                else (float(np.max(finite)) if finite.size else self.sea_level + 1.0)
            )
            sl = self.sea_level
            lo_span = sl - lo
            hi_span = hi - sl
            below = (
                np.zeros_like(arr, dtype=np.float64)
                if lo_span <= 1e-30
                else np.clip(ocean_top * (arr - lo) / lo_span, 0.0, ocean_top)
            )
            above = (
                np.full_like(arr, land_base, dtype=np.float64)
                if hi_span <= 1e-30
                else np.clip(
                    land_base + (1.0 - land_base) * (arr - sl) / hi_span,
                    land_base,
                    1.0,
                )
            )
            res = np.where(arr < sl, below, above)
            if self.clip:
                res = np.clip(res, 0.0, 1.0)
            return np.where(nan_mask, np.nan, res)

        return _apply_norm_scalar_or_array(value, _eval)

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this sea-level normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="sealevel"``, ``sea_level``,
            and optional ``vmin``, ``vmax``, and ``clip`` entries.
        """
        spec: dict[str, Any] = {"kind": "sealevel", "sea_level": self.sea_level}
        if self.vmin is not None:
            spec["vmin"] = self.vmin
        if self.vmax is not None:
            spec["vmax"] = self.vmax
        if self.clip:
            spec["clip"] = self.clip
        return spec

    def __repr__(self) -> str:
        return (
            f"SeaLevelNorm(sea_level={self.sea_level!r}, "
            f"vmin={self.vmin!r}, vmax={self.vmax!r})"
        )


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
        """Serialize this power-law normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="power"``, ``gamma``, and
            optional ``vmin``, ``vmax``, and ``clip`` entries.
        """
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
        """Serialize this symmetric-log normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="symlog"``, ``linthresh``,
            ``linscale``, ``base``, and optional ``vmin``, ``vmax``, ``clip``.
        """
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
    r"""Symmetric color normalization centered on ``vcenter`` with optional ``halfrange``.

    Maps ``[vcenter - halfrange, vcenter + halfrange]`` linearly onto
    ``[0.0, 1.0]`` with ``vcenter`` fixed at ``0.5``. When ``halfrange`` is
    omitted, it is automatically inferred from ``max(abs(data - vcenter))``.

    Parameters
    ----------
    vcenter : float, default: 0.0
        Finite central reference value mapped to ``0.5``.
    halfrange : float, optional
        Non-negative finite half-width around ``vcenter``. Auto-computed from
        the data when ``None``.
    clip : bool, default: False
        If ``True``, clamp normalized outputs to ``[0.0, 1.0]``.

    Raises
    ------
    ValueError
        If ``vcenter`` is non-finite or ``halfrange`` is negative or non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-2.0, 2.0, 36)
    >>> X, Y = np.meshgrid(x, x)
    >>> corr = np.sin(X) * np.cos(Y) * 0.85
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> m = ax.pcolormesh(X, Y, corr, cmap="coolwarm", norm=plt.CenteredNorm(vcenter=0.0, halfrange=1.0))
    >>> ax.colorbar(m, label="Correlation ($r$)")
    >>> ax.format(xlabel=r"Lag ($\Delta x$)", ylabel=r"Lag ($\Delta y$)", title="Zero-Centered Correlation Surface")
    >>> svg = fig.to_svg()
    """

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
        """Lower symmetric bound ``vcenter - halfrange`` (or ``None`` if unset)."""
        return None if self.halfrange is None else self.vcenter - self.halfrange

    @vmin.setter
    def vmin(self, value: float | None) -> None:
        if value is not None:
            self.halfrange = abs(self.vcenter - float(value))

    @property
    def vmax(self) -> float | None:
        """Upper symmetric bound ``vcenter + halfrange`` (or ``None`` if unset)."""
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
        """Serialize this centered normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Specification dictionary with ``kind="centered"``, ``vcenter``, and
            optional ``halfrange`` and ``clip`` entries.
        """
        spec: dict[str, Any] = {"kind": "centered", "vcenter": self.vcenter}
        if self.halfrange is not None:
            spec["halfrange"] = self.halfrange
        if self.clip:
            spec["clip"] = self.clip
        return spec

    def __repr__(self) -> str:
        return f"CenteredNorm(vcenter={self.vcenter!r}, halfrange={self.halfrange!r}, clip={self.clip!r})"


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

    def __call__(self, value: Any) -> Any:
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


__all__ = [
    "LogNorm",
    "TwoSlopeNorm",
    "SeaLevelNorm",
    "BoundaryNorm",
    "PowerNorm",
    "SymLogNorm",
    "CenteredNorm",
    "NoNorm",
]
