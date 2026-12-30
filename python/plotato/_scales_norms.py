"""Linear, discrete, diverging, and segmented color normalization descriptors and ``Norm`` factory."""

from __future__ import annotations

import logging

import math
from collections.abc import Sequence
from typing import Any
from ._typing import NormLike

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

_LOGGER = logging.getLogger("plotato")


class LinearNorm:
    """Linear scalar normalization mapping ``[vmin, vmax]`` to ``[0, 1]``.

    Parameters
    ----------
    vmin : float, optional
        Lower data bound mapped to ``0.0``. Inferred from data minimum when
        ``None``.
    vmax : float, optional
        Upper data bound mapped to ``1.0``. Inferred from data maximum when
        ``None``.
    clip : bool, default: False
        If ``True``, clamp out-of-range outputs to ``[0.0, 1.0]``.
    """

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

    def __call__(self, value: object) -> object:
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
        """Serialize this linear normalization to the ``"linear"`` specification string.

        Returns
        -------
        str
            The literal specification identifier ``"linear"``.
        """
        return "linear"

    def __repr__(self) -> str:
        return f"LinearNorm(vmin={self.vmin!r}, vmax={self.vmax!r}, clip={self.clip!r})"


Normalize = LinearNorm


class DiscreteNorm:
    """Discrete meta-normalizer binning values across ``levels`` with optional inner ``norm``.

    Parameters
    ----------
    levels : Sequence[float] or int
        Strictly monotonic sequence of at least 2 level boundaries, or an
        integer count ``>= 2`` generating evenly spaced levels between ``vmin``
        and ``vmax``.
    norm : str, tuple, or Norm instance, optional
        Optional continuous inner normalizer (for example ``"log"`` or
        ``DivergingNorm``) applied prior to discrete binning.
    unique : {"neither", "min", "max", "both"}, optional
        Control whether out-of-range underflow/overflow bins receive distinct
        endpoint colors.
    step : float, optional
        Fractional color-step offset used for out-of-range unique colors
        (defaults to ``0.5``).
    clip : bool, default: False
        If ``True``, clamp normalized outputs to ``[0.0, 1.0]``.
    vmin : float, optional
        Lower bound for generated levels and normalization range.
    vmax : float, optional
        Upper bound for generated levels and normalization range.

    Raises
    ------
    ValueError
        If ``unique`` is invalid, fewer than 2 levels are supplied, or levels
        are not strictly monotonic.
    """

    kind: str = "boundary"

    def __init__(
        self,
        levels: Sequence[float] | int,
        norm: NormLike | None = None,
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
            except AttributeError as _exc:
                _LOGGER.debug(
                    "_scales_norms.__init__: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
            try:
                if getattr(self.norm, "vmax", None) is None:
                    self.norm.vmax = self.levels[-1]
            except AttributeError as _exc:
                _LOGGER.debug(
                    "_scales_norms.__init__: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
            levels_arr = np.asarray(self.levels, dtype=np.float64)
            self._bins = levels_arr
            mids = np.zeros(levels_arr.size + 1, dtype=np.float64)
            mids[1:-1] = 0.5 * (levels_arr[1:] + levels_arr[:-1])
            mids[0], mids[-1] = mids[1], mids[-2]
            dest = np.asarray(np.ma.filled(self.norm(mids), np.nan), dtype=np.float64)
            if self.unique in ("min", "both") and dest.size >= 3:
                dest[0] = float(
                    np.clip(dest[1] + self.step * (dest[1] - dest[2]), 0.0, 1.0)
                )
            if self.unique in ("max", "both") and dest.size >= 3:
                dest[-1] = float(
                    np.clip(dest[-2] + self.step * (dest[-2] - dest[-3]), 0.0, 1.0)
                )
            self._dest = dest
        else:
            self.norm = None
            self.kind = "boundary"
            self._bins = np.asarray(self.levels, dtype=np.float64)
            self._dest = np.array([], dtype=np.float64)

    def __call__(self, value: Any) -> object:
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        if self.norm is not None:
            idx = np.clip(
                np.searchsorted(self._bins, arr, side="right"), 0, len(self._dest) - 1
            )
            res = self._dest[idx]
            if np.any(np.isnan(arr)):
                res = np.where(np.isnan(arr), np.nan, res)
        else:
            edges_arr = np.asarray(self.levels, dtype=np.float64)
            nbins = len(edges_arr) - 1
            idx = np.searchsorted(edges_arr, arr, side="right") - 1
            idx = np.clip(idx, 0, nbins - 1)
            # Match Rust ColorNorm::Boundary bin midpoints `(idx + 0.5) / nbins`
            res = (idx.astype(np.float64) + 0.5) / float(nbins)
            if np.any(np.isnan(arr)):
                res = np.where(np.isnan(arr), np.nan, res)
        if self.descending:
            res = 1.0 - res
        if self.clip:
            res = np.clip(res, 0.0, 1.0)
        return float(res.item()) if is_scalar else res

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this discrete normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary with ``kind="discrete"`` (when wrapping an inner norm) or
            ``kind="boundary"``, together with ``boundaries``.
        """
        if self.norm is not None:
            inner_spec = (
                self.norm.to_plotato_spec()
                if hasattr(self.norm, "to_plotato_spec")
                else getattr(self.norm, "kind", "linear")
            )
            spec: dict[str, object] = {
                "kind": "discrete",
                "boundaries": list(self.boundaries),
                "inner": inner_spec,
            }
            inner_vmin = getattr(self.norm, "vmin", None)
            inner_vmax = getattr(self.norm, "vmax", None)
            if inner_vmin is not None:
                spec["inner_vmin"] = float(inner_vmin)
            if inner_vmax is not None:
                spec["inner_vmax"] = float(inner_vmax)
            if self.unique is not None:
                spec["unique"] = self.unique
            if self.descending:
                spec["descending"] = True
            return spec
        if self.descending:
            return {
                "kind": "discrete",
                "boundaries": list(self.boundaries),
                "inner": {"kind": "boundary", "boundaries": list(self.boundaries)},
                "descending": True,
            }
        return {"kind": "boundary", "boundaries": list(self.boundaries)}

    def __repr__(self) -> str:
        return (
            f"DiscreteNorm(levels={self.levels!r}, norm={self.norm!r}, "
            f"unique={self.unique!r}, clip={self.clip!r})"
        )


class DivergingNorm:
    """Diverging normalization centered around ``vcenter`` with optional symmetric ``fair`` scaling.

    Parameters
    ----------
    vcenter : float, default: 0.0
        Finite central reference value anchored at colormap midpoint ``0.5``.
    vmin : float, optional
        Lower data bound mapped to ``0.0`` (or symmetrically adjusted when
        ``fair=True``). Inferred from data minimum when ``None``.
    vmax : float, optional
        Upper data bound mapped to ``1.0`` (or symmetrically adjusted when
        ``fair=True``). Inferred from data maximum when ``None``.
    fair : bool, default: True
        If ``True``, scale both sides using ``max(|vcenter - vmin|, |vmax - vcenter|)``
        so equal data magnitudes receive equal perceptual contrast on both sides
        of ``vcenter``. If ``False``, stretch each side independently like
        ``TwoSlopeNorm``.
    clip : bool, default: False
        If ``True``, clamp normalized outputs to ``[0.0, 1.0]``.

    Raises
    ------
    ValueError
        If ``vcenter`` is not finite.
    """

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

    def __call__(self, value: object) -> object:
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
        """Serialize this diverging normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="diverging"``, ``vcenter``, ``fair``,
            and optional ``vmin``, ``vmax``, and ``clip`` keys.
        """
        spec: dict[str, object] = {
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
    """Piecewise linear normalization across uneven ``levels`` into ``[0, 1]``.

    Maps consecutive intervals between ``levels`` onto equal color-space steps
    so unevenly spaced scientific contour levels receive uniform visual contrast.

    Parameters
    ----------
    levels : Sequence[float]
        Strictly monotonic sequence of at least 2 level boundaries.
    vmin : float, optional
        Lower reference bound (defaults to ``min(levels)``).
    vmax : float, optional
        Upper reference bound (defaults to ``max(levels)``).
    clip : bool, default: False
        If ``True``, clamp normalized outputs to ``[0.0, 1.0]``.
    vcenter : float, optional
        Optional finite central value anchored at ``0.5`` in normalized space.
    fair : bool, default: False
        When ``vcenter`` is set, use symmetric index scaling on both sides of
        ``vcenter`` if ``True``.

    Raises
    ------
    ValueError
        If fewer than 2 levels are given, levels are not strictly monotonic, or
        ``vcenter`` is non-finite.
    """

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

    def __call__(self, value: object) -> object:
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        res = np.interp(arr, self._xp, self._fp)
        if self.clip:
            res = np.clip(res, 0.0, 1.0)
        return float(res.item()) if is_scalar else res

    def inverse(self, value: object) -> Any:
        """Invert normalized ``[0, 1]`` value(s) back into piecewise data coordinates.

        Parameters
        ----------
        value : float or array-like of float
            Normalized scalar or array in ``[0, 1]`` to map back to data space.

        Returns
        -------
        float or numpy.ndarray
            Interpolated data-space value(s) matching scalar or array input.
        """
        is_scalar = np.isscalar(value)
        arr = np.asarray(value, dtype=np.float64)
        res = np.interp(arr, self._fp, self._xp)
        return float(res.item()) if is_scalar else res

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this segmented normalization to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "segmented", "levels": list(self.levels)}``.
        """
        return {"kind": "segmented", "levels": list(self.levels)}

    def __repr__(self) -> str:
        return (
            f"SegmentedNorm(levels={self.levels!r}, vmin={self.vmin!r}, "
            f"vmax={self.vmax!r}, vcenter={self.vcenter!r})"
        )


def _coerce_mpl_norm(norm: NormLike) -> object:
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
        boundaries_arg: Any = norm.boundaries
        return BoundaryNorm(boundaries_arg, ncolors=getattr(norm, "Ncmap", None))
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


def Norm(norm: NormLike, *args: Any, **kwargs: Any) -> Any:
    """Factory returning a color normalization descriptor from a name, tuple, levels, or instance.

    Parameters
    ----------
    norm : str, tuple, Sequence[float], Norm instance, matplotlib.colors.Normalize, or None
        Normalization name (``"linear"``, ``"none"``, ``"log"``, ``"discrete"``,
        ``"boundary"``, ``"diverging"``, ``"twoslope"``, ``"sealevel"``,
        ``"segmented"``, ``"power"``, ``"symlog"``, ``"centered"``), a tuple
        ``(name, *params)``, a monotonic level sequence for ``DiscreteNorm``, a
        Matplotlib ``Normalize`` object, an existing Plotato norm instance, or
        ``None`` (defaults to ``LinearNorm``).
    *args : Any
        Positional constructor arguments forwarded to the resolved norm class.
    **kwargs : Any
        Keyword constructor arguments forwarded to the resolved norm class.

    Returns
    -------
    LinearNorm, LogNorm, DiscreteNorm, DivergingNorm, TwoSlopeNorm, SeaLevelNorm, SegmentedNorm, BoundaryNorm, PowerNorm, SymLogNorm, CenteredNorm, or NoNorm
        Instantiated or coerced Plotato color normalization descriptor.

    Raises
    ------
    ValueError
        If ``norm`` is an unrecognized string name.
    TypeError
        If ``norm`` has an unsupported type.
    """
    if isinstance(norm, _NORM_TYPES):
        return norm
    mpl_norm = _coerce_mpl_norm(norm)
    if mpl_norm is not None:
        return mpl_norm
    if norm is None:
        return LinearNorm(*args, **kwargs)
    if isinstance(norm, tuple):
        norm_t: Any = norm
        if len(norm_t) >= 1 and isinstance(norm_t[0], str):
            return Norm(norm_t[0], *norm_t[1:], *args, **kwargs)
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
        levels_arg: object = norm
        return DiscreteNorm(levels_arg, *args, **kwargs)
    raise TypeError(
        f"Norm expects a string, tuple, sequence of levels, or norm instance, got {type(norm).__name__}"
    )
