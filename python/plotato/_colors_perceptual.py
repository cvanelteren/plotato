"""Perceptually uniform ``PerceptualColormap`` and colormap name resolution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from ._typing import ColorLike, ColorSequence

import numpy as np

from ._colors_cmap import Colormap
from ._colors_cmap_helpers import (
    _format_cmap_suffixes,
    _lookup_builtin_stops,
    _lookup_custom_cmap,
    _split_cmap_suffixes,
)
from ._colors_convert import (
    _clamp01,
    _normalize_space,
    parse_color_rgba,
    to_rgba,
)
from ._colors_data import _BUILTIN_COLORMAPS
from ._colors_manip import to_xyza
from ._colors_subclasses import ContinuousColormap


def _interp_perceptual(
    xyz0: tuple[float, float, float, float],
    xyz1: tuple[float, float, float, float],
    frac: float,
    space: str,
) -> tuple[float, float, float, float]:
    sp = _normalize_space(space)
    if sp in ("hcl", "hsl", "hpl", "hls", "hsv"):
        h0, c0, l0, a0 = xyz0
        h1, c1, l1, a1 = xyz1
        # Shortest angular path unless one endpoint is near achromatic
        if c0 < 1e-4:
            h = h1
        elif c1 < 1e-4:
            h = h0
        else:
            dh = ((h1 - h0 + 180.0) % 360.0) - 180.0
            h = (h0 + frac * dh) % 360.0
        c = c0 + frac * (c1 - c0)
        lum = l0 + frac * (l1 - l0)
        a = a0 + frac * (a1 - a0)
        return to_rgba((h, c, lum, a), space=sp)
    return (
        xyz0[0] + frac * (xyz1[0] - xyz0[0]),
        xyz0[1] + frac * (xyz1[1] - xyz0[1]),
        xyz0[2] + frac * (xyz1[2] - xyz0[2]),
        xyz0[3] + frac * (xyz1[3] - xyz0[3]),
    )


class PerceptualColormap(Colormap):
    """Perceptually uniform colormap interpolating stops in HCL (or HSLuv/HPLuv/HLS/HSV) space.

    Parameters
    ----------
    colors : Sequence[Any] or Mapping[str, Any]
        Sequence of stop colors (interpolated along shortest hue paths in
        ``space``) or a channel segmentdata mapping.
    name : str, default: "custom"
        Colormap name.
    N : int, default: 256
        LUT resolution (must be ``>= 2``).
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv", "rgb"}, default: "hcl"
        Perceptual color space used for stop interpolation.
    gamma : float, default: 1.0
        Gamma exponent applied to the normalized ramp.
    alpha : float, optional
        Optional uniform opacity override in ``[0.0, 1.0]``.
    cyclic : bool, default: False
        Mark colormap as cyclic.
    left : float, default: 0.0
        Lower fractional slice bound in ``[0.0, 1.0)``.
    right : float, default: 1.0
        Upper fractional slice bound in ``(0.0, 1.0]``.
    reverse : bool, default: False
        If ``True``, reverse colormap direction.
    discrete : int, optional
        Optional discrete bin count.
    """

    def __init__(
        self,
        colors: Sequence[Any] | Mapping[str, Any],
        name: str = "custom",
        N: int = 256,
        space: str = "hcl",
        gamma: float = 1.0,
        alpha: float | None = None,
        cyclic: bool = False,
        left: float = 0.0,
        right: float = 1.0,
        reverse: bool = False,
        discrete: int | None = None,
    ) -> None:
        n_lut = int(N)
        if n_lut < 2:
            raise ValueError(f"N must be >= 2, got {N!r}")
        self.N = n_lut
        self.space = _normalize_space(space)
        self.gamma = float(gamma)
        self.cyclic = bool(cyclic)

        if isinstance(colors, Mapping):
            cont = ContinuousColormap(
                colors, name=name, N=n_lut, gamma=gamma, alpha=alpha, cyclic=cyclic
            )
            stops = cont._stops
        elif isinstance(colors, Sequence) and not isinstance(colors, (str, bytes)):
            if len(colors) == 0:
                raise ValueError("PerceptualColormap requires at least 1 color")
            if len(colors) == 1:
                stops = [parse_color_rgba(colors[0])] * n_lut
            else:
                xyz_stops = [to_xyza(c, space=self.space) for c in colors]
                xs = np.linspace(0.0, 1.0, n_lut) ** self.gamma
                stops = []
                m = len(xyz_stops) - 1
                for x in xs:
                    scaled = float(x) * m
                    lo = min(int(math.floor(scaled)), m - 1)
                    frac = scaled - lo
                    stops.append(
                        _interp_perceptual(
                            xyz_stops[lo], xyz_stops[lo + 1], frac, self.space
                        )
                    )
        else:
            raise TypeError(
                "PerceptualColormap expects a sequence of colors or segmentdata mapping"
            )

        if alpha is not None:
            a_val = _clamp01(float(alpha))
            stops = [(r, g, b, a_val) for r, g, b, _ in stops]

        self.base_name = str(name)
        self._stops = stops
        self._is_builtin = False
        self.left = float(left)
        self.right = float(right)
        if not (0.0 <= self.left < self.right <= 1.0):
            raise ValueError("left and right must satisfy 0.0 <= left < right <= 1.0")
        self.reverse = bool(reverse)
        self.discrete = int(discrete) if discrete is not None else None
        self.shift = 0.0
        self.cut_val = None
        self._alpha = alpha
        self._cyclic = self.cyclic
        self.listmode = None
        self._under = None
        self._over = None
        self._bad = None
        self.name = f"{self.base_name}_r" if self.reverse else self.base_name

    @classmethod
    def from_list(
        cls,
        name: str | Sequence[object],
        colors: Sequence[object] | None = None,
        N: int = 256,
        space: str = "hcl",
        gamma: float = 1.0,
        alpha: float | None = None,
        cyclic: bool = False,
    ) -> PerceptualColormap:
        """Create a ``PerceptualColormap`` by interpolating ``colors`` in ``space``.

        Parameters
        ----------
        name : str or Sequence[Any]
            Colormap name, or the color list directly when ``colors`` is omitted.
        colors : Sequence[Any], optional
            Sequence of color specifications to interpolate perceptually.
        N : int, default: 256
            Number of LUT samples.
        space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv", "rgb"}, default: "hcl"
            Interpolation color space.
        gamma : float, default: 1.0
            Gamma exponent applied along the ramp.
        alpha : float, optional
            Optional uniform opacity override in ``[0.0, 1.0]``.
        cyclic : bool, default: False
            Mark colormap as cyclic.

        Returns
        -------
        PerceptualColormap
            Perceptually interpolated colormap.
        """
        if colors is None and not isinstance(name, str):
            colors = name
            name = "custom"
        elif colors is None:
            raise TypeError("from_list() missing required 'colors' sequence")
        return cls(
            colors,
            name=str(name),
            N=N,
            space=space,
            gamma=gamma,
            alpha=alpha,
            cyclic=cyclic,
        )

    @classmethod
    def from_color(
        cls,
        name: str,
        color: ColorLike | ColorSequence,
        fade: float = 98.0,
        space: str = "hcl",
        N: int = 256,
    ) -> PerceptualColormap:
        """Create a monochromatic perceptual colormap fading from ``fade`` luminance to ``color``.

        Parameters
        ----------
        name : str
            Colormap name.
        color : str, tuple, or array-like
            Target endpoint color specification (hex string, named color, or RGB/RGBA tuple).
        fade : float, default: 98.0
            Starting lightness/luminance value (typically near white ``98.0``).
        space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "hcl"
            Perceptual color space for the fade ramp.
        N : int, default: 256
            Number of LUT samples.

        Returns
        -------
        PerceptualColormap
            Monochromatic perceptual ramp colormap.
        """
        h, c, lum, a = to_xyza(color, space=space)
        start = to_rgba((h, 0.05 * c, float(fade), a), space=space)
        end = to_rgba((h, c, lum, a), space=space)
        return cls([start, end], name=name, N=N, space=space)

    @classmethod
    def from_hsl(
        cls,
        name: str,
        hue: float | tuple[float, float] = 0.0,
        saturation: float | tuple[float, float] = 80.0,
        luminance: float | tuple[float, float] = (95.0, 20.0),
        space: str = "hcl",
        N: int = 256,
    ) -> PerceptualColormap:
        """Create a perceptual colormap by ramping hue, saturation, and luminance tuples.

        Parameters
        ----------
        name : str
            Colormap name.
        hue : float or tuple[float, float], default: 0.0
            Constant hue angle or ``(start_hue, end_hue)`` ramp in degrees.
        saturation : float or tuple[float, float], default: 80.0
            Constant saturation/chroma or ``(start_sat, end_sat)`` ramp.
        luminance : float or tuple[float, float], default: (95.0, 20.0)
            Constant luminance or ``(start_lum, end_lum)`` ramp.
        space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "hcl"
            Perceptual color space for evaluating the channel ramps.
        N : int, default: 256
            Number of LUT samples.

        Returns
        -------
        PerceptualColormap
            Constructed perceptual colormap.
        """
        h0, h1 = (
            (float(hue[0]), float(hue[1]))
            if isinstance(hue, (tuple, list))
            else (float(hue), float(hue))
        )
        s0, s1 = (
            (float(saturation[0]), float(saturation[1]))
            if isinstance(saturation, (tuple, list))
            else (float(saturation), float(saturation))
        )
        l0, l1 = (
            (float(luminance[0]), float(luminance[1]))
            if isinstance(luminance, (tuple, list))
            else (float(luminance), float(luminance))
        )
        ts = np.linspace(0.0, 1.0, int(N))
        colors = [
            to_rgba(
                (h0 + t * (h1 - h0), s0 + t * (s1 - s0), l0 + t * (l1 - l0)),
                space=space,
            )
            for t in ts
        ]
        return cls(colors, name=name, N=int(N), space=space)


def resolve_cmap_name(cmap: str | Colormap | None) -> str | None:
    """Convert a ``Colormap`` helper, Matplotlib colormap, or string into a canonical Plotato name.

    Parameters
    ----------
    cmap : str, Colormap, or None
        Colormap name (including ``_r``/``_s`` suffixes), ``Colormap`` instance,
        object exposing ``.name``, or ``None``.

    Returns
    -------
    str or None
        Canonical Plotato colormap name string, or ``None`` if ``cmap`` is ``None``.
    """
    if cmap is None:
        return None
    if isinstance(cmap, Colormap):
        return cmap.to_plotato_name()
    if (
        not isinstance(cmap, str)
        and hasattr(cmap, "name")
        and isinstance(getattr(cmap, "name", None), str)
    ):
        return resolve_cmap_name(cmap.name)
    raw_base, rev, shifted = _split_cmap_suffixes(str(cmap))
    if not raw_base:
        return str(cmap)
    custom = _lookup_custom_cmap(raw_base)
    if custom is not None:
        base = custom.base_name
        eff_rev = custom.reverse ^ rev
        eff_shift = (custom.shift + (180.0 if shifted else 0.0)) % 360.0
        return _format_cmap_suffixes(base, eff_rev, eff_shift)
    key = raw_base.lower()
    if key in _BUILTIN_COLORMAPS:
        canon, _ = _BUILTIN_COLORMAPS[key]
        return _format_cmap_suffixes(canon, rev, 180.0 if shifted else 0.0)
    if _lookup_builtin_stops(raw_base) is not None:
        return _format_cmap_suffixes(raw_base, rev, 180.0 if shifted else 0.0)
    return str(cmap)
