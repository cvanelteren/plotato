"""Pure-Rust terrain hillshading and cartographic illumination (`LightSource`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any
from ._typing import ColorLike
from ._typing import ArrayLike, ColormapLike, DataContainer, NormLike

import numpy as np

from ._plotato import (
    blend_hillshade_rgba_py as _rust_blend_rgba,
    compute_hillshade_py as _rust_compute_hillshade,
    horn_gradient_py as _rust_horn_gradient,
    shade_elevation_rgba_py as _rust_shade_elevation_rgba,
)
from .colors import Colormap


def _coerce_origin_lower(origin: str | None) -> bool:
    if origin is None:
        return False
    val = str(origin).strip().lower()
    if val in ("upper", "top", "north_up", "north-up"):
        return False
    if val in ("lower", "bottom", "south_up", "south-up"):
        return True
    raise ValueError(f"origin must be 'upper' or 'lower', got {origin!r}")


def _coerce_rgb_u8(rgb: ColorLike) -> tuple[np.ndarray, bool]:
    """Convert `(H, W, 3|4)` float `[0, 1]` or uint8 array into contiguous RGBA uint8."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"rgb must have shape (nrows, ncols, 3) or (nrows, ncols, 4), got {arr.shape}"
        )
    was_uint8 = arr.dtype == np.uint8
    if was_uint8:
        if arr.shape[2] == 4:
            return np.ascontiguousarray(arr, dtype=np.uint8), True
        out = np.empty((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
        out[:, :, :3] = arr
        out[:, :, 3] = 255
        return out, True

    f = np.asarray(arr, dtype=np.float64)
    out = np.empty((f.shape[0], f.shape[1], 4), dtype=np.uint8)
    valid = np.all(np.isfinite(f), axis=2)
    clipped = np.clip(np.where(np.isfinite(f), f, 0.0), 0.0, 1.0)
    out[:, :, :3] = np.rint(clipped[:, :, :3] * 255.0).astype(np.uint8)
    if f.shape[2] == 4:
        alpha = np.rint(clipped[:, :, 3] * 255.0).astype(np.uint8)
        out[:, :, 3] = np.where(valid, alpha, 0)
    else:
        out[:, :, 3] = np.where(valid, 255, 0)
    return out, False


def _coerce_lights(
    lights: Sequence[Sequence[float]] | None,
) -> list[tuple[float, float, float]] | None:
    if lights is None:
        return None
    out: list[tuple[float, float, float]] = []
    for item in lights:
        if len(item) == 2:
            az, alt = float(item[0]), float(item[1])
            w = 1.0
        elif len(item) == 3:
            az, alt, w = float(item[0]), float(item[1]), float(item[2])
        else:
            raise ValueError(
                f"each light entry must be (azdeg, altdeg) or (azdeg, altdeg, weight), got {item!r}"
            )
        out.append((az, alt, w))
    return out


def _resolve_cmap_and_lut(
    cmap: ColormapLike,
) -> tuple[str | None, list[list[int]] | None]:
    if cmap is None:
        return None, None
    if isinstance(cmap, str):
        s = cmap.strip()
        return (s if s else None), None
    if isinstance(cmap, Colormap):
        if (
            cmap._is_builtin
            and not getattr(cmap, "_reversed", False)
            and getattr(cmap, "_shift", 0.0) == 0.0
        ):
            return cmap.name, None
        return cmap.name, cmap.to_lut(256)
    # Duck-typed Matplotlib colormap fallback
    if callable(cmap):
        ts = np.linspace(0.0, 1.0, 256)
        rgba = np.asarray(cmap(ts), dtype=np.float64)
        if rgba.ndim == 2 and rgba.shape[1] in (3, 4):
            lut = []
            for row in rgba:
                r = int(round(max(0.0, min(1.0, float(row[0]))) * 255))
                g = int(round(max(0.0, min(1.0, float(row[1]))) * 255))
                b = int(round(max(0.0, min(1.0, float(row[2]))) * 255))
                a = (
                    int(round(max(0.0, min(1.0, float(row[3]))) * 255))
                    if rgba.shape[1] == 4
                    else 255
                )
                lut.append([r, g, b, a])
            return getattr(cmap, "name", "custom"), lut
    raise TypeError(f"unsupported colormap {cmap!r}")


class LightSource:
    """Pure-Rust terrain illumination engine supporting Horn (1981) and Swiss multi-directional relief.

    Parameters
    ----------
    azdeg : float, default 315.0
        Compass azimuth of the primary light source in degrees clockwise from North
        (``0`` = N, ``90`` = E, ``180`` = S, ``270`` = W, ``315`` = NW).
    altdeg : float, default 45.0
        Solar elevation angle above the horizon in degrees (``0`` to ``90``).
    multidirectional : bool, default False
        When ``True`` (or constructed via ``LightSource.swiss(...)``), uses a 4-azimuth
        Swiss-style oblique blend around ``azdeg`` with Mark (1992) aspect weighting so
        ridges of every orientation show crisp relief.
    lights : sequence of (azdeg, altdeg, weight), optional
        Explicit weighted directional lights overriding single/Swiss defaults.
    hsv_min_val : float, default 0.0
        Minimum HSV value endpoint for ``blend_mode="hsv"``.
    hsv_max_val : float, default 1.0
        Maximum HSV value endpoint for ``blend_mode="hsv"``.
    hsv_min_sat : float, default 1.0
        Minimum HSV saturation endpoint for ``blend_mode="hsv"``.
    hsv_max_sat : float, default 0.0
        Maximum HSV saturation endpoint for ``blend_mode="hsv"``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-3.0, 3.0, 48)
    >>> y = np.linspace(-3.0, 3.0, 48)
    >>> X, Y = np.meshgrid(x, y)
    >>> elev = 1200.0 * np.exp(-0.35 * (X ** 2 + Y ** 2)) + 250.0 * np.sin(X) * np.cos(Y)
    >>> ls = plt.LightSource.swiss(azdeg=315.0, altdeg=45.0)
    >>> shaded = ls.shade(elev, cmap="topo_hypsometric", blend_mode="soft", vert_exag=2.0)
    >>> assert shaded.shape == (48, 48, 4)
    """

    def __init__(
        self,
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        *,
        multidirectional: bool = False,
        lights: Sequence[Sequence[float]] | None = None,
        hsv_min_val: float = 0.0,
        hsv_max_val: float = 1.0,
        hsv_min_sat: float = 1.0,
        hsv_max_sat: float = 0.0,
    ) -> None:
        az = float(azdeg)
        alt = float(altdeg)
        if not math.isfinite(az) or not math.isfinite(alt):
            raise ValueError(
                f"azdeg ({azdeg!r}) and altdeg ({altdeg!r}) must be finite"
            )
        if not (0.0 <= alt <= 90.0):
            raise ValueError(f"altdeg must be in [0, 90], got {altdeg!r}")
        self.azdeg = az
        self.altdeg = alt
        self.multidirectional = bool(multidirectional) or (lights is not None)
        self.lights = _coerce_lights(lights)
        self.hsv_min_val = float(hsv_min_val)
        self.hsv_max_val = float(hsv_max_val)
        self.hsv_min_sat = float(hsv_min_sat)
        self.hsv_max_sat = float(hsv_max_sat)

    @classmethod
    def swiss(
        cls,
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        **kwargs: Any,
    ) -> LightSource:
        """Create a Swiss-style multi-directional cartographic light source.

        Parameters
        ----------
        azdeg : float, default 315.0
            Primary compass illumination azimuth in degrees clockwise from North.
        altdeg : float, default 45.0
            Solar altitude angle above the horizon in degrees (``0`` to ``90``).
        **kwargs : Any
            Additional :class:`LightSource` parameters (``lights``, ``hsv_min_val``,
            ``hsv_max_val``, ``hsv_min_sat``, ``hsv_max_sat``).

        Returns
        -------
        LightSource
            Multi-directional Swiss-relief ``LightSource`` instance.
        """
        kwargs.pop("multidirectional", None)
        return cls(azdeg=azdeg, altdeg=altdeg, multidirectional=True, **kwargs)

    def gradient(
        self,
        elevation: ArrayLike,
        *,
        dx: float = 1.0,
        dy: float = 1.0,
        origin: str = "upper",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute Horn (1981) terrain gradients ``(dz_dx, dz_dy, slope_rad, aspect_rad)``.

        Parameters
        ----------
        elevation : array-like of shape (H, W)
            2D elevation grid (DEM) in elevation units matching ``dx`` and ``dy``.
        dx : float, default 1.0
            Horizontal grid spacing along columns (east-west).
        dy : float, default 1.0
            Vertical grid spacing along rows (north-south).
        origin : {'upper', 'lower'}, default 'upper'
            Whether row 0 is the northern/top edge (``"upper"``) or southern/bottom edge.

        Returns
        -------
        tuple of 4 numpy.ndarray
            Four float64 ``(H, W)`` arrays ``(dz_dx, dz_dy, slope_rad, aspect_rad)``.
        """
        arr = np.ascontiguousarray(elevation, dtype=np.float64)
        return _rust_horn_gradient(
            arr,
            dx=float(dx),
            dy=float(dy),
            origin_lower=_coerce_origin_lower(origin),
        )

    def hillshade(
        self,
        elevation: ArrayLike,
        *,
        vert_exag: float = 1.0,
        dx: float = 1.0,
        dy: float = 1.0,
        fraction: float = 1.0,
        origin: str = "upper",
    ) -> np.ndarray:
        """Compute normalized hillshade illumination intensities in ``[0.0, 1.0]``.

        Parameters
        ----------
        elevation : array-like of shape (H, W)
            2D numeric elevation grid (``NaN`` marks nodata cells).
        vert_exag : float, default 1.0
            Vertical exaggeration factor scaling elevation slopes before shading.
        dx : float, default 1.0
            Horizontal grid spacing along columns.
        dy : float, default 1.0
            Vertical grid spacing along rows.
        fraction : float, default 1.0
            Contrast scaling around neutral ``0.5`` (values > 1 sharpen relief).
        origin : {'upper', 'lower'}, default 'upper'
            Vertical grid orientation (``"upper"`` = north-up, ``"lower"`` = south-up).

        Returns
        -------
        numpy.ndarray
            2D float64 illumination array of shape ``(H, W)`` with values in ``[0, 1]``.
        """
        arr = np.ascontiguousarray(elevation, dtype=np.float64)
        inten = _rust_compute_hillshade(
            arr,
            azdeg=self.azdeg,
            altdeg=self.altdeg,
            multidirectional=self.multidirectional,
            lights=self.lights,
            vert_exag=float(vert_exag),
            dx=float(dx),
            dy=float(dy),
            origin_lower=_coerce_origin_lower(origin),
        )
        frac = float(fraction)
        if not math.isfinite(frac) or frac < 0.0:
            raise ValueError(f"fraction must be finite and >= 0, got {fraction!r}")
        if frac != 1.0:
            inten = np.where(
                np.isfinite(inten),
                np.clip(0.5 + frac * (inten - 0.5), 0.0, 1.0),
                np.nan,
            )
        return inten

    def blend_hsv(
        self,
        rgb: ColorLike,
        intensity: ArrayLike,
        *,
        hsv_max_sat: float | None = None,
        hsv_max_val: float | None = None,
        hsv_min_val: float | None = None,
        hsv_min_sat: float | None = None,
        fraction: float = 1.0,
    ) -> np.ndarray:
        """Blend an RGB or RGBA image with a hillshade intensity field in HSV space.

        Parameters
        ----------
        rgb : array-like of shape (H, W, 3) or (H, W, 4)
            Base color image as float in ``[0, 1]`` or ``uint8`` in ``[0, 255]``.
        intensity : array-like of shape (H, W)
            Normalized hillshade intensity grid in ``[0, 1]`` from :meth:`hillshade`.
        hsv_max_sat : float, optional
            Override maximum saturation endpoint in illuminated areas.
        hsv_max_val : float, optional
            Override maximum brightness value endpoint in illuminated areas.
        hsv_min_val : float, optional
            Override minimum brightness value endpoint in shadowed areas.
        hsv_min_sat : float, optional
            Override minimum saturation endpoint in shadowed areas.
        fraction : float, default 1.0
            Blending strength of the illumination field in ``[0, inf)``.

        Returns
        -------
        numpy.ndarray
            Blended ``(H, W, 4)`` RGBA array (``uint8`` if ``rgb`` was ``uint8``, else float64).
        """
        rgba_u8, was_u8 = _coerce_rgb_u8(rgb)
        inten = np.ascontiguousarray(intensity, dtype=np.float64)
        out_u8 = _rust_blend_rgba(
            rgba_u8,
            inten,
            blend_mode="hsv",
            fraction=float(fraction),
            hsv_min_val=self.hsv_min_val if hsv_min_val is None else float(hsv_min_val),
            hsv_max_val=self.hsv_max_val if hsv_max_val is None else float(hsv_max_val),
            hsv_min_sat=self.hsv_min_sat if hsv_min_sat is None else float(hsv_min_sat),
            hsv_max_sat=self.hsv_max_sat if hsv_max_sat is None else float(hsv_max_sat),
        )
        return out_u8 if was_u8 else (out_u8.astype(np.float64) / 255.0)

    def blend_overlay(
        self,
        rgb: ColorLike,
        intensity: ArrayLike,
        *,
        fraction: float = 1.0,
    ) -> np.ndarray:
        """Blend an RGB or RGBA image with a hillshade intensity field using overlay mode.

        Parameters
        ----------
        rgb : array-like of shape (H, W, 3) or (H, W, 4)
            Base color image as float in ``[0, 1]`` or ``uint8`` in ``[0, 255]``.
        intensity : array-like of shape (H, W)
            Normalized hillshade intensity grid in ``[0, 1]``.
        fraction : float, default 1.0
            Blending strength of the hillshade overlay.

        Returns
        -------
        numpy.ndarray
            Blended ``(H, W, 4)`` RGBA array matching ``rgb`` dtype convention.
        """
        rgba_u8, was_u8 = _coerce_rgb_u8(rgb)
        inten = np.ascontiguousarray(intensity, dtype=np.float64)
        out_u8 = _rust_blend_rgba(
            rgba_u8,
            inten,
            blend_mode="overlay",
            fraction=float(fraction),
        )
        return out_u8 if was_u8 else (out_u8.astype(np.float64) / 255.0)

    def blend_soft_light(
        self,
        rgb: ColorLike,
        intensity: ArrayLike,
        *,
        fraction: float = 1.0,
    ) -> np.ndarray:
        """Blend an RGB or RGBA image with a hillshade intensity field using soft-light mode.

        Parameters
        ----------
        rgb : array-like of shape (H, W, 3) or (H, W, 4)
            Base color image as float in ``[0, 1]`` or ``uint8`` in ``[0, 255]``.
        intensity : array-like of shape (H, W)
            Normalized hillshade intensity grid in ``[0, 1]``.
        fraction : float, default 1.0
            Blending strength of the soft-light relief composite.

        Returns
        -------
        numpy.ndarray
            Blended ``(H, W, 4)`` RGBA array matching ``rgb`` dtype convention.
        """
        rgba_u8, was_u8 = _coerce_rgb_u8(rgb)
        inten = np.ascontiguousarray(intensity, dtype=np.float64)
        out_u8 = _rust_blend_rgba(
            rgba_u8,
            inten,
            blend_mode="soft",
            fraction=float(fraction),
        )
        return out_u8 if was_u8 else (out_u8.astype(np.float64) / 255.0)

    def blend_multiply(
        self,
        rgb: ColorLike,
        intensity: ArrayLike,
        *,
        fraction: float = 1.0,
    ) -> np.ndarray:
        """Blend an RGB or RGBA image with a hillshade intensity field using multiply mode.

        Parameters
        ----------
        rgb : array-like of shape (H, W, 3) or (H, W, 4)
            Base color image as float in ``[0, 1]`` or ``uint8`` in ``[0, 255]``.
        intensity : array-like of shape (H, W)
            Normalized hillshade intensity grid in ``[0, 1]``.
        fraction : float, default 1.0
            Blending strength of the multiplicative shading pass.

        Returns
        -------
        numpy.ndarray
            Blended ``(H, W, 4)`` RGBA array matching ``rgb`` dtype convention.
        """
        rgba_u8, was_u8 = _coerce_rgb_u8(rgb)
        inten = np.ascontiguousarray(intensity, dtype=np.float64)
        out_u8 = _rust_blend_rgba(
            rgba_u8,
            inten,
            blend_mode="multiply",
            fraction=float(fraction),
        )
        return out_u8 if was_u8 else (out_u8.astype(np.float64) / 255.0)

    def shade_rgb(
        self,
        rgb: ColorLike,
        elevation: ArrayLike,
        *,
        fraction: float = 1.0,
        blend_mode: str = "hsv",
        vert_exag: float = 1.0,
        dx: float = 1.0,
        dy: float = 1.0,
        origin: str = "upper",
    ) -> np.ndarray:
        """Shade an RGB or RGBA array using illumination computed from ``elevation``.

        Parameters
        ----------
        rgb : array-like of shape (H, W, 3) or (H, W, 4)
            Base color image (float in ``[0, 1]`` or ``uint8``) to illuminate.
        elevation : array-like of shape (H, W)
            2D elevation grid aligned pixel-for-pixel with ``rgb``.
        fraction : float, default 1.0
            Hillshade blend intensity multiplier.
        blend_mode : {'hsv', 'overlay', 'soft', 'multiply'}, default 'hsv'
            Compositing blend mode combining ``rgb`` with hillshade intensity.
        vert_exag : float, default 1.0
            Vertical exaggeration factor applied to terrain slopes.
        dx : float, default 1.0
            Horizontal grid spacing along columns.
        dy : float, default 1.0
            Vertical grid spacing along rows.
        origin : {'upper', 'lower'}, default 'upper'
            Vertical grid orientation (``"upper"`` or ``"lower"``).

        Returns
        -------
        numpy.ndarray
            Shaded ``(H, W, 4)`` RGBA array matching ``rgb`` dtype convention.
        """
        rgba_u8, was_u8 = _coerce_rgb_u8(rgb)
        inten = self.hillshade(
            elevation,
            vert_exag=vert_exag,
            dx=dx,
            dy=dy,
            fraction=1.0,
            origin=origin,
        )
        out_u8 = _rust_blend_rgba(
            rgba_u8,
            inten,
            blend_mode=str(blend_mode),
            fraction=float(fraction),
            hsv_min_val=self.hsv_min_val,
            hsv_max_val=self.hsv_max_val,
            hsv_min_sat=self.hsv_min_sat,
            hsv_max_sat=self.hsv_max_sat,
        )
        return out_u8 if was_u8 else (out_u8.astype(np.float64) / 255.0)

    def shade(
        self,
        data: ArrayLike | DataContainer,
        cmap: ColormapLike = "topo_hypsometric",
        *,
        norm: NormLike | None = None,
        blend_mode: str = "hsv",
        vmin: float | None = None,
        vmax: float | None = None,
        vert_exag: float = 1.0,
        dx: float = 1.0,
        dy: float = 1.0,
        fraction: float = 1.0,
        nodata: float | None = None,
        origin: str = "upper",
    ) -> np.ndarray:
        """Colorize ``data`` through ``cmap`` and composite terrain relief into a float64 ``(H, W, 4)`` RGBA array.

        Parameters
        ----------
        data : array-like of shape (H, W)
            2D numeric elevation or scalar grid to color-map and hillshade.
        cmap : str, Colormap, or callable, default 'topo_hypsometric'
            Plotato colormap name, :class:`Colormap` instance, or callable colormap.
        norm : Norm or dict, optional
            Optional normalization object (such as :class:`SeaLevelNorm` or ``TwoSlopeNorm``)
            or native norm spec dictionary.
        blend_mode : {'hsv', 'overlay', 'soft', 'multiply'}, default 'hsv'
            Compositing blend mode combining color-mapped elevation with relief shading.
        vmin : float, optional
            Lower scalar normalization bound (inferred from finite ``data`` or ``norm`` if omitted).
        vmax : float, optional
            Upper scalar normalization bound (inferred from finite ``data`` or ``norm`` if omitted).
        vert_exag : float, default 1.0
            Vertical exaggeration factor applied to terrain slopes.
        dx : float, default 1.0
            Horizontal grid spacing along columns.
        dy : float, default 1.0
            Vertical grid spacing along rows.
        fraction : float, default 1.0
            Blending strength of the hillshade illumination.
        nodata : float, optional
            Sentinel scalar value treated as transparent nodata in addition to ``NaN``.
        origin : {'upper', 'lower'}, default 'upper'
            Vertical grid orientation (``"upper"`` = north-up, ``"lower"`` = south-up).

        Returns
        -------
        numpy.ndarray
            Shaded float64 ``(H, W, 4)`` RGBA array with channels in ``[0.0, 1.0]``.
        """
        arr = np.ascontiguousarray(data, dtype=np.float64)
        cmap_name, custom_lut = _resolve_cmap_and_lut(cmap)
        norm_spec = (
            getattr(norm, "to_plotato_spec")()
            if norm is not None and hasattr(norm, "to_plotato_spec")
            else norm
        )
        eff_vmin = vmin
        eff_vmax = vmax
        if norm is not None:
            norm_vmin = getattr(norm, "vmin", None)
            if eff_vmin is None and norm_vmin is not None:
                eff_vmin = float(norm_vmin)
            norm_vmax = getattr(norm, "vmax", None)
            if eff_vmax is None and norm_vmax is not None:
                eff_vmax = float(norm_vmax)
        out_u8 = _rust_shade_elevation_rgba(
            arr,
            colormap=cmap_name,
            vmin=eff_vmin,
            vmax=eff_vmax,
            norm=norm_spec,
            azdeg=self.azdeg,
            altdeg=self.altdeg,
            multidirectional=self.multidirectional,
            lights=self.lights,
            blend_mode=str(blend_mode),
            vert_exag=float(vert_exag),
            dx=float(dx),
            dy=float(dy),
            fraction=float(fraction),
            nodata=float(nodata) if nodata is not None else None,
            origin_lower=_coerce_origin_lower(origin),
            hsv_min_val=self.hsv_min_val,
            hsv_max_val=self.hsv_max_val,
            hsv_min_sat=self.hsv_min_sat,
            hsv_max_sat=self.hsv_max_sat,
            custom_lut=custom_lut,
        )
        return out_u8.astype(np.float64) / 255.0

    def __repr__(self) -> str:
        if self.lights is not None:
            return f"LightSource(lights={self.lights!r})"
        return (
            f"LightSource(azdeg={self.azdeg!r}, altdeg={self.altdeg!r}, "
            f"multidirectional={self.multidirectional!r})"
        )


__all__ = ["LightSource"]
