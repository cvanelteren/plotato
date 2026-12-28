"""Color channel manipulation, luminance, and contrast helpers."""

from __future__ import annotations

import colorsys
import math
from collections.abc import Callable
from ._typing import ColorLike, ColorSequence

import numpy as np

from . import hsluv as _hsluv
from ._colors_convert import (
    _clamp01,
    _normalize_space,
    _rgb_to_hcl,
    _srgb_to_linear,
    parse_color_rgba,
    rgba_to_hex,
    to_rgba,
)


def to_xyza(
    color: ColorLike | ColorSequence,
    space: str = "hcl",
) -> tuple[float, float, float, float]:
    """Convert a color into ``(x, y, z, alpha)`` channels in the requested perceptual or RGB space.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification accepted by ``to_rgba``.
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv", "rgb"}, default: "hcl"
        Target color space for the first three channels.

    Returns
    -------
    tuple[float, float, float, float]
        4-tuple ``(ch0, ch1, ch2, alpha)`` in ``space``.
    """
    r, g, b, a = to_rgba(color)
    sp = _normalize_space(space)
    if sp == "rgb":
        return (r, g, b, a)
    if sp == "hcl":
        h, c, lum = _rgb_to_hcl(r, g, b)
        return (h, c, lum, a)
    if sp == "hsl":
        h, s, lum = _hsluv.rgb_to_hsluv((_clamp01(r), _clamp01(g), _clamp01(b)))
        return (float(h), float(s), float(lum), a)
    if sp == "hpl":
        h, s, lum = _hsluv.rgb_to_hpluv((_clamp01(r), _clamp01(g), _clamp01(b)))
        return (float(h), float(s), float(lum), a)
    if sp == "hls":
        h, lum, s = colorsys.rgb_to_hls(_clamp01(r), _clamp01(g), _clamp01(b))
        return (h * 360.0, s * 100.0, lum * 100.0, a)
    if sp == "hsv":
        h, s, v = colorsys.rgb_to_hsv(_clamp01(r), _clamp01(g), _clamp01(b))
        return (h * 360.0, s * 100.0, v * 100.0, a)
    raise ValueError(f"Invalid colorspace {space!r}")


def to_xyz(
    color: ColorLike | ColorSequence,
    space: str = "hcl",
) -> tuple[float, float, float]:
    """Convert a color into ``(x, y, z)`` channels in the requested perceptual or RGB space.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification accepted by ``to_rgba``.
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv", "rgb"}, default: "hcl"
        Target color space.

    Returns
    -------
    tuple[float, float, float]
        3-tuple ``(ch0, ch1, ch2)`` in ``space``.
    """
    return to_xyza(color, space=space)[:3]


def _transform_color(
    fn: Callable[[list[float]], list[float]],
    color: ColorLike | ColorSequence,
    space: str = "hcl",
) -> str:
    x, y, z, a = to_xyza(color, space=space)
    updated = fn([float(x), float(y), float(z)])
    rgba = to_rgba((updated[0], updated[1], updated[2], a), space=space)
    return rgba_to_hex(rgba, include_alpha=(a < 1.0))


def set_alpha(color: ColorLike | ColorSequence, alpha: float) -> str:
    """Return a hex color with opacity replaced by ``alpha`` in ``[0, 1]``.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Base color specification (hex string, named color, cycle shorthand, or RGB/RGBA tuple).
    alpha : float
        Finite target opacity in ``[0.0, 1.0]``.

    Returns
    -------
    str
        Hex color string (``"#rrggbbaa"`` when ``alpha < 1.0``, else ``"#rrggbb"``).

    Raises
    ------
    ValueError
        If ``alpha`` is not finite.
    """
    a = float(alpha)
    if not math.isfinite(a):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    r, g, b, _ = to_rgba(color)
    return rgba_to_hex((r, g, b, _clamp01(a)), include_alpha=True)


def set_hue(color: ColorLike | ColorSequence, hue: float, space: str = "hcl") -> str:
    """Return a hex color with its hue replaced by ``hue`` degrees (modulo 360).

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification (hex string, named color, cycle shorthand, or RGB/RGBA tuple).
    hue : float
        Target hue angle in degrees (wrapped into ``[0, 360)``).
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "hcl"
        Color space in which hue is modified.

    Returns
    -------
    str
        Modified hexadecimal color string.
    """
    h = float(hue) % 360.0
    return _transform_color(lambda ch: [h, ch[1], ch[2]], color, space=space)


def set_saturation(
    color: ColorLike | ColorSequence, sat: float, space: str = "hcl"
) -> str:
    """Return a hex color with its saturation or chroma channel set to ``sat``.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification (hex string, named color, cycle shorthand, or RGB/RGBA tuple).
    sat : float
        Non-negative target saturation or chroma value (clamped to ``>= 0``).
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "hcl"
        Color space in which saturation/chroma is modified.

    Returns
    -------
    str
        Modified hexadecimal color string.
    """
    s = max(0.0, float(sat))
    return _transform_color(lambda ch: [ch[0], s, ch[2]], color, space=space)


def set_luminance(
    color: ColorLike | ColorSequence, lum: float, space: str = "hcl"
) -> str:
    """Return a hex color with its luminance or lightness channel set to ``lum``.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification (hex string, named color, cycle shorthand, or RGB/RGBA tuple).
    lum : float
        Non-negative target luminance/lightness value (typically in ``[0, 100]``).
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "hcl"
        Color space in which luminance/lightness is modified.

    Returns
    -------
    str
        Modified hexadecimal color string.
    """
    val = max(0.0, float(lum))
    return _transform_color(lambda ch: [ch[0], ch[1], val], color, space=space)


def shift_hue(
    color: ColorLike | ColorSequence, shift: float = 0.0, space: str = "hcl"
) -> str:
    """Offset the hue channel of ``color`` by ``shift`` degrees (modulo 360).

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification (hex string, named color, cycle shorthand, or RGB/RGBA tuple).
    shift : float, default: 0.0
        Hue rotation offset in degrees.
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "hcl"
        Color space in which the hue rotation is applied.

    Returns
    -------
    str
        Hue-shifted hexadecimal color string.
    """
    delta = float(shift)
    return _transform_color(
        lambda ch: [(ch[0] + delta) % 360.0, ch[1], ch[2]], color, space=space
    )


def scale_saturation(
    color: ColorLike | ColorSequence, scale: float = 1.0, space: str = "hcl"
) -> str:
    """Scale the saturation or chroma channel of ``color`` by ``scale``.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification (hex string, named color, cycle shorthand, or RGB/RGBA tuple).
    scale : float, default: 1.0
        Non-negative finite multiplicative factor applied to saturation/chroma.
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "hcl"
        Color space in which scaling is performed.

    Returns
    -------
    str
        Modified hexadecimal color string.

    Raises
    ------
    ValueError
        If ``scale`` is negative or non-finite.
    """
    s = float(scale)
    if s < 0.0 or not math.isfinite(s):
        raise ValueError(f"saturation scale must be finite and >= 0, got {scale!r}")
    return _transform_color(lambda ch: [ch[0], ch[1] * s, ch[2]], color, space=space)


def relative_luminance(color: ColorLike | ColorSequence) -> float:
    """Compute WCAG 2.1 relative luminance in ``[0, 1]`` for an sRGB color.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Color specification accepted by ``parse_color_rgba``.

    Returns
    -------
    float
        Relative luminance ``Y`` between ``0.0`` (black) and ``1.0`` (white).
    """
    r, g, b, _ = parse_color_rgba(color)
    return (
        0.2126 * _srgb_to_linear(r)
        + 0.7152 * _srgb_to_linear(g)
        + 0.0722 * _srgb_to_linear(b)
    )


def contrasting_text_color(color: ColorLike | ColorSequence) -> str:
    """Return ``'#000000'`` or ``'#ffffff'`` for maximum WCAG contrast over ``color``.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Background color specification (hex string, named color, or RGB/RGBA tuple).

    Returns
    -------
    str
        ``"#000000"`` for light backgrounds or ``"#ffffff"`` for dark backgrounds.
    """
    return "#000000" if relative_luminance(color) > 0.179 else "#ffffff"


def scale_luminance(
    color: ColorLike | ColorSequence, scale: float, space: str | None = None
) -> str:
    """Scale the luminance of ``color`` by ``scale`` (``>= 0``) and return hex.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Input color specification (hex string, named color, cycle shorthand, or RGB/RGBA tuple).
    scale : float
        Non-negative finite multiplier applied to luminance/lightness (values
        ``< 1`` darken; values ``> 1`` lighten).
    space : {"hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv", "rgb"}, optional
        Color space in which scaling is applied. Defaults to HLS lightness when
        ``None``.

    Returns
    -------
    str
        Luminance-scaled hexadecimal color string.

    Raises
    ------
    ValueError
        If ``scale`` is negative or non-finite.
    """
    s = float(scale)
    if s < 0.0 or not np.isfinite(s):
        raise ValueError(f"luminance scale must be finite and >= 0, got {scale!r}")
    if space is not None:
        return _transform_color(
            lambda ch: [ch[0], ch[1], ch[2] * s], color, space=space
        )
    r, g, b, a = parse_color_rgba(color)
    h, lum, sat = colorsys.rgb_to_hls(_clamp01(r), _clamp01(g), _clamp01(b))
    new_lum = _clamp01(lum * s)
    nr, ng, nb = colorsys.hls_to_rgb(h, new_lum, sat)
    return rgba_to_hex((nr, ng, nb, a), include_alpha=(a < 1.0))
