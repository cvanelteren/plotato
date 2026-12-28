"""Pure-Python/NumPy perceptual HSLuv and HPLuv color space conversions.

Implements exact CIEXYZ (D65), CIELUV, CIE LCHuv, HSLuv, and HPLuv transforms
using the standard HSLuv reference constants without external dependencies.
"""

from __future__ import annotations

import math
from typing import Any, overload

import numpy as np

# Standard sRGB <-> CIEXYZ (D65) matrices and CIELUV constants (HSLuv v4 reference)
_M: tuple[tuple[float, float, float], ...] = (
    (3.240969941904521, -1.537383177570093, -0.498610760293),
    (-0.96924363628087, 1.87596750150772, 0.041555057407175),
    (0.055630079696993, -0.20397695888897, 1.056971514242878),
)

_M_INV: tuple[tuple[float, float, float], ...] = (
    (0.41239079926595, 0.35758433938387, 0.18048078840183),
    (0.21263900587151, 0.71516867876775, 0.072192315360733),
    (0.019330818715591, 0.11919477979462, 0.95053215224966),
)

_REF_Y: float = 1.0
_REF_U: float = 0.19783000664283
_REF_V: float = 0.46831999493879
_KAPPA: float = 903.2962962
_EPSILON: float = 0.0088564516


def _dot_product(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _from_linear(c: float) -> float:
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _to_linear(c: float) -> float:
    if c > 0.04045:
        return ((c + 0.055) / 1.055) ** 2.4
    return c / 12.92


def _y_to_l(y: float) -> float:
    if y <= _EPSILON:
        return (y / _REF_Y) * _KAPPA
    return 116.0 * ((y / _REF_Y) ** (1.0 / 3.0)) - 16.0


def _l_to_y(l: float) -> float:
    if l <= 8.0:
        return _REF_Y * l / _KAPPA
    return _REF_Y * (((l + 16.0) / 116.0) ** 3.0)


def _get_bounds(l: float) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    sub1 = ((l + 16.0) ** 3.0) / 1560896.0
    sub2 = sub1 if sub1 > _EPSILON else l / _KAPPA
    for c in range(3):
        m1, m2, m3 = _M[c]
        for t in (0.0, 1.0):
            top1 = (284517.0 * m1 - 94839.0 * m3) * sub2
            top2 = (
                838422.0 * m3 + 769860.0 * m2 + 731718.0 * m1
            ) * l * sub2 - 769860.0 * t * l
            bottom = (632260.0 * m3 - 126452.0 * m2) * sub2 + 126452.0 * t
            bounds.append((top1 / bottom, top2 / bottom))
    return bounds


def _intersect_line_ray(line: tuple[float, float], theta_rad: float) -> float:
    slope, intercept = line
    denom = math.sin(theta_rad) - slope * math.cos(theta_rad)
    if abs(denom) < 1e-15:
        return -1.0
    return intercept / denom


def _distance_line_origin(line: tuple[float, float]) -> float:
    slope, intercept = line
    return abs(intercept) / math.hypot(slope, 1.0)


def max_safe_chroma_for_l(l: float) -> float:
    """Return the maximum sRGB-safe chroma (inscribed circle radius) at lightness ``l``.

    This equals the radius of the largest circle centered at ``(u*, v*) = (0, 0)``
    that stays entirely within the sRGB gamut boundary at lightness ``l``, used
    by HPLuv (pastel) color space conversions.

    Parameters
    ----------
    l : float
        CIE lightness in ``[0, 100]``.

    Returns
    -------
    float
        Maximum hue-independent chroma inside sRGB at lightness ``l`` (``0.0``
        at pure black ``l <= 0`` or pure white ``l >= 100``).
    """
    lf = float(l)
    if lf <= 0.0 or lf >= 100.0:
        return 0.0
    return min(_distance_line_origin(line) for line in _get_bounds(lf))


def max_chroma_for_lh(l: float, h: float) -> float:
    """Return the maximum sRGB gamut chroma at lightness ``l`` and hue angle ``h``.

    Parameters
    ----------
    l : float
        CIE lightness in ``[0, 100]``.
    h : float
        CIE LCHuv hue angle in degrees (wrapped modulo 360).

    Returns
    -------
    float
        Maximum representable sRGB chroma along hue ray ``h`` at lightness ``l``.
    """
    lf = float(l)
    if lf <= 0.0 or lf >= 100.0:
        return 0.0
    hrad = math.radians(float(h))
    best = float("inf")
    for line in _get_bounds(lf):
        length = _intersect_line_ray(line, hrad)
        if 0.0 <= length < best:
            best = length
    return 0.0 if not math.isfinite(best) else best


def _xyz_to_rgb_scalar(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    r = _from_linear(max(0.0, min(1.0, _dot_product(_M[0], xyz))))
    g = _from_linear(max(0.0, min(1.0, _dot_product(_M[1], xyz))))
    b = _from_linear(max(0.0, min(1.0, _dot_product(_M[2], xyz))))
    return (r, g, b)


def _rgb_to_xyz_scalar(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    rgbl = (_to_linear(rgb[0]), _to_linear(rgb[1]), _to_linear(rgb[2]))
    return (
        _dot_product(_M_INV[0], rgbl),
        _dot_product(_M_INV[1], rgbl),
        _dot_product(_M_INV[2], rgbl),
    )


def _xyz_to_luv_scalar(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = xyz
    l = _y_to_l(y)
    if l <= 1e-12:
        return (0.0, 0.0, 0.0)
    denom = x + 15.0 * y + 3.0 * z
    if abs(denom) < 1e-15:
        return (l, 0.0, 0.0)
    var_u = 4.0 * x / denom
    var_v = 9.0 * y / denom
    u = 13.0 * l * (var_u - _REF_U)
    v = 13.0 * l * (var_v - _REF_V)
    return (l, u, v)


def _luv_to_xyz_scalar(luv: tuple[float, float, float]) -> tuple[float, float, float]:
    l, u, v = luv
    if l <= 1e-12:
        return (0.0, 0.0, 0.0)
    var_u = u / (13.0 * l) + _REF_U
    var_v = v / (13.0 * l) + _REF_V
    y = _l_to_y(l)
    if abs(var_v) < 1e-15:
        return (0.0, y, 0.0)
    x = -(9.0 * y * var_u) / ((var_u - 4.0) * var_v - var_u * var_v)
    z = (9.0 * y - 15.0 * var_v * y - var_v * x) / (3.0 * var_v)
    return (x, y, z)


def _luv_to_lch_scalar(luv: tuple[float, float, float]) -> tuple[float, float, float]:
    l, u, v = luv
    c = math.hypot(u, v)
    if c < 1e-8:
        h = 0.0
    else:
        h = math.degrees(math.atan2(v, u)) % 360.0
    return (l, c, h)


def _lch_to_luv_scalar(lch: tuple[float, float, float]) -> tuple[float, float, float]:
    l, c, h = lch
    hrad = math.radians(h)
    return (l, math.cos(hrad) * c, math.sin(hrad) * c)


def _hsluv_to_lch_scalar(
    hsluv: tuple[float, float, float],
) -> tuple[float, float, float]:
    h, s, l = hsluv
    if l > 99.9999999:
        return (100.0, 0.0, h % 360.0)
    if l < 1e-8:
        return (0.0, 0.0, h % 360.0)
    mx = max_chroma_for_lh(l, h)
    c = mx * (s / 100.0)
    return (l, c, h % 360.0)


def _lch_to_hsluv_scalar(lch: tuple[float, float, float]) -> tuple[float, float, float]:
    l, c, h = lch
    h_mod = h % 360.0
    if l > 99.9999999:
        return (h_mod, 0.0, 100.0)
    if l < 1e-8:
        return (h_mod, 0.0, 0.0)
    mx = max_chroma_for_lh(l, h_mod)
    s = (c / mx * 100.0) if mx > 1e-12 else 0.0
    return (h_mod, s, l)


def _hpluv_to_lch_scalar(
    hpluv: tuple[float, float, float],
) -> tuple[float, float, float]:
    h, s, l = hpluv
    if l > 99.9999999:
        return (100.0, 0.0, h % 360.0)
    if l < 1e-8:
        return (0.0, 0.0, h % 360.0)
    mx = max_safe_chroma_for_l(l)
    c = mx * (s / 100.0)
    return (l, c, h % 360.0)


def _lch_to_hpluv_scalar(lch: tuple[float, float, float]) -> tuple[float, float, float]:
    l, c, h = lch
    h_mod = h % 360.0
    if l > 99.9999999:
        return (h_mod, 0.0, 100.0)
    if l < 1e-8:
        return (h_mod, 0.0, 0.0)
    mx = max_safe_chroma_for_l(l)
    s = (c / mx * 100.0) if mx > 1e-12 else 0.0
    return (h_mod, s, l)


def _rgb_to_lch_scalar(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return _luv_to_lch_scalar(_xyz_to_luv_scalar(_rgb_to_xyz_scalar(rgb)))


def _lch_to_rgb_scalar(lch: tuple[float, float, float]) -> tuple[float, float, float]:
    return _xyz_to_rgb_scalar(_luv_to_xyz_scalar(_lch_to_luv_scalar(lch)))


def _rgb_to_hsluv_scalar(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return _lch_to_hsluv_scalar(_rgb_to_lch_scalar(rgb))


def _hsluv_to_rgb_scalar(
    hsluv: tuple[float, float, float],
) -> tuple[float, float, float]:
    return _lch_to_rgb_scalar(_hsluv_to_lch_scalar(hsluv))


def _rgb_to_hpluv_scalar(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return _lch_to_hpluv_scalar(_rgb_to_lch_scalar(rgb))


def _hpluv_to_rgb_scalar(
    hpluv: tuple[float, float, float],
) -> tuple[float, float, float]:
    return _lch_to_rgb_scalar(_hpluv_to_lch_scalar(hpluv))


def _apply_triplet_fn(fn: Any, val: Any, b: Any = None, c: Any = None) -> object:
    if b is not None and c is not None:
        return fn((float(val), float(b), float(c)))
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != 3:
            raise ValueError(f"Expected 3-element color triplet, got length {arr.size}")
        return fn((float(arr[0]), float(arr[1]), float(arr[2])))
    if arr.ndim >= 2 and arr.shape[-1] == 3:
        flat = arr.reshape(-1, 3)
        out = np.empty_like(flat, dtype=np.float64)
        for i in range(flat.shape[0]):
            out[i] = fn((float(flat[i, 0]), float(flat[i, 1]), float(flat[i, 2])))
        return out.reshape(arr.shape)
    raise ValueError(f"Expected shape (3,) or (..., 3), got shape {arr.shape}")


@overload
def rgb_to_lch(rgb: tuple[float, float, float]) -> tuple[float, float, float]: ...


@overload
def rgb_to_lch(rgb: np.ndarray) -> np.ndarray: ...


def rgb_to_lch(rgb: object, g: float | None = None, b: float | None = None) -> Any:
    """Convert sRGB ``[0, 1]^3`` to CIE LCHuv ``(L in [0, 100], C, H in [0, 360))``.

    Parameters
    ----------
    rgb : tuple[float, float, float], ndarray of shape (..., 3), or float
        Either a 3-element sRGB triplet, an array of sRGB triplets with trailing
        axis length 3, or the scalar red channel in ``[0, 1]`` when ``g`` and
        ``b`` are passed separately.
    g : float, optional
        Green channel in ``[0, 1]`` when passing scalar ``(r, g, b)`` arguments.
    b : float, optional
        Blue channel in ``[0, 1]`` when passing scalar ``(r, g, b)`` arguments.

    Returns
    -------
    tuple[float, float, float] or numpy.ndarray
        Converted CIE LCHuv ``(L, C, H)`` tuple for a single color or array of
        identical shape for batched inputs.
    """
    return _apply_triplet_fn(_rgb_to_lch_scalar, rgb, g, b)


def lch_to_rgb(lch: object, c: float | None = None, h: float | None = None) -> Any:
    """Convert CIE LCHuv ``(L, C, H)`` to sRGB ``[0, 1]^3``.

    Parameters
    ----------
    lch : tuple[float, float, float], ndarray of shape (..., 3), or float
        Either a 3-element ``(L, C, H)`` triplet, an array with trailing axis
        length 3, or the scalar lightness ``L`` in ``[0, 100]`` when ``c`` and
        ``h`` are passed separately.
    c : float, optional
        Chroma ``C >= 0`` when passing scalar ``(L, C, H)`` arguments.
    h : float, optional
        Hue angle ``H`` in degrees when passing scalar ``(L, C, H)`` arguments.

    Returns
    -------
    tuple[float, float, float] or numpy.ndarray
        Clamped sRGB triplet in ``[0, 1]^3`` or array of matching shape.
    """
    return _apply_triplet_fn(_lch_to_rgb_scalar, lch, c, h)


def rgb_to_hsluv(rgb: object, g: float | None = None, b: float | None = None) -> Any:
    """Convert sRGB ``[0, 1]^3`` to perceptual HSLuv ``(H, S, L)``.

    Parameters
    ----------
    rgb : tuple[float, float, float], ndarray of shape (..., 3), or float
        Either a 3-element sRGB triplet, an array with trailing axis length 3,
        or the scalar red channel in ``[0, 1]`` when ``g`` and ``b`` are passed
        separately.
    g : float, optional
        Green channel in ``[0, 1]`` when passing scalar ``(r, g, b)`` arguments.
    b : float, optional
        Blue channel in ``[0, 1]`` when passing scalar ``(r, g, b)`` arguments.

    Returns
    -------
    tuple[float, float, float] or numpy.ndarray
        HSLuv coordinates ``(H in [0, 360), S in [0, 100], L in [0, 100])``.
    """
    return _apply_triplet_fn(_rgb_to_hsluv_scalar, rgb, g, b)


def hsluv_to_rgb(hsluv: object, s: float | None = None, l: float | None = None) -> Any:
    """Convert perceptual HSLuv ``(H, S, L)`` to sRGB ``[0, 1]^3``.

    Parameters
    ----------
    hsluv : tuple[float, float, float], ndarray of shape (..., 3), or float
        Either a 3-element ``(H, S, L)`` triplet, an array with trailing axis
        length 3, or the scalar hue angle ``H`` in degrees when ``s`` and ``l``
        are passed separately.
    s : float, optional
        Perceptual saturation in ``[0, 100]`` when passing scalar arguments.
    l : float, optional
        Perceptual lightness in ``[0, 100]`` when passing scalar arguments.

    Returns
    -------
    tuple[float, float, float] or numpy.ndarray
        sRGB coordinates in ``[0, 1]^3`` matching the input container shape.
    """
    return _apply_triplet_fn(_hsluv_to_rgb_scalar, hsluv, s, l)


def rgb_to_hpluv(rgb: object, g: float | None = None, b: float | None = None) -> Any:
    """Convert sRGB ``[0, 1]^3`` to pastel HPLuv ``(H, S, L)``.

    Parameters
    ----------
    rgb : tuple[float, float, float], ndarray of shape (..., 3), or float
        Either a 3-element sRGB triplet, an array with trailing axis length 3,
        or the scalar red channel in ``[0, 1]`` when ``g`` and ``b`` are passed
        separately.
    g : float, optional
        Green channel in ``[0, 1]`` when passing scalar ``(r, g, b)`` arguments.
    b : float, optional
        Blue channel in ``[0, 1]`` when passing scalar ``(r, g, b)`` arguments.

    Returns
    -------
    tuple[float, float, float] or numpy.ndarray
        HPLuv coordinates ``(H in [0, 360), S, L in [0, 100])`` relative to the
        inscribed hue-independent sRGB chroma circle.
    """
    return _apply_triplet_fn(_rgb_to_hpluv_scalar, rgb, g, b)


def hpluv_to_rgb(hpluv: object, s: float | None = None, l: float | None = None) -> Any:
    """Convert pastel HPLuv ``(H, S, L)`` to sRGB ``[0, 1]^3``.

    Parameters
    ----------
    hpluv : tuple[float, float, float], ndarray of shape (..., 3), or float
        Either a 3-element ``(H, S, L)`` triplet, an array with trailing axis
        length 3, or the scalar hue angle ``H`` in degrees when ``s`` and ``l``
        are passed separately.
    s : float, optional
        Pastel saturation percentage in ``[0, 100]`` when passing scalar
        arguments.
    l : float, optional
        Perceptual lightness in ``[0, 100]`` when passing scalar arguments.

    Returns
    -------
    tuple[float, float, float] or numpy.ndarray
        sRGB coordinates in ``[0, 1]^3`` matching the input container shape.
    """
    return _apply_triplet_fn(_hpluv_to_rgb_scalar, hpluv, s, l)


def hsluv_to_hex(hsluv: object) -> str:
    """Convert perceptual HSLuv ``(H, S, L)`` to a lowercase ``"#rrggbb"`` hex string.

    Parameters
    ----------
    hsluv : tuple[float, float, float] or array-like of length 3
        3-element ``(H, S, L)`` sequence with hue ``H`` in ``[0, 360)``,
        saturation ``S`` in ``[0, 100]``, and lightness ``L`` in ``[0, 100]``.

    Returns
    -------
    str
        Lowercase 6-digit sRGB hex string (``"#rrggbb"``).
    """
    r, g, b = hsluv_to_rgb(hsluv)
    return "#{:02x}{:02x}{:02x}".format(
        int(round(max(0.0, min(1.0, r)) * 255.0)),
        int(round(max(0.0, min(1.0, g)) * 255.0)),
        int(round(max(0.0, min(1.0, b)) * 255.0)),
    )


def hpluv_to_hex(hpluv: object) -> str:
    """Convert pastel HPLuv ``(H, S, L)`` to a lowercase ``"#rrggbb"`` hex string.

    Parameters
    ----------
    hpluv : tuple[float, float, float] or array-like of length 3
        3-element ``(H, S, L)`` sequence with hue ``H`` in ``[0, 360)``,
        pastel saturation ``S`` in ``[0, 100]``, and lightness ``L`` in
        ``[0, 100]``.

    Returns
    -------
    str
        Lowercase 6-digit sRGB hex string (``"#rrggbb"``).
    """
    r, g, b = hpluv_to_rgb(hpluv)
    return "#{:02x}{:02x}{:02x}".format(
        int(round(max(0.0, min(1.0, r)) * 255.0)),
        int(round(max(0.0, min(1.0, g)) * 255.0)),
        int(round(max(0.0, min(1.0, b)) * 255.0)),
    )


def hex_to_hsluv(hex_color: str) -> tuple[float, float, float]:
    """Convert an sRGB hex color string to perceptual HSLuv ``(H, S, L)``.

    Parameters
    ----------
    hex_color : str
        3-digit or 6-digit hex color string with or without a leading ``"#"``
        (for example ``"#2a6f97"`` or ``"39c"``).

    Returns
    -------
    tuple[float, float, float]
        Perceptual HSLuv triplet ``(H in [0, 360), S in [0, 100], L in [0, 100])``.

    Raises
    ------
    ValueError
        If ``hex_color`` is shorter than 6 hex digits after 3-digit expansion.
    """
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) < 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return rgb_to_hsluv((r, g, b))


def hex_to_hpluv(hex_color: str) -> tuple[float, float, float]:
    """Convert an sRGB hex color string to pastel HPLuv ``(H, S, L)``.

    Parameters
    ----------
    hex_color : str
        3-digit or 6-digit hex color string with or without a leading ``"#"``
        (for example ``"#2a6f97"`` or ``"39c"``).

    Returns
    -------
    tuple[float, float, float]
        Pastel HPLuv triplet ``(H in [0, 360), S, L in [0, 100])``.

    Raises
    ------
    ValueError
        If ``hex_color`` is shorter than 6 hex digits after 3-digit expansion.
    """
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) < 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return rgb_to_hpluv((r, g, b))


__all__ = [
    "rgb_to_lch",
    "lch_to_rgb",
    "rgb_to_hsluv",
    "hsluv_to_rgb",
    "rgb_to_hpluv",
    "hpluv_to_rgb",
    "max_chroma_for_lh",
    "max_safe_chroma_for_l",
    "hsluv_to_hex",
    "hpluv_to_hex",
    "hex_to_hsluv",
    "hex_to_hpluv",
]
