"""Color parsing, hex formatting, and RGB/HCL/HSL/HSV/HSLuv space conversions."""

from __future__ import annotations

import logging

import colorsys
import math
from collections.abc import Sequence

import numpy as np

from . import hsluv as _hsluv
from ._colors_data import (
    _CUSTOM_COLORS,
    _NAMED_COLORS,
    _rust_named_color_rgba8,
)

_LOGGER = logging.getLogger("plotato")

_D65_REF_U = 0.19783000664283681
_D65_REF_V = 0.468319994938791
_LAB_KAPPA = 903.2962962962963
_LAB_EPSILON = 0.008856451679035631


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _srgb_to_linear(c: float) -> float:
    c = _clamp01(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, float(c))
    val = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return _clamp01(val)


def _rgb_to_hcl(r: float, g: float, b: float) -> tuple[float, float, float]:
    rl = _srgb_to_linear(r)
    gl = _srgb_to_linear(g)
    bl = _srgb_to_linear(b)

    x = 0.4123907992659595 * rl + 0.357584339383878 * gl + 0.1804807884018343 * bl
    y = 0.21263900587151036 * rl + 0.715168678767756 * gl + 0.07219231536073371 * bl
    z = 0.01933081871559185 * rl + 0.11919477979462599 * gl + 0.9505321522496607 * bl

    lum = 116.0 * (y ** (1.0 / 3.0)) - 16.0 if y > _LAB_EPSILON else _LAB_KAPPA * y
    denom = x + 15.0 * y + 3.0 * z
    if lum <= 1e-8 or denom <= 1e-12:
        return (0.0, 0.0, 0.0)

    u = 13.0 * lum * ((4.0 * x / denom) - _D65_REF_U)
    v = 13.0 * lum * ((9.0 * y / denom) - _D65_REF_V)
    chroma = math.hypot(u, v)
    hue = (math.degrees(math.atan2(v, u)) % 360.0) if chroma > 1e-8 else 0.0
    return (hue, chroma, lum)


def _hcl_to_rgb(h: float, c: float, lum: float) -> tuple[float, float, float]:
    lum = min(100.0, max(0.0, float(lum)))
    if lum <= 1e-8:
        return (0.0, 0.0, 0.0)
    c = max(0.0, float(c))
    h_rad = math.radians(float(h) % 360.0)
    u = math.cos(h_rad) * c
    v = math.sin(h_rad) * c

    var_y = ((lum + 16.0) / 116.0) ** 3 if lum > 8.0 else lum / _LAB_KAPPA
    var_u = u / (13.0 * lum) + _D65_REF_U
    var_v = v / (13.0 * lum) + _D65_REF_V

    if abs(var_v) < 1e-12:
        return (0.0, 0.0, 0.0)

    y = var_y
    x = 9.0 * y * var_u / (4.0 * var_v)
    z = y * (12.0 - 3.0 * var_u - 20.0 * var_v) / (4.0 * var_v)

    rl = 3.2409699419045213 * x - 1.5373831775700935 * y - 0.4986107602930033 * z
    gl = -0.9692436362808798 * x + 1.8759675015077206 * y + 0.04155505740717561 * z
    bl = 0.05563007969699361 * x - 0.20397695888897657 * y + 1.0569715142428786 * z

    return (_linear_to_srgb(rl), _linear_to_srgb(gl), _linear_to_srgb(bl))


def _hex_to_rgba(hex_str: str) -> tuple[float, float, float, float]:
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        r = int(s[0] * 2, 16) / 255.0
        g = int(s[1] * 2, 16) / 255.0
        b = int(s[2] * 2, 16) / 255.0
        return (r, g, b, 1.0)
    if len(s) == 4:
        r = int(s[0] * 2, 16) / 255.0
        g = int(s[1] * 2, 16) / 255.0
        b = int(s[2] * 2, 16) / 255.0
        a = int(s[3] * 2, 16) / 255.0
        return (r, g, b, a)
    if len(s) == 6:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (r, g, b, 1.0)
    if len(s) == 8:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        a = int(s[6:8], 16) / 255.0
        return (r, g, b, a)
    raise ValueError(f"Invalid hex color: {hex_str!r}")


def rgba_to_hex(
    rgba: Sequence[float],
    include_alpha: bool = False,
) -> str:
    """Format an sRGB ``[0, 1]`` tuple as a ``#rrggbb`` (or ``#rrggbbaa``) hex string.

    Parameters
    ----------
    rgba : tuple[float, float, float] or tuple[float, float, float, float]
        RGB or RGBA channels in ``[0.0, 1.0]`` (clamped to ``[0, 1]``).
    include_alpha : bool, default: False
        If ``True`` and a 4th alpha channel is ``< 1.0``, append the 2-digit
        hex alpha byte.

    Returns
    -------
    str
        Lowercase hex color string (``"#rrggbb"`` or ``"#rrggbbaa"``).
    """
    r = int(round(_clamp01(float(rgba[0])) * 255.0))
    g = int(round(_clamp01(float(rgba[1])) * 255.0))
    b = int(round(_clamp01(float(rgba[2])) * 255.0))
    if include_alpha and len(rgba) >= 4:
        a = int(round(_clamp01(float(rgba[3])) * 255.0))
        if a < 255:
            return f"#{r:02x}{g:02x}{b:02x}{a:02x}"
    return f"#{r:02x}{g:02x}{b:02x}"


_VALID_COLORSPACES = frozenset({"rgb", "hcl", "hsl", "hpl", "hls", "hsv"})


def _normalize_space(space: str) -> str:
    """Normalize colorspace aliases (`hsluv` -> `hsl`, `hpluv` -> `hpl`)."""
    sp = str(space).strip().lower()
    if sp == "hsluv":
        return "hsl"
    if sp == "hpluv":
        return "hpl"
    if sp not in _VALID_COLORSPACES:
        raise ValueError(
            f"Invalid colorspace {space!r}; expected 'hcl', 'hsl'/'hsluv', 'hpl'/'hpluv', 'hls', 'hsv', or 'rgb'"
        )
    return sp


def _lookup_rust_named_color(name: str) -> tuple[float, float, float, float] | None:
    """Resolve a named color via Rust's full catalog (Open Color, XKCD, CSS4) if compiled."""
    if _rust_named_color_rgba8 is None:
        return None
    try:
        r8, g8, b8, a8 = _rust_named_color_rgba8(name)
        return (r8 / 255.0, g8 / 255.0, b8 / 255.0, a8 / 255.0)
    except (KeyError, TypeError, ValueError):
        return None


def _resolve_color_pair(
    first: object, second: object
) -> tuple[float, float, float, float]:
    """Resolve a 2-tuple `('cmap', pos)`, `('cycle', idx)`, or `(color, alpha)` into RGBA."""
    from ._colors_cmap import Colormap
    from ._colors_cmap_helpers import (
        _lookup_builtin_stops,
        _lookup_custom_cmap,
        _lookup_custom_cycle,
        _resolve_cycle_colors,
        _split_cmap_suffix,
    )
    from ._colors_cycle import Cycle

    if isinstance(second, bool) or not isinstance(second, (int, float, np.number)):
        raise ValueError(
            f"Expected numeric position or alpha in 2-tuple color spec, got {second!r}"
        )
    pos = float(second)
    if not math.isfinite(pos):
        raise ValueError(f"Color tuple position/alpha must be finite, got {second!r}")

    if isinstance(first, Colormap):
        return first.sample_rgba(pos)
    if isinstance(first, Cycle):
        if isinstance(second, (int, np.integer)) or pos.is_integer():
            return parse_color_rgba(first.color_at(int(pos)))
        return Colormap(list(first)).sample_rgba(pos)

    if not isinstance(first, str):
        raise ValueError(f"Color sequence must have length 3 or 4, got 2")

    raw = first.strip()
    key = raw.lower()

    if _lookup_custom_cycle(raw) is not None or _resolve_cycle_colors(raw) is not None:
        cyc = Cycle(raw)
        if isinstance(second, (int, np.integer)) or pos.is_integer():
            return parse_color_rgba(cyc.color_at(int(pos)))
        return Colormap(list(cyc)).sample_rgba(pos)

    raw_base, _ = _split_cmap_suffix(raw)
    if (
        _lookup_custom_cmap(raw_base) is not None
        or _lookup_builtin_stops(raw_base) is not None
    ):
        return Colormap(raw).sample_rgba(pos)

    # Support Matplotlib `(color, alpha)` pairs when `first` is a single color spec
    is_single_color = (
        raw.startswith("#")
        or key in ("none", "transparent")
        or raw in _CUSTOM_COLORS
        or key in _CUSTOM_COLORS
        or key in _NAMED_COLORS
        or (len(raw) >= 2 and raw[0] in ("c", "C") and raw[1:].isdigit())
        or _lookup_rust_named_color(raw) is not None
    )
    if not is_single_color:
        try:
            gval = float(raw)
            is_single_color = 0.0 <= gval <= 1.0
        except ValueError:
            is_single_color = False

    if is_single_color:
        r, g, b, _ = parse_color_rgba(raw)
        return (r, g, b, _clamp01(pos))

    try:
        return Colormap(raw).sample_rgba(pos)
    except (KeyError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_colors_convert._resolve_color_pair: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )

    try:
        r, g, b, _ = parse_color_rgba(raw)
        return (r, g, b, _clamp01(pos))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Unknown color or colormap specification: {(first, second)!r}"
        ) from exc


def parse_color_rgba(color: object) -> tuple[float, float, float, float]:
    """Parse any Plotato color specification into an sRGB ``(r, g, b, a)`` tuple in ``[0, 1]``.

    Accepts hex strings (``"#rgb"``, ``"#rrggbb"``, ``"#rrggbbaa"``), CSS4/XKCD/
    Open-Color/custom named colors, ``"none"``/``"transparent"``, cycle indices
    (``"C0"``..``"C9"``), greyscale float strings (``"0.5"``), 2-tuples
    ``(cmap_or_cycle, pos)`` or ``(color, alpha)``, and 3- or 4-element RGB(A)
    sequences.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Color specification in any supported string, tuple, or numeric RGB(A)
        representation.

    Returns
    -------
    tuple[float, float, float, float]
        Parsed ``(r, g, b, a)`` tuple with channels in ``[0.0, 1.0]``.

    Raises
    ------
    TypeError
        If ``color`` has an unsupported container/scalar type.
    ValueError
        If ``color`` cannot be parsed as a valid color, colormap sample, or
        RGB(A) sequence.
    """
    if isinstance(color, (tuple, list, np.ndarray)):
        if len(color) == 2:
            return _resolve_color_pair(color[0], color[1])
        if len(color) == 3:
            return (float(color[0]), float(color[1]), float(color[2]), 1.0)
        if len(color) == 4:
            return (float(color[0]), float(color[1]), float(color[2]), float(color[3]))
        raise ValueError(f"Color sequence must have length 3 or 4, got {len(color)}")
    if not isinstance(color, str):
        raise TypeError(f"Unsupported color specification type: {type(color).__name__}")
    s = color.strip()
    if s.startswith("#"):
        return _hex_to_rgba(s)
    low = s.lower()
    if low in ("none", "transparent"):
        return (0.0, 0.0, 0.0, 0.0)
    if s in _CUSTOM_COLORS:
        return _hex_to_rgba(_CUSTOM_COLORS[s])
    if low in _CUSTOM_COLORS:
        return _hex_to_rgba(_CUSTOM_COLORS[low])
    if low in _NAMED_COLORS:
        return _hex_to_rgba(_NAMED_COLORS[low])
    if len(s) >= 2 and s[0] in ("c", "C") and s[1:].isdigit():
        idx = int(s[1:])
        from ._colors_cycle import Cycle
        from .rc import rc

        cyc = Cycle(rc["cycle"])
        return parse_color_rgba(cyc.color_at(idx))
    # Greyscale string float such as "0.5"
    try:
        gval = float(s)
        if 0.0 <= gval <= 1.0:
            return (gval, gval, gval, 1.0)
    except ValueError as _exc:
        _LOGGER.debug(
            "_colors_convert.parse_color_rgba: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    rust_rgba = _lookup_rust_named_color(s)
    if rust_rgba is not None:
        return rust_rgba
    try:
        from matplotlib.colors import to_rgba as _mpl_to_rgba

        return tuple(float(v) for v in _mpl_to_rgba(s))  # type: ignore[return-value]
    except (ImportError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unknown color specification: {color!r}") from exc


def _space_tuple_to_rgba(
    color: Sequence[float] | np.ndarray,
    space: str,
) -> tuple[float, float, float, float]:
    arr = [float(v) for v in color]
    if len(arr) not in (3, 4):
        raise ValueError(f"Color sequence must have length 3 or 4, got {len(arr)}")
    a = _clamp01(arr[3]) if len(arr) == 4 else 1.0
    sp = _normalize_space(space)
    if sp == "rgb":
        return (_clamp01(arr[0]), _clamp01(arr[1]), _clamp01(arr[2]), a)
    if sp == "hcl":
        r, g, b = _hcl_to_rgb(arr[0], arr[1], arr[2])
        return (r, g, b, a)
    if sp == "hsl":
        h = arr[0] % 360.0
        s = max(0.0, arr[1])
        lum = min(100.0, max(0.0, arr[2]))
        r, g, b = _hsluv.hsluv_to_rgb((h, s, lum))
        return (_clamp01(r), _clamp01(g), _clamp01(b), a)
    if sp == "hpl":
        h = arr[0] % 360.0
        s = max(0.0, arr[1])
        lum = min(100.0, max(0.0, arr[2]))
        r, g, b = _hsluv.hpluv_to_rgb((h, s, lum))
        return (_clamp01(r), _clamp01(g), _clamp01(b), a)
    if sp == "hls":
        h = (arr[0] % 360.0) / 360.0
        s = _clamp01(arr[1] / 100.0)
        lum = _clamp01(arr[2] / 100.0)
        r, g, b = colorsys.hls_to_rgb(h, lum, s)
        return (r, g, b, a)
    if sp == "hsv":
        h = (arr[0] % 360.0) / 360.0
        s = _clamp01(arr[1] / 100.0)
        v = _clamp01(arr[2] / 100.0)
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return (r, g, b, a)
    raise ValueError(f"Invalid colorspace {space!r}")


def to_rgba(
    color: object,
    alpha: float | None = None,
    space: str = "rgb",
    cycle: object = None,
) -> tuple[float, float, float, float]:
    """Translate any color specification into an sRGB ``(r, g, b, a)`` tuple in ``[0, 1]``.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Color specification: string name/hex/cycle index, ``(cmap, pos)`` pair,
        or a 3-/4-element channel tuple interpreted in ``space``.
    alpha : float, optional
        Optional opacity override in ``[0.0, 1.0]`` replacing the parsed alpha.
    space : {"rgb", "hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "rgb"
        Color space in which numeric 3-/4-element tuples are interpreted.
    cycle : str, Cycle, or Sequence, optional
        Custom color cycle used to resolve ``"C0"``, ``"C1"``, ... shorthands.

    Returns
    -------
    tuple[float, float, float, float]
        Converted ``(r, g, b, a)`` tuple in ``[0.0, 1.0]``.
    """
    sp = _normalize_space(space)
    if (
        sp != "rgb"
        and isinstance(color, (tuple, list, np.ndarray))
        and len(color) in (3, 4)
    ):
        rgba = _space_tuple_to_rgba(color, sp)
    elif cycle is not None and isinstance(color, str):
        s = color.strip()
        if len(s) >= 2 and s[0] in ("c", "C") and s[1:].isdigit():
            from ._colors_cycle import Cycle

            rgba = parse_color_rgba(Cycle(cycle).color_at(int(s[1:])))
        else:
            rgba = parse_color_rgba(s)
    else:
        rgba = parse_color_rgba(color)

    if alpha is not None:
        return (rgba[0], rgba[1], rgba[2], _clamp01(float(alpha)))
    return rgba


def to_rgb(
    color: object,
    space: str = "rgb",
    cycle: object = None,
) -> tuple[float, float, float]:
    """Translate any color specification into an sRGB ``(r, g, b)`` tuple in ``[0, 1]``.

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Color specification in any format accepted by ``to_rgba``.
    space : {"rgb", "hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"}, default: "rgb"
        Color space in which numeric 3-/4-element tuples are interpreted.
    cycle : str, Cycle, or Sequence, optional
        Custom color cycle used to resolve ``"C0"``, ``"C1"``, ... shorthands.

    Returns
    -------
    tuple[float, float, float]
        Converted ``(r, g, b)`` tuple in ``[0.0, 1.0]``.
    """
    r, g, b, _ = to_rgba(color, space=space, cycle=cycle)
    return (r, g, b)


def to_hex(
    color: object,
    space: str = "rgb",
    cycle: object = None,
    keep_alpha: bool = False,
) -> str:
    """Format a color specification as ``'#rrggbb'`` (or ``'#rrggbbaa'`` when ``keep_alpha=True``).

    Parameters
    ----------
    color : str, tuple, list, or numpy.ndarray
        Color specification in any format accepted by ``to_rgba``.
    space : {"rgb", "hcl", "hsl", "hsluv", "hpl", "hpluv", "hls", "hsv"} or bool, default: "rgb"
        Color space for numeric tuples (or a positional ``bool`` alias for
        ``keep_alpha`` for Matplotlib compatibility).
    cycle : str, Cycle, or Sequence, optional
        Custom color cycle used to resolve ``"C0"``, ``"C1"``, ... shorthands.
    keep_alpha : bool, default: False
        If ``True``, always emit 8-digit ``"#rrggbbaa"`` hex including alpha.

    Returns
    -------
    str
        Lowercase hexadecimal color string.
    """
    if isinstance(space, bool):
        keep_alpha = space
        space = "rgb"
    r, g, b, a = to_rgba(color, space=space, cycle=cycle)
    ri = int(round(_clamp01(r) * 255.0))
    gi = int(round(_clamp01(g) * 255.0))
    bi = int(round(_clamp01(b) * 255.0))
    if keep_alpha:
        ai = int(round(_clamp01(a) * 255.0))
        return f"#{ri:02x}{gi:02x}{bi:02x}{ai:02x}"
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def _normalize_color_string(color: object) -> str:
    """Validate any color specification and return `'#rrggbb'` (or `'#rrggbbaa'` if translucent).

    Raises `ValueError` for unparseable colors (including unsupported types, 0-D arrays,
    and numeric RGB(A) channels that are non-finite or outside `[0, 1]`).
    """
    if isinstance(color, np.ndarray):
        if color.ndim != 1:
            raise ValueError(f"Invalid color specification: {color!r}")
        color = tuple(color.tolist())
    if isinstance(color, (tuple, list)):
        if len(color) not in (3, 4):
            raise ValueError(f"Invalid color specification: {color!r}")
        if all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, bool)
            for v in color
        ):
            if not all(
                math.isfinite(float(v)) and 0.0 <= float(v) <= 1.0 for v in color
            ):
                raise ValueError(
                    f"Invalid color specification: {color!r} "
                    "(RGB(A) channels must be finite and within [0, 1])"
                )
    try:
        r, g, b, a = parse_color_rgba(color)
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError(f"Invalid color specification: {color!r}") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid color specification: {color!r}") from exc
    vals = (r, g, b, a)
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError(f"Invalid color specification: {color!r}")
    return rgba_to_hex(
        (_clamp01(r), _clamp01(g), _clamp01(b), _clamp01(a)), include_alpha=a < 1.0
    )
