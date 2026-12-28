"""Colormap, Cycle, and color manipulation helpers for Plotato."""

from __future__ import annotations

import colorsys
import itertools
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import hsluv as _hsluv

try:
    from ._plotato import (
        colormap_lut as _rust_colormap_lut,
        cycle_colors as _rust_cycle_colors,
        named_color_rgba8 as _rust_named_color_rgba8,
    )
except Exception:
    _rust_colormap_lut = _rust_cycle_colors = _rust_named_color_rgba8 = None

# Exact built-in colormap stops matching `crates/plotato-style/src/colormap.rs`.
_BUILTIN_COLORMAPS: dict[str, tuple[str, list[str]]] = {
    "fire": (
        "Fire",
        [
            "#ffffff",
            "#fbdcac",
            "#f6b66f",
            "#eb8f4d",
            "#da6845",
            "#c73b47",
            "#933151",
            "#662444",
            "#401731",
        ],
    ),
    "ice": (
        "Ice",
        [
            "#040613",
            "#212041",
            "#383975",
            "#3f57a3",
            "#427bb7",
            "#589dc3",
            "#7bbfd0",
            "#b1dee2",
            "#eafdfd",
        ],
    ),
    "dusk": (
        "Dusk",
        [
            "#ffffff",
            "#cbe1f9",
            "#97c3fa",
            "#85a1d8",
            "#7481b2",
            "#62648d",
            "#4c4869",
            "#362f47",
            "#201828",
        ],
    ),
    "glacial": (
        "Glacial",
        [
            "#ffffff",
            "#d1e9ed",
            "#a2cde8",
            "#99a8d7",
            "#9683b1",
            "#866186",
            "#6a455a",
            "#482d33",
            "#271814",
        ],
    ),
    "viridis": (
        "Viridis",
        [
            "#440154",
            "#472d7b",
            "#3b528b",
            "#2c728e",
            "#21918c",
            "#28ae80",
            "#5ec962",
            "#addc30",
            "#fde725",
        ],
    ),
    "plasma": (
        "Plasma",
        [
            "#0d0887",
            "#4c02a1",
            "#7e03a8",
            "#aa2395",
            "#cc4778",
            "#e66c5c",
            "#f89540",
            "#fdc527",
            "#f0f921",
        ],
    ),
    "inferno": (
        "Inferno",
        [
            "#000004",
            "#210c4a",
            "#57106e",
            "#8a226a",
            "#bc3754",
            "#e45a31",
            "#f98e09",
            "#f9cb35",
            "#fcffa4",
        ],
    ),
    "magma": (
        "Magma",
        [
            "#000004",
            "#1d1147",
            "#51127c",
            "#832681",
            "#b73779",
            "#e75263",
            "#fc8961",
            "#fec488",
            "#fcfdbf",
        ],
    ),
    "cividis": (
        "Cividis",
        [
            "#00224e",
            "#1a386f",
            "#434e6c",
            "#61656f",
            "#7d7c78",
            "#9b9476",
            "#bcae6c",
            "#dec958",
            "#fee838",
        ],
    ),
    "blues": (
        "Blues",
        [
            "#f7fbff",
            "#deebf7",
            "#c6dbef",
            "#9dcae1",
            "#6aaed6",
            "#4191c6",
            "#2070b4",
            "#08509b",
            "#08306b",
        ],
    ),
    "reds": (
        "Reds",
        [
            "#fff5f0",
            "#fee0d2",
            "#fcbba1",
            "#fc9272",
            "#fb694a",
            "#ee3a2c",
            "#ca181d",
            "#a30f15",
            "#67000d",
        ],
    ),
    "greys": (
        "Greys",
        [
            "#ffffff",
            "#f0f0f0",
            "#d9d9d9",
            "#bdbdbd",
            "#959595",
            "#727272",
            "#515151",
            "#242424",
            "#000000",
        ],
    ),
    "grays": (
        "Greys",
        [
            "#ffffff",
            "#f0f0f0",
            "#d9d9d9",
            "#bdbdbd",
            "#959595",
            "#727272",
            "#515151",
            "#242424",
            "#000000",
        ],
    ),
    "burd": (
        "BuRd",
        [
            "#053061",
            "#2a71b2",
            "#6bacd1",
            "#c2ddec",
            "#f7f6f6",
            "#fbccb4",
            "#e48066",
            "#ba2832",
            "#67001f",
        ],
    ),
    "icefire": (
        "IceFire",
        [
            "#bde7db",
            "#60abcd",
            "#4167c7",
            "#37355c",
            "#1f1e1e",
            "#5c2935",
            "#b93540",
            "#ed7e40",
            "#ffd4ac",
        ],
    ),
    "rdbu": (
        "RdBu",
        [
            "#67001f",
            "#ba2832",
            "#e48066",
            "#fbccb4",
            "#f7f6f6",
            "#c2ddec",
            "#6bacd1",
            "#2a71b2",
            "#053061",
        ],
    ),
    "coolwarm": (
        "CoolWarm",
        [
            "#3b4cc0",
            "#6788ee",
            "#9abbff",
            "#c9d7f0",
            "#ededed",
            "#f7c2a9",
            "#ef8a62",
            "#d65244",
            "#b40426",
        ],
    ),
    "twilight": (
        "twilight",
        [
            "#e2d9e2",
            "#94b4c6",
            "#6275ba",
            "#592a8e",
            "#301436",
            "#751e4f",
            "#b35852",
            "#cca58b",
            "#e2d9e2",
        ],
    ),
}

# Exact built-in color cycles matching `crates/plotato-style/src/cycle.rs`.
_BUILTIN_CYCLES: dict[str, tuple[str, list[str]]] = {
    "colorblind": (
        "colorblind",
        ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#f0e442", "#56b4e9"],
    ),
    "ultraplot": (
        "colorblind",
        ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#f0e442", "#56b4e9"],
    ),
    "nature_minimal": (
        "nature_minimal",
        ["#2b5b84", "#c85a32", "#2a7b76", "#d4a03c", "#7e5a82", "#7a8288"],
    ),
    "minimal": (
        "nature_minimal",
        ["#2b5b84", "#c85a32", "#2a7b76", "#d4a03c", "#7e5a82", "#7a8288"],
    ),
    "colorblind10": (
        "colorblind10",
        [
            "#0173b2",
            "#de8f05",
            "#029e73",
            "#d55e00",
            "#cc78bc",
            "#ca9161",
            "#fbafe4",
            "#949494",
            "#ece133",
            "#56b4e9",
        ],
    ),
    "default": (
        "default",
        [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ],
    ),
    "tab10": (
        "tab10",
        [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ],
    ),
    "tab20": (
        "tab20",
        [
            "#1f77b4",
            "#aec7e8",
            "#ff7f0e",
            "#ffbb78",
            "#2ca02c",
            "#98df8a",
            "#d62728",
            "#ff9896",
            "#9467bd",
            "#c5b0d5",
            "#8c564b",
            "#c49c94",
            "#e377c2",
            "#f7b6d2",
            "#7f7f7f",
            "#c7c7c7",
            "#bcbd22",
            "#dbdb8d",
            "#17becf",
            "#9edae5",
        ],
    ),
    "tab20b": (
        "tab20b",
        [
            "#393b79",
            "#5254a3",
            "#6b6ecf",
            "#9c9ede",
            "#637939",
            "#8ca252",
            "#b5cf6b",
            "#cedb9c",
            "#8c6d31",
            "#bd9e39",
            "#e7ba52",
            "#e7cb94",
            "#843c39",
            "#ad494a",
            "#d6616b",
            "#e7969c",
            "#7b4173",
            "#a55194",
            "#ce6dbd",
            "#de9ed6",
        ],
    ),
    "tab20c": (
        "tab20c",
        [
            "#3182bd",
            "#6baed6",
            "#9ecae1",
            "#c6dbef",
            "#e6550d",
            "#fd8d3c",
            "#fdae6b",
            "#fdd0a2",
            "#31a354",
            "#74c476",
            "#a1d99b",
            "#c7e9c0",
            "#756bb1",
            "#9e9ac8",
            "#bcbddc",
            "#dadaeb",
            "#636363",
            "#969696",
            "#bdbdbd",
            "#d9d9d9",
        ],
    ),
    "tableau": (
        "tableau",
        [
            "#006ba4",
            "#ff800e",
            "#ababab",
            "#595959",
            "#5f9ed1",
            "#c85200",
            "#898989",
            "#a2c8ec",
            "#ffbc79",
            "#cfcfcf",
        ],
    ),
    "538": (
        "538",
        ["#008fd5", "#fc4f30", "#e5ae38", "#6d904f", "#8b8b8b", "#810f7c"],
    ),
    "fivethirtyeight": (
        "538",
        ["#008fd5", "#fc4f30", "#e5ae38", "#6d904f", "#8b8b8b", "#810f7c"],
    ),
    "ggplot": (
        "ggplot",
        ["#e24a33", "#348abd", "#988ed5", "#777777", "#fbc15e", "#8eba42", "#ffb5b8"],
    ),
    "bmh": (
        "bmh",
        [
            "#348abd",
            "#a60628",
            "#7a68a6",
            "#467821",
            "#d55e00",
            "#cc79a7",
            "#56b4e9",
            "#009e73",
            "#f0e442",
            "#0072b2",
        ],
    ),
    "classic": (
        "classic",
        ["#0000ff", "#008000", "#ff0000", "#00bfbf", "#bf00bf", "#bfbf00", "#000000"],
    ),
    "flatui": (
        "FlatUI",
        ["#3498db", "#e74c3c", "#95a5a6", "#34495e", "#2ecc71", "#9b59b6"],
    ),
    "seaborn": (
        "seaborn",
        ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#ccb974", "#64b5cd"],
    ),
    "accent": (
        "Accent",
        [
            "#7fc97f",
            "#beaed4",
            "#fdc086",
            "#ffff99",
            "#386cb0",
            "#f0027f",
            "#bf5b17",
            "#666666",
        ],
    ),
    "paired": (
        "Paired",
        [
            "#a6cee3",
            "#1f78b4",
            "#b2df8a",
            "#33a02c",
            "#fb9a99",
            "#e31a1c",
            "#fdbf6f",
            "#ff7f00",
            "#cab2d6",
            "#6a3d9a",
            "#ffff99",
            "#b15928",
        ],
    ),
    "pastel1": (
        "Pastel1",
        [
            "#fbb4ae",
            "#b3cde3",
            "#ccebc5",
            "#decbe4",
            "#fed9a6",
            "#ffffcc",
            "#e5d8bd",
            "#fddaec",
            "#f2f2f2",
        ],
    ),
    "pastel2": (
        "Pastel2",
        [
            "#b3e2cd",
            "#fdcdac",
            "#cbd5e8",
            "#f4cae4",
            "#e6f5c9",
            "#fff2ae",
            "#f1e2cc",
            "#cccccc",
        ],
    ),
    "qual1": (
        "Qual1",
        ["#5bbe94", "#91be64", "#e5cf6c", "#e87b70", "#cc6686", "#5884b3"],
    ),
    "qual2": (
        "Qual2",
        [
            "#5bbe94",
            "#b6e3d1",
            "#91be64",
            "#cce5b5",
            "#e5cf6c",
            "#f9ebaa",
            "#e87b70",
            "#f2cec1",
            "#cc6686",
            "#e5b5c5",
            "#5884b3",
            "#b6cee5",
        ],
    ),
    "set1": (
        "Set1",
        [
            "#e41a1c",
            "#377eb8",
            "#4daf4a",
            "#984ea3",
            "#ff7f00",
            "#ffff33",
            "#a65628",
            "#f781bf",
            "#999999",
        ],
    ),
    "set2": (
        "Set2",
        [
            "#66c2a5",
            "#fc8d62",
            "#8da0cb",
            "#e78ac3",
            "#a6d854",
            "#ffd92f",
            "#e5c494",
            "#b3b3b3",
        ],
    ),
    "set3": (
        "Set3",
        [
            "#8dd3c7",
            "#ffffb3",
            "#bebada",
            "#fb8072",
            "#80b1d3",
            "#fdb462",
            "#b3de69",
            "#fccde5",
            "#d9d9d9",
            "#bc80bd",
            "#ccebc5",
            "#ffed6f",
        ],
    ),
    "dark2": (
        "Dark2",
        [
            "#1b9e77",
            "#d95f02",
            "#7570b3",
            "#e7298a",
            "#66a61e",
            "#e6ab02",
            "#a6761d",
            "#666666",
        ],
    ),
    "okabe_ito": (
        "okabe_ito",
        [
            "#000000",
            "#e69f00",
            "#56b4e9",
            "#009e73",
            "#f0e442",
            "#0072b2",
            "#d55e00",
            "#cc79a7",
        ],
    ),
    "okabe-ito": (
        "okabe_ito",
        [
            "#000000",
            "#e69f00",
            "#56b4e9",
            "#009e73",
            "#f0e442",
            "#0072b2",
            "#d55e00",
            "#cc79a7",
        ],
    ),
}

# Common named colors (UltraPlot / CSS4 / tab colors, pure Python, zero Matplotlib dependency).
_NAMED_COLORS: dict[str, str] = {
    "k": "#000000",
    "black": "#000000",
    "w": "#ffffff",
    "white": "#ffffff",
    "r": "#ff0000",
    "red": "#ff0000",
    "g": "#008000",
    "green": "#008000",
    "b": "#0000ff",
    "blue": "#0000ff",
    "c": "#00bfbf",
    "cyan": "#00ffff",
    "m": "#bf00bf",
    "magenta": "#ff00ff",
    "y": "#bfbf00",
    "yellow": "#ffff00",
    "orange": "#f97306",
    "purple": "#94568c",
    "gray": "#929591",
    "grey": "#929591",
    "tab:blue": "#1f77b4",
    "tab:orange": "#ff7f0e",
    "tab:green": "#2ca02c",
    "tab:red": "#d62728",
    "tab:purple": "#9467bd",
    "tab:brown": "#8c564b",
    "tab:pink": "#e377c2",
    "tab:gray": "#7f7f7f",
    "tab:grey": "#7f7f7f",
    "tab:olive": "#bcbd22",
    "tab:cyan": "#17becf",
    "navy": "#000080",
    "teal": "#008080",
    "coral": "#ff7f50",
    "crimson": "#dc143c",
    "steelblue": "#4682b4",
    "slategray": "#708090",
    "slategrey": "#708090",
    "gold": "#ffd700",
    "indigo": "#4b0082",
    "olive": "#808000",
    "tomato": "#ff6347",
    "royalblue": "#4169e1",
    "forestgreen": "#228b22",
    "darkorange": "#ff8c00",
    "lightgray": "#d3d3d3",
    "lightgrey": "#d3d3d3",
    "darkgray": "#a9a9a9",
    "darkgrey": "#a9a9a9",
    "dimgray": "#696969",
    "dimgrey": "#696969",
    "silver": "#c0c0c0",
    "brown": "#a52a2a",
    "pink": "#ffc0cb",
    "skyblue": "#87ceeb",
    "lightblue": "#add8e6",
    "darkblue": "#00008b",
    "darkred": "#8b0000",
    "maroon": "#800000",
    "salmon": "#fa8072",
    "turquoise": "#40e0d0",
    "orchid": "#da70d6",
    "violet": "#ee82ee",
    "plum": "#dda0dd",
    "khaki": "#f0e68c",
    "beige": "#f5f5dc",
    "ivory": "#fffff0",
    "wheat": "#f5deb3",
    "peru": "#cd853f",
    "sienna": "#a0522d",
    "chocolate": "#d2691e",
    "tan": "#d2b48c",
    "firebrick": "#b22222",
    "indianred": "#cd5c5c",
    "orangered": "#ff4500",
    "dodgerblue": "#1e90ff",
    "deepskyblue": "#00bfff",
    "cornflowerblue": "#6495ed",
    "midnightblue": "#191970",
    "seagreen": "#2e8b57",
    "limegreen": "#32cd32",
    "lime": "#00ff00",
    "aqua": "#00ffff",
    "fuchsia": "#ff00ff",
    "lavender": "#e6e6fa",
    "thistle": "#d8bfd8",
    "chartreuse": "#7fff00",
    "aquamarine": "#7fffd4",
}

# Global custom registries wired into Colormap, Cycle, and parse_color_rgba.
_CUSTOM_CMAPS: dict[str, Colormap] = {}
_CUSTOM_CYCLES: dict[str, Cycle] = {}
_CUSTOM_COLORS: dict[str, str] = {}
_CUSTOM_FONTS: dict[str, str] = {}

# CIELUV / D65 constants for pure-Python perceptual HCL conversions.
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
    rgba: tuple[float, float, float] | tuple[float, float, float, float],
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
    except Exception:
        return None


def _resolve_color_pair(first: Any, second: Any) -> tuple[float, float, float, float]:
    """Resolve a 2-tuple `('cmap', pos)`, `('cycle', idx)`, or `(color, alpha)` into RGBA."""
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
    except Exception:
        pass

    try:
        r, g, b, _ = parse_color_rgba(raw)
        return (r, g, b, _clamp01(pos))
    except Exception as exc:
        raise ValueError(
            f"Unknown color or colormap specification: {(first, second)!r}"
        ) from exc


def parse_color_rgba(color: Any) -> tuple[float, float, float, float]:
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
        from .rc import rc

        cyc = Cycle(rc["cycle"])
        return parse_color_rgba(cyc.color_at(idx))
    # Greyscale string float such as "0.5"
    try:
        gval = float(s)
        if 0.0 <= gval <= 1.0:
            return (gval, gval, gval, 1.0)
    except ValueError:
        pass
    rust_rgba = _lookup_rust_named_color(s)
    if rust_rgba is not None:
        return rust_rgba
    try:
        from matplotlib.colors import to_rgba as _mpl_to_rgba

        return tuple(float(v) for v in _mpl_to_rgba(s))  # type: ignore[return-value]
    except Exception as exc:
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
    color: Any,
    alpha: float | None = None,
    space: str = "rgb",
    cycle: Any = None,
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
            rgba = parse_color_rgba(Cycle(cycle).color_at(int(s[1:])))
        else:
            rgba = parse_color_rgba(s)
    else:
        rgba = parse_color_rgba(color)

    if alpha is not None:
        return (rgba[0], rgba[1], rgba[2], _clamp01(float(alpha)))
    return rgba


def to_rgb(
    color: Any,
    space: str = "rgb",
    cycle: Any = None,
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
    color: Any,
    space: str = "rgb",
    cycle: Any = None,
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


def _normalize_color_string(color: Any) -> str:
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


def to_xyza(
    color: Any,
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
    color: Any,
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
    color: Any,
    space: str = "hcl",
) -> str:
    x, y, z, a = to_xyza(color, space=space)
    updated = fn([float(x), float(y), float(z)])
    rgba = to_rgba((updated[0], updated[1], updated[2], a), space=space)
    return rgba_to_hex(rgba, include_alpha=(a < 1.0))


def set_alpha(color: Any, alpha: float) -> str:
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


def set_hue(color: Any, hue: float, space: str = "hcl") -> str:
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


def set_saturation(color: Any, sat: float, space: str = "hcl") -> str:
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


def set_luminance(color: Any, lum: float, space: str = "hcl") -> str:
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


def shift_hue(color: Any, shift: float = 0.0, space: str = "hcl") -> str:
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


def scale_saturation(color: Any, scale: float = 1.0, space: str = "hcl") -> str:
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


def relative_luminance(color: Any) -> float:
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


def contrasting_text_color(color: Any) -> str:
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


def scale_luminance(color: Any, scale: float, space: str | None = None) -> str:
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


def _interpolate_stops(
    stops_rgba: list[tuple[float, float, float, float]],
    t: float,
) -> tuple[float, float, float, float]:
    if not stops_rgba:
        return (0.0, 0.0, 0.0, 1.0)
    if len(stops_rgba) == 1:
        return stops_rgba[0]
    u = 0.0 if not np.isfinite(t) else min(1.0, max(0.0, float(t)))
    scaled = u * (len(stops_rgba) - 1)
    lo = min(int(np.floor(scaled)), len(stops_rgba) - 2)
    frac = scaled - lo
    c0 = stops_rgba[lo]
    c1 = stops_rgba[lo + 1]
    return (
        c0[0] + (c1[0] - c0[0]) * frac,
        c0[1] + (c1[1] - c0[1]) * frac,
        c0[2] + (c1[2] - c0[2]) * frac,
        c0[3] + (c1[3] - c0[3]) * frac,
    )


def _split_cmap_suffixes(name: str) -> tuple[str, bool, bool]:
    """Strip repeated `_r`/`_R` (reverse) and `_s`/`_S` (180° cyclic shift) suffixes."""
    base = name.strip()
    rev = False
    shifted = False
    while True:
        if base.endswith("_r") or base.endswith("_R"):
            rev = not rev
            base = base[:-2]
        elif base.endswith("_s") or base.endswith("_S"):
            shifted = not shifted
            base = base[:-2]
        else:
            break
    return base, rev, shifted


def _split_cmap_suffix(name: str) -> tuple[str, bool]:
    base, rev, _ = _split_cmap_suffixes(name)
    return base, rev


def _format_cmap_suffixes(base: str, reverse: bool, shift_deg: float = 0.0) -> str:
    out = base
    if reverse:
        out = f"{out}_r"
    if math.isclose(float(shift_deg) % 360.0, 180.0, abs_tol=1e-9):
        out = f"{out}_s"
    return out


def _lookup_custom_cmap(name: str) -> Colormap | None:
    if name in _CUSTOM_CMAPS:
        return _CUSTOM_CMAPS[name]
    low = name.lower()
    for key, cmap in _CUSTOM_CMAPS.items():
        if key.lower() == low:
            return cmap
    raw_base, rev, shifted = _split_cmap_suffixes(name)
    if not raw_base:
        return None
    if rev or shifted:
        base_low = raw_base.lower()
        for key, cmap in _CUSTOM_CMAPS.items():
            if key.lower() == base_low:
                out = cmap.reversed() if rev else cmap.copy()
                if shifted:
                    out = out.shifted(180.0)
                return out
    if _lookup_builtin_stops(raw_base) is None:
        from .plugins import _ensure_default_plugins_loaded

        _ensure_default_plugins_loaded()
        for key, cmap in _CUSTOM_CMAPS.items():
            if key.lower() == low:
                return cmap
        if rev or shifted:
            base_low = raw_base.lower()
            for key, cmap in _CUSTOM_CMAPS.items():
                if key.lower() == base_low:
                    out = cmap.reversed() if rev else cmap.copy()
                    return out.shifted(180.0) if shifted else out
        if (resolved_cyc := _resolve_cycle_colors(raw_base)) is not None:
            canon, hexes = resolved_cyc
            out_cyc: Colormap = DiscreteColormap(hexes, name=canon, reverse=rev)
            return out_cyc.shifted(180.0) if shifted else out_cyc
        try:
            from matplotlib import colormaps as mpl_cmaps

            mpl_cm = mpl_cmaps[raw_base]
            stops = [
                tuple(float(v) for v in mpl_cm(u)) for u in np.linspace(0.0, 1.0, 256)
            ]  # type: ignore[misc]
            out_mpl = _make_colormap_from_stops(
                stops, raw_base, reverse=rev, is_builtin=False
            )
            return out_mpl.shifted(180.0) if shifted else out_mpl
        except Exception:
            pass
        if raw_base.strip().lower() not in ("none", "transparent"):
            try:
                mono = PerceptualColormap.from_color(
                    raw_base, parse_color_rgba(raw_base)
                )
                out_mono = mono.reversed() if rev else mono
                return out_mono.shifted(180.0) if shifted else out_mono
            except (ValueError, TypeError):
                pass
    return None


def _lookup_custom_cycle(name: str) -> Cycle | None:
    if name in _CUSTOM_CYCLES:
        return _CUSTOM_CYCLES[name]
    low = name.lower()
    for key, cyc in _CUSTOM_CYCLES.items():
        if key.lower() == low:
            return cyc
    return None


def _lookup_builtin_stops(
    name: str,
) -> tuple[str, list[tuple[float, float, float, float]], bool] | None:
    """Resolve a built-in legacy or Rust colormap name into `(canon_name, rgba_stops, is_cyclic)`."""
    trimmed = name.strip()
    key = trimmed.lower()
    if key in _BUILTIN_COLORMAPS:
        canon, hex_stops = _BUILTIN_COLORMAPS[key]
        return canon, [_hex_to_rgba(h) for h in hex_stops], (key == "twilight")
    if _rust_colormap_lut is not None:
        try:
            lut = _rust_colormap_lut(trimmed)
        except Exception:
            return None
        stops = [(r / 255.0, g / 255.0, b / 255.0, a / 255.0) for r, g, b, a in lut]
        is_cyclic = key in {
            "twilight",
            "twilight_shifted",
            "phase",
            "hsv",
            "romao",
            "bamo",
            "broco",
            "corko",
            "viko",
        }
        return trimmed, stops, is_cyclic
    return None


def _resolve_cycle_colors(name: str) -> tuple[str, list[str]] | None:
    """Resolve a built-in legacy or Rust cycle name into `(canon_name, hex_colors)`."""
    trimmed = name.strip()
    key = trimmed.lower()
    if key in _BUILTIN_CYCLES:
        canon, hexes = _BUILTIN_CYCLES[key]
        return canon, list(hexes)
    if _rust_cycle_colors is not None:
        try:
            hexes = _rust_cycle_colors(trimmed)
        except Exception:
            return None
        return trimmed, list(hexes)
    return None


def _make_colormap_from_stops(
    stops: list[tuple[float, float, float, float]],
    base_name: str,
    *,
    left: float = 0.0,
    right: float = 1.0,
    reverse: bool = False,
    discrete: int | None = None,
    gamma: float = 1.0,
    shift: float = 0.0,
    shifted_180: bool = False,
    cut_val: float | None = None,
    alpha: float | Sequence[float] | None = None,
    cyclic: bool = False,
    is_builtin: bool = False,
) -> Colormap:
    """Internal helper to construct a `Colormap` from precomputed RGBA stops."""
    cm = Colormap.__new__(Colormap)
    cm.base_name = str(base_name)
    cm._stops = list(stops)
    cm._is_builtin = bool(is_builtin)
    cm.left = float(left)
    cm.right = float(right)
    cm.reverse = bool(reverse)
    cm.discrete = int(discrete) if discrete is not None else None
    cm.gamma = float(gamma)
    cm.shift = float(shift) % 360.0
    cm._shifted_180 = bool(shifted_180)
    cm.cut_val = float(cut_val) if cut_val is not None else None
    cm._alpha = alpha
    cm._under = None
    cm._over = None
    cm._bad = None
    cm.cyclic = bool(cyclic)
    cm._cyclic = cm.cyclic
    cm.name = _format_cmap_suffixes(
        cm.base_name, cm.reverse, 180.0 if cm._shifted_180 else 0.0
    )
    return cm


def _is_scalar_num(val: Any) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, bool)


def _scalar_cmap_opt(val: Any, default: Any) -> Any:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        if len(val) == 1:
            return val[0]
        raise ValueError(
            f"Expected scalar or length-1 sequence for single colormap, got length {len(val)}"
        )
    return default if val is None else val


class Colormap:
    r"""UltraPlot-style colormap helper with composition, slicing, cut, shift, alpha, and discretization.

    Constructs continuous, perceptual, discrete, or concatenated colormaps from
    built-in names, color sequences, ``Cycle`` objects, or multiple colormaps
    merged sequentially.

    Parameters
    ----------
    *args : str, Colormap, Cycle, or Sequence
        One or more built-in/registered colormap names, color specifications,
        ``Colormap``/``Cycle`` instances, or color lists to construct or merge.
        Also supports legacy positional slicing ``Colormap(name, left, right)``.
    name : str, optional
        Explicit name assigned to the resulting colormap.
    left : float or Sequence[float], default: 0.0
        Lower fractional truncation bound in ``[0.0, 1.0)`` (or per-input
        sequence when merging multiple colormaps).
    right : float or Sequence[float], default: 1.0
        Upper fractional truncation bound in ``(0.0, 1.0]`` (or per-input
        sequence when merging multiple colormaps).
    cut : float or Sequence[float | None], optional
        Central fraction to punch out (positive) or expand (negative) from a
        diverging colormap.
    reverse : bool or Sequence[bool], default: False
        If ``True``, reverse colormap direction (or per-input booleans when
        merging).
    shift : float or Sequence[float], default: 0.0
        Cyclic phase rotation in degrees (``0`` to ``360``).
    discrete : int or bool, optional
        Optional number of discrete color bins (``True`` defaults to ``10``).
    listmode : {"continuous", "perceptual", "discrete"}, optional
        Interpolation mode used when constructing from an explicit color list.
    alpha : float or Sequence[float], optional
        Uniform opacity or alpha ramp applied across the colormap.
    gamma : float, default: 1.0
        Strictly positive finite gamma exponent warping the sampling coordinate
        ``t ** gamma``.
    samples : int or Sequence[int | float], optional
        Number of sampled bins or per-component sample counts.
    cyclic : bool, default: False
        Mark this colormap as cyclic (endpoints wrap smoothly).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-2.5, 2.5, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> Z = np.sin(X) * np.cos(Y) + 0.35 * np.exp(-(X**2 + Y**2))
    >>> cmap = plt.Colormap("viridis", left=0.1, right=0.92).cut(0.0)
    >>> fig, ax = plt.subplots(refwidth=3.5)
    >>> m = ax.pcolormesh(X, Y, Z, cmap=cmap)
    >>> ax.colorbar(m, label=r"Potential ($\Phi$)")
    >>> ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)", title="Sliced Colormap Field")
    >>> svg = fig.to_svg()
    """

    _shifted_180: bool = False

    def __init__(
        self,
        *args: Any,
        name: str | None = None,
        left: float | Sequence[float] = 0.0,
        right: float | Sequence[float] = 1.0,
        cut: float | Sequence[float | None] | None = None,
        reverse: bool | Sequence[bool] = False,
        shift: float | Sequence[float] = 0.0,
        discrete: int | bool | None = None,
        listmode: str | None = None,
        alpha: float | Sequence[float] | None = None,
        gamma: float = 1.0,
        samples: int | Sequence[int | float] | None = None,
        cyclic: bool = False,
    ) -> None:
        self.listmode: str | None = (
            str(listmode).strip().lower() if listmode is not None else None
        )
        if len(args) == 0:
            raise ValueError(
                "Colormap requires at least one colormap or color argument"
            )

        # Backward compatibility: Colormap(name, left, right) positional form
        if len(args) in (2, 3) and all(_is_scalar_num(a) for a in args[1:]):
            left = float(args[1])
            if len(args) == 3:
                right = float(args[2])
            args = (args[0],)

        gamma_f = float(gamma)
        if not math.isfinite(gamma_f) or gamma_f <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {gamma!r}")

        is_seq_samples = isinstance(samples, Sequence) and not isinstance(
            samples, (str, bytes)
        )
        if discrete is True:
            disc_n: int | None = (
                int(samples) if (samples is not None and not is_seq_samples) else 10
            )
        elif discrete is False or discrete is None:
            disc_n = (
                int(samples) if (samples is not None and not is_seq_samples) else None
            )
        else:
            disc_n = int(discrete)
        if disc_n is not None and disc_n < 1:
            raise ValueError(f"discrete/samples must be >= 1, got {disc_n!r}")

        self.gamma = 1.0
        self.shift = 0.0
        self._shifted_180 = False
        self.cut_val: float | None = None
        self._alpha: float | Sequence[float] | None = None
        self._under: tuple[float, float, float, float] | None = None
        self._over: tuple[float, float, float, float] | None = None
        self._bad: tuple[float, float, float, float] | None = None
        self.cyclic = bool(cyclic)
        self._cyclic = self.cyclic

        if len(args) > 1:
            # Multi-argument merging: expand per-arg options when sequences match len(args)
            n_args = len(args)

            def _per_arg(opt: Any, default: Any) -> list[Any]:
                if (
                    isinstance(opt, Sequence)
                    and not isinstance(opt, (str, bytes))
                    and len(opt) == n_args
                ):
                    return list(opt)
                return [default] * n_args

            lefts = _per_arg(left, 0.0)
            rights = _per_arg(right, 1.0)
            cuts = _per_arg(cut, None)
            revs = _per_arg(reverse, False)
            shifts = _per_arg(shift, 0.0)
            sampless = _per_arg(samples, None) if is_seq_samples else [None] * n_args
            parts = [
                Colormap(
                    a,
                    left=l_i,
                    right=r_i,
                    cut=c_i,
                    reverse=rv_i,
                    shift=sh_i,
                    samples=sp_i,
                    listmode=self.listmode,
                )
                for a, l_i, r_i, c_i, rv_i, sh_i, sp_i in zip(
                    args, lefts, rights, cuts, revs, shifts, sampless
                )
            ]
            merged = parts[0].append(*parts[1:], name=name)
            self.base_name = merged.base_name
            self._stops = list(merged._stops)
            self._is_builtin = False
            self.left = 0.0
            self.right = 1.0
            self.reverse = False
            self.discrete = disc_n
            self.gamma = gamma_f
            if not (isinstance(left, Sequence) and not isinstance(left, (str, bytes))):
                l_val = float(left)
                r_val = float(right)
                if not (0.0 <= l_val < r_val <= 1.0):
                    raise ValueError(
                        f"Colormap slice requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
                    )
                self.left = l_val
                self.right = r_val
            if not (
                isinstance(reverse, Sequence) and not isinstance(reverse, (str, bytes))
            ) and bool(reverse):
                self.reverse = True
            if (
                not (isinstance(cut, Sequence) and not isinstance(cut, (str, bytes)))
                and cut is not None
                and float(cut) != 0.0
            ):
                cut_cm = self.cut(cut=float(cut), left=self.left, right=self.right)
                self._stops = cut_cm._stops
                self.left = 0.0
                self.right = 1.0
                self.cut_val = float(cut)
            if (
                not (
                    isinstance(shift, Sequence) and not isinstance(shift, (str, bytes))
                )
                and float(shift) % 360.0 != 0.0
            ):
                sh_cm = self.shifted(float(shift))
                self._stops = sh_cm._stops
                self.shift = float(shift) % 360.0
            if alpha is not None:
                self.set_alpha(alpha)
            if name is not None:
                self.base_name = str(name)
                self.name = str(name)
            else:
                self.name = f"{self.base_name}_r" if self.reverse else self.base_name
            return

        src = args[0]
        left_f = float(_scalar_cmap_opt(left, 0.0))
        right_f = float(_scalar_cmap_opt(right, 1.0))
        if not (0.0 <= left_f < right_f <= 1.0):
            raise ValueError(
                f"Colormap slice requires 0.0 <= left < right <= 1.0, got left={left_f}, right={right_f}"
            )
        rev = bool(_scalar_cmap_opt(reverse, False))
        cut_raw = _scalar_cmap_opt(cut, None)
        cut_f = float(cut_raw) if cut_raw is not None else None
        shift_f = float(_scalar_cmap_opt(shift, 0.0)) % 360.0

        if isinstance(src, Colormap):
            self.base_name = src.base_name
            self._stops = list(src._stops)
            self._is_builtin = src._is_builtin
            self.left = src.left + (src.right - src.left) * left_f
            self.right = src.left + (src.right - src.left) * right_f
            self.reverse = src.reverse ^ rev
            self.discrete = disc_n if disc_n is not None else src.discrete
            if self.listmode is None:
                self.listmode = getattr(src, "listmode", None)
            self.gamma = src.gamma * gamma_f
            self.shift = src.shift
            self._shifted_180 = bool(getattr(src, "_shifted_180", False))
            self.cut_val = src.cut_val
            self._alpha = src._alpha
            self._under = getattr(src, "_under", None)
            self._over = getattr(src, "_over", None)
            self._bad = getattr(src, "_bad", None)
            self.cyclic = src.cyclic or bool(cyclic)
            self._cyclic = self.cyclic
        elif isinstance(src, str):
            raw_base, suffix_rev, suffix_shift = _split_cmap_suffixes(src)
            if not raw_base:
                from ._plotato import available_colormaps as _avail_cmaps
                from .rosti import rosti_error as _rosti_error

                raise ValueError(
                    _rosti_error(
                        "colormap",
                        f"Unknown colormap: {src!r}",
                        value=src,
                        candidates=_avail_cmaps(),
                    )
                )
            custom = _lookup_custom_cmap(raw_base)
            if custom is not None:
                self.base_name = custom.base_name
                self._stops = list(custom._stops)
                self._is_builtin = custom._is_builtin
                self.left = custom.left + (custom.right - custom.left) * left_f
                self.right = custom.left + (custom.right - custom.left) * right_f
                self.reverse = custom.reverse ^ suffix_rev ^ rev
                self.discrete = disc_n if disc_n is not None else custom.discrete
                if isinstance(custom, DiscreteColormap) and self.listmode is None:
                    self.listmode = "discrete"
                self.gamma = custom.gamma * gamma_f
                self._shifted_180 = (
                    bool(getattr(custom, "_shifted_180", False)) ^ suffix_shift
                )
                self.shift = (custom.shift + (180.0 if suffix_shift else 0.0)) % 360.0
                self.cut_val = custom.cut_val
                self._alpha = custom._alpha
                self._under = getattr(custom, "_under", None)
                self._over = getattr(custom, "_over", None)
                self._bad = getattr(custom, "_bad", None)
                self.cyclic = custom.cyclic or bool(cyclic) or suffix_shift
                self._cyclic = self.cyclic
            elif (builtin := _lookup_builtin_stops(raw_base)) is not None:
                canon, rgba_stops, is_cyclic = builtin
                self.base_name = canon
                self._stops = rgba_stops
                self._is_builtin = True
                self.left = left_f
                self.right = right_f
                self.reverse = suffix_rev ^ rev
                self._shifted_180 = suffix_shift
                self.shift = 180.0 if suffix_shift else 0.0
                self.discrete = disc_n
                self.gamma = gamma_f
                if is_cyclic or suffix_shift:
                    self.cyclic = True
                    self._cyclic = True
            else:
                loaded_mpl = False
                try:
                    from matplotlib import colormaps as mpl_cmaps

                    mpl_cm = mpl_cmaps[raw_base]
                    self.base_name = raw_base
                    self._stops = [
                        tuple(float(v) for v in mpl_cm(u))  # type: ignore[misc]
                        for u in np.linspace(0.0, 1.0, 256)
                    ]
                    self._is_builtin = False
                    loaded_mpl = True
                except Exception:
                    loaded_mpl = False

                if not loaded_mpl:
                    # Single-color monochrome perceptual colormap (e.g. Colormap('red') or Colormap('#2b5b84'))
                    try:
                        mono_rgba = parse_color_rgba(raw_base)
                    except (ValueError, TypeError) as exc:
                        from ._plotato import available_colormaps as _avail_cmaps
                        from .rosti import rosti_error as _rosti_error

                        raise ValueError(
                            _rosti_error(
                                "colormap",
                                f"Unknown colormap: {src!r}",
                                value=src,
                                candidates=_avail_cmaps(),
                            )
                        ) from exc
                    mono = PerceptualColormap.from_color(raw_base, mono_rgba)
                    self.base_name = mono.base_name
                    self._stops = list(mono._stops)
                    self._is_builtin = False
                self.left = left_f
                self.right = right_f
                self.reverse = suffix_rev ^ rev
                self._shifted_180 = suffix_shift
                self.shift = 180.0 if suffix_shift else 0.0
                if suffix_shift:
                    self.cyclic = True
                    self._cyclic = True
                self.discrete = disc_n
                self.gamma = gamma_f
        elif isinstance(src, Mapping):
            if any(
                str(k).lower() in ("r", "red", "g", "green", "b", "blue") for k in src
            ):
                built = ContinuousColormap(src, name=name or "custom")
            else:
                built = PerceptualColormap.from_hsl(name or "custom", **src)
            self.base_name = built.base_name
            self._stops = list(built._stops)
            self._is_builtin = False
            self.left = left_f
            self.right = right_f
            self.reverse = rev
            self.discrete = disc_n
            self.gamma = gamma_f
        elif isinstance(src, Sequence):
            if len(src) == 0:
                raise ValueError("Colormap stop sequence must not be empty")
            if all(isinstance(item, Colormap) for item in src):
                merged = src[0].append(*src[1:], name=name)
                self.base_name = merged.base_name
                self._stops = list(merged._stops)
                self._is_builtin = False
            elif (
                isinstance(src[0], (tuple, list))
                and len(src[0]) == 2
                and _is_scalar_num(src[0][0])
            ):
                built = ContinuousColormap(src, name=name or "custom")
                self.base_name = built.base_name
                self._stops = list(built._stops)
                self._is_builtin = False
            else:
                self.base_name = "custom"
                self._stops = [parse_color_rgba(c) for c in src]
                self._is_builtin = False
                if self.listmode == "discrete" and disc_n is None:
                    disc_n = len(self._stops)
            self.left = left_f
            self.right = right_f
            self.reverse = rev
            self.discrete = disc_n
            self.gamma = gamma_f
        elif callable(src) and hasattr(src, "name"):
            raw_name = str(getattr(src, "name", "custom"))
            self.base_name = raw_name
            self._stops = [
                tuple(float(v) for v in src(float(u)))  # type: ignore[misc]
                for u in np.linspace(0.0, 1.0, 256)
            ]
            self._is_builtin = False
            self.left = left_f
            self.right = right_f
            self.reverse = rev
            self.discrete = disc_n
            self.gamma = gamma_f
        else:
            raise TypeError(
                f"Colormap name must be str, Colormap, or sequence, got {type(src).__name__}"
            )

        if is_seq_samples and isinstance(samples, Sequence):
            sample_vals = [float(t) for t in samples]
            if (
                len(sample_vals) == 1
                and isinstance(samples[0], (int, np.integer))
                and int(samples[0]) > 1
            ):
                self.discrete = int(samples[0])
            elif len(sample_vals) > 0:
                self._stops = [self.sample_rgba(t) for t in sample_vals]
                self._is_builtin = False
                self.left = 0.0
                self.right = 1.0
                self.reverse = False
                self._shifted_180 = False
                self.discrete = len(self._stops)
                self.listmode = "discrete"

        if cut_f is not None and cut_f != 0.0:
            cut_cm = self.cut(cut=cut_f, left=self.left, right=self.right)
            self._stops = cut_cm._stops
            self._is_builtin = False
            self.left = 0.0
            self.right = 1.0
            self.reverse = False
            self._shifted_180 = False
            self.cut_val = cut_f

        if shift_f != 0.0:
            sh_cm = self.shifted(shift_f)
            self._stops = sh_cm._stops
            self._is_builtin = False
            self.left = 0.0
            self.right = 1.0
            self.reverse = False
            self._shifted_180 = False
            self.shift = (self.shift + shift_f) % 360.0

        if alpha is not None:
            self.set_alpha(alpha)

        if name is not None:
            self.base_name = str(name)
            self.name = str(name)
        else:
            self.name = _format_cmap_suffixes(
                self.base_name, self.reverse, 180.0 if self._shifted_180 else 0.0
            )

    def _map_t(self, t: float) -> float:
        u = 0.0 if not np.isfinite(t) else min(1.0, max(0.0, float(t)))
        if self.discrete is not None:
            if self.discrete == 1:
                u = 0.5
            else:
                idx = min(self.discrete - 1, int(u * self.discrete))
                u = idx / float(self.discrete - 1)
        if self.gamma != 1.0:
            u = u**self.gamma
        if self.reverse:
            u = 1.0 - u
        u = self.left + (self.right - self.left) * u
        if self._shifted_180:
            u = (u + 0.5) % 1.0
        return u

    def sample_rgba(self, t: float) -> tuple[float, float, float, float]:
        """Sample an ``[0, 1]`` RGBA tuple at normalized position ``t``.

        Parameters
        ----------
        t : float
            Normalized position in ``[0.0, 1.0]`` (clamped; non-finite maps to ``0.0``).

        Returns
        -------
        tuple[float, float, float, float]
            Sampled ``(r, g, b, a)`` tuple in ``[0.0, 1.0]``.
        """
        if (
            self.listmode == "discrete"
            and self.discrete is not None
            and self.discrete == len(self._stops)
            and self.gamma == 1.0
            and len(self._stops) > 0
        ):
            u = 0.0 if not np.isfinite(t) else min(1.0, max(0.0, float(t)))
            if self.reverse:
                u = 1.0 - u
            u = self.left + (self.right - self.left) * u
            if self._shifted_180:
                u = (u + 0.5) % 1.0
            idx = min(len(self._stops) - 1, int(u * len(self._stops)))
            return self._stops[idx]
        return _interpolate_stops(self._stops, self._map_t(t))

    def set_under(self, color: Any = "k", alpha: float | None = None) -> Colormap:
        """Set the color for out-of-range low values below ``vmin``.

        Parameters
        ----------
        color : str, tuple, or array-like, default: "k"
            Color specification used for under-range values.
        alpha : float, optional
            Optional opacity override in ``[0.0, 1.0]``.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).
        """
        r, g, b, a = parse_color_rgba(color)
        if alpha is not None:
            a = _clamp01(float(alpha))
        self._under = (r, g, b, a)
        return self

    def set_over(self, color: Any = "k", alpha: float | None = None) -> Colormap:
        """Set the color for out-of-range high values above ``vmax``.

        Parameters
        ----------
        color : str, tuple, or array-like, default: "k"
            Color specification used for over-range values.
        alpha : float, optional
            Optional opacity override in ``[0.0, 1.0]``.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).
        """
        r, g, b, a = parse_color_rgba(color)
        if alpha is not None:
            a = _clamp01(float(alpha))
        self._over = (r, g, b, a)
        return self

    def set_bad(
        self, color: Any = (0.0, 0.0, 0.0, 0.0), alpha: float | None = None
    ) -> Colormap:
        """Set the color for masked or ``NaN`` values.

        Parameters
        ----------
        color : str, tuple, or array-like, default: (0.0, 0.0, 0.0, 0.0)
            Color specification used for invalid/missing values.
        alpha : float, optional
            Optional opacity override in ``[0.0, 1.0]``.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).
        """
        r, g, b, a = parse_color_rgba(color)
        if alpha is not None:
            a = _clamp01(float(alpha))
        self._bad = (r, g, b, a)
        return self

    def get_under(self) -> tuple[float, float, float, float]:
        """Return the RGBA tuple used for under-range values.

        Returns
        -------
        tuple[float, float, float, float]
            Configured under-range RGBA tuple, or ``sample_rgba(0.0)`` if unset.
        """
        return self._under if self._under is not None else self.sample_rgba(0.0)

    def get_over(self) -> tuple[float, float, float, float]:
        """Return the RGBA tuple used for over-range values.

        Returns
        -------
        tuple[float, float, float, float]
            Configured over-range RGBA tuple, or ``sample_rgba(1.0)`` if unset.
        """
        return self._over if self._over is not None else self.sample_rgba(1.0)

    def get_bad(self) -> tuple[float, float, float, float]:
        """Return the RGBA tuple used for masked or ``NaN`` values.

        Returns
        -------
        tuple[float, float, float, float]
            Configured bad-value RGBA tuple, or transparent black if unset.
        """
        return self._bad if self._bad is not None else (0.0, 0.0, 0.0, 0.0)

    def sample(self, t: float) -> str:
        """Sample a ``#rrggbb`` hex color at normalized position ``t`` in ``[0, 1]``.

        Parameters
        ----------
        t : float
            Normalized position in ``[0.0, 1.0]``.

        Returns
        -------
        str
            Hexadecimal color string.
        """
        return rgba_to_hex(self.sample_rgba(t))

    def colors(self, n: int | None = None) -> list[str]:
        """Return ``n`` evenly sampled hex colors from this colormap.

        Parameters
        ----------
        n : int, optional
            Number of colors to sample (defaults to ``self.discrete`` or ``256``).

        Returns
        -------
        list[str]
            List of ``n`` hexadecimal color strings.

        Raises
        ------
        ValueError
            If the resolved sample count is ``< 1``.
        """
        count = (
            int(n)
            if n is not None
            else (self.discrete if self.discrete is not None else 256)
        )
        if count < 1:
            raise ValueError(f"sample count must be >= 1, got {count}")
        if count == 1:
            return [self.sample(0.5)]
        return [self.sample(i / float(count - 1)) for i in range(count)]

    def to_discrete_cyclic_lut(self, n_bins: int, n: int = 256) -> list[list[int]]:
        """Build a crisp non-interpolated stepped RGBA8 LUT cycling ``self._stops`` over ``n_bins`` bins.

        Parameters
        ----------
        n_bins : int
            Number of discrete stepped color intervals (clamped to ``>= 1``).
        n : int, default: 256
            Total lookup-table resolution passed to the Rust renderer (clamped to ``>= 2``).

        Returns
        -------
        list[list[int]]
            List of ``n`` ``[r, g, b, a]`` 8-bit integer entries in ``0..255``.
        """
        nb = max(1, int(n_bins))
        count = max(2, int(n))
        stops = list(reversed(self._stops)) if self.reverse else list(self._stops)
        if not stops:
            stops = [(0.0, 0.0, 0.0, 1.0)]
        lut: list[list[int]] = []
        for i in range(count):
            t = i / float(count - 1)
            b = min(nb - 1, int(math.floor(t * nb)))
            r, g, bl, a = stops[b % len(stops)]
            lut.append(
                [
                    int(round(_clamp01(r) * 255.0)),
                    int(round(_clamp01(g) * 255.0)),
                    int(round(_clamp01(bl) * 255.0)),
                    int(round(_clamp01(a) * 255.0)),
                ]
            )
        return lut

    def to_lut(self, n: int = 256) -> list[list[int]]:
        """Return an ``n``-entry RGBA8 ``[[r, g, b, a], ...]`` lookup table for Rust.

        Parameters
        ----------
        n : int, default: 256
            Number of LUT entries to sample (must be ``>= 1``).

        Returns
        -------
        list[list[int]]
            List of ``n`` ``[r, g, b, a]`` integer quads in ``0..255``.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        count = int(n)
        if count < 1:
            raise ValueError(f"LUT size n must be >= 1, got {n!r}")
        if count == 1:
            ts = [0.5]
        else:
            ts = [i / float(count - 1) for i in range(count)]
        lut: list[list[int]] = []
        for t in ts:
            r, g, b, a = self.sample_rgba(t)
            lut.append(
                [
                    int(round(_clamp01(r) * 255.0)),
                    int(round(_clamp01(g) * 255.0)),
                    int(round(_clamp01(b) * 255.0)),
                    int(round(_clamp01(a) * 255.0)),
                ]
            )
        return lut

    def is_custom_or_sliced(self) -> bool:
        """Return ``True`` if this colormap requires transferring a custom RGBA LUT to Rust.

        Returns
        -------
        bool
            ``True`` when the colormap is custom, sliced, cut, alpha-modified,
            gamma-warped, discrete, or non-180-degree shifted; ``False`` when a
            built-in Rust name suffices.
        """
        shift_mod = self.shift % 360.0
        has_custom_shift = shift_mod != 0.0 and not (
            self._shifted_180 and math.isclose(shift_mod, 180.0, abs_tol=1e-9)
        )
        return (
            (not self._is_builtin)
            or self.listmode == "discrete"
            or self.left != 0.0
            or self.right != 1.0
            or self.discrete is not None
            or self.gamma != 1.0
            or self._alpha is not None
            or has_custom_shift
            or (self.cut_val is not None and self.cut_val != 0.0)
        )

    def copy(self, name: str | None = None) -> Colormap:
        """Return an independent copy of this colormap.

        Parameters
        ----------
        name : str, optional
            Optional replacement name for the copied colormap.

        Returns
        -------
        Colormap
            Deep-copied ``Colormap`` preserving stops, slicing, alpha, and
            under/over/bad colors.
        """
        new_base = str(name) if name is not None else self.base_name
        cm = _make_colormap_from_stops(
            self._stops,
            new_base,
            left=self.left,
            right=self.right,
            reverse=self.reverse,
            discrete=self.discrete,
            gamma=self.gamma,
            shift=self.shift,
            shifted_180=self._shifted_180,
            cut_val=self.cut_val,
            alpha=self._alpha,
            cyclic=self.cyclic,
            is_builtin=self._is_builtin and name is None,
        )
        if name is not None:
            cm.name = str(name)
        cm.listmode = getattr(self, "listmode", None)
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        return cm

    def truncate(
        self,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Return a truncated copy sliced to ``[left, right]`` in ``[0, 1]``.

        Parameters
        ----------
        left : float, optional
            Lower normalized slice bound in ``[0.0, 1.0)`` (defaults to ``0.0``).
        right : float, optional
            Upper normalized slice bound in ``(0.0, 1.0]`` (defaults to ``1.0``).
        name : str, optional
            Optional name for the truncated colormap.

        Returns
        -------
        Colormap
            Truncated colormap covering ``[left, right]`` of this colormap.

        Raises
        ------
        ValueError
            If ``left`` and ``right`` do not satisfy ``0.0 <= left < right <= 1.0``.
        """
        l_val = 0.0 if left is None else max(0.0, float(left))
        r_val = 1.0 if right is None else min(1.0, float(right))
        if not (0.0 <= l_val < r_val <= 1.0):
            raise ValueError(
                f"truncate requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
            )
        if l_val == 0.0 and r_val == 1.0:
            return self.copy(name=name)
        cm = self.copy(name=name)
        cm.left = self.left + (self.right - self.left) * l_val
        cm.right = self.left + (self.right - self.left) * r_val
        cm._is_builtin = False
        return cm

    def cut(
        self,
        cut: float | None = 0.1,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Punch out (or expand when negative) the central ``cut`` fraction of the colormap.

        Parameters
        ----------
        cut : float, optional
            Central fraction removed when positive (default ``0.1``) or padded
            with the midpoint color when negative. ``0.0`` performs truncation
            only.
        left : float, optional
            Optional lower normalized slice bound before cutting.
        right : float, optional
            Optional upper normalized slice bound before cutting.
        name : str, optional
            Optional name for the resulting colormap.

        Returns
        -------
        Colormap
            New colormap with its central band removed or expanded.

        Raises
        ------
        ValueError
            If ``left``, ``right``, or ``cut`` lie outside valid bounds.
        """
        l_val = 0.0 if left is None else max(0.0, float(left))
        r_val = 1.0 if right is None else min(1.0, float(right))
        if not (0.0 <= l_val < r_val <= 1.0):
            raise ValueError(
                f"cut requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
            )
        c_val = 0.1 if cut is None else float(cut)
        if c_val == 0.0:
            return self.truncate(left=l_val, right=r_val, name=name)

        n_lut = 256
        if c_val > 0.0:
            offset = 0.5 * c_val
            if 0.5 - offset < l_val or 0.5 + offset > r_val:
                raise ValueError(
                    f"Invalid cut={c_val} for left={l_val} and right={r_val}"
                )
            half = n_lut // 2
            ts_left = np.linspace(l_val, 0.5 - offset, half)
            ts_right = np.linspace(0.5 + offset, r_val, n_lut - half)
            stops = [self.sample_rgba(float(t)) for t in ts_left] + [
                self.sample_rgba(float(t)) for t in ts_right
            ]
        else:
            pad_frac = min(1.0, abs(c_val))
            flank_frac = 0.5 * (1.0 - pad_frac)
            n_mid = max(2, int(round(n_lut * pad_frac)))
            n_left = max(1, int(round(n_lut * flank_frac)))
            n_right = max(1, n_lut - n_left - n_mid)
            mid_rgba = self.sample_rgba(0.5)
            ts_left = np.linspace(l_val, 0.5, n_left)
            ts_right = np.linspace(0.5, r_val, n_right)
            stops = (
                [self.sample_rgba(float(t)) for t in ts_left]
                + [mid_rgba] * n_mid
                + [self.sample_rgba(float(t)) for t in ts_right]
            )

        new_base = str(name) if name is not None else f"{self.base_name}_cut"
        cm = _make_colormap_from_stops(
            stops,
            new_base,
            discrete=self.discrete,
            cut_val=c_val,
            cyclic=self.cyclic,
            is_builtin=False,
        )
        if name is not None:
            cm.name = str(name)
        cm.listmode = getattr(self, "listmode", None)
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        return cm

    def shifted(self, shift: float = 180.0, name: str | None = None) -> Colormap:
        """Return a cyclically phase-shifted copy rotated by ``shift`` degrees.

        Parameters
        ----------
        shift : float, default: 180.0
            Phase rotation angle in degrees modulo ``360``.
        name : str, optional
            Optional name for the shifted colormap.

        Returns
        -------
        Colormap
            Cyclically shifted colormap instance.
        """
        s_deg = float(shift) % 360.0
        if s_deg == 0.0:
            return self.copy(name=name)
        frac = s_deg / 360.0
        n_lut = 256
        stops = [
            self.sample_rgba((i / float(n_lut - 1) + frac) % 1.0) for i in range(n_lut)
        ]
        new_base = str(name) if name is not None else f"{self.base_name}_s"
        cm = _make_colormap_from_stops(
            stops,
            new_base,
            discrete=self.discrete,
            shift=(self.shift + s_deg) % 360.0,
            cyclic=True,
            is_builtin=False,
        )
        if name is not None:
            cm.name = str(name)
        cm.listmode = getattr(self, "listmode", None)
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        return cm

    def set_alpha(self, alpha: float | Sequence[float]) -> Colormap:
        """Set a uniform opacity or multi-stop opacity ramp across the colormap.

        Parameters
        ----------
        alpha : float or Sequence[float]
            Single opacity in ``[0.0, 1.0]`` or a non-empty sequence of opacity
            stops linearly interpolated across the colormap range.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).

        Raises
        ------
        ValueError
            If ``alpha`` is an empty sequence.
        """
        if isinstance(alpha, Sequence) and not isinstance(alpha, (str, bytes)):
            alphas = [_clamp01(float(a)) for a in alpha]
            if len(alphas) == 0:
                raise ValueError("alpha sequence must not be empty")
            if len(alphas) == 1:
                a_val = alphas[0]
                self._stops = [(r, g, b, a_val) for r, g, b, _ in self._stops]
            else:
                if len(self._stops) < 256 and not isinstance(self, DiscreteColormap):
                    self._stops = [self.sample_rgba(i / 255.0) for i in range(256)]
                    self.left = 0.0
                    self.right = 1.0
                    self.reverse = False
                    self.gamma = 1.0
                xp = np.linspace(0.0, 1.0, len(alphas))
                ts = np.linspace(0.0, 1.0, len(self._stops))
                interp_a = np.interp(ts, xp, np.asarray(alphas, dtype=np.float64))
                self._stops = [
                    (r, g, b, _clamp01(float(a_i)))
                    for (r, g, b, _), a_i in zip(self._stops, interp_a)
                ]
            self._alpha = tuple(alphas)
        else:
            a_val = _clamp01(float(alpha))
            self._stops = [(r, g, b, a_val) for r, g, b, _ in self._stops]
            self._alpha = a_val
        self._is_builtin = False
        return self

    def append(
        self,
        *others: Any,
        ratios: Sequence[float] | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Concatenate this colormap with ``others``, optionally weighted by ``ratios``.

        Parameters
        ----------
        *others : str, Colormap, or Sequence
            Additional colormaps (or colormap specifications) appended in order.
        ratios : Sequence[float], optional
            Strictly positive relative weights matching ``1 + len(others)``
            controlling each segment's share of the combined colormap.
        name : str, optional
            Optional name for the concatenated colormap.

        Returns
        -------
        Colormap
            Merged colormap spanning all input colormaps sequentially.

        Raises
        ------
        ValueError
            If ``ratios`` length does not match or contains non-positive values.
        """
        if not others:
            return self.copy(name=name)
        cmaps = [self] + [o if isinstance(o, Colormap) else Colormap(o) for o in others]
        if ratios is None:
            weights = np.ones(len(cmaps), dtype=np.float64)
        else:
            weights = np.asarray([float(w) for w in ratios], dtype=np.float64)
            if weights.size != len(cmaps) or np.any(weights <= 0.0):
                raise ValueError(
                    "ratios must match number of colormaps and be strictly positive"
                )
        weights = weights / np.sum(weights)

        total_n = max(256, sum(max(16, len(c._stops)) for c in cmaps))
        counts = [max(2, int(round(w * total_n))) for w in weights]
        counts[-1] = max(2, total_n - sum(counts[:-1]))

        stops: list[tuple[float, float, float, float]] = []
        for cm, cnt in zip(cmaps, counts):
            for i in range(cnt):
                t = i / float(max(1, cnt - 1))
                stops.append(cm.sample_rgba(t))

        merged_name = (
            str(name) if name is not None else "_" + "_".join(c.name for c in cmaps)
        )
        cm_out = _make_colormap_from_stops(
            stops,
            merged_name,
            is_builtin=False,
        )
        cm_out.name = merged_name
        return cm_out

    def to_discrete(
        self, n: int | Sequence[float] = 10, name: str | None = None
    ) -> DiscreteColormap:
        """Convert this colormap into a ``DiscreteColormap`` by sampling ``n`` colors.

        Parameters
        ----------
        n : int or Sequence[float], default: 10
            Number of evenly spaced samples (``>= 1``), or an explicit sequence
            of normalized positions in ``[0.0, 1.0]`` to sample.
        name : str, optional
            Optional name for the resulting ``DiscreteColormap``.

        Returns
        -------
        DiscreteColormap
            Discrete stepped colormap containing the sampled colors.

        Raises
        ------
        ValueError
            If an integer ``n < 1`` is provided.
        """
        if isinstance(n, Sequence) and not isinstance(n, (str, bytes)):
            cols = [
                rgba_to_hex(self.sample_rgba(float(t)), include_alpha=True) for t in n
            ]
        else:
            count = int(n)
            if count < 1:
                raise ValueError(f"n must be >= 1, got {n!r}")
            cols = (
                [rgba_to_hex(self.sample_rgba(0.5), include_alpha=True)]
                if count == 1
                else [
                    rgba_to_hex(
                        self.sample_rgba(i / float(count - 1)), include_alpha=True
                    )
                    for i in range(count)
                ]
            )
        return DiscreteColormap(cols, name=name or self.base_name)

    def reversed(self) -> Colormap:
        """Return a reversed copy of this colormap.

        Returns
        -------
        Colormap
            New ``Colormap`` with inverted sampling direction.
        """
        return Colormap(self, reverse=True)

    def to_plotato_name(self) -> str:
        """Return the canonical Plotato colormap name (with ``_r`` / ``_s`` suffixes).

        Returns
        -------
        str
            Canonical colormap identifier string.
        """
        if self._is_builtin:
            return _format_cmap_suffixes(
                self.base_name,
                self.reverse,
                180.0 if self._shifted_180 else 0.0,
            )
        return self.name

    def __call__(self, t: float | Sequence[float] | np.ndarray) -> str | list[str]:
        if isinstance(t, (int, float, np.number)):
            return self.sample(float(t))
        return [self.sample(float(v)) for v in np.asarray(t, dtype=np.float64).ravel()]

    def __str__(self) -> str:
        return self.to_plotato_name()

    def __repr__(self) -> str:
        return (
            f"Colormap({self.base_name!r}, left={self.left}, right={self.right}, "
            f"reverse={self.reverse}, discrete={self.discrete!r})"
        )


def _eval_segment_channel(spec: Any, xs: np.ndarray) -> np.ndarray:
    if callable(spec):
        vals = np.asarray(spec(xs), dtype=np.float64)
        return np.clip(vals, 0.0, 1.0)
    arr = np.asarray(spec, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(
            "segmentdata entries must be callables or (N, 2)/(N, 3) arrays"
        )
    xp = arr[:, 0]
    if arr.shape[1] == 2:
        fp = arr[:, 1]
        return np.clip(np.interp(xs, xp, fp), 0.0, 1.0)
    # Matplotlib 3-column (x, y0, y1) segment format
    y0 = arr[:, 1]
    y1 = arr[:, 2]
    out = np.empty_like(xs)
    for idx, x_val in enumerate(xs):
        if x_val <= xp[0]:
            out[idx] = y1[0]
        elif x_val >= xp[-1]:
            out[idx] = y0[-1]
        else:
            hi = int(np.searchsorted(xp, x_val, side="right"))
            lo = max(0, hi - 1)
            span = xp[hi] - xp[lo]
            frac = (x_val - xp[lo]) / span if span > 0 else 0.0
            out[idx] = y1[lo] + frac * (y0[hi] - y1[lo])
    return np.clip(out, 0.0, 1.0)


def _normalize_segmentdata(segmentdata: Mapping[str, Any]) -> dict[str, Any]:
    alias = {
        "r": "red",
        "red": "red",
        "g": "green",
        "green": "green",
        "b": "blue",
        "blue": "blue",
        "a": "alpha",
        "alpha": "alpha",
    }
    out: dict[str, Any] = {}
    for key, val in segmentdata.items():
        canon = alias.get(str(key).lower())
        if canon is None:
            raise ValueError(f"Invalid segmentdata key: {key!r}")
        out[canon] = val
    for req in ("red", "green", "blue"):
        if req not in out:
            raise ValueError(f"segmentdata missing required channel {req!r}")
    return out


class ContinuousColormap(Colormap):
    """Linearly segmented continuous colormap supporting segment dicts or color lists.

    Parameters
    ----------
    segmentdata : Mapping[str, Any] or Sequence[Any]
        Either a channel mapping with ``red``, ``green``, ``blue`` (and optional
        ``alpha``) segment tables/callables, a sequence of color specs, or a
        sequence of ``(position, color)`` pairs.
    name : str, default: "custom"
        Colormap name.
    N : int, default: 256
        Number of LUT quantization samples (must be ``>= 2``).
    gamma : float, default: 1.0
        Gamma exponent warping ``linspace(0, 1, N) ** gamma``.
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
        segmentdata: Mapping[str, Any] | Sequence[Any],
        name: str = "custom",
        N: int = 256,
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
        self.gamma = float(gamma)
        self.cyclic = bool(cyclic)
        self._cyclic = self.cyclic

        if isinstance(segmentdata, Mapping):
            norm_seg = _normalize_segmentdata(segmentdata)
            xs = np.linspace(0.0, 1.0, n_lut) ** self.gamma
            reds = _eval_segment_channel(norm_seg["red"], xs)
            greens = _eval_segment_channel(norm_seg["green"], xs)
            blues = _eval_segment_channel(norm_seg["blue"], xs)
            if "alpha" in norm_seg:
                alphas = _eval_segment_channel(norm_seg["alpha"], xs)
            else:
                alphas = np.ones(n_lut, dtype=np.float64)
            stops = [
                (float(r), float(g), float(b), float(a))
                for r, g, b, a in zip(reds, greens, blues, alphas)
            ]
        elif isinstance(segmentdata, Sequence) and not isinstance(
            segmentdata, (str, bytes)
        ):
            if len(segmentdata) == 0:
                raise ValueError("ContinuousColormap color list must not be empty")
            # Support either [c0, c1, ...] or [(pos0, c0), (pos1, c1), ...]
            if (
                isinstance(segmentdata[0], (tuple, list))
                and len(segmentdata[0]) == 2
                and isinstance(segmentdata[0][0], (int, float, np.number))
            ):
                pairs = sorted(
                    [(float(p), parse_color_rgba(c)) for p, c in segmentdata],
                    key=lambda item: item[0],
                )
                xp = np.array([p for p, _ in pairs], dtype=np.float64)
                rgba_arr = np.array([c for _, c in pairs], dtype=np.float64)
                xs = np.linspace(0.0, 1.0, n_lut) ** self.gamma
                stops = [
                    (
                        float(np.interp(x, xp, rgba_arr[:, 0])),
                        float(np.interp(x, xp, rgba_arr[:, 1])),
                        float(np.interp(x, xp, rgba_arr[:, 2])),
                        float(np.interp(x, xp, rgba_arr[:, 3])),
                    )
                    for x in xs
                ]
            else:
                raw_stops = [parse_color_rgba(c) for c in segmentdata]
                xs = np.linspace(0.0, 1.0, n_lut) ** self.gamma
                stops = [_interpolate_stops(raw_stops, float(x)) for x in xs]
        else:
            raise TypeError(
                "ContinuousColormap expects a segmentdata dict or sequence of colors"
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
        self.listmode = None
        self._under = None
        self._over = None
        self._bad = None
        self.name = f"{self.base_name}_r" if self.reverse else self.base_name

    @classmethod
    def from_list(
        cls,
        name: str | Sequence[Any],
        colors: Sequence[Any] | None = None,
        N: int = 256,
        gamma: float = 1.0,
        alpha: float | None = None,
        cyclic: bool = False,
    ) -> ContinuousColormap:
        """Build a ``ContinuousColormap`` from a sequence of colors or ``(position, color)`` pairs.

        Parameters
        ----------
        name : str or Sequence[Any]
            Colormap name, or the color sequence itself when ``colors`` is omitted.
        colors : Sequence[Any], optional
            Sequence of color specifications or ``(position, color)`` tuples.
        N : int, default: 256
            Number of LUT samples.
        gamma : float, default: 1.0
            Gamma exponent applied to the normalized ramp.
        alpha : float, optional
            Optional uniform opacity override in ``[0.0, 1.0]``.
        cyclic : bool, default: False
            Mark colormap as cyclic.

        Returns
        -------
        ContinuousColormap
            Interpolated continuous colormap.
        """
        if colors is None and not isinstance(name, str):
            colors = name
            name = "custom"
        elif colors is None:
            raise TypeError("from_list() missing required 'colors' sequence")
        return cls(colors, name=str(name), N=N, gamma=gamma, alpha=alpha, cyclic=cyclic)

    def reversed(self) -> ContinuousColormap:
        """Return a reversed copy of this ``ContinuousColormap``.

        Returns
        -------
        ContinuousColormap
            New ``ContinuousColormap`` with flipped sampling direction.
        """
        cm = object.__new__(ContinuousColormap)
        cm.N = self.N
        cm.gamma = self.gamma
        cm.cyclic = self.cyclic
        cm.base_name = self.base_name
        cm._stops = list(self._stops)
        cm._is_builtin = False
        cm.left = self.left
        cm.right = self.right
        cm.reverse = not self.reverse
        cm.discrete = self.discrete
        cm.shift = self.shift
        cm.cut_val = self.cut_val
        cm._alpha = self._alpha
        cm.listmode = self.listmode
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        cm.name = f"{cm.base_name}_r" if cm.reverse else cm.base_name
        return cm


class DiscreteColormap(Colormap):
    """Listed discrete colormap that maps normalized coordinates to discrete bins.

    Parameters
    ----------
    colors : Sequence[Any] or str
        Non-empty sequence of color specifications (or a single color string).
    name : str, default: "custom"
        Colormap name.
    N : int, optional
        Number of discrete entries (cycles or truncates ``colors``; defaults to
        ``len(colors)``).
    alpha : float, optional
        Optional uniform opacity override in ``[0.0, 1.0]``.
    left : float, default: 0.0
        Lower normalized slice bound in ``[0.0, 1.0)``.
    right : float, default: 1.0
        Upper normalized slice bound in ``(0.0, 1.0]``.
    reverse : bool, default: False
        If ``True``, reverse discrete bin order.
    """

    def __init__(
        self,
        colors: Sequence[Any] | str,
        name: str = "custom",
        N: int | None = None,
        alpha: float | None = None,
        left: float = 0.0,
        right: float = 1.0,
        reverse: bool = False,
    ) -> None:
        if isinstance(colors, str):
            raw_list: list[Any] = [colors]
        elif isinstance(colors, Sequence):
            raw_list = list(colors)
        else:
            raw_list = list(colors)
        if len(raw_list) == 0:
            raise ValueError("DiscreteColormap requires at least 1 color")

        count = int(N) if N is not None else len(raw_list)
        if count < 1:
            raise ValueError(f"N must be >= 1, got {N!r}")

        cycled = list(itertools.islice(itertools.cycle(raw_list), count))
        stops = [parse_color_rgba(c) for c in cycled]
        if alpha is not None:
            a_val = _clamp01(float(alpha))
            stops = [(r, g, b, a_val) for r, g, b, _ in stops]

        self.N = count
        self.base_name = str(name)
        self._stops = stops
        self._is_builtin = False
        self.left = float(left)
        self.right = float(right)
        if not (0.0 <= self.left < self.right <= 1.0):
            raise ValueError("left and right must satisfy 0.0 <= left < right <= 1.0")
        self.reverse = bool(reverse)
        self.discrete = count
        self.gamma = 1.0
        self.shift = 0.0
        self.cut_val = None
        self._alpha = alpha
        self.cyclic = False
        self._cyclic = False
        self.listmode = "discrete"
        self._under = None
        self._over = None
        self._bad = None
        self.name = f"{self.base_name}_r" if self.reverse else self.base_name
        self.monochrome = all(s == stops[0] for s in stops)

    def sample_rgba(self, t: float) -> tuple[float, float, float, float]:
        """Sample the discrete bin RGBA tuple at normalized position ``t``.

        Parameters
        ----------
        t : float
            Normalized coordinate in ``[0.0, 1.0]``.

        Returns
        -------
        tuple[float, float, float, float]
            Discrete bin ``(r, g, b, a)`` tuple in ``[0.0, 1.0]``.
        """
        u = 0.0 if not np.isfinite(t) else min(1.0, max(0.0, float(t)))
        if self.reverse:
            u = 1.0 - u
        u = self.left + (self.right - self.left) * u
        idx = min(len(self._stops) - 1, int(u * len(self._stops)))
        return self._stops[idx]

    def colors(self, n: int | None = None) -> list[str]:
        """Return hex colors for all discrete bins (or ``n`` resampled colors).

        Parameters
        ----------
        n : int, optional
            Optional sample count; returns the exact bin list when ``None``.

        Returns
        -------
        list[str]
            Hex color strings representing the discrete bins.
        """
        if n is None:
            seq = list(reversed(self._stops)) if self.reverse else list(self._stops)
            return [rgba_to_hex(c, include_alpha=(c[3] < 1.0)) for c in seq]
        return super().colors(n)

    def copy(self, name: str | None = None) -> DiscreteColormap:
        """Return an independent copy of this ``DiscreteColormap``.

        Parameters
        ----------
        name : str, optional
            Optional replacement name for the copy.

        Returns
        -------
        DiscreteColormap
            Copied discrete colormap.
        """
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in self._stops],
            name=name if name is not None else self.base_name,
            N=self.N,
            left=self.left,
            right=self.right,
            reverse=self.reverse,
        )

    def truncate(
        self,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> DiscreteColormap:
        """Return a sliced ``DiscreteColormap`` retaining bins within ``[left, right]``.

        Parameters
        ----------
        left : float, optional
            Lower normalized slice bound in ``[0.0, 1.0)`` (defaults to ``0.0``).
        right : float, optional
            Upper normalized slice bound in ``(0.0, 1.0]`` (defaults to ``1.0``).
        name : str, optional
            Optional replacement name.

        Returns
        -------
        DiscreteColormap
            Truncated discrete colormap.
        """
        l_val = 0.0 if left is None else max(0.0, float(left))
        r_val = 1.0 if right is None else min(1.0, float(right))
        if not (0.0 <= l_val < r_val <= 1.0):
            raise ValueError(
                f"truncate requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
            )
        seq = list(reversed(self._stops)) if self.reverse else list(self._stops)
        n = len(seq)
        lo_idx = min(n - 1, int(math.floor(l_val * n)))
        hi_idx = max(lo_idx + 1, int(math.ceil(r_val * n)))
        sliced = seq[lo_idx:hi_idx]
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in sliced],
            name=name if name is not None else self.base_name,
        )

    def cut(
        self,
        cut: float | None = 0.1,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> DiscreteColormap:
        """Drop a central ``cut`` fraction of bins from this ``DiscreteColormap``.

        Parameters
        ----------
        cut : float, optional
            Central fraction of bins to remove (defaults to ``0.1``).
        left : float, optional
            Optional lower slice bound applied prior to cutting.
        right : float, optional
            Optional upper slice bound applied prior to cutting.
        name : str, optional
            Optional replacement name.

        Returns
        -------
        DiscreteColormap
            New discrete colormap with central bins excised.
        """
        truncated = self.truncate(left=left, right=right, name=name)
        c_val = 0.1 if cut is None else float(cut)
        if c_val <= 0.0 or len(truncated._stops) <= 2:
            return truncated
        n = len(truncated._stops)
        drop = max(0, int(round(c_val * n)))
        mid = n // 2
        lo = max(1, mid - drop // 2)
        hi = min(n - 1, lo + drop)
        kept = truncated._stops[:lo] + truncated._stops[hi:]
        if not kept:
            kept = [truncated._stops[0], truncated._stops[-1]]
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in kept],
            name=name if name is not None else f"{self.base_name}_cut",
        )

    def shifted(
        self, shift: float = 180.0, name: str | None = None
    ) -> DiscreteColormap:
        """Return a cyclically rotated copy of this ``DiscreteColormap``.

        Parameters
        ----------
        shift : float, default: 180.0
            Rotation angle in degrees modulo ``360``.
        name : str, optional
            Optional replacement name.

        Returns
        -------
        DiscreteColormap
            Rotated discrete colormap.
        """
        s_deg = float(shift) % 360.0
        if s_deg == 0.0:
            return self.copy(name=name)
        seq = list(reversed(self._stops)) if self.reverse else list(self._stops)
        k = int(round((s_deg / 360.0) * len(seq))) % len(seq)
        rotated = seq[k:] + seq[:k]
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in rotated],
            name=name if name is not None else f"{self.base_name}_s",
        )

    def append(
        self,
        *others: Any,
        ratios: Sequence[float] | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Concatenate this discrete colormap with ``others``.

        Parameters
        ----------
        *others : DiscreteColormap, Colormap, str, or Sequence
            Additional colormaps appended sequentially.
        ratios : Sequence[float], optional
            Optional positive weighting ratios (falls back to continuous merge
            when specified or when mixing continuous colormaps).
        name : str, optional
            Optional name for the merged colormap.

        Returns
        -------
        Colormap
            ``DiscreteColormap`` when concatenating discrete colormaps without
            custom ratios, otherwise a continuous ``Colormap``.
        """
        if not others:
            return self.copy(name=name)
        if ratios is None and all(isinstance(o, DiscreteColormap) for o in others):
            cmaps = [self, *others]
            cols = [
                rgba_to_hex(c, include_alpha=True)
                for cm in cmaps
                for c in (reversed(cm._stops) if cm.reverse else cm._stops)
            ]
            merged_name = (
                str(name) if name is not None else "_" + "_".join(c.name for c in cmaps)
            )
            return DiscreteColormap(cols, name=merged_name)
        return super().append(*others, ratios=ratios, name=name)

    def to_discrete(
        self, n: int | Sequence[float] = 10, name: str | None = None
    ) -> DiscreteColormap:
        """Resample or resize this discrete colormap to ``n`` entries.

        Parameters
        ----------
        n : int or Sequence[float], default: 10
            Target discrete bin count or sequence of normalized sample positions.
        name : str, optional
            Optional name for the resulting ``DiscreteColormap``.

        Returns
        -------
        DiscreteColormap
            Resized discrete colormap.
        """
        if isinstance(n, Sequence) and not isinstance(n, (str, bytes)):
            return super().to_discrete(n, name=name)
        return DiscreteColormap(
            [
                rgba_to_hex(c, include_alpha=True)
                for c in (reversed(self._stops) if self.reverse else self._stops)
            ],
            name=name if name is not None else self.base_name,
            N=int(n),
        )

    def reversed(self) -> DiscreteColormap:
        """Return a reversed copy of this ``DiscreteColormap``.

        Returns
        -------
        DiscreteColormap
            Discrete colormap with reversed bin order.
        """
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in self._stops],
            name=self.base_name,
            N=self.N,
            left=self.left,
            right=self.right,
            reverse=not self.reverse,
        )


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
        name: str | Sequence[Any],
        colors: Sequence[Any] | None = None,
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
        color: Any,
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


_CYCLE_PROP_ALIASES: dict[str, str] = {
    "c": "color",
    "color": "color",
    "colors": "color",
    "ls": "linestyle",
    "linestyle": "linestyle",
    "linestyles": "linestyle",
    "lw": "linewidth",
    "linewidth": "linewidth",
    "linewidths": "linewidth",
    "m": "marker",
    "marker": "marker",
    "markers": "marker",
    "ms": "markersize",
    "markersize": "markersize",
    "markersizes": "markersize",
    "a": "alpha",
    "alpha": "alpha",
    "alphas": "alpha",
    "d": "dashes",
    "dashes": "dashes",
    "mew": "markeredgewidth",
    "markeredgewidth": "markeredgewidth",
    "markeredgewidths": "markeredgewidth",
    "mec": "markeredgecolor",
    "markeredgecolor": "markeredgecolor",
    "markeredgecolors": "markeredgecolor",
    "mfc": "markerfacecolor",
    "markerfacecolor": "markerfacecolor",
    "markerfacecolors": "markerfacecolor",
}


def _normalize_cycle_prop_list(prop_name: str, val: Any) -> list[Any]:
    if prop_name == "dashes":
        if (
            isinstance(val, (tuple, list))
            and len(val) > 0
            and all(isinstance(v, (int, float, np.number)) for v in val)
        ):
            return [tuple(float(v) for v in val)]
        if isinstance(val, (tuple, list)):
            return list(val)
        return [val]
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        return [val]
    return list(val)


class Cycle:
    """UltraPlot-style multi-property cycle helper supporting colors, linestyles, markers, and linewidths.

    Aligns all cycled artist properties to their least-common-multiple length so
    sequential plotting calls step cleanly through color, linestyle, marker, and
    width combinations.

    Parameters
    ----------
    *args : str, Cycle, Colormap, Cycler, or Sequence
        One or more palette/cycle/colormap names, ``Cycle``/``Colormap``
        instances, Matplotlib ``Cycler`` objects, or explicit color lists. An
        optional trailing integer sets ``samples``.
    samples : int or Sequence[float], optional
        Number of colors to sample (or normalized sample positions in ``[0, 1]``).
    N : int or Sequence[float], optional
        Alias for ``samples``.
    name : str, optional
        Explicit name assigned to the cycle.
    left : float or Sequence[float], default: 0.0
        Lower fractional slice bound when sampling from a colormap or cycle.
    right : float or Sequence[float], default: 1.0
        Upper fractional slice bound when sampling from a colormap or cycle.
    reverse : bool or Sequence[bool], default: False
        If ``True``, reverse color ordering.
    shift : float or Sequence[float], default: 0.0
        Cyclic phase rotation in degrees when sampling from a colormap.
    cut : float or Sequence[float | None], optional
        Central fraction excised when sampling from a diverging colormap.
    **kwargs : Any
        Additional cycled artist properties (for example ``ls``/``linestyle``,
        ``lw``/``linewidth``, ``m``/``marker``, ``ms``/``markersize``,
        ``alpha``, ``dashes``, ``mec``, ``mfc``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 5.0, 140)
    >>> cyc = plt.Cycle("viridis", samples=4, left=0.1, right=0.85, linestyle=["-", "--", "-.", ":"])
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> for idx, rate in enumerate((0.25, 0.5, 0.85, 1.3)):
    ...     p = cyc.props_at(idx)
    ...     ax.plot(t, np.exp(-rate * t), color=p["color"], linestyle=p["linestyle"], label=f"k = {rate}")
    >>> ax.legend(title="Decay rate")
    >>> ax.format(xlabel="Time ($t$, s)", ylabel="Fraction ($f$)", title="Multi-Property Cycle")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        *args: Any,
        samples: int | Sequence[float] | None = None,
        N: int | Sequence[float] | None = None,
        name: str | None = None,
        left: float | Sequence[float] = 0.0,
        right: float | Sequence[float] = 1.0,
        reverse: bool | Sequence[bool] = False,
        shift: float | Sequence[float] = 0.0,
        cut: float | Sequence[float | None] | None = None,
        **kwargs: Any,
    ) -> None:
        if samples is None and N is not None:
            samples = N
        raw_args = list(args)
        if (
            raw_args
            and samples is None
            and len(raw_args) >= 2
            and _is_scalar_num(raw_args[-1])
        ):
            samples = int(raw_args.pop())

        if isinstance(samples, (int, np.integer)) and int(samples) < 1:
            raise ValueError(f"samples must be >= 1, got {samples!r}")

        extra_props: dict[str, list[Any]] = {}
        kw_colors: list[str] | None = None
        for k, v in kwargs.items():
            canon = _CYCLE_PROP_ALIASES.get(k.lower(), k)
            vals = _normalize_cycle_prop_list(canon, v)
            if len(vals) == 0:
                raise ValueError(f"Cycle property {k!r} must not be empty")
            if canon == "color":
                kw_colors = [
                    rgba_to_hex(parse_color_rgba(c), include_alpha=True) for c in vals
                ]
            else:
                extra_props[canon] = vals

        base_colors: list[str] = []
        merged_props: dict[str, list[Any]] = {}
        derived_name: str | None = None
        sampled_directly = False

        n_args = len(raw_args)

        def _expand_cycle_opt(opt: Any, default: Any) -> list[Any]:
            if n_args == 0:
                return []
            if isinstance(opt, Sequence) and not isinstance(opt, (str, bytes)):
                if len(opt) == n_args:
                    return list(opt)
                raise ValueError(f"Got {n_args} cycle arguments but {len(opt)} values")
            return [default if opt is None else opt] * n_args

        is_seq_samples = isinstance(samples, Sequence) and not isinstance(
            samples, (str, bytes)
        )
        if n_args > 1 and is_seq_samples:
            if len(samples) != n_args:  # type: ignore[arg-type]
                raise ValueError(
                    f"Got {n_args} cycle arguments but {len(samples)} samples"
                )  # type: ignore[arg-type]
            per_samples: list[int | None] = [
                int(s) if s is not None else None for s in samples
            ]  # type: ignore[union-attr]
            global_samples: int | Sequence[float] | None = None
        else:
            per_samples = [None] * n_args
            global_samples = samples

        lefts = _expand_cycle_opt(left, 0.0)
        rights = _expand_cycle_opt(right, 1.0)
        revs = _expand_cycle_opt(reverse, False)
        shifts = _expand_cycle_opt(shift, 0.0)
        cuts = _expand_cycle_opt(cut, None)

        if not raw_args:
            if kw_colors is not None:
                base_colors = list(kw_colors)
                derived_name = "custom"
            else:
                base_colors = ["#000000"]
                derived_name = "black"
        else:
            for item, l_i, r_i, rv_i, sh_i, ct_i, samp_i in zip(
                raw_args, lefts, rights, revs, shifts, cuts, per_samples
            ):
                l_val = float(l_i)
                r_val = float(r_i)
                rv_val = bool(rv_i)
                sh_val = float(sh_i)
                ct_val = float(ct_i) if ct_i is not None else None

                if isinstance(item, Cycle):
                    derived_name = derived_name or item.name
                    item_colors = list(item.colors)
                    if rv_val:
                        item_colors = list(reversed(item_colors))
                    if samp_i is not None:
                        sn = int(samp_i)
                        if sn <= len(item_colors):
                            item_colors = item_colors[:sn]
                        else:
                            stops = [parse_color_rgba(c) for c in item_colors]
                            item_colors = [
                                rgba_to_hex(
                                    _interpolate_stops(stops, i / float(max(1, sn - 1)))
                                )
                                for i in range(sn)
                            ]
                        sampled_directly = True
                    base_colors.extend(item_colors)
                    for pk, pv in item._props.items():
                        if pk != "color":
                            merged_props.setdefault(pk, []).extend(pv)
                elif hasattr(item, "by_key") and callable(item.by_key):
                    derived_name = derived_name or "custom"
                    cyc_colors = _extract_cycler_colors(item)
                    if cyc_colors:
                        item_colors = list(cyc_colors)
                        if rv_val:
                            item_colors = list(reversed(item_colors))
                        base_colors.extend(item_colors)
                    try:
                        bk = item.by_key()
                        if isinstance(bk, Mapping):
                            for pk, pv in bk.items():
                                if pk != "color" and isinstance(pv, Sequence):
                                    merged_props.setdefault(pk, []).extend(list(pv))
                    except Exception:
                        pass
                elif isinstance(item, Colormap):
                    cm = Colormap(
                        item,
                        left=l_val,
                        right=r_val,
                        reverse=rv_val,
                        shift=sh_val,
                        cut=ct_val,
                    )
                    derived_name = derived_name or cm.name
                    if samp_i is not None:
                        item_colors = cm.colors(int(samp_i))
                        sampled_directly = True
                    elif isinstance(global_samples, Sequence) and not isinstance(
                        global_samples, (str, bytes)
                    ):
                        item_colors = [cm.sample(float(t)) for t in global_samples]
                        sampled_directly = True
                    elif len(raw_args) == 1:
                        n = (
                            int(global_samples)
                            if global_samples is not None
                            else (cm.discrete or 6)
                        )
                        item_colors = cm.colors(n)
                        sampled_directly = True
                    else:
                        n = 16 if global_samples is not None else (cm.discrete or 6)
                        item_colors = cm.colors(n)
                    base_colors.extend(item_colors)
                elif isinstance(item, str):
                    raw_name = item.strip()
                    custom_cyc = _lookup_custom_cycle(raw_name)
                    if custom_cyc is not None:
                        derived_name = derived_name or custom_cyc.name
                        item_colors = list(custom_cyc.colors)
                        if rv_val:
                            item_colors = list(reversed(item_colors))
                        if samp_i is not None:
                            sn = int(samp_i)
                            item_colors = (
                                item_colors[:sn]
                                if sn <= len(item_colors)
                                else [
                                    rgba_to_hex(
                                        _interpolate_stops(
                                            [parse_color_rgba(c) for c in item_colors],
                                            i / float(max(1, sn - 1)),
                                        )
                                    )
                                    for i in range(sn)
                                ]
                            )
                            sampled_directly = True
                        base_colors.extend(item_colors)
                        for pk, pv in custom_cyc._props.items():
                            if pk != "color":
                                merged_props.setdefault(pk, []).extend(pv)
                    elif (resolved_cyc := _resolve_cycle_colors(raw_name)) is not None:
                        canon, hexes = resolved_cyc
                        derived_name = derived_name or canon
                        item_colors = list(hexes)
                        if l_val != 0.0 or r_val != 1.0:
                            lo = int(math.floor(l_val * len(item_colors)))
                            hi = max(lo + 1, int(math.ceil(r_val * len(item_colors))))
                            item_colors = item_colors[lo:hi]
                        if rv_val:
                            item_colors = list(reversed(item_colors))
                        if samp_i is not None:
                            sn = int(samp_i)
                            item_colors = (
                                item_colors[:sn]
                                if sn <= len(item_colors)
                                else [
                                    rgba_to_hex(
                                        _interpolate_stops(
                                            [parse_color_rgba(c) for c in item_colors],
                                            i / float(max(1, sn - 1)),
                                        )
                                    )
                                    for i in range(sn)
                                ]
                            )
                            sampled_directly = True
                        base_colors.extend(item_colors)
                    else:
                        cm = Colormap(
                            item,
                            left=l_val,
                            right=r_val,
                            reverse=rv_val,
                            shift=sh_val,
                            cut=ct_val,
                        )
                        derived_name = derived_name or cm.name
                        if samp_i is not None:
                            item_colors = cm.colors(int(samp_i))
                            sampled_directly = True
                        elif isinstance(global_samples, Sequence) and not isinstance(
                            global_samples, (str, bytes)
                        ):
                            item_colors = [cm.sample(float(t)) for t in global_samples]
                            sampled_directly = True
                        elif len(raw_args) == 1:
                            n = (
                                int(global_samples)
                                if global_samples is not None
                                else (cm.discrete or 6)
                            )
                            item_colors = cm.colors(n)
                            sampled_directly = True
                        else:
                            n = 16 if global_samples is not None else (cm.discrete or 6)
                            item_colors = cm.colors(n)
                        base_colors.extend(item_colors)
                elif isinstance(item, Sequence):
                    if len(item) == 0:
                        raise ValueError("Cycle colors sequence must not be empty")
                    derived_name = derived_name or "custom"
                    item_colors = [rgba_to_hex(parse_color_rgba(c)) for c in item]
                    if rv_val:
                        item_colors = list(reversed(item_colors))
                    if samp_i is not None:
                        sn = int(samp_i)
                        item_colors = (
                            item_colors[:sn]
                            if sn <= len(item_colors)
                            else [
                                rgba_to_hex(
                                    _interpolate_stops(
                                        [parse_color_rgba(c) for c in item_colors],
                                        i / float(max(1, sn - 1)),
                                    )
                                )
                                for i in range(sn)
                            ]
                        )
                        sampled_directly = True
                    base_colors.extend(item_colors)
                else:
                    raise TypeError(
                        f"Cycle expects a name, Colormap, Cycle, or sequence of colors, got {type(item).__name__}"
                    )

            if kw_colors is not None:
                base_colors.extend(kw_colors)

        for pk, pv in extra_props.items():
            merged_props[pk] = pv

        if (
            global_samples is not None
            and not sampled_directly
            and not isinstance(global_samples, Sequence)
        ):
            n = int(global_samples)
            if len(raw_args) <= 1:
                if n <= len(base_colors):
                    base_colors = base_colors[:n]
                else:
                    stops = [parse_color_rgba(c) for c in base_colors]
                    base_colors = [
                        rgba_to_hex(_interpolate_stops(stops, i / float(max(1, n - 1))))
                        for i in range(n)
                    ]
            else:
                stops = [parse_color_rgba(c) for c in base_colors]
                base_colors = (
                    [rgba_to_hex(stops[len(stops) // 2])]
                    if n == 1
                    else [
                        rgba_to_hex(_interpolate_stops(stops, i / float(n - 1)))
                        for i in range(n)
                    ]
                )

        # Align all property lists to their least common multiple length.
        all_lists: dict[str, list[Any]] = {"color": list(base_colors)}
        all_lists.update(merged_props)
        lengths = [len(v) for v in all_lists.values() if len(v) > 0]
        cycle_len = math.lcm(*lengths) if lengths else 1
        aligned: dict[str, list[Any]] = {}
        for pk, pv in all_lists.items():
            aligned[pk] = [pv[i % len(pv)] for i in range(cycle_len)]

        self.name = str(name) if name is not None else (derived_name or "custom")
        self.colors = aligned["color"]
        self._props: dict[str, list[Any]] = aligned
        self._next_idx = 0

    def by_key(self) -> dict[str, list[Any]]:
        """Return a dict mapping each cycled property name to its full aligned value list.

        Returns
        -------
        dict[str, list[Any]]
            Mapping from canonical property name (``"color"``, ``"linestyle"``,
            etc.) to its full LCM-aligned value list.
        """
        return {k: list(v) for k, v in self._props.items()}

    def props_at(self, index: int) -> dict[str, Any]:
        """Return the property dictionary at ``index`` wrapping cyclically.

        Parameters
        ----------
        index : int
            Zero-based cycle position (wrapped modulo ``len(self)``).

        Returns
        -------
        dict[str, Any]
            Dictionary of property values for the requested cycle slot.
        """
        idx = int(index) % len(self.colors)
        return {k: v[idx] for k, v in self._props.items()}

    def get_next(self) -> dict[str, Any]:
        """Advance the internal cycle cursor and return the next property dictionary.

        Returns
        -------
        dict[str, Any]
            Property dictionary at the current cursor slot before advancing.
        """
        props = self.props_at(self._next_idx)
        self._next_idx = (self._next_idx + 1) % len(self.colors)
        return props

    def color_at(self, index: int) -> str:
        """Return the hex color at ``index`` wrapping cyclically.

        Parameters
        ----------
        index : int
            Zero-based cycle index (wrapped modulo ``len(self)``).

        Returns
        -------
        str
            Hexadecimal color string at ``index``.
        """
        return self.colors[int(index) % len(self.colors)]

    def to_list(self) -> list[str]:
        """Return a list copy of hex colors in this cycle.

        Returns
        -------
        list[str]
            List of hexadecimal color strings.
        """
        return list(self.colors)

    def to_plotato_cycle(self) -> list[str]:
        """Return hex colors suitable for ``FigureHandle.format_axes(..., cycle=...)``.

        Returns
        -------
        list[str]
            List of hexadecimal color strings for the native Rust engine.
        """
        return list(self.colors)

    def __len__(self) -> int:
        return len(self.colors)

    def __iter__(self) -> Iterator[str]:
        return iter(self.colors)

    def __getitem__(self, index: int | slice) -> str | list[str]:
        if isinstance(index, slice):
            return self.colors[index]
        return self.color_at(index)

    def __repr__(self) -> str:
        if len(self._props) <= 1:
            return f"Cycle({self.name!r}, colors={self.colors!r})"
        return f"Cycle({self.name!r}, props={self._props!r})"


def _extract_cycler_colors(cycle: Any) -> list[str] | None:
    """Extract normalized hex color strings from a Matplotlib ``cycler.Cycler`` object."""
    if not (hasattr(cycle, "by_key") and callable(cycle.by_key)):
        return None
    try:
        bk = cycle.by_key()
        if isinstance(bk, Mapping):
            raw_cols = bk.get("color") or bk.get("c")
            if raw_cols is not None:
                return [to_hex(c) for c in raw_cols]
    except Exception:
        pass
    try:
        cols: list[str] = []
        for entry in cycle:
            if isinstance(entry, Mapping):
                c = entry.get("color", entry.get("c"))
                if c is not None:
                    cols.append(to_hex(c))
        if cols:
            return cols
    except Exception:
        pass
    return None


def resolve_cycle_spec(cycle: Any) -> Any:
    """Convert a ``Cycle``, ``Colormap``, or Matplotlib ``Cycler`` into a spec acceptable by Rust ``parse_cycle``.

    Parameters
    ----------
    cycle : Cycle, Colormap, Cycler, str, or Sequence
        Cycle object, colormap, registered cycle name, or color sequence.

    Returns
    -------
    Any
        List of hex colors or canonical cycle name ready for the Rust engine.
    """
    if isinstance(cycle, Cycle):
        return cycle.to_plotato_cycle()
    if isinstance(cycle, Colormap):
        return cycle.colors(cycle.discrete or 6)
    cyc_cols = _extract_cycler_colors(cycle)
    if cyc_cols is not None:
        return cyc_cols
    if isinstance(cycle, str):
        custom = _lookup_custom_cycle(cycle.strip())
        if custom is not None:
            return custom.to_plotato_cycle()
    return cycle


def get_colors(
    cmap_or_cycle: str | Colormap | Cycle | Sequence[Any],
    samples: int | None = None,
    left: float = 0.0,
    right: float = 1.0,
) -> list[str]:
    """Return a list of hex color strings sampled from a colormap, cycle, or color list.

    Parameters
    ----------
    cmap_or_cycle : str, Colormap, Cycle, or Sequence[Any]
        Colormap name, cycle name, ``Colormap``/``Cycle`` object, or color sequence.
    samples : int, optional
        Number of colors to sample (defaults to the cycle length or ``6`` for
        continuous colormaps).
    left : float, default: 0.0
        Lower fractional truncation bound in ``[0.0, 1.0)``.
    right : float, default: 1.0
        Upper fractional truncation bound in ``(0.0, 1.0]``.

    Returns
    -------
    list[str]
        Sampled hexadecimal color strings.

    Raises
    ------
    ValueError
        If ``left`` and ``right`` do not satisfy ``0.0 <= left < right <= 1.0``.
    """
    left_f = float(left)
    right_f = float(right)
    if not (0.0 <= left_f < right_f <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= left < right <= 1.0, got left={left}, right={right}"
        )

    if isinstance(cmap_or_cycle, Colormap):
        cm = Colormap(cmap_or_cycle, left=left_f, right=right_f)
        n = int(samples) if samples is not None else (cm.discrete or 6)
        return cm.colors(n)

    if isinstance(cmap_or_cycle, Cycle):
        return Cycle(cmap_or_cycle, samples=samples).to_list()

    if isinstance(cmap_or_cycle, str):
        raw = cmap_or_cycle.strip()
        key = raw.lower()
        if (
            (
                _lookup_custom_cycle(raw) is not None
                or _resolve_cycle_colors(raw) is not None
            )
            and left_f == 0.0
            and right_f == 1.0
        ):
            return Cycle(raw, samples=samples).to_list()
        if (
            _lookup_custom_cmap(raw) is not None
            or _lookup_builtin_stops(_split_cmap_suffix(raw)[0]) is not None
        ):
            cm = Colormap(raw, left=left_f, right=right_f)
            n = int(samples) if samples is not None else (cm.discrete or 6)
            return cm.colors(n)
        return Cycle(raw, samples=samples).to_list()

    return Cycle(cmap_or_cycle, samples=samples).to_list()


def register_cmaps(cmaps_dict_or_list: Mapping[str, Any] | Sequence[Colormap]) -> None:
    """Register custom colormaps in the global ``_CUSTOM_CMAPS`` registry.

    Parameters
    ----------
    cmaps_dict_or_list : Mapping[str, Any] or Sequence[Colormap]
        Mapping of ``{name: Colormap_or_spec}`` or sequence of named
        ``Colormap`` instances to register globally.

    Raises
    ------
    TypeError
        If ``cmaps_dict_or_list`` is neither a mapping nor a sequence of
        ``Colormap`` instances.
    """
    if isinstance(cmaps_dict_or_list, Mapping):
        items = cmaps_dict_or_list.items()
    elif isinstance(cmaps_dict_or_list, Sequence) and not isinstance(
        cmaps_dict_or_list, (str, bytes)
    ):
        items = [
            (cm.base_name if hasattr(cm, "base_name") else cm.name, cm)
            for cm in cmaps_dict_or_list
        ]
    else:
        raise TypeError(
            "register_cmaps expects a dict or sequence of Colormap instances"
        )

    for name, spec in items:
        cm = spec if isinstance(spec, Colormap) else Colormap(spec)
        cm.base_name = str(name)
        cm.name = f"{cm.base_name}_r" if cm.reverse else cm.base_name
        _CUSTOM_CMAPS[str(name)] = cm


def register_cycles(cycles_dict_or_list: Mapping[str, Any] | Sequence[Cycle]) -> None:
    """Register custom color cycles in the global ``_CUSTOM_CYCLES`` registry.

    Parameters
    ----------
    cycles_dict_or_list : Mapping[str, Any] or Sequence[Cycle]
        Mapping of ``{name: Cycle_or_spec}`` or sequence of named ``Cycle``
        instances to register globally.

    Raises
    ------
    TypeError
        If ``cycles_dict_or_list`` is neither a mapping nor a sequence of
        ``Cycle`` instances.
    """
    if isinstance(cycles_dict_or_list, Mapping):
        items = cycles_dict_or_list.items()
    elif isinstance(cycles_dict_or_list, Sequence) and not isinstance(
        cycles_dict_or_list, (str, bytes)
    ):
        items = [(cyc.name, cyc) for cyc in cycles_dict_or_list]
    else:
        raise TypeError("register_cycles expects a dict or sequence of Cycle instances")

    for name, spec in items:
        cyc = spec if isinstance(spec, Cycle) else Cycle(spec)
        cyc.name = str(name)
        _CUSTOM_CYCLES[str(name)] = cyc


def register_colors(colors_dict: Mapping[str, Any]) -> None:
    """Register custom named colors in the global ``_CUSTOM_COLORS`` registry.

    Parameters
    ----------
    colors_dict : Mapping[str, Any]
        Mapping from lowercase color name to any color specification accepted
        by ``to_rgba``.

    Raises
    ------
    TypeError
        If ``colors_dict`` is not a ``Mapping``.
    """
    if not isinstance(colors_dict, Mapping):
        raise TypeError("register_colors expects a dict mapping names to color specs")
    for name, spec in colors_dict.items():
        rgba = to_rgba(spec)
        hex_col = rgba_to_hex(rgba, include_alpha=(rgba[3] < 1.0))
        _CUSTOM_COLORS[str(name).strip().lower()] = hex_col


def _extract_font_name(font_path: Path) -> str:
    """Extract family name from a `.ttf`/`.otf` file, falling back to filename stem."""
    try:
        if font_path.stat().st_size > 0:
            from PIL import ImageFont

            family, _style = ImageFont.truetype(str(font_path)).getname()
            if family and family.strip():
                return family.strip()
    except Exception:
        pass
    return font_path.stem


def register_fonts(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
) -> list[str]:
    """Discover ``.ttf``/``.otf`` font files in ``path`` (or ``~/.ultraplot/fonts/``) and register them.

    Parameters
    ----------
    path : str, os.PathLike[str], Sequence[str | os.PathLike[str]], or None, optional
        File path, directory path, or sequence of paths to scan recursively for
        TrueType/OpenType fonts. Defaults to ``~/.ultraplot/fonts`` when ``None``.

    Returns
    -------
    list[str]
        Ordered list of discovered font family names added to ``_CUSTOM_FONTS``.
    """
    if path is None:
        roots = [Path.home() / ".ultraplot" / "fonts"]
    elif isinstance(path, (str, os.PathLike)):
        roots = [Path(os.path.expanduser(os.fspath(path)))]
    else:
        roots = [Path(os.path.expanduser(os.fspath(p))) for p in path]

    discovered_files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            if root.suffix.lower() in (".ttf", ".otf"):
                discovered_files.append(root)
        elif root.is_dir():
            for fpath in sorted(root.rglob("*")):
                if fpath.is_file() and fpath.suffix.lower() in (".ttf", ".otf"):
                    discovered_files.append(fpath)

    discovered_names: list[str] = []
    seen_names: set[str] = set()
    for fpath in discovered_files:
        name = _extract_font_name(fpath)
        _CUSTOM_FONTS[name] = str(fpath)
        _CUSTOM_FONTS.setdefault(name.lower(), str(fpath))
        if name not in seen_names:
            seen_names.add(name)
            discovered_names.append(name)

    return discovered_names


__all__ = [
    "Colormap",
    "ContinuousColormap",
    "DiscreteColormap",
    "PerceptualColormap",
    "Cycle",
    "to_rgb",
    "to_rgba",
    "to_hex",
    "to_xyz",
    "to_xyza",
    "scale_luminance",
    "scale_saturation",
    "set_alpha",
    "set_hue",
    "set_luminance",
    "set_saturation",
    "shift_hue",
    "get_colors",
    "register_cmaps",
    "register_cycles",
    "register_colors",
    "register_fonts",
    "parse_color_rgba",
    "rgba_to_hex",
    "relative_luminance",
    "contrasting_text_color",
    "resolve_cmap_name",
    "resolve_cycle_spec",
    "_CUSTOM_CMAPS",
    "_CUSTOM_CYCLES",
    "_CUSTOM_COLORS",
    "_CUSTOM_FONTS",
    "_BUILTIN_COLORMAPS",
    "_BUILTIN_CYCLES",
    "_NAMED_COLORS",
]
