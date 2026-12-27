"""Diagnostic gallery demo plots for Plotato colormaps, cycles, colors, and fonts."""

from __future__ import annotations

import base64
import io
import math
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import _plotato as _native
from . import hsluv as _hsluv
from ._plotato import available_colormaps, available_cycles
from .axes import Axes
from .colors import (
    _BUILTIN_COLORMAPS,
    _CUSTOM_CMAPS,
    _CUSTOM_COLORS,
    _CUSTOM_CYCLES,
    _CUSTOM_FONTS,
    _NAMED_COLORS,
    Colormap,
    Cycle,
    contrasting_text_color,
    to_hex,
    to_rgb,
    to_xyz,
)
from .figure import AxesGrid, Figure, subplots

# ---------------------------------------------------------------------------
# Curated category tables & pure-Python color / cycle metadata
# ---------------------------------------------------------------------------

_CMAP_CATEGORIES: dict[str, tuple[str, ...]] = {
    "Perceptual / UltraPlot": (
        "Fire",
        "Ice",
        "Dusk",
        "Glacial",
        "Stellar",
        "Marine",
        "Boreal",
        "Sunrise",
        "Sunset",
        "Div",
        "NegPos",
        "PosNeg",
        "DryWet",
        "WetDry",
        "Mono",
        "MonoCycle",
        "Rocket",
        "Flare",
        "Mako",
        "Crest",
        "IceFire",
        "Vlag",
    ),
    "Sequential": (
        "blues1",
        "blues2",
        "blues3",
        "blues4",
        "blues5",
        "blues6",
        "blues7",
        "blues8",
        "blues9",
        "greens1",
        "greens2",
        "greens3",
        "greens4",
        "greens5",
        "greens6",
        "greens7",
        "greens8",
        "yellows1",
        "yellows2",
        "yellows3",
        "yellows4",
        "oranges1",
        "oranges2",
        "oranges3",
        "oranges4",
        "browns1",
        "browns2",
        "browns3",
        "browns4",
        "browns5",
        "browns6",
        "browns7",
        "browns8",
        "browns9",
        "reds1",
        "reds2",
        "reds3",
        "reds4",
        "reds5",
        "purples1",
        "purples2",
        "purples3",
        "cubehelix",
        "turbo",
        "vivid",
    ),
    "Diverging": (
        "BuRd",
        "RdBu",
        "CoolWarm",
        "WarmCool",
        "ColdHot",
        "HotCold",
        "BR",
        "RB",
        "bwr",
        "seismic",
    ),
    "Cyclic": (
        "twilight",
        "phase",
        "romao",
        "broco",
        "corko",
        "viko",
        "bamo",
    ),
    "Crameri Scientific": (
        "acton",
        "bam",
        "bamako",
        "batlow",
        "batlowk",
        "batloww",
        "berlin",
        "bilbao",
        "broc",
        "buda",
        "bukavu",
        "cork",
        "davos",
        "devon",
        "fes",
        "hawaii",
        "imola",
        "lajolla",
        "lapaz",
        "lisbon",
        "managua",
        "nuuk",
        "oleron",
        "oslo",
        "roma",
        "tofino",
        "tokyo",
        "turku",
        "vanimo",
        "vik",
    ),
    "cmOcean": (
        "algae",
        "amp",
        "balance",
        "curl",
        "deep",
        "delta",
        "dense",
        "haline",
        "matter",
        "oxy",
        "solar",
        "speed",
        "tempo",
        "thermal",
        "turbid",
    ),
    "ColorBrewer": (
        "Blues",
        "BuGn",
        "BuPu",
        "GnBu",
        "Greens",
        "Greys",
        "Oranges",
        "OrRd",
        "PuBu",
        "PuBuGn",
        "PuRd",
        "Purples",
        "RdPu",
        "Reds",
        "YlGn",
        "YlGnBu",
        "YlOrBr",
        "YlOrRd",
        "BrBG",
        "GBBr",
        "PiYG",
        "GYPi",
        "PRGn",
        "GnRP",
        "PuOr",
        "OrPu",
        "RdGy",
        "GyRd",
        "RdYlBu",
        "BuYlRd",
        "RdYlGn",
        "GnYlRd",
        "Spectral",
    ),
    "Matplotlib": (
        "Viridis",
        "Plasma",
        "Inferno",
        "Magma",
        "Cividis",
        "afmhot",
        "autumn",
        "binary",
        "bone",
        "brg",
        "cmrmap",
        "cool",
        "copper",
        "flag",
        "gist_earth",
        "gist_gray",
        "gist_grey",
        "gist_heat",
        "gist_ncar",
        "gist_rainbow",
        "gist_stern",
        "gist_yarg",
        "gist_yerg",
        "gnuplot",
        "gnuplot2",
        "gray",
        "grays",
        "grey",
        "hot",
        "hsv",
        "jet",
        "nipy_spectral",
        "ocean",
        "pink",
        "prism",
        "rainbow",
        "spring",
        "summer",
        "terrain",
        "winter",
        "wistia",
    ),
}

_CMAP_ALIAS_DUPLICATES = frozenset({"grays", "grey", "gist_grey", "gist_yerg"})

_CATEGORY_ALIASES: dict[str, str] = {
    "perceptual": "perceptual / ultraplot",
    "ultraplot": "perceptual / ultraplot",
    "crameri": "crameri scientific",
    "scientific": "crameri scientific",
    "cmocean": "cmocean",
    "brewer": "colorbrewer",
    "colorbrewer": "colorbrewer",
    "colorbrewer2.0": "colorbrewer",
    "mpl": "matplotlib",
    "matplotlib": "matplotlib",
    "seq": "sequential",
    "sequential": "sequential",
    "div": "diverging",
    "diverging": "diverging",
    "cyc": "cyclic",
    "cyclic": "cyclic",
}

_CYCLE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "UltraPlot & Scientific": (
        "nature_minimal",
        "okabe_ito",
        "colorblind",
        "colorblind10",
        "FlatUI",
        "Qual1",
        "Qual2",
    ),
    "Matplotlib Defaults & Styles": (
        "default",
        "classic",
        "tableau",
        "ggplot",
        "538",
        "seaborn",
        "bmh",
    ),
    "ColorBrewer2.0 Qualitative": (
        "Accent",
        "Dark2",
        "Paired",
        "Pastel1",
        "Pastel2",
        "Set1",
        "Set2",
        "Set3",
        "tab10",
        "tab20",
        "tab20b",
        "tab20c",
    ),
}

_RUST_ONLY_CYCLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "classic": (
        "classic",
        ("#0000ff", "#008000", "#ff0000", "#00bfbf", "#bf00bf", "#bfbf00", "#000000"),
    ),
    "flatui": (
        "FlatUI",
        ("#3498db", "#e74c3c", "#95a5a6", "#34495e", "#2ecc71", "#9b59b6"),
    ),
    "qual1": (
        "Qual1",
        ("#5bbe94", "#91be64", "#e5cf6c", "#e87b70", "#cc6686", "#5884b3"),
    ),
    "qual2": (
        "Qual2",
        (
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
        ),
    ),
    "seaborn": (
        "seaborn",
        ("#4c72b0", "#55a868", "#c44e52", "#8172b2", "#ccb974", "#64b5cd"),
    ),
    "tableau": (
        "tableau",
        (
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
        ),
    ),
}

_BASE_COLORS: dict[str, str] = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#d62728",
    "green": "#2ca02c",
    "blue": "#1f77b4",
    "cyan": "#17becf",
    "magenta": "#e377c2",
    "yellow": "#bcbd22",
}

_OPEN_COLORS: dict[str, str] = {
    "gray0": "#f8f9fa",
    "gray1": "#f1f3f5",
    "gray2": "#e9ecef",
    "gray3": "#dee2e6",
    "gray4": "#ced4da",
    "gray5": "#adb5bd",
    "gray6": "#868e96",
    "gray7": "#495057",
    "gray8": "#343a40",
    "gray9": "#212529",
    "red0": "#fff5f5",
    "red1": "#ffe3e3",
    "red2": "#ffc9c9",
    "red3": "#ffa8a8",
    "red4": "#ff8787",
    "red5": "#ff6b6b",
    "red6": "#fa5252",
    "red7": "#f03e3e",
    "red8": "#e03131",
    "red9": "#c92a2a",
    "pink0": "#fff0f6",
    "pink1": "#ffdeeb",
    "pink2": "#fcc2d7",
    "pink3": "#faa2c1",
    "pink4": "#f783ac",
    "pink5": "#f06595",
    "pink6": "#e64980",
    "pink7": "#d6336c",
    "pink8": "#c2255c",
    "pink9": "#a61e4d",
    "grape0": "#f8f0fc",
    "grape1": "#f3d9fa",
    "grape2": "#eebefa",
    "grape3": "#e599f7",
    "grape4": "#da77f2",
    "grape5": "#cc5de8",
    "grape6": "#be4bdb",
    "grape7": "#ae3ec9",
    "grape8": "#9c36b5",
    "grape9": "#862e9c",
    "violet0": "#f3f0ff",
    "violet1": "#e5dbff",
    "violet2": "#d0bfff",
    "violet3": "#b197fc",
    "violet4": "#9775fa",
    "violet5": "#845ef7",
    "violet6": "#7950f2",
    "violet7": "#7048e8",
    "violet8": "#6741d9",
    "violet9": "#5f3dc4",
    "indigo0": "#edf2ff",
    "indigo1": "#dbe4ff",
    "indigo2": "#bac8ff",
    "indigo3": "#91a7ff",
    "indigo4": "#748ffc",
    "indigo5": "#5c7cfa",
    "indigo6": "#4c6ef5",
    "indigo7": "#4263eb",
    "indigo8": "#3b5bdb",
    "indigo9": "#364fc7",
    "blue0": "#e7f5ff",
    "blue1": "#d0ebff",
    "blue2": "#a5d8ff",
    "blue3": "#74c0fc",
    "blue4": "#4dabf7",
    "blue5": "#339af0",
    "blue6": "#228be6",
    "blue7": "#1c7ed6",
    "blue8": "#1971c2",
    "blue9": "#1864ab",
    "cyan0": "#e3fafc",
    "cyan1": "#c5f6fa",
    "cyan2": "#99e9f2",
    "cyan3": "#66d9e8",
    "cyan4": "#3bc9db",
    "cyan5": "#22b8cf",
    "cyan6": "#15aabf",
    "cyan7": "#1098ad",
    "cyan8": "#0c8599",
    "cyan9": "#0b7285",
    "teal0": "#e6fcf5",
    "teal1": "#c3fae8",
    "teal2": "#96f2d7",
    "teal3": "#63e6be",
    "teal4": "#38d9a9",
    "teal5": "#20c997",
    "teal6": "#12b886",
    "teal7": "#0ca678",
    "teal8": "#099268",
    "teal9": "#087f5b",
    "green0": "#ebfbee",
    "green1": "#d3f9d8",
    "green2": "#b2f2bb",
    "green3": "#8ce99a",
    "green4": "#69db7c",
    "green5": "#51cf66",
    "green6": "#40c057",
    "green7": "#37b24d",
    "green8": "#2f9e44",
    "green9": "#2b8a3e",
    "lime0": "#f4fce3",
    "lime1": "#e9fac8",
    "lime2": "#d8f5a2",
    "lime3": "#c0eb75",
    "lime4": "#a9e34b",
    "lime5": "#94d82d",
    "lime6": "#82c91e",
    "lime7": "#74b816",
    "lime8": "#66a80f",
    "lime9": "#5c940d",
    "yellow0": "#fff9db",
    "yellow1": "#fff3bf",
    "yellow2": "#ffec99",
    "yellow3": "#ffe066",
    "yellow4": "#ffd43b",
    "yellow5": "#fcc419",
    "yellow6": "#fab005",
    "yellow7": "#f59f00",
    "yellow8": "#f08c00",
    "yellow9": "#e67700",
    "orange0": "#fff4e6",
    "orange1": "#ffe8cc",
    "orange2": "#ffd8a8",
    "orange3": "#ffc078",
    "orange4": "#ffa94d",
    "orange5": "#ff922b",
    "orange6": "#fd7e14",
    "orange7": "#f76707",
    "orange8": "#e8590c",
    "orange9": "#d9480f",
}

_FALLBACK_FONTS: tuple[str, ...] = (
    "Helvetica",
    "Arial",
    "DejaVu Sans",
    "DejaVu Serif",
    "DejaVu Sans Mono",
    "Liberation Sans",
    "Liberation Serif",
    "Liberation Mono",
    "Times New Roman",
    "Courier New",
)

# CIELUV / D65 constants matching `colors.py` for unclipped gamut checks.
_D65_REF_U = 0.19783000664283681
_D65_REF_V = 0.468319994938791
_LAB_KAPPA = 903.2962962962963

_RUST_CMAP_LUT_CACHE: dict[str, np.ndarray] = {}


def _ensure_grid(axs: Axes | AxesGrid) -> AxesGrid:
    if isinstance(axs, AxesGrid):
        return axs
    return AxesGrid([axs], 1, 1)


def _normalize_filter_terms(val: str | Iterable[str] | None) -> set[str] | None:
    if val is None:
        return None
    if isinstance(val, str):
        items = [val]
    else:
        items = list(val)
    out: set[str] = set()
    for item in items:
        low = str(item).strip().lower()
        out.add(_CATEGORY_ALIASES.get(low, low))
    return out


def _matches_filter(
    category: str,
    item_name: str,
    include_terms: set[str] | None,
    ignore_terms: set[str] | None,
) -> bool:
    cat_low = category.lower()
    item_low = item_name.lower()
    if include_terms is not None:
        if (cat_low not in include_terms) and (item_low not in include_terms):
            return False
    if ignore_terms is not None:
        if (cat_low in ignore_terms) or (item_low in ignore_terms):
            return False
    return True


def _sample_rust_colormap_rgb(name: str) -> np.ndarray:
    """Extract the exact 256x3 [0, 1] sRGB LUT from Rust's built-in colormap renderer."""
    key = name.strip().lower()
    if key in _RUST_CMAP_LUT_CACHE:
        return _RUST_CMAP_LUT_CACHE[key].copy()

    fig, ax = subplots(1, 1, figsize=(2.56, 0.2), dpi=100)
    assert isinstance(ax, Axes)
    ax.imshow(
        np.linspace(0.0, 1.0, 256)[None, :],
        cmap=name,
        vmin=0.0,
        vmax=1.0,
        extent=[0.0, 1.0, 0.0, 1.0],
    )
    svg = fig.to_svg()
    match = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", svg)
    if not match:
        raise ValueError(f"Unable to sample colormap {name!r}")
    img = Image.open(io.BytesIO(base64.b64decode(match.group(1)))).convert("RGB")
    arr = np.asarray(img, dtype=np.float64)[0, :, :3] / 255.0
    if arr.shape[0] != 256:
        idx = np.linspace(0, arr.shape[0] - 1, 256).round().astype(int)
        arr = arr[idx]
    _RUST_CMAP_LUT_CACHE[key] = arr
    return arr.copy()


def _resolve_cmap_for_channels(
    item: str | Colormap, n: int
) -> tuple[str, str, np.ndarray]:
    """Return `(display_name, plotato_cmap_arg, (n, 3) float64 RGB array)`."""
    if isinstance(item, Colormap):
        ts = np.linspace(0.0, 1.0, n)
        rgbs = np.array([item.sample_rgba(float(t))[:3] for t in ts], dtype=np.float64)
        return item.name, item.to_plotato_name(), rgbs

    raw = str(item).strip()
    try:
        cm = Colormap(raw)
        ts = np.linspace(0.0, 1.0, n)
        rgbs = np.array([cm.sample_rgba(float(t))[:3] for t in ts], dtype=np.float64)
        return cm.name, cm.to_plotato_name(), rgbs
    except ValueError:
        base_lut = _sample_rust_colormap_rgb(raw)
        if n == 256:
            return raw, raw, base_lut
        xs_src = np.linspace(0.0, 1.0, base_lut.shape[0])
        xs_dst = np.linspace(0.0, 1.0, n)
        rgbs = np.column_stack(
            [np.interp(xs_dst, xs_src, base_lut[:, ch]) for ch in range(3)]
        )
        return raw, raw, rgbs


def _resolve_cycle_obj(item: str | Cycle) -> Cycle:
    if isinstance(item, Cycle):
        return item
    raw = str(item).strip()
    try:
        return Cycle(raw)
    except ValueError:
        rust_entry = _RUST_ONLY_CYCLES.get(raw.lower())
        if rust_entry is not None:
            canon, hexes = rust_entry
            return Cycle(list(hexes), name=canon)
        raise


def _linear_to_srgb(c: float) -> float:
    c = min(1.0, max(0.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _hcl_to_srgb_clamped(h: float, c: float, lum: float) -> tuple[float, float, float]:
    """Convert CIELUV `(H, C, L)` to sRGB `[0, 1]^3`, clamping out-of-gamut channels (matching UltraPlot)."""
    lum_f = max(0.0, min(100.0, float(lum)))
    if lum_f <= 1e-8:
        return (0.0, 0.0, 0.0)
    c_f = max(0.0, float(c))
    h_rad = math.radians(float(h) % 360.0)
    u = math.cos(h_rad) * c_f
    v = math.sin(h_rad) * c_f
    var_y = ((lum_f + 16.0) / 116.0) ** 3 if lum_f > 8.0 else lum_f / _LAB_KAPPA
    var_u = u / (13.0 * lum_f) + _D65_REF_U
    var_v = v / (13.0 * lum_f) + _D65_REF_V
    if abs(var_v) < 1e-12:
        return (0.0, 0.0, 0.0)

    y = var_y
    x = 9.0 * y * var_u / (4.0 * var_v)
    z = y * (12.0 - 3.0 * var_u - 20.0 * var_v) / (4.0 * var_v)

    rl = 3.2409699419045213 * x - 1.5373831775700935 * y - 0.4986107602930033 * z
    gl = -0.9692436362808798 * x + 1.8759675015077206 * y + 0.04155505740717561 * z
    bl = 0.05563007969699361 * x - 0.20397695888897657 * y + 1.0569715142428786 * z
    return (
        _linear_to_srgb(max(0.0, min(1.0, rl))),
        _linear_to_srgb(max(0.0, min(1.0, gl))),
        _linear_to_srgb(max(0.0, min(1.0, bl))),
    )


# ---------------------------------------------------------------------------
# Public diagnostic demo functions
# ---------------------------------------------------------------------------


def show_cmaps(
    *names: str | Colormap,
    include: str | Iterable[str] | None = None,
    ignore: str | Iterable[str] | None = None,
    include_all: bool = False,
    N: int | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Display gradient strips for built-in, categorized, or specified colormaps.

    Parameters
    ----------
    *names : str or Colormap
        Optional explicit colormap names or :class:`~plotato.Colormap` objects to display
        instead of the full categorized gallery.
    include : str or iterable of str, optional
        Category aliases (such as ``"diverging"``, ``"crameri"``, ``"cmocean"``, ``"brewer"``)
        or individual colormap names to include.
    ignore : str or iterable of str, optional
        Category names or colormap identifiers to exclude from the gallery.
    include_all : bool, default False
        Include reversed ``_r`` variants and alias duplicates alongside canonical colormaps.
    N : int, optional
        Quantize each strip into ``N`` discrete color levels instead of a continuous 256-step gradient.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``ncols``, ``refwidth``, ``ref_aspect``, ``suptitle``, and ``dpi``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        The generated gallery figure and grid of colormap strip axes.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_cmaps("Viridis", "Plasma", "Cividis", N=16)
    >>> assert len(axs) == 3 and len(fig.to_svg()) > 0
    """
    if N is not None and int(N) < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    n_disc = int(N) if N is not None else None

    include_terms = _normalize_filter_terms(include)
    ignore_terms = _normalize_filter_terms(ignore)

    # List of (category_label_or_None, display_name, cmap_arg)
    entries: list[tuple[str | None, str, str | Colormap]] = []

    if names:
        for item in names:
            if isinstance(item, Colormap):
                cm = item
                cat = "User"
                if _matches_filter(cat, cm.name, include_terms, ignore_terms):
                    entries.append((None, cm.name, cm))
                    if include_all and not cm.reverse:
                        rev = cm.reversed()
                        entries.append((None, rev.name, rev))
            else:
                raw = str(item).strip()
                if _matches_filter("User", raw, include_terms, ignore_terms):
                    # Try Python Colormap first if it's custom/builtin/matplotlib, else pass Rust name
                    cmap_arg: str | Colormap = raw
                    try:
                        cm_obj = Colormap(raw)
                        if cm_obj.is_custom_or_sliced():
                            cmap_arg = cm_obj
                    except ValueError:
                        cmap_arg = raw
                    entries.append((None, raw, cmap_arg))
                    if include_all and not raw.lower().endswith("_r"):
                        entries.append((None, f"{raw}_r", f"{raw}_r"))
    else:
        avail_by_low = {name.lower(): name for name in available_colormaps()}
        used_low: set[str] = set()

        for cat, cat_names in _CMAP_CATEGORIES.items():
            for name in cat_names:
                low = name.lower()
                if low not in avail_by_low:
                    continue
                if not include_all and low in _CMAP_ALIAS_DUPLICATES:
                    continue
                used_low.add(low)
                canon = avail_by_low[low]
                if _matches_filter(cat, canon, include_terms, ignore_terms):
                    entries.append((cat, canon, canon))
                    if include_all:
                        entries.append((cat, f"{canon}_r", f"{canon}_r"))

        # Any remaining Rust built-ins or Python custom colormaps
        for low, canon in avail_by_low.items():
            if low in used_low:
                continue
            if not include_all and low in _CMAP_ALIAS_DUPLICATES:
                continue
            if _matches_filter("Other", canon, include_terms, ignore_terms):
                entries.append(("Other", canon, canon))
                if include_all:
                    entries.append(("Other", f"{canon}_r", f"{canon}_r"))

        for cname, cm in _CUSTOM_CMAPS.items():
            if _matches_filter("User", cname, include_terms, ignore_terms):
                entries.append(("User", cm.name, cm))
                if include_all and not cm.reverse:
                    rev = cm.reversed()
                    entries.append(("User", rev.name, rev))

    if not entries:
        raise ValueError("No colormaps matched the specified filter")

    ncols_arg = kwargs.pop("ncols", None)
    n_entries = len(entries)
    if ncols_arg is not None:
        ncols = max(1, int(ncols_arg))
    elif n_entries <= 18:
        ncols = 1
    else:
        ncols = min(5, max(3, int(math.ceil(n_entries / 36.0))))
    nrows = max(1, int(math.ceil(n_entries / float(ncols))))

    default_refwidth = 4.5 if ncols == 1 else max(1.8, min(2.4, 10.5 / float(ncols)))
    refwidth = float(kwargs.pop("refwidth", default_refwidth))
    ref_aspect = float(kwargs.pop("ref_aspect", 11.0 if ncols == 1 else 8.5))
    # Cap height well below the 8192px WGPU max_texture_dimension_2d limit (< 3800px).
    dpi = float(kwargs.get("dpi", 100.0))
    est_row_in = refwidth / max(0.5, ref_aspect) + 0.24
    est_px = (nrows * est_row_in + 1.0) * dpi
    if est_px > 3600.0:
        max_row_in = max(0.14, (3600.0 / max(1.0, dpi) - 1.0) / float(nrows) - 0.16)
        ref_aspect = max(ref_aspect, refwidth / max_row_in)

    suptitle = kwargs.pop("suptitle", "Plotato Colormaps")
    fig, raw_axs = subplots(
        nrows,
        ncols,
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        share=False,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)

    n_samples = n_disc if n_disc is not None else 256
    grad = np.linspace(0.0, 1.0, n_samples)[None, :]
    seen_cats: set[str] = set()

    for idx_ax, ax in enumerate(axs):
        if idx_ax >= n_entries:
            ax.format(
                xticks=[],
                yticks=[],
                spines=False,
                grid=False,
                facecolor="none",
            )
            continue

        cat, disp_name, cmap_arg = entries[idx_ax]
        rtitle = None
        if cat is not None and cat not in seen_cats:
            seen_cats.add(cat)
            rtitle = f"[{cat}]"

        if isinstance(cmap_arg, Colormap) and (
            not cmap_arg._is_builtin
            or cmap_arg.left != 0.0
            or cmap_arg.right != 1.0
            or cmap_arg.discrete is not None
            or n_disc is not None
        ):
            cm_use = (
                Colormap(cmap_arg, discrete=n_disc)
                if (n_disc is not None and cmap_arg.discrete != n_disc)
                else cmap_arg
            )
            tiles = n_disc if n_disc is not None else 128
            dx = 1.0 / float(tiles)
            for i in range(tiles):
                t = i / float(max(1, tiles - 1)) if tiles > 1 else 0.5
                ax.add_rect(
                    (i * dx, 0.0),
                    dx + 1e-4,
                    1.0,
                    facecolor=cm_use.sample(t),
                    edgewidth=0.0,
                )
        else:
            cmap_name = (
                cmap_arg.to_plotato_name()
                if isinstance(cmap_arg, Colormap)
                else str(cmap_arg)
            )
            ax.imshow(
                grad,
                cmap=cmap_name,
                vmin=0.0,
                vmax=1.0,
                extent=[0.0, 1.0, 0.0, 1.0],
                interpolation="nearest",
            )

        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            xticks=[],
            yticks=[],
            ltitle=disp_name,
            rtitle=rtitle,
            spines="all",
            margin=0.0,
        )

    return fig, axs


def show_cycles(
    *names: str | Cycle,
    include: str | Iterable[str] | None = None,
    ignore: str | Iterable[str] | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Display discrete color swatches for built-in, custom, or specified color cycles.

    Parameters
    ----------
    *names : str or Cycle
        Optional explicit cycle names or :class:`~plotato.Cycle` objects to inspect.
    include : str or iterable of str, optional
        Category names or cycle identifiers to retain when browsing built-in cycles.
    ignore : str or iterable of str, optional
        Category names or cycle identifiers to exclude from the gallery.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``refwidth``, ``ref_aspect``, and ``suptitle``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        The generated gallery figure and grid of discrete color-swatch rows.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_cycles("okabe_ito", "nature_minimal")
    >>> svg = fig.to_svg()
    >>> assert len(axs) == 2 and "<svg" in svg
    """
    include_terms = _normalize_filter_terms(include)
    ignore_terms = _normalize_filter_terms(ignore)

    entries: list[tuple[str | None, Cycle]] = []
    if names:
        for item in names:
            cyc = _resolve_cycle_obj(item)
            if _matches_filter("User", cyc.name, include_terms, ignore_terms):
                entries.append((None, cyc))
    else:
        avail_by_low = {name.lower(): name for name in available_cycles()}
        used_low: set[str] = set()

        for cat, cat_names in _CYCLE_CATEGORIES.items():
            for name in cat_names:
                low = name.lower()
                if low not in avail_by_low:
                    continue
                used_low.add(low)
                canon = avail_by_low[low]
                if _matches_filter(cat, canon, include_terms, ignore_terms):
                    entries.append((cat, _resolve_cycle_obj(canon)))

        for low, canon in avail_by_low.items():
            if low in used_low:
                continue
            if _matches_filter("Other", canon, include_terms, ignore_terms):
                entries.append(("Other", _resolve_cycle_obj(canon)))

        for cname in _CUSTOM_CYCLES:
            if _matches_filter("User", cname, include_terms, ignore_terms):
                entries.append(("User", Cycle(cname)))

    if not entries:
        raise ValueError("No color cycles matched the specified filter")

    refwidth = kwargs.pop("refwidth", 4.5)
    ref_aspect = kwargs.pop("ref_aspect", 8.0)
    suptitle = kwargs.pop("suptitle", "Plotato Color Cycles")
    fig, raw_axs = subplots(
        len(entries),
        1,
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        share=False,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)

    seen_cats: set[str] = set()
    for ax, (cat, cyc) in zip(axs, entries):
        rtitle = None
        if cat is not None and cat not in seen_cats:
            seen_cats.add(cat)
            rtitle = f"[{cat}]"

        n = len(cyc)
        for idx, hex_col in enumerate(cyc):
            ax.add_rect(
                (float(idx), 0.0),
                1.0,
                1.0,
                facecolor=hex_col,
                edgecolor="#22252a",
                edgewidth=0.5,
            )
            if n <= 12:
                ax.text(
                    idx + 0.5,
                    0.5,
                    hex_col,
                    color=contrasting_text_color(hex_col),
                    fontsize=6.5,
                    ha="center",
                )
        ax.format(
            xlim=(0.0, float(n)),
            ylim=(0.0, 1.0),
            xticks=[],
            yticks=[],
            ltitle=cyc.name,
            rtitle=rtitle,
            spines=False,
            margin=0.0,
        )

    return fig, axs


def _sort_colors_by_hcl(
    entries: Sequence[tuple[str, str]],
    nhues: int,
    minsat: float,
) -> list[tuple[str, str]]:
    """Group colors into neutral + `nhues - 1` HCL hue bins sorted by luminance."""
    n_bins = max(2, int(nhues))
    breakpoints = np.linspace(0.0, 360.0, n_bins)
    buckets: list[list[tuple[str, str, float]]] = [[] for _ in range(n_bins)]

    for name, hex_col in entries:
        h, c, lum = to_xyz(hex_col, space="hcl")
        if c <= float(minsat):
            bin_idx = 0
        else:
            idx = int(np.searchsorted(breakpoints[1:-1], h, side="right")) + 1
            bin_idx = min(n_bins - 1, max(1, idx))
        buckets[bin_idx].append((name, hex_col, lum))

    ordered: list[tuple[str, str]] = []
    for bucket in buckets:
        bucket.sort(key=lambda item: item[2], reverse=True)
        ordered.extend((name, hex_col) for name, hex_col, _ in bucket)
    return ordered


def _render_color_swatches(
    ax: Axes,
    entries: Sequence[tuple[str, str]],
    *,
    ncols: int,
    title: str,
) -> None:
    nrows = max(1, int(math.ceil(len(entries) / float(ncols))))
    fsize = 5.4 if len(entries) > 80 else 6.4
    for idx, (name, hex_col) in enumerate(entries):
        col_i = idx % ncols
        row_i = idx // ncols
        y_pos = float(nrows - 1 - row_i)
        x_pos = float(col_i)
        ax.add_rect(
            (x_pos + 0.05, y_pos + 0.12),
            0.90,
            0.76,
            facecolor=hex_col,
            edgecolor="#22252a",
            edgewidth=0.4,
        )
        ax.text(
            x_pos + 0.5,
            y_pos + 0.50,
            name,
            color=contrasting_text_color(hex_col),
            fontsize=fsize,
            ha="center",
        )
    ax.format(
        xlim=(0.0, float(ncols)),
        ylim=(0.0, float(nrows)),
        xticks=[],
        yticks=[],
        spines=False,
        title=title,
        margin=0.01,
    )


def show_colors(
    colors: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    nhues: int = 17,
    minsat: float = 10.0,
    include: str | Iterable[str] | None = None,
    ignore: str | Iterable[str] | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Display named, Open Color, CSS4, base, or custom colors sorted by HCL hue and luminance.

    Parameters
    ----------
    colors : Mapping or sequence of color, optional
        Custom color mapping ``{name: color}`` or sequence of color specs to display
        instead of built-in named color tables.
    nhues : int, default 17
        Number of HCL hue sorting bins (neutral grays plus ``nhues - 1`` hue sectors).
    minsat : float, default 10.0
        Minimum HCL chroma threshold below which colors are grouped into the neutral bin.
    include : str or iterable of str, optional
        Named color subsets to include (``"base"``, ``"opencolor"``, ``"css4"``, ``"custom"``).
    ignore : str or iterable of str, optional
        Named color subsets to omit from the gallery.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``ncols``, ``refwidth``, ``ref_aspect``, ``title``, and ``suptitle``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        The generated color swatch gallery figure and axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> palette = {"Ocean": "#0072b2", "Amber": "#e69f00", "Teal": "#009e73", "Rose": "#cc79a7"}
    >>> fig, axs = plt.show_colors(palette, ncols=4)
    >>> assert len(axs) == 1 and len(fig.to_svg()) > 0
    """
    include_terms = _normalize_filter_terms(include)
    ignore_terms = _normalize_filter_terms(ignore)
    ncols_kw = kwargs.pop("ncols", None)

    if colors is not None:
        raw_entries = (
            [(str(k), to_hex(v)) for k, v in colors.items()]
            if isinstance(colors, Mapping)
            else [(str(c), to_hex(c)) for c in colors]
        )
        entries = _sort_colors_by_hcl(raw_entries, nhues=nhues, minsat=minsat)
        if not entries:
            raise ValueError("No colors matched the specified filter")
        ncols = (
            max(1, int(ncols_kw))
            if ncols_kw is not None
            else (8 if len(entries) > 48 else 6)
        )
        nrows = max(1, int(math.ceil(len(entries) / float(ncols))))
        refwidth = kwargs.pop("refwidth", 7.5)
        ref_aspect = kwargs.pop(
            "ref_aspect", max(0.45, float(ncols) / max(1.0, nrows * 0.42))
        )
        title = kwargs.pop("title", "Custom colors")
        fig, ax = subplots(1, 1, refwidth=refwidth, ref_aspect=ref_aspect, **kwargs)
        assert isinstance(ax, Axes)
        _render_color_swatches(ax, entries, ncols=ncols, title=title)
        return fig, _ensure_grid(ax)

    subsets: dict[str, tuple[str, dict[str, str]]] = {
        "base": ("Base colors", dict(_BASE_COLORS)),
        "opencolor": ("Open Color", dict(_OPEN_COLORS)),
        "css4": (
            "CSS4 colors",
            {
                k: v
                for k, v in _NAMED_COLORS.items()
                if len(k) > 1 and not k.startswith("tab:")
            },
        ),
    }
    if _CUSTOM_COLORS:
        subsets["custom"] = (
            "Custom colors",
            {k: to_hex(v) for k, v in _CUSTOM_COLORS.items()},
        )

    if include_terms is None and ignore_terms is None:
        active_cats = [
            c for c in ("base", "opencolor", "css4", "custom") if c in subsets
        ]
    else:
        active_cats = [
            c
            for c in subsets
            if (include_terms is None or c in include_terms)
            and (ignore_terms is None or c not in ignore_terms)
        ]

    panels: list[tuple[str, list[tuple[str, str]]]] = []
    for cat in active_cats:
        cat_title, cat_map = subsets[cat]
        sorted_cat = _sort_colors_by_hcl(
            list(cat_map.items()), nhues=nhues, minsat=minsat
        )
        if sorted_cat:
            panels.append((cat_title, sorted_cat))

    if not panels:
        raise ValueError("No colors matched the specified filter")

    ncols = max(1, int(ncols_kw)) if ncols_kw is not None else 12
    hratios = [
        max(0.8, float(math.ceil(len(p_entries) / float(ncols))) * 0.28)
        for _, p_entries in panels
    ]
    refwidth = float(kwargs.pop("refwidth", 8.5))
    ref_aspect = float(kwargs.pop("ref_aspect", 3.6))
    suptitle = kwargs.pop("suptitle", "Plotato Colors (Sorted by HCL Hue & Luminance)")
    kwargs.pop("title", None)

    fig, raw_axs = subplots(
        len(panels),
        1,
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        height_ratios=hratios,
        share=False,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)
    for ax, (cat_title, p_entries) in zip(axs, panels):
        _render_color_swatches(ax, p_entries, ncols=ncols, title=cat_title)
    return fig, axs


def show_channels(
    *cmaps: str | Colormap,
    N: int = 256,
    rgb: bool = False,
    saturation: bool = True,
    maxsat: float = 500.0,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Plot perceptual Hue, Chroma, Luminance, saturation (and optional R/G/B) channels for colormaps.

    Parameters
    ----------
    *cmaps : str or Colormap
        One or more colormap names or :class:`~plotato.Colormap` objects to analyze.
    N : int, default 256
        Number of sample points evaluated uniformly across ``[0, 1]``.
    rgb : bool, default False
        Include additional Red, Green, and Blue sRGB channel diagnostic panels.
    saturation : bool, default True
        Include HSLuv and HPLuv perceptual saturation diagnostic panels.
    maxsat : float, default 500.0
        Upper y-axis cap applied to the Chroma and HPLuv saturation panels.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``refwidth``, ``ref_aspect``, and ``suptitle``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        Diagnostic channel-analysis figure (with bottom colormap reference bars) and axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_channels("Viridis", "Cividis", N=64, saturation=False)
    >>> assert len(axs) == 3 and len(fig.to_svg()) > 0
    """
    if not cmaps:
        raise ValueError(
            "show_channels() requires at least one positional colormap argument"
        )
    n_pts = max(2, int(N))
    targets = cmaps
    resolved = [_resolve_cmap_for_channels(item, n_pts) for item in targets]

    # Build panel layout matching requested channels
    if saturation and rgb:
        mosaic = [
            [1, 1, 2, 2, 3, 3],
            [0, 4, 4, 5, 5, 0],
            [6, 6, 7, 7, 8, 8],
        ]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HSLuv Saturation (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HPLuv Saturation (%)", None, None),
            ("Red", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Green", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Blue", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
        ]
    elif saturation:
        mosaic = [
            [1, 1, 2, 2, 3, 3],
            [0, 4, 4, 5, 5, 0],
        ]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HSLuv Saturation (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HPLuv Saturation (%)", None, None),
        ]
    elif rgb:
        mosaic = [[1, 2, 3], [4, 5, 6]]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("Red", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Green", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Blue", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
        ]
    else:
        mosaic = [[1, 2, 3]]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
        ]

    refwidth = kwargs.pop("refwidth", 1.7 if len(mosaic[0]) >= 6 else 2.8)
    ref_aspect = kwargs.pop("ref_aspect", 1.35)
    title_names = ", ".join(disp for disp, _, _ in resolved)
    suptitle = kwargs.pop("suptitle", f"Colormap Channels: {title_names}")

    fig, raw_axs = subplots(
        mosaic,
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        share=False,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)

    ts = np.linspace(0.0, 1.0, n_pts)
    max_chroma = 100.0
    max_hpl_sat = 100.0
    sat_cap = max(100.0, float(maxsat))
    single_cmap = len(resolved) == 1

    for disp_name, cmap_arg, rgbs in resolved:
        hues = np.empty(n_pts, dtype=np.float64)
        chromas = np.empty(n_pts, dtype=np.float64)
        lums = np.empty(n_pts, dtype=np.float64)
        hsl_sats = np.empty(n_pts, dtype=np.float64)
        hpl_sats = np.empty(n_pts, dtype=np.float64)

        for i in range(n_pts):
            rgb_t = (float(rgbs[i, 0]), float(rgbs[i, 1]), float(rgbs[i, 2]))
            h, c, lum = to_xyz(rgb_t, space="hcl")
            hues[i] = h
            chromas[i] = c
            lums[i] = lum
            hsl_sats[i] = _hsluv.rgb_to_hsluv(rgb_t)[1]
            hpl_sats[i] = _hsluv.rgb_to_hpluv(rgb_t)[1]

        max_chroma = min(sat_cap, max(max_chroma, float(np.max(chromas)) * 1.05))
        max_hpl_sat = min(sat_cap, max(max_hpl_sat, float(np.max(hpl_sats)) * 1.05))

        series_list: list[np.ndarray] = [hues, chromas, lums]
        if saturation:
            series_list.extend([hsl_sats, hpl_sats])
        if rgb:
            series_list.extend([rgbs[:, 0], rgbs[:, 1], rgbs[:, 2]])

        for ax, vals in zip(axs, series_list):
            if single_cmap:
                ax.scatter(ts, vals, c=ts, cmap=cmap_arg, s=16.0)
            else:
                ax.plot(ts, vals, linewidth=1.45, label=disp_name)

    for ax, (ch_title, ylim, yticks) in zip(axs, channel_specs):
        if ylim is not None:
            eff_ylim = ylim
        elif "HPLuv" in ch_title:
            eff_ylim = (0.0, max_hpl_sat)
        else:
            eff_ylim = (0.0, max_chroma)
        ax.format(
            title=ch_title,
            xlim=(0.0, 1.0),
            ylim=eff_ylim,
            yticks=yticks,
            xlabel="Position",
            grid=True,
        )

    if not single_cmap:
        axs.flat[0].legend(loc="ur", ncols=1)

    for disp_name, cmap_arg, _ in resolved:
        fig.colorbar(
            cmap_arg,
            loc="b",
            vmin=0.0,
            vmax=1.0,
            label=disp_name,
            ticks=[],
        )

    return fig, axs


def _normalize_pct_arg(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if 0.0 < fval < 1.0:
        fval *= 100.0
    return min(100.0, max(0.0, fval))


def show_colorspaces(
    luminance: float | None = None,
    *,
    saturation: float | None = None,
    hue: float | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Visualize 2D cross-sections of HCL, HSL (HSLuv), and HPL (HPLuv) along ``luminance``, ``saturation``, or ``hue``.

    Parameters
    ----------
    luminance : float, optional
        Fixed perceptual luminance slice (percentage in ``[0, 100]`` or fraction in ``(0, 1)``;
        defaults to ``50.0`` when none of ``luminance``, ``saturation``, or ``hue`` is given).
    saturation : float, optional
        Fixed saturation slice (percentage in ``[0, 100]`` or fraction in ``(0, 1)``) plotting
        hue versus luminance.
    hue : float, optional
        Fixed hue angle in degrees ``[0, 360)`` plotting luminance versus saturation.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``refwidth``, ``ref_aspect``, and ``suptitle``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        Three-panel colorspace cross-section figure (HCL, HSLuv, HPLuv) and its axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_colorspaces(luminance=65.0)
    >>> assert len(axs) == 3 and len(fig.to_svg()) > 0
    """
    provided = sum(v is not None for v in (luminance, saturation, hue))
    if provided > 1:
        raise ValueError("Specify at most one of luminance, saturation, or hue")
    if provided == 0:
        luminance = 50.0

    spaces = ("hcl", "hsl", "hpl")
    space_titles = {
        "hcl": "HCL",
        "hsl": "HSL",
        "hpl": "HPL",
    }
    refwidth = kwargs.pop("refwidth", 2.1)
    ref_aspect = kwargs.pop("ref_aspect", 1.0)

    if luminance is not None:
        lum_pct = _normalize_pct_arg(luminance, "luminance")
        suptitle = kwargs.pop(
            "suptitle", f"Hue-saturation cross-section for luminance {lum_pct:g}"
        )
        mode = "lum"
    elif saturation is not None:
        sat_pct = _normalize_pct_arg(saturation, "saturation")
        suptitle = kwargs.pop(
            "suptitle", f"Hue-luminance cross-section for saturation {sat_pct:g}"
        )
        mode = "sat"
    else:
        assert hue is not None
        hue_deg = float(hue) % 360.0
        suptitle = kwargs.pop(
            "suptitle", f"Luminance-saturation cross-section for hue {hue_deg:g}"
        )
        mode = "hue"

    fig, raw_axs = subplots(
        1,
        len(spaces),
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        sharey=True,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)

    nx, ny = 96, 48

    for idx_s, (ax, space) in enumerate(zip(axs, spaces)):
        if mode == "lum":
            x_max, y_max = 360.0, 120.0
            xlabel = "hue"
            ylabel = "saturation"
            xticks = [0, 60, 120, 180, 240, 300, 360]
            yticks = [0, 20, 40, 60, 80, 100, 120]
        elif mode == "sat":
            x_max, y_max = 360.0, 100.0
            xlabel = "hue"
            ylabel = "luminance"
            xticks = [0, 60, 120, 180, 240, 300, 360]
            yticks = [0, 20, 40, 60, 80, 100]
        else:
            x_max, y_max = 100.0, 120.0
            xlabel = "luminance"
            ylabel = "saturation"
            xticks = [0, 20, 40, 60, 80, 100]
            yticks = [0, 20, 40, 60, 80, 100, 120]

        dx = x_max / float(nx)
        dy = y_max / float(ny)

        for ix in range(nx):
            xv = (ix + 0.5) * dx
            for iy in range(ny):
                yv = (iy + 0.5) * dy
                if mode == "lum":
                    h_val, s_val, l_val = xv, yv, lum_pct
                elif mode == "sat":
                    h_val, s_val, l_val = xv, sat_pct, yv
                else:
                    h_val, s_val, l_val = hue_deg, yv, xv

                if space == "hcl":
                    rgb = _hcl_to_srgb_clamped(h_val, s_val, l_val)
                elif space == "hsl":
                    if s_val > 100.0:
                        c_max = _hsluv.max_chroma_for_lh(l_val, h_val)
                        rgb = _hcl_to_srgb_clamped(
                            h_val, c_max * (s_val / 100.0), l_val
                        )
                    else:
                        rgb = _hsluv.hsluv_to_rgb((h_val, s_val, l_val))
                else:
                    if s_val > 100.0:
                        c_max = _hsluv.max_safe_chroma_for_l(l_val)
                        rgb = _hcl_to_srgb_clamped(
                            h_val, c_max * (s_val / 100.0), l_val
                        )
                    else:
                        rgb = _hsluv.hpluv_to_rgb((h_val, s_val, l_val))

                hex_col = to_hex(rgb)
                ax.add_rect(
                    (ix * dx, iy * dy),
                    dx + 0.02 * dx,
                    dy + 0.02 * dy,
                    facecolor=hex_col,
                    edgewidth=0.0,
                )

        ax.format(
            title=space_titles[space],
            xlim=(0.0, x_max),
            ylim=(0.0, y_max),
            xticks=xticks,
            yticks=yticks,
            xlabel=xlabel,
            ylabel=ylabel if idx_s == 0 else None,
            margin=0.0,
        )

    return fig, axs


def _discover_system_fonts() -> list[str]:
    """Query installed font families via `fc-list`, falling back to built-in stack."""
    fc_list = shutil.which("fc-list")
    if fc_list is not None:
        try:
            proc = subprocess.run(
                [fc_list, ":", "family"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                seen: set[str] = set()
                families: list[str] = []
                for line in proc.stdout.splitlines():
                    for part in line.split(","):
                        name = part.strip()
                        if name and name not in seen:
                            seen.add(name)
                            families.append(name)
                if families:
                    return sorted(families, key=str.lower)
        except Exception:
            pass
    return list(_FALLBACK_FONTS)


def _filter_fonts_by_family(installed: Sequence[str], family: str) -> list[str]:
    fam = family.strip().lower()
    keywords_map: dict[str, tuple[str, ...]] = {
        "sans": (
            "sans",
            "helvetica",
            "arial",
            "noto sans",
            "liberation sans",
            "ubuntu",
            "inter",
        ),
        "sans-serif": (
            "sans",
            "helvetica",
            "arial",
            "noto sans",
            "liberation sans",
            "ubuntu",
            "inter",
        ),
        "serif": (
            "serif",
            "times",
            "georgia",
            "garamond",
            "palatino",
            "schola",
            "termes",
            "pagella",
            "bonum",
        ),
        "monospace": (
            "mono",
            "courier",
            "consolas",
            "fira code",
            "jetbrains",
            "hack",
            "cursor",
            "source code",
        ),
        "mono": (
            "mono",
            "courier",
            "consolas",
            "fira code",
            "jetbrains",
            "hack",
            "cursor",
            "source code",
        ),
        "cursive": ("cursive", "script", "chorus", "comic"),
        "fantasy": ("fantasy", "display", "adventor", "impact"),
    }
    terms = keywords_map.get(fam, (fam,))
    matched = [f for f in installed if any(t in f.lower() for t in terms)]
    if fam in ("sans", "sans-serif"):
        matched = [
            f for f in matched if "mono" not in f.lower() and "serif" not in f.lower()
        ]
    return matched


def show_fonts(
    *fonts: str,
    family: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Inspect installed system fonts (via ``fc-list`` or fallback) and showcase text and mathtext.

    Parameters
    ----------
    *fonts : str
        Optional explicit font family names to preview.
    family : {'sans', 'sans-serif', 'serif', 'monospace', 'mono', 'cursive', 'fantasy'}, optional
        Generic font family filter used when no explicit font names are passed.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (plus optional
        ``include`` filter, ``refwidth``, ``ref_aspect``, and ``title``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        Font and mathtext specimen figure and single-element axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_fonts("DejaVu Sans", "DejaVu Serif")
    >>> svg = fig.to_svg()
    >>> assert len(axs) == 1 and "<svg" in svg
    """
    installed = _discover_system_fonts()
    installed_low = {f.lower(): f for f in installed}
    include = kwargs.pop("include", None)
    if not fonts and include is not None:
        fonts = (include,) if isinstance(include, str) else tuple(include)

    if fonts:
        selected = [
            installed_low.get(str(f).strip().lower(), str(f).strip()) for f in fonts
        ]
        source_label = "Requested Fonts"
    elif family is not None:
        selected = _filter_fonts_by_family(installed, family)
        if not selected:
            selected = list(_FALLBACK_FONTS[:6])
        source_label = f"Family: {family}"
    else:
        preferred = (
            "Helvetica",
            "DejaVu Sans",
            "DejaVu Serif",
            "DejaVu Sans Mono",
            "Liberation Sans",
            "Liberation Serif",
            "Liberation Mono",
            "Noto Sans",
            "Noto Serif",
            "Ubuntu",
        )
        picked = [
            installed_low[p.lower()] for p in preferred if p.lower() in installed_low
        ]
        for fam_name in installed:
            if len(picked) >= 8:
                break
            if fam_name not in picked:
                picked.append(fam_name)
        selected = picked or list(_FALLBACK_FONTS[:8])
        source_label = f"System Fonts ({len(installed)} detected)"

    selected = selected[:10]
    refwidth = kwargs.pop("refwidth", 6.4)
    ref_aspect = kwargs.pop("ref_aspect", 1.35)
    title = kwargs.pop("title", f"Plotato Font & Mathtext Showcase — {source_label}")

    fig, ax = subplots(1, 1, refwidth=refwidth, ref_aspect=ref_aspect, **kwargs)
    assert isinstance(ax, Axes)

    rows: list[tuple[str, float, str]] = []
    for fname in selected:
        status = "installed" if fname.lower() in installed_low else "fallback"
        rows.append(
            (f"{fname} [{status}]: AaBbCc 0123456789 αβγδ ± ≤ ≥ ≈", 8.5, "#22252a")
        )

    rows.extend(
        [
            ("10.6 pt Suptitle: Scientific Publication Typography", 10.6, "#000000"),
            (
                r"Mathtext: $E = mc^2$, $\alpha + \beta = \gamma$, $\Delta \lambda \approx 10^{-3}$",
                9.2,
                "#c85a32",
            ),
            (
                r"Calculus & Relations: $\int_0^\infty f(x)\,dx \le \sum_{i=1}^n x_i$",
                9.2,
                "#2a7b76",
            ),
        ]
    )

    n = len(rows)
    for idx, (text_str, fsize, col) in enumerate(rows):
        y = 1.0 - (idx + 0.7) / float(n + 0.4)
        ax.text(0.03, y, text_str, fontsize=fsize, color=col, ha="left")

    ax.format(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
        xticks=[],
        yticks=[],
        spines="all",
        title=title,
        margin=0.0,
    )
    return fig, _ensure_grid(ax)


def register_fonts(
    *paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    default: bool = False,
) -> int:
    """Register `.ttf`/`.otf`/`.ttc` font files or directories with Plotato's native Rust font registry.

    Parameters
    ----------
    *paths : path-like or sequence of path-like
        Font files or directories to scan recursively and register.
    default : bool, optional
        If ``True`` (or if no ``paths`` are supplied), also scan standard user font
        directories (``~/.plotato/fonts`` and ``~/.ultraplot/fonts``) when present.

    Returns
    -------
    int
        Total number of newly registered font files.
    """
    explicit: list[Path] = []
    for item in paths:
        if isinstance(item, (str, os.PathLike)):
            explicit.append(Path(os.path.expanduser(os.fspath(item))))
        elif isinstance(item, Sequence):
            for sub in item:
                explicit.append(Path(os.path.expanduser(os.fspath(sub))))
        else:
            raise TypeError(
                f"register_fonts expects path-like arguments, got {type(item).__name__}"
            )

    total = 0
    for p in explicit:
        if p.is_dir():
            total += int(_native.register_font_dir(str(p)))
        else:
            total += int(_native.register_font_file(str(p)))

    if default or not explicit:
        for default_dir in (
            Path.home() / ".plotato" / "fonts",
            Path.home() / ".ultraplot" / "fonts",
        ):
            if default_dir.is_dir():
                total += int(_native.register_font_dir(str(default_dir)))

    return total


__all__ = [
    "register_fonts",
    "show_cmaps",
    "show_cycles",
    "show_colors",
    "show_channels",
    "show_colorspaces",
    "show_fonts",
]
