"""Colormap and property cycle visual showcase utilities."""

from __future__ import annotations

import base64
import io
import math
import re
from collections.abc import Iterable
from typing import Any

import numpy as np
from PIL import Image

from ._demos_catalog import (
    _CATEGORY_ALIASES,
    _CMAP_ALIAS_DUPLICATES,
    _CMAP_CATEGORIES,
    _CYCLE_CATEGORIES,
    _RUST_ONLY_CYCLES,
)
from ._plotato import available_colormaps, available_cycles
from .axes import Axes
from .colors import (
    _CUSTOM_CMAPS,
    _CUSTOM_CYCLES,
    Colormap,
    Cycle,
    contrasting_text_color,
)
from .figure import AxesGrid, Figure, subplots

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
