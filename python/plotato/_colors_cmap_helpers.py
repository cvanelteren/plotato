"""Colormap stop interpolation, suffix parsing, and lookup helpers."""

from __future__ import annotations

import logging

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._colors_convert import _hex_to_rgba, parse_color_rgba
from ._colors_cycles_data import _BUILTIN_CYCLES
from ._colors_data import (
    _BUILTIN_COLORMAPS,
    _CUSTOM_CMAPS,
    _CUSTOM_CYCLES,
    _rust_colormap_lut,
    _rust_cycle_colors,
)

if TYPE_CHECKING:
    from ._colors_cmap import Colormap
    from ._colors_cycle import Cycle

_LOGGER = logging.getLogger("plotato")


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


def _is_builtin_cmap(name: str) -> bool:
    """Return True if ``name`` resolves to a built-in colormap without allocating stop lists."""
    trimmed = name.strip()
    key = trimmed.lower()
    if key in _BUILTIN_COLORMAPS:
        return True
    if key in _BUILTIN_STOPS_CACHE:
        return _BUILTIN_STOPS_CACHE[key] is not None
    return _lookup_builtin_stops(trimmed) is not None


def _lookup_custom_cmap(name: str) -> Colormap | None:
    if _CUSTOM_CMAPS:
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
    else:
        raw_base, rev, shifted = _split_cmap_suffixes(name)
        if not raw_base:
            return None
        low = name.lower()

    if _is_builtin_cmap(raw_base):
        return None

    from ._colors_perceptual import PerceptualColormap
    from ._colors_subclasses import DiscreteColormap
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
        stops: list[tuple[float, float, float, float]] = [
            (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
            for c in (mpl_cm(u) for u in np.linspace(0.0, 1.0, 256))
        ]
        out_mpl = _make_colormap_from_stops(
            stops, raw_base, reverse=rev, is_builtin=False
        )
        return out_mpl.shifted(180.0) if shifted else out_mpl
    except (ImportError, KeyError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_colors_cmap_helpers._lookup_custom_cmap: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    if raw_base.strip().lower() not in ("none", "transparent"):
        try:
            mono = PerceptualColormap.from_color(raw_base, parse_color_rgba(raw_base))
            out_mono = mono.reversed() if rev else mono
            return out_mono.shifted(180.0) if shifted else out_mono
        except (ValueError, TypeError) as _exc:
            _LOGGER.debug(
                "_colors_cmap_helpers._lookup_custom_cmap: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    return None


def _lookup_custom_cycle(name: str) -> Cycle | None:
    if name in _CUSTOM_CYCLES:
        return _CUSTOM_CYCLES[name]
    low = name.lower()
    for key, cyc in _CUSTOM_CYCLES.items():
        if key.lower() == low:
            return cyc
    return None


_BUILTIN_STOPS_CACHE: dict[
    str, tuple[str, tuple[tuple[float, float, float, float], ...], bool] | None
] = {}


def _lookup_builtin_stops(
    name: str,
) -> tuple[str, list[tuple[float, float, float, float]], bool] | None:
    """Resolve a built-in legacy or Rust colormap name into `(canon_name, rgba_stops, is_cyclic)`."""
    trimmed = name.strip()
    key = trimmed.lower()
    if key in _BUILTIN_STOPS_CACHE:
        cached = _BUILTIN_STOPS_CACHE[key]
        if cached is None:
            return None
        return cached[0], list(cached[1]), cached[2]
    if key in _BUILTIN_COLORMAPS:
        canon, hex_stops = _BUILTIN_COLORMAPS[key]
        stops_tuple = tuple(_hex_to_rgba(h) for h in hex_stops)
        is_cyclic = key == "twilight"
        if len(_BUILTIN_STOPS_CACHE) < 512:
            _BUILTIN_STOPS_CACHE[key] = (canon, stops_tuple, is_cyclic)
        return canon, list(stops_tuple), is_cyclic
    if _rust_colormap_lut is not None:
        try:
            lut = _rust_colormap_lut(trimmed)
        except (KeyError, TypeError, ValueError):
            if len(_BUILTIN_STOPS_CACHE) < 512:
                _BUILTIN_STOPS_CACHE[key] = None
            return None
        stops_tuple = tuple(
            (r / 255.0, g / 255.0, b / 255.0, a / 255.0) for r, g, b, a in lut
        )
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
        if len(_BUILTIN_STOPS_CACHE) < 512:
            _BUILTIN_STOPS_CACHE[key] = (trimmed, stops_tuple, is_cyclic)
        return trimmed, list(stops_tuple), is_cyclic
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
        except (KeyError, TypeError, ValueError):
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
    from ._colors_cmap import Colormap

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


def _is_scalar_num(val: object) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, bool)


def _scalar_cmap_opt(val: object, default: object) -> Any:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        if len(val) == 1:
            return val[0]
        raise ValueError(
            f"Expected scalar or length-1 sequence for single colormap, got length {len(val)}"
        )
    return default if val is None else val
