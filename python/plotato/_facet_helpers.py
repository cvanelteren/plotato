"""Facet grouping, palette resolution, and callable inspection helpers."""

from __future__ import annotations

import inspect
import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from ._typing import CycleLike

import numpy as np

from . import colors as _colors
from ._facet_extract import (
    _NA_LABEL,
    _T_CRIT_95,
    _iter_array_values,
    _missing_mask,
    _to_python_scalar,
)
from .axes import Axes
from .rc import rc


def _ordered_unique_levels(
    arr: np.ndarray,
    *,
    order: Sequence[object] | None = None,
    dropna: bool = True,
) -> list[Any]:
    """Return unique facet/hue levels in explicit `order` or order of first appearance."""
    if order is not None:
        seen: set[object] = set()
        out: list[object] = []
        for raw_val in order:
            val = _to_python_scalar(raw_val)
            if val not in seen:
                seen.add(val)
                out.append(val)
        return out

    miss = _missing_mask(arr)
    seen = set()
    out = []
    for idx, raw_val in enumerate(_iter_array_values(arr)):
        if miss[idx]:
            if dropna:
                continue
            val: object = _NA_LABEL
        else:
            val = _to_python_scalar(raw_val)
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _index_groups(
    arr: np.ndarray,
    *,
    dropna: bool = True,
) -> dict[object, list[int]]:
    """Group row indices by normalized scalar level in a single O(N) pass."""
    miss = _missing_mask(arr)
    groups: dict[object, list[int]] = {}
    for idx, raw_val in enumerate(_iter_array_values(arr)):
        if miss[idx]:
            if dropna:
                continue
            key: object = _NA_LABEL
        else:
            key = _to_python_scalar(raw_val)
        bucket = groups.get(key)
        if bucket is None:
            groups[key] = [idx]
        else:
            bucket.append(idx)
    return groups


def _resolve_hue_palette(
    hue_names: Sequence[object],
    palette: object = None,
    cycle: CycleLike | None = None,
) -> dict[object, str]:
    """Resolve a deterministic `{hue_level: hex_color}` mapping for all `hue_names`."""
    if not hue_names:
        return {}

    spec = palette if palette is not None else cycle
    n = len(hue_names)

    if isinstance(spec, Mapping):
        fallback = _colors.get_colors(str(rc["cycle"]), max(n, 1))
        out: dict[object, str] = {}
        for idx, name in enumerate(hue_names):
            if name in spec:
                out[name] = _colors.to_hex(spec[name])
            elif str(name) in spec:
                out[name] = _colors.to_hex(spec[str(name)])
            else:
                out[name] = fallback[idx % len(fallback)]
        return out

    if spec is None:
        base_colors = _colors.get_colors(str(rc["cycle"]))
        if not base_colors:
            base_colors = [
                "#0072b2",
                "#d55e00",
                "#009e73",
                "#cc79a7",
                "#f0e442",
                "#56b4e9",
            ]
        return {
            name: base_colors[idx % len(base_colors)]
            for idx, name in enumerate(hue_names)
        }

    if isinstance(spec, (str, _colors.Cycle, _colors.Colormap)):
        resolved = _colors.get_colors(spec, n)
        return {
            name: resolved[idx % len(resolved)] for idx, name in enumerate(hue_names)
        }

    if isinstance(spec, Sequence):
        color_list = [_colors.to_hex(c) for c in spec]
        if not color_list:
            raise ValueError("`palette` sequence must contain at least one color.")
        return {
            name: color_list[idx % len(color_list)]
            for idx, name in enumerate(hue_names)
        }

    raise TypeError(
        f"Unsupported `palette` type {type(spec).__name__!r}. "
        "Expected a cycle/colormap name, Cycle, Colormap, sequence of colors, or mapping."
    )


def _format_abc_label(abc_spec: bool | str, index: int) -> str:
    """Format a panel letter for active subplot index `index` when trailing cells are hidden."""
    if abc_spec is True:
        rc_abc = rc["abc"]
        tmpl = str(rc_abc) if isinstance(rc_abc, str) and rc_abc else "a."
    else:
        tmpl = str(abc_spec)

    if "A" in tmpl:
        letter = _index_to_letters(index, uppercase=True)
        return tmpl.replace("A", letter, 1)
    if "a" in tmpl:
        letter = _index_to_letters(index, uppercase=False)
        return tmpl.replace("a", letter, 1)
    if "1" in tmpl:
        return tmpl.replace("1", str(index + 1), 1)
    return f"{_index_to_letters(index, uppercase=False)}{tmpl}"


def _index_to_letters(index: int, *, uppercase: bool = False) -> str:
    """Convert 0-based index to spreadsheet-style letters (a..z, aa..)."""
    base = ord("A") if uppercase else ord("a")
    n = index
    chars: list[str] = []
    while True:
        chars.append(chr(base + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _t_critical_95(df: int) -> float:
    """Approximate two-sided 95% Student-t critical value without requiring scipy."""
    if df <= 1:
        return _T_CRIT_95[1]
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 120:
        return 1.96
    keys = sorted(_T_CRIT_95)
    for lo, hi in itertools.pairwise(keys):
        if lo < df < hi:
            frac = (df - lo) / (hi - lo)
            return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])
    return 1.96


def _callable_accepts(func: Callable[..., object]) -> tuple[bool, set[str], list[str]]:
    """Inspect a callable and return `(has_var_keyword, accepted_kw_names, pos_names)`."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return True, set(), []
    has_varkw = False
    kw_names: set[str] = set()
    pos_names: list[str] = []
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
        elif p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            kw_names.add(p.name)
            if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                pos_names.append(p.name)
        elif p.kind == inspect.Parameter.POSITIONAL_ONLY:
            pos_names.append(p.name)
    return has_varkw, kw_names, pos_names


def _is_unbound_axes_method(func: object) -> bool:
    """Return True if `func` is an unbound method defined on :class:`plotato.Axes`."""
    name = getattr(func, "__name__", None)
    if not name or not callable(func):
        return False
    return getattr(Axes, name, None) is func


def _is_bound_axes_method(func: object) -> bool:
    """Return True if `func` is a method bound to a specific :class:`plotato.Axes` instance."""
    return inspect.ismethod(func) and isinstance(getattr(func, "__self__", None), Axes)


def _share_is_disabled(val: object) -> bool:
    """Return True if a share/sharex/sharey setting disables sharing."""
    if val is False or val == 0:
        return True
    return bool(
        isinstance(val, str) and val.strip().lower() in ("none", "false", "0", "off")
    )
