"""Physical unit conversion and grid array utilities for Plotato."""

from __future__ import annotations

import re
from collections.abc import Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np

from .rc import rc

_UNIT_INCHES: dict[str, float] = {
    "m": 100.0 / 2.54,
    "dm": 10.0 / 2.54,
    "cm": 1.0 / 2.54,
    "mm": 0.1 / 2.54,
    "yd": 36.0,
    "ft": 12.0,
    "in": 1.0,
    "pc": 1.0 / 6.0,
    "pt": 1.0 / 72.0,
    "ly": 9.4607304725808e15 / 0.0254,
}

_UNIT_REGEX = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z%]*)\s*$"
)


def _fontsize_to_pt(fontsize: float | str) -> float:
    if isinstance(fontsize, Real) and not isinstance(fontsize, bool):
        return float(fontsize)
    if isinstance(fontsize, str):
        return float(units(fontsize, numeric="pt", dest="pt"))
    raise ValueError(f"Invalid fontsize specification: {fontsize!r}")


def units(
    value: Any,
    numeric: str = "in",
    dest: str = "in",
    fontsize: float | str = 9.0,
    width: float | str | bool | None = None,
    *,
    dpi: float | None = None,
    axes: Any = None,
    figure: Any = None,
) -> Any:
    """Convert numeric values or unit strings between physical and typographic units.

    Supported units: ``'in'``, ``'pt'``, ``'cm'``, ``'mm'``, ``'em'``, ``'en'``,
    ``'Em'``, ``'En'``, ``'px'``, ``'pp'``, ``'pc'``, ``'%'``, ``'m'``, ``'dm'``,
    ``'yd'``, ``'ft'``, ``'ax'``, ``'fig'``.
    """
    eff_dpi = float(dpi) if dpi is not None else float(rc.get("dpi", 150.0))
    if eff_dpi <= 0.0 or not np.isfinite(eff_dpi):
        raise ValueError(f"dpi must be positive and finite, got {eff_dpi!r}")

    if fontsize is None:
        fs_pt = float(rc.get("font.size", 9.0))
    else:
        fs_pt = _fontsize_to_pt(fontsize)

    unit_dict = dict(_UNIT_INCHES)
    unit_dict.update(
        {
            "em": fs_pt / 72.0,
            "en": 0.5 * fs_pt / 72.0,
            "Em": fs_pt / 72.0,
            "En": 0.5 * fs_pt / 72.0,
            "px": 1.0 / eff_dpi,
            "pp": 1.0 / eff_dpi,
        }
    )

    use_width = width if isinstance(width, bool) else False
    if axes is not None and hasattr(axes, "_get_size_inches"):
        unit_dict["ax"] = float(axes._get_size_inches()[1 - int(use_width)])
    if figure is None and axes is not None:
        figure = getattr(axes, "figure", None)
    if figure is not None and hasattr(figure, "get_size_inches"):
        unit_dict["fig"] = float(figure.get_size_inches()[1 - int(use_width)])

    if numeric is None and dest is None:
        numeric = dest = "in"
    elif numeric is None:
        numeric = dest
    elif dest is None:
        dest = numeric

    if numeric not in unit_dict and numeric != "%":
        raise ValueError(
            f"Invalid numeric units {numeric!r}. Valid units: {', '.join(sorted(unit_dict))}."
        )
    if dest not in unit_dict and dest != "%":
        raise ValueError(
            f"Invalid destination units {dest!r}. Valid units: {', '.join(sorted(unit_dict))}."
        )

    # Resolve '%' reference size in inches
    if isinstance(width, str):
        pct_ref_in = float(
            units(width, numeric=numeric, dest="in", fontsize=fs_pt, dpi=eff_dpi)
        )
    elif isinstance(width, Real) and not isinstance(width, bool):
        pct_ref_in = float(width) * unit_dict.get(numeric, 1.0)
    else:
        pct_ref_in = unit_dict.get(numeric, 1.0)
    unit_dict["%"] = pct_ref_in / 100.0

    nscale = unit_dict[numeric]
    dscale = unit_dict[dest]

    is_scalar = (
        value is None
        or isinstance(value, (str, Real, np.number))
        or not isinstance(value, (Sequence, np.ndarray))
    )
    items = (value,) if is_scalar else value
    out: list[Any] = []
    for item in items:
        if item is None:
            out.append(None)
            continue
        if isinstance(item, Real) and not isinstance(item, bool):
            out.append(float(item) * nscale / dscale)
            continue
        if isinstance(item, str):
            m = _UNIT_REGEX.match(item)
            if not m:
                raise ValueError(f"Invalid unit size specification: {item!r}")
            num_str, unit_str = m.groups()
            mag = float(num_str)
            if not unit_str:
                out.append(mag * nscale / dscale)
            elif unit_str in unit_dict:
                out.append(mag * unit_dict[unit_str] / dscale)
            else:
                raise ValueError(
                    f"Invalid input units {unit_str!r}. Valid units: {', '.join(sorted(unit_dict))}."
                )
            continue
        raise ValueError(f"Invalid unit size specification: {item!r}")

    if is_scalar:
        return out[0]
    if isinstance(value, np.ndarray):
        return np.asarray(out, dtype=np.float64)
    if isinstance(value, tuple):
        return tuple(out)
    return out


def arange(
    min_: int | float,
    max_: int | float | None = None,
    step: int | float = 1,
) -> np.ndarray:
    """Endpoint-inclusive `np.arange` matching UltraPlot's `arange`.

    Supports ``arange(stop)``, ``arange(start, stop)``, and ``arange(start, stop, step)``.
    """
    if max_ is None:
        stop: int | float = min_
        start: int | float = 0 if isinstance(stop, Integral) else 0.0
    else:
        start = min_
        stop = max_

    if step == 0:
        raise ValueError("step must not be zero")

    if all(
        isinstance(val, Integral) and not isinstance(val, bool)
        for val in (start, stop, step)
    ):
        i_start = np.int64(start)
        i_stop = np.int64(stop) + np.sign(np.int64(step))
        i_step = np.int64(step)
        return np.arange(i_start, i_stop, i_step)

    f_start = np.float64(start)
    f_step = np.float64(step)
    f_stop = np.float64(stop) + 0.5 * f_step
    return np.arange(f_start, f_stop, f_step)


def edges(z: Any, axis: int = -1) -> np.ndarray:
    """Calculate approximate bin-edge coordinates along `axis` from 1D/N-D center coordinates."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("edges() requires at least a 1D array")
    arr = np.swapaxes(arr, axis, -1)
    *dims, n = arr.shape
    if n == 0:
        return np.swapaxes(np.zeros((*dims, 0), dtype=np.float64), axis, -1)
    if n == 1:
        zb = np.empty((*dims, 2), dtype=np.float64)
        zb[..., 0] = arr[..., 0] - 0.5
        zb[..., 1] = arr[..., 0] + 0.5
        return np.swapaxes(zb, axis, -1)

    zb = np.zeros((*dims, n + 1), dtype=np.float64)
    zb[..., 1:-1] = 0.5 * (arr[..., :-1] + arr[..., 1:])
    zb[..., 0] = 1.5 * arr[..., 0] - 0.5 * arr[..., 1]
    zb[..., -1] = 1.5 * arr[..., -1] - 0.5 * arr[..., -2]
    return np.swapaxes(zb, axis, -1)


def edges2d(z: Any) -> np.ndarray:
    """Calculate `(ny + 1, nx + 1)` grid edge coordinates from a 2D `(ny, nx)` center array."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"edges2d() expects a 2D array, got {arr.ndim}D")
    ny, nx = arr.shape
    if ny < 2 or nx < 2:
        raise ValueError(f"edges2d() requires shape >= (2, 2), got {arr.shape}")

    zb = np.zeros((ny + 1, nx + 1), dtype=np.float64)
    zb[1:-1, 1:-1] = 0.25 * (arr[1:, 1:] + arr[:-1, 1:] + arr[1:, :-1] + arr[:-1, :-1])
    zb[0, :] += edges(1.5 * arr[0, :] - 0.5 * arr[1, :])
    zb[-1, :] += edges(1.5 * arr[-1, :] - 0.5 * arr[-2, :])
    zb[:, 0] += edges(1.5 * arr[:, 0] - 0.5 * arr[:, 1])
    zb[:, -1] += edges(1.5 * arr[:, -1] - 0.5 * arr[:, -2])
    zb[[0, 0, -1, -1], [0, -1, -1, 0]] *= 0.5
    return zb


__all__ = ["units", "arange", "edges", "edges2d"]
