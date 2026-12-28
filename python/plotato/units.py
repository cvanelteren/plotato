"""Physical unit conversion and grid array utilities for Plotato."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from numbers import Integral, Real
from typing import Any, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .axes import Axes
from ._typing import ArrayLike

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
    axes: Axes | Sequence[Axes] | None = None,
    figure: Any = None,
) -> Any:
    """Convert numeric values or unit strings between physical and typographic units.

    Supports physical lengths (``'m'``, ``'dm'``, ``'cm'``, ``'mm'``, ``'yd'``,
    ``'ft'``, ``'in'``, ``'pc'``, ``'pt'``, ``'ly'``), typographic sizes
    (``'em'``, ``'en'``, ``'Em'``, ``'En'``), pixel units (``'px'``, ``'pp'``),
    percentages (``'%'``), and relative figure/axes fractions (``'ax'``, ``'fig'``).

    Parameters
    ----------
    value : float, int, str, None, or sequence/ndarray of those
        Scalar or sequence of numeric magnitudes or unit-suffixed strings such
        as ``"12cm"``, ``"8.5pt"``, or ``["180mm", "120mm"]``. ``None`` entries
        pass through unchanged.
    numeric : str, default: "in"
        Assumed unit for bare numeric inputs or unitless numeric strings.
    dest : str, default: "in"
        Target output unit for all converted values.
    fontsize : float or str, default: 9.0
        Reference font size in points (or a unit string such as ``"10pt"``)
        used to resolve ``'em'`` and ``'en'`` units.
    width : float, str, bool, or None, optional
        Reference extent for ``'%'`` conversions (numeric in ``numeric`` units
        or a unit string), or a boolean selecting width (``True``) vs. height
        (``False``) when converting ``'ax'`` and ``'fig'`` units.
    dpi : float, optional
        Dots-per-inch resolution used for ``'px'`` and ``'pp'`` conversions.
        Defaults to ``rc['dpi']`` (typically ``150.0``).
    axes : Axes, optional
        Reference ``Axes`` instance providing physical dimensions when
        converting ``'ax'`` units (and fallback ``figure`` when ``figure`` is
        omitted).
    figure : Figure, optional
        Reference ``Figure`` instance providing physical dimensions when
        converting ``'fig'`` units.

    Returns
    -------
    float, list, tuple, numpy.ndarray, or None
        Converted magnitude(s) in ``dest`` units, preserving scalar, ``list``,
        ``tuple``, or ``numpy.ndarray`` container type.

    Raises
    ------
    ValueError
        If ``dpi`` is non-positive/non-finite, a unit string cannot be parsed,
        or an unknown unit identifier is requested.

    Examples
    --------
    >>> import plotato as plt
    >>> col_width_in = plt.units("89mm", dest="in")
    >>> fig_dims_in = plt.units(["180mm", "110mm"], dest="in")
    >>> pad_pt = plt.units("1.5em", dest="pt", fontsize=10.0)
    >>> assert round(col_width_in, 2) == 3.50 and round(pad_pt, 1) == 15.0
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
    if axes is not None and callable(get_sz := getattr(axes, "_get_size_inches", None)):
        sz_pair = cast("tuple[float, float]", get_sz())
        unit_dict["ax"] = float(sz_pair[1 - int(use_width)])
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
    items: Iterable[object] = (
        (value,)
        if is_scalar or not isinstance(value, (Sequence, np.ndarray))
        else value
    )
    out = []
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
    """Endpoint-inclusive ``numpy.arange`` matching UltraPlot's ``arange``.

    Supports one-argument ``arange(stop)``, two-argument ``arange(start, stop)``,
    and three-argument ``arange(start, stop, step)`` forms while including the
    stop endpoint whenever it falls on the step lattice.

    Parameters
    ----------
    min_ : int or float
        Start value of the interval when ``max_`` is provided, or the inclusive
        stop value (starting from ``0``) when ``max_`` is ``None``.
    max_ : int or float, optional
        Inclusive stop value of the sequence. When ``None``, ``min_`` acts as
        the stop value and the sequence begins at ``0``.
    step : int or float, default: 1
        Spacing between consecutive values (positive or negative, must be
        non-zero).

    Returns
    -------
    numpy.ndarray
        1D array of evenly spaced values including ``max_`` when reachable.

    Raises
    ------
    ValueError
        If ``step`` is zero.

    Examples
    --------
    >>> import plotato as plt
    >>> levels = plt.arange(-2.0, 2.0, 0.5)
    >>> assert float(levels[0]) == -2.0 and float(levels[-1]) == 2.0
    >>> assert levels.size == 9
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


def edges(z: ArrayLike, axis: int = -1) -> np.ndarray:
    """Calculate approximate bin-edge coordinates along ``axis`` from center coordinates.

    Interior edges are placed at midpoints between adjacent centers, and outer
    edges are linearly extrapolated by half the first/last cell spacing so an
    array of length ``N`` along ``axis`` yields length ``N + 1``.

    Parameters
    ----------
    z : array-like of float
        1D or N-D array of cell-center coordinates with shape ``(..., N, ...)``
        along ``axis`` (converted to ``float64``).
    axis : int, default: -1
        Axis along which center coordinates are expanded into bin edges.

    Returns
    -------
    numpy.ndarray
        ``float64`` array with the same shape as ``z`` except ``axis`` has
        length ``N + 1`` (or ``0`` when ``N == 0``).

    Raises
    ------
    ValueError
        If ``z`` is 0D (scalar).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> centers = np.linspace(400.0, 700.0, 16)
    >>> bin_edges = plt.edges(centers)
    >>> assert bin_edges.shape == (17,)
    >>> assert float(bin_edges[0]) == 390.0 and float(bin_edges[-1]) == 710.0
    """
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


def edges2d(z: ArrayLike) -> np.ndarray:
    """Calculate ``(ny + 1, nx + 1)`` grid edge coordinates from 2D cell centers.

    Interior vertices average the four surrounding cell centers, while boundary
    and corner vertices are extrapolated linearly for quadrilateral mesh plots
    such as ``Axes.pcolormesh``.

    Parameters
    ----------
    z : array-like of float
        2D array of shape ``(ny, nx)`` with ``ny >= 2`` and ``nx >= 2``
        containing cell-center coordinates (converted to ``float64``).

    Returns
    -------
    numpy.ndarray
        2D ``float64`` array of shape ``(ny + 1, nx + 1)`` holding cell-corner
        coordinates.

    Raises
    ------
    ValueError
        If ``z`` is not 2D or has fewer than 2 elements along either dimension.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(-10.0, 10.0, 12)
    >>> lat = np.linspace(35.0, 55.0, 10)
    >>> lon_grid, lat_grid = np.meshgrid(lon, lat)
    >>> lon_edges = plt.edges2d(lon_grid)
    >>> lat_edges = plt.edges2d(lat_grid)
    >>> assert lon_edges.shape == (11, 13) and lat_edges.shape == (11, 13)
    """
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
