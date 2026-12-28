"""Publication-grade geoscience, atmospheric, and oceanographic plotting recipes.

Provides modular high-level recipes built directly on Plotato's native `Axes`
and `GeoAxes` primitives (zero backend duplication across SVG, PDF, PNG, TIFF,
and WGPU):

- `geo_stipple`: Pole-safe statistical significance stippling with latitude-cosine
  thinning and `xarray` CF-Conventions support.
- `weather_front`: Synoptic meteorological cold, warm, occluded, and stationary
  front curves with WMO triangle and semicircle symbols.
- `pressure_section` & `hovmoller`: Atmospheric cross-sections and Hovmoller
  wave-propagation diagrams (re-exported from `._geo_atmos`).
"""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from . import xarray_cf as _xarray_cf
from ._axes_helpers import _is_duck_xarray_dataarray
from ._bridge import axes_bridge
from ._geo_atmos import hovmoller, pressure_section

_VALID_FRONT_KINDS = frozenset({"cold", "warm", "occluded", "stationary"})
_DEFAULT_FRONT_COLORS: dict[str, str] = {
    "cold": "#1D4ED8",
    "warm": "#DC2626",
    "occluded": "#7C3AED",
    "stationary": "#1D4ED8",
}


def _normalize_lons_if_360(lons: np.ndarray) -> np.ndarray:
    arr = np.asarray(lons, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if (
        finite.size > 0
        and float(np.max(finite)) > 180.0
        and float(np.min(finite)) >= 0.0
    ):
        return ((arr + 180.0) % 360.0) - 180.0
    return arr


def _spherical_thin_points(
    lons: np.ndarray,
    lats: np.ndarray,
    min_spacing_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy spherical-distance thinning keeping points separated by `min_spacing_deg`."""
    if lons.size <= 1 or min_spacing_deg <= 0.0:
        return lons, lats
    cos_thresh = math.cos(math.radians(float(min_spacing_deg)))
    lon_rad, lat_rad = np.deg2rad(lons), np.deg2rad(lats)
    cos_lat = np.cos(lat_rad)
    vx, vy, vz = cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad)

    band_size = max(float(min_spacing_deg), 1e-3)
    bands: dict[int, list[int]] = {}
    kept: list[int] = []
    for idx in range(lons.size):
        b = math.floor((float(lats[idx]) + 90.0) / band_size)
        xi, yi, zi = float(vx[idx]), float(vy[idx]), float(vz[idx])
        too_close = False
        for nb in (b - 1, b, b + 1):
            for j in bands.get(nb, ()):
                if (
                    xi * float(vx[j]) + yi * float(vy[j]) + zi * float(vz[j])
                    > cos_thresh
                ):
                    too_close = True
                    break
            if too_close:
                break
        if not too_close:
            kept.append(idx)
            bands.setdefault(b, []).append(idx)

    sel = np.asarray(kept, dtype=np.int64)
    return lons[sel], lats[sel]


def _pole_safe_thin_grid(
    lon2d: np.ndarray,
    lat2d: np.ndarray,
    mask2d: np.ndarray,
    *,
    stride_lat: int,
    stride_lon: int,
    pole_safe: bool,
    min_spacing_deg: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    lon_s = lon2d[::stride_lat, ::stride_lon]
    lat_s = lat2d[::stride_lat, ::stride_lon]
    msk_s = mask2d[::stride_lat, ::stride_lon]
    valid = msk_s & np.isfinite(lon_s) & np.isfinite(lat_s)

    if not pole_safe:
        return lon_s[valid], lat_s[valid]
    if min_spacing_deg is not None:
        return _spherical_thin_points(
            lon_s[valid], lat_s[valid], float(min_spacing_deg)
        )

    nrows, ncols = msk_s.shape
    out_lon: list[np.ndarray] = []
    out_lat: list[np.ndarray] = []
    for i in range(nrows):
        row_mask = valid[i]
        if not np.any(row_mask):
            continue
        abs_lat = float(np.median(np.abs(lat_s[i][row_mask])))
        if abs_lat >= 89.25:
            first_idx = int(np.flatnonzero(row_mask)[0])
            out_lon.append(lon_s[i, first_idx : first_idx + 1])
            out_lat.append(lat_s[i, first_idx : first_idx + 1])
            continue
        cos_lat = max(math.cos(math.radians(abs_lat)), 1e-3)
        step = max(1, round(1.0 / cos_lat))
        offset = (i % 2) * (step // 2) if step > 1 else 0
        cols = np.arange(offset, ncols, step, dtype=np.int64)
        sub_keep = row_mask[cols]
        if np.any(sub_keep):
            chosen = cols[sub_keep]
            out_lon.append(lon_s[i, chosen])
            out_lat.append(lat_s[i, chosen])

    if not out_lon:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(out_lon), np.concatenate(out_lat)


def _extract_stipple_inputs(
    args: tuple[Any, ...],
    *,
    mask: object,
    pvalues: ArrayLike | None,
    alpha_level: float | None,
    alpha: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Resolve `(lon, lat, bool_mask, is_grid_2d, marker_alpha)` for `geo_stipple`."""
    use_pvalues = pvalues is not None and pvalues is not False

    def _thresh_opacity(is_pval: bool) -> tuple[float, float]:
        if is_pval:
            if alpha_level is not None:
                return float(alpha_level), (0.85 if alpha is None else float(alpha))
            if alpha is not None and 0.0 < float(alpha) <= 0.2:
                return float(alpha), 0.85
            return 0.05, (0.85 if alpha is None else float(alpha))
        return 0.05, (0.85 if alpha is None else float(alpha))

    if len(args) == 1 and _is_duck_xarray_dataarray(args[0]):
        da = args[0]
        meta = _xarray_cf.extract_cf_metadata(da)
        dims, coords = tuple(getattr(da, "dims", ())), getattr(da, "coords", {})
        if not meta.lon_name or not meta.lat_name:
            raise ValueError(
                "geo_stipple(DataArray) requires CF-detectable longitude and latitude coordinates"
            )
        lon_raw = np.asarray(
            getattr(coords[meta.lon_name], "values", coords[meta.lon_name]),
            dtype=np.float64,
        )
        lat_raw = np.asarray(
            getattr(coords[meta.lat_name], "values", coords[meta.lat_name]),
            dtype=np.float64,
        )
        vals = np.asarray(da.values)
        if (
            vals.ndim == 2
            and len(dims) == 2
            and dims[0] == meta.lon_name
            and dims[1] == meta.lat_name
        ):
            vals = vals.T
        if lon_raw.ndim == 1 and lat_raw.ndim == 1 and vals.ndim == 2:
            lon2d, lat2d = np.meshgrid(lon_raw, lat_raw)
        elif lon_raw.ndim == 2 and lat_raw.ndim == 2:
            lon2d, lat2d = lon_raw, lat_raw
        else:
            raise ValueError(
                f"Incompatible DataArray shapes: lon={lon_raw.shape}, lat={lat_raw.shape}, data={vals.shape}"
            )
        is_bool = vals.dtype == np.bool_
        if not is_bool and not use_pvalues and alpha_level is None:
            fin = vals[np.isfinite(vals)]
            inferred_pval = not (fin.size > 0 and bool(np.all((fin == 0) | (fin == 1))))
        else:
            inferred_pval = use_pvalues or (alpha_level is not None)
        sig_thresh, marker_alpha = _thresh_opacity(inferred_pval)
        if inferred_pval:
            vf = np.asarray(vals, dtype=np.float64)
            bool_mask = np.isfinite(vf) & (vf < sig_thresh)
        elif is_bool:
            bool_mask = np.asarray(vals, dtype=bool)
        else:
            vf = np.asarray(vals, dtype=np.float64)
            bool_mask = np.isfinite(vf) & (vf != 0.0)
        return _normalize_lons_if_360(lon2d), lat2d, bool_mask, True, marker_alpha

    if len(args) == 3:
        lon_in, lat_in, third = args
        raw_field = (
            (third if pvalues is True else pvalues)
            if use_pvalues
            else (mask if mask is not None else third)
        )
    elif len(args) == 2:
        lon_in, lat_in = args
        if use_pvalues and pvalues is not True:
            raw_field = pvalues
        elif mask is not None:
            raw_field = mask
        else:
            raise ValueError(
                "geo_stipple(lon, lat, ...) requires either 'mask' or 'pvalues'"
            )
    else:
        raise TypeError(
            "geo_stipple() expects (da,), (lon, lat, mask), or (lon, lat, pvalues=...)"
        )

    lon_arr = _normalize_lons_if_360(np.asarray(lon_in, dtype=np.float64))
    lat_arr = np.asarray(lat_in, dtype=np.float64)
    field_arr = np.asarray(raw_field)
    inferred_pval = use_pvalues or (alpha_level is not None)
    sig_thresh, marker_alpha = _thresh_opacity(inferred_pval)
    if inferred_pval:
        f64 = np.asarray(field_arr, dtype=np.float64)
        bool_mask = np.isfinite(f64) & (f64 < sig_thresh)
    elif field_arr.dtype == np.bool_:
        bool_mask = field_arr
    else:
        f64 = np.asarray(field_arr, dtype=np.float64)
        bool_mask = np.isfinite(f64) & (f64 != 0.0)

    if lon_arr.ndim == 1 and lat_arr.ndim == 1 and bool_mask.ndim == 2:
        if bool_mask.shape == (lat_arr.size, lon_arr.size):
            lon2d, lat2d = np.meshgrid(lon_arr, lat_arr)
            return lon2d, lat2d, bool_mask, True, marker_alpha
        if bool_mask.shape == (lon_arr.size, lat_arr.size):
            lon2d, lat2d = np.meshgrid(lon_arr, lat_arr)
            return lon2d, lat2d, bool_mask.T, True, marker_alpha
        raise ValueError(
            f"2D mask shape {bool_mask.shape} does not match (len(lat)={lat_arr.size}, len(lon)={lon_arr.size})"
        )
    if lon_arr.ndim == 2 and lat_arr.ndim == 2 and bool_mask.ndim == 2:
        if not (lon_arr.shape == lat_arr.shape == bool_mask.shape):
            raise ValueError("2D lon, lat, and mask arrays must share shape")
        return lon_arr, lat_arr, bool_mask, True, marker_alpha
    if lon_arr.ndim == 1 and lat_arr.ndim == 1 and bool_mask.ndim == 1:
        if not (lon_arr.size == lat_arr.size == bool_mask.size):
            raise ValueError("1D lon, lat, and mask arrays must have equal length")
        return lon_arr, lat_arr, bool_mask, False, marker_alpha
    raise ValueError(
        f"Unsupported shapes for geo_stipple: lon={lon_arr.shape}, lat={lat_arr.shape}, mask={bool_mask.shape}"
    )


def geo_stipple(
    ax: Axes,
    *args: object,
    mask: object = None,
    pvalues: ArrayLike | None = None,
    alpha_level: float | None = None,
    pole_safe: bool = True,
    marker: str = "o",
    size: float = 6.0,
    color: str = "#111111",
    alpha: float | None = None,
    stride: int | tuple[int, int] = 1,
    min_spacing_deg: float | None = None,
    zorder: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> dict[str, object]:
    """Render pole-safe statistical significance stippling on a geographic axes.

    Draws stipple markers over statistically significant grid cells or stations
    without polar clustering. When ``pole_safe=True`` (default), longitudinal
    sampling is thinned in proportion to ``cos(lat)`` (or spherical angular
    distance ``min_spacing_deg``) so high latitudes stay visually uniform across
    polar, cylindrical, and pseudocylindrical map projections.

    Parameters
    ----------
    ax : Axes
        Target Plotato `Axes` (switched to `"plate_carree"` automatically if not
        already configured with a geographic projection).
    *args : xarray.DataArray or (lon, lat[, mask])
        Either a single 2D CF-compliant `xarray.DataArray` (boolean mask or
        p-value grid with `lon`/`lat` coordinates), a 3-tuple `(lon, lat, mask)`
        with 1D or 2D coordinates, or a 2-tuple `(lon, lat)` paired with `mask=`
        or `pvalues=`.
    mask : array-like of bool, optional
        Boolean mask of grid cells (`True` = draw stipple).
    pvalues : array-like of float or bool, optional
        2D or 1D p-value array thresholded at `p < alpha_level` (default `0.05`).
    alpha_level : float, optional
        Explicit p-value cutoff when `pvalues` are given (defaults to `0.05`, or
        `alpha` when `pvalues` is passed with `0 < alpha <= 0.2`).
    pole_safe : bool, default True
        Apply latitude-cosine (`cos(lat)`) or spherical-distance thinning to
        prevent solid stipple blobs near the poles.
    marker : str, default "o"
        Scatter marker glyph (e.g. `"o"`, `"."`, `"+"`, `"x"`, `"s"`).
    size : float, default 6.0
        Marker area in points squared passed to `ax.scatter(..., s=size)`.
    color : str, default "#111111"
        Marker fill color.
    alpha : float, optional
        Marker opacity in `[0, 1]` (default `0.85`). When `pvalues` is provided
        without `alpha_level` and `0 < alpha <= 0.2`, `alpha` acts as the
        significance threshold while marker opacity defaults to `0.85`.
    stride : int or tuple[int, int], default 1
        Base grid decimation stride (`int` or `(stride_lat, stride_lon)`).
    min_spacing_deg : float, optional
        Minimum great-circle angular separation in degrees between retained
        stipple markers when `pole_safe=True`.
    zorder : int or float, optional
        Drawing order layer for the stipple overlay.
    label : str, optional
        Optional legend label for the significance markers.
    **kwargs : Any
        Additional keyword arguments forwarded to `ax.scatter(...)`.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys `"ax"`, `"n_points"`, `"lon"`, and `"lat"`.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> lon = np.linspace(-180.0, 180.0, 73)
    >>> lat = np.linspace(-88.0, 88.0, 45)
    >>> LON, LAT = np.meshgrid(lon, lat)
    >>> anomaly = np.cos(np.deg2rad(LAT)) * np.sin(2.0 * np.deg2rad(LON))
    >>> pvals = np.clip(0.01 + 0.25 * np.abs(rng.normal(size=anomaly.shape)), 0.0, 1.0)
    >>> fig, ax = plt.subplots(proj="robin")
    >>> ax.geo_contourf(lon, lat, anomaly, cmap="BuRd", coast=True)
    >>> info = ax.geo_stipple(lon, lat, pvalues=pvals, alpha=0.05, pole_safe=True, color="#111111")
    """
    if not ax._is_geo_projection():
        axes_bridge(ax).set_projection_geo("plate_carree")

    lon_arr, lat_arr, bool_mask, is_grid_2d, marker_alpha = _extract_stipple_inputs(
        args, mask=mask, pvalues=pvalues, alpha_level=alpha_level, alpha=alpha
    )
    if isinstance(stride, (tuple, list)):
        if len(stride) != 2:
            raise ValueError(
                "stride tuple must have length 2: (stride_lat, stride_lon)"
            )
        stride_lat, stride_lon = max(1, int(stride[0])), max(1, int(stride[1]))
    else:
        stride_lat = stride_lon = max(1, int(stride))

    if is_grid_2d:
        sel_lon, sel_lat = _pole_safe_thin_grid(
            lon_arr,
            lat_arr,
            bool_mask,
            stride_lat=stride_lat,
            stride_lon=stride_lon,
            pole_safe=bool(pole_safe),
            min_spacing_deg=min_spacing_deg,
        )
    else:
        step = max(stride_lat, stride_lon)
        lon_1, lat_1 = lon_arr[::step], lat_arr[::step]
        msk_1 = bool_mask[::step] & np.isfinite(lon_1) & np.isfinite(lat_1)
        sel_lon, sel_lat = lon_1[msk_1], lat_1[msk_1]
        if pole_safe and sel_lon.size > 1:
            spacing = (
                float(min_spacing_deg)
                if min_spacing_deg is not None
                else max(1.0, 180.0 / math.sqrt(max(sel_lon.size, 4)))
            )
            sel_lon, sel_lat = _spherical_thin_points(sel_lon, sel_lat, spacing)

    if sel_lon.size > 0:
        scatter_kw = dict(kwargs)
        scatter_kw.setdefault("linewidths", 0.0)
        ax.scatter(
            sel_lon,
            sel_lat,
            marker=marker,
            s=float(size),
            color=color,
            alpha=float(marker_alpha),
            zorder=int(zorder) if zorder is not None else None,
            label=label,
            **scatter_kw,
        )

    return {"ax": ax, "n_points": int(sel_lon.size), "lon": sel_lon, "lat": sel_lat}


def _catmull_rom_resample(
    x: np.ndarray,
    y: np.ndarray,
    *,
    samples_per_seg: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly interpolate polyline `(x, y)` with a centripetal Catmull-Rom spline."""
    if x.size < 3:
        return x, y
    px = np.concatenate([[2.0 * x[0] - x[1]], x, [2.0 * x[-1] - x[-2]]])
    py = np.concatenate([[2.0 * y[0] - y[1]], y, [2.0 * y[-1] - y[-2]]])
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
    t2, t3 = t * t, t * t * t
    out_x: list[np.ndarray] = []
    out_y: list[np.ndarray] = []
    for i in range(1, px.size - 2):
        x0, x1, x2, x3 = px[i - 1], px[i], px[i + 1], px[i + 2]
        y0, y1, y2, y3 = py[i - 1], py[i], py[i + 1], py[i + 2]
        out_x.append(
            0.5
            * (
                2.0 * x1
                + (-x0 + x2) * t
                + (2.0 * x0 - 5.0 * x1 + 4.0 * x2 - x3) * t2
                + (-x0 + 3.0 * x1 - 3.0 * x2 + x3) * t3
            )
        )
        out_y.append(
            0.5
            * (
                2.0 * y1
                + (-y0 + y2) * t
                + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
                + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3
            )
        )
    out_x.append(np.array([x[-1]], dtype=np.float64))
    out_y.append(np.array([y[-1]], dtype=np.float64))
    return np.concatenate(out_x), np.concatenate(out_y)


def _front_symbol_polygon(
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    size: float,
    shape: str,
    *,
    x_scale: float,
) -> np.ndarray:
    half = 0.5 * size
    if shape == "triangle":
        h = 0.88 * size
        return np.array(
            [
                (cx - half * tx * x_scale, cy - half * ty),
                (cx + half * tx * x_scale, cy + half * ty),
                (cx + h * nx * x_scale, cy + h * ny),
            ],
            dtype=np.float64,
        )
    angles = np.linspace(0.0, math.pi, 13)
    along, perp = half * np.cos(angles), half * np.sin(angles)
    return np.column_stack(
        [cx + (along * tx + perp * nx) * x_scale, cy + (along * ty + perp * ny)]
    )


def weather_front(
    ax: Axes,
    lon: ArrayLike,
    lat: ArrayLike,
    *,
    kind: str = "cold",
    side: int = 1,
    spacing: float | None = None,
    symbol_size: float | None = None,
    color: str | None = None,
    linewidth: float = 1.8,
    alpha: float = 1.0,
    smooth: bool = True,
    label: str | None = None,
    zorder: float | None = None,
    **kwargs: Any,
) -> Any:
    """Draw a synoptic meteorological front curve with WMO front symbols.

    Renders smooth synoptic frontal boundaries in data or geographic map
    coordinates with classic WMO symbology:

    - ``"cold"``: filled blue triangles along the advancing side.
    - ``"warm"``: filled red semicircles along the advancing side.
    - ``"occluded"``: alternating purple triangles and semicircles on the advancing side.
    - ``"stationary"``: alternating cold-blue segments with triangles on `side`
      and warm-red segments with semicircles on the opposite side (`-side`).

    Parameters
    ----------
    ax : Axes
        Target Plotato Cartesian `Axes` or geographic `GeoAxes` receiving the synoptic front curve and symbols.
    lon : 1D array-like
        X or longitude coordinates along the frontal boundary (at least 2 points).
    lat : 1D array-like
        Y or latitude coordinates along the frontal boundary (same length as `lon`).
    kind : {"cold", "warm", "occluded", "stationary"}, default "cold"
        Synoptic front classification determining curve colors and symbol shapes.
    side : {1, -1}, default 1
        Advancing side normal direction (`+1` = left, `-1` = right of traversal).
    spacing : float, optional
        Arc-length spacing between consecutive symbols (defaults to `length / 10`).
    symbol_size : float, optional
        Base width of triangles and diameter of semicircles (defaults to `0.38 * spacing`).
    color : str, optional
        Primary line and symbol color override (defaults to WMO blue/red/purple).
    linewidth : float, default 1.8
        Frontal curve stroke width in points.
    alpha : float, default 1.0
        Opacity in `[0, 1]` for both the curve and symbols.
    smooth : bool, default True
        Apply centripetal Catmull-Rom smoothing when 3 or more vertices are given.
    label : str, optional
        Optional legend label attached to the frontal curve.
    zorder : int or float, optional
        Drawing order layer for the front curve and symbols.
    **kwargs : Any
        Additional keyword arguments forwarded to `ax.plot(...)`.

    Returns
    -------
    Axes
        The target axes for method chaining.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon_c = np.array([-22.0, -16.0, -10.0, -3.0, 4.0])
    >>> lat_c = np.array([42.0, 46.5, 50.0, 52.0, 55.5])
    >>> lon_w = np.array([4.0, 10.0, 16.0, 22.0])
    >>> lat_w = np.array([55.5, 54.0, 51.5, 48.0])
    >>> fig, ax = plt.subplots(proj="merc")
    >>> ax.format(lonlim=(-30, 30), latlim=(35, 65), coast=True)
    >>> ax.weather_front(lon_c, lat_c, kind="cold", side=-1, label="Cold front")
    >>> ax.weather_front(lon_w, lat_w, kind="warm", side=1, label="Warm front")
    """
    kind_norm = str(kind).strip().lower()
    if kind_norm not in _VALID_FRONT_KINDS:
        raise ValueError(
            f"weather_front kind must be one of {sorted(_VALID_FRONT_KINDS)}, got {kind!r}"
        )
    eff_side = 1 if int(side) >= 0 else -1

    x = np.asarray(lon, dtype=np.float64).ravel()
    y = np.asarray(lat, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        raise ValueError(
            "weather_front() requires equal-length lon and lat arrays with >= 2 points"
        )

    cx, cy = (
        _catmull_rom_resample(x, y)
        if (smooth and x.size >= 3)
        else (x.copy(), y.copy())
    )
    is_geo = bool(ax._is_geo_projection())
    cos_lat = (
        max(math.cos(math.radians(float(np.nanmean(cy)))), 0.15) if is_geo else 1.0
    )
    x_scale = 1.0 / cos_lat

    arc = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff(cx) * cos_lat, np.diff(cy)))]
    )
    total_len = float(arc[-1])
    if total_len <= 1e-12:
        return ax

    eff_spacing = float(spacing) if spacing is not None else max(total_len / 10.0, 1e-6)
    eff_size = float(symbol_size) if symbol_size is not None else 0.38 * eff_spacing
    cold_col = color if color is not None else _DEFAULT_FRONT_COLORS["cold"]
    warm_col = (
        _DEFAULT_FRONT_COLORS["warm"]
        if (kind_norm == "stationary" or color is None)
        else color
    )
    occ_col = color if color is not None else _DEFAULT_FRONT_COLORS["occluded"]

    n_syms = max(1, math.floor(total_len / eff_spacing))
    sym_s = (np.arange(n_syms, dtype=np.float64) + 0.5) * (total_len / n_syms)

    if kind_norm == "stationary":
        edges = np.linspace(0.0, total_len, n_syms + 1)
        for idx in range(n_syms):
            seg_s = np.linspace(float(edges[idx]), float(edges[idx + 1]), 12)
            ax.plot(
                np.interp(seg_s, arc, cx),
                np.interp(seg_s, arc, cy),
                color=cold_col if (idx % 2 == 0) else warm_col,
                linewidth=float(linewidth),
                alpha=float(alpha),
                label=label if idx == 0 else None,
                zorder=int(zorder) if zorder is not None else None,
                **kwargs,
            )
    else:
        line_col = (
            cold_col
            if kind_norm == "cold"
            else (warm_col if kind_norm == "warm" else occ_col)
        )
        ax.plot(
            cx,
            cy,
            color=line_col,
            linewidth=float(linewidth),
            alpha=float(alpha),
            label=label,
            zorder=int(zorder) if zorder is not None else None,
            **kwargs,
        )

    eps = min(1e-3 * total_len, 0.05 * eff_spacing)
    for idx, s_val in enumerate(sym_s):
        s_f = float(s_val)
        s_a, s_b = max(0.0, s_f - eps), min(total_len, s_f + eps)
        px, py = float(np.interp(s_f, arc, cx)), float(np.interp(s_f, arc, cy))
        tx_m = (
            float(np.interp(s_b, arc, cx)) - float(np.interp(s_a, arc, cx))
        ) * cos_lat
        ty_m = float(np.interp(s_b, arc, cy)) - float(np.interp(s_a, arc, cy))
        tnorm = math.hypot(tx_m, ty_m)
        if tnorm <= 1e-12:
            continue
        tx, ty = tx_m / tnorm, ty_m / tnorm
        if kind_norm == "cold":
            sym_shape, sym_col, sym_side = "triangle", cold_col, eff_side
        elif kind_norm == "warm":
            sym_shape, sym_col, sym_side = "semicircle", warm_col, eff_side
        elif kind_norm == "occluded":
            sym_shape = "triangle" if (idx % 2 == 0) else "semicircle"
            sym_col, sym_side = occ_col, eff_side
        elif idx % 2 == 0:
            sym_shape, sym_col, sym_side = "triangle", cold_col, eff_side
        else:
            sym_shape, sym_col, sym_side = "semicircle", warm_col, -eff_side

        poly = _front_symbol_polygon(
            px,
            py,
            tx,
            ty,
            -ty * sym_side,
            tx * sym_side,
            eff_size,
            sym_shape,
            x_scale=x_scale,
        )
        ax.add_polygon(
            poly,
            facecolor=sym_col,
            edgecolor=sym_col,
            edgewidth=0.4,
            alpha=float(alpha),
            zorder=int(zorder) if zorder is not None else None,
        )

    return ax


__all__ = [
    "geo_stipple",
    "hovmoller",
    "pressure_section",
    "weather_front",
]
