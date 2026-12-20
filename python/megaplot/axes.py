"""Axes and Mappable classes for MegaPlot."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from . import plot_types as _plot_types
from .colors import (
    Colormap,
    Cycle,
    _lookup_custom_cmap,
    parse_color_rgba,
    resolve_cmap_name,
    resolve_cycle_spec,
    rgba_to_hex,
    set_alpha,
)
from .data import (
    compute_dodged_offsets,
    encode_categories_with_order,
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    finite_runs,
    is_categorical_array,
    is_sequence_of_sequences,
    split_negpos_runs,
    to_numeric_or_categorical,
)
from .rc import rc
from .scales import (
    DiscreteNorm,
    DivergingNorm,
    Norm as _resolve_norm,
)
from .tickers import Formatter as _resolve_formatter, Locator as _resolve_locator
from .units import edges as _compute_edges, units as _units
from .wcs import (
    WcsCoordsProxy,
    WcsOverlayProxy,
    WcsTransform,
    _is_skycoord,
    _is_wcs_transform,
    _to_deg,
    transform_xy_for_wcs,
)

_VALID_EXTEND = frozenset({"neither", "min", "max", "both"})
_INSET_COLORBAR_LOCS = frozenset(
    {"ul", "ur", "ll", "lr", "upper left", "upper right", "lower left", "lower right"}
)
_DIVERGING_CMAP_NAMES = frozenset(
    {
        "rdbu",
        "balance",
        "coolwarm",
        "bwr",
        "seismic",
        "piyg",
        "prgn",
        "brbg",
        "puor",
        "rdgy",
        "rdylbu",
        "rdylgn",
        "spectral",
        "vlag",
        "icefire",
        "div",
        "coldhot",
        "drywet",
        "negpos",
        "broc",
        "cork",
        "vik",
        "lisbon",
        "tofino",
        "berlin",
        "managua",
        "vanimo",
    }
)


def _is_diverging_cmap(raw_cmap: Any, resolved_cmap: str) -> bool:
    candidates: list[str] = []
    if isinstance(resolved_cmap, str) and resolved_cmap:
        candidates.append(resolved_cmap)
    if isinstance(raw_cmap, str) and raw_cmap:
        candidates.append(raw_cmap)
    elif raw_cmap is not None:
        for attr in ("base_name", "name"):
            val = getattr(raw_cmap, attr, None)
            if isinstance(val, str) and val:
                candidates.append(val)
    for cand in candidates:
        key = cand.strip().lower()
        if key.endswith("_r"):
            key = key[:-2]
        if key in _DIVERGING_CMAP_NAMES:
            return True
    return False


def _coerce_unit_pt(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        return float(_units(value, numeric="pt", dest="pt", fontsize=float(rc["font.size"])))
    return float(value)


def _coerce_unit_in(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        return float(_units(value, numeric="in", dest="in", fontsize=float(rc["font.size"])))
    return float(value)


def _coerce_colorbar_length(value: Any, *, is_inset: bool = False) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if s.endswith("%"):
            return max(0.05, min(1.0, float(s[:-1]) / 100.0))
        pt = float(_units(s, numeric="pt", dest="pt", fontsize=float(rc["font.size"])))
        ref_w_pt = max(1.0, float(rc["refwidth"]) * 72.0)
        frac = pt / ref_w_pt
        return max(0.05, min(1.0, frac)) if is_inset else max(0.05, frac)
    return float(value)


def _unwrap_megaplot_spec(obj: Any) -> Any:
    if obj is not None and hasattr(obj, "to_megaplot_spec"):
        return obj.to_megaplot_spec()
    return obj


def _extract_geo_proj_name_and_center(
    proj_field: Any,
) -> tuple[str, float | None, float | None]:
    if isinstance(proj_field, str):
        key = proj_field.strip().lower()
        return key, None, None
    if isinstance(proj_field, dict) and proj_field:
        variant, inner = next(iter(proj_field.items()))
        key = str(variant).strip().lower()
        if isinstance(inner, dict):
            return key, inner.get("center_lon"), inner.get("center_lat")
        return key, None, None
    return "platecarree", None, None


def _color_obj_to_hex(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict) and {"r", "g", "b"}.issubset(obj):
        return rgba_to_hex(
            (float(obj["r"]), float(obj["g"]), float(obj["b"]), float(obj.get("a", 1.0))),
            include_alpha=True,
        )
    return None


def _resolve_geo_fill(val: Any, default_hex: str, existing: Any) -> str | None:
    if val is None:
        return _color_obj_to_hex(existing)
    if val is True:
        return default_hex
    if val is False:
        return "none"
    return str(val)


def _resolve_geo_color_arg(
    flag_or_color: Any,
    explicit_color: str | None,
    default_hex: str,
) -> str | None:
    if explicit_color is not None:
        return str(explicit_color)
    if flag_or_color is None:
        return None
    if flag_or_color is True:
        return default_hex
    if flag_or_color is False:
        return "none"
    return str(flag_or_color)


def _slice_nd_plane(arr: np.ndarray, slices: Sequence[str | int] | None) -> np.ndarray:
    """Slice an ND FITS/NumPy cube to a 2D `(ny, nx)` plane using Astropy-style `slices=`."""
    if slices is None:
        return arr
    sl = tuple(slices)
    if len(sl) != arr.ndim:
        raise ValueError(
            f"slices length ({len(sl)}) must match array ndim ({arr.ndim})"
        )
    # Astropy FITS convention: slices is in FITS axis order (axis0=x, axis1=y, ...),
    # which is reversed relative to NumPy C-order (..., ny, nx).
    np_slices = tuple(reversed(sl))
    indexer: list[int | slice] = []
    remaining: list[str] = []
    for tok in np_slices:
        if isinstance(tok, str):
            low = tok.strip().lower()
            if low not in ("x", "y"):
                raise ValueError(
                    f"slices entries must be 'x', 'y', or int index, got {tok!r}"
                )
            indexer.append(slice(None))
            remaining.append(low)
        elif isinstance(tok, (int, np.integer)) and not isinstance(tok, bool):
            indexer.append(int(tok))
        else:
            raise ValueError(
                f"slices entries must be 'x', 'y', or int index, got {tok!r}"
            )
    if sorted(remaining) != ["x", "y"]:
        raise ValueError(
            f"slices must contain exactly one 'x' and one 'y', got {sl!r}"
        )
    plane = np.asarray(arr[tuple(indexer)], dtype=np.float64)
    if remaining == ["x", "y"]:
        plane = plane.T
    return np.ascontiguousarray(plane, dtype=np.float64)


def _bilinear_sample_lonlat_grid(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
    z: np.ndarray,
    lon_q: np.ndarray,
    lat_q: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample 2D `z(y_1d, x_1d)` at `(lon_q, lat_q)` with 360-deg longitude wrap."""
    xs = np.asarray(x_1d, dtype=np.float64).ravel()
    ys = np.asarray(y_1d, dtype=np.float64).ravel()
    grid = np.asarray(z, dtype=np.float64)
    if xs.size < 2 or ys.size < 2:
        return np.full(lon_q.shape, np.nan, dtype=np.float64)
    if xs[0] > xs[-1]:
        xs = xs[::-1]
        grid = grid[:, ::-1]
    if ys[0] > ys[-1]:
        ys = ys[::-1]
        grid = grid[::-1, :]
    nx = xs.size
    ny = ys.size
    lon_mid = 0.5 * (xs[0] + xs[-1])
    lon_adj = ((lon_q - lon_mid + 180.0) % 360.0) - 180.0 + lon_mid
    fx = np.interp(lon_adj, xs, np.arange(nx, dtype=np.float64), left=np.nan, right=np.nan)
    fy = np.interp(lat_q, ys, np.arange(ny, dtype=np.float64), left=np.nan, right=np.nan)
    valid = np.isfinite(fx) & np.isfinite(fy)
    out = np.full(lon_q.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return out
    fxs = fx[valid]
    fys = fy[valid]
    ix0 = np.floor(fxs).astype(np.intp)
    iy0 = np.floor(fys).astype(np.intp)
    ix1 = np.minimum(ix0 + 1, nx - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    wx = fxs - ix0
    wy = fys - iy0
    v00 = grid[iy0, ix0]
    v01 = grid[iy0, ix1]
    v10 = grid[iy1, ix0]
    v11 = grid[iy1, ix1]
    out[valid] = (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v01
        + (1.0 - wx) * wy * v10
        + wx * wy * v11
    )
    return out


def _reproject_wcs_2d_grid(
    axes: Any,
    x_1d: np.ndarray | None,
    y_1d: np.ndarray | None,
    z: np.ndarray,
    transform: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproject a 2D gridded field from a WCS world frame onto this WCS axes' pixel grid."""
    tok = transform if isinstance(transform, WcsTransform) else WcsTransform(axes, str(transform))
    nrows, ncols = z.shape
    if x_1d is not None and y_1d is not None:
        xs = np.asarray(x_1d, dtype=np.float64).ravel()
        ys = np.asarray(y_1d, dtype=np.float64).ravel()
        if xs.size == ncols + 1:
            xs = 0.5 * (xs[:-1] + xs[1:])
        if ys.size == nrows + 1:
            ys = 0.5 * (ys[:-1] + ys[1:])
        # Sample input world grid to determine pixel bounding box
        sx = np.linspace(xs[0], xs[-1], min(max(xs.size, 8), 24))
        sy = np.linspace(ys[0], ys[-1], min(max(ys.size, 8), 24))
        gx, gy = np.meshgrid(sx, sy)
        px_fwd, py_fwd = tok.world_to_pixel(gx.ravel(), gy.ravel())
        fin = np.isfinite(px_fwd) & np.isfinite(py_fwd)
        if not np.any(fin):
            return (
                np.arange(ncols, dtype=np.float64),
                np.arange(nrows, dtype=np.float64),
                np.full_like(z, np.nan, dtype=np.float64),
            )
        px_min, px_max = float(np.min(px_fwd[fin])), float(np.max(px_fwd[fin]))
        py_min, py_max = float(np.min(py_fwd[fin])), float(np.max(py_fwd[fin]))
    else:
        px_min, px_max = 0.0, float(max(ncols - 1, 1))
        py_min, py_max = 0.0, float(max(nrows - 1, 1))
        sx = np.linspace(px_min, px_max, 16)
        sy = np.linspace(py_min, py_max, 16)
        gx, gy = np.meshgrid(sx, sy)
        lon_w, lat_w = tok.pixel_to_world(gx.ravel(), gy.ravel())
        fin = np.isfinite(lon_w) & np.isfinite(lat_w)
        if not np.any(fin):
            return (
                np.linspace(px_min, px_max, ncols),
                np.linspace(py_min, py_max, nrows),
                np.full_like(z, np.nan, dtype=np.float64),
            )
        lons = lon_w[fin]
        lats = lat_w[fin]
        # Handle 0/360 longitude wrap cleanly
        raw_span = float(np.max(lons) - np.min(lons))
        shifted = (lons + 180.0) % 360.0
        if float(np.max(shifted) - np.min(shifted)) < raw_span:
            lon_min = float(np.min(shifted)) - 180.0
            lon_max = float(np.max(shifted)) - 180.0
        else:
            lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
        lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
        xs = np.linspace(lon_min, lon_max, ncols)
        ys = np.linspace(lat_min, lat_max, nrows)

    px_1d = np.linspace(px_min, px_max, ncols)
    py_1d = np.linspace(py_min, py_max, nrows)
    px_out, py_out = np.meshgrid(px_1d, py_1d)
    lon_q, lat_q = tok.pixel_to_world(px_out.ravel(), py_out.ravel())
    reproj = _bilinear_sample_lonlat_grid(xs, ys, z, lon_q, lat_q).reshape(nrows, ncols)
    return px_1d, py_1d, np.ascontiguousarray(reproj, dtype=np.float64)


def _coerce_step_deg(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, np.number)):
        return float(val)
    if isinstance(val, (Sequence, np.ndarray)) and not isinstance(val, (str, bytes)):
        arr = np.asarray(val, dtype=np.float64).ravel()
        if arr.size >= 2:
            return float(abs(arr[1] - arr[0]))
        if arr.size == 1:
            return float(abs(arr[0]))
        return None
    return float(val)


def _parse_geo_labels(
    labels: Any,
    lonlabels: Any,
    latlabels: Any,
) -> tuple[bool | None, bool | None, bool | None]:
    show_labels: bool | None = None
    show_lon_labels: bool | None = None
    show_lat_labels: bool | None = None

    if labels is not None:
        if isinstance(labels, bool):
            show_labels = labels
        elif isinstance(labels, str):
            tok = labels.strip().lower()
            if tok in ("", "none", "false", "off"):
                show_labels = False
            elif tok in ("all", "both", "true", "on"):
                show_labels = True
            else:
                show_labels = True
                show_lon_labels = any(ch in tok for ch in ("b", "t"))
                show_lat_labels = any(ch in tok for ch in ("l", "r"))
        elif isinstance(labels, (tuple, list)):
            if len(labels) == 4:
                l_on, r_on, b_on, t_on = (bool(v) for v in labels)
                show_labels = l_on or r_on or b_on or t_on
                show_lon_labels = b_on or t_on
                show_lat_labels = l_on or r_on
            else:
                show_labels = any(bool(v) for v in labels)
        else:
            show_labels = bool(labels)

    if lonlabels is not None:
        if isinstance(lonlabels, bool):
            show_lon_labels = lonlabels
        elif isinstance(lonlabels, str):
            show_lon_labels = lonlabels.strip().lower() not in ("", "none", "false", "off")
        else:
            show_lon_labels = bool(lonlabels)
        if show_lon_labels and show_labels is None:
            show_labels = True

    if latlabels is not None:
        if isinstance(latlabels, bool):
            show_lat_labels = latlabels
        elif isinstance(latlabels, str):
            show_lat_labels = latlabels.strip().lower() not in ("", "none", "false", "off")
        else:
            show_lat_labels = bool(latlabels)
        if show_lat_labels and show_labels is None:
            show_labels = True

    return show_labels, show_lon_labels, show_lat_labels


_POLAR_THETA0_MAP: dict[str, float] = {
    "e": 0.0,
    "east": 0.0,
    "ne": 45.0,
    "northeast": 45.0,
    "n": 90.0,
    "north": 90.0,
    "nw": 135.0,
    "northwest": 135.0,
    "w": 180.0,
    "west": 180.0,
    "sw": 225.0,
    "southwest": 225.0,
    "s": 270.0,
    "south": 270.0,
    "se": 315.0,
    "southeast": 315.0,
}


def _parse_polar_theta0(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in _POLAR_THETA0_MAP:
            return _POLAR_THETA0_MAP[tok]
        return float(tok)
    return float(val)


def _parse_polar_thetadir(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in ("anticlockwise", "counterclockwise", "ccw", "1", "+1"):
            return 1.0
        if tok in ("clockwise", "cw", "-1"):
            return -1.0
        raise ValueError(
            f"thetadir must be 1, -1, 'anticlockwise'/'ccw', or 'clockwise'/'cw', got {val!r}"
        )
    return float(val)


def _parse_polar_rscale(val: Any) -> bool | None:
    if val is None:
        return None
    tok = str(val).strip().lower()
    if tok == "log":
        return True
    if tok == "linear":
        return False
    raise ValueError(f"rscale must be 'linear' or 'log', got {val!r}")


_TAYLOR_QUADRANT_MAP: dict[str, int] = {
    "ur": 1,
    "upper right": 1,
    "ul": 2,
    "upper left": 2,
    "ll": 3,
    "lower left": 3,
    "lr": 4,
    "lower right": 4,
}


def _parse_taylor_quadrant(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in _TAYLOR_QUADRANT_MAP:
            return _TAYLOR_QUADRANT_MAP[tok]
        return int(tok)
    return int(val)


def _parse_taylor_corr_ticks(val: Any) -> list[float] | None:
    if val is None:
        return None
    if hasattr(val, "tick_values") and callable(val.tick_values):
        return [float(v) for v in val.tick_values(-1.0, 1.0)]
    arr = np.asarray(val, dtype=np.float64).ravel()
    return [float(v) for v in arr]


_ALT_AXIS_PREFIX_KEYS = frozenset(
    {
        "color",
        "label",
        "labelcolor",
        "labelsize",
        "lim",
        "min",
        "max",
        "bounds",
        "scale",
        "locator",
        "formatter",
        "ticks",
        "ticklabels",
        "tickloc",
        "tickdir",
        "ticklabelsize",
        "tickminor",
        "spineloc",
        "reverse",
        "grid",
        "gridminor",
        "minor",
        "rotation",
        "margin",
    }
)


def _prefix_alt_kwargs(kwargs: dict[str, Any], axis: str) -> dict[str, Any]:
    """Translate UltraPlot `alty(**kw)` / `altx(**kw)` shorthand keys to `Axes.format` kwargs."""
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in ("loc", "labelweight", "ticklabeldir", "ticklabelcolor", "linewidth"):
            # Gracefully ignore optional styling keys not yet distinct on twin format
            continue
        if k in _ALT_AXIS_PREFIX_KEYS:
            out[f"{axis}{k}"] = v
        else:
            out[k] = v
    return out


def _wrap_globe_grid(
    lon_1d: np.ndarray,
    lat_1d: np.ndarray,
    z_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap longitude cyclically across [-180, 180] and extend latitudes to poles [-90, 90] (UltraPlot `globe=True`)."""
    lon = np.asarray(lon_1d, dtype=np.float64).ravel()
    lat = np.asarray(lat_1d, dtype=np.float64).ravel()
    z = np.asarray(z_2d, dtype=np.float64)
    if z.ndim != 2 or lon.size != z.shape[1] or lat.size != z.shape[0] or lon.size < 2 or lat.size < 2:
        return lon, lat, z
    # Normalize longitudes to [-180, 180) and sort ascending
    lon_norm = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(lon_norm)
    lon_s = lon_norm[order]
    z_s = z[:, order]
    # Add cyclic wrap columns at left (lon_s[-1] - 360) and right (lon_s[0] + 360)
    lon_pad = np.concatenate(([lon_s[-1] - 360.0], lon_s, [lon_s[0] + 360.0]))
    z_pad = np.concatenate((z_s[:, -1:], z_s, z_s[:, :1]), axis=1)
    # Also clamp outer edges cleanly to [-180, 180] by interpolating boundary columns if needed
    # Add pole rows at -90 and +90 if not already reaching poles
    lat_out = lat.copy()
    z_out = z_pad
    if lat_out[0] > lat_out[-1]:
        lat_out = lat_out[::-1]
        z_out = z_out[::-1, :]
    if lat_out[0] > -89.9:
        south_mean = np.full((1, z_out.shape[1]), float(np.nanmean(z_out[0, :])), dtype=np.float64)
        lat_out = np.concatenate(([-90.0], lat_out))
        z_out = np.concatenate((south_mean, z_out), axis=0)
    if lat_out[-1] < 89.9:
        north_mean = np.full((1, z_out.shape[1]), float(np.nanmean(z_out[-1, :])), dtype=np.float64)
        lat_out = np.concatenate((lat_out, [90.0]))
        z_out = np.concatenate((z_out, north_mean), axis=0)
    return lon_pad, lat_out, z_out


def _extract_locator_spec(obj: Any) -> tuple[Any, Any]:
    """Return `(rust_spec_or_None, resolved_locator_or_None)`."""
    if obj is None:
        return None, None
    if isinstance(obj, dict) and "kind" in obj:
        return obj, None
    if hasattr(obj, "to_megaplot_spec"):
        spec = obj.to_megaplot_spec()
        if spec is not None:
            return spec, obj
    loc = _resolve_locator(obj)
    if hasattr(loc, "to_megaplot_spec"):
        spec = loc.to_megaplot_spec()
        if spec is not None:
            return spec, loc
    return None, loc


def _extract_formatter_spec(obj: Any) -> tuple[Any, Any]:
    """Return `(rust_spec_or_None, resolved_formatter_or_None)`."""
    if obj is None:
        return None, None
    if isinstance(obj, dict) and "kind" in obj:
        return obj, None
    if hasattr(obj, "to_megaplot_spec"):
        spec = obj.to_megaplot_spec()
        if spec is not None:
            return spec, obj
    fmt = _resolve_formatter(obj)
    if hasattr(fmt, "to_megaplot_spec"):
        spec = fmt.to_megaplot_spec()
        if spec is not None:
            return spec, fmt
    return None, fmt


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open `(start, end)` index slices for each contiguous True run in 1D boolean `mask`."""
    m = np.asarray(mask, dtype=bool).ravel()
    if m.size == 0 or not np.any(m):
        return []
    padded = np.concatenate(([False], m, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _compute_nice_level_edges(lo: float, hi: float, n_lvl: int = 10) -> list[float]:
    """Compute crisp rounded level edges spanning `[lo, hi]`."""
    n = max(2, int(n_lvl))
    span = hi - lo
    if np.isfinite(span) and span > 0.0:
        raw_step = span / float(n)
        exp = 10.0 ** np.floor(np.log10(raw_step))
        norm_step = raw_step / exp
        nice_steps = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
        best_step = min(nice_steps, key=lambda s: abs(s - norm_step)) * exp
        edge_lo = np.floor(lo / best_step + 1e-9) * best_step
        edge_hi = np.ceil(hi / best_step - 1e-9) * best_step
        n_bins = max(2, int(round((edge_hi - edge_lo) / best_step)))
        edges = [round(float(edge_lo + i * best_step), 10) for i in range(n_bins + 1)]
        return [0.0 if abs(v) < 1e-12 else v for v in edges]
    return np.linspace(lo, hi, n + 1).tolist()


def _parse_std_spec(spec: Any, default_pair: tuple[float, float]) -> tuple[float, float]:
    if spec is True:
        return default_pair
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) == 2:
        return (float(spec[0]), float(spec[1]))
    s = abs(float(spec))
    return (-s, s)


def _parse_pctile_spec(spec: Any, default_pair: tuple[float, float]) -> tuple[float, float]:
    if spec is True:
        return default_pair
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) == 2:
        return (float(spec[0]), float(spec[1]))
    p = float(spec)
    tail = max(0.0, (100.0 - p) * 0.5)
    return (tail, 100.0 - tail)


def _resolve_text_style(
    *,
    rotation: float | None = None,
    rotation_deg: float | None = None,
    border: bool | None = None,
    bordercolor: str | None = None,
    borderwidth: float | None = None,
    bbox: bool | dict[str, Any] | None = None,
    bboxcolor: str | None = None,
    bboxalpha: float | None = None,
    bboxpad: float | None = None,
) -> dict[str, Any]:
    eff_rot = (
        float(rotation_deg)
        if rotation_deg is not None
        else (float(rotation) if rotation is not None else None)
    )
    if border is False:
        b_col: str | None = None
        b_w: float | None = 0.0
    elif border is True or bordercolor is not None or borderwidth is not None:
        b_col = str(bordercolor) if bordercolor is not None else "white"
        b_w = float(borderwidth) if borderwidth is not None else 2.0
    else:
        b_col = None
        b_w = None

    fc: str | None = None
    ec: str | None = None
    pad: float | None = None
    ba: float | None = bboxalpha
    if isinstance(bbox, dict):
        raw_fc = bbox.get("facecolor", bbox.get("fc", bboxcolor))
        raw_ec = bbox.get("edgecolor", bbox.get("ec"))
        raw_pad = bbox.get("pad", bboxpad)
        ba = bbox.get("alpha", bboxalpha)
        fc = str(raw_fc) if raw_fc is not None else None
        ec = str(raw_ec) if raw_ec is not None else None
        pad = float(raw_pad) if raw_pad is not None else 2.0
    elif bbox is True or bboxcolor is not None or bboxpad is not None:
        fc = str(bboxcolor) if bboxcolor is not None else "white"
        ec = "#333333" if bbox is True else None
        pad = float(bboxpad) if bboxpad is not None else 2.0

    if fc is not None and ba is not None:
        try:
            r, g, b, _ = parse_color_rgba(fc)
            fc = rgba_to_hex((r, g, b, max(0.0, min(1.0, float(ba)))), include_alpha=True)
        except Exception:
            pass

    return {
        "rotation_deg": eff_rot,
        "border_color": b_col,
        "border_width": b_w,
        "bbox_facecolor": fc,
        "bbox_edgecolor": ec,
        "bbox_pad": pad,
    }


def _normalize_guide_loc(loc: str | None, default: str = "ur") -> str:
    if loc is None:
        return default
    key = str(loc).strip().lower()
    aliases = {
        "upper right": "ur",
        "upper_right": "ur",
        "best": "ur",
        "upper left": "ul",
        "upper_left": "ul",
        "lower left": "ll",
        "lower_left": "ll",
        "lower right": "lr",
        "lower_right": "lr",
        "upper center": "uc",
        "upper_center": "uc",
        "lower center": "lc",
        "lower_center": "lc",
        "top": "t",
        "outer top": "t",
        "outer_top": "t",
        "bottom": "b",
        "outer bottom": "b",
        "outer_bottom": "b",
        "left": "l",
        "outer left": "l",
        "outer_left": "l",
        "right": "r",
        "outer right": "r",
        "outer_right": "r",
    }
    return aliases.get(key, key)


def _coerce_handle_color(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, np.ndarray):
        if val.ndim == 2 and val.shape[0] > 0:
            val = val[0]
        if val.ndim == 1 and val.size in (3, 4):
            return rgba_to_hex(tuple(float(x) for x in val), include_alpha=True)
        return None
    if isinstance(val, (tuple, list)):
        if len(val) in (3, 4) and all(isinstance(v, (int, float, np.number)) for v in val):
            return rgba_to_hex(tuple(float(x) for x in val), include_alpha=True)
        if len(val) > 0:
            return _coerce_handle_color(val[0])
    return None


def _extract_axes_last_series_entry(
    ax: Axes,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec_doc: dict[str, Any] | None = None
    if figure_spec_cache is not None and "doc" in figure_spec_cache:
        spec_doc = figure_spec_cache["doc"]
    else:
        try:
            spec_doc = json.loads(ax._handle.to_json())
            if figure_spec_cache is not None:
                figure_spec_cache["doc"] = spec_doc
        except Exception:
            spec_doc = None
    if isinstance(spec_doc, dict):
        for ax_spec in spec_doc.get("axes", ()):
            if int(ax_spec.get("id", -1)) == ax._id:
                series_list = ax_spec.get("series") or []
                if series_list:
                    last = series_list[-1]
                    if isinstance(last, dict) and len(last) == 1:
                        variant, inner = next(iter(last.items()))
                        d: dict[str, Any] = {}
                        vlow = str(variant).lower()
                        if vlow in ("fillbetween", "bar", "histogram", "boxplot", "violinplot"):
                            d["kind"] = "patch"
                        elif vlow == "scatter":
                            d["kind"] = "marker"
                        else:
                            d["kind"] = "line"
                        if isinstance(inner, dict):
                            col = _color_obj_to_hex(inner.get("color"))
                            if col is not None:
                                d["color"] = col
                            if inner.get("label"):
                                d["label"] = str(inner["label"])
                            if inner.get("linewidth") is not None:
                                d["linewidth"] = float(inner["linewidth"])
                            if inner.get("marker") is not None and inner.get("marker") != "None":
                                d["marker"] = str(inner["marker"])
                            if inner.get("alpha") is not None:
                                d["alpha"] = float(inner["alpha"])
                        return d
    return {"kind": "line"}


def _handle_to_entry_dict(
    h: Any,
    *,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(h, tuple):
        sub_entries = [
            _handle_to_entry_dict(sub, figure_spec_cache=figure_spec_cache)
            for sub in h
            if sub is not None
        ]
        if not sub_entries:
            return {"kind": "line"}
        primary = dict(sub_entries[0])
        if not primary.get("label"):
            for sub_d in sub_entries[1:]:
                if sub_d.get("label"):
                    primary["label"] = sub_d["label"]
                    break
        primary["kind"] = "tuple"
        primary["swatches"] = sub_entries
        primary["tuple_entries"] = sub_entries
        return primary
    if hasattr(h, "to_dict") and callable(h.to_dict):
        return dict(h.to_dict())
    if isinstance(h, dict):
        return dict(h)
    if isinstance(h, Mappable):
        try:
            col = Colormap(h.colormap).sample(0.5)
        except Exception:
            col = "#1f77b4"
        return {"color": col, "kind": "patch"}
    if isinstance(h, Axes):
        return _extract_axes_last_series_entry(h, figure_spec_cache=figure_spec_cache)

    d: dict[str, Any] = {}
    kind_val = getattr(h, "kind", None)
    if isinstance(kind_val, str):
        d["kind"] = kind_val
    col = _coerce_handle_color(getattr(h, "color", None))
    if col is None and hasattr(h, "get_color") and callable(h.get_color):
        col = _coerce_handle_color(h.get_color())
    if col is None and hasattr(h, "get_facecolor") and callable(h.get_facecolor):
        col = _coerce_handle_color(h.get_facecolor())
        d.setdefault("kind", "patch")
    if col is not None:
        d["color"] = col
    ec = _coerce_handle_color(getattr(h, "edgecolor", None))
    if ec is None and hasattr(h, "get_edgecolor") and callable(h.get_edgecolor):
        ec = _coerce_handle_color(h.get_edgecolor())
    if ec is not None:
        d["edgecolor"] = ec
    ls = getattr(h, "linestyle", None)
    if ls is None and hasattr(h, "get_linestyle") and callable(h.get_linestyle):
        ls = h.get_linestyle()
    if isinstance(ls, str) and ls.lower() != "none":
        d["linestyle"] = ls
    lw = getattr(h, "linewidth", None)
    if lw is None and hasattr(h, "get_linewidth") and callable(h.get_linewidth):
        lw = h.get_linewidth()
    if isinstance(lw, (int, float, np.number)):
        d["linewidth"] = float(lw)
    mk = getattr(h, "marker", None)
    if mk is None and hasattr(h, "get_marker") and callable(h.get_marker):
        mk = h.get_marker()
    if isinstance(mk, str) and mk.lower() != "none":
        d["marker"] = mk
    ms = getattr(h, "markersize", None)
    if ms is None and hasattr(h, "get_markersize") and callable(h.get_markersize):
        ms = h.get_markersize()
    if isinstance(ms, (int, float, np.number)):
        d["markersize"] = float(ms)
    ht = getattr(h, "hatch", None)
    if ht is None and hasattr(h, "get_hatch") and callable(h.get_hatch):
        ht = h.get_hatch()
    if isinstance(ht, str) and ht:
        d["hatch"] = ht
    al = getattr(h, "alpha", None)
    if al is None and hasattr(h, "get_alpha") and callable(h.get_alpha):
        al = h.get_alpha()
    if isinstance(al, (int, float, np.number)):
        d["alpha"] = float(al)
    lbl = getattr(h, "label", None)
    if lbl is None and hasattr(h, "get_label") and callable(h.get_label):
        lbl = h.get_label()
    if lbl is not None and not str(lbl).startswith("_"):
        d["label"] = str(lbl)
    if "kind" not in d and "marker" in d and "linestyle" not in d:
        d["kind"] = "marker"
    return d


def _build_legend_entries(
    handles: Sequence[Any] | None = None,
    labels: Sequence[Any] | None = None,
) -> list[dict[str, Any]] | None:
    if handles is None and labels is None:
        return None
    cache: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    if handles is not None and labels is not None:
        for h, lbl in zip(handles, labels):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            d["label"] = str(lbl)
            entries.append(d)
    elif handles is not None:
        for idx, h in enumerate(handles):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if "label" not in d or not d["label"]:
                d["label"] = f"Series {idx + 1}" if isinstance(h, (tuple, dict, Axes, Mappable)) else str(h)
            entries.append(d)
    elif labels is not None:
        for lbl in labels:
            if hasattr(lbl, "to_dict") and callable(lbl.to_dict):
                entries.append(dict(lbl.to_dict()))
            elif isinstance(lbl, dict):
                entries.append(dict(lbl))
            else:
                entries.append({"label": str(lbl)})
    return entries


def _is_duck_xarray_dataarray(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "dims")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and not hasattr(obj, "data_vars")
    )


def _is_duck_pint_quantity(obj: Any) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "magnitude")
        and hasattr(obj, "units")
    )


def _format_xarray_label(obj: Any, fallback: str | None = None) -> str | None:
    attrs = getattr(obj, "attrs", None)
    if not isinstance(attrs, Mapping):
        attrs = {}
    name = (
        attrs.get("long_name")
        or attrs.get("standard_name")
        or getattr(obj, "name", None)
        or fallback
    )
    units_val = attrs.get("units")
    if name and units_val:
        return f"{name} [{units_val}]"
    if name:
        return str(name)
    if units_val:
        return f"[{units_val}]"
    return None


def _format_pint_label(obj: Any) -> str | None:
    u = getattr(obj, "units", None)
    if u is None:
        return None
    if isinstance(u, str):
        u_str = u
    else:
        try:
            u_str = f"{u:~}"
        except Exception:
            u_str = str(u)
    u_str = u_str.strip()
    return f"[{u_str}]" if u_str else None


class Mappable:
    """Color-mapped artist handle returned by `imshow`, `pcolormesh`, `contour`, `contourf`, `scatter`, and `plot_surface`."""

    def __init__(
        self,
        colormap: str,
        vmin: float,
        vmax: float,
        axes_id: int,
        *,
        levels: list[float] | None = None,
        norm: Any = None,
    ) -> None:
        self.colormap = str(colormap)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.axes_id = int(axes_id)
        self.levels: list[float] | None = list(levels) if levels is not None else None
        self.norm: Any = norm

    def __repr__(self) -> str:
        return (
            f"Mappable(colormap={self.colormap!r}, vmin={self.vmin}, "
            f"vmax={self.vmax}, axes_id={self.axes_id})"
        )


def _finite_minmax(arr: Any) -> tuple[float, float]:
    np_arr = np.asarray(arr, dtype=np.float64)
    finite = np_arr[np.isfinite(np_arr)]
    if finite.size == 0:
        return 0.0, 1.0
    return float(np.min(finite)), float(np.max(finite))


def _parse_mpl_fmt(fmt: str) -> tuple[str | None, str | None, str | None]:
    """Parse a Matplotlib shorthand format string like `'ro--'` into `(color, marker, linestyle)`."""
    if not fmt:
        return None, None, None
    s = fmt.strip()
    linestyle = None
    for ls in ("-.", "--", ":", "-"):
        if ls in s:
            linestyle = ls
            s = s.replace(ls, "", 1)
            break
    color = None
    marker = None
    color_chars = set("rgbcmykw")
    marker_map = {
        "o": "o",
        ".": "o",
        "s": "s",
        "^": "^",
        "v": "v",
        "D": "D",
        "d": "d",
        "+": "+",
        "x": "x",
        "X": "X",
        "*": "*",
        "h": "h",
        "H": "H",
    }
    for ch in s:
        if color is None and ch in color_chars:
            color = ch
        elif marker is None and ch in marker_map:
            marker = marker_map[ch]
    return color, marker, linestyle


def _centers_to_edges(centers: np.ndarray) -> np.ndarray:
    """Convert 1D cell center coordinates of length N to edge coordinates of length N + 1."""
    c = np.asarray(centers, dtype=np.float64)
    n = c.size
    if n == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    if n == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5], dtype=np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    first = c[0] - 0.5 * (c[1] - c[0])
    last = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate(([first], mids, [last]))


def _find_axes_layout_entry(layout: dict[str, Any], axes_id: int) -> dict[str, Any] | None:
    def _search(ax_layout: dict[str, Any]) -> dict[str, Any] | None:
        if int(ax_layout.get("axes_id", -1)) == axes_id:
            return ax_layout
        for panel in ax_layout.get("panels", ()):
            found = _search(panel["axes"])
            if found is not None:
                return found
        for inset in ax_layout.get("insets", ()):
            found = _search(inset["axes"])
            if found is not None:
                return found
        return None

    for ax_layout in layout.get("axes", ()):
        found = _search(ax_layout)
        if found is not None:
            return found
    return None


def _compute_nice_ticks(lo: float, hi: float, target_count: int = 6) -> tuple[list[float], float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0], 1.0
    if lo > hi:
        lo, hi = hi, lo
    span = hi - lo
    if span <= 1e-15 * max(1.0, abs(lo), abs(hi)):
        return [lo], 1.0
    raw_step = span / max(1, target_count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        mult = 1.0
    elif norm <= 2.0:
        mult = 2.0
    elif norm <= 2.5:
        mult = 2.5
    elif norm <= 5.0:
        mult = 5.0
    else:
        mult = 10.0
    step = mult * mag
    eps = 1e-9 * span
    k_start = math.ceil((lo - eps) / step)
    k_end = math.floor((hi + eps) / step)
    ticks = [k * step for k in range(k_start, k_end + 1)]
    if not ticks:
        ticks = [lo, hi]
    return ticks, step


def _format_nice_tick(val: float, step: float) -> str:
    if abs(val) < 1e-12 * max(1.0, abs(step)):
        val = 0.0
    if val == 0.0:
        return "0"
    if abs(val) >= 1e5 or abs(val) < 1e-3:
        return f"{val:.4g}"
    if step > 0.0 and math.isfinite(step):
        exp = math.floor(math.log10(step))
        decimals = max(0, -exp)
        norm = step / (10.0**exp)
        if abs(norm - 2.5) < 0.15:
            decimals += 1
        s = f"{val:.{decimals}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    return f"{val:g}"


class Axes:
    """Single 2D or 3D subplot axes wrapping a `FigureHandle` axes slot."""

    def __init__(
        self,
        figure: Any,
        handle: Any,
        axes_id: int,
        is_3d: bool = False,
    ) -> None:
        self._figure = figure
        self._handle = handle
        self._id = int(axes_id)
        self._is_3d = bool(is_3d)
        self._last_mappable: Mappable | None = None
        self._invert_x = False
        self._invert_y = False
        self._wcs_frame: str | None = None
        self._coords_proxy: WcsCoordsProxy | None = None
        self._yrotation: float | None = None
        self._format_meta: dict[str, Any] = {}
        self._tick_params_meta: dict[str, Any] = {}
        self._last_contour_data: tuple[Any, Any, Any, Any] | None = None
        self._last_pie_data: dict[str, Any] | None = None
        self._last_legend_entries: list[dict[str, Any]] | None = None
        self._cmap_counter: int = 0

    def __repr__(self) -> str:
        kind = "3D" if self._is_3d else "2D"
        return f"Axes(id={self._id}, projection={kind!r})"

    def _default_cmap(self) -> str:
        return resolve_cmap_name(rc["cmap"]) or "Fire"

    def _register_cmap(
        self,
        cmap: Any,
        cmap_kw: dict[str, Any] | None = None,
    ) -> str:
        """Resolve `cmap` (with optional `cmap_kw`) to a Rust colormap name, registering custom/sliced LUTs."""
        kw = dict(cmap_kw) if cmap_kw else None
        cm: Colormap | None = None
        if kw:
            base = cmap if cmap is not None else self._default_cmap()
            cm = Colormap(base, **kw)
        elif cmap is None:
            return self._default_cmap()
        elif isinstance(cmap, Colormap):
            cm = cmap
        elif isinstance(cmap, (list, tuple)):
            cm = Colormap(cmap)
        elif isinstance(cmap, str):
            custom = _lookup_custom_cmap(cmap.strip())
            if custom is not None:
                cm = custom
            else:
                return resolve_cmap_name(cmap) or self._default_cmap()
        else:
            return resolve_cmap_name(cmap) or self._default_cmap()

        if cm.is_custom_or_sliced() or bool(kw):
            self._cmap_counter += 1
            unique_name = f"__mp_cmap_{self._id}_{self._cmap_counter}"
            self._handle.register_colormap(unique_name, cm.to_lut(256))
            return unique_name
        return resolve_cmap_name(cm) or self._default_cmap()

    def _resolve_call_cycle(
        self,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
    ) -> list[str] | None:
        if cycle is None and not cycle_kw:
            return None
        kw = dict(cycle_kw) if cycle_kw else {}
        if cycle is not None:
            c_obj = Cycle(cycle, **kw) if (kw or not isinstance(cycle, Cycle)) else cycle
        else:
            c_obj = Cycle(**kw)
        colors = c_obj.to_list()
        return colors if colors else None

    def _maybe_add_guides(
        self,
        mappable: Mappable | None = None,
        *,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> None:
        if colorbar is not None and colorbar is not False:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if isinstance(colorbar, str):
                cb_kw.setdefault("loc", colorbar)
            self.colorbar(mappable, **cb_kw)
        if legend is not None and legend is not False:
            leg_kw = dict(legend_kw) if legend_kw is not None else {}
            if isinstance(legend, str):
                leg_kw.setdefault("loc", legend)
            self.legend(**leg_kw)

    def _record_mappable(
        self,
        values: Any,
        cmap: Any,
        vmin: float | None,
        vmax: float | None,
        *,
        cmap_kw: dict[str, Any] | None = None,
        levels: list[float] | None = None,
        norm: Any = None,
    ) -> Mappable:
        resolved_cmap = self._register_cmap(cmap, cmap_kw=cmap_kw)
        dmin, dmax = _finite_minmax(values)
        rmin = float(vmin) if vmin is not None else dmin
        rmax = float(vmax) if vmax is not None else dmax
        mappable = Mappable(resolved_cmap, rmin, rmax, self._id, levels=levels, norm=norm)
        self._last_mappable = mappable
        return mappable

    def _resolve_2d_style(
        self,
        values: Any,
        *,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values_centers: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        default_discrete: bool = False,
    ) -> Mappable:
        """Unified 2D colormap, bounds, norm, and discrete-levels pipeline."""
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(f"extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}")

        raw_cmap = cmap if cmap is not None else colormap
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)

        eff_norm: Any = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif isinstance(eff_norm, str):
            eff_norm = _resolve_norm(eff_norm)

        lo: float | None = float(vmin) if vmin is not None else None
        hi: float | None = float(vmax) if vmax is not None else None
        if eff_norm is not None:
            if lo is None and getattr(eff_norm, "vmin", None) is not None:
                lo = float(eff_norm.vmin)
            if hi is None and getattr(eff_norm, "vmax", None) is not None:
                hi = float(eff_norm.vmax)

        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if lo is None or hi is None:
            if finite.size == 0:
                auto_lo, auto_hi = 0.0, 1.0
            elif robust is not None and robust is not False:
                if robust is True:
                    pmin, pmax = 2.0, 98.0
                elif isinstance(robust, (tuple, list, np.ndarray)) and len(robust) == 2:
                    pmin, pmax = float(robust[0]), float(robust[1])
                else:
                    pct = float(robust)
                    if pct <= 50.0:
                        pmin, pmax = pct, 100.0 - pct
                    else:
                        tail = (100.0 - pct) * 0.5
                        pmin, pmax = tail, 100.0 - tail
                auto_lo = float(np.percentile(finite, pmin))
                auto_hi = float(np.percentile(finite, pmax))
            else:
                auto_lo = float(np.min(finite))
                auto_hi = float(np.max(finite))
            if lo is None:
                lo = auto_lo
            if hi is None:
                hi = auto_hi

        if positive and vmin is None:
            lo = 0.0
        if negative and vmax is None:
            hi = 0.0
        if symmetric:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m

        if vcenter is not None and eff_norm is None:
            eff_norm = DivergingNorm(vcenter=float(vcenter), vmin=lo, vmax=hi, fair=True)
        elif (
            eff_norm is None
            and vcenter is None
            and not symmetric
            and not positive
            and not negative
            and lo < 0.0 < hi
            and _is_diverging_cmap(raw_cmap, resolved_cmap)
        ):
            eff_norm = DivergingNorm(vcenter=0.0, vmin=lo, vmax=hi, fair=True)

        resolved_levels: list[float] | None = None
        if values_centers is not None:
            vc_arr = np.asarray(values_centers, dtype=np.float64).ravel()
            edges = _compute_edges(vc_arr).tolist()
            if len(edges) >= 2:
                resolved_levels = [float(v) for v in edges]
        elif levels is not None:
            if isinstance(levels, (int, np.integer)):
                resolved_levels = _compute_nice_level_edges(lo, hi, int(levels))
            else:
                lvl_arr = np.asarray(levels, dtype=np.float64).ravel()
                lvl_arr = lvl_arr[np.isfinite(lvl_arr)]
                if lvl_arr.size >= 2:
                    resolved_levels = lvl_arr.tolist()
        elif discrete is True or default_discrete:
            n_target = 10
            if isinstance(raw_cmap, Colormap):
                if raw_cmap.discrete is not None:
                    n_target = max(2, int(raw_cmap.discrete))
                elif (
                    getattr(raw_cmap, "listmode", None) != "discrete"
                    and not raw_cmap._is_builtin
                    and 2 <= len(raw_cmap._stops) <= 16
                ):
                    n_target = len(raw_cmap._stops)
            resolved_levels = _compute_nice_level_edges(lo, hi, n_target)

        if nozero and resolved_levels is not None:
            filtered = [v for v in resolved_levels if abs(v) > 1e-12]
            if len(filtered) >= 2:
                resolved_levels = filtered

        if resolved_levels is not None and len(resolved_levels) >= 2:
            if vmin is None and not symmetric:
                lo = resolved_levels[0]
            if vmax is None and not symmetric:
                hi = resolved_levels[-1]
            if isinstance(eff_norm, DivergingNorm):
                if vmin is None and not symmetric:
                    eff_norm.vmin = lo
                if vmax is None and not symmetric:
                    eff_norm.vmax = hi
            if (
                isinstance(raw_cmap, Colormap)
                and getattr(raw_cmap, "listmode", None) == "discrete"
            ):
                n_bins = max(1, len(resolved_levels) - 1)
                self._cmap_counter += 1
                unique_disc = f"__mp_disc_{self._id}_{self._cmap_counter}"
                self._handle.register_colormap(
                    unique_disc, raw_cmap.to_discrete_cyclic_lut(n_bins, 256)
                )
                resolved_cmap = unique_disc
            if discrete is not False and (
                discrete is True
                or default_discrete
                or levels is not None
                or values_centers is not None
            ):
                if getattr(eff_norm, "kind", None) not in ("boundary", "discrete"):
                    eff_norm = DiscreteNorm(resolved_levels, norm=eff_norm)

        if eff_norm is not None:
            self._handle.format_axes(self._id, color_norm=_unwrap_megaplot_spec(eff_norm))

        mappable = Mappable(
            resolved_cmap,
            float(lo),
            float(hi),
            self._id,
            levels=resolved_levels,
            norm=eff_norm,
        )
        self._last_mappable = mappable
        return mappable

    def _draw_2d_stat_reduction(
        self,
        x_num: np.ndarray,
        y_2d: np.ndarray,
        *,
        means: bool,
        medians: bool,
        barstds: Any,
        boxstds: Any,
        shadestds: Any,
        fadestds: Any,
        barpctiles: Any,
        boxpctiles: Any,
        shadepctiles: Any,
        fadepctiles: Any,
        color: str | None,
        alpha: float,
        zorder: int | None,
    ) -> np.ndarray:
        """Compute 2D column-wise mean/median and draw requested std/percentile envelopes and bars."""
        if y_2d.shape[0] == x_num.size:
            data_mat = y_2d
            axis = 1
        elif y_2d.shape[1] == x_num.size:
            data_mat = y_2d
            axis = 0
        else:
            data_mat = y_2d
            axis = 1

        use_median = bool(medians) or (
            not means
            and any(
                v is not None and v is not False
                for v in (barpctiles, boxpctiles, shadepctiles, fadepctiles)
            )
        )
        center = (
            np.nanmedian(data_mat, axis=axis)
            if use_median
            else np.nanmean(data_mat, axis=axis)
        )
        std = (
            np.nanstd(data_mat, axis=axis)
            if any(
                v is not None and v is not False
                for v in (barstds, boxstds, shadestds, fadestds)
            )
            else None
        )

        # Back-to-front: fade -> shade -> bar -> box
        if fadestds is not None and fadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(fadestds, (-3.0, 3.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.15,
                zorder=zorder,
            )
        if fadepctiles is not None and fadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(fadepctiles, (10.0, 90.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(x_num, lo_arr, hi_arr, color=color, alpha=0.15, zorder=zorder)

        if shadestds is not None and shadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(shadestds, (-1.0, 1.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.35,
                zorder=zorder,
            )
        if shadepctiles is not None and shadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(shadepctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(x_num, lo_arr, hi_arr, color=color, alpha=0.35, zorder=zorder)

        if barstds is not None and barstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(barstds, (-3.0, 3.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if barpctiles is not None and barpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(barpctiles, (0.0, 100.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        if boxstds is not None and boxstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(boxstds, (-1.0, 1.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if boxpctiles is not None and boxpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(boxpctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        return np.asarray(center, dtype=np.float64)

    def _apply_norm_and_bounds(
        self,
        norm: Any,
        vmin: float | None,
        vmax: float | None,
    ) -> tuple[float | None, float | None]:
        if norm is not None:
            resolved_norm = _unwrap_megaplot_spec(norm)
            self._handle.format_axes(self._id, color_norm=resolved_norm)
            if vmin is None:
                norm_vmin = getattr(norm, "vmin", None)
                if norm_vmin is not None:
                    vmin = float(norm_vmin)
            if vmax is None:
                norm_vmax = getattr(norm, "vmax", None)
                if norm_vmax is not None:
                    vmax = float(norm_vmax)
        return vmin, vmax

    def _apply_auto_axis_types(
        self,
        x_labels: list[str] | None,
        y_labels: list[str] | None,
        x_dt: bool,
        y_dt: bool,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if x_labels:
            kwargs["xticks"] = list(range(len(x_labels)))
            kwargs["xticklabels"] = x_labels
        if y_labels:
            kwargs["yticks"] = list(range(len(y_labels)))
            kwargs["yticklabels"] = y_labels
        if x_dt:
            kwargs["xscale"] = "datetime"
        if y_dt:
            kwargs["yscale"] = "datetime"
        if kwargs:
            self._handle.format_axes(self._id, **kwargs)

    # ------------------------------------------------------------------
    # 2D Plotting Methods
    # ------------------------------------------------------------------

    def _emit_line_or_negpos(
        self,
        x_num: np.ndarray,
        y_num: np.ndarray,
        *,
        label: str | None,
        color: str | None,
        linewidth: float | None,
        linestyle: str | None,
        marker: str | None,
        markersize: float | None,
        alpha: float,
        step: str | None,
        zorder: int | None,
        negpos: bool,
        negcolor: str | None,
        poscolor: str | None,
    ) -> None:
        if not negpos:
            self._handle.add_line(
                self._id,
                x_num,
                y_num,
                label=label,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                marker=marker,
                markersize=markersize,
                alpha=alpha,
                step=step,
                zorder=zorder,
            )
            return

        x_arr = np.asarray(x_num, dtype=np.float64).ravel()
        y_arr = np.asarray(y_num, dtype=np.float64).ravel()
        pos_col = poscolor if poscolor is not None else "#1f77b4"
        neg_col = negcolor if negcolor is not None else "#d62728"
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        labeled = False
        for s_idx, e_idx in finite_runs(valid):
            if e_idx - s_idx == 1:
                seg_col = pos_col if y_arr[s_idx] >= 0.0 else neg_col
                self._handle.add_line(
                    self._id,
                    x_arr[s_idx:e_idx],
                    y_arr[s_idx:e_idx],
                    label=label if not labeled else None,
                    color=seg_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True
                continue
            pos_segs, neg_segs = split_negpos_runs(
                x_arr[s_idx:e_idx],
                y_arr[s_idx:e_idx],
                np.zeros(e_idx - s_idx, dtype=np.float64),
            )
            for xs, ys, _ in pos_segs:
                self._handle.add_line(
                    self._id,
                    xs,
                    ys,
                    label=label if not labeled else None,
                    color=pos_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True
            for xs, ys, _ in neg_segs:
                self._handle.add_line(
                    self._id,
                    xs,
                    ys,
                    label=label if not labeled else None,
                    color=neg_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True

    def _apply_autoformat_labels(
        self,
        auto_xlabel: str | None,
        auto_ylabel: str | None,
    ) -> None:
        if auto_xlabel is None and auto_ylabel is None:
            return
        cur_xlabel: str | None = None
        cur_ylabel: str | None = None
        try:
            doc = json.loads(self._handle.to_json())
            for ax_spec in doc.get("axes", ()):
                if int(ax_spec.get("id", -1)) == self._id:
                    cfg = ax_spec.get("config") or {}
                    cur_xlabel = cfg.get("xlabel")
                    cur_ylabel = cfg.get("ylabel")
                    break
        except Exception:
            pass
        fmt_kw: dict[str, Any] = {}
        if auto_xlabel is not None and not cur_xlabel:
            fmt_kw["xlabel"] = auto_xlabel
        if auto_ylabel is not None and not cur_ylabel:
            fmt_kw["ylabel"] = auto_ylabel
        if fmt_kw:
            self.format(**fmt_kw)

    def plot(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        label: Any = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        step: str | None = None,
        drawstyle: str | None = None,
        transform: Any = None,
        zorder: int | None = None,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        autoformat: bool = True,
        means: bool = False,
        medians: bool = False,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        fadestds: Any = None,
        barpctiles: Any = None,
        boxpctiles: Any = None,
        shadepctiles: Any = None,
        fadepctiles: Any = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Plot lines and/or markers (`plot(y)`, `plot(x, y)`, `plot(x, y, fmt)`, or `data=df, x=..., y=..., hue=...`)."""
        fmt = None
        if len(args) == 1:
            if _is_skycoord(args[0]):
                x = args[0]
            else:
                y = args[0]
        elif len(args) == 2:
            if isinstance(args[1], str) and data is None and x is None and y is None:
                if _is_skycoord(args[0]):
                    x, fmt = args[0], args[1]
                else:
                    y, fmt = args[0], args[1]
            else:
                x, y = args[0], args[1]
        elif len(args) == 3:
            x, y, fmt = args[0], args[1], args[2]
        elif len(args) > 3:
            raise TypeError(f"plot() expected at most 3 positional arguments, got {len(args)}")

        auto_xlabel: str | None = None
        auto_ylabel: str | None = None
        if data is None and x is None and _is_duck_xarray_dataarray(y):
            da = y
            dims = tuple(getattr(da, "dims", ()))
            coords = getattr(da, "coords", {})
            if dims:
                dim0 = dims[0]
                if dim0 in coords:
                    coord0 = coords[dim0]
                    x = getattr(coord0, "values", coord0)
                    if autoformat:
                        auto_xlabel = _format_xarray_label(coord0, fallback=str(dim0))
                elif autoformat:
                    auto_xlabel = str(dim0)
            if autoformat:
                auto_ylabel = _format_xarray_label(da)
            y = da.values
        else:
            if data is None and _is_duck_xarray_dataarray(x):
                if autoformat:
                    auto_xlabel = _format_xarray_label(x)
                x = x.values
            if data is None and _is_duck_xarray_dataarray(y):
                if autoformat:
                    auto_ylabel = _format_xarray_label(y)
                y = y.values

        if _is_duck_pint_quantity(x):
            if autoformat:
                pint_x = _format_pint_label(x)
                if pint_x is not None:
                    if auto_xlabel is None:
                        auto_xlabel = pint_x
                    elif "[" not in auto_xlabel:
                        auto_xlabel = f"{auto_xlabel} {pint_x}"
            x = x.magnitude
        if _is_duck_pint_quantity(y):
            if autoformat:
                pint_y = _format_pint_label(y)
                if pint_y is not None:
                    if auto_ylabel is None:
                        auto_ylabel = pint_y
                    elif "[" not in auto_ylabel:
                        auto_ylabel = f"{auto_ylabel} {pint_y}"
            y = y.magnitude

        if autoformat:
            self._apply_autoformat_labels(auto_xlabel, auto_ylabel)

        fmt_col, fmt_mk, fmt_ls = _parse_mpl_fmt(fmt) if fmt else (None, None, None)
        resolved_color = color if color is not None else (c if c is not None else fmt_col)
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        resolved_lw = (
            linewidth
            if linewidth is not None
            else (
                lw
                if lw is not None
                else (float(rc["linewidth"]) if rc.is_explicit("linewidth") else None)
            )
        )
        resolved_ls = linestyle if linestyle is not None else (ls if ls is not None else fmt_ls)
        resolved_mk = marker if marker is not None else fmt_mk
        resolved_ms = markersize if markersize is not None else ms
        resolved_step = step if step is not None else drawstyle

        if _is_wcs_transform(transform) or _is_skycoord(x):
            tx = transform if transform is not None else (self._wcs_frame or "world")
            gx_pix, gy_pix = transform_xy_for_wcs(self, x, y, tx)
            use_col = (
                resolved_color
                if resolved_color is not None
                else (call_colors[0] if call_colors else self._handle.next_cycle_color(self._id))
            )
            self._handle.add_line(
                self._id,
                gx_pix,
                gy_pix,
                label=label if isinstance(label, str) or label is None else str(label),
                color=use_col,
                linewidth=resolved_lw,
                linestyle=resolved_ls,
                marker=resolved_mk,
                markersize=resolved_ms,
                alpha=float(alpha),
                step=resolved_step,
                zorder=zorder,
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        has_stat_reduction = bool(means or medians) or any(
            v is not None and v is not False
            for v in (
                barstds,
                boxstds,
                shadestds,
                fadestds,
                barpctiles,
                boxpctiles,
                shadepctiles,
                fadepctiles,
            )
        )

        # Handle 2D y input directly (no data/hue)
        if data is None and hue is None and by is None and y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim == 2:
                y_2d = np.asarray(y_arr, dtype=np.float64)
                if x is None:
                    x_num = np.arange(y_2d.shape[0], dtype=np.float64)
                    x_cats, x_dt = None, False
                else:
                    x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                self._apply_auto_axis_types(x_cats, None, x_dt, False)

                if has_stat_reduction:
                    use_col = (
                        resolved_color
                        if resolved_color is not None
                        else (call_colors[0] if call_colors else self._handle.next_cycle_color(self._id))
                    )
                    center = self._draw_2d_stat_reduction(
                        x_num,
                        y_2d,
                        means=means,
                        medians=medians,
                        barstds=barstds,
                        boxstds=boxstds,
                        shadestds=shadestds,
                        fadestds=fadestds,
                        barpctiles=barpctiles,
                        boxpctiles=boxpctiles,
                        shadepctiles=shadepctiles,
                        fadepctiles=fadepctiles,
                        color=use_col,
                        alpha=float(alpha),
                        zorder=zorder,
                    )
                    self._handle.add_line(
                        self._id,
                        x_num,
                        center,
                        label=label if isinstance(label, str) or label is None else str(label),
                        color=use_col,
                        linewidth=resolved_lw,
                        linestyle=resolved_ls,
                        marker=resolved_mk,
                        markersize=resolved_ms,
                        alpha=float(alpha),
                        step=resolved_step,
                        zorder=zorder,
                    )
                else:
                    # Iterate columns of 2D y matching x length
                    mat = y_2d if y_2d.shape[0] == x_num.size else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
                    ncols = mat.shape[1]
                    lbls = (
                        list(label)
                        if isinstance(label, (list, tuple))
                        else [label if i == 0 else None for i in range(ncols)]
                    )
                    for col_idx in range(ncols):
                        col_color = (
                            resolved_color
                            if resolved_color is not None
                            else (call_colors[col_idx % len(call_colors)] if call_colors else None)
                        )
                        col_lbl = lbls[col_idx] if col_idx < len(lbls) else None
                        self._emit_line_or_negpos(
                            x_num,
                            mat[:, col_idx],
                            label=str(col_lbl) if col_lbl is not None else None,
                            color=col_color,
                            linewidth=resolved_lw,
                            linestyle=resolved_ls,
                            marker=resolved_mk,
                            markersize=resolved_ms,
                            alpha=float(alpha),
                            step=resolved_step,
                            zorder=zorder,
                            negpos=bool(negpos),
                            negcolor=negcolor,
                            poscolor=poscolor,
                        )
                self._maybe_add_guides(
                    None,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return self

        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        for idx, (hue_label, grp) in enumerate(groups):
            gx = grp["x"]
            gy = grp["y"]
            if gy is None:
                raise ValueError("plot() requires y data")
            if gx is None:
                gx = np.arange(len(gy), dtype=np.float64)
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

            grp_label = str(hue_label) if hue_label is not None else (
                label if isinstance(label, str) or label is None else str(label)
            )
            grp_color = (
                resolved_color
                if resolved_color is not None
                else (call_colors[idx % len(call_colors)] if call_colors else None)
            )
            self._emit_line_or_negpos(
                x_num,
                y_num,
                label=grp_label,
                color=grp_color,
                linewidth=resolved_lw,
                linestyle=resolved_ls,
                marker=resolved_mk,
                markersize=resolved_ms,
                alpha=float(alpha),
                step=resolved_step,
                zorder=zorder,
                negpos=bool(negpos),
                negcolor=negcolor,
                poscolor=poscolor,
            )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    line = plot

    def linex(self, y: Any, x: Any = None, **kwargs: Any) -> Axes:
        """Plot lines with swapped positional order `(y, x)` (or `(y,)` with `x = arange(len(y))`)."""
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.plot(x_arr, y, **kwargs)
        return self.plot(x, y, **kwargs)

    plotx = linex

    def semilogx(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        """Plot lines with a logarithmic X axis."""
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(base))
        return self

    def semilogy(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        """Plot lines with a logarithmic Y axis."""
        self.plot(*args, **kwargs)
        self.set_yscale("log", base=float(base))
        return self

    def loglog(
        self,
        *args: Any,
        basex: float | None = None,
        basey: float | None = None,
        base: float = 10.0,
        **kwargs: Any,
    ) -> Axes:
        """Plot lines with logarithmic X and Y axes."""
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(basex if basex is not None else base))
        self.set_yscale("log", base=float(basey if basey is not None else base))
        return self

    def scatter(
        self,
        x: Any = None,
        y: Any = None,
        s: Any = None,
        c: Any = None,
        *,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        marker: str | None = None,
        edgecolor: str | None = None,
        edgecolors: str | None = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        transform: Any = None,
        zorder: int | None = None,
        means: bool = False,
        medians: bool = False,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        fadestds: Any = None,
        barpctiles: Any = None,
        boxpctiles: Any = None,
        shadepctiles: Any = None,
        fadepctiles: Any = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        """Plot a 2D scatter plot, returning a `Mappable` if `c` maps numeric values to a colormap."""
        raw_cmap = cmap if cmap is not None else colormap
        resolved_ec = edgecolor if edgecolor is not None else edgecolors
        resolved_ew = edgewidth if edgewidth is not None else linewidths
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)

        c_values = None
        resolved_color = color
        if c is not None:
            if data is not None and isinstance(c, str):
                c_values = extract_1d_values(data=data, key_or_values=c)
            elif isinstance(c, str):
                resolved_color = c
            else:
                c_values = np.asarray(c, dtype=np.float64)

        def _scatter_mappable(vals: Any) -> Mappable:
            return self._resolve_2d_style(
                vals,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
                norm=norm,
                norm_kw=norm_kw,
                levels=levels,
                values_centers=values,
                discrete=discrete,
                vmin=vmin,
                vmax=vmax,
                vcenter=vcenter,
                robust=robust,
                symmetric=symmetric,
                positive=positive,
                negative=negative,
                nozero=nozero,
                extend=extend,
                default_discrete=False,
            )

        if _is_wcs_transform(transform) or _is_skycoord(x):
            tx = transform if transform is not None else (self._wcs_frame or "world")
            gx_pix, gy_pix = transform_xy_for_wcs(self, x, y, tx)
            mappable: Mappable | None = None
            if c_values is not None:
                mappable = _scatter_mappable(c_values)
                use_cmap: str | None = mappable.colormap
                use_vmin: float | None = mappable.vmin
                use_vmax: float | None = mappable.vmax
            else:
                use_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw) if (raw_cmap is not None or cmap_kw) else None
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
            use_col = (
                    resolved_color
                    if resolved_color is not None
                    else (call_colors[0] if call_colors else self._handle.next_cycle_color(self._id))
                )
            self._handle.add_scatter(
                self._id,
                gx_pix,
                gy_pix,
                sizes=s,
                color=use_col,
                c_values=c_values,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=float(alpha),
                label=label,
                zorder=zorder,
            )
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return mappable if mappable is not None else self

        has_stat_reduction = bool(means or medians) or any(
            v is not None and v is not False
            for v in (
                barstds,
                boxstds,
                shadestds,
                fadestds,
                barpctiles,
                boxpctiles,
                shadepctiles,
                fadepctiles,
            )
        )
        if has_stat_reduction and data is None and hue is None and by is None and y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim == 2:
                y_2d = np.asarray(y_arr, dtype=np.float64)
                if x is None:
                    x_num = np.arange(y_2d.shape[0], dtype=np.float64)
                    x_cats, x_dt = None, False
                else:
                    x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                self._apply_auto_axis_types(x_cats, None, x_dt, False)
                use_col = (
                    resolved_color
                    if resolved_color is not None
                    else (call_colors[0] if call_colors else self._handle.next_cycle_color(self._id))
                )
                center = self._draw_2d_stat_reduction(
                    x_num,
                    y_2d,
                    means=means,
                    medians=medians,
                    barstds=barstds,
                    boxstds=boxstds,
                    shadestds=shadestds,
                    fadestds=fadestds,
                    barpctiles=barpctiles,
                    boxpctiles=boxpctiles,
                    shadepctiles=shadepctiles,
                    fadepctiles=fadepctiles,
                    color=use_col,
                    alpha=float(alpha),
                    zorder=zorder,
                )
                self._handle.add_scatter(
                    self._id,
                    x_num,
                    center,
                    sizes=s,
                    color=use_col,
                    c_values=None,
                    colormap=None,
                    vmin=None,
                    vmax=None,
                    marker=marker,
                    edgecolor=resolved_ec,
                    edgewidth=resolved_ew,
                    alpha=float(alpha),
                    label=label,
                    zorder=zorder,
                )
                self._maybe_add_guides(
                    None,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return self

        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        mappable = None

        if c_values is not None and (hue is not None or by is not None):
            hue_key = hue if hue is not None else by
            hue_arr = extract_1d_values(data=data, key_or_values=hue_key)
            hue_list = hue_arr.tolist()
            hue_levels = list(dict.fromkeys(hue_list))
            c_slices = [
                c_values[np.array([v == lvl for v in hue_list], dtype=bool)]
                for lvl in hue_levels
            ]
        else:
            c_slices = [c_values] * len(groups)

        for idx, ((hue_label, grp), grp_c) in enumerate(zip(groups, c_slices)):
            gx = grp["x"]
            gy = grp["y"]
            if gx is None or gy is None:
                raise ValueError("scatter() requires both x and y data")
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

            grp_label = str(hue_label) if hue_label is not None else label
            grp_color = (
                resolved_color
                if resolved_color is not None
                else (call_colors[idx % len(call_colors)] if call_colors else None)
            )
            if grp_c is not None:
                mappable = _scatter_mappable(grp_c)
                use_cmap = mappable.colormap
                use_vmin = mappable.vmin
                use_vmax = mappable.vmax
            else:
                use_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw) if (raw_cmap is not None or cmap_kw) else None
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)

            self._handle.add_scatter(
                self._id,
                x_num,
                y_num,
                sizes=s,
                color=grp_color,
                c_values=grp_c,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=float(alpha),
                label=grp_label,
                zorder=zorder,
            )

        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable if mappable is not None else self

    def scatterx(self, y: Any, x: Any = None, **kwargs: Any) -> Mappable | Axes:
        """Plot a 2D scatter plot with swapped positional order `(y, x)` (or `(y,)` with `x = arange(len(y))`)."""
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.scatter(x_arr, y, **kwargs)
        return self.scatter(x, y, **kwargs)

    def _bar_impl(
        self,
        pos_arg: Any,
        val_arg: Any,
        width: float,
        bottom: Any,
        horizontal: bool,
        data: Any,
        hue: Any,
        by: Any,
        color: str | None,
        edgecolor: str | None,
        edgewidth: float | None,
        alpha: float,
        label: Any,
        tick_label: list[str] | None,
        zorder: int | None,
        hatch: str | None = None,
        stacked: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        call_colors: list[str] | None = None,
    ) -> Axes:
        groups = extract_grouped_hue(data=data, x=pos_arg, y=val_arg, hue=hue, by=by)
        has_hue = (hue is not None) or (by is not None)

        if has_hue and len(groups) > 0:
            raw_pos, _ = extract_xy(data=data, x=pos_arg, y=val_arg)
            if raw_pos is None:
                raise ValueError("bar() requires position coordinates when using hue/by")
            is_cat = is_categorical_array(raw_pos)
            ordered_cats: list[str] | None = None
            if is_cat:
                _, ordered_cats = encode_categories_with_order(raw_pos)
                base_positions = list(range(len(ordered_cats)))
                if horizontal:
                    self._handle.format_axes(
                        self._id,
                        yticks=base_positions,
                        yticklabels=ordered_cats,
                    )
                else:
                    self._handle.format_axes(
                        self._id,
                        xticks=base_positions,
                        xticklabels=ordered_cats,
                    )

            if stacked:
                pos_accum: dict[float, float] = {}
                neg_accum: dict[float, float] = {}
                for idx, (hue_label, grp) in enumerate(groups):
                    gx = grp["x"]
                    gy = grp["y"]
                    if gx is None or gy is None:
                        raise ValueError("bar() requires both category/position and height/width data")
                    if is_cat:
                        pos_num, _ = encode_categories_with_order(gx, ordered_cats)
                    else:
                        pos_num, _, _ = to_numeric_or_categorical(gx)
                    pos_arr = np.asarray(pos_num, dtype=np.float64)
                    val_num, _, _ = to_numeric_or_categorical(gy)
                    base_arr = (
                        np.zeros(val_num.size, dtype=np.float64)
                        if bottom is None
                        else np.broadcast_to(np.asarray(bottom, dtype=np.float64), val_num.shape).copy()
                    )
                    grp_bottoms = np.empty(val_num.size, dtype=np.float64)
                    for i in range(val_num.size):
                        pk = float(pos_arr[i])
                        vi = float(val_num[i])
                        if vi >= 0.0:
                            cur = pos_accum.get(pk, float(base_arr[i]))
                            grp_bottoms[i] = cur
                            pos_accum[pk] = cur + vi
                        else:
                            cur = neg_accum.get(pk, float(base_arr[i]))
                            grp_bottoms[i] = cur
                            neg_accum[pk] = cur + vi
                    grp_col = (
                        color
                        if color is not None
                        else (call_colors[idx % len(call_colors)] if call_colors else None)
                    )
                    self._handle.add_bar(
                        self._id,
                        pos_arr,
                        val_num,
                        width=float(width),
                        bottoms=grp_bottoms,
                        horizontal=horizontal,
                        color=grp_col,
                        edgecolor=edgecolor,
                        edgewidth=edgewidth,
                        alpha=float(alpha),
                        label=str(hue_label) if hue_label is not None else (
                            label if isinstance(label, str) or label is None else str(label)
                        ),
                        category_labels=None,
                        zorder=zorder,
                        hatch=hatch,
                    )
                return self

            offsets, dodged_w = compute_dodged_offsets(len(groups), float(width))
            for idx, (hue_label, grp) in enumerate(groups):
                gx = grp["x"]
                gy = grp["y"]
                if gx is None or gy is None:
                    raise ValueError("bar() requires both category/position and height/width data")
                if is_cat:
                    pos_num, _ = encode_categories_with_order(gx, ordered_cats)
                else:
                    pos_num, _, _ = to_numeric_or_categorical(gx)
                pos_dodged = np.asarray(pos_num, dtype=np.float64) + offsets[idx]
                val_num, _, _ = to_numeric_or_categorical(gy)
                grp_col = (
                    color
                    if color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                self._handle.add_bar(
                    self._id,
                    pos_dodged,
                    val_num,
                    width=dodged_w,
                    bottoms=bottom,
                    horizontal=horizontal,
                    color=grp_col,
                    edgecolor=edgecolor,
                    edgewidth=edgewidth,
                    alpha=float(alpha),
                    label=str(hue_label) if hue_label is not None else (
                        label if isinstance(label, str) or label is None else str(label)
                    ),
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )
            return self

        # Handle 2D val_arg directly (no data/hue)
        if data is None and val_arg is not None:
            val_raw = np.asarray(val_arg)
            if val_raw.ndim == 2:
                mat = np.asarray(val_raw, dtype=np.float64)
                nrows, ncols = mat.shape
                if pos_arg is None:
                    pos_num = np.arange(nrows, dtype=np.float64)
                    cats, pos_dt = None, False
                else:
                    pos_num, cats, pos_dt = to_numeric_or_categorical(pos_arg)
                final_cats = tick_label if tick_label is not None else cats
                if horizontal:
                    self._apply_auto_axis_types(None, final_cats, False, pos_dt)
                else:
                    self._apply_auto_axis_types(final_cats, None, pos_dt, False)
                lbls = (
                    list(label)
                    if isinstance(label, (list, tuple))
                    else [label if i == 0 else None for i in range(ncols)]
                )
                if stacked:
                    base_init = (
                        np.zeros(nrows, dtype=np.float64)
                        if bottom is None
                        else np.broadcast_to(np.asarray(bottom, dtype=np.float64), (nrows,)).copy()
                    )
                    pos_cum = base_init.copy()
                    neg_cum = base_init.copy()
                    for j in range(ncols):
                        col_vals = mat[:, j]
                        col_bottoms = np.where(col_vals >= 0.0, pos_cum, neg_cum)
                        pos_cum = np.where(col_vals >= 0.0, pos_cum + col_vals, pos_cum)
                        neg_cum = np.where(col_vals < 0.0, neg_cum + col_vals, neg_cum)
                        col_col = (
                            color
                            if color is not None
                            else (call_colors[j % len(call_colors)] if call_colors else None)
                        )
                        col_lbl = lbls[j] if j < len(lbls) else None
                        self._handle.add_bar(
                            self._id,
                            pos_num,
                            col_vals,
                            width=float(width),
                            bottoms=col_bottoms,
                            horizontal=horizontal,
                            color=col_col,
                            edgecolor=edgecolor,
                            edgewidth=edgewidth,
                            alpha=float(alpha),
                            label=str(col_lbl) if col_lbl is not None else None,
                            category_labels=final_cats if j == 0 else None,
                            zorder=zorder,
                            hatch=hatch,
                        )
                else:
                    offsets, dodged_w = compute_dodged_offsets(ncols, float(width))
                    for j in range(ncols):
                        col_col = (
                            color
                            if color is not None
                            else (call_colors[j % len(call_colors)] if call_colors else None)
                        )
                        col_lbl = lbls[j] if j < len(lbls) else None
                        self._handle.add_bar(
                            self._id,
                            np.asarray(pos_num, dtype=np.float64) + offsets[j],
                            mat[:, j],
                            width=dodged_w,
                            bottoms=bottom,
                            horizontal=horizontal,
                            color=col_col,
                            edgecolor=edgecolor,
                            edgewidth=edgewidth,
                            alpha=float(alpha),
                            label=str(col_lbl) if col_lbl is not None else None,
                            category_labels=None,
                            zorder=zorder,
                            hatch=hatch,
                        )
                return self

        gx, gy = extract_xy(data=data, x=pos_arg, y=val_arg)
        if gy is None:
            raise ValueError("bar() requires bar values")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        pos_num, cats, pos_dt = to_numeric_or_categorical(gx)
        val_num, _, val_dt = to_numeric_or_categorical(gy)
        final_cats = tick_label if tick_label is not None else cats
        if horizontal:
            self._apply_auto_axis_types(None, final_cats, val_dt, pos_dt)
        else:
            self._apply_auto_axis_types(final_cats, None, pos_dt, val_dt)

        if negpos:
            pos_col = poscolor if poscolor is not None else "#d62728"
            neg_col = negcolor if negcolor is not None else "#1f77b4"
            pos_arr = np.asarray(pos_num, dtype=np.float64)
            val_arr = np.asarray(val_num, dtype=np.float64)
            bot_arr = (
                None
                if bottom is None
                else np.broadcast_to(np.asarray(bottom, dtype=np.float64), val_arr.shape)
            )
            pos_mask = val_arr >= 0.0
            neg_mask = val_arr < 0.0
            if np.any(pos_mask):
                self._handle.add_bar(
                    self._id,
                    pos_arr[pos_mask],
                    val_arr[pos_mask],
                    width=float(width),
                    bottoms=bot_arr[pos_mask] if bot_arr is not None else None,
                    horizontal=horizontal,
                    color=pos_col,
                    edgecolor=edgecolor,
                    edgewidth=edgewidth,
                    alpha=float(alpha),
                    label=label if isinstance(label, str) or label is None else str(label),
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )
            if np.any(neg_mask):
                self._handle.add_bar(
                    self._id,
                    pos_arr[neg_mask],
                    val_arr[neg_mask],
                    width=float(width),
                    bottoms=bot_arr[neg_mask] if bot_arr is not None else None,
                    horizontal=horizontal,
                    color=neg_col,
                    edgecolor=edgecolor,
                    edgewidth=edgewidth,
                    alpha=float(alpha),
                    label=None if np.any(pos_mask) else (
                        label if isinstance(label, str) or label is None else str(label)
                    ),
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )
            return self

        use_col = color if color is not None else (call_colors[0] if call_colors else None)
        self._handle.add_bar(
            self._id,
            pos_num,
            val_num,
            width=float(width),
            bottoms=bottom,
            horizontal=horizontal,
            color=use_col,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
            alpha=float(alpha),
            label=label if isinstance(label, str) or label is None else str(label),
            category_labels=final_cats,
            zorder=zorder,
            hatch=hatch,
        )
        return self

    def _draw_bar_errorbars(
        self,
        pos_arg: Any,
        val_arg: Any,
        bottom: Any,
        err: Any,
        horizontal: bool,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
    ) -> None:
        if err is None:
            return
        gx, gy = extract_xy(data=None, x=pos_arg, y=val_arg)
        if gy is None:
            return
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        pos_num, _, _ = to_numeric_or_categorical(gx)
        val_num, _, _ = to_numeric_or_categorical(gy)
        base = np.zeros_like(val_num, dtype=np.float64) if bottom is None else np.broadcast_to(
            np.asarray(bottom, dtype=np.float64), val_num.shape
        )
        tops = base + val_num
        err_arr = np.asarray(err, dtype=np.float64)
        if err_arr.ndim == 2 and err_arr.shape[0] == 2:
            lo = tops - err_arr[0]
            hi = tops + err_arr[1]
        else:
            eb = np.broadcast_to(err_arr.ravel(), val_num.shape)
            lo = tops - eb
            hi = tops + eb
        if horizontal:
            stem_t = max(1e-4, 0.028 * float(width) if "width" in locals() else 0.015)
            for p_i, lo_i, hi_i in zip(pos_num, lo, hi):
                if np.isfinite(p_i) and np.isfinite(lo_i) and np.isfinite(hi_i):
                    self.add_rect(
                        float(lo_i),
                        float(p_i) - 0.5 * stem_t,
                        max(1e-9, float(hi_i - lo_i)),
                        stem_t,
                        facecolor=ecolor,
                        edgecolor=ecolor,
                        edgewidth=0.0,
                        alpha=1.0,
                    )
        else:
            stem_w = max(1e-4, 0.028)
            for p_i, lo_i, hi_i in zip(pos_num, lo, hi):
                if np.isfinite(p_i) and np.isfinite(lo_i) and np.isfinite(hi_i):
                    self.add_rect(
                        float(p_i) - 0.5 * stem_w,
                        float(lo_i),
                        stem_w,
                        max(1e-9, float(hi_i - lo_i)),
                        facecolor=ecolor,
                        edgecolor=ecolor,
                        edgewidth=0.0,
                        alpha=1.0,
                    )

    def bar(
        self,
        x: Any = None,
        height: Any = None,
        width: float = 0.8,
        bottom: Any = None,
        *,
        y: Any = None,
        yerr: Any = None,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        label: Any = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
        hatch: str | None = None,
        stacked: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw vertical bars, optionally dodged/stacked by `hue`/`by` or 2D columns, with `negpos` and `yerr`."""
        val_arg = height if height is not None else y
        ew = edgewidth if edgewidth is not None else linewidth
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        self._bar_impl(
            pos_arg=x,
            val_arg=val_arg,
            width=width,
            bottom=bottom,
            horizontal=False,
            data=data,
            hue=hue,
            by=by,
            color=color,
            edgecolor=edgecolor,
            edgewidth=ew,
            alpha=alpha,
            label=label,
            tick_label=tick_label,
            zorder=zorder,
            hatch=hatch,
            stacked=bool(stacked),
            negpos=bool(negpos),
            negcolor=negcolor,
            poscolor=poscolor,
            call_colors=call_colors,
        )
        if yerr is not None and hue is None and by is None and data is None:
            self._draw_bar_errorbars(x, val_arg, bottom, yerr, horizontal=False, ecolor=ecolor, elinewidth=elinewidth)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def barh(
        self,
        y: Any = None,
        width: Any = None,
        height: float = 0.8,
        left: Any = None,
        *,
        x: Any = None,
        xerr: Any = None,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        label: Any = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
        hatch: str | None = None,
        stacked: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw horizontal bars, optionally dodged/stacked by `hue`/`by` or 2D columns, with `negpos` and `xerr`."""
        val_arg = width if width is not None else x
        ew = edgewidth if edgewidth is not None else linewidth
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        self._bar_impl(
            pos_arg=y,
            val_arg=val_arg,
            width=height,
            bottom=left,
            horizontal=True,
            data=data,
            hue=hue,
            by=by,
            color=color,
            edgecolor=edgecolor,
            edgewidth=ew,
            alpha=alpha,
            label=label,
            tick_label=tick_label,
            zorder=zorder,
            hatch=hatch,
            stacked=bool(stacked),
            negpos=bool(negpos),
            negcolor=negcolor,
            poscolor=poscolor,
            call_colors=call_colors,
        )
        if xerr is not None and hue is None and by is None and data is None:
            self._draw_bar_errorbars(y, val_arg, left, xerr, horizontal=True, ecolor=ecolor, elinewidth=elinewidth)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def hist(
        self,
        x: Any = None,
        bins: int | None = None,
        range: tuple[float, float] | None = None,
        density: bool = False,
        cumulative: bool = False,
        orientation: str = "vertical",
        *,
        horizontal: bool | None = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        ec: str | None = None,
        alpha: float = 0.85,
        label: Any = None,
        zorder: int | None = None,
        hatch: str | None = None,
        stacked: bool = False,
        stack: bool | None = None,
        fill: bool = True,
        histtype: str | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a histogram, supporting `data=` + `hue=`/`by=`, multiple sequences, `stacked=True`, `fill=False`, `histtype=`, and `cycle=`."""
        import builtins as _builtins

        eff_ht = str(histtype).strip().lower() if histtype is not None else None
        eff_stacked = (bool(stack) if stack is not None else bool(stacked)) or (eff_ht == "barstacked")
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_alpha = float(alpha)
        bins_arg: Any = (
            int(bins)
            if isinstance(bins, (int, np.integer))
            else (10 if bins is None else bins)
        )
        is_horiz = (
            bool(horizontal)
            if horizontal is not None
            else str(orientation).strip().lower().startswith("h")
        )
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)

        def _emit_step_hist(series_list: list[np.ndarray], series_labels: list[str | None]) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            total_area = (
                float(all_vals.size) * bin_w
                if density and all_vals.size > 0 and bin_w > 0.0
                else 1.0
            )
            default_cycle = Cycle(rc["cycle"])
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                counts, _ = np.histogram(v_arr[np.isfinite(v_arr)], bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and total_area > 0.0:
                    vals_f = vals_f / total_area
                s_col = (
                    eff_ec
                    if eff_ec is not None
                    else (
                        color
                        if color is not None
                        else (
                            call_colors[idx % len(call_colors)]
                            if call_colors
                            else default_cycle.color_at(idx)
                        )
                    )
                )
                self.stairs(
                    vals_f,
                    edges,
                    orientation="horizontal" if is_horiz else "vertical",
                    baseline=0.0,
                    fill=False,
                    color=s_col,
                    linewidth=1.1,
                    alpha=eff_alpha,
                    label=lbl,
                    zorder=zorder,
                )

        def _emit_stacked_hist(series_list: list[np.ndarray], series_labels: list[str | None]) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            total_area = float(all_vals.size) * bin_w if density and all_vals.size > 0 and bin_w > 0.0 else 1.0
            cum_bottom = np.zeros(centers.size, dtype=np.float64)
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                counts, _ = np.histogram(v_arr[np.isfinite(v_arr)], bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and total_area > 0.0:
                    vals_f = vals_f / total_area
                s_col = (
                    color
                    if color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                self._handle.add_bar(
                    self._id,
                    centers,
                    vals_f,
                    width=bin_w,
                    bottoms=cum_bottom.copy(),
                    horizontal=is_horiz,
                    color=s_col,
                    edgecolor=eff_ec,
                    edgewidth=None,
                    alpha=eff_alpha,
                    label=lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )
                cum_bottom = cum_bottom + vals_f

        def _emit_multi_bar_hist(
            series_list: list[np.ndarray],
            series_labels: list[str | None],
            *,
            dodged: bool,
        ) -> None:
            finite_parts = [v[np.isfinite(v)] for v in series_list if v.size > 0]
            if not finite_parts:
                return
            all_vals = np.concatenate(finite_parts)
            edges = np.histogram_bin_edges(all_vals, bins=bins_arg, range=range)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = float(np.mean(np.diff(edges))) if edges.size >= 2 else 1.0
            if dodged:
                offsets, bar_w = compute_dodged_offsets(len(series_list), bin_w * 0.85)
            else:
                offsets = [0.0] * len(series_list)
                bar_w = bin_w
            for idx, (v_arr, lbl) in enumerate(zip(series_list, series_labels)):
                v_fin = v_arr[np.isfinite(v_arr)]
                counts, _ = np.histogram(v_fin, bins=edges)
                vals_f = counts.astype(np.float64)
                if cumulative:
                    vals_f = np.cumsum(vals_f)
                if density and v_fin.size > 0 and bin_w > 0.0:
                    vals_f = vals_f / (float(v_fin.size) * bin_w)
                s_col = (
                    color
                    if color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                self._handle.add_bar(
                    self._id,
                    centers + offsets[idx],
                    vals_f,
                    width=bar_w,
                    bottoms=None,
                    horizontal=is_horiz,
                    color=s_col,
                    edgecolor=eff_ec,
                    edgewidth=None,
                    alpha=eff_alpha,
                    label=lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=hatch,
                )

        if hue is not None or by is not None:
            groups = extract_grouped_hue(data=data, x=x, hue=hue, by=by)
            if eff_stacked:
                s_list: list[np.ndarray] = []
                s_lbls: list[str | None] = []
                for hue_label, grp in groups:
                    vals = grp["x"]
                    if vals is None:
                        raise ValueError("hist() requires values")
                    v_num, _, _ = to_numeric_or_categorical(vals)
                    s_list.append(np.asarray(v_num, dtype=np.float64))
                    s_lbls.append(str(hue_label) if hue_label is not None else (
                        label if isinstance(label, str) or label is None else str(label)
                    ))
                _emit_stacked_hist(s_list, s_lbls)
            else:
                for idx, (hue_label, grp) in enumerate(groups):
                    vals = grp["x"]
                    if vals is None:
                        raise ValueError("hist() requires values")
                    v_num, _, _ = to_numeric_or_categorical(vals)
                    s_col = (
                        color
                        if color is not None
                        else (call_colors[idx % len(call_colors)] if call_colors else None)
                    )
                    self._handle.add_histogram(
                        self._id,
                        v_num,
                        bins=bins,
                        range=range,
                        density=bool(density),
                        cumulative=bool(cumulative),
                        horizontal=is_horiz,
                        color=s_col,
                        edgecolor=eff_ec,
                        alpha=eff_alpha,
                        label=str(hue_label) if hue_label is not None else (
                            label if isinstance(label, str) or label is None else str(label)
                        ),
                        zorder=zorder,
                        hatch=hatch,
                    )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        if data is None and is_sequence_of_sequences(x):
            seq = (
                list(x)
                if not isinstance(x, np.ndarray)
                else [x[:, i] for i in _builtins.range(x.shape[1])]
            )
            labels_seq = (
                [str(l) if l is not None else None for l in label]
                if isinstance(label, (list, tuple))
                else [label if isinstance(label, str) or label is None else str(label)] * len(seq)
            )
            s_list = [np.asarray(to_numeric_or_categorical(arr)[0], dtype=np.float64) for arr in seq]
            if not fill or eff_ht == "step":
                _emit_step_hist(s_list, labels_seq)
            elif eff_stacked:
                _emit_stacked_hist(s_list, labels_seq)
            else:
                use_dodged = (eff_ht == "bar") or (eff_ht is None and eff_alpha >= 0.8)
                _emit_multi_bar_hist(s_list, labels_seq, dodged=use_dodged)
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        vals = extract_1d_values(data=data, key_or_values=x)
        v_num, _, _ = to_numeric_or_categorical(vals)
        if not fill:
            _emit_step_hist(
                [np.asarray(v_num, dtype=np.float64)],
                [label if isinstance(label, str) or label is None else str(label)],
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self
        use_col = color if color is not None else (call_colors[0] if call_colors else None)
        self._handle.add_histogram(
            self._id,
            v_num,
            bins=bins,
            range=range,
            density=bool(density),
            cumulative=bool(cumulative),
            horizontal=is_horiz,
            color=use_col,
            edgecolor=eff_ec,
            alpha=eff_alpha,
            label=label if isinstance(label, str) or label is None else str(label),
            zorder=zorder,
            hatch=hatch,
        )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def histh(self, x: Any = None, **kwargs: Any) -> Axes:
        """Draw a horizontal histogram."""
        kwargs.pop("orientation", None)
        kwargs.pop("horizontal", None)
        return self.hist(x, orientation="horizontal", **kwargs)

    def _dist_plot_impl(
        self,
        kind: str,
        dataset: Any,
        positions: Any,
        width: float,
        horizontal: bool,
        data: Any,
        x: Any,
        y: Any,
        hue: Any,
        by: Any,
        color: str | None,
        edgecolor: str | None,
        alpha: float,
        label: str | None,
        labels: list[str] | None,
        zorder: int | None,
        extra_kwargs: dict[str, Any],
        call_colors: list[str] | None = None,
    ) -> Axes:
        add_fn = (
            self._handle.add_boxplot
            if kind == "box"
            else self._handle.add_violinplot
        )
        cycle_items = bool(extra_kwargs.get("_cycle_items", False))
        clean_extra = {k: v for k, v in extra_kwargs.items() if not k.startswith("_")}
        has_hue = (hue is not None) or (by is not None)

        if data is not None or has_hue:
            val_col = y if y is not None else dataset
            cat_col = x
            if cat_col is not None and has_hue:
                groups = extract_grouped_hue(data=data, x=cat_col, y=val_col, hue=hue, by=by)
                raw_x, _ = extract_xy(data=data, x=cat_col, y=val_col)
                if raw_x is None:
                    raise ValueError("x categories required when grouping with hue")
                _, ordered_cats = encode_categories_with_order(raw_x)
                base_positions = [float(i + 1) for i in range(len(ordered_cats))]
                offsets, dodged_w = compute_dodged_offsets(len(groups), float(width))

                for h_idx, (hue_label, grp) in enumerate(groups):
                    gx = grp["x"]
                    gy = grp["y"]
                    if gx is None or gy is None:
                        continue
                    gx_str = [str(v) for v in gx.tolist()]
                    sub_groups: list[np.ndarray] = []
                    sub_pos: list[float] = []
                    for c_idx, cat_name in enumerate(ordered_cats):
                        mask = np.array([v == cat_name for v in gx_str], dtype=bool)
                        vals = gy[mask]
                        if vals.size > 0:
                            v_num, _, _ = to_numeric_or_categorical(vals)
                            sub_groups.append(v_num)
                            sub_pos.append(base_positions[c_idx] + offsets[h_idx])
                    if sub_groups:
                        grp_col = (
                            color[h_idx % len(color)]
                            if isinstance(color, (list, tuple))
                            else (
                                color
                                if color is not None
                                else (call_colors[h_idx % len(call_colors)] if call_colors else None)
                            )
                        )
                        add_fn(
                            self._id,
                            sub_groups,
                            positions=sub_pos,
                            width=dodged_w,
                            horizontal=horizontal,
                            color=grp_col,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=str(hue_label) if hue_label is not None else label,
                            zorder=zorder,
                            **clean_extra,
                        )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=base_positions, yticklabels=ordered_cats
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=base_positions, xticklabels=ordered_cats
                    )
                return self

            if has_hue:
                groups = extract_grouped_hue(data=data, x=val_col, hue=hue, by=by)
                grp_arrays = []
                grp_labels = []
                for hue_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(hue_label))
                pos = (
                    positions
                    if positions is not None
                    else [float(i + 1) for i in range(len(grp_arrays))]
                )
                if (call_colors or len(grp_arrays) > 1) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(zip(grp_arrays, pos, grp_labels)):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)] if call_colors else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(self._id, yticks=pos, yticklabels=grp_labels)
                else:
                    self._handle.format_axes(self._id, xticks=pos, xticklabels=grp_labels)
                return self

            if cat_col is not None and val_col is not None:
                groups = extract_grouped_hue(data=data, x=val_col, hue=cat_col)
                grp_arrays = []
                grp_labels = []
                for cat_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(cat_label))
                pos = (
                    positions
                    if positions is not None
                    else [float(i + 1) for i in range(len(grp_arrays))]
                )
                if (call_colors or (kind == "violin" or cycle_items)) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(zip(grp_arrays, pos, grp_labels)):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)] if call_colors else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(self._id, yticks=pos, yticklabels=grp_labels)
                else:
                    self._handle.format_axes(self._id, xticks=pos, xticklabels=grp_labels)
                return self

        # Direct arrays / sequence of arrays
        if dataset is None:
            raise ValueError("dataset or data= must be provided")
        if isinstance(dataset, np.ndarray) and dataset.ndim == 2:
            raw_groups = [dataset[:, i] for i in range(dataset.shape[1])]
        elif is_sequence_of_sequences(dataset):
            raw_groups = [np.asarray(g, dtype=np.float64) for g in dataset]
        else:
            raw_groups = [np.asarray(dataset, dtype=np.float64)]

        pos_list = (
            list(positions)
            if positions is not None
            else [float(i + 1) for i in range(len(raw_groups))]
        )
        per_item_colors: list[str] | None = None
        cycle_each_item = False
        if isinstance(color, (list, tuple)):
            per_item_colors = [str(c) for c in color]
        elif call_colors and color is None:
            per_item_colors = list(call_colors)
        elif color is None and len(raw_groups) > 1 and (
            kind == "violin" or cycle_items
        ):
            cycle_each_item = True

        if per_item_colors is not None or cycle_each_item:
            for idx, (arr, p_i) in enumerate(zip(raw_groups, pos_list)):
                glbl = labels[idx] if (labels and idx < len(labels)) else (label if idx == 0 else None)
                item_col = (
                    per_item_colors[idx % len(per_item_colors)]
                    if per_item_colors is not None
                    else None
                )
                add_fn(
                    self._id,
                    [arr],
                    positions=[p_i],
                    width=float(width),
                    horizontal=horizontal,
                    color=item_col,
                    edgecolor=edgecolor,
                    alpha=float(alpha),
                    label=glbl,
                    zorder=zorder,
                    **clean_extra,
                )
        else:
            add_fn(
                self._id,
                raw_groups,
                positions=pos_list,
                width=float(width),
                horizontal=horizontal,
                color=color,
                edgecolor=edgecolor,
                alpha=float(alpha),
                label=label,
                labels=labels,
                zorder=zorder,
                **clean_extra,
            )
        if labels:
            if horizontal:
                self._handle.format_axes(self._id, yticks=pos_list, yticklabels=list(labels))
            else:
                self._handle.format_axes(self._id, xticks=pos_list, xticklabels=list(labels))
        return self

    def boxplot(
        self,
        x: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        showfliers: bool = True,
        show_fliers: bool | None = None,
        showmeans: bool = False,
        show_means: bool | None = None,
        fill: bool | None = None,
        data: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fillcolor: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        edgecolor: str | None = None,
        alpha: float = 0.8,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        hatch: str | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a box-and-whisker plot, supporting `data=` + `hue=`/`by=` dodged grouping, `fill=`, `fillcolor=`, and per-box color cycling."""
        w = width if width is not None else (widths if widths is not None else 0.5)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        sf = show_fliers if show_fliers is not None else showfliers
        sm = show_means if show_means is not None else showmeans
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )
        # Match UltraPlot: default `fill=None` fills white/unfilled boxes unless
        # `fill=True`, `color`/`fillcolor`/`facecolor`, `cycle`, or `hue`/`by` is passed.
        eff_fill = (
            bool(fill)
            if fill is not None
            else (
                eff_color is not None
                or call_colors is not None
                or hue is not None
                or by is not None
            )
        )
        if not eff_fill and eff_color is None:
            eff_color = "#FFFFFF"
            eff_alpha = 1.0
        else:
            eff_alpha = float(alpha)

        if y is not None:
            dataset = None
            x_col = x
            y_col = y
        elif data is not None and isinstance(x, str):
            dataset = None
            x_col = None
            y_col = x
        else:
            dataset = x if data is None else None
            x_col = None
            y_col = None

        return self._dist_plot_impl(
            kind="box",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x_col,
            y=y_col,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=eff_alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={
                "show_fliers": bool(sf),
                "show_means": bool(sm),
                "hatch": hatch,
                "_cycle_items": bool(eff_fill),
            },
            call_colors=call_colors,
        )

    box = boxplot

    def boxh(self, data: Any = None, *args: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal box-and-whisker plot."""
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.boxplot(*args, data=data, vert=False, **kwargs)
        return self.boxplot(data, *args, vert=False, **kwargs)

    boxploth = boxh

    def violinplot(
        self,
        dataset: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        showmedians: bool = True,
        show_median: bool | None = None,
        show_box: bool = True,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fillcolor: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        edgecolor: str | None = None,
        alpha: float = 0.75,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Draw a KDE violin plot, supporting `data=` + `hue=`/`by=` dodged grouping and per-violin color cycling."""
        w = width if width is not None else (widths if widths is not None else 0.7)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        smed = show_median if show_median is not None else showmedians
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )

        return self._dist_plot_impl(
            kind="violin",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={"show_box": bool(show_box), "show_median": bool(smed)},
            call_colors=call_colors,
        )

    violin = violinplot

    def violinh(self, data: Any = None, *args: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal KDE violin plot."""
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.violinplot(*args, data=data, vert=False, **kwargs)
        return self.violinplot(data, *args, vert=False, **kwargs)

    violinploth = violinh

    def fill_between(
        self,
        x: Any,
        y1: Any = None,
        y2: Any = 0.0,
        *,
        where: Any = None,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        stack: bool = False,
        stacked: bool = False,
        data: Any = None,
        color: Any = None,
        colors: Any = None,
        alpha: float = 0.35,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        label: Any = None,
        labels: Sequence[str] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        zorder: int | None = None,
        hatch: str | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Fill the area between curves `(x, y1)` and `(x, y2)`, supporting 2D `stack=True`, `where=`, `negpos=True`, and guide kwargs."""
        raw_y1 = y1
        if y1 is None and data is None:
            raw_y1 = x
            y_probe = np.asarray(raw_y1)
            n_x = y_probe.shape[0] if y_probe.ndim >= 1 else 1
            x = np.arange(n_x, dtype=np.float64)

        ew = edgewidth if edgewidth is not None else linewidth
        is_stacked = bool(stack or stacked)
        eff_label = labels if labels is not None else label
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        if call_colors is None and colors is not None:
            if isinstance(colors, str):
                call_colors = [colors]
            elif isinstance(colors, Sequence):
                call_colors = [str(c) for c in colors]
        if call_colors is None and isinstance(color, (list, tuple)):
            call_colors = [str(c) for c in color]

        if data is None and raw_y1 is not None:
            y1_probe = np.asarray(raw_y1)
            if y1_probe.ndim == 2:
                y_2d = np.asarray(y1_probe, dtype=np.float64)
                x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                self._apply_auto_axis_types(x_cats, None, x_dt, False)
                mat = (
                    y_2d
                    if y_2d.shape[0] == x_num.size
                    else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
                )
                n_cols = mat.shape[1]
                if isinstance(eff_label, (list, tuple)):
                    col_labels = [str(l) if l is not None else None for l in eff_label]
                elif hasattr(raw_y1, "columns") and eff_label is None:
                    col_labels = [str(c) for c in raw_y1.columns]
                else:
                    col_labels = [
                        str(eff_label) if (eff_label is not None and i == 0) else None
                        for i in range(n_cols)
                    ]

                if np.isscalar(y2):
                    base = np.full(x_num.size, float(y2), dtype=np.float64)
                else:
                    y2_num, _, _ = to_numeric_or_categorical(y2)
                    base = np.broadcast_to(
                        np.asarray(y2_num, dtype=np.float64), (x_num.size,)
                    ).copy()

                cum = base.copy()
                single_color = color if isinstance(color, str) else None
                for col_idx in range(n_cols):
                    col_vals = mat[:, col_idx]
                    if is_stacked:
                        y_low = cum.copy()
                        cum = cum + col_vals
                        y_high = cum.copy()
                    else:
                        y_low = base
                        y_high = col_vals
                    col_color = (
                        single_color
                        if single_color is not None
                        else (
                            call_colors[col_idx % len(call_colors)]
                            if call_colors
                            else None
                        )
                    )
                    col_lbl = col_labels[col_idx] if col_idx < len(col_labels) else None
                    self._handle.add_fill_between(
                        self._id,
                        x_num,
                        y_high,
                        y2=y_low,
                        color=col_color,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=col_lbl,
                        zorder=zorder,
                        hatch=hatch,
                    )
                self._maybe_add_guides(
                    None,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return self

        gx, gy1 = extract_xy(data=data, x=x, y=raw_y1)
        if gx is None or gy1 is None:
            raise ValueError("fill_between() requires x and y1")
        if data is not None and isinstance(y2, str):
            gy2 = extract_1d_values(data=data, key_or_values=y2)
        else:
            gy2 = y2

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y1_num, _, y_dt = to_numeric_or_categorical(gy1)
        if len(y1_num) == 1 and len(x_num) > 1:
            y1_num = np.full(len(x_num), float(y1_num[0]), dtype=np.float64)
        self._apply_auto_axis_types(x_cats, None, x_dt, y_dt)

        single_col = color if isinstance(color, str) or color is None else str(color)
        single_lbl = str(eff_label) if eff_label is not None else None

        if where is not None or negpos:
            x_arr = np.asarray(x_num, dtype=np.float64)
            y1_arr = np.asarray(y1_num, dtype=np.float64)
            if np.isscalar(gy2):
                y2_arr = np.full_like(y1_arr, float(gy2))
            else:
                y2_num, _, _ = to_numeric_or_categorical(gy2)
                y2_arr = np.broadcast_to(np.asarray(y2_num, dtype=np.float64), y1_arr.shape).copy()

            base_mask = (
                np.ones(x_arr.size, dtype=bool)
                if where is None
                else np.broadcast_to(np.asarray(where, dtype=bool), x_arr.shape)
            )

            def _emit_masked(mask: np.ndarray, seg_color: str | None, seg_label: str | None) -> None:
                runs = _contiguous_true_runs(mask)
                emitted = False
                for s, e in runs:
                    if e - s < 2:
                        continue
                    self._handle.add_fill_between(
                        self._id,
                        x_arr[s:e],
                        y1_arr[s:e],
                        y2=y2_arr[s:e],
                        color=seg_color,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=seg_label if not emitted else None,
                        zorder=zorder,
                        hatch=hatch,
                    )
                    emitted = True

            if negpos:
                pos_col = poscolor if poscolor is not None else "#d62728"
                neg_col = negcolor if negcolor is not None else "#1f77b4"
                _emit_masked(base_mask & (y1_arr >= y2_arr), pos_col, single_lbl)
                _emit_masked(base_mask & (y1_arr < y2_arr), neg_col, None)
            else:
                _emit_masked(base_mask, single_col, single_lbl)
        else:
            self._handle.add_fill_between(
                self._id,
                x_num,
                y1_num,
                y2=gy2,
                color=single_col,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=ew,
                label=single_lbl,
                zorder=zorder,
                hatch=hatch,
            )

        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def errorbar(
        self,
        x: Any,
        y: Any,
        yerr: Any = None,
        xerr: Any = None,
        *,
        data: Any = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        capsize: float = 3.0,
        marker: str | None = "o",
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Plot data points with x and/or y error bars."""
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("errorbar() requires x and y")
        if data is not None and isinstance(xerr, str):
            xerr = extract_1d_values(data=data, key_or_values=xerr)
        if data is not None and isinstance(yerr, str):
            yerr = extract_1d_values(data=data, key_or_values=yerr)

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        self._handle.add_errorbar(
            self._id,
            x_num,
            y_num,
            xerr=xerr,
            yerr=yerr,
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            capsize=float(capsize),
            marker=marker,
            markersize=markersize if markersize is not None else ms,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def imshow(
        self,
        X: Any,
        *,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        extent: Sequence[float] | None = None,
        origin: str = "upper",
        origin_lower: bool | None = None,
        interpolation: str = "nearest",
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Display a 2D raster image (or sliced ND cube) and return a `Mappable`."""
        arr = np.asarray(X, dtype=np.float64)
        if slices is not None:
            arr = _slice_nd_plane(arr, slices)
        if arr.ndim != 2:
            raise ValueError(f"imshow() expects a 2D array (or ND array with slices=), got {arr.ndim}D")
        orig_low = (
            bool(origin_lower)
            if origin_lower is not None
            else str(origin).strip().lower() == "lower"
        )
        ext = [float(v) for v in extent] if extent is not None else None
        if _is_wcs_transform(transform):
            src = arr if orig_low else arr[::-1, :]
            if ext is not None and len(ext) == 4:
                x_1d = np.linspace(ext[0], ext[1], src.shape[1])
                y_1d = np.linspace(ext[2], ext[3], src.shape[0])
            else:
                x_1d = None
                y_1d = None
            px_1d, py_1d, arr = _reproject_wcs_2d_grid(self, x_1d, y_1d, src, transform)
            ext = [float(px_1d[0]), float(px_1d[-1]), float(py_1d[0]), float(py_1d[-1])]
            orig_low = True
        mappable = self._resolve_2d_style(
            arr,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
            norm=norm,
            norm_kw=norm_kw,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=False,
        )
        self._handle.add_image(
            self._id,
            arr,
            extent=ext,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            origin_lower=orig_low,
            interpolation=interpolation,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def pcolormesh(
        self,
        *args: Any,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        globe: bool = False,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Plot a 2D pseudocolor grid (`pcolormesh(Z)` or `pcolormesh(X, Y, Z)`) and return a `Mappable`."""
        if len(args) == 1:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                px_1d, py_1d, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
                x_edges = _centers_to_edges(px_1d)
                y_edges = _centers_to_edges(py_1d)
            else:
                nrows, ncols = z.shape
                x_edges = np.arange(ncols + 1, dtype=np.float64)
                y_edges = np.arange(nrows + 1, dtype=np.float64)
        elif len(args) == 3:
            x_raw = np.asarray(args[0], dtype=np.float64)
            y_raw = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            nrows, ncols = z.shape
            x_1d = x_raw[0, :] if x_raw.ndim == 2 else x_raw
            y_1d = y_raw[:, 0] if y_raw.ndim == 2 else y_raw
            if _is_wcs_transform(transform):
                px_1d, py_1d, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
                x_edges = _centers_to_edges(px_1d)
                y_edges = _centers_to_edges(py_1d)
            else:
                if globe:
                    x_1d, y_1d, z = _wrap_globe_grid(x_1d, y_1d, z)
                    nrows, ncols = z.shape
                x_edges = _centers_to_edges(x_1d) if x_1d.size == ncols else x_1d
                y_edges = _centers_to_edges(y_1d) if y_1d.size == nrows else y_1d
                if globe:
                    x_edges = np.clip(x_edges, -180.0, 180.0)
                    y_edges = np.clip(y_edges, -90.0, 90.0)
        else:
            raise TypeError("pcolormesh() expects (Z,) or (X, Y, Z)")

        mappable = self._resolve_2d_style(
            z,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
            norm=norm,
            norm_kw=norm_kw,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=True,
        )
        self._handle.add_quadmesh(
            self._id,
            x_edges,
            y_edges,
            z,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    pcolor = pcolormesh
    pcolorfast = pcolormesh

    def _contour_impl(
        self,
        args: tuple[Any, ...],
        filled: bool,
        levels: Any,
        cmap: Any,
        colormap: Any,
        cmap_kw: dict[str, Any] | None,
        vmin: float | None,
        vmax: float | None,
        vcenter: float | None,
        norm: Any,
        norm_kw: dict[str, Any] | None,
        values: Any,
        discrete: bool | None,
        robust: bool | float | tuple[float, float] | None,
        symmetric: bool,
        positive: bool,
        negative: bool,
        nozero: bool,
        extend: str | None,
        linewidth: float,
        alpha: float,
        label: str | None,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
    ) -> Mappable:
        if len(args) == 1:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
        elif len(args) == 2:
            z = np.asarray(args[0], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x, y, z = _reproject_wcs_2d_grid(self, None, None, z, transform)
            else:
                nrows, ncols = z.shape
                x = np.arange(ncols, dtype=np.float64)
                y = np.arange(nrows, dtype=np.float64)
            if levels is None:
                levels = args[1]
        elif len(args) == 3:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
        elif len(args) == 4:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if slices is not None:
                z = _slice_nd_plane(z, slices)
            if _is_wcs_transform(transform):
                x_1d = x[0, :] if x.ndim == 2 else x
                y_1d = y[:, 0] if y.ndim == 2 else y
                x, y, z = _reproject_wcs_2d_grid(self, x_1d, y_1d, z, transform)
            if levels is None:
                levels = args[3]
        else:
            raise TypeError("contour/contourf() expects (Z,), (X, Y, Z), or (X, Y, Z, levels)")

        mappable = self._resolve_2d_style(
            z,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
            norm=norm,
            norm_kw=norm_kw,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=filled,
        )
        eff_levels = mappable.levels if mappable.levels is not None else levels
        self._last_contour_data = (x, y, z, eff_levels)
        self._handle.add_contour(
            self._id,
            x,
            y,
            z,
            levels=eff_levels,
            filled=filled,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(linewidth),
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def _resolve_monochrome_contour_cmap(
        self,
        color: str | None,
        colors: Any,
        linestyles: Any,
    ) -> str | None:
        raw = color if color is not None else colors
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            if len(raw) == 0:
                return None
            raw = raw[0]
        from .colors import parse_color_rgba, rgba_to_hex

        rgba = parse_color_rgba(str(raw))
        hex_col = rgba_to_hex(rgba, include_alpha=False)
        ls_tok = str(linestyles).strip().lower() if linestyles is not None else ""
        neg_dash = ls_tok not in ("solid", "-", "none")
        prefix = "__mono_dash_" if neg_dash else "__mono_solid_"
        name = f"{prefix}{hex_col.lstrip('#')}"
        lut = np.empty((2, 4), dtype=np.uint8)
        lut[:, 0] = int(round(rgba[0] * 255))
        lut[:, 1] = int(round(rgba[1] * 255))
        lut[:, 2] = int(round(rgba[2] * 255))
        lut[:, 3] = int(round(rgba[3] * 255))
        self._handle.register_colormap(name, lut)
        return name

    def contour(
        self,
        *args: Any,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        color: str | None = None,
        colors: Any = None,
        linestyles: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        linewidths: float = 1.3,
        linewidth: float | None = None,
        lw: float | None = None,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Draw contour lines (`contour(Z)` or `contour(X, Y, Z)`), returning a `Mappable`."""
        eff_lw = linewidth if linewidth is not None else (lw if lw is not None else linewidths)
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and (color is not None or colors is not None):
            eff_cmap = self._resolve_monochrome_contour_cmap(color, colors, linestyles)
        return self._contour_impl(
            args=args,
            filled=False,
            levels=levels,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            norm_kw=norm_kw,
            values=values,
            discrete=discrete,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            linewidth=eff_lw,
            alpha=alpha,
            label=label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
        )

    def contourf(
        self,
        *args: Any,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        globe: bool = False,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        labels: bool = False,
        labels_kw: dict[str, Any] | None = None,
        slices: Sequence[str | int] | None = None,
        transform: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Draw filled contours (`contourf(Z)` or `contourf(X, Y, Z)`), returning a `Mappable`."""
        eff_args = args
        if globe and len(args) == 3:
            gx, gy, gz = _wrap_globe_grid(
                np.asarray(args[0], dtype=np.float64),
                np.asarray(args[1], dtype=np.float64),
                np.asarray(args[2], dtype=np.float64),
            )
            eff_args = (gx, gy, gz)
        mappable = self._contour_impl(
            args=eff_args,
            filled=True,
            levels=levels,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            norm_kw=norm_kw,
            values=values,
            discrete=discrete,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            linewidth=1.0,
            alpha=alpha,
            label=label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            slices=slices,
            transform=transform,
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_ec is not None and str(eff_ec).strip().lower() != "none":
            saved_contour_data = self._last_contour_data
            edge_zorder = (int(zorder) + 1) if zorder is not None else None
            self.contour(
                *args,
                levels=mappable.levels,
                color=eff_ec,
                linewidth=float(eff_lw) if eff_lw is not None else 0.8,
                linestyles="solid",
                slices=slices,
                transform=transform,
                alpha=alpha,
                zorder=edge_zorder,
            )
            self._last_mappable = mappable
            if saved_contour_data is not None:
                self._last_contour_data = saved_contour_data
        if labels:
            self.clabel(mappable, **(dict(labels_kw) if labels_kw is not None else {}))
        return mappable

    def quiver(
        self,
        *args: Any,
        color: str | None = None,
        c: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        scale: float | None = None,
        units: str | None = None,
        scale_units: str | None = None,
        angles: str | None = None,
        pivot: str | None = None,
        width: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 4.0,
        headlength: float | None = None,
        head_width: float = 3.0,
        headwidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        """Plot a 2D field of arrows (`quiver(U, V)`, `quiver(U, V, C)`, `quiver(X, Y, U, V)`, or `quiver(X, Y, U, V, C)`)."""
        _ = (units, scale_units, angles, pivot)
        c_arr: Any = None
        if len(args) in (2, 3):
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if len(args) == 3:
                c_arr = args[2]
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) in (4, 5):
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            u = np.asarray(args[2], dtype=np.float64)
            v = np.asarray(args[3], dtype=np.float64)
            if len(args) == 5:
                c_arr = args[4]
            if x.ndim == 1 and y.ndim == 1 and u.ndim == 2:
                if u.shape == (y.size, x.size):
                    x, y = np.meshgrid(x, y)
        else:
            raise TypeError(
                "quiver() expects (U, V), (U, V, C), (X, Y, U, V), or (X, Y, U, V, C)"
            )

        if c_arr is None and c is not None and not isinstance(c, str):
            c_arr = c

        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is None and width is not None:
            w_val = float(width)
            eff_lw = max(0.6, w_val * 300.0) if w_val <= 0.1 else w_val
        eff_hl = float(headlength) if headlength is not None else float(head_length)
        eff_hw = float(headwidth) if headwidth is not None else float(head_width)

        if c_arr is not None:
            raw_cmap = cmap if cmap is not None else colormap
            c_np = np.asarray(c_arr, dtype=np.float64).ravel()
            mappable = self._resolve_2d_style(
                c_np,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
                norm=norm,
                norm_kw=norm_kw,
                levels=levels,
                values_centers=values,
                discrete=discrete,
                vmin=vmin,
                vmax=vmax,
                vcenter=vcenter,
                robust=robust,
                symmetric=symmetric,
                positive=positive,
                negative=negative,
                nozero=nozero,
                extend=extend,
                default_discrete=False,
            )

            if isinstance(raw_cmap, Colormap):
                cm_obj = Colormap(raw_cmap, **(cmap_kw or {})) if cmap_kw else raw_cmap
            elif isinstance(raw_cmap, (list, tuple)):
                cm_obj = Colormap(raw_cmap, **(cmap_kw or {}))
            elif isinstance(raw_cmap, str):
                custom = _lookup_custom_cmap(raw_cmap.strip())
                if custom is not None:
                    cm_obj = Colormap(custom, **(cmap_kw or {})) if cmap_kw else custom
                else:
                    cm_obj = Colormap(mappable.colormap, **(cmap_kw or {}))
            else:
                cm_obj = Colormap(mappable.colormap)

            x_flat = np.asarray(x, dtype=np.float64).ravel()
            y_flat = np.asarray(y, dtype=np.float64).ravel()
            u_flat = np.asarray(u, dtype=np.float64).ravel()
            v_flat = np.asarray(v, dtype=np.float64).ravel()
            if c_np.size != x_flat.size:
                raise ValueError(
                    f"quiver() C length ({c_np.size}) != arrow count ({x_flat.size})"
                )

            if mappable.norm is not None and callable(mappable.norm):
                t_vals = np.asarray(mappable.norm(c_np), dtype=np.float64)
            else:
                span = mappable.vmax - mappable.vmin
                t_vals = (
                    (c_np - mappable.vmin) / span
                    if span > 0.0
                    else np.full(c_np.shape, 0.5, dtype=np.float64)
                )
            t_vals = np.clip(np.where(np.isfinite(t_vals), t_vals, 0.5), 0.0, 1.0)

            n_bins = (
                max(2, len(mappable.levels) - 1)
                if mappable.levels is not None and len(mappable.levels) >= 2
                else 32
            )
            bin_ids = np.clip(np.floor(t_vals * (n_bins - 1e-9)).astype(int), 0, n_bins - 1)

            eff_scale = scale
            if eff_scale is None and x_flat.size > 0:
                mags = np.hypot(u_flat, v_flat)
                finite_mags = mags[np.isfinite(mags)]
                max_mag = float(np.max(finite_mags)) if finite_mags.size > 0 else 0.0
                if max_mag > 0.0:
                    x_fin = x_flat[np.isfinite(x_flat)]
                    y_fin = y_flat[np.isfinite(y_flat)]
                    x_span = float(np.max(x_fin) - np.min(x_fin)) if x_fin.size > 1 else 1.0
                    y_span = float(np.max(y_fin) - np.min(y_fin)) if y_fin.size > 1 else 1.0
                    ref_span = max(x_span, y_span, 1.0)
                    grid_step = ref_span / max(1.0, math.sqrt(float(x_flat.size)) - 1.0)
                    eff_scale = (0.8 * grid_step) / max_mag

            first_bin = True
            for b in range(n_bins):
                mask = bin_ids == b
                if not np.any(mask):
                    continue
                t_rep = (b + 0.5) / n_bins if n_bins > 1 else 0.5
                if n_bins > 1 and mappable.levels is None:
                    t_rep = b / float(n_bins - 1)
                hex_col = cm_obj.sample(t_rep)
                self._handle.add_quiver(
                    self._id,
                    x_flat[mask],
                    y_flat[mask],
                    u_flat[mask],
                    v_flat[mask],
                    color=hex_col,
                    scale=eff_scale,
                    linewidth=eff_lw,
                    head_length=eff_hl,
                    head_width=eff_hw,
                    alpha=float(alpha),
                    label=label if first_bin else None,
                    zorder=zorder,
                )
                first_bin = False

            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return mappable

        self._handle.add_quiver(
            self._id,
            x,
            y,
            u,
            v,
            color=color if color is not None else (c if isinstance(c, str) else None),
            scale=scale,
            linewidth=eff_lw,
            head_length=eff_hl,
            head_width=eff_hw,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def hexbin(
        self,
        x: Any = None,
        y: Any = None,
        *,
        data: Any = None,
        gridsize: int = 20,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Draw a 2D hexagonal binning density plot and return a `Mappable`."""
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("hexbin() requires x and y data")
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        raw_cmap = cmap if cmap is not None else colormap
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
        eff_norm: Any = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif isinstance(eff_norm, str):
            eff_norm = _resolve_norm(eff_norm)
        vmin, vmax = self._apply_norm_and_bounds(eff_norm, vmin, vmax)
        eff_vmin, eff_vmax = self._handle.add_hexbin(
            self._id,
            x_num,
            y_num,
            gridsize=int(gridsize),
            colormap=resolved_cmap,
            vmin=vmin,
            vmax=vmax,
            norm=_unwrap_megaplot_spec(eff_norm) if eff_norm is not None else None,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        mappable = self._resolve_2d_style(
            np.array([eff_vmin, eff_vmax], dtype=np.float64),
            cmap=resolved_cmap,
            norm=eff_norm,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin if vmin is not None else eff_vmin,
            vmax=vmax if vmax is not None else eff_vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=False,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def stem(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        bottom: float = 0.0,
        baseline: float | None = None,
        linefmt: str | None = None,
        markerfmt: str | None = None,
        line_color: str | None = None,
        marker_color: str | None = None,
        color: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a discrete stem plot (`stem(y)`, `stem(x, y)`, or `data=df, x=..., y=...`)."""
        if len(args) == 1:
            y = args[0]
        elif len(args) == 2:
            x, y = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(f"stem() expected at most 2 positional arguments, got {len(args)}")

        gx, gy = extract_xy(data=data, x=x, y=y)
        if gy is None:
            raise ValueError("stem() requires y data")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        lfmt_col = _parse_mpl_fmt(linefmt)[0] if linefmt else None
        mfmt_col = _parse_mpl_fmt(markerfmt)[0] if markerfmt else None
        lc = line_color if line_color is not None else (color if color is not None else lfmt_col)
        mc = marker_color if marker_color is not None else mfmt_col
        base_val = float(baseline) if baseline is not None else float(bottom)

        self._handle.add_stem(
            self._id,
            x_num,
            y_num,
            baseline=base_val,
            line_color=lc,
            marker_color=mc,
            linewidth=linewidth if linewidth is not None else lw,
            markersize=markersize if markersize is not None else ms,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def stemx(
        self,
        y: Any,
        x: Any = None,
        *,
        bottom: float = 0.0,
        baseline: float | None = None,
        color: str | None = None,
        line_color: str | None = None,
        linecolor: str | None = None,
        marker_color: str | None = None,
        marker: str = "o",
        linewidth: float | None = None,
        lw: float | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Draw horizontal discrete stems using `hlines` and `scatter`."""
        if x is None:
            x_arr = np.asarray(y, dtype=np.float64).ravel()
            y_arr = np.arange(x_arr.size, dtype=np.float64)
        else:
            y_arr = np.asarray(y, dtype=np.float64).ravel()
            x_arr = np.asarray(x, dtype=np.float64).ravel()
        if x_arr.size != y_arr.size:
            raise ValueError(f"stemx() y length ({y_arr.size}) != x length ({x_arr.size})")
        if y_arr.size == 0:
            return self
        base_val = float(baseline) if baseline is not None else float(bottom)
        lc = line_color if line_color is not None else (linecolor if linecolor is not None else color)
        mc = marker_color if marker_color is not None else color
        lw_val = float(linewidth if linewidth is not None else (lw if lw is not None else rc["linewidth"]))
        ms_val = float(markersize if markersize is not None else (ms if ms is not None else 5.0))
        self.hlines(y_arr, base_val, x_arr, color=lc, lw=lw_val, alpha=float(alpha))
        self.scatter(
            x_arr,
            y_arr,
            s=ms_val**2,
            color=mc,
            marker=marker,
            alpha=float(alpha),
            label=label,
        )
        return self

    def pie(
        self,
        x: Any,
        *,
        explode: Any = None,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        edgecolor: str | None = None,
        ec: str | None = None,
        edgefix: Any = None,
        autopct: str | bool | None = None,
        startangle: float = 90.0,
        start_angle_deg: float | None = None,
        show_pct: bool | None = None,
        alpha: float = 1.0,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a pie chart from wedge `values` (auto-extracting `labels` from `pandas.Series.index`)."""
        eff_labels = labels
        if eff_labels is None and hasattr(x, "index") and not isinstance(x, (list, tuple, np.ndarray)):
            try:
                eff_labels = [str(v) for v in x.index]
            except Exception:
                eff_labels = None
        vals = np.asarray(x, dtype=np.float64)
        eff_colors = list(colors) if colors is not None else None
        if eff_colors is None and (cycle is not None or cycle_kw is not None):
            ckw = dict(cycle_kw) if cycle_kw else {}
            if "N" not in ckw and "samples" not in ckw:
                ckw["N"] = max(1, int(vals.size))
            eff_colors = Cycle(cycle if cycle is not None else rc["cycle"], **ckw).colors
        ang = float(start_angle_deg) if start_angle_deg is not None else float(startangle)
        pct = bool(show_pct) if show_pct is not None else bool(autopct)
        _ = (edgecolor, ec, edgefix)
        self._handle.add_pie(
            self._id,
            vals,
            labels=list(eff_labels) if eff_labels is not None else None,
            colors=eff_colors,
            explode=np.asarray(explode, dtype=np.float64) if explode is not None else None,
            start_angle_deg=ang,
            show_pct=pct,
            alpha=float(alpha),
            zorder=zorder,
        )
        self._last_pie_data = {
            "values": vals.tolist(),
            "labels": list(eff_labels) if eff_labels is not None else None,
            "explode": np.asarray(explode, dtype=np.float64).tolist() if explode is not None else None,
            "start_angle_deg": ang,
        }
        return self

    def pie_label(
        self,
        labels: Sequence[str] | str | Callable[[float], str] | None = None,
        *,
        values: Any = None,
        fmt: str | Callable[[float], str] | None = None,
        autopct: str | Callable[[float], str] | None = None,
        distance: float = 0.62,
        labeldistance: float | None = None,
        startangle: float | None = None,
        explode: Any = None,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        **text_kw: Any,
    ) -> Axes:
        """Annotate pie wedges at their mid-angles using `values`, `labels`, or `fmt`/`autopct`."""
        pie_meta = self._last_pie_data
        if pie_meta is None:
            try:
                doc = json.loads(self._handle.to_json())
                for ax_spec in doc.get("axes", ()):
                    if int(ax_spec.get("id", -1)) == self._id:
                        for ser in reversed(ax_spec.get("series") or []):
                            if isinstance(ser, dict) and "Pie" in ser:
                                p = ser["Pie"]
                                pie_meta = {
                                    "values": p.get("values", []),
                                    "labels": p.get("labels") or None,
                                    "explode": p.get("explode") or None,
                                    "start_angle_deg": float(p.get("start_angle_deg", 90.0)),
                                }
                                break
                        break
            except Exception:
                pie_meta = None

        vals = (
            np.asarray(values, dtype=np.float64).ravel()
            if values is not None
            else (
                np.asarray(pie_meta["values"], dtype=np.float64).ravel()
                if pie_meta is not None
                else np.array([], dtype=np.float64)
            )
        )
        if vals.size == 0:
            raise ValueError("pie_label() requires pie wedge values (call ax.pie(...) first or pass values=)")

        pos_mask = np.isfinite(vals) & (vals > 0.0)
        total = float(np.sum(vals[pos_mask]))
        if total <= 0.0:
            return self

        eff_fmt = fmt if fmt is not None else autopct
        if isinstance(labels, str) or callable(labels):
            eff_fmt = labels
            lbl_seq: Sequence[str] | None = None
        else:
            lbl_seq = labels

        if lbl_seq is None and eff_fmt is None and pie_meta is not None and pie_meta.get("labels"):
            lbl_seq = pie_meta["labels"]

        eff_start = (
            float(startangle)
            if startangle is not None
            else (float(pie_meta["start_angle_deg"]) if pie_meta is not None else 90.0)
        )
        eff_exp = (
            np.asarray(explode, dtype=np.float64).ravel()
            if explode is not None
            else (
                np.asarray(pie_meta["explode"], dtype=np.float64).ravel()
                if (pie_meta is not None and pie_meta.get("explode"))
                else np.zeros(vals.size, dtype=np.float64)
            )
        )
        eff_dist = float(labeldistance) if labeldistance is not None else float(distance)
        has_pie_labels = bool(pie_meta is not None and pie_meta.get("labels"))
        base_r_frac = 0.34 if has_pie_labels else 0.42
        eff_fs = font_size if font_size is not None else fontsize

        cur_deg = eff_start
        for idx, val in enumerate(vals):
            if not np.isfinite(val) or val <= 0.0:
                continue
            frac = float(val) / total
            sweep_deg = frac * 360.0
            amid = math.radians(cur_deg + 0.5 * sweep_deg)
            cur_deg += sweep_deg

            exp_d = float(eff_exp[idx]) if idx < eff_exp.size and np.isfinite(eff_exp[idx]) and eff_exp[idx] > 0.0 else 0.0
            r_tot = (exp_d + eff_dist) * base_r_frac
            tx = 0.5 + r_tot * math.cos(amid)
            ty = 0.5 + r_tot * math.sin(amid)

            if lbl_seq is not None and idx < len(lbl_seq):
                text_str = str(lbl_seq[idx])
            elif eff_fmt is not None:
                pct = frac * 100.0
                if callable(eff_fmt):
                    text_str = str(eff_fmt(pct))
                elif "%" in eff_fmt:
                    text_str = eff_fmt % pct
                else:
                    text_str = eff_fmt.format(pct)
            else:
                text_str = f"{frac * 100.0:.1f}%"

            self.text(
                tx,
                ty,
                text_str,
                color=color,
                fontsize=eff_fs,
                ha="center",
                in_axes_fraction=True,
                **text_kw,
            )
        return self

    def streamplot(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        u: Any = None,
        v: Any = None,
        density: float = 1.0,
        linewidth: float | None = None,
        lw: float | None = None,
        color: str | None = None,
        c: str | None = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        arrowsize: float | None = None,
        arrow_size: float = 4.0,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable | Axes:
        """Draw streamlines of a 2D vector field `(u, v)` on grid `(x, y)` or `(u, v)`."""
        if len(args) == 2:
            u, v = args[0], args[1]
        elif len(args) == 4:
            x, y, u, v = args[0], args[1], args[2], args[3]
        elif len(args) != 0 or u is None or v is None:
            raise TypeError("streamplot() expects (U, V) or (X, Y, U, V)")

        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        if x is None:
            x_arr = np.arange(u_arr.shape[1], dtype=np.float64)
        else:
            x_arr = np.asarray(x, dtype=np.float64)
        if y is None:
            y_arr = np.arange(u_arr.shape[0], dtype=np.float64)
        else:
            y_arr = np.asarray(y, dtype=np.float64)
        raw_cmap = cmap if cmap is not None else colormap
        resolved_color = color if color is not None else c
        resolved_lw = linewidth if linewidth is not None else lw
        resolved_arrow = float(arrowsize) if arrowsize is not None else float(arrow_size)

        mappable: Mappable | None = None
        if raw_cmap is not None or cmap_kw:
            speed = np.hypot(u_arr, v_arr)
            mappable = self._resolve_2d_style(
                speed,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
                norm=norm,
                norm_kw=norm_kw,
                levels=levels,
                values_centers=values,
                discrete=discrete,
                vmin=vmin,
                vmax=vmax,
                vcenter=vcenter,
                robust=robust,
                symmetric=symmetric,
                positive=positive,
                negative=negative,
                nozero=nozero,
                extend=extend,
                default_discrete=False,
            )
            resolved_cmap: str | None = mappable.colormap
        else:
            resolved_cmap = None

        self._handle.add_streamplot(
            self._id,
            x_arr,
            y_arr,
            u_arr,
            v_arr,
            density=float(density),
            color=resolved_color,
            colormap=resolved_cmap,
            linewidth=resolved_lw,
            arrow_size=resolved_arrow,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if mappable is not None:
            return mappable
        return self

    stream = streamplot

    def stackplot(
        self,
        x: Any,
        *args: Any,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        baseline: str = "zero",
        alpha: float = 0.85,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a stacked area plot via cumulative `fill_between` layers."""
        if len(args) == 0:
            raise ValueError("stackplot() requires at least one y array")
        if len(args) == 1:
            arr = np.asarray(args[0], dtype=np.float64)
            if arr.ndim == 2:
                ys = [arr[i] for i in range(arr.shape[0])]
            else:
                ys = [np.ravel(arr)]
        else:
            ys = [np.asarray(a, dtype=np.float64).ravel() for a in args]

        x_num, x_cats, x_dt = to_numeric_or_categorical(x)
        self._apply_auto_axis_types(x_cats, None, x_dt, False)

        y_stack = np.vstack(ys)
        n_layers, n_pts = y_stack.shape
        if x_num.size != n_pts:
            raise ValueError(
                f"stackplot() x length ({x_num.size}) != y length ({n_pts})"
            )

        base_mode = baseline.strip().lower()
        if base_mode == "zero":
            first_line = np.zeros(n_pts, dtype=np.float64)
        elif base_mode == "sym":
            first_line = -0.5 * np.sum(y_stack, axis=0)
        elif base_mode == "wiggle":
            total = np.sum(y_stack, axis=0)
            m = n_layers
            weighted = np.zeros(n_pts, dtype=np.float64)
            for i in range(m):
                weighted += (m - i) * y_stack[i]
            first_line = -weighted / (m + 1.0)
        else:
            raise ValueError(f"Unknown stackplot baseline: {baseline!r}")

        cum = first_line.copy()
        lbl_list = list(labels) if labels is not None else [None] * n_layers
        col_list = list(colors) if colors is not None else [None] * n_layers

        for i in range(n_layers):
            next_cum = cum + y_stack[i]
            self._handle.add_fill_between(
                self._id,
                x_num,
                cum,
                y2=next_cum,
                color=col_list[i] if i < len(col_list) else None,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl_list[i] if i < len(lbl_list) else None,
                zorder=zorder,
            )
            cum = next_cum
        return self

    def axhline(
        self,
        y: float = 0.0,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Add a horizontal reference line across the axes."""
        self._handle.add_hline(
            self._id,
            float(y),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            linestyle=linestyle if linestyle is not None else ls,
            alpha=float(alpha),
            label=label,
        )
        return self

    def axvline(
        self,
        x: float = 0.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Add a vertical reference line across the axes."""
        self._handle.add_vline(
            self._id,
            float(x),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            linestyle=linestyle if linestyle is not None else ls,
            alpha=float(alpha),
            label=label,
        )
        return self

    def axhspan(
        self,
        ymin: float,
        ymax: float,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        label: str | None = None,
        hatch: str | None = None,
    ) -> Axes:
        """Add a horizontal shaded rectangle across the axes."""
        self._handle.add_hspan(
            self._id,
            float(ymin),
            float(ymax),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=color if color is not None else facecolor,
            alpha=float(alpha),
            edgecolor=edgecolor,
            label=label,
            hatch=hatch,
        )
        return self

    def axvspan(
        self,
        xmin: float,
        xmax: float,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        label: str | None = None,
        hatch: str | None = None,
    ) -> Axes:
        """Add a vertical shaded rectangle across the axes."""
        self._handle.add_vspan(
            self._id,
            float(xmin),
            float(xmax),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=color if color is not None else facecolor,
            alpha=float(alpha),
            edgecolor=edgecolor,
            label=label,
            hatch=hatch,
        )
        return self

    def add_rect(
        self,
        x_or_xy: float | tuple[float, float],
        y_or_width: float,
        width_or_height: float,
        height: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
    ) -> Axes:
        """Add a rectangle patch (`add_rect((x, y), width, height)` or `add_rect(x, y, width, height)`)."""
        if isinstance(x_or_xy, (tuple, list, np.ndarray)):
            rx, ry = float(x_or_xy[0]), float(x_or_xy[1])
            rw, rh = float(y_or_width), float(width_or_height)
        else:
            if height is None:
                raise TypeError("add_rect(x, y, width, height) requires 4 positional arguments")
            rx, ry = float(x_or_xy), float(y_or_width)
            rw, rh = float(width_or_height), float(height)
        self._handle.add_rect(
            self._id,
            rx,
            ry,
            rw,
            rh,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
        )
        return self

    def add_circle(
        self,
        cx_or_xy: float | tuple[float, float],
        cy_or_radius: float,
        radius: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
    ) -> Axes:
        """Add a circle patch (`add_circle((cx, cy), radius)` or `add_circle(cx, cy, radius)`)."""
        if isinstance(cx_or_xy, (tuple, list, np.ndarray)):
            cx, cy = float(cx_or_xy[0]), float(cx_or_xy[1])
            rad = float(cy_or_radius)
        else:
            if radius is None:
                raise TypeError("add_circle(cx, cy, radius) requires 3 positional arguments")
            cx, cy = float(cx_or_xy), float(cy_or_radius)
            rad = float(radius)
        self._handle.add_circle(
            self._id,
            cx,
            cy,
            rad,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
        )
        return self

    def add_polygon(
        self,
        points: Any,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
    ) -> Axes:
        """Add a closed polygon patch from `(N, 2)` coordinates."""
        pts = np.asarray(points, dtype=np.float64)
        self._handle.add_polygon(
            self._id,
            pts,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
        )
        return self

    def text(
        self,
        x: Any,
        y: Any,
        s: str,
        *,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        ha: str | None = None,
        align: str | None = None,
        transform: Any = None,
        in_axes_fraction: bool | None = None,
        rotation: float | None = None,
        rotation_deg: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
    ) -> Axes:
        """Add text annotation at `(x, y)` in data, axes-fraction (`'axes'`), or WCS world coordinates."""
        if _is_wcs_transform(transform):
            px_arr, py_arr = transform_xy_for_wcs(self, x, y, transform)
            tx, ty = float(px_arr[0]), float(py_arr[0])
            frac = False
        else:
            tx, ty = float(x), float(y)
            frac = (
                bool(in_axes_fraction)
                if in_axes_fraction is not None
                else (transform == "axes")
            )
        style_kw = _resolve_text_style(
            rotation=rotation,
            rotation_deg=rotation_deg,
            border=border,
            bordercolor=bordercolor,
            borderwidth=borderwidth,
            bbox=bbox,
            bboxcolor=bboxcolor,
            bboxalpha=bboxalpha,
            bboxpad=bboxpad,
        )
        self._handle.add_annotation(
            self._id,
            str(s),
            tx,
            ty,
            color=color,
            font_size=font_size if font_size is not None else fontsize,
            align=align if align is not None else ha,
            in_axes_fraction=frac,
            **style_kw,
        )
        return self

    def annotate(
        self,
        text: str,
        xy: Any,
        xytext: Any = None,
        arrowprops: dict[str, Any] | None = None,
        *,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        ha: str | None = None,
        align: str | None = None,
        transform: Any = None,
        in_axes_fraction: bool = False,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 6.0,
        head_width: float = 4.0,
        rotation: float | None = None,
        rotation_deg: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
    ) -> Axes:
        """Annotate a point `xy` with `text`, emitting an arrow patch if `xytext` or `arrowprops` is provided."""
        fs = font_size if font_size is not None else fontsize
        if _is_wcs_transform(transform):
            if _is_skycoord(xy):
                px_arr, py_arr = transform_xy_for_wcs(self, xy, None, transform)
            else:
                px_arr, py_arr = transform_xy_for_wcs(self, xy[0], xy[1], transform)
            xy_resolved = (float(px_arr[0]), float(py_arr[0]))
            if xytext is not None:
                if _is_skycoord(xytext):
                    tx_arr, ty_arr = transform_xy_for_wcs(self, xytext, None, transform)
                else:
                    tx_arr, ty_arr = transform_xy_for_wcs(self, xytext[0], xytext[1], transform)
                xytext_resolved: tuple[float, float] | None = (float(tx_arr[0]), float(ty_arr[0]))
            else:
                xytext_resolved = None
        else:
            xy_resolved = (float(xy[0]), float(xy[1]))
            xytext_resolved = (float(xytext[0]), float(xytext[1])) if xytext is not None else None

        if xytext_resolved is not None or arrowprops is not None:
            props = dict(arrowprops) if arrowprops is not None else {}
            tx, ty = xytext_resolved if xytext_resolved is not None else xy_resolved
            arrow_color = color if color is not None else props.get("color", props.get("edgecolor", props.get("facecolor")))
            arrow_lw = (
                linewidth
                if linewidth is not None
                else (lw if lw is not None else props.get("lw", props.get("linewidth")))
            )
            hl = float(props.get("head_length", props.get("headlength", head_length)))
            hw = float(props.get("head_width", props.get("headwidth", head_width)))
            self._handle.add_arrow(
                self._id,
                xy_resolved[0],
                xy_resolved[1],
                [tx, ty],
                text=str(text) if text else None,
                color=arrow_color,
                linewidth=float(arrow_lw) if arrow_lw is not None else None,
                head_length=hl,
                head_width=hw,
                font_size=float(fs) if fs is not None else None,
            )
            return self

        style_kw = _resolve_text_style(
            rotation=rotation,
            rotation_deg=rotation_deg,
            border=border,
            bordercolor=bordercolor,
            borderwidth=borderwidth,
            bbox=bbox,
            bboxcolor=bboxcolor,
            bboxalpha=bboxalpha,
            bboxpad=bboxpad,
        )
        self._handle.add_annotation(
            self._id,
            str(text),
            xy_resolved[0],
            xy_resolved[1],
            color=color,
            font_size=fs,
            align=align if align is not None else ha,
            in_axes_fraction=bool(in_axes_fraction),
            **style_kw,
        )
        return self

    # ------------------------------------------------------------------
    # Twin Axes, Secondary Axes, Marginal Panels & Insets
    # ------------------------------------------------------------------

    def twinx(self, **kwargs: Any) -> Axes:
        """Create or retrieve a twin X axes sharing this axes' X-axis with an independent right Y-axis.

        Accepts UltraPlot `alty(...)` formatting kwargs (e.g., `color=`, `label=`, `ylabel=`,
        `lim=`, `min=`, `max=`, `scale=`, `locator=`, `formatter=`, `labelcolor=`).
        """
        twin_id = self._handle.create_twin_x(self._id)
        twin = Axes(self._figure, self._handle, twin_id)
        if kwargs:
            fmt_kw = _prefix_alt_kwargs(kwargs, "y")
            if fmt_kw:
                twin.format(**fmt_kw)
        return twin

    def twiny(self, **kwargs: Any) -> Axes:
        """Create or retrieve a twin Y axes sharing this axes' Y-axis with an independent top X-axis.

        Accepts UltraPlot `altx(...)` formatting kwargs (e.g., `color=`, `label=`, `xlabel=`,
        `lim=`, `min=`, `max=`, `scale=`, `locator=`, `formatter=`, `labelcolor=`).
        """
        twin_id = self._handle.create_twin_y(self._id)
        twin = Axes(self._figure, self._handle, twin_id)
        if kwargs:
            fmt_kw = _prefix_alt_kwargs(kwargs, "x")
            if fmt_kw:
                twin.format(**fmt_kw)
        return twin

    alty = twinx
    altx = twiny

    def panel(
        self,
        side: str = "r",
        width: float | str | None = 0.5,
        pad: float | str | None = None,
        *,
        loc: str | None = None,
        share: bool | None = None,
        space: float | str | None = None,
    ) -> Axes:
        """Attach a marginal panel axes on `side` (`'r'`, `'l'`, `'t'`, `'b'`)."""
        resolved_side = loc if loc is not None else side
        eff_pad = pad if pad is not None else space
        panel_id = self._handle.create_panel(
            self._id,
            side=resolved_side,
            width_in=_coerce_unit_in(width),
            pad_pt=_coerce_unit_pt(eff_pad),
            share=bool(share) if share is not None else None,
        )
        return Axes(self._figure, self._handle, panel_id)

    panel_axes = panel

    def inset_axes(
        self,
        bounds: Sequence[float],
        *,
        indicate_zoom: bool | None = None,
        zoom: bool | None = None,
        indicator_color: str = "#22252A",
        indicator_linewidth: float | None = None,
        indicator_facecolor: str | None = None,
        indicator_dashed: bool = False,
        zoom_kw: Mapping[str, Any] | None = None,
    ) -> Axes:
        """Create an inset axes at `[x, y, width, height]` in host axes fraction coordinates."""
        if len(bounds) != 4:
            raise ValueError(f"inset_axes bounds must have 4 elements [x, y, w, h], got {len(bounds)}")
        eff_zoom = True if (indicate_zoom is None and zoom is None) else bool(indicate_zoom if indicate_zoom is not None else zoom)
        zk = dict(zoom_kw) if zoom_kw is not None else {}

        ec_raw = zk.get("ec", zk.get("edgecolor", zk.get("color")))
        eff_ind_color = str(ec_raw) if ec_raw is not None else str(indicator_color)

        lw_raw = zk.get("lw", zk.get("linewidth"))
        eff_ind_lw = (
            float(lw_raw)
            if lw_raw is not None
            else (float(indicator_linewidth) if indicator_linewidth is not None else None)
        )

        fc_raw = zk.get("fc", zk.get("facecolor"))
        eff_ind_fc = fc_raw if fc_raw is not None else indicator_facecolor
        a_raw = zk.get("a", zk.get("alpha"))
        if eff_ind_fc is not None:
            if str(eff_ind_fc).strip().lower() == "none":
                eff_ind_fc = None
            elif a_raw is not None and float(a_raw) < 1.0:
                eff_ind_fc = set_alpha(eff_ind_fc, float(a_raw))
            else:
                eff_ind_fc = str(eff_ind_fc)

        ls_raw = zk.get("ls", zk.get("linestyle"))
        if ls_raw is not None:
            eff_ind_dashed = str(ls_raw).strip().lower() in ("--", ":", "-.", "dashed", "dotted")
        else:
            eff_ind_dashed = bool(indicator_dashed)

        inset_id = self._handle.create_inset(
            self._id,
            [float(b) for b in bounds],
            indicate_zoom=eff_zoom,
            indicator_color=eff_ind_color,
            indicator_linewidth=eff_ind_lw,
            indicator_facecolor=eff_ind_fc,
            indicator_dashed=eff_ind_dashed,
        )
        return Axes(self._figure, self._handle, inset_id)

    inset = inset_axes

    def _secondary_axis_impl(
        self,
        axis_kind: str,
        location: str,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None,
        ticks: Sequence[float] | None,
        labels: Sequence[str] | None,
        label: str | None,
    ) -> Axes:
        loc_norm = location.strip().lower()
        if axis_kind == "x" and loc_norm not in ("top", "t", "bottom", "b"):
            raise ValueError(f"secondary_xaxis location must be 'top' or 'bottom', got {location!r}")
        if axis_kind == "y" and loc_norm not in ("right", "r", "left", "l"):
            raise ValueError(f"secondary_yaxis location must be 'right' or 'left', got {location!r}")

        if functions is not None:
            if not isinstance(functions, Sequence) or len(functions) != 2:
                raise ValueError("functions must be a (forward, inverse) 2-tuple of callables")
            fwd, inv = functions
            if not callable(fwd) or not callable(inv):
                raise TypeError("functions=(fwd, inv) elements must both be callable")

            layout = json.loads(self._handle.layout_json())
            ax_layout = _find_axes_layout_entry(layout, self._id)
            if ax_layout is None:
                raise ValueError(f"Axes id {self._id} not found in solved layout")
            bounds_key = "x_bounds" if axis_kind == "x" else "y_bounds"
            h_lo, h_hi = float(ax_layout[bounds_key][0]), float(ax_layout[bounds_key][1])
            if h_lo > h_hi:
                h_lo, h_hi = h_hi, h_lo
            span = max(1e-12, abs(h_hi - h_lo))
            eps = 1e-9 * span

            if ticks is None:
                samples = np.linspace(h_lo, h_hi, 65)
                sec_vals: list[float] = []
                for s in samples:
                    try:
                        v = float(fwd(float(s)))
                        if math.isfinite(v):
                            sec_vals.append(v)
                    except Exception:
                        continue
                if not sec_vals:
                    raise ValueError("secondary axis forward function produced no finite values")
                s_lo, s_hi = min(sec_vals), max(sec_vals)
                sec_ticks, step = _compute_nice_ticks(s_lo, s_hi, target_count=6)
            else:
                sec_ticks = [float(v) for v in ticks]
                step = (max(sec_ticks) - min(sec_ticks)) / max(1, len(sec_ticks) - 1) if len(sec_ticks) > 1 else 1.0

            host_ticks: list[float] = []
            tick_labels: list[str] = []
            for idx, s_val in enumerate(sec_ticks):
                try:
                    h_val = float(inv(float(s_val)))
                except Exception:
                    continue
                if not math.isfinite(h_val):
                    continue
                if ticks is None and not (h_lo - eps <= h_val <= h_hi + eps):
                    continue
                host_ticks.append(h_val)
                if labels is not None and idx < len(labels):
                    tick_labels.append(str(labels[idx]))
                else:
                    tick_labels.append(_format_nice_tick(s_val, step))
        else:
            host_ticks = [float(v) for v in ticks] if ticks is not None else []
            if labels is not None:
                tick_labels = [str(lbl) for lbl in labels]
            else:
                tick_labels = [f"{v:g}" for v in host_ticks]

        self._handle.add_secondary_axis(
            self._id,
            side=location,
            tick_values=host_ticks,
            tick_labels=tick_labels,
            label=label,
        )
        return self

    def secondary_xaxis(
        self,
        location: str = "top",
        *,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary X axis on `'top'` or `'bottom'`, optionally mapped via `functions=(fwd, inv)`."""
        return self._secondary_axis_impl("x", location, functions, ticks, labels, label)

    def secondary_yaxis(
        self,
        location: str = "right",
        *,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary Y axis on `'right'` or `'left'`, optionally mapped via `functions=(fwd, inv)`."""
        return self._secondary_axis_impl("y", location, functions, ticks, labels, label)

    dualx = secondary_xaxis
    dualy = secondary_yaxis

    # ------------------------------------------------------------------
    # UltraPlot Specialized Scientific Plot Types
    # ------------------------------------------------------------------

    def raincloud(self, data: Any, **kwargs: Any) -> Axes:
        """Draw a raincloud plot (half-violin + slim boxplot + jittered points)."""
        return _plot_types.raincloud(self, data, **kwargs)

    def sankey(self, flows: Any, **kwargs: Any) -> Axes:
        """Draw a Sankey diagram with cubic-Bezier ribbons and labeled node bars."""
        return _plot_types.sankey(self, flows, **kwargs)

    def treemap(self, values: Any, **kwargs: Any) -> Axes:
        """Draw a squarified treemap layout."""
        return _plot_types.treemap(self, values, **kwargs)

    def ribbon(self, matrix_or_dict: Any, **kwargs: Any) -> Axes:
        """Draw ranked smooth category ribbons."""
        return _plot_types.ribbon(self, matrix_or_dict, **kwargs)

    def parametric(self, x: Any, y: Any = None, c: Any = None, **kwargs: Any) -> Mappable:
        """Plot a color-graded polyline colored by scalar values `c`."""
        return _plot_types.parametric(self, x, y, c=c, **kwargs)

    def heatmap(self, data: Any, **kwargs: Any) -> Mappable:
        """Draw an annotated 2D matrix heatmap."""
        return _plot_types.heatmap(self, data, **kwargs)

    def curved_quiver(self, x: Any, y: Any, u: Any, v: Any, **kwargs: Any) -> Any:
        """Draw curved streamline vector arrows."""
        return _plot_types.curved_quiver(self, x, y, u, v, **kwargs)

    def area(self, x: Any, y: Any, y2: Any = 0.0, **kwargs: Any) -> Axes:
        """Draw a vertical filled area plot."""
        return _plot_types.area(self, x, y, y2=y2, **kwargs)

    def areax(self, y: Any, x: Any, x2: Any = 0.0, **kwargs: Any) -> Axes:
        """Draw a horizontal filled area plot."""
        return _plot_types.areax(self, y, x, x2=x2, **kwargs)

    def hist2d(self, x: Any, y: Any, bins: Any = 25, **kwargs: Any) -> Mappable:
        """Draw a 2D histogram."""
        return _plot_types.hist2d(self, x, y, bins=bins, **kwargs)

    def kde(self, data: Any, **kwargs: Any) -> Axes:
        """Draw a Gaussian kernel density estimate curve."""
        return _plot_types.kde(self, data, **kwargs)

    def radar(self, values: Any, labels: Sequence[str] | None = None, **kwargs: Any) -> Axes:
        """Draw a multi-variable radar (spider) chart."""
        return _plot_types.radar(self, values, labels=labels, **kwargs)

    radar_chart = radar

    # ------------------------------------------------------------------
    # Extended UltraPlot 2.7, Statistical, Network, Bio & Geo Plots
    # ------------------------------------------------------------------

    def step(self, x: Any, y: Any = None, where: str = "pre", **kwargs: Any) -> Axes:
        """Plot a step curve (`where` in `'pre'`, `'mid'`, `'post'`)."""
        from . import extra_plots as _extra_plots

        return _extra_plots.step(self, x, y=y, where=where, **kwargs)

    def stepx(self, y: Any, x: Any = None, where: str = "pre", **kwargs: Any) -> Axes:
        """Plot an axis-swapped step curve along `y`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.stepx(self, y, x=x, where=where, **kwargs)

    def fill_betweenx(
        self,
        y: Any,
        x1: Any = None,
        x2: Any = 0.0,
        *,
        stack: bool = False,
        stacked: bool = False,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Fill the horizontal area between curves `(x1, y)` and `(x2, y)`, supporting 2D `stack=True` and guide kwargs."""
        from . import extra_plots as _extra_plots

        raw_x1 = x1
        if raw_x1 is None:
            raw_x1 = y
            probe = np.asarray(raw_x1)
            n_y = probe.shape[0] if probe.ndim >= 1 else 1
            y = np.arange(n_y, dtype=np.float64)

        x1_probe = np.asarray(raw_x1)
        is_stacked = bool(stack or stacked)
        if x1_probe.ndim == 2:
            y_num, y_cats, y_dt = to_numeric_or_categorical(y)
            self._apply_auto_axis_types(None, y_cats, False, y_dt)
            x_2d = np.asarray(x1_probe, dtype=np.float64)
            mat = (
                x_2d
                if x_2d.shape[0] == y_num.size
                else (x_2d.T if x_2d.shape[1] == y_num.size else x_2d)
            )
            n_cols = mat.shape[1]
            call_colors = self._resolve_call_cycle(cycle, cycle_kw)
            colors_arg = kwargs.pop("colors", None)
            color_arg = kwargs.pop("color", None)
            if call_colors is None and colors_arg is not None:
                call_colors = [colors_arg] if isinstance(colors_arg, str) else [str(c) for c in colors_arg]
            if call_colors is None and isinstance(color_arg, (list, tuple)):
                call_colors = [str(c) for c in color_arg]
            if call_colors is None:
                cyc = Cycle(rc["cycle"])
                call_colors = [cyc.color_at(i) for i in range(max(1, n_cols))]

            eff_label = kwargs.pop("labels", kwargs.pop("label", None))
            if isinstance(eff_label, (list, tuple)):
                col_labels = [str(l) if l is not None else None for l in eff_label]
            elif hasattr(raw_x1, "columns") and eff_label is None:
                col_labels = [str(c) for c in raw_x1.columns]
            else:
                col_labels = [
                    str(eff_label) if (eff_label is not None and i == 0) else None
                    for i in range(n_cols)
                ]

            if np.isscalar(x2):
                base = np.full(y_num.size, float(x2), dtype=np.float64)
            else:
                x2_num, _, _ = to_numeric_or_categorical(x2)
                base = np.broadcast_to(
                    np.asarray(x2_num, dtype=np.float64), (y_num.size,)
                ).copy()

            cum = base.copy()
            single_color = color_arg if isinstance(color_arg, str) else None
            for col_idx in range(n_cols):
                col_vals = mat[:, col_idx]
                if is_stacked:
                    x_low = cum.copy()
                    cum = cum + col_vals
                    x_high = cum.copy()
                else:
                    x_low = base
                    x_high = col_vals
                col_color = (
                    single_color
                    if single_color is not None
                    else call_colors[col_idx % len(call_colors)]
                )
                col_lbl = col_labels[col_idx] if col_idx < len(col_labels) else None
                _extra_plots.fill_betweenx(
                    self,
                    y_num,
                    x_high,
                    x2=x_low,
                    color=col_color,
                    label=col_lbl,
                    **kwargs,
                )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        _extra_plots.fill_betweenx(self, y, raw_x1, x2=x2, **kwargs)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def hlines(self, y: Any, xmin: Any, xmax: Any, **kwargs: Any) -> Axes:
        """Draw horizontal line segments at `y` from `xmin` to `xmax`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.hlines(self, y, xmin, xmax, **kwargs)

    def vlines(self, x: Any, ymin: Any, ymax: Any, **kwargs: Any) -> Axes:
        """Draw vertical line segments at `x` from `ymin` to `ymax`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.vlines(self, x, ymin, ymax, **kwargs)

    def lollipop(self, x: Any, y: Any = None, **kwargs: Any) -> Axes:
        """Draw a vertical lollipop chart."""
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipop(self, x, y=y, **kwargs)

    def lollipoph(self, y: Any, x: Any = None, **kwargs: Any) -> Axes:
        """Draw a horizontal lollipop chart."""
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipoph(self, y, x=x, **kwargs)

    def beeswarm(self, dataset: Any, **kwargs: Any) -> Axes:
        """Draw a non-overlapping beeswarm categorical scatter plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.beeswarm(self, dataset, **kwargs)

    def ridgeline(self, dataset: Any, **kwargs: Any) -> Axes:
        """Draw an overlapping KDE ridgeline (joy) plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ridgeline(self, dataset, **kwargs)

    def ridgelineh(self, dataset: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal overlapping KDE ridgeline plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ridgelineh(self, dataset, **kwargs)

    def bxp(self, bxpstats: Any, **kwargs: Any) -> Axes:
        """Draw box-and-whisker plots from precomputed summary statistics dicts."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bxp(self, bxpstats, **kwargs)

    def spy(self, Z: Any, **kwargs: Any) -> Axes:
        """Plot the sparsity pattern of a 2D matrix."""
        from . import extra_plots as _extra_plots

        return _extra_plots.spy(self, Z, **kwargs)

    def matshow(self, Z: Any, **kwargs: Any) -> Mappable:
        """Display a 2D matrix as a raster with top-down origin and equal aspect."""
        from . import extra_plots as _extra_plots

        return _extra_plots.matshow(self, Z, **kwargs)

    def chord(self, matrix: Any, **kwargs: Any) -> Axes:
        """Draw a circular chord diagram from a square flow matrix."""
        from . import extra_plots as _extra_plots

        return _extra_plots.chord(self, matrix, **kwargs)

    chord_diagram = chord

    def graph(self, edges_or_adj: Any, **kwargs: Any) -> Axes:
        """Draw a network graph with spring, circular, or spectral layout."""
        from . import extra_plots as _extra_plots

        return _extra_plots.graph(self, edges_or_adj, **kwargs)

    def phylogeny(self, tree: Any, **kwargs: Any) -> Axes:
        """Draw a phylogenetic tree from a Newick string or nested dict."""
        from . import extra_plots as _extra_plots

        return _extra_plots.phylogeny(self, tree, **kwargs)

    def circos(self, sectors: Any, **kwargs: Any) -> Axes:
        """Draw a multi-track circular Circos visualization."""
        from . import extra_plots as _extra_plots

        return _extra_plots.circos(self, sectors, **kwargs)

    def circos_bed(self, sectors: Any, bed_records: Any, **kwargs: Any) -> Axes:
        """Draw a Circos plot with genomic BED interval tracks."""
        from . import extra_plots as _extra_plots

        return _extra_plots.circos_bed(self, sectors, bed_records, **kwargs)

    def bed(self, bed_records: Any, **kwargs: Any) -> Axes:
        """Draw a linear genomic BED interval track."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bed(self, bed_records, **kwargs)

    def choropleth(self, geometries: Any, values: Any, **kwargs: Any) -> Mappable:
        """Draw color-mapped geographic polygons."""
        from . import extra_plots as _extra_plots

        return _extra_plots.choropleth(self, geometries, values, **kwargs)

    def hawkeye(self, extent: Any, **kwargs: Any) -> Axes:
        """Add an inset geographic overview map highlighting `extent`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.hawkeye(self, extent, **kwargs)

    def curvedtext(self, x: Any, y: Any, text: str, **kwargs: Any) -> Axes:
        """Place text characters along a polyline curve `(x, y)`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.curvedtext(self, x, y, text, **kwargs)

    def auto_align_text(self, texts_or_points: Any = None, **kwargs: Any) -> Axes:
        """Iteratively repel overlapping text labels and optionally draw leader arrows."""
        from . import extra_plots as _extra_plots

        return _extra_plots.align_text(self, texts_or_points, **kwargs)

    def stairs(self, values: Any, edges: Any = None, **kwargs: Any) -> Axes:
        """Draw a stepwise-constant stair plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.stairs(self, values, edges, **kwargs)

    def ecdf(self, data: Any, **kwargs: Any) -> Axes:
        """Draw an empirical cumulative distribution function."""
        from . import extra_plots as _extra_plots

        return _extra_plots.ecdf(self, data, **kwargs)

    def triplot(self, x: Any, y: Any, triangles: Any = None, **kwargs: Any) -> Axes:
        """Draw an unstructured triangular mesh wireframe."""
        from . import extra_plots as _extra_plots

        return _extra_plots.triplot(self, x, y, triangles, **kwargs)

    def bar_label(self, xs: Any, heights: Any, **kwargs: Any) -> Axes:
        """Annotate bar heights/values above or beside bars."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bar_label(self, xs, heights, **kwargs)

    def clabel(self, cs: Any = None, **kwargs: Any) -> Axes:
        """Place inline contour labels along contour isolines."""
        from . import extra_plots as _extra_plots

        target = cs if cs is not None else self._last_contour_data
        return _extra_plots.clabel(self, target, **kwargs)

    def quiverkey(self, *args: Any, **kwargs: Any) -> Axes:
        """Draw a reference quiver arrow and label key on the axes."""
        from . import extra_plots as _extra_plots

        if len(args) == 5:
            _, x_pos, y_pos, u_val, label = args
            return _extra_plots.quiverkey(self, x_pos, y_pos, u_val, label, **kwargs)
        return _extra_plots.quiverkey(self, *args, **kwargs)

    def broken_barh(self, xranges: Any, yrange: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal sequence of disjoint rectangular bars."""
        from . import extra_plots as _extra_plots

        return _extra_plots.broken_barh(self, xranges, yrange, **kwargs)

    def eventplot(self, positions: Any, **kwargs: Any) -> Axes:
        """Draw identical parallel tick lines at the given event positions."""
        from . import extra_plots as _extra_plots

        return _extra_plots.eventplot(self, positions, **kwargs)

    def axline(self, xy1: Any, xy2: Any = None, **kwargs: Any) -> Axes:
        """Draw an infinitely extended straight line through `xy1` and `xy2` or with `slope`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.axline(self, xy1, xy2=xy2, **kwargs)

    def arrow(self, x: float, y: float, dx: float, dy: float, **kwargs: Any) -> Axes:
        """Draw an arrow from `(x, y)` to `(x + dx, y + dy)`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.arrow(self, x, y, dx, dy, **kwargs)

    def fill(self, *args: Any, **kwargs: Any) -> Axes:
        """Plot filled polygons from `(x, y, ...)` coordinate sequences."""
        from . import extra_plots as _extra_plots

        return _extra_plots.fill(self, *args, **kwargs)

    def table(self, cellText: Any = None, **kwargs: Any) -> Axes:
        """Render a tabular summary grid attached to the axes."""
        from . import extra_plots as _extra_plots

        return _extra_plots.table(self, cellText=cellText, **kwargs)

    def specgram(self, x: Any, **kwargs: Any) -> Mappable:
        """Plot a spectrogram of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.specgram(self, x, **kwargs)

    def psd(self, x: Any, **kwargs: Any) -> Any:
        """Plot the power spectral density of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.psd(self, x, **kwargs)

    def csd(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the cross spectral density of two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.csd(self, x, y, **kwargs)

    def cohere(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the coherence between two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.cohere(self, x, y, **kwargs)

    def acorr(self, x: Any, **kwargs: Any) -> Any:
        """Plot the autocorrelation of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.acorr(self, x, **kwargs)

    def xcorr(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the cross-correlation between two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.xcorr(self, x, y, **kwargs)

    def magnitude_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the magnitude spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.magnitude_spectrum(self, x, **kwargs)

    def phase_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the unwrapped phase spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.phase_spectrum(self, x, **kwargs)

    def angle_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the wrapped angle spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.angle_spectrum(self, x, **kwargs)

    # ------------------------------------------------------------------
    # Axes Helpers
    # ------------------------------------------------------------------

    def indicate_inset_zoom(self, inset_ax: Any = None, **kwargs: Any) -> Axes:
        """Return `self` (zoom indicators are rendered natively by `inset(..., zoom=True)`)."""
        return self

    def set_prop_cycle(self, cycle: Any, **kwargs: Any) -> Axes:
        """Set the axes color cycle from a cycle name, `Cycle`, or color sequence."""
        if cycle is None and "color" in kwargs:
            cycle = kwargs["color"]
        if cycle is None:
            return self
        return self.format(cycle=resolve_cycle_spec(cycle))

    def get_center_of_axes(self) -> tuple[float, float]:
        """Return the normalized center `(0.5, 0.5)` of the axes."""
        return (0.5, 0.5)

    def correlation_to_angle(self, corr: Any) -> float | np.ndarray:
        """Convert correlation coefficient(s) in `[-1, 1]` to angle(s) in radians."""
        arr = np.asarray(corr, dtype=np.float64)
        ang = np.arccos(np.clip(arr, -1.0, 1.0))
        if np.isscalar(corr):
            return float(ang.item())
        return ang

    def plot_corr(self, correlation: Any, stddev: Any, **kwargs: Any) -> Axes:
        """Plot `(correlation, stddev)` curve/markers on a Taylor diagram axes."""
        return _plot_types.plot_corr(self, correlation, stddev, **kwargs)

    def scatter_corr(self, correlation: Any, stddev: Any, **kwargs: Any) -> Mappable | Axes:
        """Scatter `(correlation, stddev)` markers on a Taylor diagram axes."""
        return _plot_types.scatter_corr(self, correlation, stddev, **kwargs)

    def barbs(
        self,
        *args: Any,
        color: str | None = None,
        c: str | None = None,
        length: float = 14.0,
        length_pt: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Plot a 2D field of wind barbs (`barbs(U, V)` or `barbs(X, Y, U, V)`)."""
        if len(args) == 2:
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) == 4:
            x, y, u, v = args
        else:
            raise TypeError("barbs() expects (U, V) or (X, Y, U, V)")

        resolved_len = float(length_pt) if length_pt is not None else float(length)
        self._handle.add_barbs(
            self._id,
            x,
            y,
            u,
            v,
            color=color if color is not None else c,
            length_pt=resolved_len,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def tripcolor(
        self,
        x: Any,
        y: Any,
        z: Any,
        triangles: Any = None,
        *,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        edgecolor: str | None = None,
        edgecolors: str | None = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Plot a pseudocolor plot of an unstructured triangular grid `(x, y, z, triangles=None)`."""
        z_arr = np.asarray(z, dtype=np.float64)
        mappable = self._resolve_2d_style(
            z_arr,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
            norm=norm,
            norm_kw=norm_kw,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=False,
        )
        self._handle.add_tripcolor(
            self._id,
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            z_arr,
            triangles=triangles,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            edgecolor=edgecolor if edgecolor is not None else edgecolors,
            edgewidth=edgewidth if edgewidth is not None else linewidths,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def tricontour(
        self,
        x: Any,
        y: Any,
        z: Any,
        levels: Any = None,
        *,
        triangles: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        color: str | None = None,
        colors: Any = None,
        linestyles: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        linewidths: float = 1.3,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Draw contour lines on an unstructured triangular grid."""
        z_arr = np.asarray(z, dtype=np.float64)
        eff_cmap = cmap if cmap is not None else colormap
        if eff_cmap is None and (color is not None or colors is not None):
            eff_cmap = self._resolve_monochrome_contour_cmap(color, colors, linestyles)
        mappable = self._resolve_2d_style(
            z_arr,
            cmap=eff_cmap,
            colormap=None,
            cmap_kw=cmap_kw,
            norm=norm,
            norm_kw=norm_kw,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=False,
        )
        eff_levels = mappable.levels if mappable.levels is not None else levels
        eff_lw = linewidth if linewidth is not None else (lw if lw is not None else linewidths)
        self._handle.add_tricontour(
            self._id,
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            z_arr,
            triangles=triangles,
            levels=eff_levels,
            filled=False,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(eff_lw),
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def tricontourf(
        self,
        x: Any,
        y: Any,
        z: Any,
        levels: Any = None,
        *,
        triangles: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Mappable:
        """Draw filled contours on an unstructured triangular grid."""
        z_arr = np.asarray(z, dtype=np.float64)
        mappable = self._resolve_2d_style(
            z_arr,
            cmap=cmap,
            colormap=colormap,
            cmap_kw=cmap_kw,
            norm=norm,
            norm_kw=norm_kw,
            levels=levels,
            values_centers=values,
            discrete=discrete,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            robust=robust,
            symmetric=symmetric,
            positive=positive,
            negative=negative,
            nozero=nozero,
            extend=extend,
            default_discrete=True,
        )
        eff_levels = mappable.levels if mappable.levels is not None else levels
        self._handle.add_tricontour(
            self._id,
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            z_arr,
            triangles=triangles,
            levels=eff_levels,
            filled=True,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=1.0,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return mappable

    def cla(self) -> Axes:
        """Clear all series, patches, annotations, insets, and axes-level guides from this axes."""
        self._handle.clear_axes(self._id)
        self._last_mappable = None
        if self._figure is not None and hasattr(self._figure, "_external_slots"):
            self._figure._external_slots.pop(self._id, None)
        return self

    clear = cla

    def matplotlib_axes(
        self,
        *,
        projection: Any = None,
        dpi: float | None = None,
        apply_theme: bool = True,
        rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        box: str = "plot",
        transparent: bool = True,
        keep_frame: bool = False,
        alpha: float = 1.0,
        **mpl_axes_kwargs: Any,
    ) -> Any:
        """Context manager yielding a Matplotlib/Cartopy/WCS `Axes` embedded seamlessly into this slot."""
        from .external import matplotlib_axes_context

        return matplotlib_axes_context(
            self,
            projection=projection,
            dpi=dpi,
            apply_theme=apply_theme,
            rect=rect,
            box=box,
            transparent=transparent,
            keep_frame=keep_frame,
            alpha=alpha,
            **mpl_axes_kwargs,
        )

    def embed_matplotlib(
        self,
        source: Any,
        *,
        dpi: float | None = None,
        box: str = "plot",
        transparent: bool = True,
        keep_frame: bool = False,
        alpha: float = 1.0,
    ) -> Axes:
        """Embed an existing Matplotlib `Figure`, `Axes`, or lazy builder `fn(mpl_fig)` into this slot."""
        from .external import embed_matplotlib

        return embed_matplotlib(
            self,
            source,
            dpi=dpi,
            box=box,
            transparent=transparent,
            keep_frame=keep_frame,
            alpha=alpha,
        )

    # ------------------------------------------------------------------
    # 3D Plotting Methods
    # ------------------------------------------------------------------

    def plot_surface(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        *,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        wireframe: bool = False,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Mappable:
        """Plot a 3D surface on `(X, Y, Z)` and return a `Mappable`."""
        self._is_3d = True
        z_arr = np.asarray(Z, dtype=np.float64)
        mappable = self._record_mappable(z_arr, cmap or colormap, vmin, vmax)
        self._handle.add_surface3d(
            self._id,
            X,
            Y,
            z_arr,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            wireframe=bool(wireframe),
            alpha=float(alpha),
            label=label,
        )
        return mappable

    def scatter3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        s: Any = None,
        c: Any = None,
        color: str | None = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Mappable | Axes:
        """Plot 3D scatter markers."""
        self._is_3d = True
        c_values = None
        resolved_color = color
        if c is not None:
            if isinstance(c, str):
                resolved_color = c
            else:
                c_values = np.asarray(c, dtype=np.float64)

        mappable: Mappable | None = None
        if c_values is not None:
            mappable = self._record_mappable(c_values, cmap or colormap, vmin, vmax)
            use_cmap: str | None = mappable.colormap
            use_vmin = mappable.vmin
            use_vmax = mappable.vmax
        else:
            use_cmap = cmap or colormap
            use_vmin = vmin
            use_vmax = vmax

        self._handle.add_scatter3d(
            self._id,
            x,
            y,
            z,
            sizes=s,
            color=resolved_color,
            c_values=c_values,
            colormap=use_cmap,
            vmin=use_vmin,
            vmax=use_vmax,
            alpha=float(alpha),
            label=label,
        )
        return mappable if mappable is not None else self

    def plot3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Plot a 3D polyline."""
        self._is_3d = True
        self._handle.add_line3d(
            self._id,
            x,
            y,
            z,
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
        )
        return self

    line3d = plot3d

    def plot_trisurf(
        self,
        vertices: Any,
        indices: Any = None,
        *,
        z: Any = None,
        triangles: Any = None,
        vertex_colors: Any = None,
        color: str | None = None,
        face_color: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Plot a 3D triangle mesh (`plot_trisurf(vertices, indices)` or `(x, y, z=z, triangles=tris)`)."""
        self._is_3d = True
        if z is not None and triangles is not None:
            x_arr = np.asarray(vertices, dtype=np.float64)
            y_arr = np.asarray(indices, dtype=np.float64)
            z_arr = np.asarray(z, dtype=np.float64)
            verts = np.column_stack([x_arr, y_arr, z_arr])
            tris = triangles
        else:
            verts = vertices
            tris = triangles if triangles is not None else indices
            if tris is None:
                raise ValueError("plot_trisurf/mesh3d requires triangle indices")

        self._handle.add_mesh3d(
            self._id,
            verts,
            tris,
            vertex_colors=vertex_colors,
            face_color=face_color if face_color is not None else color,
            alpha=float(alpha),
            label=label,
        )
        return self

    mesh3d = plot_trisurf

    def bar3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        dx: Any,
        dy: Any,
        dz: Any,
        **kwargs: Any,
    ) -> Any:
        """Render 3D rectangular prism bars using the native 3D mesh Z-buffer."""
        from . import plot3d as _plot3d

        return _plot3d.bar3d(self, x, y, z, dx, dy, dz, **kwargs)

    def quiver3d(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        U: Any,
        V: Any,
        W: Any,
        **kwargs: Any,
    ) -> Any:
        """Render 3D vector arrows with shafts and arrowheads."""
        from . import plot3d as _plot3d

        return _plot3d.quiver3d(self, X, Y, Z, U, V, W, **kwargs)

    def contour3d(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        **kwargs: Any,
    ) -> Any:
        """Render 3D contour isolines (with optional wall projection via `zdir`/`offset`)."""
        from . import plot3d as _plot3d

        return _plot3d.contour3d(self, X, Y, Z, **kwargs)

    def voxels(
        self,
        filled: Any,
        **kwargs: Any,
    ) -> Any:
        """Render exposed exterior faces of a 3D boolean voxel grid."""
        from . import plot3d as _plot3d

        return _plot3d.voxels(self, filled, **kwargs)

    def view_init(
        self,
        elev: float | None = None,
        azim: float | None = None,
        *,
        distance: float | None = None,
        fov: float | None = None,
        orthographic: bool | None = None,
    ) -> Axes:
        """Configure the 3D camera elevation, azimuth, distance, FOV, and projection."""
        self._is_3d = True
        self._handle.set_camera3d(
            self._id,
            elev=elev,
            azim=azim,
            distance=distance,
            fov=fov,
            orthographic=orthographic,
        )
        return self

    # ------------------------------------------------------------------
    # UltraPlot `format(...)` & Matplotlib Setters
    # ------------------------------------------------------------------

    def format(
        self,
        *,
        title: str | None = None,
        centertitle: str | None = None,
        title_align: str | None = None,
        ltitle: str | None = None,
        lefttitle: str | None = None,
        rtitle: str | None = None,
        righttitle: str | None = None,
        ultitle: str | None = None,
        upperlefttitle: str | None = None,
        uctitle: str | None = None,
        uppercentertitle: str | None = None,
        urtitle: str | None = None,
        upperrighttitle: str | None = None,
        lltitle: str | None = None,
        lowerlefttitle: str | None = None,
        lctitle: str | None = None,
        lowercentertitle: str | None = None,
        lrtitle: str | None = None,
        lowerrighttitle: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        zlabel: str | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        zlim: tuple[float, float] | None = None,
        xmin: float | None = None,
        xmax: float | None = None,
        ymin: float | None = None,
        ymax: float | None = None,
        xbounds: tuple[float, float] | None = None,
        ybounds: tuple[float, float] | None = None,
        xscale: Any = None,
        yscale: Any = None,
        zscale: Any = None,
        grid: bool | None = None,
        xgrid: bool | None = None,
        ygrid: bool | None = None,
        minor: bool | None = None,
        xminor: bool | None = None,
        yminor: bool | None = None,
        gridminor: bool | None = None,
        xgridminor: bool | None = None,
        ygridminor: bool | None = None,
        xtickminor: bool | None = None,
        ytickminor: bool | None = None,
        spines: Any = None,
        xrotation: float | None = None,
        yrotation: float | None = None,
        tick_rotation_x: float | None = None,
        tick_rotation_y: float | None = None,
        xtickloc: str | None = None,
        ytickloc: str | None = None,
        tickdir: str | None = None,
        xtickdir: str | None = None,
        ytickdir: str | None = None,
        ticklen: float | str | None = None,
        xticklen: float | str | None = None,
        yticklen: float | str | None = None,
        tickwidth: float | str | None = None,
        xtickwidth: float | str | None = None,
        ytickwidth: float | str | None = None,
        titlepad: float | str | None = None,
        titleborder: bool | None = None,
        titlebbox: bool | None = None,
        abcborder: bool | None = None,
        abcbbox: bool | None = None,
        xspineloc: Any = None,
        yspineloc: Any = None,
        labelsize: float | str | None = None,
        xlabelsize: float | str | None = None,
        ylabelsize: float | str | None = None,
        labelcolor: str | None = None,
        xlabelcolor: str | None = None,
        ylabelcolor: str | None = None,
        color: str | None = None,
        xcolor: str | None = None,
        ycolor: str | None = None,
        ticklabelsize: float | str | None = None,
        xticklabelsize: float | str | None = None,
        yticklabelsize: float | str | None = None,
        abc: bool | str | None = None,
        abcloc: str | None = None,
        aspect: Any = None,
        xticks: Any = None,
        yticks: Any = None,
        xticklabels: Sequence[str] | None = None,
        yticklabels: Sequence[str] | None = None,
        xlocator: Any = None,
        ylocator: Any = None,
        xformatter: Any = None,
        yformatter: Any = None,
        facecolor: str | None = None,
        margin: float | None = None,
        xmargin: float | None = None,
        ymargin: float | None = None,
        cycle: Any = None,
        xreverse: bool | None = None,
        invert_x: bool | None = None,
        yreverse: bool | None = None,
        invert_y: bool | None = None,
        norm: Any = None,
        color_norm: Any = None,
        hatch: str | None = None,
        # Polar / Taylor convenience kwargs
        rlim: tuple[float, float] | None = None,
        rmin: float | None = None,
        rmax: float | None = None,
        r0: float | None = None,
        rlines: Any = None,
        rlabelpos: float | None = None,
        rborder: bool | None = None,
        rscale: str | None = None,
        theta0: float | str | None = None,
        thetadir: float | int | str | None = None,
        thetalim: tuple[float, float] | None = None,
        thetamin: float | None = None,
        thetamax: float | None = None,
        thetalines: Any = None,
        theta_step_deg: float | None = None,
        rgrid: bool | None = None,
        thetagrid: bool | None = None,
        rlabel: str | None = None,
        thetalabel: str | None = None,
        corrlabel: str | None = None,
        thetaunit: str | None = None,
        quadrant: int | str | None = None,
        corrlocator: Any = None,
        corr_ticks: Sequence[float] | None = None,
        ref_std: float | None = None,
        refstd: float | None = None,
        show_rmsd: bool | None = None,
        # Geo convenience kwargs
        lon0: float | None = None,
        center_lon: float | None = None,
        lonlim: tuple[float, float] | None = None,
        latlim: tuple[float, float] | None = None,
        boundinglat: float | None = None,
        extent: Sequence[float] | None = None,
        lonlines: Any = None,
        lon_step: float | None = None,
        latlines: Any = None,
        lat_step: float | None = None,
        coast: bool | None = None,
        borders: bool | None = None,
        innerborders: bool | str | None = None,
        rivers: bool | None = None,
        lakes: bool | None = None,
        land: Any = None,
        landcolor: str | None = None,
        ocean: Any = None,
        oceancolor: str | None = None,
        coastcolor: str | None = None,
        bordercolor: str | None = None,
        innerborderscolor: str | None = None,
        rivercolor: str | None = None,
        lakecolor: str | None = None,
        longrid: bool | None = None,
        latgrid: bool | None = None,
        geogridminor: bool | None = None,
        labels: Any = None,
        lonlabels: Any = None,
        latlabels: Any = None,
        dms: bool | None = None,
        round: bool | None = None,
        round_boundary: bool | None = None,
    ) -> Axes:
        """Configure axes formatting using UltraPlot-style keyword arguments."""
        eff_title = title if title is not None else centertitle
        eff_ltitle = ltitle if ltitle is not None else lefttitle
        eff_rtitle = rtitle if rtitle is not None else righttitle
        eff_ultitle = ultitle if ultitle is not None else upperlefttitle
        eff_uctitle = uctitle if uctitle is not None else uppercentertitle
        eff_urtitle = urtitle if urtitle is not None else upperrighttitle
        eff_lltitle = lltitle if lltitle is not None else lowerlefttitle
        eff_lctitle = lctitle if lctitle is not None else lowercentertitle
        eff_lrtitle = lrtitle if lrtitle is not None else lowerrighttitle

        gx = xgrid if xgrid is not None else (grid if grid is not None else thetagrid)
        gy = ygrid if ygrid is not None else (grid if grid is not None else rgrid)
        gmx = xgridminor if xgridminor is not None else gridminor
        gmy = ygridminor if ygridminor is not None else gridminor
        mx = (
            xminor
            if xminor is not None
            else (xtickminor if xtickminor is not None else minor)
        )
        my = (
            yminor
            if yminor is not None
            else (ytickminor if ytickminor is not None else minor)
        )
        ix = invert_x if invert_x is not None else xreverse
        iy = invert_y if invert_y is not None else yreverse
        if ix is not None:
            self._invert_x = bool(ix)
        if iy is not None:
            self._invert_y = bool(iy)
        rot_x = tick_rotation_x if tick_rotation_x is not None else xrotation
        rot_y = tick_rotation_y if tick_rotation_y is not None else yrotation
        if rot_y is not None:
            self._yrotation = float(rot_y)
        marg_x = xmargin if xmargin is not None else margin
        marg_y = ymargin if ymargin is not None else margin
        resolved_norm = _unwrap_megaplot_spec(color_norm if color_norm is not None else norm)
        resolved_xscale = _unwrap_megaplot_spec(xscale)
        resolved_yscale = _unwrap_megaplot_spec(yscale)
        resolved_zscale = _unwrap_megaplot_spec(zscale)
        resolved_cycle = resolve_cycle_spec(cycle)

        # Merge xmin/xmax and ymin/ymax (keep xbounds/ybounds routed to Rust x_bounds/y_bounds!)
        eff_xlim: tuple[float, float] | None = (
            (float(xlim[0]), float(xlim[1])) if xlim is not None else None
        )
        eff_ylim: tuple[float, float] | None = (
            (float(ylim[0]), float(ylim[1])) if ylim is not None else None
        )
        eff_xbounds: tuple[float, float] | None = (
            (float(xbounds[0]), float(xbounds[1])) if xbounds is not None else None
        )
        eff_ybounds: tuple[float, float] | None = (
            (float(ybounds[0]), float(ybounds[1])) if ybounds is not None else None
        )

        # Lazy layout lookup only when needed for xmin/xmax/ymin/ymax or fallback locator/formatter
        cached_layout: dict[str, Any] | None = None

        def _get_ax_layout() -> dict[str, Any] | None:
            nonlocal cached_layout
            if cached_layout is None:
                try:
                    full_layout = json.loads(self._handle.layout_json())
                    cached_layout = _find_axes_layout_entry(full_layout, self._id)
                except Exception:
                    return None
            return cached_layout

        if eff_xlim is None and (xmin is not None or xmax is not None):
            ax_lay = _get_ax_layout()
            cur_x = ax_lay.get("x_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
            eff_xlim = (float(cur_x[0]), float(cur_x[1]))
        if eff_xlim is not None and (xmin is not None or xmax is not None):
            eff_xlim = (
                float(xmin) if xmin is not None else eff_xlim[0],
                float(xmax) if xmax is not None else eff_xlim[1],
            )

        if eff_ylim is None and (ymin is not None or ymax is not None):
            ax_lay = _get_ax_layout()
            cur_y = ax_lay.get("y_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
            eff_ylim = (float(cur_y[0]), float(cur_y[1]))
        if eff_ylim is not None and (ymin is not None or ymax is not None):
            eff_ylim = (
                float(ymin) if ymin is not None else eff_ylim[0],
                float(ymax) if ymax is not None else eff_ylim[1],
            )

        # Route Polar configuration directly to Rust `configure_polar`
        eff_theta0 = _parse_polar_theta0(theta0)
        eff_thetadir = _parse_polar_thetadir(thetadir)
        eff_thetalim: tuple[float, float] | None = (
            (float(thetalim[0]), float(thetalim[1])) if thetalim is not None else None
        )
        if thetamin is not None or thetamax is not None:
            if eff_thetalim is not None:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else eff_thetalim[0],
                    float(thetamax) if thetamax is not None else eff_thetalim[1],
                )
            else:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else 0.0,
                    float(thetamax) if thetamax is not None else 360.0,
                )
        eff_r_scale_log = _parse_polar_rscale(rscale)
        eff_theta_step = _coerce_step_deg(
            theta_step_deg if theta_step_deg is not None else thetalines
        )
        if any(
            v is not None
            for v in (
                eff_theta0,
                eff_thetadir,
                eff_thetalim,
                r0,
                rlabelpos,
                rborder,
                eff_r_scale_log,
                eff_theta_step,
                thetalabel,
                rlabel,
            )
        ):
            self._handle.configure_polar(
                self._id,
                theta0_deg=eff_theta0,
                theta_dir=eff_thetadir,
                thetalim=eff_thetalim,
                r0=float(r0) if r0 is not None else None,
                r_label_pos_deg=float(rlabelpos) if rlabelpos is not None else None,
                show_r_border=bool(rborder) if rborder is not None else None,
                r_scale_log=eff_r_scale_log,
                theta_step_deg=eff_theta_step,
                theta_label=str(thetalabel) if thetalabel is not None else None,
                r_label=str(rlabel) if rlabel is not None else None,
            )

        # Apply Taylor / Geo / Globe3D projection updates when relevant kwargs are passed
        eff_center_lon = (
            float(center_lon)
            if center_lon is not None
            else (float(lon0) if lon0 is not None else None)
        )
        eff_lonlim: tuple[float, float] | None = (
            (float(lonlim[0]), float(lonlim[1])) if lonlim is not None else None
        )
        eff_latlim: tuple[float, float] | None = (
            (float(latlim[0]), float(latlim[1])) if latlim is not None else None
        )
        if extent is not None and len(extent) == 4:
            if eff_lonlim is None:
                eff_lonlim = (float(extent[0]), float(extent[1]))
            if eff_latlim is None:
                eff_latlim = (float(extent[2]), float(extent[3]))
        eff_lon_step = _coerce_step_deg(lon_step if lon_step is not None else lonlines)
        eff_lat_step = _coerce_step_deg(lat_step if lat_step is not None else latlines)
        eff_round = round_boundary if round_boundary is not None else round
        eff_geo_minor = geogridminor if geogridminor is not None else gridminor
        show_geo_labels, show_lon_labels, show_lat_labels = _parse_geo_labels(
            labels, lonlabels, latlabels
        )
        eff_geo_ocean = _resolve_geo_color_arg(ocean, oceancolor, "#eaf3fa")
        eff_geo_land = _resolve_geo_color_arg(land, landcolor, "#e6e1d3")
        eff_innerborders: bool | None
        eff_innerborders_color: str | None
        if isinstance(innerborders, str):
            if innerborders.strip().lower() in ("none", "false", ""):
                eff_innerborders = False
                eff_innerborders_color = innerborderscolor
            else:
                eff_innerborders = True
                eff_innerborders_color = (
                    innerborderscolor if innerborderscolor is not None else innerborders
                )
        elif innerborders is not None:
            eff_innerborders = bool(innerborders)
            eff_innerborders_color = innerborderscolor
        else:
            eff_innerborders = True if innerborderscolor is not None else None
            eff_innerborders_color = innerborderscolor

        has_geo_kwargs = any(
            v is not None
            for v in (
                eff_center_lon,
                coast,
                longrid,
                latgrid,
                eff_geo_ocean,
                eff_geo_land,
                borders,
                eff_innerborders,
                rivers,
                eff_lonlim,
                eff_latlim,
                boundinglat,
                eff_lon_step,
                eff_lat_step,
                show_geo_labels,
                show_lon_labels,
                show_lat_labels,
                dms,
                lakes,
                eff_round,
                eff_geo_minor,
                coastcolor,
                bordercolor,
                eff_innerborders_color,
                rivercolor,
                lakecolor,
            )
        )
        eff_quadrant = _parse_taylor_quadrant(quadrant)
        eff_ref_std = ref_std if ref_std is not None else refstd
        eff_corr_ticks = _parse_taylor_corr_ticks(
            corr_ticks if corr_ticks is not None else corrlocator
        )
        has_taylor_kwargs = any(
            v is not None
            for v in (
                eff_quadrant,
                eff_ref_std,
                show_rmsd,
                rlim,
                rmin,
                rmax,
                eff_corr_ticks,
                thetaunit,
                corrlabel,
            )
        )

        if has_geo_kwargs or has_taylor_kwargs:
            spec_axes = None
            try:
                spec_doc = json.loads(self._handle.to_json())
                for ax_item in spec_doc.get("axes", ()):
                    if int(ax_item.get("id", -1)) == self._id:
                        spec_axes = ax_item
                        break
            except Exception:
                spec_axes = None
            proj_obj = spec_axes.get("projection") if isinstance(spec_axes, dict) else None

            if isinstance(proj_obj, dict) and "Taylor" in proj_obj and has_taylor_kwargs:
                new_std_max: float | None = None
                if rlim is not None:
                    new_std_max = float(rlim[1])
                elif rmax is not None:
                    new_std_max = float(rmax)
                self._handle.configure_taylor(
                    self._id,
                    quadrant=eff_quadrant,
                    ref_std=float(eff_ref_std) if eff_ref_std is not None else None,
                    show_rmsd=bool(show_rmsd) if show_rmsd is not None else None,
                    std_max=new_std_max,
                    corr_ticks=eff_corr_ticks,
                    theta_unit=str(thetaunit) if thetaunit is not None else None,
                    corr_label=str(corrlabel) if corrlabel is not None else None,
                )
            elif rlim is not None or rmin is not None or rmax is not None:
                if eff_ylim is None:
                    if rlim is not None:
                        eff_ylim = (float(rlim[0]), float(rlim[1]))
                    else:
                        r_lo = float(rmin) if rmin is not None else 0.0
                        r_hi = float(rmax) if rmax is not None else 1.0
                        eff_ylim = (r_lo, r_hi)

            if isinstance(proj_obj, dict) and "Geo" in proj_obj and has_geo_kwargs:
                show_grat = (
                    bool(longrid or latgrid)
                    if (longrid is not None or latgrid is not None)
                    else None
                )
                self._handle.configure_geo(
                    self._id,
                    center_lon=eff_center_lon,
                    show_coastlines=bool(coast) if coast is not None else None,
                    show_graticules=show_grat,
                    ocean_color=eff_geo_ocean,
                    land_color=eff_geo_land,
                    show_borders=bool(borders) if borders is not None else None,
                    show_rivers=bool(rivers) if rivers is not None else None,
                    lonlim=eff_lonlim,
                    latlim=eff_latlim,
                    boundinglat=float(boundinglat) if boundinglat is not None else None,
                    lon_step=eff_lon_step,
                    lat_step=eff_lat_step,
                    show_labels=show_geo_labels,
                    show_lon_labels=show_lon_labels,
                    show_lat_labels=show_lat_labels,
                    dms=bool(dms) if dms is not None else None,
                    show_lakes=bool(lakes) if lakes is not None else None,
                    round_boundary=bool(eff_round) if eff_round is not None else None,
                    show_minor_graticules=(
                        bool(eff_geo_minor) if eff_geo_minor is not None else None
                    ),
                    coast_color=str(coastcolor) if coastcolor is not None else None,
                    border_color=str(bordercolor) if bordercolor is not None else None,
                    river_color=str(rivercolor) if rivercolor is not None else None,
                    lake_color=str(lakecolor) if lakecolor is not None else None,
                    innerborders=eff_innerborders,
                    innerborders_color=(
                        str(eff_innerborders_color)
                        if eff_innerborders_color is not None
                        else None
                    ),
                )
            elif isinstance(proj_obj, dict) and "Globe3D" in proj_obj and any(
                v is not None
                for v in (coast, borders, rivers, land, landcolor, ocean, oceancolor, longrid, latgrid)
            ):
                g_cfg = proj_obj["Globe3D"]
                cam = g_cfg.get("camera") or {}
                show_grat = (
                    bool(longrid or latgrid)
                    if (longrid is not None or latgrid is not None)
                    else bool(g_cfg.get("show_graticules", True))
                )
                globe_ocean = (
                    eff_geo_ocean
                    if eff_geo_ocean is not None
                    else _color_obj_to_hex(g_cfg.get("ocean_color"))
                )
                globe_land = (
                    eff_geo_land
                    if eff_geo_land is not None
                    else _color_obj_to_hex(g_cfg.get("land_color"))
                )
                self._handle.set_axes_projection_globe(
                    self._id,
                    elev=cam.get("elev_deg"),
                    azim=cam.get("azim_deg"),
                    distance=cam.get("distance"),
                    show_coastlines=bool(coast) if coast is not None else bool(g_cfg.get("show_coastlines", True)),
                    show_graticules=show_grat,
                    ocean_color=globe_ocean,
                    land_color=globe_land,
                    show_borders=bool(borders) if borders is not None else bool(g_cfg.get("show_borders", False)),
                    show_rivers=bool(rivers) if rivers is not None else bool(g_cfg.get("show_rivers", False)),
                )

        # Route live declarative Rust LocatorSpec / FormatterSpec when available;
        # fall back to eager Python evaluation only for callables/formatters without a Rust spec.
        eff_xticks: Any = xticks
        eff_yticks: Any = yticks
        if eff_yticks is None and rlines is not None:
            if isinstance(rlines, (int, float, np.integer, np.floating)):
                step_r = float(rlines)
                if step_r > 0.0:
                    r_lo_lim, r_hi_lim = (
                        (float(rlim[0]), float(rlim[1]))
                        if rlim is not None
                        else (
                            eff_ylim
                            if eff_ylim is not None
                            else (0.0, float(rmax) if rmax is not None else 1.0)
                        )
                    )
                    k0 = int(np.ceil((r_lo_lim - 1e-9) / step_r))
                    k1 = int(np.floor((r_hi_lim + 1e-9) / step_r))
                    eff_yticks = [float(np.round(k * step_r, 10)) for k in range(k0, k1 + 1)]
            elif isinstance(rlines, (list, tuple, np.ndarray)):
                eff_yticks = [float(v) for v in np.asarray(rlines, dtype=np.float64).ravel()]
        eff_xticklabels: list[str] | None = list(xticklabels) if xticklabels is not None else None
        eff_yticklabels: list[str] | None = list(yticklabels) if yticklabels is not None else None
        eff_x_locator: Any = None
        eff_y_locator: Any = None
        eff_x_formatter: Any = None
        eff_y_formatter: Any = None
        loc_x_obj: Any = None
        loc_y_obj: Any = None

        if eff_xticks is None and xlocator is not None:
            eff_x_locator, loc_x_obj = _extract_locator_spec(xlocator)
            if eff_x_locator is None and loc_x_obj is not None:
                if eff_xlim is not None:
                    lo_x, hi_x = eff_xlim
                else:
                    ax_lay = _get_ax_layout()
                    bx = ax_lay.get("x_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
                    lo_x, hi_x = float(bx[0]), float(bx[1])
                eff_xticks = [float(v) for v in loc_x_obj.tick_values(lo_x, hi_x)]

        if eff_yticks is None and ylocator is not None:
            eff_y_locator, loc_y_obj = _extract_locator_spec(ylocator)
            if eff_y_locator is None and loc_y_obj is not None:
                if eff_ylim is not None:
                    lo_y, hi_y = eff_ylim
                else:
                    ax_lay = _get_ax_layout()
                    by = ax_lay.get("y_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
                    lo_y, hi_y = float(by[0]), float(by[1])
                eff_yticks = [float(v) for v in loc_y_obj.tick_values(lo_y, hi_y)]

        if eff_xticklabels is None and xformatter is not None:
            eff_x_formatter, fmt_x_obj = _extract_formatter_spec(xformatter)
            if eff_x_formatter is None and fmt_x_obj is not None:
                if eff_xticks is not None:
                    x_vals = [float(v) for v in eff_xticks]
                elif loc_x_obj is not None:
                    if eff_xlim is not None:
                        lo_x, hi_x = eff_xlim
                    else:
                        ax_lay = _get_ax_layout()
                        bx = ax_lay.get("x_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
                        lo_x, hi_x = float(bx[0]), float(bx[1])
                    x_vals = [float(v) for v in loc_x_obj.tick_values(lo_x, hi_x)]
                else:
                    ax_lay = _get_ax_layout()
                    maj = ((ax_lay or {}).get("x_ticks") or {}).get("major") or []
                    x_vals = [float(t["value"]) for t in maj]
                eff_xticklabels = fmt_x_obj.format_ticks(x_vals)

        if eff_yticklabels is None and yformatter is not None:
            eff_y_formatter, fmt_y_obj = _extract_formatter_spec(yformatter)
            if eff_y_formatter is None and fmt_y_obj is not None:
                if eff_yticks is not None:
                    y_vals = [float(v) for v in eff_yticks]
                elif loc_y_obj is not None:
                    if eff_ylim is not None:
                        lo_y, hi_y = eff_ylim
                    else:
                        ax_lay = _get_ax_layout()
                        by = ax_lay.get("y_bounds", [0.0, 1.0]) if ax_lay is not None else [0.0, 1.0]
                        lo_y, hi_y = float(by[0]), float(by[1])
                    y_vals = [float(v) for v in loc_y_obj.tick_values(lo_y, hi_y)]
                else:
                    ax_lay = _get_ax_layout()
                    maj = ((ax_lay or {}).get("y_ticks") or {}).get("major") or []
                    y_vals = [float(t["value"]) for t in maj]
                eff_yticklabels = fmt_y_obj.format_ticks(y_vals)

        eff_abc: str | None = None
        if abc is False:
            eff_abc = ""
        elif abc is True:
            rc_abc = rc["abc"]
            eff_abc = str(rc_abc) if isinstance(rc_abc, str) and rc_abc else "a."
        elif abc is not None:
            eff_abc = str(abc)

        self._handle.format_axes(
            self._id,
            title=eff_title,
            title_align=title_align,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            xlim=eff_xlim,
            ylim=eff_ylim,
            zlim=(float(zlim[0]), float(zlim[1])) if zlim is not None else None,
            xscale=resolved_xscale,
            yscale=resolved_yscale,
            zscale=resolved_zscale,
            invert_x=ix,
            invert_y=iy,
            aspect=aspect,
            grid_x=gx,
            grid_y=gy,
            minor_ticks_x=mx,
            minor_ticks_y=my,
            spines=spines,
            xticks=eff_xticks,
            yticks=eff_yticks,
            xticklabels=eff_xticklabels,
            yticklabels=eff_yticklabels,
            tick_rotation_x=float(rot_x) if rot_x is not None else None,
            facecolor=facecolor,
            margin_x=float(marg_x) if marg_x is not None else None,
            margin_y=float(marg_y) if marg_y is not None else None,
            cycle=resolved_cycle,
            color_norm=resolved_norm,
            hatch=hatch,
            grid_minor_x=gmx,
            grid_minor_y=gmy,
            tick_rotation_y=float(rot_y) if rot_y is not None else None,
            x_tick_loc=xtickloc,
            y_tick_loc=ytickloc,
            tick_dir_x=xtickdir if xtickdir is not None else tickdir,
            tick_dir_y=ytickdir if ytickdir is not None else tickdir,
            x_bounds=eff_xbounds,
            y_bounds=eff_ybounds,
            x_spine_loc=str(xspineloc) if xspineloc is not None else None,
            y_spine_loc=str(yspineloc) if yspineloc is not None else None,
            xlabel_size=_coerce_unit_pt(xlabelsize if xlabelsize is not None else labelsize),
            ylabel_size=_coerce_unit_pt(ylabelsize if ylabelsize is not None else labelsize),
            xlabel_color=xlabelcolor if xlabelcolor is not None else labelcolor,
            ylabel_color=ylabelcolor if ylabelcolor is not None else labelcolor,
            tick_label_size_x=_coerce_unit_pt(xticklabelsize if xticklabelsize is not None else ticklabelsize),
            tick_label_size_y=_coerce_unit_pt(yticklabelsize if yticklabelsize is not None else ticklabelsize),
            abc=eff_abc,
            abcloc=abcloc,
            x_locator=eff_x_locator,
            y_locator=eff_y_locator,
            x_formatter=eff_x_formatter,
            y_formatter=eff_y_formatter,
            x_color=xcolor if xcolor is not None else color,
            y_color=ycolor if ycolor is not None else color,
            xtick_len_pt=_coerce_unit_pt(xticklen if xticklen is not None else ticklen),
            ytick_len_pt=_coerce_unit_pt(yticklen if yticklen is not None else ticklen),
            xtick_width_pt=_coerce_unit_pt(xtickwidth if xtickwidth is not None else tickwidth),
            ytick_width_pt=_coerce_unit_pt(ytickwidth if ytickwidth is not None else tickwidth),
            title_pad_pt=_coerce_unit_pt(titlepad),
            title_border=bool(titleborder) if titleborder is not None else None,
            title_bbox=bool(titlebbox) if titlebbox is not None else None,
            abc_border=bool(abcborder) if abcborder is not None else None,
            abc_bbox=bool(abcbbox) if abcbbox is not None else None,
        )

        if any(
            t is not None
            for t in (
                eff_ltitle,
                eff_rtitle,
                eff_ultitle,
                eff_uctitle,
                eff_urtitle,
                eff_lltitle,
                eff_lctitle,
                eff_lrtitle,
            )
        ):
            self._handle.set_axes_extra_titles(
                self._id,
                ltitle=eff_ltitle,
                rtitle=eff_rtitle,
                ultitle=eff_ultitle,
                uctitle=eff_uctitle,
                urtitle=eff_urtitle,
                lltitle=eff_lltitle,
                lctitle=eff_lctitle,
                lrtitle=eff_lrtitle,
            )
        return self

    def set_title(self, label: str, loc: str | None = None, align: str | None = None) -> Axes:
        self._handle.format_axes(self._id, title=label, title_align=align or loc)
        return self

    def set_xlabel(self, xlabel: str) -> Axes:
        self._handle.format_axes(self._id, xlabel=xlabel)
        return self

    def set_ylabel(self, ylabel: str) -> Axes:
        self._handle.format_axes(self._id, ylabel=ylabel)
        return self

    def set_zlabel(self, zlabel: str) -> Axes:
        self._handle.format_axes(self._id, zlabel=zlabel)
        return self

    def set_xlim(self, left: Any = None, right: float | None = None) -> Axes:
        if right is None and isinstance(left, (tuple, list, np.ndarray)):
            lo, hi = float(left[0]), float(left[1])
        else:
            lo, hi = float(left), float(right)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, xlim=(lo, hi))
        return self

    def set_ylim(self, bottom: Any = None, top: float | None = None) -> Axes:
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            lo, hi = float(bottom[0]), float(bottom[1])
        else:
            lo, hi = float(bottom), float(top)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, ylim=(lo, hi))
        return self

    def set_zlim(self, bottom: Any = None, top: float | None = None) -> Axes:
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            lo, hi = float(bottom[0]), float(bottom[1])
        else:
            lo, hi = float(bottom), float(top)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, zlim=(lo, hi))
        return self

    def set_xscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_megaplot_spec(value)
        spec: Any = {"kind": unwrapped, **kwargs} if (kwargs and isinstance(unwrapped, str)) else unwrapped
        self._handle.format_axes(self._id, xscale=spec)
        return self

    def set_yscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_megaplot_spec(value)
        spec: Any = {"kind": unwrapped, **kwargs} if (kwargs and isinstance(unwrapped, str)) else unwrapped
        self._handle.format_axes(self._id, yscale=spec)
        return self

    def set_zscale(self, value: Any, **kwargs: Any) -> Axes:
        unwrapped = _unwrap_megaplot_spec(value)
        spec: Any = {"kind": unwrapped, **kwargs} if (kwargs and isinstance(unwrapped, str)) else unwrapped
        self._handle.format_axes(self._id, zscale=spec)
        return self

    def grid(self, visible: bool = True, axis: str = "both") -> Axes:
        ax_norm = axis.strip().lower()
        gx = bool(visible) if ax_norm in ("both", "x") else None
        gy = bool(visible) if ax_norm in ("both", "y") else None
        self._handle.format_axes(self._id, grid_x=gx, grid_y=gy)
        return self

    def invert_xaxis(self) -> Axes:
        self._invert_x = not self._invert_x
        self._handle.format_axes(self._id, invert_x=self._invert_x)
        return self

    def invert_yaxis(self) -> Axes:
        self._invert_y = not self._invert_y
        self._handle.format_axes(self._id, invert_y=self._invert_y)
        return self

    def set_aspect(self, aspect: Any) -> Axes:
        self._handle.format_axes(self._id, aspect=aspect)
        return self

    def set_xticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        self._handle.format_axes(
            self._id,
            xticks=ticks,
            xticklabels=list(labels) if labels is not None else None,
        )
        return self

    def set_yticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        self._handle.format_axes(
            self._id,
            yticks=ticks,
            yticklabels=list(labels) if labels is not None else None,
        )
        return self

    def set_xticklabels(self, labels: Sequence[str]) -> Axes:
        self._handle.format_axes(self._id, xticklabels=list(labels))
        return self

    def set_yticklabels(self, labels: Sequence[str]) -> Axes:
        self._handle.format_axes(self._id, yticklabels=list(labels))
        return self

    def set_facecolor(self, color: str) -> Axes:
        self._handle.format_axes(self._id, facecolor=color)
        return self

    def tick_params(
        self,
        axis: str = "both",
        which: str = "major",
        **kwargs: Any,
    ) -> Axes:
        """Configure ticks and tick labels (Matplotlib `tick_params` translated to `self.format(...)`)."""
        ax_norm = str(axis).strip().lower()
        if ax_norm not in ("both", "x", "y"):
            raise ValueError(f"tick_params axis must be 'both', 'x', or 'y', got {axis!r}")
        which_norm = str(which).strip().lower()
        if which_norm not in ("major", "minor", "both"):
            raise ValueError(f"tick_params which must be 'major', 'minor', or 'both', got {which!r}")

        self._tick_params_meta[(ax_norm, which_norm)] = dict(kwargs)
        fmt_kw: dict[str, Any] = {}

        if which_norm in ("minor", "both"):
            if ax_norm in ("both", "x"):
                fmt_kw["xtickminor"] = True
            if ax_norm in ("both", "y"):
                fmt_kw["ytickminor"] = True

        direction = kwargs.get("direction")
        if direction is not None:
            if ax_norm == "both":
                fmt_kw["tickdir"] = str(direction)
            elif ax_norm == "x":
                fmt_kw["xtickdir"] = str(direction)
            else:
                fmt_kw["ytickdir"] = str(direction)

        color = kwargs.get("color", kwargs.get("colors"))
        if color is not None:
            if ax_norm == "both":
                fmt_kw["color"] = str(color)
            elif ax_norm == "x":
                fmt_kw["xcolor"] = str(color)
            else:
                fmt_kw["ycolor"] = str(color)

        labelsize = kwargs.get("labelsize")
        if labelsize is not None:
            if ax_norm == "both":
                fmt_kw["ticklabelsize"] = labelsize
            elif ax_norm == "x":
                fmt_kw["xticklabelsize"] = labelsize
            else:
                fmt_kw["yticklabelsize"] = labelsize

        labelcolor = kwargs.get("labelcolor", kwargs.get("colors"))
        if labelcolor is not None:
            if ax_norm == "both":
                fmt_kw["labelcolor"] = str(labelcolor)
            elif ax_norm == "x":
                fmt_kw["xlabelcolor"] = str(labelcolor)
            else:
                fmt_kw["ylabelcolor"] = str(labelcolor)

        rot = kwargs.get("labelrotation", kwargs.get("rotation"))
        if rot is not None:
            if ax_norm in ("both", "x"):
                fmt_kw["xrotation"] = float(rot)
            if ax_norm in ("both", "y"):
                fmt_kw["yrotation"] = float(rot)

        tlen = kwargs.get("length")
        if tlen is not None:
            if ax_norm == "both":
                fmt_kw["ticklen"] = float(tlen)
            elif ax_norm == "x":
                fmt_kw["xticklen"] = float(tlen)
            else:
                fmt_kw["yticklen"] = float(tlen)

        twidth = kwargs.get("width")
        if twidth is not None:
            if ax_norm == "both":
                fmt_kw["tickwidth"] = float(twidth)
            elif ax_norm == "x":
                fmt_kw["xtickwidth"] = float(twidth)
            else:
                fmt_kw["ytickwidth"] = float(twidth)

        if ax_norm in ("both", "x"):
            top_v = kwargs.get("top")
            bot_v = kwargs.get("bottom")
            ltop_v = kwargs.get("labeltop")
            lbot_v = kwargs.get("labelbottom")
            t_on = top_v if top_v is not None else ltop_v
            b_on = bot_v if bot_v is not None else lbot_v
            if t_on is True and b_on is False:
                fmt_kw["xtickloc"] = "top"
            elif b_on is True and t_on is False:
                fmt_kw["xtickloc"] = "bottom"
            elif t_on is True and b_on is None:
                fmt_kw["xtickloc"] = "top"
            elif b_on is True and t_on is None:
                fmt_kw["xtickloc"] = "bottom"

        if ax_norm in ("both", "y"):
            left_v = kwargs.get("left")
            right_v = kwargs.get("right")
            lleft_v = kwargs.get("labelleft")
            lright_v = kwargs.get("labelright")
            l_on = left_v if left_v is not None else lleft_v
            r_on = right_v if right_v is not None else lright_v
            if r_on is True and l_on is False:
                fmt_kw["ytickloc"] = "right"
            elif l_on is True and r_on is False:
                fmt_kw["ytickloc"] = "left"
            elif r_on is True and l_on is None:
                fmt_kw["ytickloc"] = "right"
            elif l_on is True and r_on is None:
                fmt_kw["ytickloc"] = "left"

        if fmt_kw:
            self.format(**fmt_kw)
        return self

    # ------------------------------------------------------------------
    # Guides (Legend & Colorbar)
    # ------------------------------------------------------------------

    def legend(
        self,
        *args: Any,
        loc: str | None = None,
        handles: Sequence[Any] | None = None,
        labels: Sequence[Any] | None = None,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
        order: str | None = None,
        center: bool | None = None,
        alphabetize: bool | None = None,
        reverse: bool | None = None,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        framealpha: float | None = None,
        frame_alpha: float | None = None,
        fancybox: bool | None = None,
        shadow: bool | None = None,
        align: str | None = None,
        queue: bool = False,
    ) -> Axes:
        """Add an axes-level legend, optionally accepting `(labels,)`, `(handles, labels)`, tuple handles, and `queue=True`."""
        if len(args) == 1:
            if isinstance(args[0], str):
                if loc is None:
                    loc = args[0]
            else:
                labels = args[0]
        elif len(args) == 2:
            handles, labels = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(f"legend() expected at most 2 positional arguments, got {len(args)}")

        eff_loc = loc if loc is not None else "ur"
        cols = ncols if ncols is not None else ncol
        eff_frameon = frameon if frameon is not None else frame
        eff_frame_alpha = frame_alpha if frame_alpha is not None else framealpha

        entries = _build_legend_entries(handles=handles, labels=labels)
        if entries is not None:
            self._last_legend_entries = entries

        leg_kw: dict[str, Any] = {
            "loc": eff_loc,
            "title": title,
            "ncols": cols,
            "frameon": bool(eff_frameon) if eff_frameon is not None else None,
            "fontsize": float(fontsize) if fontsize is not None else None,
            "entries": entries,
            "order": str(order) if order is not None else None,
            "center": bool(center) if center is not None else None,
            "alphabetize": bool(alphabetize) if alphabetize is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "facecolor": facecolor,
            "edgecolor": edgecolor,
            "frame_alpha": float(eff_frame_alpha) if eff_frame_alpha is not None else None,
            "fancybox": bool(fancybox) if fancybox is not None else None,
            "shadow": bool(shadow) if shadow is not None else None,
            "align": str(align) if align is not None else None,
        }

        target_key = ("axes", self._id, None, None, None, None)
        norm_loc = _normalize_guide_loc(eff_loc, "ur")
        if self._figure is not None and hasattr(self._figure, "_handle_legend_queue"):
            self._figure._handle_legend_queue(
                target_key=target_key,
                norm_loc=norm_loc,
                queue=bool(queue),
                leg_kw=leg_kw,
                auto_axes_id=self._id,
            )
        else:
            self._handle.add_legend(
                target_kind="axes",
                axes_id=self._id,
                **leg_kw,
            )
        return self

    add_legend = legend

    def entrylegend(self, entries: Any, **kwargs: Any) -> Axes:
        """Add a legend constructed from explicit `LegendEntry` items."""
        from . import legends as _legends

        return _legends.entrylegend(self, entries, **kwargs)  # type: ignore[return-value]

    def catlegend(self, labels: Any, colors: Any = None, **kwargs: Any) -> Axes:
        """Add a categorical swatch legend."""
        from . import legends as _legends

        return _legends.catlegend(self, labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def numlegend(self, values: Any, **kwargs: Any) -> Axes:
        """Add a numeric-level legend sampled from a colormap."""
        from . import legends as _legends

        return _legends.numlegend(self, values, **kwargs)  # type: ignore[return-value]

    def sizelegend(self, sizes: Any, **kwargs: Any) -> Axes:
        """Add a marker-size legend."""
        from . import legends as _legends

        return _legends.sizelegend(self, sizes, **kwargs)  # type: ignore[return-value]

    def geolegend(self, entries_or_labels: Any, colors: Any = None, **kwargs: Any) -> Axes:
        """Add a geographic / choropleth patch legend with optional hatches."""
        from . import legends as _legends

        return _legends.geolegend(self, entries_or_labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def colorbar(
        self,
        mappable: Mappable | str | Any | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        cmap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        ticks: Any = None,
        ticklabels: Sequence[str] | None = None,
        width: float | str | None = None,
        pad: float | str | None = None,
        extend: str | None = None,
        length: float | str | None = None,
        shrink: float | str | None = None,
        drawedges: bool | None = None,
        reverse: bool | None = None,
        tickloc: str | None = None,
        ticklen: float | str | None = None,
        tickdir: str | None = None,
        minorticks: bool | None = None,
        labelloc: str | None = None,
        labelweight: str | None = None,
        labelrotation: float | None = None,
        extendsize: float | str | None = None,
        extendfrac: float | None = None,
        extendrect: bool | None = None,
        values: Any = None,
        center_levels: bool | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        framealpha: float | None = None,
        discrete: bool | None = None,
        levels: Any = None,
        norm: Any = None,
        locator: Any = None,
        formatter: Any = None,
        format: Any = None,
        align: str | None = None,
        queue: bool = False,
    ) -> Axes:
        """Add an axes-level outer or inset (`loc='ul'|'ur'|'ll'|'lr'`) colorbar.

        Automatically draws discrete stepped color bands when given a `contourf` mappable,
        explicit `levels`, `values`, or `discrete=True` (matching UltraPlot).
        """
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"colorbar extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        if isinstance(mappable, str) or hasattr(mappable, "to_megaplot_name"):
            if cmap is None:
                cmap = mappable
            m = None
        else:
            m = mappable if mappable is not None else self._last_mappable
        resolved_cmap = (
            self._register_cmap(cmap, cmap_kw=cmap_kw)
            if (cmap is not None or cmap_kw)
            else (m.colormap if m is not None else self._default_cmap())
        )
        resolved_vmin = float(vmin) if vmin is not None else (m.vmin if m is not None else 0.0)
        resolved_vmax = float(vmax) if vmax is not None else (m.vmax if m is not None else 1.0)
        eff_side = side if side is not None else loc
        is_inset = str(eff_side).strip().lower() in _INSET_COLORBAR_LOCS
        raw_len = _coerce_colorbar_length(length if length is not None else shrink, is_inset=is_inset)
        inset_length = raw_len if is_inset else None
        outer_length_frac = (
            max(0.05, min(1.0, float(raw_len))) if (not is_inset and raw_len is not None) else None
        )
        eff_frame = frameon if frameon is not None else frame

        cb_norm: Any = _unwrap_megaplot_spec(norm) if norm is not None else None
        if cb_norm is None:
            if values is not None:
                val_arr = np.asarray(values, dtype=np.float64).ravel()
                val_edges = _compute_edges(val_arr).tolist()
                if len(val_edges) >= 2:
                    cb_norm = {"kind": "boundary", "boundaries": [float(v) for v in val_edges]}
                    if vmin is None:
                        resolved_vmin = float(val_edges[0])
                    if vmax is None:
                        resolved_vmax = float(val_edges[-1])
            elif levels is not None:
                if isinstance(levels, (int, np.integer)):
                    edges = np.linspace(resolved_vmin, resolved_vmax, max(2, int(levels)) + 1).tolist()
                else:
                    edges = [float(v) for v in np.asarray(levels, dtype=np.float64).ravel() if np.isfinite(v)]
                if len(edges) >= 2:
                    cb_norm = {"kind": "boundary", "boundaries": edges}
            elif discrete is True:
                if m is not None and m.norm is not None and getattr(m.norm, "kind", None) in ("boundary", "discrete"):
                    cb_norm = _unwrap_megaplot_spec(m.norm)
                else:
                    edges = (
                        m.levels
                        if (m is not None and m.levels is not None and len(m.levels) >= 2)
                        else np.linspace(resolved_vmin, resolved_vmax, 11).tolist()
                    )
                    if m is not None and m.norm is not None:
                        cb_norm = {
                            "kind": "discrete",
                            "boundaries": edges,
                            "inner": _unwrap_megaplot_spec(m.norm),
                        }
                    else:
                        cb_norm = {"kind": "boundary", "boundaries": edges}
            elif discrete is not False and m is not None and m.norm is not None and getattr(m.norm, "kind", None) in ("boundary", "discrete"):
                cb_norm = _unwrap_megaplot_spec(m.norm)
            elif discrete is not False and m is not None and m.levels is not None and len(m.levels) >= 2:
                if m.norm is not None:
                    cb_norm = {
                        "kind": "discrete",
                        "boundaries": m.levels,
                        "inner": _unwrap_megaplot_spec(m.norm),
                    }
                else:
                    cb_norm = {"kind": "boundary", "boundaries": m.levels}
            elif m is not None and m.norm is not None:
                cb_norm = _unwrap_megaplot_spec(m.norm)

        eff_ticks = ticks
        if center_levels and eff_ticks is None and isinstance(cb_norm, dict) and "boundaries" in cb_norm:
            b = cb_norm["boundaries"]
            if len(b) >= 2:
                eff_ticks = [0.5 * (float(b[i]) + float(b[i + 1])) for i in range(len(b) - 1)]

        cb_locator: Any = None
        if locator is not None:
            cb_locator, cb_loc_obj = _extract_locator_spec(locator)
            if cb_locator is None and cb_loc_obj is not None and eff_ticks is None:
                eff_ticks = [float(v) for v in cb_loc_obj.tick_values(resolved_vmin, resolved_vmax)]

        raw_formatter = formatter if formatter is not None else format
        cb_formatter: Any = None
        if raw_formatter is not None:
            cb_formatter, _ = _extract_formatter_spec(raw_formatter)
        elif ticklabels is not None:
            cb_formatter = {"kind": "fixed", "labels": [str(s) for s in ticklabels]}

        cb_kw: dict[str, Any] = {
            "side": eff_side,
            "colormap": resolved_cmap,
            "vmin": resolved_vmin,
            "vmax": resolved_vmax,
            "label": label,
            "ticks": eff_ticks,
            "width_pt": _coerce_unit_pt(width),
            "pad_pt": _coerce_unit_pt(pad),
            "extend": str(extend).strip().lower() if extend is not None else None,
            "length": inset_length,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "framealpha": float(framealpha) if framealpha is not None else None,
            "norm": cb_norm,
            "length_frac": outer_length_frac,
            "draw_edges": bool(drawedges) if drawedges is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "tick_loc": tickloc,
            "tick_len_pt": _coerce_unit_pt(ticklen),
            "tick_dir": str(tickdir) if tickdir is not None else None,
            "minor_ticks": bool(minorticks) if minorticks is not None else None,
            "label_loc": str(labelloc) if labelloc is not None else None,
            "label_weight": str(labelweight) if labelweight is not None else None,
            "label_rotation": float(labelrotation) if labelrotation is not None else None,
            "extend_size_pt": _coerce_unit_pt(extendsize)
            if extendsize is not None
            else (float(extendfrac) * 72.0 if extendfrac is not None else None),
            "extend_rect": bool(extendrect) if extendrect is not None else None,
            "locator": cb_locator,
            "formatter": cb_formatter,
            "align": str(align) if align is not None else None,
        }
        target_key = ("axes", self._id, None, None, None, None)
        norm_loc = _normalize_guide_loc(eff_side, "r")
        if self._figure is not None and hasattr(self._figure, "_handle_colorbar_queue"):
            self._figure._handle_colorbar_queue(
                target_key=target_key,
                norm_loc=norm_loc,
                queue=bool(queue),
                cb_kw=cb_kw,
                explicit_cmap=(cmap is not None or bool(cmap_kw)),
                explicit_vmin=(vmin is not None),
                explicit_vmax=(vmax is not None),
            )
        else:
            self._handle.add_colorbar(
                target_kind="axes",
                axes_id=self._id,
                **cb_kw,
            )
        return self

    # ------------------------------------------------------------------
    # Astropy WCSAxes Drop-In Proxy API
    # ------------------------------------------------------------------

    @property
    def coords(self) -> WcsCoordsProxy:
        """Return the drop-in Astropy `WCSAxes.coords` proxy for this axes."""
        if self._coords_proxy is None:
            self._coords_proxy = WcsCoordsProxy(self)
        return self._coords_proxy

    def get_transform(self, frame: str = "world") -> WcsTransform:
        """Return a `WcsTransform` token for `frame` (`'world'`, `'galactic'`, `'icrs'`, `'fk5'`, `'ecliptic'`)."""
        return WcsTransform(self, frame=frame)

    def get_coords_overlay(
        self,
        frame: str,
        *,
        show_grid: bool = True,
        grid_color: str | None = None,
        grid_alpha: float = 0.65,
        grid_linestyle: str = ":",
        grid_linewidth: float = 0.6,
        spacing_lon_deg: float | None = None,
        spacing_lat_deg: float | None = None,
        formatter_lon: str | None = None,
        formatter_lat: str | None = None,
        show_top_ticks: bool = True,
        show_right_ticks: bool = True,
        label_lon: str | None = None,
        label_lat: str | None = None,
    ) -> WcsOverlayProxy:
        """Add and return a `WcsOverlayProxy` for a secondary sky coordinate frame."""
        overlay_idx = self._handle.add_wcs_overlay(
            self._id,
            str(frame),
            show_grid=bool(show_grid),
            grid_color=grid_color,
            grid_alpha=float(grid_alpha),
            grid_linestyle=str(grid_linestyle),
            grid_linewidth=float(grid_linewidth),
            spacing_lon_deg=spacing_lon_deg,
            spacing_lat_deg=spacing_lat_deg,
            formatter_lon=formatter_lon,
            formatter_lat=formatter_lat,
            show_top_ticks=bool(show_top_ticks),
            show_right_ticks=bool(show_right_ticks),
            label_lon=label_lon,
            label_lat=label_lat,
        )
        return WcsOverlayProxy(self, overlay_idx, str(frame))

    def add_beam(
        self,
        major: Any,
        minor: Any,
        pa: float = 0.0,
        corner: str = "bottom left",
        *,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        frame: bool = True,
        pad: float = 0.05,
    ) -> Axes:
        """Draw a synthesized radio/sub-mm beam ellipse (`major`, `minor` in deg or `astropy.units.Quantity`)."""
        self._handle.set_wcs_beam(
            self._id,
            float(_to_deg(major)),  # type: ignore[arg-type]
            float(_to_deg(minor)),  # type: ignore[arg-type]
            pa_deg=float(pa),
            corner=str(corner),
            facecolor=facecolor,
            edgecolor=edgecolor,
            frame=bool(frame),
            pad_frac=float(pad),
        )
        return self

    def add_scalebar(
        self,
        length: Any,
        label: str | None = None,
        corner: str = "bottom right",
        *,
        color: str | None = None,
        linewidth: float = 1.8,
        frame: bool = True,
        pad: float = 0.05,
    ) -> Axes:
        """Draw an angular scalebar (`length` in deg or `astropy.units.Quantity`)."""
        self._handle.set_wcs_scalebar(
            self._id,
            float(_to_deg(length)),  # type: ignore[arg-type]
            label=str(label) if label is not None else None,
            corner=str(corner),
            color=color,
            linewidth=float(linewidth),
            frame=bool(frame),
            pad_frac=float(pad),
        )
        return self

    def pixel_to_world(self, px: float, py: float) -> tuple[float, float] | None:
        """Convert 0-indexed pixel `(px, py)` to sky `(ra_deg, dec_deg)` on a native WCS axes."""
        return self._handle.wcs_pixel_to_world(self._id, float(px), float(py))

    def world_to_pixel(self, ra_deg: float, dec_deg: float) -> tuple[float, float] | None:
        """Convert sky `(ra_deg, dec_deg)` to 0-indexed pixel `(px, py)` on a native WCS axes."""
        return self._handle.wcs_world_to_pixel(self._id, float(ra_deg), float(dec_deg))
