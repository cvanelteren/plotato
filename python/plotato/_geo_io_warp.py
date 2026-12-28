"""CRS reprojection and raster warping helpers to WGS84."""

from __future__ import annotations

import logging

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any
from ._typing import ArrayLike
from ._typing import TransformLike

import numpy as np

from ._geo_io_crs import _format_crs_label, _is_geographic_crs, parse_builtin_crs

_LOGGER = logging.getLogger("plotato")


def _unsupported_crs_error(
    crs: TransformLike, context: str = "Geospatial data"
) -> ValueError:
    return ValueError(
        f"{context} uses projected CRS {_format_crs_label(crs)!r} which is outside Plotato's "
        "built-in pure-Rust CRS set (EPSG:4326, EPSG:3857, UTM EPSG:32601-32660 / "
        "32701-32760, and WGS84 Polar Stereographic EPSG:3413 / EPSG:3031). "
        "Install `pyproj` (`pip install pyproj`) for automatic reprojection of exotic CRSs."
    )


def _reject_malformed_epsg_str(crs: TransformLike, *, context: str) -> None:
    if isinstance(crs, str):
        stripped = crs.strip()
        if re.match(r"^epsg\s*:", stripped, re.IGNORECASE) and not re.fullmatch(
            r"epsg\s*:\s*\d+", stripped, re.IGNORECASE
        ):
            raise ValueError(
                f"{context} uses invalid EPSG specification {crs!r}; "
                "expected 'EPSG:<digits>' (e.g. 'EPSG:4326' or 'EPSG:32631')."
            )


def _get_pyproj_transformer(
    src_crs: Any, dst_crs: Any, *, context: str = "Geospatial data"
) -> Any:
    _reject_malformed_epsg_str(src_crs, context=context)
    _reject_malformed_epsg_str(dst_crs, context=context)
    try:
        import pyproj
    except ImportError as exc:
        raise _unsupported_crs_error(src_crs, context=context) from exc
    try:
        if isinstance(src_crs, Mapping) and "grid_mapping_name" in src_crs:
            src_crs = pyproj.CRS.from_cf(dict(src_crs))
        if isinstance(dst_crs, Mapping) and "grid_mapping_name" in dst_crs:
            dst_crs = pyproj.CRS.from_cf(dict(dst_crs))
        try:
            return pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        except (KeyError, RuntimeError, TypeError, ValueError):
            # Handle minimal PROJJSON dicts that carry an authoritative id (e.g. EPSG:2154)
            if isinstance(src_crs, Mapping):
                cid = src_crs.get("id")
                if (
                    isinstance(cid, Mapping)
                    and cid.get("authority")
                    and cid.get("code") is not None
                ):
                    return pyproj.Transformer.from_crs(
                        f"{cid['authority']}:{cid['code']}", dst_crs, always_xy=True
                    )
            raise
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{context} uses unsupported or invalid projected CRS {_format_crs_label(src_crs)!r}: {exc}"
        ) from exc


def reproject_coords_to_wgs84(
    xs: ArrayLike,
    ys: ArrayLike,
    crs: TransformLike,
    *,
    context: str = "Geospatial coordinates",
) -> tuple[np.ndarray, np.ndarray]:
    """Transform 1D ``(xs, ys)`` arrays from ``crs`` to WGS84 ``(lon_deg, lat_deg)``.

    Uses Plotato's pure-Rust CRS engine for built-in CRSs (UTM, Web Mercator, Polar
    Stereographic, WGS84) and falls back to ``pyproj`` when installed for exotic CRSs.

    Parameters
    ----------
    xs : array-like of float
        1D sequence or NumPy array of projected easting/x coordinates in source CRS units.
    ys : array-like of float
        1D sequence or NumPy array of projected northing/y coordinates matching ``xs``.
    crs : str, int, Mapping, or CRS-like
        Source coordinate reference system (EPSG string, WKT, PROJJSON, or ``pyproj.CRS``).
    context : str, default 'Geospatial coordinates'
        Human-readable label included in diagnostic error messages on invalid CRSs.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        Contiguous 1D float64 arrays ``(lon_deg, lat_deg)`` in WGS84 degrees.
    """
    x_arr = np.ascontiguousarray(np.asarray(xs, dtype=np.float64).ravel())
    y_arr = np.ascontiguousarray(np.asarray(ys, dtype=np.float64).ravel())
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"xs and ys must have identical lengths, got {x_arr.size} and {y_arr.size}"
        )
    if crs is None or _is_geographic_crs(crs):
        return x_arr, y_arr

    builtin = parse_builtin_crs(crs)
    if builtin is not None:
        from . import _plotato

        lons, lats = _plotato.reproject_coords_to_wgs84(builtin, x_arr, y_arr)
        return np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64)

    transformer = _get_pyproj_transformer(crs, "EPSG:4326", context=context)
    if x_arr.size == 1:
        lon_s, lat_s = transformer.transform(float(x_arr[0]), float(y_arr[0]))
        return (
            np.array([float(lon_s)], dtype=np.float64),
            np.array([float(lat_s)], dtype=np.float64),
        )
    lons, lats = transformer.transform(x_arr, y_arr)
    return (
        np.ascontiguousarray(np.asarray(lons, dtype=np.float64)),
        np.ascontiguousarray(np.asarray(lats, dtype=np.float64)),
    )


def reproject_geojson_to_wgs84(
    fc: dict[str, Any], crs: TransformLike | None, *, context: str = "Vector source"
) -> dict[str, Any]:
    """Batch-reproject all vertices of a GeoJSON FeatureCollection from ``crs`` to WGS84.

    Parameters
    ----------
    fc : dict of str to Any
        GeoJSON ``FeatureCollection`` mapping with projected vertex coordinates.
    crs : str, int, Mapping, or CRS-like
        Source CRS of the input coordinates (no-op if ``None`` or already geographic).
    context : str, default 'Vector source'
        Human-readable label used in CRS validation error messages.

    Returns
    -------
    dict of str to Any
        New GeoJSON ``FeatureCollection`` with all geometry vertices in WGS84 ``(lon, lat)``.
    """
    if crs is None or _is_geographic_crs(crs):
        return fc

    # Validate CRS support early (even on empty FeatureCollections so unsupported CRSs raise)
    builtin = parse_builtin_crs(crs)
    transformer = None
    if builtin is None:
        transformer = _get_pyproj_transformer(crs, "EPSG:4326", context=context)

    xs_list: list[float] = []
    ys_list: list[float] = []

    def _collect_coords(obj: object) -> None:
        if not isinstance(obj, (list, tuple)) or not obj:
            return
        if isinstance(obj[0], (int, float, np.number)):
            if len(obj) >= 2:
                xs_list.append(float(obj[0]))
                ys_list.append(float(obj[1]))
            return
        for item in obj:
            _collect_coords(item)

    def _collect_geom(geom: object) -> None:
        if not isinstance(geom, Mapping):
            return
        if geom.get("type") == "GeometryCollection":
            for sub in geom.get("geometries", []):
                _collect_geom(sub)
        elif "coordinates" in geom:
            _collect_coords(geom["coordinates"])

    for feat in fc.get("features", []):
        if isinstance(feat, Mapping):
            _collect_geom(feat.get("geometry"))

    if not xs_list:
        return fc

    x_arr = np.asarray(xs_list, dtype=np.float64)
    y_arr = np.asarray(ys_list, dtype=np.float64)
    if builtin is not None:
        from . import _plotato

        lons_arr, lats_arr = _plotato.reproject_coords_to_wgs84(builtin, x_arr, y_arr)
        lons_arr = np.asarray(lons_arr, dtype=np.float64)
        lats_arr = np.asarray(lats_arr, dtype=np.float64)
    else:
        assert transformer is not None
        if x_arr.size == 1:
            lon_s, lat_s = transformer.transform(float(x_arr[0]), float(y_arr[0]))
            lons_arr = np.array([float(lon_s)], dtype=np.float64)
            lats_arr = np.array([float(lat_s)], dtype=np.float64)
        else:
            lons_t, lats_t = transformer.transform(x_arr, y_arr)
            lons_arr = np.asarray(lons_t, dtype=np.float64)
            lats_arr = np.asarray(lats_t, dtype=np.float64)

    cursor = [0]

    def _replace_coords(obj: object) -> object:
        if not isinstance(obj, (list, tuple)) or not obj:
            return obj
        if isinstance(obj[0], (int, float, np.number)):
            if len(obj) >= 2:
                idx = cursor[0]
                cursor[0] = idx + 1
                return [float(lons_arr[idx]), float(lats_arr[idx])]
            return list(obj)
        return [_replace_coords(item) for item in obj]

    def _replace_geom(geom: object) -> object:
        if not isinstance(geom, Mapping):
            return geom
        out_g = dict(geom)
        if out_g.get("type") == "GeometryCollection":
            out_g["geometries"] = [
                _replace_geom(sub) for sub in out_g.get("geometries", [])
            ]
        elif "coordinates" in out_g:
            out_g["coordinates"] = _replace_coords(out_g["coordinates"])
        return out_g

    out_features = []
    for feat in fc.get("features", []):
        if isinstance(feat, Mapping):
            f_copy = dict(feat)
            f_copy["geometry"] = _replace_geom(f_copy.get("geometry"))
            out_features.append(f_copy)
    return {"type": "FeatureCollection", "features": out_features}


def warp_raster_to_wgs84_pyproj(
    arr: np.ndarray,
    *,
    crs: TransformLike,
    extent: tuple[float, float, float, float] | None = None,
    affine: Sequence[float] | None = None,
    interp: str = "bilinear",
    nodata: float | None = None,
    out_shape: tuple[int, int] | None = None,
    context: str = "Projected raster",
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Warp a scalar (2D) or RGB/RGBA (3D) raster from an exotic projected CRS to WGS84 via ``pyproj``.

    Parameters
    ----------
    arr : numpy.ndarray
        2D scalar grid ``(H, W)`` or 3D RGB/RGBA image ``(H, W, 3|4)`` in source CRS space.
    crs : str, Mapping, or CRS-like
        Projected source coordinate reference system supported by ``pyproj``.
    extent : tuple of 4 float, optional
        Source raster bounding box ``(xmin, xmax, ymin, ymax)`` in projected units
        (used when ``affine`` is omitted).
    affine : sequence of 6 float, optional
        GDAL-order 6-element affine geotransform ``[ox, pxx, rx, oy, ry, pxy]``.
    interp : {'bilinear', 'nearest'}, default 'bilinear'
        Resampling kernel used when sampling the source raster on the WGS84 grid.
    nodata : float, optional
        Sentinel scalar value treated as missing/transparent during resampling.
    out_shape : tuple of (int, int), optional
        Target output grid dimensions ``(rows, cols)`` clamped to ``[32, 1024]``.
    context : str, default 'Projected raster'
        Human-readable source label included in CRS error messages.

    Returns
    -------
    tuple of (numpy.ndarray, tuple of 4 float)
        Pair ``(warped_array, (lon_min, lon_max, lat_min, lat_max))`` in WGS84 degrees.
    """
    fwd_to_wgs = _get_pyproj_transformer(crs, "EPSG:4326", context=context)
    inv_from_wgs = _get_pyproj_transformer("EPSG:4326", crs, context=context)

    src_rows, src_cols = arr.shape[0], arr.shape[1]
    if affine is not None:
        gt = [float(v) for v in affine]
        if len(gt) != 6 or not all(math.isfinite(v) for v in gt):
            raise ValueError(f"affine must be 6 finite floats, got {affine!r}")
    elif extent is not None:
        x0, x1, y0, y1 = (float(v) for v in extent)
        gt = [x0, (x1 - x0) / src_cols, 0.0, y1, 0.0, (y0 - y1) / src_rows]
    else:
        raise ValueError("Projected raster requires `extent` or `affine`")

    ox, pxx, rx, oy, ry, pxy = gt
    det = pxx * pxy - rx * ry
    if not math.isfinite(det) or abs(det) <= 1e-24:
        raise ValueError(f"Degenerate affine geotransform (det={det}): {gt}")
    inv_det = 1.0 / det
    inv_xx = pxy * inv_det
    inv_xy = -rx * inv_det
    inv_yx = -ry * inv_det
    inv_yy = pxx * inv_det

    # Compute WGS84 bounding box from dense boundary + interior sample grid
    grid_c, grid_r = np.meshgrid(
        np.linspace(0.0, float(src_cols), 33),
        np.linspace(0.0, float(src_rows), 33),
    )
    sx_b = ox + grid_c * pxx + grid_r * rx
    sy_b = oy + grid_c * ry + grid_r * pxy
    lon_b, lat_b = fwd_to_wgs.transform(sx_b, sy_b)
    lon_b = np.asarray(lon_b, dtype=np.float64)
    lat_b = np.asarray(lat_b, dtype=np.float64)
    valid_b = np.isfinite(lon_b) & np.isfinite(lat_b)
    if not np.any(valid_b):
        raise ValueError(
            f"{context} with CRS {_format_crs_label(crs)!r} produced no finite WGS84 coordinates"
        )
    lon_min = float(np.min(lon_b[valid_b]))
    lon_max = float(np.max(lon_b[valid_b]))
    lat_min = float(np.min(lat_b[valid_b]))
    lat_max = float(np.max(lat_b[valid_b]))
    # Analytically test North and South Poles via inverse affine so pole-containing rasters
    # never truncate the polar cap!
    for pole_lat in (90.0, -90.0):
        try:
            px_p, py_p = inv_from_wgs.transform(0.0, pole_lat)
            if math.isfinite(px_p) and math.isfinite(py_p):
                pc = inv_xx * (px_p - ox) + inv_xy * (py_p - oy)
                pr = inv_yx * (px_p - ox) + inv_yy * (py_p - oy)
                if -1e-9 <= pc <= src_cols + 1e-9 and -1e-9 <= pr <= src_rows + 1e-9:
                    lon_min, lon_max = -180.0, 180.0
                    if pole_lat > 0.0:
                        lat_max = 90.0
                    else:
                        lat_min = -90.0
        except (ArithmeticError, RuntimeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_geo_io_warp.warp_raster_to_wgs84_pyproj: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    if lon_max <= lon_min or lat_max <= lat_min:
        raise ValueError(
            f"{context} with CRS {_format_crs_label(crs)!r} collapsed to degenerate WGS84 bounds"
        )

    if out_shape is not None:
        g_rows = max(min(max(src_rows, int(out_shape[0])), 1024), 32)
        g_cols = max(min(max(src_cols, int(out_shape[1])), 1024), 32)
    else:
        g_rows = max(min(src_rows, 1024), 32)
        g_cols = max(min(src_cols, 1024), 32)

    lon_1d = lon_min + (np.arange(g_cols, dtype=np.float64) + 0.5) * (
        (lon_max - lon_min) / g_cols
    )
    lat_1d = lat_max - (np.arange(g_rows, dtype=np.float64) + 0.5) * (
        (lat_max - lat_min) / g_rows
    )
    lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)
    src_x, src_y = inv_from_wgs.transform(lon_2d, lat_2d)
    src_x = np.asarray(src_x, dtype=np.float64)
    src_y = np.asarray(src_y, dtype=np.float64)

    dx = src_x - ox
    dy = src_y - oy
    col_edge = inv_xx * dx + inv_xy * dy
    row_edge = inv_yx * dx + inv_yy * dy
    in_bounds = (
        np.isfinite(col_edge)
        & np.isfinite(row_edge)
        & (col_edge >= -1e-9)
        & (col_edge <= src_cols + 1e-9)
        & (row_edge >= -1e-9)
        & (row_edge <= src_rows + 1e-9)
    )

    u = np.clip(col_edge, 0.0, float(src_cols)) - 0.5
    v = np.clip(row_edge, 0.0, float(src_rows)) - 0.5
    use_nearest = str(interp).strip().lower() in ("nearest", "near", "nn")

    if arr.ndim == 2:
        src_f = np.asarray(arr, dtype=np.float64)
        valid_src = np.isfinite(src_f)
        if nodata is not None and math.isfinite(float(nodata)):
            tol = 1e-12 * max(abs(float(nodata)), 1.0)
            valid_src &= np.abs(src_f - float(nodata)) > tol
        src_clean = np.where(valid_src, src_f, 0.0)
        out = np.full((g_rows, g_cols), np.nan, dtype=np.float64)
        if use_nearest:
            c_idx = np.clip(np.rint(u).astype(np.intp), 0, src_cols - 1)
            r_idx = np.clip(np.rint(v).astype(np.intp), 0, src_rows - 1)
            ok = in_bounds & valid_src[r_idx, c_idx]
            out[ok] = src_clean[r_idx[ok], c_idx[ok]]
        else:
            uc = np.clip(u, 0.0, float(src_cols - 1))
            vc = np.clip(v, 0.0, float(src_rows - 1))
            c0 = np.floor(uc).astype(np.intp)
            r0 = np.floor(vc).astype(np.intp)
            c1 = np.minimum(c0 + 1, src_cols - 1)
            r1 = np.minimum(r0 + 1, src_rows - 1)
            tx = uc - c0
            ty = vc - r0
            w00 = (1.0 - tx) * (1.0 - ty) * valid_src[r0, c0]
            w01 = tx * (1.0 - ty) * valid_src[r0, c1]
            w10 = (1.0 - tx) * ty * valid_src[r1, c0]
            w11 = tx * ty * valid_src[r1, c1]
            w_sum = w00 + w01 + w10 + w11
            ok = in_bounds & (w_sum >= 0.5 - 1e-12)
            num = (
                w00 * src_clean[r0, c0]
                + w01 * src_clean[r0, c1]
                + w10 * src_clean[r1, c0]
                + w11 * src_clean[r1, c1]
            )
            out[ok] = num[ok] / w_sum[ok]
        return out, (lon_min, lon_max, lat_min, lat_max)

    # 3D RGB/RGBA branch (supports nodata masking in original dtype/scale + premultiplied bilinear)
    nch = arr.shape[2]
    src_f = arr.astype(np.float64, copy=False)
    invalid_mask = np.any(~np.isfinite(src_f), axis=2)
    if nodata is not None:
        if isinstance(nodata, (tuple, list, np.ndarray)):
            nd_vec = np.asarray(nodata, dtype=np.float64).ravel()
            if nd_vec.size not in (3, 4):
                raise ValueError(
                    f"RGB/RGBA nodata sequence must have 3 or 4 values, got {nd_vec.size}"
                )
            ch_n = min(nch, nd_vec.size)
            tol = 1e-6 * np.maximum(np.abs(nd_vec[:ch_n]), 1.0)
            invalid_mask |= np.all(
                np.abs(src_f[:, :, :ch_n] - nd_vec[:ch_n]) <= tol, axis=2
            )
        else:
            nd_scalar = float(nodata)
            if math.isfinite(nd_scalar):
                tol = 1e-6 * max(abs(nd_scalar), 1.0)
                invalid_mask |= np.all(
                    np.abs(src_f[:, :, :3] - nd_scalar) <= tol, axis=2
                )

    rgba_src = np.empty((src_rows, src_cols, 4), dtype=np.float64)
    if arr.dtype.kind == "f":
        safe = np.where(np.isfinite(src_f), src_f, 0.0)
        rgba_src[:, :, :3] = np.clip(np.round(safe[:, :, :3] * 255.0), 0.0, 255.0)
        rgba_src[:, :, 3] = (
            np.clip(np.round(safe[:, :, 3] * 255.0), 0.0, 255.0) if nch == 4 else 255.0
        )
    else:
        rgba_src[:, :, :3] = np.clip(src_f[:, :, :3], 0.0, 255.0)
        rgba_src[:, :, 3] = np.clip(src_f[:, :, 3], 0.0, 255.0) if nch == 4 else 255.0
    if np.any(invalid_mask):
        rgba_src[invalid_mask] = 0.0

    out_rgba = np.zeros((g_rows, g_cols, 4), dtype=np.uint8)
    if use_nearest:
        c_idx = np.clip(np.rint(u).astype(np.intp), 0, src_cols - 1)
        r_idx = np.clip(np.rint(v).astype(np.intp), 0, src_rows - 1)
        sampled = rgba_src[r_idx, c_idx]
        ok = in_bounds & (sampled[:, :, 3] > 0.0)
        out_rgba[ok] = np.clip(np.round(sampled[ok]), 0.0, 255.0).astype(np.uint8)
    else:
        uc = np.clip(u, 0.0, float(src_cols - 1))
        vc = np.clip(v, 0.0, float(src_rows - 1))
        c0 = np.floor(uc).astype(np.intp)
        r0 = np.floor(vc).astype(np.intp)
        c1 = np.minimum(c0 + 1, src_cols - 1)
        r1 = np.minimum(r0 + 1, src_rows - 1)
        tx = uc - c0
        ty = vc - r0
        w00 = (1.0 - tx) * (1.0 - ty)
        w01 = tx * (1.0 - ty)
        w10 = (1.0 - tx) * ty
        w11 = tx * ty

        # Premultiplied alpha bilinear interpolation (zero color bleed from nodata/transparent pixels)
        a_norm = rgba_src[:, :, 3] / 255.0
        valid_px = (rgba_src[:, :, 3] > 0.0).astype(np.float64)
        pm_rgb = rgba_src[:, :, :3] * a_norm[:, :, None]

        pm_out = (
            w00[:, :, None] * pm_rgb[r0, c0]
            + w01[:, :, None] * pm_rgb[r0, c1]
            + w10[:, :, None] * pm_rgb[r1, c0]
            + w11[:, :, None] * pm_rgb[r1, c1]
        )
        rgb_w = (
            w00 * a_norm[r0, c0]
            + w01 * a_norm[r0, c1]
            + w10 * a_norm[r1, c0]
            + w11 * a_norm[r1, c1]
        )
        valid_w = (
            w00 * valid_px[r0, c0]
            + w01 * valid_px[r0, c1]
            + w10 * valid_px[r1, c0]
            + w11 * valid_px[r1, c1]
        )
        a_out = (
            w00 * rgba_src[r0, c0, 3]
            + w01 * rgba_src[r0, c1, 3]
            + w10 * rgba_src[r1, c0, 3]
            + w11 * rgba_src[r1, c1, 3]
        )
        ok = (
            in_bounds
            & (valid_w >= 0.5 - 1e-12)
            & (rgb_w > 1e-12)
            & (np.round(a_out) > 0.0)
        )
        out_rgba[ok, :3] = np.clip(
            np.round(pm_out[ok] / rgb_w[ok, None]), 0.0, 255.0
        ).astype(np.uint8)
        out_rgba[ok, 3] = np.clip(np.round(a_out[ok]), 0.0, 255.0).astype(np.uint8)
    return out_rgba, (lon_min, lon_max, lat_min, lat_max)
