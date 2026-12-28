"""xarray geographic metadata detection and TIFF IFD tag extraction."""

from __future__ import annotations

import logging

import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any
from ._typing import ArrayLike, DataContainer
from ._typing import TransformLike

import numpy as np

from ._geo_io_crs import (
    _centers_to_extent_1d,
    _coord_1d_values,
    _detect_axis_role,
    _detect_cf_crs,
    _is_geographic_crs,
    _is_xarray_dataarray,
    _unwrap_lon_centers,
    parse_builtin_crs,
)

_LOGGER = logging.getLogger("plotato")


def detect_xarray_geo_metadata(
    da: ArrayLike | DataContainer,
    *,
    orient: bool = True,
    orient_lon: bool | None = None,
    orient_lat: bool | None = None,
    crs: TransformLike | None = None,
    affine: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Inspect an ``xarray.DataArray`` and extract array, geo extent, CRS, and nodata.

    Supports both ``rioxarray`` (when installed) and CF-convention ``spatial_ref`` /
    ``crs`` / ``grid_mapping`` metadata with zero hard dependency on ``rioxarray`` or
    ``rasterio``.

    Parameters
    ----------
    da : xarray.DataArray
        Input 2D scalar or 3D RGB/RGBA DataArray with geographic or projected coordinates.
    orient : bool, default True
        When ``True``, flips rows/columns as needed so row 0 corresponds to ``lat_max``
        (north-up) and column 0 corresponds to ``lon_min`` (west-to-east). Pass
        ``orient=False`` when explicit external ``lon``/``lat`` arrays handle orientation.
    orient_lon : bool, optional
        Fine-grained override controlling west-to-east column orientation independently
        of ``orient``.
    orient_lat : bool, optional
        Fine-grained override controlling north-to-south row orientation independently
        of ``orient``.
    crs : str, Mapping, or CRS-like, optional
        Explicit source CRS overriding any CF ``grid_mapping`` or ``rioxarray`` metadata.
    affine : sequence of 6 float, optional
        Explicit GDAL-order affine geotransform overriding coordinate-derived bounds.

    Returns
    -------
    dict
        Dictionary containing ``data``, ``extent``, ``crs``, ``nodata``,
        ``lon_name``, ``lat_name``, and ``is_geographic``.
    """
    if not _is_xarray_dataarray(da):
        raise TypeError(
            f"Expected an xarray.DataArray-like object, got {type(da).__name__}"
        )

    dims = tuple(str(d) for d in getattr(da, "dims", ()))
    coords = getattr(da, "coords", {}) or {}
    attrs = getattr(da, "attrs", {}) or {}
    encoding = getattr(da, "encoding", {}) or {}

    raw = np.asarray(getattr(da, "values"))
    if raw.ndim not in (2, 3):
        raise ValueError(
            f"geo_raster expects a 2D (or 3D RGB/RGBA) xarray.DataArray, got {raw.ndim}D with dims {dims}"
        )

    # Identify spatial dimensions (y/lat and x/lon)
    lat_axis: int | None = None
    lon_axis: int | None = None
    for i, d in enumerate(dims):
        role = _detect_axis_role(d, coords[d] if d in coords else None)
        if role == "lat" and lat_axis is None:
            lat_axis = i
        elif role == "lon" and lon_axis is None:
            lon_axis = i

    if raw.ndim == 2:
        if lat_axis is None and lon_axis is None:
            lat_axis, lon_axis = 0, 1
        elif lat_axis is None:
            lat_axis = 1 - lon_axis  # type: ignore[operator]
        elif lon_axis is None:
            lon_axis = 1 - lat_axis
        if (lat_axis, lon_axis) == (1, 0):
            arr = np.transpose(raw, (1, 0))
            lat_name, lon_name = dims[1], dims[0]
        else:
            arr = raw
            lat_name, lon_name = dims[0], dims[1]
    else:
        # 3D RGB/RGBA: could be (band, lat, lon) or (lat, lon, band)
        band_axis: int | None = None
        for i in range(3):
            if i != lat_axis and i != lon_axis:
                if raw.shape[i] in (3, 4) and (
                    band_axis is None
                    or dims[i].lower() in ("band", "channel", "rgb", "rgba")
                ):
                    band_axis = i
        if band_axis is None:
            if raw.shape[0] in (3, 4):
                band_axis = 0
            elif raw.shape[2] in (3, 4):
                band_axis = 2
            else:
                raise ValueError(
                    f"3D DataArray must have a 3- or 4-channel band axis for RGB/RGBA, got shape {raw.shape}"
                )
        spatial = [i for i in range(3) if i != band_axis]
        if lat_axis is None or lat_axis == band_axis:
            lat_axis = spatial[0] if spatial[0] != lon_axis else spatial[1]
        if lon_axis is None or lon_axis == band_axis:
            lon_axis = spatial[1] if spatial[1] != lat_axis else spatial[0]
        arr = np.transpose(raw, (lat_axis, lon_axis, band_axis))
        lat_name, lon_name = dims[lat_axis], dims[lon_axis]

    detected_crs = _detect_cf_crs(da)
    eff_crs = crs if crs is not None else detected_crs
    is_geo = _is_geographic_crs(eff_crs)
    builtin_crs = parse_builtin_crs(eff_crs) if eff_crs is not None else "EPSG:4326"
    if not is_geo and builtin_crs == "EPSG:4326":
        builtin_crs = None

    # Check if explicit affine or rioxarray carries a rotated/sheared affine transform
    rio = getattr(da, "rio", None)
    rio_affine: list[float] | None = None
    is_rotated = False
    if affine is not None:
        aff_list = [float(v) for v in affine]
        if len(aff_list) == 6 and all(math.isfinite(v) for v in aff_list):
            if abs(aff_list[2]) > 1e-12 or abs(aff_list[4]) > 1e-12:
                rio_affine = aff_list
                is_rotated = True
    elif rio is not None:
        try:
            tf = rio.transform()
            if tf is not None and all(
                math.isfinite(float(v)) for v in (tf.a, tf.b, tf.c, tf.d, tf.e, tf.f)
            ):
                if abs(float(tf.b)) > 1e-12 or abs(float(tf.d)) > 1e-12:
                    rio_affine = [
                        float(tf.c),
                        float(tf.a),
                        float(tf.b),
                        float(tf.f),
                        float(tf.d),
                        float(tf.e),
                    ]
                    is_rotated = True
        except (
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as _exc:
            _LOGGER.debug(
                "_geo_io_metadata.detect_xarray_geo_metadata: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

    lon_vals = _coord_1d_values(coords[lon_name]) if lon_name in coords else None
    lat_vals = _coord_1d_values(coords[lat_name]) if lat_name in coords else None

    unwrapped_antimeridian = False
    if lon_vals is not None and is_geo:
        raw_lon_vals = lon_vals
        lon_vals = _unwrap_lon_centers(raw_lon_vals)
        unwrapped_antimeridian = not np.allclose(raw_lon_vals, lon_vals)

    # Orient west->east and north->south (row 0 = lat_max) unless rotated affine
    do_orient_lon = (
        orient if orient_lon is None else bool(orient_lon)
    ) and not is_rotated
    do_orient_lat = (
        orient if orient_lat is None else bool(orient_lat)
    ) and not is_rotated
    if do_orient_lon and lon_vals is not None and lon_vals[0] > lon_vals[-1]:
        arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
        lon_vals = lon_vals[::-1]
    if do_orient_lat and lat_vals is not None and lat_vals[0] < lat_vals[-1]:
        arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
        lat_vals = lat_vals[::-1]

    # Bounds: prefer rioxarray.bounds() if present, unless 1D longitudes unwrapped across
    # the antimeridian (where rio.bounds() can report a conflicting wrapped span).
    extent: tuple[float, float, float, float] | None = None
    if rio is not None and not unwrapped_antimeridian:
        try:
            left, bottom, right, top = rio.bounds()
            if all(math.isfinite(float(v)) for v in (left, bottom, right, top)):
                extent = (
                    min(float(left), float(right)),
                    max(float(left), float(right)),
                    min(float(bottom), float(top)),
                    max(float(bottom), float(top)),
                )
        except (
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as _exc:
            _LOGGER.debug(
                "_geo_io_metadata.detect_xarray_geo_metadata: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

    if extent is None and lon_vals is not None and lat_vals is not None:
        lon_min, lon_max = _centers_to_extent_1d(lon_vals)
        lat_min, lat_max = _centers_to_extent_1d(lat_vals)
        extent = (lon_min, lon_max, lat_min, lat_max)
    elif extent is None:
        extent = (-180.0, 180.0, -90.0, 90.0)

    # Nodata detection
    nodata: float | None = None
    if rio is not None:
        try:
            rio_nd = rio.nodata
            if rio_nd is not None and math.isfinite(float(rio_nd)):
                nodata = float(rio_nd)
        except (
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as _exc:
            _LOGGER.debug(
                "_geo_io_metadata.detect_xarray_geo_metadata: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    if nodata is None:
        for src_map in (attrs, encoding):
            for key in ("_FillValue", "missing_value", "nodata", "NODATA"):
                if key in src_map and src_map[key] is not None:
                    try:
                        val = float(src_map[key])
                        if math.isfinite(val):
                            nodata = val
                            break
                    except (OverflowError, TypeError, ValueError) as _exc:
                        _LOGGER.debug(
                            "_geo_io_metadata.detect_xarray_geo_metadata: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
            if nodata is not None:
                break

    return {
        "data": np.ascontiguousarray(arr),
        "extent": extent,
        "crs": eff_crs,
        "source_crs": builtin_crs,
        "affine": rio_affine,
        "is_rotated": is_rotated,
        "nodata": nodata,
        "lon_name": lon_name,
        "lat_name": lat_name,
        "is_geographic": is_geo,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GeoTIFF Loader (rasterio + pure-Python TIFF/GeoTIFF tag fallback)
# ─────────────────────────────────────────────────────────────────────────────

_TIFF_TYPE_SIZES: dict[int, tuple[str, int]] = {
    1: ("B", 1),  # BYTE
    2: ("c", 1),  # ASCII
    3: ("H", 2),  # SHORT
    4: ("I", 4),  # LONG
    5: ("II", 8),  # RATIONAL
    6: ("b", 1),  # SBYTE
    7: ("B", 1),  # UNDEFINED
    8: ("h", 2),  # SSHORT
    9: ("i", 4),  # SLONG
    10: ("ii", 8),  # SRATIONAL
    11: ("f", 4),  # FLOAT
    12: ("d", 8),  # DOUBLE
}


def _read_tiff_ifd_tags(raw: bytes) -> dict[int | str, Any]:
    """Parse the first IFD of a standard classic TIFF file in pure Python with strict validation."""
    if len(raw) < 8:
        raise ValueError("File too short to be a valid TIFF/GeoTIFF")
    magic = raw[:2]
    if magic == b"II":
        endian = "<"
    elif magic == b"MM":
        endian = ">"
    else:
        raise ValueError(f"Unrecognized TIFF byte-order mark: {magic!r}")
    version = struct.unpack_from(f"{endian}H", raw, 2)[0]
    if version == 43:
        raise ImportError(
            "BigTIFF (.tif version 43) requires `rasterio` (pip install rasterio)"
        )
    if version != 42:
        raise ValueError(f"Invalid TIFF magic version {version} (expected 42)")

    ifd_offset = struct.unpack_from(f"{endian}I", raw, 4)[0]
    if ifd_offset + 2 > len(raw):
        raise ValueError("TIFF IFD offset points past end of file")
    n_entries = struct.unpack_from(f"{endian}H", raw, ifd_offset)[0]
    if ifd_offset + 2 + n_entries * 12 > len(raw):
        raise ValueError(
            f"Truncated TIFF IFD table: {n_entries} entries exceed file length {len(raw)}"
        )

    tags: dict[int | str, Any] = {"_endian": endian}
    pos = ifd_offset + 2
    for _ in range(n_entries):
        tag, ttype, count = struct.unpack_from(f"{endian}HHI", raw, pos)
        val_bytes = raw[pos + 8 : pos + 12]
        pos += 12

        if ttype not in _TIFF_TYPE_SIZES:
            continue
        fmt_char, unit_size = _TIFF_TYPE_SIZES[ttype]
        total_bytes = count * unit_size
        if total_bytes <= 4:
            payload = val_bytes[:total_bytes]
        else:
            data_offset = struct.unpack_from(f"{endian}I", val_bytes, 0)[0]
            if data_offset + total_bytes > len(raw):
                raise ValueError(
                    f"Truncated TIFF tag {tag} payload (offset={data_offset}, "
                    f"bytes={total_bytes}, file_len={len(raw)})"
                )
            payload = raw[data_offset : data_offset + total_bytes]

        if ttype == 2:  # ASCII
            text = payload.rstrip(b"\x00").decode("ascii", errors="replace")
            tags[tag] = text
        elif ttype in (5, 10):  # RATIONAL / SRATIONAL
            nums = struct.unpack_from(f"{endian}{count * 2}{fmt_char[0]}", payload, 0)
            vals = [
                (nums[2 * i] / nums[2 * i + 1]) if nums[2 * i + 1] != 0 else 0.0
                for i in range(count)
            ]
            tags[tag] = vals[0] if count == 1 else vals
        else:
            vals = list(struct.unpack_from(f"{endian}{count}{fmt_char}", payload, 0))
            tags[tag] = vals[0] if count == 1 else vals
    return tags


def _as_list(val: object) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    return [val]


def _affine_corners_extent(
    affine: Sequence[float], width: int, height: int
) -> tuple[float, float, float, float]:
    ox, pxx, rx, oy, ry, pxy = (float(v) for v in affine)
    xs = [
        ox,
        ox + width * pxx,
        ox + height * rx,
        ox + width * pxx + height * rx,
    ]
    ys = [
        oy,
        oy + width * ry,
        oy + height * pxy,
        oy + width * ry + height * pxy,
    ]
    return (min(xs), max(xs), min(ys), max(ys))


def _extract_geotiff_meta_from_tags(
    tags: Mapping[int | str, Any], width: int, height: int
) -> tuple[
    tuple[float, float, float, float],
    str | None,
    float | None,
    bool,
    bool,
    bool,
    list[float] | None,
    bool,
]:
    """Extract (extent, crs, nodata, is_geographic, flip_x, flip_y, affine, is_rotated) from TIFF tags."""
    # 1. Parse GeoKeyDirectoryTag (34735)
    geog_crs: str | None = None
    proj_crs: str | None = None
    model_type: int | None = None
    pixel_is_point = False
    coord_trans: int | None = None
    linear_units: int | None = None
    double_params = [float(v) for v in _as_list(tags.get(34736))]
    geo_double_keys: dict[int, float] = {}
    geokeys = _as_list(tags.get(34735))
    if geokeys:
        if len(geokeys) < 4:
            raise ValueError("Truncated GeoKeyDirectoryTag header")
        n_keys = int(geokeys[3])
        if 4 + 4 * n_keys > len(geokeys):
            raise ValueError(
                f"Truncated GeoKeyDirectoryTag: expected {4 + 4 * n_keys} shorts, got {len(geokeys)}"
            )
        for k in range(n_keys):
            base = 4 + 4 * k
            key_id, tiff_tag_loc, count, val_off = (
                int(geokeys[base]),
                int(geokeys[base + 1]),
                int(geokeys[base + 2]),
                int(geokeys[base + 3]),
            )
            if (
                tiff_tag_loc == 34736
                and count >= 1
                and 0 <= val_off < len(double_params)
            ):
                geo_double_keys[key_id] = double_params[val_off]
            if key_id == 1024 and tiff_tag_loc == 0:
                model_type = val_off  # 1=Projected, 2=Geographic, 3=Geocentric
            elif key_id == 1025 and tiff_tag_loc == 0:
                pixel_is_point = val_off == 2
            elif (
                key_id == 3072
                and tiff_tag_loc == 0
                and val_off > 0
                and val_off != 32767
            ):
                proj_crs = f"EPSG:{val_off}"
            elif (
                key_id == 3075
                and tiff_tag_loc == 0
                and val_off > 0
                and val_off != 32767
            ):
                coord_trans = val_off
            elif key_id == 3076 and tiff_tag_loc == 0:
                linear_units = val_off
            elif (
                key_id == 2048
                and tiff_tag_loc == 0
                and val_off > 0
                and val_off != 32767
            ):
                geog_crs = f"EPSG:{val_off}"
            elif key_id == 3073 and tiff_tag_loc == 34737 and proj_crs is None:
                ascii_params = str(tags.get(34737, ""))
                if val_off + count <= len(ascii_params):
                    citation = ascii_params[val_off : val_off + count].strip("| \x00")
                    if citation and citation.lower() not in ("unknown", "unnamed"):
                        proj_crs = citation
            elif key_id == 2049 and tiff_tag_loc == 34737 and geog_crs is None:
                ascii_params = str(tags.get(34737, ""))
                if val_off + count <= len(ascii_params):
                    citation = ascii_params[val_off : val_off + count].strip("| \x00")
                    if citation and citation.lower() not in ("unknown", "unnamed"):
                        geog_crs = citation

    # Decode user-defined projected CRS GeoKeys (ModelType=1, ProjectedCSType=32767/absent)
    # NEVER reuse base GeographicTypeGeoKey (e.g. EPSG:4326) as the projected CRS!
    if proj_crs is None and model_type == 1 and coord_trans is not None:
        if linear_units in (None, 9001):  # meters
            semi_major = geo_double_keys.get(2057)
            semi_minor = geo_double_keys.get(2058)
            inv_flat = geo_double_keys.get(2059)
            ell_str = ""
            if semi_major is not None and math.isfinite(semi_major):
                ell_str += f" +a={semi_major}"
                if inv_flat is not None and math.isfinite(inv_flat):
                    ell_str += f" +rf={inv_flat}"
                elif semi_minor is not None and math.isfinite(semi_minor):
                    ell_str += f" +b={semi_minor}"
            elif geog_crs == "EPSG:4326":
                ell_str = " +datum=WGS84"
            lon0 = geo_double_keys.get(3080, geo_double_keys.get(3088, 0.0))
            lat0 = geo_double_keys.get(3081, geo_double_keys.get(3089, 0.0))
            fe = geo_double_keys.get(3082, geo_double_keys.get(3086, 0.0))
            fn = geo_double_keys.get(3083, geo_double_keys.get(3087, 0.0))
            k0 = geo_double_keys.get(3092, 1.0)
            sp1 = geo_double_keys.get(3078)
            sp2 = geo_double_keys.get(3079)
            if coord_trans == 7:  # CT_Mercator
                lat_ts_part = f" +lat_ts={sp1}" if sp1 is not None else ""
                proj_crs = (
                    f"+proj=merc{lat_ts_part} +lon_0={lon0} +k={k0} "
                    f"+x_0={fe} +y_0={fn}{ell_str} +units=m +no_defs"
                )
            elif coord_trans == 1:  # CT_TransverseMercator
                proj_crs = (
                    f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k={k0} "
                    f"+x_0={fe} +y_0={fn}{ell_str} +units=m +no_defs"
                )
            elif coord_trans == 15:  # CT_PolarStereographic
                sv_lon = geo_double_keys.get(3095, lon0)
                lat_origin = 90.0 if lat0 >= 0.0 else -90.0
                lat_ts = lat0 if abs(lat0) > 0.0 else lat_origin
                proj_crs = (
                    f"+proj=stere +lat_0={lat_origin} +lat_ts={lat_ts} +lon_0={sv_lon} "
                    f"+k={k0} +x_0={fe} +y_0={fn}{ell_str} +units=m +no_defs"
                )
            elif coord_trans == 8 and sp1 is not None:  # CT_LambertConfConic_2SP
                sp2_val = sp2 if sp2 is not None else sp1
                proj_crs = (
                    f"+proj=lcc +lat_1={sp1} +lat_2={sp2_val} +lat_0={lat0} +lon_0={lon0} "
                    f"+x_0={fe} +y_0={fn}{ell_str} +units=m +no_defs"
                )
            elif coord_trans == 11 and sp1 is not None:  # CT_AlbersEqualArea
                sp2_val = sp2 if sp2 is not None else sp1
                proj_crs = (
                    f"+proj=aea +lat_1={sp1} +lat_2={sp2_val} +lat_0={lat0} +lon_0={lon0} "
                    f"+x_0={fe} +y_0={fn}{ell_str} +units=m +no_defs"
                )

    if proj_crs is not None:
        crs: str | None = proj_crs
        is_geographic = False
    elif model_type in (1, 3):
        crs = f"GeoTIFF ModelType={model_type} (user-defined projected/geocentric CRS)"
        is_geographic = False
    else:
        crs = geog_crs
        is_geographic = _is_geographic_crs(crs)

    # 2. Extract bounds and 6-element GDAL affine from ModelTiepointTag (33922) +
    #    ModelPixelScaleTag (33550) or ModelTransformationTag (34264)
    extent: tuple[float, float, float, float] = (-180.0, 180.0, -90.0, 90.0)
    flip_x = False
    flip_y = False
    affine: list[float] | None = None
    is_rotated = False
    scale = [float(v) for v in _as_list(tags.get(33550))]
    tie = [float(v) for v in _as_list(tags.get(33922))]
    xform = [float(v) for v in _as_list(tags.get(34264))]

    if len(scale) >= 2 and len(tie) >= 6 and scale[0] != 0.0 and scale[1] != 0.0:
        sx, sy = scale[0], scale[1]
        ti, tj, _, tx, ty, _ = tie[:6]
        x0 = tx - ti * sx
        y0 = ty + tj * sy
        if pixel_is_point:
            x0 -= 0.5 * sx
            y0 += 0.5 * sy
        x1 = x0 + width * sx
        y1 = y0 - height * sy
        flip_x = sx < 0.0
        flip_y = sy < 0.0
        extent = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
        affine = [extent[0], abs(sx), 0.0, extent[3], 0.0, -abs(sy)]
    elif len(xform) >= 16:
        a, b, c_z, tx = xform[0], xform[1], xform[2], xform[3]
        d, e, f_z, ty = xform[4], xform[5], xform[6], xform[7]
        if abs(c_z) > 1e-12 or abs(f_z) > 1e-12:
            raise ValueError(
                f"3D skewed GeoTIFF ModelTransformationTag (c_z={c_z}, f_z={f_z}) is not supported."
            )
        det = a * e - b * d
        if not math.isfinite(det) or abs(det) <= 1e-24:
            raise ValueError(
                f"Degenerate GeoTIFF ModelTransformationTag affine (a={a}, b={b}, d={d}, e={e})"
            )
        ox = tx - (0.5 * (a + b) if pixel_is_point else 0.0)
        oy = ty - (0.5 * (d + e) if pixel_is_point else 0.0)
        if abs(b) > 1e-12 or abs(d) > 1e-12:
            is_rotated = True
            flip_x = False
            flip_y = False
            affine = [ox, a, b, oy, d, e]
            extent = _affine_corners_extent(affine, width, height)
        else:
            x1 = ox + a * width
            y1 = oy + e * height
            flip_x = a < 0.0
            flip_y = e > 0.0
            extent = (min(ox, x1), max(ox, x1), min(oy, y1), max(oy, y1))
            affine = [extent[0], abs(a), 0.0, extent[3], 0.0, -abs(e)]

    # 3. GDAL_NODATA tag (42113)
    nodata: float | None = None
    raw_nd = tags.get(42113)
    if raw_nd is not None:
        try:
            nd_val = float(str(raw_nd).strip())
            if math.isfinite(nd_val):
                nodata = nd_val
        except (OverflowError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_geo_io_metadata._extract_geotiff_meta_from_tags: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

    return extent, crs, nodata, is_geographic, flip_x, flip_y, affine, is_rotated
