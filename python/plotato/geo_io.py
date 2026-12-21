"""Geospatial raster/CRS auto-detection and zero-dependency vector I/O for Plotato.

Provides:
- ``detect_xarray_geo_metadata``: auto-detects lon/lat coordinates, bounds, CRS
  (``rioxarray`` when present, or CF-convention ``spatial_ref`` / ``crs`` /
  ``grid_mapping`` attributes with zero hard dependency on ``rioxarray``/``rasterio``),
  nodata values, and north-up array orientation.
- ``load_geotiff``: reads single-band scalar or RGB/RGBA GeoTIFF files via
  ``rasterio`` when installed, or falls back to a pure-Python TIFF/GeoTIFF tag
  reader (supporting ``ModelPixelScaleTag`` 33550, ``ModelTiepointTag`` 33922,
  ``ModelTransformationTag`` 34264, ``GeoKeyDirectoryTag`` 34735,
  ``GDAL_NODATA`` 42113, and uncompressed numeric or Pillow-decodable TIFFs).
- ``load_shapefile``: pure-Python binary ESRI Shapefile (``.shp`` + optional
  ``.dbf`` / ``.prj``) reader supporting Point, PolyLine, Polygon, MultiPoint
  (and Z/M variants) with zero ``pyshp``/``fiona``/``geopandas`` dependency.
- ``parse_wkb`` / ``load_geoparquet``: pure-Python OGC/ISO/EWKB decoder and
  GeoParquet reader backed by ``pyarrow.parquet`` with zero ``geopandas``/``shapely``
  dependency.
- ``load_geo_vector``: unified loader accepting GeoJSON paths/strings/dicts,
  ``.shp`` paths, ``.parquet``/``.geoparquet`` paths, and any Python object
  implementing ``__geo_interface__``.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Xarray CRS & Bounds Auto-Detection
# ─────────────────────────────────────────────────────────────────────────────

_LON_CANDIDATES = ("lon", "longitude", "lons", "x", "xlon", "nav_lon", "rlon")
_LAT_CANDIDATES = ("lat", "latitude", "lats", "y", "ylat", "nav_lat", "rlat")
_GEOGRAPHIC_EPSG_CODES = frozenset(
    {
        4326,  # WGS 84
        4269,  # NAD83
        4267,  # NAD27
        4258,  # ETRS89
        4283,  # GDA94
        4019,  # Unknown datum based upon GRS 1980
        4167,  # NZGD2000
        4322,  # WGS 72
        4979,  # WGS 84 3D
        4612,  # JGD2000
        4674,  # SIRGAS 2000
        4490,  # CGCS2000
        4148,  # Hartebeesthoek94
        4277,  # OSGB36
        4230,  # ED50
        404000,  # CRS:84 / spherical earth
    }
)
_EPSG_RE = re.compile(r"\bepsg\s*:\s*(\d+)\b", re.IGNORECASE)


def _is_xarray_dataarray(obj: Any) -> bool:
    return (
        hasattr(obj, "dims")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and hasattr(obj, "attrs")
    )


def _coord_1d_values(coord: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(getattr(coord, "values", coord))
    except Exception:
        return None
    if arr.ndim != 1 or arr.size < 2 or arr.dtype.kind not in "iuf":
        return None
    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        return None
    return out


def _detect_axis_role(name: str, coord: Any) -> str | None:
    attrs = getattr(coord, "attrs", {}) or {}
    std = str(attrs.get("standard_name", "")).strip().lower()
    axis = str(attrs.get("axis", "")).strip().upper()
    units = str(attrs.get("units", "")).strip().lower()
    lname = str(name).strip().lower()

    if std in ("longitude", "projection_x_coordinate") or axis == "X":
        return "lon"
    if std in ("latitude", "projection_y_coordinate") or axis == "Y":
        return "lat"
    if "degrees_east" in units or "degree_east" in units or units == "degrees_e":
        return "lon"
    if "degrees_north" in units or "degree_north" in units or units == "degrees_n":
        return "lat"
    if lname in _LON_CANDIDATES:
        return "lon"
    if lname in _LAT_CANDIDATES:
        return "lat"
    return None


def _unwrap_lon_centers(lon_arr: np.ndarray) -> np.ndarray:
    """Unwrap 1D longitude centers cleanly across the ±180° antimeridian branch cut.

    Only steps strictly exceeding 180° in magnitude (e.g. ``[179, -179]`` -> ``[179, 181]``)
    are unwrapped, preserving 2-column global grids like ``[-90, 90]`` untouched.
    """
    vals = np.asarray(lon_arr, dtype=np.float64).ravel()
    if vals.size > 0 and not np.all(np.isfinite(vals)):
        raise ValueError("Longitude coordinates must be finite")
    if vals.size < 2:
        return vals.copy()
    out = np.empty(vals.size, dtype=np.float64)
    out[0] = float(vals[0])
    for i in range(1, vals.size):
        d = float(vals[i]) - out[i - 1]
        while d > 180.0:
            d -= 360.0
        while d < -180.0:
            d += 360.0
        out[i] = out[i - 1] + d
    return out


def _centers_to_extent_1d(vals: np.ndarray) -> tuple[float, float]:
    """Convert 1D coordinate center array into outer pixel-edge `(min_edge, max_edge)`."""
    if vals.size == 1:
        v = float(vals[0])
        return (v - 0.5, v + 0.5)
    diffs = np.diff(vals)
    d0 = float(diffs[0])
    d1 = float(diffs[-1])
    edge_start = float(vals[0]) - 0.5 * d0
    edge_end = float(vals[-1]) + 0.5 * d1
    return (min(edge_start, edge_end), max(edge_start, edge_end))


def _extract_cf_crs_from_attrs(attrs: Mapping[str, Any]) -> str | None:
    if not attrs:
        return None
    for key in (
        "crs_wkt",
        "spatial_ref",
        "wkt",
        "crs",
        "proj4",
        "proj4text",
        "epsg_code",
        "epsg",
    ):
        val = attrs.get(key)
        if val is None:
            continue
        if isinstance(val, (int, np.integer)):
            return f"EPSG:{int(val)}"
        s = str(val).strip()
        if s:
            if s.isdigit():
                return f"EPSG:{s}"
            return s
    gm_name = str(attrs.get("grid_mapping_name", "")).strip().lower()
    if gm_name:
        if gm_name == "latitude_longitude":
            return "EPSG:4326"
        return gm_name
    return None


def _detect_cf_crs(da: Any) -> str | None:
    # 1. rioxarray accessor when available
    rio = getattr(da, "rio", None)
    if rio is not None:
        try:
            rio_crs = rio.crs
            if rio_crs is not None:
                return str(rio_crs)
        except Exception:
            pass

    attrs = getattr(da, "attrs", {}) or {}
    coords = getattr(da, "coords", {}) or {}

    # 2. Explicit CF grid_mapping reference in da.attrs or da.encoding
    gm_ref = attrs.get("grid_mapping")
    if gm_ref is None:
        enc = getattr(da, "encoding", {}) or {}
        gm_ref = enc.get("grid_mapping")
    if isinstance(gm_ref, str) and gm_ref.strip():
        gm_key = gm_ref.strip().split()[0]
        if gm_key in coords:
            found = _extract_cf_crs_from_attrs(
                getattr(coords[gm_key], "attrs", {}) or {}
            )
            if found:
                return found

    # 3. Standard CF coordinate variables (`spatial_ref`, `crs`, `projection`)
    for cname in ("spatial_ref", "crs", "projection", "grid_mapping"):
        if cname in coords:
            cobj = coords[cname]
            found = _extract_cf_crs_from_attrs(getattr(cobj, "attrs", {}) or {})
            if found:
                return found
            try:
                raw_val = getattr(cobj, "values", None)
                if raw_val is not None and np.ndim(raw_val) == 0:
                    s = str(raw_val.item()).strip()
                    if s and s.lower() not in ("0", "none", "nan"):
                        return s
            except Exception:
                pass

    # 4. Direct attributes on the DataArray itself
    found = _extract_cf_crs_from_attrs(attrs)
    if found:
        return found
    return None


def _is_geographic_crs(crs: Any) -> bool:
    """Return True if ``crs`` is absent or clearly a geographic lon/lat degree CRS.

    Returns False for any projected CRS (UTM, Web Mercator, LCC, PROJCS/PROJCRS WKT,
    non-longlat PROJ4 strings, or projected EPSG codes such as ``EPSG:32631``).
    """
    if crs is None:
        return True

    # rasterio.crs.CRS / pyproj.CRS objects expose `.is_geographic` directly
    if hasattr(crs, "is_geographic"):
        try:
            return bool(crs.is_geographic)
        except Exception:
            pass

    # PROJJSON dict (as stored in GeoParquet `b"geo"` metadata)
    if isinstance(crs, Mapping):
        ctype = str(crs.get("type", "")).strip().lower()
        if ctype in (
            "projectedcrs",
            "compoundcrs",
            "derivedprojectedcrs",
            "engineeringcrs",
        ):
            return False
        if ctype == "geographiccrs":
            return True
        if "conversion" in crs or "projection" in crs:
            return False
        cid = crs.get("id")
        if isinstance(cid, Mapping):
            auth = str(cid.get("authority", "")).strip().upper()
            code = cid.get("code")
            if auth == "EPSG" and code is not None:
                try:
                    return int(code) in _GEOGRAPHIC_EPSG_CODES
                except (TypeError, ValueError):
                    return False
            if auth == "OGC" and str(code).upper() in ("CRS84", "CRS84H"):
                return True
        name = str(crs.get("name", "")).strip().lower()
        if name in ("wgs 84 (crs84)", "wgs 84", "wgs84", "crs84"):
            return True
        return False

    low = str(crs).strip().lower()
    if not low:
        return True

    # Explicitly projected WKT / PROJ4 checks MUST run BEFORE checking for "wgs 84"
    # because projected WKTs embed a nested GEOGCS["WGS 84", ...].
    if re.search(
        r"\b(?:projcs|projcrs|projectedcrs|compoundcrs|boundcrs|local_cs)\s*\[",
        low,
    ):
        return False
    if "+proj=" in low:
        return "+proj=longlat" in low or "+proj=latlong" in low

    # Explicit EPSG:<code> string (e.g. EPSG:4326 vs EPSG:32631)
    m = _EPSG_RE.search(low)
    if m is not None:
        return int(m.group(1)) in _GEOGRAPHIC_EPSG_CODES

    if re.match(r"^\s*(?:geogcs|geogcrs|geographiccrs)\s*\[", low):
        return True

    if low in (
        "crs:84",
        "ogc:crs84",
        "latitude_longitude",
        "wgs84",
        "wgs 84",
        "nad83",
        "nad27",
        "etrs89",
        "lonlat",
        "latlon",
    ):
        return True

    return False


def _format_crs_label(crs: Any) -> str:
    if isinstance(crs, Mapping):
        cid = crs.get("id")
        if (
            isinstance(cid, Mapping)
            and cid.get("authority")
            and cid.get("code") is not None
        ):
            return f"{cid['authority']}:{cid['code']}"
        if crs.get("name"):
            return str(crs["name"])
    s = str(crs).strip()
    return s if len(s) <= 120 else s[:117] + "..."


def detect_xarray_geo_metadata(
    da: Any,
    *,
    orient: bool = True,
    orient_lon: bool | None = None,
    orient_lat: bool | None = None,
) -> dict[str, Any]:
    """Inspect an ``xarray.DataArray`` and extract array, geo extent, CRS, and nodata.

    Supports both ``rioxarray`` (when installed) and CF-convention ``spatial_ref`` /
    ``crs`` / ``grid_mapping`` metadata with zero hard dependency on ``rioxarray`` or
    ``rasterio``.

    Parameters
    ----------
    da : xarray.DataArray
        Input 2D scalar or 3D RGB/RGBA DataArray.
    orient : bool, default True
        When True, flips rows/columns as needed so row 0 corresponds to ``lat_max``
        (north-up) and column 0 corresponds to ``lon_min`` (west-to-east). Pass
        ``orient=False`` when explicit external ``lon``/``lat`` arrays will handle
        orientation to avoid double-flipping.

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

    raw = np.asarray(da.values)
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

    lon_vals = _coord_1d_values(coords[lon_name]) if lon_name in coords else None
    lat_vals = _coord_1d_values(coords[lat_name]) if lat_name in coords else None

    unwrapped_antimeridian = False
    if lon_vals is not None:
        raw_lon_vals = lon_vals
        lon_vals = _unwrap_lon_centers(raw_lon_vals)
        unwrapped_antimeridian = not np.allclose(raw_lon_vals, lon_vals)

    # Orient west->east and north->south (row 0 = lat_max)
    do_orient_lon = orient if orient_lon is None else bool(orient_lon)
    do_orient_lat = orient if orient_lat is None else bool(orient_lat)
    if do_orient_lon and lon_vals is not None and lon_vals[0] > lon_vals[-1]:
        arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
        lon_vals = lon_vals[::-1]
    if do_orient_lat and lat_vals is not None and lat_vals[0] < lat_vals[-1]:
        arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
        lat_vals = lat_vals[::-1]

    # Bounds: prefer rioxarray.bounds() if present, unless 1D longitudes unwrapped across
    # the antimeridian (where rio.bounds() can report a conflicting wrapped span).
    extent: tuple[float, float, float, float] | None = None
    rio = getattr(da, "rio", None)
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
        except Exception:
            pass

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
        except Exception:
            pass
    if nodata is None:
        for src_map in (attrs, encoding):
            for key in ("_FillValue", "missing_value", "nodata", "NODATA"):
                if key in src_map and src_map[key] is not None:
                    try:
                        val = float(src_map[key])
                        if math.isfinite(val):
                            nodata = val
                            break
                    except Exception:
                        pass
            if nodata is not None:
                break

    crs = _detect_cf_crs(da)
    return {
        "data": np.ascontiguousarray(arr),
        "extent": extent,
        "crs": crs,
        "nodata": nodata,
        "lon_name": lon_name,
        "lat_name": lat_name,
        "is_geographic": _is_geographic_crs(crs),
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


def _read_tiff_ifd_tags(raw: bytes) -> dict[int, Any]:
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

    tags: dict[int, Any] = {"_endian": endian}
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


def _as_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    return [val]


def _extract_geotiff_meta_from_tags(
    tags: Mapping[int, Any], width: int, height: int
) -> tuple[
    tuple[float, float, float, float], str | None, float | None, bool, bool, bool
]:
    """Extract (extent, crs, nodata, is_geographic, flip_x, flip_y) from parsed TIFF tags."""
    # 1. Parse GeoKeyDirectoryTag (34735)
    geog_crs: str | None = None
    proj_crs: str | None = None
    model_type: int | None = None
    pixel_is_point = False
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
                    if citation:
                        proj_crs = citation
            elif key_id == 2049 and tiff_tag_loc == 34737 and geog_crs is None:
                ascii_params = str(tags.get(34737, ""))
                if val_off + count <= len(ascii_params):
                    citation = ascii_params[val_off : val_off + count].strip("| \x00")
                    if citation:
                        geog_crs = citation

    if proj_crs is not None:
        crs: str | None = proj_crs
        is_geographic = False
    elif model_type in (1, 3):
        crs = geog_crs or f"GeoTIFF ModelType={model_type} (projected/geocentric)"
        is_geographic = False
    else:
        crs = geog_crs
        is_geographic = _is_geographic_crs(crs)

    # 2. Extract bounds from ModelTiepointTag (33922) + ModelPixelScaleTag (33550)
    #    or ModelTransformationTag (34264)
    extent: tuple[float, float, float, float] = (-180.0, 180.0, -90.0, 90.0)
    flip_x = False
    flip_y = False
    scale = [float(v) for v in _as_list(tags.get(33550))]
    tie = [float(v) for v in _as_list(tags.get(33922))]
    xform = [float(v) for v in _as_list(tags.get(34264))]

    if len(scale) >= 2 and len(tie) >= 6 and scale[0] != 0.0 and scale[1] != 0.0:
        sx, sy = scale[0], scale[1]
        ti, tj, _, tx, ty, _ = tie[:6]
        # Top-left corner of pixel (0, 0)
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
    elif len(xform) >= 16:
        a, b, c_z, tx = xform[0], xform[1], xform[2], xform[3]
        d, e, f_z, ty = xform[4], xform[5], xform[6], xform[7]
        if abs(b) > 1e-12 or abs(d) > 1e-12 or abs(c_z) > 1e-12 or abs(f_z) > 1e-12:
            raise ValueError(
                "Rotated or sheared GeoTIFF ModelTransformationTag affine transforms "
                f"(b={b}, d={d}) are not supported; warp to a north-up grid first."
            )
        if abs(a) <= 1e-15 or abs(e) <= 1e-15:
            raise ValueError(
                f"Degenerate GeoTIFF ModelTransformationTag scale (a={a}, e={e})"
            )
        x0 = tx - (0.5 * a if pixel_is_point else 0.0)
        y0 = ty - (0.5 * e if pixel_is_point else 0.0)
        x1 = x0 + a * width
        y1 = y0 + e * height
        flip_x = a < 0.0
        flip_y = e > 0.0
        extent = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))

    # 3. GDAL_NODATA tag (42113)
    nodata: float | None = None
    raw_nd = tags.get(42113)
    if raw_nd is not None:
        try:
            nd_val = float(str(raw_nd).strip())
            if math.isfinite(nd_val):
                nodata = nd_val
        except Exception:
            pass

    return extent, crs, nodata, is_geographic, flip_x, flip_y


def _load_geotiff_pure_python(
    path: Path, *, band: int | None = None, allow_projected: bool = False
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, Any]]:
    raw = path.read_bytes()
    tags = _read_tiff_ifd_tags(raw)
    endian = str(tags["_endian"])
    width = int(tags.get(256, 0))
    height = int(tags.get(257, 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid GeoTIFF dimensions {width}x{height} in {path}")

    compression = int(tags.get(259, 1))
    samples_per_pixel = int(tags.get(277, 1))
    planar_config = int(tags.get(284, 1))
    bits_list = [int(b) for b in _as_list(tags.get(258, 8))]
    bps = bits_list[0] if bits_list else 8
    sf_list = [int(s) for s in _as_list(tags.get(339, 1))]
    sample_format = sf_list[0] if sf_list else 1  # 1=uint, 2=int, 3=float
    has_tiles = 324 in tags or 322 in tags

    extent, crs, nodata, is_geographic, flip_x, flip_y = (
        _extract_geotiff_meta_from_tags(tags, width, height)
    )
    if not is_geographic and not allow_projected:
        raise ValueError(
            f"GeoTIFF `{path}` uses projected CRS {_format_crs_label(crs)!r}; Plotato expects "
            "geographic lon/lat degrees (e.g. EPSG:4326). Reproject the raster to EPSG:4326 first."
        )
    meta = {
        "crs": crs,
        "nodata": nodata,
        "reader": "pure_python",
        "is_geographic": is_geographic,
    }

    if compression == 1 and not has_tiles and planar_config == 1:
        dtype_map: dict[tuple[int, int], str] = {
            (1, 8): "u1",
            (1, 16): "u2",
            (1, 32): "u4",
            (2, 8): "i1",
            (2, 16): "i2",
            (2, 32): "i4",
            (3, 32): "f4",
            (3, 64): "f8",
        }
        dt_code = dtype_map.get((sample_format, bps))
        if dt_code is None:
            raise ImportError(
                f"Unsupported GeoTIFF pixel format (sample_format={sample_format}, "
                f"bits={bps}) in {path}; install `rasterio` to read this file."
            )
        dtype = np.dtype(f"{endian}{dt_code}")
        strip_offsets = [int(o) for o in _as_list(tags.get(273))]
        strip_counts = [int(c) for c in _as_list(tags.get(279))]
        if not strip_offsets or len(strip_offsets) != len(strip_counts):
            raise ValueError(
                f"Missing or malformed TIFF StripOffsets/StripByteCounts in {path}"
            )
        buf = bytearray()
        for off, cnt in zip(strip_offsets, strip_counts):
            if off < 0 or cnt < 0 or off + cnt > len(raw):
                raise ValueError(
                    f"Truncated TIFF strip data in {path}: offset={off}, count={cnt}, "
                    f"file_len={len(raw)}"
                )
            buf.extend(raw[off : off + cnt])
        expected_elems = height * width * samples_per_pixel
        expected_bytes = expected_elems * dtype.itemsize
        if len(buf) < expected_bytes:
            raise ValueError(
                f"Truncated TIFF pixel data in {path}: got {len(buf)} bytes, "
                f"expected {expected_bytes}"
            )
        arr = np.frombuffer(buf, dtype=dtype, count=expected_elems)
        if samples_per_pixel == 1:
            arr = arr.reshape((height, width)).astype(np.float64)
        else:
            arr = arr.reshape((height, width, samples_per_pixel))
            if band is not None:
                arr = arr[:, :, int(band) - 1].astype(np.float64)
            elif samples_per_pixel in (3, 4) and dtype == np.uint8:
                arr = np.ascontiguousarray(arr)
            else:
                arr = arr[:, :, 0].astype(np.float64)
        if flip_x:
            arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
        if flip_y:
            arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
        return np.ascontiguousarray(arr), extent, meta

    # Fallback to Pillow for compressed standard RGB / grayscale GeoTIFFs
    try:
        from PIL import Image as PilImage

        with PilImage.open(path) as im:
            arr = np.asarray(im)
        if arr.ndim == 3 and band is not None:
            arr = arr[:, :, int(band) - 1].astype(np.float64)
        elif arr.ndim == 2:
            arr = arr.astype(np.float64)
        if flip_x:
            arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
        if flip_y:
            arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
        meta["reader"] = "pillow+geotiff_tags"
        return np.ascontiguousarray(arr), extent, meta
    except Exception as exc:
        raise ImportError(
            f"GeoTIFF `{path}` uses compression={compression} / tiled={has_tiles} which "
            f"requires `rasterio` (`pip install rasterio`). Underlying error: {exc}"
        ) from exc


def load_geotiff(
    path: str | os.PathLike[str],
    *,
    band: int | None = None,
    prefer_rasterio: bool = True,
    allow_projected: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, Any]]:
    """Load a GeoTIFF file into ``(array, extent, metadata)``.

    Uses ``rasterio`` when available (and ``prefer_rasterio=True``), otherwise falls
    back to Plotato's pure-Python TIFF/GeoTIFF tag reader (supporting standard
    uncompressed numeric GeoTIFFs and Pillow-decodable compressed GeoTIFFs).
    Rejects projected CRS inputs (unless ``allow_projected=True``) and rotated/sheared
    affine transforms with a clear ``ValueError``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {p}")

    if prefer_rasterio:
        try:
            import rasterio

            with rasterio.open(p) as src:
                tf = src.transform
                if abs(float(tf.b)) > 1e-12 or abs(float(tf.d)) > 1e-12:
                    raise ValueError(
                        f"Rotated or sheared GeoTIFF affine transform (b={tf.b}, d={tf.d}) "
                        f"in `{p}` is not supported; warp to a north-up grid first."
                    )
                crs_obj = src.crs
                crs = str(crs_obj) if crs_obj is not None else None
                is_geo = _is_geographic_crs(crs_obj)
                if not is_geo and not allow_projected:
                    raise ValueError(
                        f"GeoTIFF `{p}` uses projected CRS {_format_crs_label(crs)!r}; Plotato "
                        "expects geographic lon/lat degrees (e.g. EPSG:4326). Reproject the "
                        "raster to EPSG:4326 first."
                    )
                bounds = src.bounds
                nodata = (
                    float(src.nodata)
                    if src.nodata is not None and math.isfinite(float(src.nodata))
                    else None
                )
                if band is not None:
                    arr = src.read(int(band)).astype(np.float64)
                elif src.count == 1:
                    arr = src.read(1).astype(np.float64)
                elif src.count in (3, 4) and src.dtypes[0] == "uint8":
                    arr = np.transpose(
                        src.read([1, 2, 3] if src.count == 3 else [1, 2, 3, 4]),
                        (1, 2, 0),
                    )
                    arr = np.ascontiguousarray(arr)
                else:
                    arr = src.read(1).astype(np.float64)
                if float(tf.a) < 0.0:
                    arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
                if float(tf.e) > 0.0:
                    arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
                extent = (
                    min(float(bounds.left), float(bounds.right)),
                    max(float(bounds.left), float(bounds.right)),
                    min(float(bounds.bottom), float(bounds.top)),
                    max(float(bounds.bottom), float(bounds.top)),
                )
                return (
                    np.ascontiguousarray(arr),
                    extent,
                    {
                        "crs": crs,
                        "nodata": nodata,
                        "reader": "rasterio",
                        "is_geographic": is_geo,
                    },
                )
        except ImportError:
            pass

    return _load_geotiff_pure_python(p, band=band, allow_projected=allow_projected)


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python Binary ESRI Shapefile (.shp + .dbf + .prj) Reader
# ─────────────────────────────────────────────────────────────────────────────


def _ring_signed_area(ring: list[list[float]]) -> float:
    area = 0.0
    n = len(ring)
    if n < 3:
        return 0.0
    for i in range(n - 1):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[i + 1][0], ring[i + 1][1]
        area += (x0 * y1) - (x1 * y0)
    return 0.5 * area


def _read_dbf_records(dbf_path: Path) -> list[dict[str, Any]]:
    raw = dbf_path.read_bytes()
    if len(raw) < 32:
        raise ValueError(
            f"Truncated DBF header in `{dbf_path}`: got {len(raw)} bytes, need at least 32"
        )
    num_records = struct.unpack_from("<I", raw, 4)[0]
    header_len = struct.unpack_from("<H", raw, 8)[0]
    record_len = struct.unpack_from("<H", raw, 10)[0]
    if header_len < 33 or header_len > len(raw):
        raise ValueError(
            f"Invalid or truncated DBF header length ({header_len}) in `{dbf_path}` "
            f"(file_len={len(raw)})"
        )
    if record_len == 0:
        raise ValueError(f"Invalid DBF record length 0 in `{dbf_path}`")

    fields: list[tuple[str, str, int, int]] = []
    pos = 32
    found_terminator = False
    while pos < header_len:
        if raw[pos] == 0x0D:
            found_terminator = True
            break
        if pos + 32 > header_len:
            raise ValueError(
                f"Truncated DBF field descriptor at byte {pos} in `{dbf_path}`"
            )
        name = (
            raw[pos : pos + 11]
            .split(b"\x00", 1)[0]
            .decode("utf-8", errors="replace")
            .strip()
        )
        ftype = chr(raw[pos + 11])
        flen = raw[pos + 16]
        fdec = raw[pos + 17]
        fields.append((name, ftype, flen, fdec))
        pos += 32

    if not found_terminator:
        raise ValueError(f"Missing DBF header terminator (0x0D) in `{dbf_path}`")

    expected_rec_len = 1 + sum(f[2] for f in fields)
    if expected_rec_len > record_len:
        raise ValueError(
            f"DBF field widths sum to {expected_rec_len} bytes exceeding record_len={record_len} in `{dbf_path}`"
        )

    expected_end = header_len + num_records * record_len
    if expected_end > len(raw):
        raise ValueError(
            f"Truncated DBF records in `{dbf_path}`: expected {num_records} records "
            f"({expected_end} bytes), file has {len(raw)} bytes"
        )

    records: list[dict[str, Any]] = []
    rec_pos = header_len
    for _ in range(num_records):
        rec_bytes = raw[rec_pos : rec_pos + record_len]
        rec_pos += record_len
        offset = 1  # byte 0 is deletion flag
        props: dict[str, Any] = {}
        for name, ftype, flen, fdec in fields:
            chunk = rec_bytes[offset : offset + flen]
            offset += flen
            text = chunk.decode("utf-8", errors="replace").strip()
            if ftype in ("N", "F"):
                if not text:
                    props[name] = None
                else:
                    try:
                        props[name] = (
                            int(text) if fdec == 0 and "." not in text else float(text)
                        )
                    except ValueError:
                        props[name] = text
            elif ftype == "L":
                props[name] = text.upper() in ("T", "Y", "1")
            else:
                props[name] = text
        records.append(props)
    return records


def load_shapefile(
    path: str | os.PathLike[str], *, allow_projected: bool = False
) -> dict[str, Any]:
    """Read an ESRI Shapefile (``.shp`` + optional ``.dbf`` / ``.prj``) in pure Python.

    Supports Null (0), Point (1/11/21), PolyLine (3/13/23), Polygon (5/15/25), and
    MultiPoint (8/18/28) records with strict binary truncation checks and zero external
    dependencies. Rejects projected ``.prj`` CRS unless ``allow_projected=True``.
    """
    shp_path = Path(path)
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    # Check optional sibling .prj for projected CRS
    prj_path = shp_path.with_suffix(".prj")
    if not prj_path.exists():
        prj_upper = shp_path.with_suffix(".PRJ")
        prj_path = prj_upper if prj_upper.exists() else prj_path
    if prj_path.exists() and not allow_projected:
        prj_text = prj_path.read_text(encoding="utf-8", errors="replace").strip()
        if prj_text and not _is_geographic_crs(prj_text):
            raise ValueError(
                f"Shapefile `{shp_path}` uses projected CRS ({_format_crs_label(prj_text)!r}); "
                "Plotato expects geographic lon/lat degrees (e.g. EPSG:4326). Reproject the "
                "Shapefile to EPSG:4326 first."
            )

    raw = shp_path.read_bytes()
    if len(raw) < 100:
        raise ValueError(f"Shapefile `{shp_path}` is shorter than 100-byte header")
    file_code = struct.unpack_from(">i", raw, 0)[0]
    if file_code != 9994:
        raise ValueError(
            f"Invalid ESRI Shapefile magic code {file_code} (expected 9994)"
        )
    file_words = struct.unpack_from(">i", raw, 24)[0]
    expected_file_bytes = file_words * 2
    if expected_file_bytes < 100 or expected_file_bytes > len(raw):
        raise ValueError(
            f"Truncated ESRI Shapefile `{shp_path}`: header declares {expected_file_bytes} "
            f"bytes, file has {len(raw)} bytes"
        )

    dbf_path = shp_path.with_suffix(".dbf")
    if not dbf_path.exists():
        dbf_upper = shp_path.with_suffix(".DBF")
        dbf_path = dbf_upper if dbf_upper.exists() else dbf_path
    has_dbf = dbf_path.exists()
    dbf_records = _read_dbf_records(dbf_path) if has_dbf else []

    features: list[dict[str, Any]] = []
    pos = 100
    rec_idx = 0
    while pos < expected_file_bytes:
        if pos + 8 > expected_file_bytes:
            raise ValueError(
                f"Truncated ESRI Shapefile record header at byte {pos} in `{shp_path}`"
            )
        rec_num, content_words = struct.unpack_from(">ii", raw, pos)
        pos += 8
        content_len = content_words * 2
        if content_len < 4 or pos + content_len > expected_file_bytes:
            raise ValueError(
                f"Truncated ESRI Shapefile record #{rec_num} in `{shp_path}`: "
                f"declared {content_len} bytes, remaining={expected_file_bytes - pos}"
            )
        rec = raw[pos : pos + content_len]
        pos += content_len

        if has_dbf and rec_idx >= len(dbf_records):
            raise ValueError(
                f"DBF record count ({len(dbf_records)}) is smaller than SHP record count in `{shp_path}`"
            )
        props = dict(dbf_records[rec_idx]) if has_dbf else {}
        rec_idx += 1

        shape_type = struct.unpack_from("<i", rec, 0)[0]
        geom: dict[str, Any] | None = None

        if shape_type == 0:
            geom = None
        elif shape_type in (1, 11, 21):  # Point / PointZ / PointM
            min_bytes = 20 if shape_type == 1 else 28
            if len(rec) < min_bytes:
                raise ValueError(
                    f"Truncated ESRI Point record #{rec_num} (type={shape_type}): "
                    f"got {len(rec)} bytes, need at least {min_bytes}"
                )
            x, y = struct.unpack_from("<dd", rec, 4)
            geom = {"type": "Point", "coordinates": [x, y]}
        elif shape_type in (8, 18, 28):  # MultiPoint / Z / M
            if len(rec) < 40:
                raise ValueError(f"Truncated ESRI MultiPoint record #{rec_num}")
            num_pts = struct.unpack_from("<i", rec, 36)[0]
            if num_pts < 0 or 40 + 16 * num_pts > len(rec):
                raise ValueError(
                    f"Truncated ESRI MultiPoint record #{rec_num}: {num_pts} points exceed {len(rec)} bytes"
                )
            coords = [
                list(struct.unpack_from("<dd", rec, 40 + 16 * i))
                for i in range(num_pts)
            ]
            geom = {"type": "MultiPoint", "coordinates": coords}
        elif shape_type in (3, 13, 23, 5, 15, 25):  # PolyLine / Polygon (+ Z / M)
            if len(rec) < 44:
                raise ValueError(f"Truncated ESRI PolyLine/Polygon record #{rec_num}")
            num_parts, num_pts = struct.unpack_from("<ii", rec, 36)
            pts_off = 44 + 4 * num_parts
            if num_parts < 0 or num_pts < 0 or pts_off + 16 * num_pts > len(rec):
                raise ValueError(
                    f"Truncated ESRI PolyLine/Polygon record #{rec_num}: "
                    f"parts={num_parts}, pts={num_pts} exceed {len(rec)} bytes"
                )
            parts = list(struct.unpack_from(f"<{num_parts}i", rec, 44))
            for p_i, p_start in enumerate(parts):
                if (
                    p_start < 0
                    or p_start > num_pts
                    or (p_i > 0 and p_start < parts[p_i - 1])
                ):
                    raise ValueError(
                        f"Invalid part index {p_start} in ESRI record #{rec_num}"
                    )
            all_pts = [
                list(struct.unpack_from("<dd", rec, pts_off + 16 * i))
                for i in range(num_pts)
            ]
            rings: list[list[list[float]]] = []
            for p_i in range(num_parts):
                start = parts[p_i]
                end = parts[p_i + 1] if p_i + 1 < num_parts else num_pts
                ring = all_pts[start:end]
                if ring:
                    rings.append(ring)

            if shape_type in (3, 13, 23):
                if len(rings) == 1:
                    geom = {"type": "LineString", "coordinates": rings[0]}
                elif len(rings) > 1:
                    geom = {"type": "MultiLineString", "coordinates": rings}
            else:
                # ESRI spec: outer rings are clockwise (signed area < 0), holes are CCW (> 0).
                polygons: list[list[list[list[float]]]] = []
                for ring in rings:
                    if not polygons or _ring_signed_area(ring) <= 0.0:
                        polygons.append([ring])
                    else:
                        polygons[-1].append(ring)
                if len(polygons) == 1:
                    geom = {"type": "Polygon", "coordinates": polygons[0]}
                elif len(polygons) > 1:
                    geom = {"type": "MultiPolygon", "coordinates": polygons}
        else:
            raise ValueError(f"Unsupported ESRI Shapefile geometry type {shape_type}")

        if geom is not None:
            features.append({"type": "Feature", "geometry": geom, "properties": props})

    return {"type": "FeatureCollection", "features": features}


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python WKB Decoder & GeoParquet Reader (via pyarrow.parquet)
# ─────────────────────────────────────────────────────────────────────────────


def _parse_wkb_at(buf: memoryview, offset: int) -> tuple[dict[str, Any], int]:
    buf_len = len(buf)
    if offset + 5 > buf_len:
        raise ValueError("Truncated WKB geometry buffer")
    byte_order = buf[offset]
    offset += 1
    if byte_order == 1:
        endian = "<"
    elif byte_order == 0:
        endian = ">"
    else:
        raise ValueError(f"Invalid WKB byte order flag {byte_order}")

    raw_type = struct.unpack_from(f"{endian}I", buf, offset)[0]
    offset += 4

    # Handle both EWKB bitflags and ISO WKB +1000/+2000/+3000 codes
    has_z = bool(raw_type & 0x80000000)
    has_m = bool(raw_type & 0x40000000)
    has_srid = bool(raw_type & 0x20000000)
    base_type = raw_type & 0x0FFFFFFF

    if base_type >= 3000:
        has_z = True
        has_m = True
        base_type -= 3000
    elif base_type >= 2000:
        has_m = True
        base_type -= 2000
    elif base_type >= 1000:
        has_z = True
        base_type -= 1000

    if has_srid:
        if offset + 4 > buf_len:
            raise ValueError("Truncated WKB SRID field")
        offset += 4  # skip SRID uint32

    dims = 2 + int(has_z) + int(has_m)
    pt_stride = dims * 8

    def read_u32() -> int:
        nonlocal offset
        if offset + 4 > buf_len:
            raise ValueError("Truncated WKB count header")
        val = int(struct.unpack_from(f"{endian}I", buf, offset)[0])
        offset += 4
        return val

    def read_points(n: int) -> list[list[float]]:
        nonlocal offset
        need = n * pt_stride
        if offset + need > buf_len:
            raise ValueError(
                f"Truncated WKB coordinate sequence: need {need} bytes at offset {offset}, "
                f"buffer has {buf_len} bytes"
            )
        pts: list[list[float]] = []
        for _ in range(n):
            x, y = struct.unpack_from(f"{endian}dd", buf, offset)
            offset += pt_stride
            pts.append([x, y])
        return pts

    if base_type == 1:  # Point (2D / Z / M / ZM)
        if offset + pt_stride > buf_len:
            raise ValueError(
                f"Truncated WKB Point: need {pt_stride} bytes at offset {offset}, "
                f"buffer has {buf_len} bytes"
            )
        x, y = struct.unpack_from(f"{endian}dd", buf, offset)
        offset += pt_stride
        return {"type": "Point", "coordinates": [x, y]}, offset

    if base_type == 2:  # LineString
        n_pts = read_u32()
        return {"type": "LineString", "coordinates": read_points(n_pts)}, offset

    if base_type == 3:  # Polygon
        n_rings = read_u32()
        rings: list[list[list[float]]] = []
        for _ in range(n_rings):
            n_pts = read_u32()
            rings.append(read_points(n_pts))
        return {"type": "Polygon", "coordinates": rings}, offset

    if base_type == 4:  # MultiPoint
        n_geoms = read_u32()
        coords: list[list[float]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            coords.append(sub["coordinates"])
        return {"type": "MultiPoint", "coordinates": coords}, offset

    if base_type == 5:  # MultiLineString
        n_geoms = read_u32()
        lines: list[list[list[float]]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            lines.append(sub["coordinates"])
        return {"type": "MultiLineString", "coordinates": lines}, offset

    if base_type == 6:  # MultiPolygon
        n_geoms = read_u32()
        polys: list[list[list[list[float]]]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            polys.append(sub["coordinates"])
        return {"type": "MultiPolygon", "coordinates": polys}, offset

    if base_type == 7:  # GeometryCollection
        n_geoms = read_u32()
        geoms: list[dict[str, Any]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            geoms.append(sub)
        return {"type": "GeometryCollection", "geometries": geoms}, offset

    raise ValueError(
        f"Unsupported WKB geometry type code {base_type} (raw={raw_type:#x})"
    )


def parse_wkb(data: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Decode OGC/ISO/EWKB geometry bytes into a GeoJSON geometry dict in pure Python."""
    mv = memoryview(data)
    geom, end_offset = _parse_wkb_at(mv, 0)
    if end_offset > len(mv):
        raise ValueError("Truncated WKB geometry buffer")
    return geom


def load_geoparquet(
    path: str | os.PathLike[str],
    *,
    geometry_column: str | None = None,
    allow_projected: bool = False,
) -> dict[str, Any]:
    """Read a GeoParquet file via ``pyarrow.parquet`` and pure-Python WKB decoding.

    Requires only ``pyarrow`` (zero ``geopandas`` or ``shapely`` dependency). Returns a
    GeoJSON ``FeatureCollection`` dict with all non-geometry columns as feature properties.
    Rejects projected CRS in ``b"geo"`` metadata unless ``allow_projected=True``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoParquet file not found: {p}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading GeoParquet files requires `pyarrow` (`pip install pyarrow`)."
        ) from exc

    table = pq.read_table(p)
    schema_meta = table.schema.metadata or {}
    geo_meta: dict[str, Any] = {}
    if b"geo" in schema_meta:
        try:
            geo_meta = json.loads(schema_meta[b"geo"].decode("utf-8"))
        except Exception:
            geo_meta = {}

    geom_col = geometry_column or geo_meta.get("primary_column")
    if geom_col is None:
        for candidate in ("geometry", "geom", "wkb_geometry", "the_geom"):
            if candidate in table.column_names:
                geom_col = candidate
                break
    if geom_col is None or geom_col not in table.column_names:
        raise ValueError(
            f"Could not locate geometry column in GeoParquet `{p}`; "
            f"available columns: {table.column_names}"
        )

    # Validate CRS in GeoParquet column metadata
    col_meta = (geo_meta.get("columns") or {}).get(geom_col) or {}
    pq_crs = col_meta.get("crs")
    if pq_crs is not None and not allow_projected and not _is_geographic_crs(pq_crs):
        raise ValueError(
            f"GeoParquet `{p}` uses projected CRS {_format_crs_label(pq_crs)!r}; Plotato "
            "expects geographic lon/lat degrees (e.g. EPSG:4326 / OGC:CRS84). Reproject "
            "the dataset to EPSG:4326 first."
        )

    geom_values = table.column(geom_col).to_pylist()
    prop_cols = [c for c in table.column_names if c != geom_col]
    prop_data = {c: table.column(c).to_pylist() for c in prop_cols}

    features: list[dict[str, Any]] = []
    for i, raw_geom in enumerate(geom_values):
        if raw_geom is None:
            continue
        if isinstance(raw_geom, (bytes, bytearray, memoryview)):
            geom = parse_wkb(raw_geom)
        elif isinstance(raw_geom, str) and raw_geom.lstrip().startswith("{"):
            geom = json.loads(raw_geom)
        else:
            raise ValueError(
                f"Unsupported geometry cell type {type(raw_geom).__name__} in column `{geom_col}`"
            )
        props = {c: prop_data[c][i] for c in prop_cols}
        features.append({"type": "Feature", "geometry": geom, "properties": props})

    return {"type": "FeatureCollection", "features": features}


# ─────────────────────────────────────────────────────────────────────────────
# Unified Vector Source Normalization
# ─────────────────────────────────────────────────────────────────────────────


def _normalize_geojson_obj(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, Mapping):
        raise TypeError(f"Expected GeoJSON mapping, got {type(obj).__name__}")
    gtype = obj.get("type")
    if gtype == "FeatureCollection":
        feats = [dict(f) for f in obj.get("features", []) if isinstance(f, Mapping)]
        return {"type": "FeatureCollection", "features": feats}
    if gtype == "Feature":
        return {"type": "FeatureCollection", "features": [dict(obj)]}
    if gtype in (
        "Point",
        "MultiPoint",
        "LineString",
        "MultiLineString",
        "Polygon",
        "MultiPolygon",
        "GeometryCollection",
    ):
        return {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "geometry": dict(obj), "properties": {}}],
        }
    raise ValueError(f"Unrecognized GeoJSON object type: {gtype!r}")


def load_geo_vector(source: Any, *, allow_projected: bool = False) -> dict[str, Any]:
    """Normalize any supported geospatial vector source into a GeoJSON ``FeatureCollection``.

    Accepts:
    - Path or string to ``.geojson`` / ``.json``, ``.shp`` (ESRI Shapefile), or
      ``.parquet`` / ``.geoparquet`` (GeoParquet)
    - Raw GeoJSON string or dict (``FeatureCollection``, ``Feature``, or bare Geometry)
    - Any Python object implementing ``__geo_interface__`` (e.g. ``geopandas.GeoDataFrame``,
      ``shapely`` geometries)
    - Iterable of GeoJSON features or ``__geo_interface__`` objects
    """
    if isinstance(source, (str, os.PathLike)):
        s = os.fspath(source)
        if isinstance(s, str) and s.lstrip().startswith("{"):
            return _normalize_geojson_obj(json.loads(s))
        p = Path(s)
        suffix = p.suffix.lower()
        if suffix == ".shp":
            return load_shapefile(p, allow_projected=allow_projected)
        if suffix in (".parquet", ".geoparquet"):
            return load_geoparquet(p, allow_projected=allow_projected)
        if suffix in (".geojson", ".json") or p.exists():
            return _normalize_geojson_obj(json.loads(p.read_text(encoding="utf-8")))
        raise FileNotFoundError(f"Vector file not found: {p}")

    if hasattr(source, "__geo_interface__"):
        src_crs = getattr(source, "crs", None)
        if (
            src_crs is not None
            and not allow_projected
            and not _is_geographic_crs(src_crs)
        ):
            raise ValueError(
                f"Vector source uses projected CRS {_format_crs_label(src_crs)!r}; Plotato "
                "expects geographic lon/lat degrees (e.g. EPSG:4326). Reproject the geometries "
                "to EPSG:4326 first (e.g. gdf.to_crs('EPSG:4326'))."
            )
        gi = source.__geo_interface__
        return _normalize_geojson_obj(gi)

    if isinstance(source, Mapping):
        return _normalize_geojson_obj(source)

    if isinstance(source, Iterable):
        features: list[dict[str, Any]] = []
        for item in source:
            fc = load_geo_vector(item, allow_projected=allow_projected)
            features.extend(fc["features"])
        return {"type": "FeatureCollection", "features": features}

    raise TypeError(
        f"Unsupported geo_vector source of type {type(source).__name__}; expected a path "
        "(.geojson/.shp/.parquet), GeoJSON dict/string, or __geo_interface__ object."
    )
