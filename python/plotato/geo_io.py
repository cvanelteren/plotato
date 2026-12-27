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
from collections.abc import Iterable, Mapping, Sequence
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
_EPSG_RE = re.compile(r"^\s*epsg\s*:\s*(\d+)\s*$", re.IGNORECASE)


def _is_xarray_dataarray(obj: Any) -> bool:
    return (
        hasattr(obj, "dims")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and hasattr(obj, "attrs")
        and not hasattr(obj, "data_vars")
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


def _finite_float_attr(
    attrs: Mapping[str, Any], key: str, default: float | None = None
) -> float | None:
    if key not in attrs or attrs[key] is None:
        return default
    try:
        val = float(attrs[key])
    except (TypeError, ValueError):
        return float("nan")
    return val


def _cf_ellipsoid_status(attrs: Mapping[str, Any]) -> str:
    """Classify CF grid_mapping ellipsoid attributes: 'wgs84', 'wgs84_sphere', 'unspecified', or 'other'."""
    has_any = any(
        attrs.get(k) is not None
        for k in (
            "earth_radius",
            "semi_major_axis",
            "semi_minor_axis",
            "inverse_flattening",
            "reference_ellipsoid_name",
            "horizontal_datum_name",
        )
    )
    if not has_any:
        return "unspecified"

    er = _finite_float_attr(attrs, "earth_radius")
    a = _finite_float_attr(attrs, "semi_major_axis")
    b = _finite_float_attr(attrs, "semi_minor_axis")
    rf = _finite_float_attr(attrs, "inverse_flattening")
    for v in (er, a, b, rf):
        if v is not None and not math.isfinite(v):
            return "other"

    if er is not None:
        return "wgs84_sphere" if abs(er - 6_378_137.0) < 1.0 else "other"

    if a is not None:
        if abs(a - 6_378_137.0) >= 1.0:
            return "other"
        if b is not None and abs(b - 6_378_137.0) < 1.0 and rf is None:
            return "wgs84_sphere"
        if rf is not None and abs(rf - 298.257_223_563) < 1e-3:
            return "wgs84"
        if b is not None and abs(b - 6_356_752.314_245) < 1.0:
            return "wgs84"
        return "other"

    if b is not None or rf is not None:
        return "other"

    ell_name = str(attrs.get("reference_ellipsoid_name", "")).strip().lower()
    dat_name = str(attrs.get("horizontal_datum_name", "")).strip().lower()
    if ell_name and ell_name not in (
        "wgs 84",
        "wgs84",
        "wgs_1984",
        "grs 1980",
        "grs80",
    ):
        return "other"
    if dat_name and dat_name not in ("wgs 84", "wgs84", "wgs_1984", "nad83", "etrs89"):
        return "other"
    return "wgs84"


def _extract_cf_crs_from_attrs(attrs: Mapping[str, Any]) -> Any:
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
    if not gm_name:
        return None

    ell_status = _cf_ellipsoid_status(attrs)
    cf_dict = dict(attrs)

    if gm_name == "latitude_longitude":
        if ell_status in ("unspecified", "wgs84"):
            return "EPSG:4326"
        return cf_dict

    if gm_name == "rotated_latitude_longitude":
        # Preserve complete CF dict (grid_north_pole_latitude/longitude) when parameters exist!
        if len(cf_dict) > 1:
            return cf_dict
        return "rotated_latitude_longitude"

    if gm_name == "transverse_mercator":
        if ell_status in ("unspecified", "wgs84"):
            lon0 = _finite_float_attr(attrs, "longitude_of_central_meridian", 0.0)
            lat0 = _finite_float_attr(attrs, "latitude_of_projection_origin", 0.0)
            k0 = _finite_float_attr(attrs, "scale_factor_at_central_meridian", 1.0)
            fe = _finite_float_attr(attrs, "false_easting", 0.0)
            fn = _finite_float_attr(attrs, "false_northing", 0.0)
            if (
                lon0 is not None
                and lat0 is not None
                and k0 is not None
                and fe is not None
                and fn is not None
                and all(math.isfinite(v) for v in (lon0, lat0, k0, fe, fn))
                and abs(lat0) < 1e-9
                and abs(k0 - 0.9996) < 1e-6
                and abs(fe - 500_000.0) < 1e-3
                and (abs(fn) < 1e-3 or abs(fn - 10_000_000.0) < 1e-3)
            ):
                z_f = (lon0 + 183.0) / 6.0
                z_i = int(round(z_f))
                if abs(z_f - z_i) < 1e-6 and 1 <= z_i <= 60:
                    code = (32700 + z_i) if fn > 1_000_000.0 else (32600 + z_i)
                    return f"EPSG:{code}"
        return cf_dict

    if gm_name == "polar_stereographic":
        if ell_status in ("unspecified", "wgs84"):
            lat0 = _finite_float_attr(attrs, "latitude_of_projection_origin", 90.0)
            lon0 = _finite_float_attr(
                attrs,
                "straight_vertical_longitude_from_pole",
                _finite_float_attr(attrs, "longitude_of_projection_origin", 0.0),
            )
            lat_ts = _finite_float_attr(attrs, "standard_parallel", lat0)
            k0 = _finite_float_attr(attrs, "scale_factor_at_projection_origin", None)
            fe = _finite_float_attr(attrs, "false_easting", 0.0)
            fn = _finite_float_attr(attrs, "false_northing", 0.0)
            if (
                lat0 is not None
                and lon0 is not None
                and lat_ts is not None
                and fe is not None
                and fn is not None
                and all(math.isfinite(v) for v in (lat0, lon0, lat_ts, fe, fn))
                and abs(abs(lat0) - 90.0) < 1e-6
                and abs(fe) < 1e-3
                and abs(fn) < 1e-3
                and (k0 is None or (math.isfinite(k0) and abs(k0 - 1.0) < 1e-9))
                and (
                    attrs.get("standard_parallel") is not None
                    or k0 is None
                    or abs(k0 - 1.0) < 1e-9
                )
            ):
                return (
                    f"+proj=stere +lat_0={lat0} +lat_ts={lat_ts} +lon_0={lon0} "
                    f"+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
                )
        return cf_dict

    if gm_name == "mercator":
        # Strictly require explicit WGS84 sphere for EPSG:3857; ellipsoidal CF Mercator delegates to pyproj!
        if ell_status == "wgs84_sphere":
            lon0 = _finite_float_attr(attrs, "longitude_of_projection_origin", 0.0)
            lat_ts = _finite_float_attr(attrs, "standard_parallel", 0.0)
            k0 = _finite_float_attr(attrs, "scale_factor_at_projection_origin", 1.0)
            fe = _finite_float_attr(attrs, "false_easting", 0.0)
            fn = _finite_float_attr(attrs, "false_northing", 0.0)
            if (
                lon0 is not None
                and lat_ts is not None
                and k0 is not None
                and fe is not None
                and fn is not None
                and all(math.isfinite(v) for v in (lon0, lat_ts, k0, fe, fn))
                and abs(lon0) < 1e-9
                and abs(lat_ts) < 1e-9
                and abs(k0 - 1.0) < 1e-9
                and abs(fe) < 1e-3
                and abs(fn) < 1e-3
            ):
                return "EPSG:3857"
        return cf_dict

    # Preserve complete CF grid_mapping dict for pyproj.CRS.from_cf(...) fallback!
    if len(cf_dict) > 1:
        return cf_dict
    return gm_name


def _detect_cf_crs(da: Any) -> Any:
    # 1. rioxarray accessor when available
    rio = getattr(da, "rio", None)
    if rio is not None:
        try:
            rio_crs = rio.crs
            if rio_crs is not None:
                return rio_crs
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
    """Return True if ``crs`` is absent or clearly a non-derived geographic lon/lat degree CRS.

    Returns False for any projected CRS (UTM, Web Mercator, LCC, PROJCS/PROJCRS WKT,
    non-longlat PROJ4 strings, projected EPSG codes such as ``EPSG:32631``) AND for
    derived geographic CRSs such as CF rotated-pole (`DERIVINGCONVERSION` / `is_derived`).
    """
    if crs is None:
        return True

    # rasterio.crs.CRS / pyproj.CRS objects expose `.is_geographic` (but rotated pole
    # has is_geographic=True AND is_derived=True!)
    if hasattr(crs, "is_geographic"):
        try:
            if getattr(crs, "is_derived", False):
                return False
            if hasattr(crs, "to_wkt"):
                wkt_low = str(crs.to_wkt()).lower()
                if "derivingconversion" in wkt_low or "pole rotation" in wkt_low:
                    return False
            return bool(crs.is_geographic)
        except Exception:
            pass

    # PROJJSON or CF grid_mapping dict
    if isinstance(crs, Mapping):
        if "grid_mapping_name" in crs:
            return str(crs["grid_mapping_name"]).strip().lower() == "latitude_longitude"
        ctype = str(crs.get("type", "")).strip().lower()
        if ctype in (
            "projectedcrs",
            "compoundcrs",
            "derivedprojectedcrs",
            "derivedgeographiccrs",
            "engineeringcrs",
        ):
            return False
        if (
            "conversion" in crs
            or "projection" in crs
            or "deriving_conversion" in crs
            or "base_crs" in crs
        ):
            return False
        if ctype == "geographiccrs":
            return True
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

    # Explicitly projected / derived WKT / PROJ4 checks MUST run BEFORE checking geographic shortcuts
    if re.search(
        r"\b(?:projcs|projcrs|projectedcrs|compoundcrs|boundcrs|local_cs|derivingconversion|basegeogcrs|basegeodcrs)\s*\[",
        low,
    ):
        return False
    if "pole rotation" in low or "rotated_latitude_longitude" in low:
        return False
    if "+proj=" in low:
        if "+o_proj=" in low:
            return False
        return "+proj=longlat" in low or "+proj=latlong" in low

    # Exact EPSG:<code> string only (rejects e.g. EPSG:4326.1 or EPSG:+4326)
    m = _EPSG_RE.match(low)
    if m is not None:
        return int(m.group(1)) in _GEOGRAPHIC_EPSG_CODES

    if re.match(r"^\s*(?:geogcs|geogcrs|geographiccrs)\s*\[", low):
        if "rotated" in low:
            return False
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
        if "grid_mapping_name" in crs:
            return f"CF:{crs['grid_mapping_name']}"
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


def _crs_to_parseable_str(crs: Any) -> str | None:
    """Convert any CRS representation (str, rasterio/pyproj CRS, PROJJSON/CF dict) to a string for Rust parsing."""
    if crs is None:
        return None
    if isinstance(crs, Mapping):
        if "grid_mapping_name" in crs:
            # CF dicts only reach here if they did NOT reduce to a built-in EPSG/PROJ string
            return None
        ctype = str(crs.get("type", "")).strip().lower()
        if (
            "deriving_conversion" in crs
            or ctype
            in ("derivedgeographiccrs", "derivedprojectedcrs", "derivedverticalcrs")
            or ("base_crs" in crs and ctype != "projectedcrs")
        ):
            return None
        cid = crs.get("id")
        if isinstance(cid, Mapping):
            auth = str(cid.get("authority", "")).strip().upper()
            code = cid.get("code")
            if auth == "EPSG" and code is not None:
                try:
                    return f"EPSG:{int(code)}"
                except (TypeError, ValueError):
                    pass
            if auth == "OGC" and str(code).upper() in ("CRS84", "CRS84H"):
                return "CRS:84"
        name = crs.get("name")
        if name:
            return str(name)
        return None
    if getattr(crs, "is_derived", False):
        if not getattr(crs, "is_projected", False):
            return None
        if hasattr(crs, "to_wkt"):
            try:
                if "derivingconversion" in str(crs.to_wkt()).lower():
                    return None
            except Exception:
                return None
    if hasattr(crs, "to_epsg"):
        try:
            epsg = crs.to_epsg()
            if epsg is not None:
                return f"EPSG:{int(epsg)}"
        except Exception:
            pass
    if hasattr(crs, "to_wkt"):
        try:
            wkt = crs.to_wkt()
            if wkt:
                return str(wkt)
        except Exception:
            pass
    s = str(crs).strip()
    return s if s else None


def parse_builtin_crs(crs: Any) -> str | None:
    """Resolve ``crs`` into a canonical built-in pure-Rust CRS string, or ``None`` if exotic.

    Parameters
    ----------
    crs : str, int, Mapping, or CRS-like
        CRS specification such as an EPSG code/string (``"EPSG:32631"``, ``3857``),
        PROJ4 string, WKT string, PROJJSON mapping, or ``pyproj.CRS``-like object.

    Returns
    -------
    str or None
        Canonical EPSG identifier supported natively by Plotato's pure-Rust CRS engine
        (e.g. ``"EPSG:4326"``, ``"EPSG:3857"``, UTM, Polar Stereographic), or ``None``
        when ``pyproj`` fallback is required.
    """
    crs_str = _crs_to_parseable_str(crs)
    if not crs_str:
        return None
    from . import _plotato

    return _plotato.parse_input_crs(crs_str)


def _unsupported_crs_error(crs: Any, context: str = "Geospatial data") -> ValueError:
    return ValueError(
        f"{context} uses projected CRS {_format_crs_label(crs)!r} which is outside Plotato's "
        "built-in pure-Rust CRS set (EPSG:4326, EPSG:3857, UTM EPSG:32601-32660 / "
        "32701-32760, and WGS84 Polar Stereographic EPSG:3413 / EPSG:3031). "
        "Install `pyproj` (`pip install pyproj`) for automatic reprojection of exotic CRSs."
    )


def _reject_malformed_epsg_str(crs: Any, *, context: str) -> None:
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
        except Exception:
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
    except Exception as exc:
        raise ValueError(
            f"{context} uses unsupported or invalid projected CRS {_format_crs_label(src_crs)!r}: {exc}"
        ) from exc


def reproject_coords_to_wgs84(
    xs: Any, ys: Any, crs: Any, *, context: str = "Geospatial coordinates"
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
    fc: dict[str, Any], crs: Any, *, context: str = "Vector source"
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

    def _collect_coords(obj: Any) -> None:
        if not isinstance(obj, (list, tuple)) or not obj:
            return
        if isinstance(obj[0], (int, float, np.number)):
            if len(obj) >= 2:
                xs_list.append(float(obj[0]))
                ys_list.append(float(obj[1]))
            return
        for item in obj:
            _collect_coords(item)

    def _collect_geom(geom: Any) -> None:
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
        if x_arr.size == 1:
            lon_s, lat_s = transformer.transform(float(x_arr[0]), float(y_arr[0]))
            lons_arr = np.array([float(lon_s)], dtype=np.float64)
            lats_arr = np.array([float(lat_s)], dtype=np.float64)
        else:
            lons_t, lats_t = transformer.transform(x_arr, y_arr)
            lons_arr = np.asarray(lons_t, dtype=np.float64)
            lats_arr = np.asarray(lats_t, dtype=np.float64)

    cursor = [0]

    def _replace_coords(obj: Any) -> Any:
        if not isinstance(obj, (list, tuple)) or not obj:
            return obj
        if isinstance(obj[0], (int, float, np.number)):
            if len(obj) >= 2:
                idx = cursor[0]
                cursor[0] = idx + 1
                return [float(lons_arr[idx]), float(lats_arr[idx])]
            return list(obj)
        return [_replace_coords(item) for item in obj]

    def _replace_geom(geom: Any) -> Any:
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
    crs: Any,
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
        except Exception:
            pass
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


def detect_xarray_geo_metadata(
    da: Any,
    *,
    orient: bool = True,
    orient_lon: bool | None = None,
    orient_lat: bool | None = None,
    crs: Any = None,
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
        except Exception:
            pass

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
    tags: Mapping[int, Any], width: int, height: int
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
        except Exception:
            pass

    return extent, crs, nodata, is_geographic, flip_x, flip_y, affine, is_rotated


def _load_geotiff_pure_python(
    path: Path, *, band: int | None = None, allow_projected: bool = False
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, Any]]:
    raw = path.read_bytes()
    # Route BigTIFF (version 43) directly to Plotato's pure-Rust GeoTIFF decoder
    if len(raw) >= 4 and raw[:2] in (b"II", b"MM"):
        endian_probe = "<" if raw[:2] == b"II" else ">"
        if struct.unpack_from(f"{endian_probe}H", raw, 2)[0] == 43:
            return load_geotiff_rust(path, band=band, allow_projected=allow_projected)
    tags = _read_tiff_ifd_tags(raw)
    endian = str(tags["_endian"])
    width = int(tags.get(256, 0))
    height = int(tags.get(257, 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid GeoTIFF dimensions {width}x{height} in {path}")

    compression = int(tags.get(259, 1))
    predictor = int(tags.get(317, 1))
    samples_per_pixel = int(tags.get(277, 1))
    planar_config = int(tags.get(284, 1))
    bits_list = [int(b) for b in _as_list(tags.get(258, 8))]
    bps = bits_list[0] if bits_list else 8
    sf_list = [int(s) for s in _as_list(tags.get(339, 1))]
    sample_format = sf_list[0] if sf_list else 1  # 1=uint, 2=int, 3=float
    has_tiles = 324 in tags or 322 in tags

    extent, crs, nodata, is_geographic, flip_x, flip_y, affine, is_rotated = (
        _extract_geotiff_meta_from_tags(tags, width, height)
    )
    builtin_crs = parse_builtin_crs(crs) if crs is not None else "EPSG:4326"
    if not is_geographic and builtin_crs == "EPSG:4326":
        builtin_crs = None
    needs_pyproj = False
    if not is_geographic and builtin_crs is None:
        needs_pyproj = True
        if not allow_projected:
            _get_pyproj_transformer(crs, "EPSG:4326", context=f"GeoTIFF `{path}`")
    meta = {
        "crs": crs,
        "source_crs": builtin_crs,
        "affine": affine,
        "is_rotated": is_rotated,
        "needs_pyproj": needs_pyproj,
        "nodata": nodata,
        "reader": "pure_python",
        "is_geographic": is_geographic,
    }

    if compression == 1 and not has_tiles and planar_config == 1 and predictor == 1:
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

    # Pure-Rust GeoTIFF decoder for LZW, Deflate, PackBits, tiled, or Predictor=2/3 rasters
    if compression in (1, 5, 8, 32773, 32946):
        try:
            from . import _plotato

            rust_res = _plotato.read_geotiff_rust(
                str(path), band=int(band) if band is not None else None
            )
            arr_r = np.ascontiguousarray(rust_res["data"])
            meta["reader"] = "rust_geotiff"
            meta["compression"] = int(rust_res["compression"])
            return arr_r, extent, meta
        except Exception:
            pass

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


def load_geotiff_rust(
    path: str | os.PathLike[str],
    *,
    band: int | None = None,
    allow_projected: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, Any]]:
    """Load an uncompressed or Deflate-compressed GeoTIFF directly in pure Rust.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the GeoTIFF (``.tif`` / ``.tiff``) file on disk.
    band : int, optional
        1-based band index to extract from multi-band rasters (auto-selects single band
        or RGB/RGBA composite when ``None``).
    allow_projected : bool, default False
        When ``True``, skip ``pyproj`` validation for exotic projected CRSs outside
        Plotato's built-in pure-Rust CRS set.

    Returns
    -------
    tuple of (numpy.ndarray, tuple of 4 float, dict)
        Three-tuple ``(array, (xmin, xmax, ymin, ymax), metadata)`` with CRS, affine,
        and nodata details.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {p}")
    from . import _plotato

    rust_res = _plotato.read_geotiff_rust(
        str(p), band=int(band) if band is not None else None
    )
    crs_r = rust_res["crs"]
    is_geo_r = bool(rust_res["is_geographic"])
    builtin_r = rust_res["source_crs"]
    if not is_geo_r and builtin_r == "EPSG:4326":
        builtin_r = None
    needs_pyproj_r = False
    if not is_geo_r and builtin_r is None:
        needs_pyproj_r = True
        if not allow_projected:
            _get_pyproj_transformer(crs_r, "EPSG:4326", context=f"GeoTIFF `{p}`")
    arr_r = np.ascontiguousarray(rust_res["data"])
    ext_r = tuple(float(v) for v in rust_res["extent"])
    return (
        arr_r,
        (ext_r[0], ext_r[1], ext_r[2], ext_r[3]),
        {
            "crs": crs_r,
            "source_crs": builtin_r,
            "affine": rust_res["affine"],
            "is_rotated": bool(rust_res["is_rotated"]),
            "needs_pyproj": needs_pyproj_r,
            "nodata": rust_res["nodata"],
            "reader": "rust_geotiff",
            "compression": int(rust_res["compression"]),
            "is_geographic": is_geo_r,
        },
    )


def load_geotiff(
    path: str | os.PathLike[str],
    *,
    band: int | None = None,
    prefer_rasterio: bool = True,
    prefer_rust: bool = False,
    allow_projected: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, Any]]:
    """Load a GeoTIFF file into ``(array, extent, metadata)``.

    Uses ``rasterio`` when available (and ``prefer_rasterio=True``), or Plotato's
    pure-Rust GeoTIFF reader (when ``prefer_rust=True`` or for Deflate/tiled TIFFs),
    or the pure-Python TIFF/GeoTIFF tag reader for uncompressed TIFFs.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the GeoTIFF file on disk.
    band : int, optional
        1-based raster band index to read (reads band 1 or RGB/RGBA automatically if ``None``).
    prefer_rasterio : bool, default True
        Use ``rasterio`` when installed before falling back to Plotato's built-in readers.
    prefer_rust : bool, default False
        Route directly to Plotato's zero-dependency pure-Rust GeoTIFF decoder.
    allow_projected : bool, default False
        When ``True``, allow returning rasters in exotic projected CRSs without requiring ``pyproj``.

    Returns
    -------
    tuple of (numpy.ndarray, tuple of 4 float, dict)
        Three-tuple ``(array, (xmin, xmax, ymin, ymax), metadata)`` containing the
        oriented raster array, spatial extent, CRS, affine transform, and nodata value.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {p}")

    if prefer_rust:
        return load_geotiff_rust(p, band=band, allow_projected=allow_projected)

    if prefer_rasterio:
        try:
            import rasterio

            with rasterio.open(p) as src:
                tf = src.transform
                tf_a = float(tf.a)
                tf_b = float(tf.b)
                tf_c = float(getattr(tf, "c", 0.0))
                tf_d = float(tf.d)
                tf_e = float(tf.e)
                tf_f = float(getattr(tf, "f", 0.0))
                is_rotated = abs(tf_b) > 1e-12 or abs(tf_d) > 1e-12
                det = tf_a * tf_e - tf_b * tf_d
                if not math.isfinite(det) or abs(det) <= 1e-24:
                    raise ValueError(
                        f"Degenerate GeoTIFF affine transform in `{p}`: "
                        f"(a={tf_a}, b={tf_b}, d={tf_d}, e={tf_e})"
                    )
                crs_obj = src.crs
                crs = str(crs_obj) if crs_obj is not None else None
                is_geo = _is_geographic_crs(crs_obj)
                builtin_crs = (
                    parse_builtin_crs(crs_obj) if crs_obj is not None else "EPSG:4326"
                )
                needs_pyproj = False
                if not is_geo and builtin_crs is None:
                    needs_pyproj = True
                    if not allow_projected:
                        _get_pyproj_transformer(
                            crs_obj, "EPSG:4326", context=f"GeoTIFF `{p}`"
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

                if is_rotated:
                    affine: list[float] | None = [
                        tf_c,
                        tf_a,
                        tf_b,
                        tf_f,
                        tf_d,
                        tf_e,
                    ]
                    extent = _affine_corners_extent(affine, arr.shape[1], arr.shape[0])
                else:
                    if tf_a < 0.0:
                        arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
                    if tf_e > 0.0:
                        arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
                    extent = (
                        min(float(bounds.left), float(bounds.right)),
                        max(float(bounds.left), float(bounds.right)),
                        min(float(bounds.bottom), float(bounds.top)),
                        max(float(bounds.bottom), float(bounds.top)),
                    )
                    affine = [
                        extent[0],
                        abs(tf_a),
                        0.0,
                        extent[3],
                        0.0,
                        -abs(tf_e),
                    ]
                return (
                    np.ascontiguousarray(arr),
                    extent,
                    {
                        "crs": crs,
                        "source_crs": builtin_crs,
                        "affine": affine,
                        "is_rotated": is_rotated,
                        "needs_pyproj": needs_pyproj,
                        "nodata": nodata,
                        "reader": "rasterio",
                        "is_geographic": is_geo,
                    },
                )
        except ImportError:
            pass

    return _load_geotiff_pure_python(p, band=band, allow_projected=allow_projected)


read_geotiff = load_geotiff


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Rust Binary ESRI Shapefile (.shp + .dbf + .prj) & OGC GeoPackage Readers
# ─────────────────────────────────────────────────────────────────────────────


def _find_sibling_file(base: Path, lower_ext: str, upper_ext: str) -> Path | None:
    cand = base.with_suffix(lower_ext)
    if cand.exists():
        return cand
    cand_u = base.with_suffix(upper_ext)
    if cand_u.exists():
        return cand_u
    return None


def read_shapefile(
    path: str | os.PathLike[str],
    *,
    allow_projected: bool = False,
    crs: Any = None,
) -> dict[str, Any]:
    """Read an ESRI Shapefile (``.shp`` + optional ``.dbf`` / ``.prj``) in pure Rust.

    Decodes Null, Point, PolyLine, Polygon (with clockwise outer rings and holes),
    and MultiPoint geometries (plus Z/M variants) alongside dBase III/IV attributes,
    with zero external GIS dependencies. Automatically inverse-projects supported
    projected ``.prj`` CRSs (or an explicit ``crs`` override) to WGS84 ``(lon, lat)``
    unless ``allow_projected=True``, falling back to ``pyproj`` when installed for
    exotic CRSs.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.shp`` file (sibling ``.dbf`` and ``.prj`` files are discovered
        automatically).
    allow_projected : bool, default False
        When ``True``, preserve native projected coordinates without reprojecting to WGS84.
    crs : str, Mapping, or CRS-like, optional
        Explicit source CRS overriding any sibling ``.prj`` file.

    Returns
    -------
    dict
        GeoJSON ``FeatureCollection`` dictionary.

    Examples
    --------
    >>> import struct, tempfile
    >>> from pathlib import Path
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     shp = Path(tmpdir) / "stations.shp"
    ...     rec = struct.pack("<Idd", 1, -122.42, 37.77)
    ...     rec_hdr = struct.pack(">II", 1, len(rec) // 2)
    ...     hdr = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(rec_hdr) + len(rec)) // 2)
    ...     hdr += struct.pack("<2i8d", 1000, 1, -122.42, 37.77, -122.42, 37.77, 0.0, 0.0, 0.0, 0.0)
    ...     shp.write_bytes(hdr + rec_hdr + rec)
    ...     fc = plt.read_shapefile(shp)
    >>> assert len(fc["features"]) == 1 and fc["features"][0]["geometry"]["type"] == "Point"
    """
    from . import _plotato

    shp_path = Path(path)
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    # Determine effective CRS: explicit `crs` override replaces sibling .prj so coordinates
    # are NEVER transformed twice!
    prj_path = _find_sibling_file(shp_path, ".prj", ".PRJ")
    prj_text: str | None = None
    if prj_path is not None:
        raw_prj = prj_path.read_text(encoding="utf-8", errors="replace").strip()
        if raw_prj:
            prj_text = raw_prj

    eff_crs: Any = crs if crs is not None else prj_text
    needs_reproj = (
        eff_crs is not None and not allow_projected and not _is_geographic_crs(eff_crs)
    )
    builtin_eff = parse_builtin_crs(eff_crs) if needs_reproj else None
    if needs_reproj and builtin_eff is None:
        _get_pyproj_transformer(eff_crs, "EPSG:4326", context=f"Shapefile `{shp_path}`")

    try:
        # When no explicit CRS override and reprojection is enabled (or no .prj), let
        # Rust's read_shapefile_file read .shp/.dbf/.prj directly and reproject built-in CRSs.
        if crs is None and not allow_projected:
            fc_json = _plotato.read_shapefile(str(shp_path))
            fc = json.loads(fc_json)
            if needs_reproj and builtin_eff is None:
                fc = reproject_geojson_to_wgs84(
                    fc, eff_crs, context=f"Shapefile `{shp_path}`"
                )
            return fc

        # With explicit `crs` override or `allow_projected=True`, pass prj=None to Rust
        # so sibling .prj is never applied underneath the override.
        shp_bytes = shp_path.read_bytes()
        dbf_path = _find_sibling_file(shp_path, ".dbf", ".DBF")
        dbf_bytes = dbf_path.read_bytes() if dbf_path is not None else None
        fc = json.loads(_plotato.read_shapefile_bytes(shp_bytes, dbf_bytes, None))
    except ValueError as exc:
        msg = str(exc)
        low = msg.lower()
        if "truncated shapefile" in low or "file too short" in low:
            raise ValueError(f"Truncated ESRI Shapefile `{shp_path}`: {msg}") from exc
        if "truncated dbase" in low or "invalid dbase" in low:
            raise ValueError(f"Truncated DBF `{shp_path}`: {msg}") from exc
        raise

    if needs_reproj:
        return reproject_geojson_to_wgs84(
            fc, eff_crs, context=f"Shapefile `{shp_path}`"
        )
    return fc


load_shapefile = read_shapefile


def list_geopackage_layers(path: str | os.PathLike[str]) -> list[str]:
    """List all vector feature layer names in an OGC GeoPackage (``.gpkg``) in pure Rust.

    Requires zero GDAL, Fiona, SQLite C bindings, or GeoPandas dependencies.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.gpkg`` file.

    Returns
    -------
    list of str
        Feature layer names registered in ``gpkg_contents`` / ``gpkg_geometry_columns``.

    Examples
    --------
    >>> import sqlite3, tempfile
    >>> from pathlib import Path
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     gpkg = Path(tmpdir) / "buoys.gpkg"
    ...     con = sqlite3.connect(gpkg)
    ...     con.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT, identifier TEXT, description TEXT, last_change TEXT, min_x REAL, min_y REAL, max_x REAL, max_y REAL, srs_id INTEGER)")
    ...     con.execute("INSERT INTO gpkg_contents VALUES ('buoys', 'features', 'buoys', '', '', -125, 35, -120, 40, 4326)")
    ...     con.commit(); con.close()
    ...     layers = plt.list_geopackage_layers(gpkg)
    >>> assert layers == ["buoys"]
    """
    from . import _plotato

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoPackage not found: {p}")
    return list(_plotato.list_geopackage_layers(str(p)))


def read_geopackage(
    path: str | os.PathLike[str],
    layer: str | None = None,
    *,
    allow_projected: bool = False,
    crs: Any = None,
) -> dict[str, Any]:
    """Read a vector feature layer from an OGC GeoPackage (``.gpkg``) in pure Rust.

    Uses Plotato's embedded pure-Rust SQLite3 B-tree reader and WKB decoder (zero GDAL,
    Fiona, or Shapely required). Automatically inverse-projects supported projected SRS
    layers (including UTM, Web Mercator, Polar Stereographic, EPSG:3035, EPSG:5070,
    EPSG:2154, EPSG:27700) to WGS84 ``(lon, lat)`` degrees.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.gpkg`` file.
    layer : str, optional
        Vector feature layer name to read (defaults to the first layer in ``gpkg_contents``).
    allow_projected : bool, default False
        When ``True``, skip optional explicit ``crs`` reprojection.
    crs : str, Mapping, or CRS-like, optional
        Optional source CRS to reproject untagged geometries into WGS84.

    Returns
    -------
    dict
        GeoJSON ``FeatureCollection`` dictionary.

    Examples
    --------
    >>> import sqlite3, struct, tempfile
    >>> from pathlib import Path
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     gpkg = Path(tmpdir) / "buoys.gpkg"
    ...     con = sqlite3.connect(gpkg)
    ...     con.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)")
    ...     con.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS84', 4326, 'EPSG', 4326, 'GEOGCS[WGS84]')")
    ...     con.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT, identifier TEXT, description TEXT, last_change TEXT, min_x REAL, min_y REAL, max_x REAL, max_y REAL, srs_id INTEGER)")
    ...     con.execute("INSERT INTO gpkg_contents VALUES ('buoys', 'features', 'buoys', '', '', -125, 35, -120, 40, 4326)")
    ...     con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, geometry_type_name TEXT, srs_id INTEGER, z TINYINT, m TINYINT)")
    ...     con.execute("INSERT INTO gpkg_geometry_columns VALUES ('buoys', 'geom', 'POINT', 4326, 0, 0)")
    ...     con.execute("CREATE TABLE buoys (fid INTEGER PRIMARY KEY, site TEXT, geom BLOB)")
    ...     gp_blob = b"GP" + bytes([0, 1]) + struct.pack("<i", 4326) + struct.pack("<BIdd", 1, 1, -122.42, 37.77)
    ...     con.execute("INSERT INTO buoys VALUES (1, 'SF-01', ?)", (gp_blob,))
    ...     con.commit(); con.close()
    ...     fc = plt.read_geopackage(gpkg, layer="buoys")
    >>> assert len(fc["features"]) == 1 and fc["features"][0]["properties"]["site"] == "SF-01"
    """
    from . import _plotato

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoPackage not found: {p}")
    fc = json.loads(_plotato.read_geopackage(str(p), layer=layer))
    if crs is not None and not allow_projected and not _is_geographic_crs(crs):
        fc = reproject_geojson_to_wgs84(fc, crs, context=f"GeoPackage `{p}`")
    return fc


load_geopackage = read_geopackage


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python Shapefile Helpers (retained for internal compatibility)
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


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python WKB Decoder & GeoParquet Reader (via pyarrow.parquet or polars)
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
    """Decode OGC/ISO/EWKB geometry bytes into a GeoJSON geometry dict in pure Python.

    Parameters
    ----------
    data : bytes, bytearray, or memoryview
        Binary Well-Known Binary (WKB or PostGIS EWKB) geometry payload.

    Returns
    -------
    dict of str to Any
        Decoded GeoJSON geometry dictionary (``Point``, ``LineString``, ``Polygon``,
        ``Multi*``, or ``GeometryCollection``).
    """
    mv = memoryview(data)
    geom, end_offset = _parse_wkb_at(mv, 0)
    if end_offset > len(mv):
        raise ValueError("Truncated WKB geometry buffer")
    return geom


def read_geoparquet(
    path: str | os.PathLike[str],
    geometry_column: str | None = None,
    *,
    allow_projected: bool = False,
    crs: Any = None,
) -> dict[str, Any]:
    """Read a GeoParquet file via ``pyarrow.parquet`` or ``polars`` with pure-Rust WKB decoding.

    Requires ``pyarrow`` or ``polars`` (zero GDAL, Fiona, GeoPandas, or Shapely
    dependency). Inspects GeoParquet ``geo`` metadata (or auto-detects a binary WKB
    ``geometry``/``geom``/``wkb_geometry``/``the_geom`` column), decodes WKB geometries
    in batch via Plotato's pure-Rust WKB decoder, attaches row attributes as GeoJSON
    properties, and reprojects supported projected CRSs to WGS84 unless
    ``allow_projected=True``.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.parquet`` or ``.geoparquet`` file.
    geometry_column : str, optional
        Explicit geometry column name (defaults to GeoParquet ``primary_column`` or
        auto-detected WKB column).
    allow_projected : bool, default False
        When ``True``, preserve native projected coordinates without reprojecting to WGS84.
    crs : str, Mapping, or CRS-like, optional
        Explicit source CRS overriding GeoParquet metadata CRS.

    Returns
    -------
    dict
        GeoJSON ``FeatureCollection`` dictionary.

    Examples
    --------
    >>> import struct, tempfile
    >>> from pathlib import Path
    >>> import pyarrow as pa
    >>> import pyarrow.parquet as pq
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     gpq = Path(tmpdir) / "stations.geoparquet"
    ...     wkb_pt = struct.pack("<BIdd", 1, 1, -122.42, 37.77)
    ...     pq.write_table(pa.table({"site": ["SF-01"], "geometry": [wkb_pt]}), gpq)
    ...     fc = plt.read_geoparquet(gpq)
    >>> assert len(fc["features"]) == 1 and fc["features"][0]["properties"]["site"] == "SF-01"
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoParquet file not found: {p}")

    geo_meta: dict[str, Any] = {}
    column_names: list[str]
    col_data: dict[str, list[Any]]

    try:
        import pyarrow.parquet as pq

        table = pq.read_table(p)
        schema_meta = table.schema.metadata or {}
        if b"geo" in schema_meta:
            try:
                geo_meta = json.loads(schema_meta[b"geo"].decode("utf-8"))
            except Exception:
                geo_meta = {}
        column_names = list(table.column_names)
        col_data = {c: table.column(c).to_pylist() for c in column_names}
    except ImportError:
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Reading GeoParquet files requires `pyarrow` (`pip install pyarrow`) "
                "or `polars` (`pip install polars`)."
            ) from exc

        if hasattr(pl, "read_parquet_metadata"):
            try:
                raw_meta = pl.read_parquet_metadata(p)
                if isinstance(raw_meta, Mapping) and "geo" in raw_meta:
                    geo_meta = json.loads(str(raw_meta["geo"]))
            except Exception:
                geo_meta = {}
        df = pl.read_parquet(p)
        column_names = list(df.columns)
        col_data = {c: df[c].to_list() for c in column_names}

    geom_col = geometry_column or geo_meta.get("primary_column")
    if geom_col is None:
        for candidate in ("geometry", "geom", "wkb_geometry", "the_geom"):
            if candidate in column_names:
                geom_col = candidate
                break
    if geom_col is None or geom_col not in column_names:
        raise ValueError(
            f"Could not locate geometry column in GeoParquet `{p}`; "
            f"available columns: {column_names}"
        )

    # Effective CRS: explicit `crs` override replaces GeoParquet metadata CRS so vertices
    # are NEVER transformed twice!
    col_meta = (geo_meta.get("columns") or {}).get(geom_col) or {}
    pq_crs = crs if crs is not None else col_meta.get("crs")
    needs_reproj = (
        pq_crs is not None and not allow_projected and not _is_geographic_crs(pq_crs)
    )
    if needs_reproj and parse_builtin_crs(pq_crs) is None:
        _get_pyproj_transformer(pq_crs, "EPSG:4326", context=f"GeoParquet `{p}`")

    geom_values = col_data[geom_col]
    prop_cols = [c for c in column_names if c != geom_col]
    prop_data = {c: col_data[c] for c in prop_cols}

    # Native Rust batch WKB decoder fast path when all non-null cells are binary WKB
    non_null_indices: list[int] = []
    wkb_bytes_list: list[bytes] = []
    all_binary = True
    for i, raw_geom in enumerate(geom_values):
        if raw_geom is None:
            continue
        if isinstance(raw_geom, (bytes, bytearray, memoryview)):
            non_null_indices.append(i)
            wkb_bytes_list.append(bytes(raw_geom))
        else:
            all_binary = False
            break

    features: list[dict[str, Any]] = []
    if all_binary and wkb_bytes_list:
        from . import _plotato

        decoded_fc = json.loads(_plotato.parse_wkb_batch_geojson(wkb_bytes_list))
        decoded_feats = decoded_fc.get("features", [])
        for idx_row, feat in zip(non_null_indices, decoded_feats):
            props = {c: prop_data[c][idx_row] for c in prop_cols}
            features.append(
                {
                    "type": "Feature",
                    "geometry": feat["geometry"],
                    "properties": props,
                }
            )
    else:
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

    fc = {"type": "FeatureCollection", "features": features}
    if needs_reproj:
        return reproject_geojson_to_wgs84(fc, pq_crs, context=f"GeoParquet `{p}`")
    return fc


load_geoparquet = read_geoparquet


# ─────────────────────────────────────────────────────────────────────────────
# Native Pure-Rust TopoJSON Arc Decoder & Multi-Resolution Natural Earth Cache
# ─────────────────────────────────────────────────────────────────────────────


def load_topojson(
    source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    object_name: str | None = None,
    allow_projected: bool = False,
    crs: Any = None,
) -> dict[str, Any]:
    """Decode a TopoJSON file, string, or dict into a GeoJSON ``FeatureCollection`` in pure Rust.

    Parameters
    ----------
    source : str, os.PathLike, or Mapping
        Path to a ``.topojson`` file, raw TopoJSON text, or parsed TopoJSON dictionary.
    object_name : str, optional
        Specific named object inside ``objects`` to decode (decodes all objects when ``None``).
    allow_projected : bool, default False
        When ``True``, keep projected coordinates without transforming to WGS84.
    crs : str, Mapping, or CRS-like, optional
        Optional source CRS to reproject decoded vertices into WGS84 ``(lon, lat)``.

    Returns
    -------
    dict of str to Any
        Decoded GeoJSON ``FeatureCollection`` dictionary.
    """
    from . import _plotato

    if isinstance(source, Mapping):
        text = json.dumps(source)
    elif isinstance(source, (str, os.PathLike)):
        s = os.fspath(source)
        if isinstance(s, str) and s.lstrip().startswith("{"):
            text = s
        else:
            p = Path(s)
            if not p.exists():
                raise FileNotFoundError(f"TopoJSON file not found: {p}")
            text = p.read_text(encoding="utf-8")
    else:
        raise TypeError(f"Unsupported TopoJSON source of type {type(source).__name__}")

    fc = json.loads(_plotato.topojson_to_geojson(text, object_name=object_name))
    if crs is not None and not allow_projected and not _is_geographic_crs(crs):
        fc = reproject_geojson_to_wgs84(fc, crs, context="TopoJSON source")
    return fc


def natural_earth_cache_dir() -> Path:
    """Return the local cache directory for multi-resolution (50m/10m) Natural Earth datasets.

    Returns
    -------
    Path
        Filesystem path to the active Natural Earth cache directory.
    """
    from . import _plotato

    return Path(_plotato.default_natural_earth_cache_dir())


def store_natural_earth_cache(
    resolution: str,
    layer: str,
    payload: str | Mapping[str, Any],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Persist a GeoJSON or TopoJSON Natural Earth layer into the local cache directory.

    Parameters
    ----------
    resolution : {'110m', '50m', '10m'}
        Natural Earth scale tier for the cached dataset.
    layer : {'countries', 'coastlines', 'land', 'borders', 'rivers', 'lakes'}
        Natural Earth vector layer identifier.
    payload : str or Mapping
        GeoJSON or TopoJSON content string or dictionary to write to cache.
    cache_dir : str or os.PathLike, optional
        Override target cache directory (defaults to :func:`natural_earth_cache_dir`).

    Returns
    -------
    Path
        Path to the written cached file.
    """
    from . import _plotato

    text = json.dumps(payload) if isinstance(payload, Mapping) else str(payload)
    out = _plotato.store_natural_earth_cache(
        str(resolution),
        str(layer),
        text,
        cache_dir=os.fspath(cache_dir) if cache_dir is not None else None,
    )
    return Path(out)


_NE_UPSTREAM_BASE = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson"
)
_NE_LAYER_FILES: dict[str, str] = {
    "countries": "ne_{res}_admin_0_countries.geojson",
    "coastlines": "ne_{res}_coastline.geojson",
    "land": "ne_{res}_land.geojson",
    "borders": "ne_{res}_admin_0_boundary_lines_land.geojson",
    "rivers": "ne_{res}_rivers_lake_centerlines.geojson",
    "lakes": "ne_{res}_lakes.geojson",
}


def load_natural_earth(
    layer: str = "countries",
    resolution: str = "110m",
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    download: bool = False,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Load a Natural Earth layer at ``110m``, ``50m``, or ``10m`` with offline-safe fallback.

    Checks the local cache directory for ``50m`` / ``10m`` GeoJSON or TopoJSON files.
    When ``download=True`` and ``PLOTATO_OFFLINE`` is unset, attempts an on-demand
    download into the cache directory. If unavailable or offline, cleanly falls back
    to Plotato's bundled ``110m`` dataset without raising.

    Parameters
    ----------
    layer : {'countries', 'coastlines', 'land', 'borders', 'rivers', 'lakes'}, default 'countries'
        Natural Earth vector layer to load (also accepts aliases such as ``"coast"``).
    resolution : {'110m', '50m', '10m'}, default '110m'
        Map scale resolution (also accepts ``"low"``/``"medium"``/``"high"``).
    cache_dir : str or os.PathLike, optional
        Custom cache directory overriding :func:`natural_earth_cache_dir`.
    download : bool, default False
        When ``True`` and online, download missing ``50m``/``10m`` layers into cache.
    timeout : float, default 15.0
        Network timeout in seconds when ``download=True``.

    Returns
    -------
    dict of str to Any
        Metadata dictionary describing the resolved Natural Earth layer, feature count,
        resolution, and whether the bundled ``110m`` fallback was used.
    """
    from . import _plotato

    res_norm = str(resolution).strip().lower()
    if res_norm in ("110", "low", "coarse", "bundled"):
        res_norm = "110m"
    elif res_norm in ("50", "medium", "med"):
        res_norm = "50m"
    elif res_norm in ("10", "high", "fine"):
        res_norm = "10m"

    lyr_norm = str(layer).strip().lower()
    if lyr_norm in ("country", "admin_0_countries"):
        lyr_norm = "countries"
    elif lyr_norm in ("coast", "coastline"):
        lyr_norm = "coastlines"
    elif lyr_norm in ("boundary", "admin_0_boundary_lines_land"):
        lyr_norm = "borders"
    elif lyr_norm == "rivers_lake_centerlines":
        lyr_norm = "rivers"

    cdir = os.fspath(cache_dir) if cache_dir is not None else None
    offline_env = os.environ.get("PLOTATO_OFFLINE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    def _query_rust() -> dict[str, Any]:
        if lyr_norm == "countries":
            return dict(
                _plotato.load_natural_earth_countries_info(res_norm, cache_dir=cdir)
            )
        return dict(
            _plotato.load_natural_earth_lines_info(
                res_norm, layer=lyr_norm, cache_dir=cdir
            )
        )

    info = _query_rust()
    if (
        info.get("used_fallback")
        and download
        and not offline_env
        and res_norm in ("50m", "10m")
        and lyr_norm in _NE_LAYER_FILES
    ):
        url = f"{_NE_UPSTREAM_BASE}/{_NE_LAYER_FILES[lyr_norm].format(res=res_norm)}"
        try:
            import urllib.request

            with urllib.request.urlopen(url, timeout=float(timeout)) as resp:
                payload = resp.read().decode("utf-8")
            store_natural_earth_cache(res_norm, lyr_norm, payload, cache_dir=cache_dir)
            info = _query_rust()
        except Exception:
            # Offline-safe: keep bundled 110m fallback intact
            pass
    return info


# ─────────────────────────────────────────────────────────────────────────────
# Unified Vector Source Normalization
# ─────────────────────────────────────────────────────────────────────────────


def _normalize_geojson_obj(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, Mapping):
        raise TypeError(f"Expected GeoJSON mapping, got {type(obj).__name__}")
    gtype = obj.get("type")
    if gtype == "Topology":
        return load_topojson(obj)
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


def load_geo_vector(
    source: Any,
    *,
    allow_projected: bool = False,
    crs: Any = None,
    layer: str | None = None,
) -> dict[str, Any]:
    """Normalize any supported geospatial vector source into a WGS84 GeoJSON ``FeatureCollection``.

    Accepts paths to ``.geojson`` / ``.json``, ``.topojson``, ``.shp`` (ESRI Shapefile),
    ``.gpkg`` (OGC GeoPackage), or ``.parquet`` / ``.geoparquet`` (GeoParquet), raw
    GeoJSON/TopoJSON strings or dicts, ``__geo_interface__`` objects (``GeoDataFrame``,
    ``shapely``), or iterables of features. Automatically reprojects supported projected
    CRSs to WGS84 in pure Rust, falling back to ``pyproj`` for exotic CRSs.

    Parameters
    ----------
    source : str, os.PathLike, Mapping, __geo_interface__, or Iterable
        Vector geospatial file path, raw GeoJSON/TopoJSON text or dict, GeoDataFrame,
        Shapely geometry, or iterable of vector features.
    allow_projected : bool, default False
        When ``True``, preserve native projected coordinates instead of transforming to WGS84.
    crs : str, Mapping, or CRS-like, optional
        Explicit source CRS overriding file or object CRS metadata.
    layer : str, optional
        Layer name selected when reading multi-layer OGC GeoPackage (``.gpkg``) files.

    Returns
    -------
    dict of str to Any
        Normalized GeoJSON ``FeatureCollection`` dictionary with WGS84 vertices.
    """
    fc: dict[str, Any]
    detected_crs: Any = crs

    if isinstance(source, (str, os.PathLike)):
        s = os.fspath(source)
        if isinstance(s, str) and s.lstrip().startswith("{"):
            fc = _normalize_geojson_obj(json.loads(s))
        else:
            p = Path(s)
            suffix = p.suffix.lower()
            if suffix == ".shp":
                return read_shapefile(
                    p, allow_projected=allow_projected, crs=detected_crs
                )
            if suffix == ".gpkg":
                return read_geopackage(
                    p, layer=layer, allow_projected=allow_projected, crs=detected_crs
                )
            if suffix in (".parquet", ".geoparquet"):
                return read_geoparquet(
                    p, allow_projected=allow_projected, crs=detected_crs
                )
            if suffix == ".topojson":
                return load_topojson(
                    p, allow_projected=allow_projected, crs=detected_crs
                )
            if suffix in (".geojson", ".json") or p.exists():
                raw_obj = json.loads(p.read_text(encoding="utf-8"))
                fc = _normalize_geojson_obj(raw_obj)
            else:
                raise FileNotFoundError(f"Vector file not found: {p}")
    elif hasattr(source, "__geo_interface__"):
        src_crs = getattr(source, "crs", None)
        if detected_crs is None:
            detected_crs = src_crs
        gi = source.__geo_interface__
        fc = _normalize_geojson_obj(gi)
    elif isinstance(source, Mapping):
        fc = _normalize_geojson_obj(source)
    elif isinstance(source, Iterable):
        features: list[dict[str, Any]] = []
        for item in source:
            sub_fc = load_geo_vector(
                item, allow_projected=allow_projected, crs=detected_crs, layer=layer
            )
            features.extend(sub_fc["features"])
        return {"type": "FeatureCollection", "features": features}
    else:
        raise TypeError(
            f"Unsupported geo_vector source of type {type(source).__name__}; expected a path "
            "(.geojson/.topojson/.shp/.gpkg/.parquet), GeoJSON dict/string, or __geo_interface__ object."
        )

    if (
        detected_crs is not None
        and not allow_projected
        and not _is_geographic_crs(detected_crs)
    ):
        fc = reproject_geojson_to_wgs84(fc, detected_crs, context="Vector source")
    return fc


# ─────────────────────────────────────────────────────────────────────────────
# Cyclic Longitude Seam Stitching & Antimeridian/Pole Splitting Helpers
# ─────────────────────────────────────────────────────────────────────────────


def normalize_lon_180(lon: Any) -> Any:
    """Wrap longitude(s) in degrees from ``[0, 360]`` or arbitrary ranges into ``[-180, 180]``.

    Parameters
    ----------
    lon : float, int, or array-like of float
        Scalar longitude or N-D NumPy array-like of longitudes in degrees.

    Returns
    -------
    float or numpy.ndarray
        Wrapped longitude(s) in ``[-180.0, 180.0]`` (scalar ``float`` for scalar input,
        otherwise float64 ``ndarray`` matching the input shape).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lons_360 = np.array([0.0, 90.0, 180.0, 210.0, 350.0])
    >>> wrapped = plt.normalize_lon_180(lons_360)
    >>> assert np.all((wrapped >= -180.0) & (wrapped <= 180.0))
    >>> assert np.isclose(wrapped[-1], -10.0)
    """
    from ._plotato import normalize_lon_180 as _rs_norm_lon_180

    if isinstance(lon, (int, float, np.number)) and not isinstance(lon, bool):
        return float(_rs_norm_lon_180(float(lon)))
    arr = np.asarray(lon, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    flat_in = arr.ravel()
    flat_out = out.ravel()
    for i in range(flat_in.size):
        flat_out[i] = _rs_norm_lon_180(float(flat_in[i]))
    return out


def _detect_xarray_lon_dim(obj: Any, dim: str | None) -> str:
    dims = tuple(getattr(obj, "dims", ()))
    coords = getattr(obj, "coords", {})
    if dim is not None:
        if dim not in dims and dim not in coords:
            raise ValueError(f"Dimension {dim!r} not found in object dims {dims!r}")
        return dim
    for d in dims:
        c = coords.get(d)
        if _detect_axis_role(str(d), c) == "lon":
            return str(d)
    for name, c in coords.items():
        if _detect_axis_role(str(name), c) == "lon" and name in dims:
            return str(name)
    if dims:
        return str(dims[-1])
    raise ValueError("Cannot infer longitude dimension on 0-D xarray object")


def _add_cyclic_xarray_dataarray(
    da: Any,
    *,
    dim: str | None = None,
    period: float = 360.0,
) -> Any:
    lon_dim = _detect_xarray_lon_dim(da, dim)
    dims = tuple(da.dims)
    axis = dims.index(lon_dim)
    coords = getattr(da, "coords", {})
    lon_coord = coords.get(lon_dim)
    if lon_coord is not None:
        lon_vals = np.asarray(getattr(lon_coord, "values", lon_coord), dtype=np.float64)
    else:
        lon_vals = None

    vals = np.asarray(da.values)
    if lon_vals is not None and lon_vals.ndim == 1 and lon_vals.size >= 2:
        if abs(float(lon_vals[-1]) - float(lon_vals[0])) >= period - 1e-6:
            return da
        new_vals, new_lon = add_cyclic(vals, lon_vals, axis=axis, period=period)
    else:
        new_vals = add_cyclic(vals, axis=axis, period=period)
        new_lon = None

    try:
        import xarray as xr

        new_coords: dict[str, Any] = {}
        for k, v in da.coords.items():
            if k == lon_dim and new_lon is not None:
                c_attrs = dict(getattr(v, "attrs", {}) or {})
                new_coords[k] = (lon_dim, new_lon, c_attrs)
            elif lon_dim not in getattr(v, "dims", ()):
                new_coords[k] = v
        return xr.DataArray(
            new_vals,
            dims=dims,
            coords=new_coords,
            name=getattr(da, "name", None),
            attrs=dict(getattr(da, "attrs", {}) or {}),
        )
    except ImportError:
        # Duck-typed fallback when xarray is not installed
        from .xarray_accessor import _SimpleDataArray

        new_coords_dict = dict(coords)
        if new_lon is not None:
            new_coords_dict[lon_dim] = new_lon
        return _SimpleDataArray(
            new_vals,
            dims=dims,
            coords=new_coords_dict,
            attrs=dict(getattr(da, "attrs", {}) or {}),
            name=getattr(da, "name", None),
        )


def add_cyclic(
    data: Any,
    coord: Any = None,
    *,
    axis: int = -1,
    period: float = 360.0,
    dim: str | None = None,
) -> Any:
    """Append a cyclic longitude wrap point/column to close the ``0/360`` or ``+/-180`` seam.

    Idempotent when the longitude coordinate already spans ``>= period`` (within ``1e-6``).
    Uses Plotato's pure-Rust ``add_cyclic_2d`` kernel for standard 2D grids with ``period=360.0``.

    Parameters
    ----------
    data : numpy.ndarray, array-like, xarray.DataArray, or xarray.Dataset
        1D, 2D, or N-D gridded array (or xarray object) to wrap cyclically along longitude.
    coord : array-like of float, optional
        1D coordinate vector matching ``data.shape[axis]`` (omit for xarray inputs).
    axis : int, default -1
        Array axis along which to append the wrapped column for NumPy inputs.
    period : float, default 360.0
        Cyclic coordinate period in coordinate units (360.0 degrees for longitude).
    dim : str, optional
        Explicit longitude dimension name for ``xarray.DataArray`` / ``xarray.Dataset``
        inputs (auto-detected via CF metadata when omitted).

    Returns
    -------
    ndarray, tuple[ndarray, ndarray], DataArray, or Dataset
        Wrapped data array (or ``(data_cyc, coord_cyc)`` tuple when ``coord`` is given,
        or wrapped xarray object preserving ``dims``, ``coords``, and ``attrs``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(0.0, 350.0, 36)
    >>> lat = np.linspace(-80.0, 80.0, 17)
    >>> grid = np.cos(np.deg2rad(lat))[:, None] * np.sin(np.deg2rad(lon))[None, :]
    >>> grid_c, lon_c = plt.add_cyclic(grid, lon)
    >>> assert grid_c.shape == (17, 37) and np.isclose(lon_c[-1], 360.0)
    """
    period_f = float(period)
    if not math.isfinite(period_f) or period_f <= 0.0:
        raise ValueError(f"period must be finite and > 0, got {period!r}")

    # xarray Dataset support
    if hasattr(data, "data_vars") and hasattr(data, "coords"):
        if coord is not None:
            raise ValueError(
                "Do not pass `coord` when calling add_cyclic() on an xarray Dataset"
            )
        lon_dim = _detect_xarray_lon_dim(data, dim)
        new_vars: dict[str, Any] = {}
        for vname, da in data.data_vars.items():
            if lon_dim in getattr(da, "dims", ()):
                new_vars[vname] = _add_cyclic_xarray_dataarray(
                    da, dim=lon_dim, period=period_f
                )
            else:
                new_vars[vname] = da
        import xarray as xr

        ds_out = xr.Dataset(new_vars, attrs=dict(getattr(data, "attrs", {}) or {}))
        return ds_out

    # xarray DataArray support
    if _is_xarray_dataarray(data) and coord is None:
        return _add_cyclic_xarray_dataarray(data, dim=dim, period=period_f)

    arr = np.asarray(data)
    if arr.ndim == 0:
        raise ValueError("add_cyclic() requires an array with at least 1 dimension")
    eff_axis = axis + arr.ndim if axis < 0 else axis
    if eff_axis < 0 or eff_axis >= arr.ndim:
        raise ValueError(
            f"axis {axis} is out of bounds for array of dimension {arr.ndim}"
        )

    if coord is not None:
        c_arr = np.asarray(coord, dtype=np.float64).ravel()
        if c_arr.size != arr.shape[eff_axis]:
            raise ValueError(
                f"coord length ({c_arr.size}) != data.shape[{eff_axis}] ({arr.shape[eff_axis]})"
            )
        if c_arr.size < 2:
            return arr.copy(), c_arr.copy()
        if not np.all(np.isfinite(c_arr[[0, -1]])):
            raise ValueError("coord endpoints must be finite")
        span = abs(float(c_arr[-1]) - float(c_arr[0]))
        if span >= period_f - 1e-6:
            return arr.copy(), c_arr.copy()

        # Fast pure-Rust path for standard 2D (lat, lon) float64 grids with 360-deg period
        if (
            arr.ndim == 2
            and eff_axis == 1
            and abs(period_f - 360.0) <= 1e-9
            and arr.dtype.kind in "iuf"
        ):
            from ._plotato import add_cyclic_2d_rs

            return add_cyclic_2d_rs(
                np.ascontiguousarray(arr, dtype=np.float64),
                np.ascontiguousarray(c_arr, dtype=np.float64),
            )

        direction = 1.0 if float(c_arr[-1]) >= float(c_arr[0]) else -1.0
        wrap_coord = np.array(
            [float(c_arr[0]) + direction * period_f], dtype=np.float64
        )
        c_out = np.concatenate([c_arr, wrap_coord])
        first_slice = np.take(arr, [0], axis=eff_axis)
        arr_out = np.concatenate([arr, first_slice], axis=eff_axis)
        return arr_out, c_out

    if arr.shape[eff_axis] < 2:
        return arr.copy()
    first_slice = np.take(arr, [0], axis=eff_axis)
    return np.concatenate([arr, first_slice], axis=eff_axis)


def split_antimeridian_polygon(
    ring: Sequence[Sequence[float]],
    *,
    center_lon: float = 0.0,
    geodesic: bool = False,
) -> list[list[tuple[float, float]]]:
    """Split a geographic ``(lon, lat)`` polygon ring at ``center_lon +/- 180`` and close polar caps.

    Powered by Plotato's pure-Rust Sutherland-Hodgman and spherical great-circle splitter.
    Handles ``[0, 360]`` coordinates, dateline-crossing polygons, and North/South polar caps.

    Parameters
    ----------
    ring : sequence of (float, float)
        Ordered ``(lon_deg, lat_deg)`` vertices defining a geographic polygon ring.
    center_lon : float, default 0.0
        Central meridian of the map projection in degrees (antimeridian seam lies at
        ``center_lon +/- 180``).
    geodesic : bool, default False
        Use spherical great-circle interpolation along edges crossing the antimeridian.

    Returns
    -------
    list of list of (float, float)
        One or more closed ``(lon_deg, lat_deg)`` polygon rings split cleanly at the seam.

    Examples
    --------
    >>> import plotato as plt
    >>> pacific_box = [(170.0, -10.0), (-170.0, -10.0), (-170.0, 10.0), (170.0, 10.0), (170.0, -10.0)]
    >>> parts = plt.split_antimeridian_polygon(pacific_box, center_lon=0.0)
    >>> assert len(parts) >= 2
    """
    from ._plotato import split_antimeridian_polygon_rs

    pts = [(float(p[0]), float(p[1])) for p in ring]
    return split_antimeridian_polygon_rs(
        pts, center_lon=float(center_lon), geodesic=bool(geodesic)
    )


def split_antimeridian_polyline(
    pts: Sequence[Sequence[float]],
    *,
    center_lon: float = 0.0,
    geodesic: bool = False,
) -> list[list[tuple[float, float]]]:
    """Split a geographic ``(lon, lat)`` polyline at ``center_lon +/- 180`` without wrap streaks.

    Powered by Plotato's pure-Rust antimeridian and spherical great-circle polyline splitter.

    Parameters
    ----------
    pts : sequence of (float, float)
        Ordered ``(lon_deg, lat_deg)`` vertices along a geographic track or contour line.
    center_lon : float, default 0.0
        Central meridian of the map projection in degrees.
    geodesic : bool, default False
        Interpolate seam crossings along spherical great-circle arcs when ``True``.

    Returns
    -------
    list of list of (float, float)
        List of continuous polyline segments broken cleanly at ``center_lon +/- 180``.

    Examples
    --------
    >>> import plotato as plt
    >>> flight = [(140.0, 35.0), (175.0, 42.0), (-165.0, 45.0), (-122.0, 37.5)]
    >>> segments = plt.split_antimeridian_polyline(flight, center_lon=0.0, geodesic=True)
    >>> assert len(segments) == 2
    """
    from ._plotato import split_antimeridian_polyline_rs

    pairs = [(float(p[0]), float(p[1])) for p in pts]
    return split_antimeridian_polyline_rs(
        pairs, center_lon=float(center_lon), geodesic=bool(geodesic)
    )
