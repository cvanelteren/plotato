"""Coordinate role detection and CF/EPSG CRS parsing helpers."""

from __future__ import annotations

import logging

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

_LOGGER = logging.getLogger("plotato")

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


def _is_xarray_dataarray(obj: object) -> bool:
    return (
        hasattr(obj, "dims")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and hasattr(obj, "attrs")
        and not hasattr(obj, "data_vars")
    )


def _coord_1d_values(coord: object) -> np.ndarray | None:
    try:
        arr = np.asarray(getattr(coord, "values", coord))
    except (AttributeError, TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size < 2 or arr.dtype.kind not in "iuf":
        return None
    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        return None
    return out


def _detect_axis_role(name: str, coord: object) -> str | None:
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


def _cf_ellipsoid_status(attrs: Mapping[str, object]) -> str:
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


def _extract_cf_crs_from_attrs(attrs: Mapping[str, object]) -> Any:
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


def _detect_cf_crs(da: object) -> Any:
    # 1. rioxarray accessor when available
    rio = getattr(da, "rio", None)
    if rio is not None:
        try:
            rio_crs = rio.crs
            if rio_crs is not None:
                return rio_crs
        except (
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as _exc:
            _LOGGER.debug(
                "_geo_io_crs._detect_cf_crs: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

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
            except (AttributeError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_geo_io_crs._detect_cf_crs: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )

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
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_geo_io_crs._is_geographic_crs: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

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


def _format_crs_label(crs: object) -> str:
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
                except (TypeError, ValueError) as _exc:
                    _LOGGER.debug(
                        "_geo_io_crs._crs_to_parseable_str: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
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
            except (AttributeError, RuntimeError, TypeError, ValueError):
                return None
    if hasattr(crs, "to_epsg"):
        try:
            epsg = crs.to_epsg()
            if epsg is not None:
                return f"EPSG:{int(epsg)}"
        except (AttributeError, RuntimeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_geo_io_crs._crs_to_parseable_str: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    if hasattr(crs, "to_wkt"):
        try:
            wkt = crs.to_wkt()
            if wkt:
                return str(wkt)
        except (AttributeError, RuntimeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_geo_io_crs._crs_to_parseable_str: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    s = str(crs).strip()
    return s if s else None


def parse_builtin_crs(crs: object) -> str | None:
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
