"""CF unit formatting, cftime conversion, and coordinate/CRS detection helpers."""

from __future__ import annotations

import logging

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any
from ._typing import ArrayLike, DataContainer, TransformLike

import numpy as np

from . import geo_io as _geo_io

_LOGGER = logging.getLogger("plotato")

_LON_NAMES = frozenset({"lon", "longitude", "lons", "nav_lon", "xlon", "rlon", "long"})


_LAT_NAMES = frozenset({"lat", "latitude", "lats", "nav_lat", "ylat", "rlat"})


_TIME_NAMES = frozenset({"time", "t", "date", "dates", "valid_time", "forecast_time"})


_VERTICAL_NAMES = frozenset(
    {"plev", "lev", "level", "pressure", "pres", "depth", "z", "altitude", "height"}
)


_DIVERGING_KEYWORDS = (
    "anomaly",
    "anom",
    "diff",
    "difference",
    "bias",
    "trend",
    "residual",
    "delta",
    "departure",
    "change",
    "error",
)


_ABSOLUTE_POSITIVE_UNITS = frozenset({"k", "kelvin", "kelvins"})


_DIMENSIONLESS_UNITS = frozenset({"", "1", "none", "dimensionless", "unitless"})


_CFTIME_CALENDARS = frozenset(
    {
        "noleap",
        "365_day",
        "360_day",
        "all_leap",
        "366_day",
        "standard",
        "gregorian",
        "proleptic_gregorian",
        "julian",
    }
)


_UNICODE_DOTS_RE = re.compile(r"[\u00b7\u2022\u25cf\u2219\u2027\u22c5]")


_EPSG_ANY_RE = re.compile(r"\bepsg\s*:\s*(\d+)\b", re.IGNORECASE)


_WKT_EPSG_RE = re.compile(
    r'(?:AUTHORITY|ID)\s*\[\s*"EPSG"\s*,\s*"?(\d+)"?\s*\]', re.IGNORECASE
)


_CF_GRID_MAPPING_TO_PLOTATO: dict[str, str] = {
    "latitude_longitude": "plate_carree",
    "mercator": "merc",
    "lambert_conformal_conic": "lcc",
    "albers_conical_equal_area": "albers",
    "lambert_azimuthal_equal_area": "laea",
    "orthographic": "ortho",
    "geostationary": "geos",
    "transverse_mercator": "tmerc",
    "stereographic": "stere",
    "azimuthal_equidistant": "aeqd",
    "rotated_latitude_longitude": "rotated_pole",
    "mollweide": "moll",
    "robinson": "robin",
    "equal_earth": "eqearth",
    "miller_cylindrical": "miller",
    "eckert_iv": "eck4",
}


def _clean_cf_units(units: object) -> str | None:
    """Sanitize a CF `units` string (replacing Unicode dots with ASCII spaces)."""
    if units is None:
        return None
    text = str(units).strip()
    if not text:
        return None
    text = _UNICODE_DOTS_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower() in _DIMENSIONLESS_UNITS:
        return None
    return text


def _humanize_cf_name(
    raw_name: object, *, from_standard_name: bool = False
) -> str | None:
    if raw_name is None:
        return None
    text = str(raw_name).strip()
    if not text:
        return None
    text = _UNICODE_DOTS_RE.sub(" ", text)
    if from_standard_name:
        text = text.replace("_", " ")
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            text = text[0].upper() + text[1:]
    else:
        text = re.sub(r"\s+", " ", text).strip()
    return text or None


def format_cf_label(obj: object, *, fallback: str | None = None) -> str | None:
    """Format a publication-ready CF label `'Long name (units)'` with zero Unicode dots.

    Parameters
    ----------
    obj : DataArray, Coordinate, or Mapping
        Labeled array or coordinate carrying optional `attrs` (`long_name`,
        `standard_name`, `units`) and `name`.
    fallback : str, optional
        Fallback name when neither `long_name`, `standard_name`, nor `obj.name` is set.

    Returns
    -------
    str or None
        Formatted label such as ``'Surface temperature (K)'``, or ``None`` if unavailable.

    Examples
    --------
    >>> import plotato as plt
    >>> meta = {"long_name": "Sea surface temperature", "units": "K"}
    >>> lbl = plt.format_cf_label(meta)
    >>> assert lbl == "Sea surface temperature (K)"
    """
    attrs = getattr(obj, "attrs", None)
    if not isinstance(attrs, Mapping):
        attrs = obj if isinstance(obj, Mapping) else {}

    long_name = _humanize_cf_name(attrs.get("long_name"), from_standard_name=False)
    std_name = _humanize_cf_name(attrs.get("standard_name"), from_standard_name=True)
    obj_name = _humanize_cf_name(
        getattr(obj, "name", None) if not isinstance(obj, Mapping) else None,
        from_standard_name=False,
    )
    fb_name = _humanize_cf_name(fallback, from_standard_name=False)

    label_name = long_name or std_name or obj_name or fb_name
    units = _clean_cf_units(attrs.get("units"))

    if label_name and units:
        return f"{label_name} ({units})"
    if label_name:
        return label_name
    if units:
        return f"({units})"
    return None


def _is_cftime_scalar(obj: object) -> bool:
    """Return True if `obj` is a `cftime.datetime` or duck-typed CF calendar object."""
    if obj is None or isinstance(
        obj, (int, float, str, bytes, np.number, np.datetime64)
    ):
        return False
    mod = type(obj).__module__ or ""
    if "cftime" in mod:
        return True
    has_ymd = hasattr(obj, "year") and hasattr(obj, "month") and hasattr(obj, "day")
    return bool(
        has_ymd
        and (
            hasattr(obj, "calendar")
            or (
                type(obj).__name__.lower().startswith("datetime")
                and "datetime" not in mod
            )
        )
    )


def _is_leap_year(year: int, calendar: str) -> bool:
    cal = calendar.lower()
    if cal in ("noleap", "365_day"):
        return False
    if cal in ("all_leap", "366_day"):
        return True
    if cal == "360_day":
        return False
    if cal == "julian":
        return year % 4 == 0
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def _month_lengths(year: int, calendar: str) -> tuple[int, ...]:
    cal = calendar.lower()
    if cal == "360_day":
        return (30,) * 12
    feb = 29 if _is_leap_year(year, cal) else 28
    return (31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _cftime_to_fractional_year(val: Any, calendar: str) -> float:
    year = int(val.year)
    month = max(1, min(12, int(val.month)))
    day = max(1, int(val.day))
    hour = int(getattr(val, "hour", 0))
    minute = int(getattr(val, "minute", 0))
    second = int(getattr(val, "second", 0))
    lengths = _month_lengths(year, calendar)
    total_days = float(sum(lengths))
    doy = sum(lengths[: month - 1]) + (day - 1)
    frac_day = (hour * 3600.0 + minute * 60.0 + second) / 86400.0
    return float(year) + (float(doy) + frac_day) / total_days


def _format_cftime_label(val: Any, *, show_day: bool = True) -> str:
    year = int(val.year)
    month = int(val.month)
    day = int(val.day)
    if show_day:
        return f"{year:04d}-{month:02d}-{day:02d}"
    return f"{year:04d}-{month:02d}"


def _detect_coord_role(name: str, coord: object) -> str | None:
    attrs = getattr(coord, "attrs", None)
    if not isinstance(attrs, Mapping):
        attrs = {}
    std = str(attrs.get("standard_name", "")).strip().lower()
    axis = str(attrs.get("axis", "")).strip().upper()
    units = str(attrs.get("units", "")).strip().lower()
    lname = str(name).strip().lower()

    if std == "longitude" or axis == "X":
        return "lon"
    if std == "latitude" or axis == "Y":
        return "lat"
    if std == "time" or axis == "T":
        return "time"
    if axis == "Z" or std in (
        "air_pressure",
        "depth",
        "altitude",
        "height",
        "geopotential_height",
    ):
        return "vertical"

    if (
        "degrees_east" in units
        or "degree_east" in units
        or units in ("degrees_e", "degree_e", "dege")
    ):
        return "lon"
    if (
        "degrees_north" in units
        or "degree_north" in units
        or units in ("degrees_n", "degree_n", "degn")
    ):
        return "lat"
    if " since " in units:
        return "time"

    if lname in _LON_NAMES:
        return "lon"
    if lname in _LAT_NAMES:
        return "lat"
    if lname in _TIME_NAMES:
        return "time"
    if lname in _VERTICAL_NAMES:
        return "vertical"
    return None


def _extract_epsg_from_crs(
    crs: TransformLike, gm_attrs: Mapping[str, object] | None = None
) -> int | None:
    if crs is None and not gm_attrs:
        return None
    to_epsg = getattr(crs, "to_epsg", None)
    if callable(to_epsg):
        try:
            code = to_epsg()
        except (TypeError, ValueError, RuntimeError):
            code = None
        if isinstance(code, (int, str, np.integer)):
            return int(code)
    if isinstance(crs, (int, np.integer)):
        return int(crs)
    if isinstance(crs, str):
        m = _EPSG_ANY_RE.search(crs)
        if m:
            return int(m.group(1))
        m_wkt = _WKT_EPSG_RE.findall(crs)
        if m_wkt:
            return int(m_wkt[-1])
    if isinstance(crs, Mapping):
        for k in ("epsg", "epsg_code"):
            if crs.get(k) is not None:
                try:
                    return int(str(crs[k]).replace("EPSG:", "").replace("epsg:", ""))
                except (TypeError, ValueError) as _exc:
                    _LOGGER.debug(
                        "_xarray_cf_units._extract_epsg_from_crs: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
    if gm_attrs:
        for k in ("epsg", "epsg_code"):
            if gm_attrs.get(k) is not None:
                try:
                    return int(
                        str(gm_attrs[k]).replace("EPSG:", "").replace("epsg:", "")
                    )
                except (TypeError, ValueError) as _exc:
                    _LOGGER.debug(
                        "_xarray_cf_units._extract_epsg_from_crs: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
        gm_name = str(gm_attrs.get("grid_mapping_name", "")).strip().lower()
        if gm_name == "polar_stereographic":
            lat0 = _geo_io._finite_float_attr(gm_attrs, "latitude_of_projection_origin")
            lon0 = _geo_io._finite_float_attr(
                gm_attrs,
                "straight_vertical_longitude_from_pole",
                _geo_io._finite_float_attr(gm_attrs, "longitude_of_projection_origin"),
            )
            lat_ts = _geo_io._finite_float_attr(gm_attrs, "standard_parallel")
            if (
                lat0 is not None
                and lon0 is not None
                and lat_ts is not None
                and abs(lat0 - 90.0) < 1e-3
                and abs(lon0 + 45.0) < 1e-3
                and abs(lat_ts - 70.0) < 1e-3
            ):
                return 3413
            if (
                lat0 is not None
                and lon0 is not None
                and lat_ts is not None
                and abs(lat0 + 90.0) < 1e-3
                and abs(lon0) < 1e-3
                and abs(lat_ts + 71.0) < 1e-3
            ):
                return 3031
    return None


def _extract_grid_mapping(
    da: ArrayLike, dataset: ArrayLike | DataContainer | None = None
) -> tuple[str | None, Any, int | None, str | None, dict[str, Any]]:
    """Extract CF `grid_mapping` name, CRS, EPSG, Plotato projection hint, and proj_kw."""
    attrs = getattr(da, "attrs", None)
    if not isinstance(attrs, Mapping):
        attrs = {}
    encoding = getattr(da, "encoding", None)
    if not isinstance(encoding, Mapping):
        encoding = {}
    coords = getattr(da, "coords", None)
    if not isinstance(coords, Mapping):
        coords = {}

    gm_ref = attrs.get("grid_mapping") or encoding.get("grid_mapping")
    gm_key: str | None = None
    if isinstance(gm_ref, str) and gm_ref.strip():
        gm_key = gm_ref.strip().split()[0]

    gm_attrs = {}
    # 1. Look up grid_mapping variable in da.coords or optional dataset
    if gm_key is not None:
        gm_var = None
        if gm_key in coords:
            gm_var = coords[gm_key]
        elif dataset is not None:
            for container_name in ("coords", "data_vars", "variables"):
                container = getattr(dataset, container_name, None)
                if isinstance(container, Mapping) and gm_key in container:
                    gm_var = container[gm_key]
                    break
            if gm_var is None and isinstance(dataset, Mapping) and gm_key in dataset:
                gm_var = dataset[gm_key]
        if gm_var is not None:
            raw_gm = getattr(gm_var, "attrs", None)
            if isinstance(raw_gm, Mapping):
                gm_attrs = dict(raw_gm)
            elif isinstance(gm_var, Mapping):
                gm_attrs = dict(gm_var)

    # 2. Check standard coordinate variables if gm_attrs is still empty
    if not gm_attrs:
        for cname in ("spatial_ref", "crs", "projection", "grid_mapping"):
            if cname in coords:
                raw_c = getattr(coords[cname], "attrs", None)
                if isinstance(raw_c, Mapping) and raw_c:
                    gm_attrs = dict(raw_c)
                    gm_key = gm_key or cname
                    break

    # 3. Direct attrs on da (e.g. grid_mapping_name or crs)
    if not gm_attrs and "grid_mapping_name" in attrs:
        gm_attrs = dict(attrs)

    crs = _geo_io._extract_cf_crs_from_attrs(gm_attrs) if gm_attrs else None
    if crs is None:
        crs = _geo_io._detect_cf_crs(da)

    gm_name = str(gm_attrs.get("grid_mapping_name", "")).strip().lower() or None
    epsg = _extract_epsg_from_crs(crs, gm_attrs)

    proj_hint: str | None = None
    proj_kw = {}
    if gm_name:
        if gm_name == "polar_stereographic":
            lat0 = _geo_io._finite_float_attr(
                gm_attrs, "latitude_of_projection_origin", 90.0
            )
            proj_hint = "npstere" if (lat0 is None or lat0 >= 0.0) else "spstere"
            lon0 = _geo_io._finite_float_attr(
                gm_attrs,
                "straight_vertical_longitude_from_pole",
                _geo_io._finite_float_attr(gm_attrs, "longitude_of_projection_origin"),
            )
            if lon0 is not None and math.isfinite(lon0):
                proj_kw["lon_0"] = float(lon0)
        else:
            proj_hint = _CF_GRID_MAPPING_TO_PLOTATO.get(gm_name)
            lon0 = _geo_io._finite_float_attr(
                gm_attrs,
                "longitude_of_central_meridian",
                _geo_io._finite_float_attr(gm_attrs, "longitude_of_projection_origin"),
            )
            lat0 = _geo_io._finite_float_attr(gm_attrs, "latitude_of_projection_origin")
            if lon0 is not None and math.isfinite(lon0):
                proj_kw["lon_0"] = float(lon0)
            if lat0 is not None and math.isfinite(lat0):
                proj_kw["lat_0"] = float(lat0)
            sp = gm_attrs.get("standard_parallel")
            if sp is not None:
                if isinstance(sp, Sequence) and not isinstance(sp, (str, bytes)):
                    sp_vals = [float(v) for v in sp if math.isfinite(float(v))]
                    if len(sp_vals) >= 2:
                        proj_kw["standard_parallels"] = (sp_vals[0], sp_vals[1])
                    elif len(sp_vals) == 1:
                        proj_kw["std_parallel"] = sp_vals[0]
                else:
                    try:
                        sp_f = float(sp)
                        if math.isfinite(sp_f):
                            proj_kw["std_parallel"] = sp_f
                    except (TypeError, ValueError) as _exc:
                        _LOGGER.debug(
                            "_xarray_cf_units._extract_grid_mapping: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
            if gm_name == "rotated_latitude_longitude":
                plon = _geo_io._finite_float_attr(gm_attrs, "grid_north_pole_longitude")
                plat = _geo_io._finite_float_attr(gm_attrs, "grid_north_pole_latitude")
                if plon is not None and math.isfinite(plon):
                    proj_kw["pole_lon"] = float(plon)
                if plat is not None and math.isfinite(plat):
                    proj_kw["pole_lat"] = float(plat)
    elif epsg is not None:
        if epsg == 4326:
            proj_hint = "plate_carree"
        elif epsg == 3857:
            proj_hint = "merc"
        elif epsg == 3413:
            proj_hint = "npstere"
            proj_kw["lon_0"] = -45.0
        elif epsg == 3031:
            proj_hint = "spstere"
            proj_kw["lon_0"] = 0.0
        elif 32601 <= epsg <= 32660 or 32701 <= epsg <= 32760:
            proj_hint = "tmerc"

    return (gm_name or gm_key), crs, epsg, proj_hint, proj_kw


def _analyze_cyclic_lon(
    lon_arr: np.ndarray | None,
) -> tuple[str | None, bool, bool]:
    """Return `(lon_convention, is_cyclic_lon, needs_cyclic_wrap)` for a 1D longitude vector."""
    if lon_arr is None or lon_arr.ndim != 1 or lon_arr.size < 4:
        return None, False, False
    finite = lon_arr[np.isfinite(lon_arr)]
    if finite.size != lon_arr.size:
        return None, False, False
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    span = hi - lo
    diffs = np.abs(np.diff(finite))
    med_step = float(np.median(diffs)) if diffs.size > 0 else 0.0

    # Classify convention
    if lo >= -1e-6 and hi > 180.0 + 1e-6 and hi <= 360.0 + 1e-6:
        conv: str | None = "0_360"
    elif lo >= -180.0 - 1e-6 and hi <= 180.0 + 1e-6 and lo < -1e-6:
        conv = "-180_180"
    else:
        conv = "regional"

    if span <= 300.0 or span > 360.0 + 1e-3:
        return ("regional" if span < 300.0 else conv), False, False

    gap = 360.0 - span
    # Already wrapped if gap <= 1e-6; cyclic if gap is ~1 grid step (<= max(2 * med_step, 15 deg))
    if gap <= 1e-6:
        return conv, True, False
    if med_step > 0.0 and gap <= max(2.2 * med_step, 15.0):
        return conv, True, True
    return conv, False, False


def _detect_diverging(
    values: np.ndarray,
    *,
    long_name: str | None,
    standard_name: str | None,
    var_name: str | None,
    units: str | None,
) -> tuple[bool, float | None, float | None, float | None]:
    """Return `(is_diverging, recommended_vmin, recommended_vmax, recommended_vcenter)`."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False, None, None, None
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    abs_max = max(abs(vmin), abs(vmax))

    text_blob = " ".join(
        str(s).lower() for s in (long_name, standard_name, var_name) if s is not None
    )
    keyword_hit = any(
        re.search(rf"(?:^|[_\s\-]){kw}(?:$|[_\s\-s])", text_blob)
        for kw in _DIVERGING_KEYWORDS
    )
    if keyword_hit and abs_max > 0.0:
        return True, -abs_max, abs_max, 0.0

    # Symmetric positive/negative span check (skip absolute Kelvin temperatures without anomaly keyword)
    unit_low = (units or "").strip().lower()
    if unit_low in _ABSOLUTE_POSITIVE_UNITS:
        return False, None, None, None

    if vmin < 0.0 < vmax and abs_max > 0.0:
        ratio = min(abs(vmin), abs(vmax)) / abs_max
        if ratio >= 0.2:
            return True, -abs_max, abs_max, 0.0
    return False, None, None, None
