"""CF-Conventions metadata extraction and 1-line climate plotting for xarray DataArrays.

Zero hard runtime dependency on `xarray` or `cftime`: works cleanly with real
`xarray.DataArray` objects as well as lightweight duck-typed labeled arrays.

Provides:
- `CFMetadata`: immutable structured summary of detected CF coordinates, cyclic
  longitude wrapping, clean publication labels, `grid_mapping` / EPSG / projection
  hints, diverging field detection, and `cftime` calendar conversion.
- `extract_cf_metadata(da, *, dataset=None)`: inspect a DataArray and extract
  CF-Conventions metadata.
- `cf_plot(da, ...)`: 1-line climate-scientist plotting helper that automatically
  wires geographic projections, cyclic `[0, 360]` wrapping, coastlines, colorbar
  labels with units, titles, diverging norms, and `cftime` axes (all overridable).

Examples
--------
>>> import numpy as np
>>> import xarray as xr
>>> import plotato as plt
>>> lon = np.linspace(-180.0, 170.0, 36)
>>> lat = np.linspace(-80.0, 80.0, 17)
>>> field = 2.0 * np.sin(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]
>>> da = xr.DataArray(field, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"), attrs={"long_name": "SST anomaly", "units": "K"})
>>> fig, ax = plt.cf_plot(da, kind="pcolormesh", proj="robinson")
>>> assert len(fig.to_svg()) > 0
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import geo_io as _geo_io
from ._axes_helpers import _is_duck_xarray_dataarray
from .rc import rc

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


def _clean_cf_units(units: Any) -> str | None:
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


def _humanize_cf_name(raw_name: Any, *, from_standard_name: bool = False) -> str | None:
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


def format_cf_label(obj: Any, *, fallback: str | None = None) -> str | None:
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


def _is_cftime_scalar(obj: Any) -> bool:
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


def _detect_coord_role(name: str, coord: Any) -> str | None:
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
    crs: Any, gm_attrs: Mapping[str, Any] | None = None
) -> int | None:
    if crs is None and not gm_attrs:
        return None
    if hasattr(crs, "to_epsg") and callable(crs.to_epsg):
        try:
            code = crs.to_epsg()
        except (TypeError, ValueError, RuntimeError):
            code = None
        if code is not None:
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
                except (TypeError, ValueError):
                    pass
    if gm_attrs:
        for k in ("epsg", "epsg_code"):
            if gm_attrs.get(k) is not None:
                try:
                    return int(
                        str(gm_attrs[k]).replace("EPSG:", "").replace("epsg:", "")
                    )
                except (TypeError, ValueError):
                    pass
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
    da: Any, dataset: Any = None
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

    gm_attrs: dict[str, Any] = {}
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
    proj_kw: dict[str, Any] = {}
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
                    except (TypeError, ValueError):
                        pass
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


@dataclass(frozen=True)
class CFMetadata:
    """Structured CF-Conventions metadata extracted from an ``xarray.DataArray``.

    Parameters
    ----------
    lon_name : str, optional
        Detected longitude coordinate name.
    lat_name : str, optional
        Detected latitude coordinate name.
    time_name : str, optional
        Detected time coordinate name.
    vertical_name : str, optional
        Detected vertical/pressure/depth coordinate name.
    lon : numpy.ndarray, optional
        Extracted 1D or 2D longitude coordinate array in degrees.
    lat : numpy.ndarray, optional
        Extracted 1D or 2D latitude coordinate array in degrees.
    is_geo : bool, default False
        ``True`` when both longitude and latitude coordinates were identified.
    is_curvilinear : bool, default False
        ``True`` when ``lon`` and ``lat`` are 2D curvilinear coordinate grids.
    lon_convention : {'0_360', '-180_180', 'regional'} or None, optional
        Detected longitude wrapping convention.
    is_cyclic_lon : bool, default False
        ``True`` when longitude spans the full global 360-degree circle.
    needs_cyclic_wrap : bool, default False
        ``True`` when appending a cyclic wrap column is needed to close the seam.
    colorbar_label : str, optional
        Formatted CF colorbar label ``"Long name (units)"``.
    title : str, optional
        Humanized plot title derived from ``long_name`` or ``standard_name``.
    xlabel : str, optional
        Formatted x-axis coordinate label with units.
    ylabel : str, optional
        Formatted y-axis coordinate label with units.
    units : str, optional
        Cleaned CF units string.
    long_name : str, optional
        Raw CF ``long_name`` attribute string.
    standard_name : str, optional
        Raw CF ``standard_name`` attribute string.
    grid_mapping_name : str, optional
        CF ``grid_mapping_name`` or coordinate variable key.
    crs : Any, optional
        Detected coordinate reference system specification (EPSG, WKT, PROJJSON, or CRS object).
    epsg : int, optional
        Resolved numeric EPSG code when detected.
    projection_hint : str, optional
        Recommended Plotato map projection name derived from CF ``grid_mapping`` or EPSG.
    projection_kw : dict of str to Any, optional
        Projection parameters (such as ``lon_0``, ``lat_0``, ``standard_parallels``).
    is_diverging : bool, default False
        ``True`` when the variable represents anomalies/differences or signed symmetric data.
    recommended_cmap : str, default 'Viridis'
        Recommended Plotato colormap name (e.g. ``"wada_terra"`` for diverging fields).
    recommended_vmin : float, optional
        Recommended symmetric lower color bound for diverging fields.
    recommended_vmax : float, optional
        Recommended symmetric upper color bound for diverging fields.
    recommended_vcenter : float, optional
        Recommended diverging center value (typically ``0.0``).
    is_cftime : bool, default False
        ``True`` when the time coordinate uses ``cftime`` non-standard calendars.
    calendar : str, optional
        Detected CF calendar string (e.g. ``"noleap"``, ``"360_day"``, ``"gregorian"``).
    time_numeric : numpy.ndarray, optional
        Fractional-year numeric axis coordinates converted from ``cftime`` values.
    time_labels : tuple of str, optional
        Formatted ISO-like date label strings corresponding to ``time_numeric``.
    invert_y : bool, default False
        ``True`` when the vertical coordinate increases downward (pressure or ocean depth).

    Examples
    --------
    >>> import types
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(0.0, 350.0, 36)
    >>> lat = np.linspace(-80.0, 80.0, 17)
    >>> vals = np.cos(np.deg2rad(lat))[:, None] * np.sin(np.deg2rad(lon))[None, :]
    >>> da = types.SimpleNamespace(
    ...     values=vals, dims=("lat", "lon"), name="sst_anom",
    ...     coords={"lat": types.SimpleNamespace(values=lat, attrs={"units": "degrees_north"}),
    ...             "lon": types.SimpleNamespace(values=lon, attrs={"units": "degrees_east"})},
    ...     attrs={"long_name": "Sea surface temperature anomaly", "units": "K"},
    ... )
    >>> meta = plt.extract_cf_metadata(da)
    >>> assert isinstance(meta, plt.CFMetadata) and meta.is_geo and meta.is_diverging
    """

    lon_name: str | None = None
    lat_name: str | None = None
    time_name: str | None = None
    vertical_name: str | None = None
    lon: np.ndarray | None = None
    lat: np.ndarray | None = None
    is_geo: bool = False
    is_curvilinear: bool = False
    lon_convention: str | None = None
    is_cyclic_lon: bool = False
    needs_cyclic_wrap: bool = False
    colorbar_label: str | None = None
    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    units: str | None = None
    long_name: str | None = None
    standard_name: str | None = None
    grid_mapping_name: str | None = None
    crs: Any = None
    epsg: int | None = None
    projection_hint: str | None = None
    projection_kw: dict[str, Any] = field(default_factory=dict)
    is_diverging: bool = False
    recommended_cmap: str = "Viridis"
    recommended_vmin: float | None = None
    recommended_vmax: float | None = None
    recommended_vcenter: float | None = None
    is_cftime: bool = False
    calendar: str | None = None
    time_numeric: np.ndarray | None = None
    time_labels: tuple[str, ...] | None = None
    invert_y: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary summary of detected CF metadata.

        Returns
        -------
        dict of str to Any
            Plain dictionary containing scalar metadata fields, CRS summary, and
            recommended colormap/projection hints.

        Examples
        --------
        >>> import plotato as plt
        >>> meta = plt.CFMetadata(lon_name="lon", lat_name="lat", is_geo=True, units="K")
        >>> summary = meta.to_dict()
        >>> assert summary["is_geo"] is True and summary["units"] == "K"
        """
        return {
            "lon_name": self.lon_name,
            "lat_name": self.lat_name,
            "time_name": self.time_name,
            "vertical_name": self.vertical_name,
            "is_geo": self.is_geo,
            "is_curvilinear": self.is_curvilinear,
            "lon_convention": self.lon_convention,
            "is_cyclic_lon": self.is_cyclic_lon,
            "needs_cyclic_wrap": self.needs_cyclic_wrap,
            "colorbar_label": self.colorbar_label,
            "title": self.title,
            "xlabel": self.xlabel,
            "ylabel": self.ylabel,
            "units": self.units,
            "long_name": self.long_name,
            "standard_name": self.standard_name,
            "grid_mapping_name": self.grid_mapping_name,
            "crs": self.crs
            if isinstance(self.crs, (str, dict, type(None)))
            else str(self.crs),
            "epsg": self.epsg,
            "projection_hint": self.projection_hint,
            "projection_kw": dict(self.projection_kw),
            "is_diverging": self.is_diverging,
            "recommended_cmap": self.recommended_cmap,
            "recommended_vmin": self.recommended_vmin,
            "recommended_vmax": self.recommended_vmax,
            "recommended_vcenter": self.recommended_vcenter,
            "is_cftime": self.is_cftime,
            "calendar": self.calendar,
            "invert_y": self.invert_y,
        }


def extract_cf_metadata(da: Any, *, dataset: Any = None) -> CFMetadata:
    """Extract CF-Conventions coordinates, labels, CRS, diverging norm, and `cftime` metadata.

    Works on real `xarray.DataArray` instances as well as duck-typed labeled
    arrays with `.values`, `.dims`, `.coords`, and `.attrs` (no hard `xarray`
    or `cftime` import required).

    Parameters
    ----------
    da : xarray.DataArray or duck-typed DataArray
        Input CF-compliant labeled array exposing ``.values``, ``.dims``, ``.coords``, and ``.attrs``.
    dataset : xarray.Dataset or Mapping, optional
        Optional parent Dataset used to resolve external `grid_mapping` variables.

    Returns
    -------
    CFMetadata
        Extracted CF-Conventions metadata summary.

    Examples
    --------
    >>> import types
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(-180.0, 180.0, 37)
    >>> lat = np.linspace(-80.0, 80.0, 17)
    >>> field = 285.0 + 12.0 * np.cos(np.deg2rad(lat))[:, None] * np.ones((1, lon.size))
    >>> da = types.SimpleNamespace(
    ...     values=field, dims=("lat", "lon"), name="tas",
    ...     coords={"lat": types.SimpleNamespace(values=lat, attrs={"standard_name": "latitude", "units": "degrees_north"}),
    ...             "lon": types.SimpleNamespace(values=lon, attrs={"standard_name": "longitude", "units": "degrees_east"})},
    ...     attrs={"long_name": "Surface air temperature", "units": "K"},
    ... )
    >>> meta = plt.extract_cf_metadata(da)
    >>> assert meta.is_geo and meta.colorbar_label == "Surface air temperature (K)"
    """
    if not _is_duck_xarray_dataarray(da):
        raise TypeError(
            f"extract_cf_metadata() expects an xarray DataArray (or duck-typed equivalent), "
            f"got {type(da).__name__!r}"
        )

    attrs = getattr(da, "attrs", None)
    if not isinstance(attrs, Mapping):
        attrs = {}
    dims = tuple(str(d) for d in getattr(da, "dims", ()))
    coords = getattr(da, "coords", None)
    if not isinstance(coords, Mapping):
        coords = {}

    lon_name: str | None = None
    lat_name: str | None = None
    time_name: str | None = None
    vertical_name: str | None = None

    # Inspect dimension coordinates first, then auxiliary coordinates (e.g. 2D curvilinear lon/lat).
    ordered_coord_names: list[str] = list(dims) + [
        str(k) for k in coords if str(k) not in dims
    ]
    for cname in ordered_coord_names:
        cobj = coords.get(cname)
        role = (
            _detect_coord_role(cname, cobj)
            if cobj is not None
            else _detect_coord_role(cname, {})
        )
        if role == "lon" and lon_name is None:
            lon_name = cname
        elif role == "lat" and lat_name is None:
            lat_name = cname
        elif role == "time" and time_name is None:
            time_name = cname
        elif role == "vertical" and vertical_name is None:
            vertical_name = cname

    lon_arr: np.ndarray | None = None
    lat_arr: np.ndarray | None = None
    if lon_name is not None and lon_name in coords:
        raw_lon = np.asarray(getattr(coords[lon_name], "values", coords[lon_name]))
        if raw_lon.ndim in (1, 2) and raw_lon.dtype.kind in "iuf":
            lon_arr = raw_lon.astype(np.float64, copy=False)
    if lat_name is not None and lat_name in coords:
        raw_lat = np.asarray(getattr(coords[lat_name], "values", coords[lat_name]))
        if raw_lat.ndim in (1, 2) and raw_lat.dtype.kind in "iuf":
            lat_arr = raw_lat.astype(np.float64, copy=False)

    is_geo = lon_arr is not None and lat_arr is not None
    is_curvilinear = bool(
        is_geo
        and (
            (lon_arr is not None and lon_arr.ndim == 2)
            or (lat_arr is not None and lat_arr.ndim == 2)
        )
    )

    lon_convention, is_cyclic_lon, needs_cyclic_wrap = (
        _analyze_cyclic_lon(lon_arr)
        if (lon_arr is not None and lon_arr.ndim == 1)
        else (None, False, False)
    )

    # Labels & title
    long_name = _humanize_cf_name(attrs.get("long_name"), from_standard_name=False)
    std_name = _humanize_cf_name(attrs.get("standard_name"), from_standard_name=False)
    units = _clean_cf_units(attrs.get("units"))
    var_name = _humanize_cf_name(getattr(da, "name", None), from_standard_name=False)
    colorbar_label = format_cf_label(da)
    title = (
        long_name
        or _humanize_cf_name(attrs.get("standard_name"), from_standard_name=True)
        or var_name
    )

    # Axis labels based on DataArray dimensions
    xlabel: str | None = None
    ylabel: str | None = None
    if len(dims) == 1:
        d0 = dims[0]
        xlabel = format_cf_label(coords[d0], fallback=d0) if d0 in coords else d0
        ylabel = colorbar_label
    elif len(dims) >= 2:
        dy, dx = dims[-2], dims[-1]
        xlabel = format_cf_label(coords[dx], fallback=dx) if dx in coords else dx
        ylabel = format_cf_label(coords[dy], fallback=dy) if dy in coords else dy

    # Grid mapping / CRS / projection hint
    gm_name, crs, epsg, proj_hint, proj_kw = _extract_grid_mapping(da, dataset=dataset)
    if proj_hint is None and is_geo:
        proj_hint = "robin" if is_cyclic_lon else "plate_carree"

    # Diverging field detection
    try:
        vals_f = np.asarray(da.values, dtype=np.float64)
    except (TypeError, ValueError):
        vals_f = np.array([], dtype=np.float64)
    is_div, rec_vmin, rec_vmax, rec_vcenter = _detect_diverging(
        vals_f,
        long_name=long_name,
        standard_name=std_name,
        var_name=var_name,
        units=units,
    )
    if is_div:
        rec_cmap = (
            str(rc["cmap.diverging"])
            if rc.is_explicit("cmap.diverging")
            else "wada_terra"
        )
    else:
        rec_cmap = str(rc["cmap"])

    # cftime calendar detection & numeric conversion
    is_cftime = False
    calendar: str | None = None
    time_numeric: np.ndarray | None = None
    time_labels: tuple[str, ...] | None = None
    if time_name is not None and time_name in coords:
        tcoord = coords[time_name]
        tattrs = getattr(tcoord, "attrs", None)
        if not isinstance(tattrs, Mapping):
            tattrs = {}
        raw_cal = tattrs.get("calendar")
        if isinstance(raw_cal, str) and raw_cal.strip():
            calendar = raw_cal.strip().lower()
        tvals = np.asarray(getattr(tcoord, "values", tcoord)).ravel()
        if tvals.size > 0 and _is_cftime_scalar(tvals[0]):
            is_cftime = True
            elem_cal = getattr(tvals[0], "calendar", None)
            if isinstance(elem_cal, str) and elem_cal.strip():
                calendar = elem_cal.strip().lower()
            eff_cal = calendar or "standard"
            num_arr = np.array(
                [_cftime_to_fractional_year(v, eff_cal) for v in tvals],
                dtype=np.float64,
            )
            span_years = (
                float(np.max(num_arr) - np.min(num_arr)) if num_arr.size > 1 else 0.0
            )
            show_day = span_years < 5.0
            lbls = tuple(_format_cftime_label(v, show_day=show_day) for v in tvals)
            time_numeric = num_arr
            time_labels = lbls
        elif calendar in _CFTIME_CALENDARS and tvals.dtype.kind in "iuf":
            # Numeric CF time coordinate carrying explicit CF calendar attr (e.g. noleap / 360_day)
            is_cftime = True
            time_numeric = tvals.astype(np.float64, copy=False)

    # Detect descending vertical/pressure coordinate (e.g. 1000..100 hPa)
    invert_y = False
    if len(dims) >= 2 and dims[-2] in coords:
        y_dim_name = dims[-2]
        y_coord_raw = np.asarray(
            getattr(coords[y_dim_name], "values", coords[y_dim_name])
        )
        if (
            y_coord_raw.ndim == 1
            and y_coord_raw.size >= 2
            and y_coord_raw.dtype.kind in "iuf"
            and y_dim_name == vertical_name
        ):
            yf = y_coord_raw.astype(np.float64, copy=False)
            if np.all(np.isfinite(yf)) and np.all(np.diff(yf) < 0.0):
                invert_y = True

    return CFMetadata(
        lon_name=lon_name,
        lat_name=lat_name,
        time_name=time_name,
        vertical_name=vertical_name,
        lon=lon_arr,
        lat=lat_arr,
        is_geo=is_geo,
        is_curvilinear=is_curvilinear,
        lon_convention=lon_convention,
        is_cyclic_lon=is_cyclic_lon,
        needs_cyclic_wrap=needs_cyclic_wrap,
        colorbar_label=colorbar_label,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        units=units,
        long_name=long_name,
        standard_name=std_name,
        grid_mapping_name=gm_name,
        crs=crs,
        epsg=epsg,
        projection_hint=proj_hint,
        projection_kw=proj_kw,
        is_diverging=is_div,
        recommended_cmap=rec_cmap,
        recommended_vmin=rec_vmin,
        recommended_vmax=rec_vmax,
        recommended_vcenter=rec_vcenter,
        is_cftime=is_cftime,
        calendar=calendar,
        time_numeric=time_numeric,
        time_labels=time_labels,
        invert_y=invert_y,
    )


def _prepare_geo_field(
    da: Any,
    meta: CFMetadata,
    *,
    cyclic_wrap: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(lon, lat, Z)` ordered as `(nlat, nlon)` with optional cyclic wrapping."""
    if not meta.is_geo or meta.lon is None or meta.lat is None:
        raise ValueError(
            "DataArray does not contain recognizable CF longitude/latitude coordinates"
        )

    vals = np.asarray(da.values, dtype=np.float64)
    dims = list(getattr(da, "dims", ()))

    # Squeeze singleton non-spatial dimensions (e.g. time=1) cleanly.
    while vals.ndim > 2:
        squeezed = False
        for idx in range(vals.ndim):
            if vals.shape[idx] == 1 and dims[idx] not in (meta.lon_name, meta.lat_name):
                vals = np.squeeze(vals, axis=idx)
                dims.pop(idx)
                squeezed = True
                break
        if not squeezed:
            raise ValueError(
                f"Expected a 2D geographic DataArray (lon, lat), got shape {vals.shape} with dims {tuple(dims)}"
            )

    if vals.ndim != 2:
        raise ValueError(
            f"Expected a 2D geographic DataArray, got {vals.ndim}D shape {vals.shape}"
        )

    lon = meta.lon
    lat = meta.lat
    if not meta.is_curvilinear:
        if (
            len(dims) == 2 and dims[0] == meta.lon_name and dims[1] == meta.lat_name
        ) or (vals.shape == (lon.size, lat.size) and lon.size != lat.size):
            vals = vals.T

        do_wrap = meta.needs_cyclic_wrap if cyclic_wrap is None else bool(cyclic_wrap)
        if do_wrap and lon.ndim == 1:
            vals, lon = _geo_io.add_cyclic(vals, lon)
    else:
        # Ensure curvilinear 2D lon/lat match Z shape
        if lon.shape == vals.T.shape and lon.shape != vals.shape:
            vals = vals.T

    return lon, lat, vals


def _select_cftime_ticks(
    numeric: np.ndarray, labels: Sequence[str], max_ticks: int = 6
) -> tuple[list[float], list[str]]:
    n = numeric.size
    if n <= max_ticks:
        return [float(v) for v in numeric], [str(lbl) for lbl in labels]
    idxs = np.linspace(0, n - 1, max_ticks, dtype=int)
    seen: set[int] = set()
    pos: list[float] = []
    txt: list[str] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            pos.append(float(numeric[ii]))
            txt.append(str(labels[ii]))
    return pos, txt


def cf_plot(
    da: Any,
    *,
    kind: str | None = None,
    proj: str | None = None,
    proj_kw: Mapping[str, Any] | None = None,
    ax: Any = None,
    dataset: Any = None,
    coast: bool | None = None,
    borders: bool = False,
    grid: bool | None = None,
    labels: bool | None = None,
    cyclic_wrap: bool | None = None,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    norm: Any = None,
    levels: Any = None,
    colorbar: Any = True,
    colorbar_kw: Mapping[str, Any] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    refwidth: float | None = None,
    autoformat: bool = True,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """1-line CF-Conventions auto-mapping plot helper for `xarray.DataArray`.

    Automatically inspects CF metadata via `extract_cf_metadata(da)` to configure:
    - Longitude/latitude coordinates & `[0, 360]` cyclic wrapping
    - Map projection & Natural Earth coastlines for geographic fields
    - Publication colorbar and axis labels with units (`'Surface temperature (K)'`)
    - Diverging colormap (`wada_terra`) and symmetric centered normalization for
      anomalies, differences, biases, trends, or symmetric signed fields
    - `cftime` (`noleap`, `360_day`, `all_leap`) coordinate formatting for
      time-series and Hovmoeller diagrams

    Every inferred default can be overridden via explicit keyword arguments.

    Parameters
    ----------
    da : xarray.DataArray or duck-typed DataArray
        Input CF-compliant labeled array (1D time-series or 2D geo / Hovmoeller field).
    kind : {"contourf", "pcolormesh", "contour", "line"}, optional
        Plot type. Defaults to ``"contourf"`` for 2D fields and ``"line"`` for 1D arrays.
    proj : str, optional
        Geographic projection override (defaults to ``"robin"`` for global grids,
        CF ``grid_mapping`` projection when specified, or ``"plate_carree"`` for regional grids).
    proj_kw : Mapping, optional
        Additional projection parameters merged over CF ``grid_mapping`` parameters.
    ax : Axes, optional
        Existing target axes. Creates a new figure/axes when omitted.
    dataset : xarray.Dataset or Mapping, optional
        Optional parent Dataset for resolving external CF ``grid_mapping`` variables.
    coast : bool, optional
        Draw Natural Earth coastlines on geographic fields (default ``True``).
    borders : bool, default False
        Draw country borders on geographic fields.
    grid : bool, optional
        Show map graticules or panel gridlines.
    labels : bool, optional
        Show geographic graticule labels.
    cyclic_wrap : bool, optional
        Force or suppress ``[0, 360]`` cyclic longitude seam wrapping.
    cmap : str, Colormap, or sequence of color, optional
        Colormap override replacing the CF-inferred sequential or diverging colormap.
    vmin : float, optional
        Explicit lower color normalization bound overriding the CF-inferred minimum.
    vmax : float, optional
        Explicit upper color normalization bound overriding the CF-inferred maximum.
    vcenter : float, optional
        Explicit diverging midpoint value for centered normalization.
    norm : Norm or dict, optional
        Explicit Plotato normalization object or spec dictionary overriding CF defaults.
    levels : int or sequence of float, optional
        Number of discrete contour levels or explicit level edges for contour plots.
    colorbar : bool or str, default True
        Attach a colorbar (e.g. ``True``, ``"b"``, ``"r"``, or ``False`` to disable).
    colorbar_kw : Mapping, optional
        Extra keyword arguments passed to ``colorbar(...)``.
    title : str, optional
        Explicit axes title (defaults to CF ``long_name`` / ``standard_name``).
    figsize : tuple of (float, float), optional
        Explicit figure size in inches when creating a new figure.
    refwidth : float, optional
        Reference panel width in inches when creating a new figure.
    autoformat : bool, default True
        Apply automatic CF labels, title, coastlines, and diverging defaults.
    **kwargs : Any
        Additional plotting options forwarded to the underlying ``Axes`` plot method.

    Returns
    -------
    tuple of (Figure, Axes)
        The figure and axes containing the rendered CF plot.

    Examples
    --------
    >>> import types
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(-180.0, 170.0, 36)
    >>> lat = np.linspace(-80.0, 80.0, 17)
    >>> anom = 2.5 * np.sin(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]
    >>> da = types.SimpleNamespace(
    ...     values=anom, dims=("lat", "lon"), name="sst_anom",
    ...     coords={"lat": types.SimpleNamespace(values=lat, attrs={"units": "degrees_north"}),
    ...             "lon": types.SimpleNamespace(values=lon, attrs={"units": "degrees_east"})},
    ...     attrs={"long_name": "SST anomaly", "units": "K"},
    ... )
    >>> fig, ax = plt.cf_plot(da, kind="pcolormesh", proj="robinson")
    >>> assert len(fig.to_svg()) > 0
    """
    from .figure import subplots

    meta = extract_cf_metadata(da, dataset=dataset)
    vals_raw = np.asarray(da.values)
    dims = tuple(str(d) for d in getattr(da, "dims", ()))
    coords = getattr(da, "coords", {}) or {}

    eff_kind = kind.strip().lower() if isinstance(kind, str) else None
    if eff_kind is None:
        eff_kind = "line" if vals_raw.ndim == 1 else "contourf"

    # 1. Geographic 2D field path
    if meta.is_geo and eff_kind in ("contourf", "pcolormesh", "contour"):
        eff_proj = (
            proj
            or meta.projection_hint
            or ("robin" if meta.is_cyclic_lon else "plate_carree")
        )
        eff_proj_kw = dict(meta.projection_kw)
        if proj_kw is not None:
            eff_proj_kw.update(dict(proj_kw))

        if ax is None:
            sub_kw: dict[str, Any] = {"proj": eff_proj}
            if eff_proj_kw:
                sub_kw["proj_kw"] = eff_proj_kw
            if figsize is not None:
                sub_kw["figsize"] = figsize
            elif refwidth is not None:
                sub_kw["refwidth"] = refwidth
            else:
                sub_kw["refwidth"] = 4.6
            fig, ax = subplots(**sub_kw)
        else:
            fig = ax._figure

        cb_val = "b" if colorbar is True else colorbar
        cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}

        plot_kw: dict[str, Any] = dict(kwargs)
        if cmap is not None:
            plot_kw["cmap"] = cmap
        if vmin is not None:
            plot_kw["vmin"] = vmin
        if vmax is not None:
            plot_kw["vmax"] = vmax
        if vcenter is not None:
            plot_kw["vcenter"] = vcenter
        if norm is not None:
            plot_kw["norm"] = norm
        if levels is not None and eff_kind in ("contourf", "contour"):
            plot_kw["levels"] = levels

        eff_coast = True if coast is None else bool(coast)
        method = getattr(ax, f"geo_{eff_kind}")
        method(
            da,
            dataset=dataset,
            cyclic_wrap=cyclic_wrap,
            coast=eff_coast,
            colorbar=cb_val,
            colorbar_kw=cb_kw if cb_kw else None,
            autoformat=autoformat,
            **plot_kw,
        )

        fmt_kw: dict[str, Any] = {}
        if borders:
            fmt_kw["borders"] = True
        if grid is not None:
            fmt_kw["grid"] = bool(grid)
        if labels is not None:
            fmt_kw["labels"] = bool(labels)
        eff_title = title if title is not None else (meta.title if autoformat else None)
        if eff_title:
            fmt_kw["title"] = eff_title
        if fmt_kw:
            ax.format(**fmt_kw)
        return fig, ax

    # Create Cartesian axes for 1D time-series or 2D Hovmoeller / vertical cross-section
    if ax is None:
        sub_kw = {}
        if figsize is not None:
            sub_kw["figsize"] = figsize
        elif refwidth is not None:
            sub_kw["refwidth"] = refwidth
        fig, ax = subplots(**sub_kw)
    else:
        fig = ax._figure

    # 2. 1D time-series / profile path (with cftime support)
    if vals_raw.ndim == 1 or eff_kind in ("line", "plot"):
        y_vals = np.asarray(vals_raw, dtype=np.float64).ravel()
        d0 = dims[0] if dims else None
        if meta.is_cftime and meta.time_name == d0 and meta.time_numeric is not None:
            x_vals = meta.time_numeric
        elif d0 is not None and d0 in coords:
            raw_x = np.asarray(getattr(coords[d0], "values", coords[d0])).ravel()
            x_vals = (
                raw_x.astype(np.float64, copy=False)
                if raw_x.dtype.kind in "iuf"
                else np.arange(y_vals.size, dtype=np.float64)
            )
        else:
            x_vals = np.arange(y_vals.size, dtype=np.float64)

        ax.plot(x_vals, y_vals, **kwargs)
        fmt_kw = {}
        if autoformat:
            if meta.xlabel:
                fmt_kw["xlabel"] = meta.xlabel
            if meta.ylabel:
                fmt_kw["ylabel"] = meta.ylabel
        eff_title = title if title is not None else (meta.title if autoformat else None)
        if eff_title:
            fmt_kw["title"] = eff_title
        if (
            meta.is_cftime
            and meta.time_name == d0
            and meta.time_numeric is not None
            and meta.time_labels is not None
        ):
            pos, lbls = _select_cftime_ticks(meta.time_numeric, meta.time_labels)
            fmt_kw["xticks"] = pos
            fmt_kw["xticklabels"] = lbls
        if fmt_kw:
            ax.format(**fmt_kw)
        return fig, ax

    # 3. 2D non-geo path (Hovmoeller time x lon/lat, or pressure x lat cross-section)
    z_vals = np.asarray(vals_raw, dtype=np.float64)
    if z_vals.ndim != 2:
        raise ValueError(
            f"cf_plot() expects a 1D or 2D DataArray, got shape {z_vals.shape}"
        )
    dy, dx = dims[0], dims[1]
    if meta.is_cftime and meta.time_name == dx and meta.time_numeric is not None:
        x_arr = meta.time_numeric
    elif dx in coords:
        rx = np.asarray(getattr(coords[dx], "values", coords[dx])).ravel()
        x_arr = (
            rx.astype(np.float64, copy=False)
            if rx.dtype.kind in "iuf"
            else np.arange(z_vals.shape[1], dtype=np.float64)
        )
    else:
        x_arr = np.arange(z_vals.shape[1], dtype=np.float64)

    if meta.is_cftime and meta.time_name == dy and meta.time_numeric is not None:
        y_arr = meta.time_numeric
    elif dy in coords:
        ry = np.asarray(getattr(coords[dy], "values", coords[dy])).ravel()
        y_arr = (
            ry.astype(np.float64, copy=False)
            if ry.dtype.kind in "iuf"
            else np.arange(z_vals.shape[0], dtype=np.float64)
        )
    else:
        y_arr = np.arange(z_vals.shape[0], dtype=np.float64)

    eff_cmap = cmap
    eff_vmin = vmin
    eff_vmax = vmax
    eff_vcenter = vcenter
    if autoformat and meta.is_diverging:
        if eff_cmap is None:
            eff_cmap = meta.recommended_cmap
        if norm is None and eff_vmin is None and eff_vmax is None:
            eff_vmin = meta.recommended_vmin
            eff_vmax = meta.recommended_vmax
            if eff_vcenter is None:
                eff_vcenter = meta.recommended_vcenter

    cb_val = "r" if colorbar is True else colorbar
    cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
    if autoformat and meta.colorbar_label and "label" not in cb_kw:
        cb_kw["label"] = meta.colorbar_label

    plot_kw = dict(kwargs)
    if eff_cmap is not None:
        plot_kw["cmap"] = eff_cmap
    if eff_vmin is not None:
        plot_kw["vmin"] = eff_vmin
    if eff_vmax is not None:
        plot_kw["vmax"] = eff_vmax
    if eff_vcenter is not None:
        plot_kw["vcenter"] = eff_vcenter
    if norm is not None:
        plot_kw["norm"] = norm
    if levels is not None and eff_kind in ("contourf", "contour"):
        plot_kw["levels"] = levels

    if eff_kind == "pcolormesh":
        m = ax.pcolormesh(
            x_arr, y_arr, z_vals, colorbar=cb_val, colorbar_kw=cb_kw or None, **plot_kw
        )
    elif eff_kind == "contour":
        m = ax.contour(
            x_arr, y_arr, z_vals, colorbar=cb_val, colorbar_kw=cb_kw or None, **plot_kw
        )
    else:
        m = ax.contourf(
            x_arr, y_arr, z_vals, colorbar=cb_val, colorbar_kw=cb_kw or None, **plot_kw
        )

    if autoformat and meta.colorbar_label and getattr(m, "cbar_label", None) is None:
        m.cbar_label = meta.colorbar_label

    fmt_kw = {}
    if autoformat:
        if meta.xlabel:
            fmt_kw["xlabel"] = meta.xlabel
        if meta.ylabel:
            fmt_kw["ylabel"] = meta.ylabel
        if meta.invert_y:
            fmt_kw["yreverse"] = True
    eff_title = title if title is not None else (meta.title if autoformat else None)
    if eff_title:
        fmt_kw["title"] = eff_title
    if (
        meta.is_cftime
        and meta.time_numeric is not None
        and meta.time_labels is not None
    ):
        pos, lbls = _select_cftime_ticks(meta.time_numeric, meta.time_labels)
        if meta.time_name == dx:
            fmt_kw["xticks"] = pos
            fmt_kw["xticklabels"] = lbls
        elif meta.time_name == dy:
            fmt_kw["yticks"] = pos
            fmt_kw["yticklabels"] = lbls
    if fmt_kw:
        ax.format(**fmt_kw)
    return fig, ax


__all__ = [
    "CFMetadata",
    "cf_plot",
    "extract_cf_metadata",
    "format_cf_label",
]
