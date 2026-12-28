"""CF metadata container and extraction from xarray DataArrays."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from ._typing import ArrayLike, DataContainer

import numpy as np

from ._axes_helpers import _is_duck_xarray_dataarray
from ._xarray_cf_units import (
    _CFTIME_CALENDARS,
    _analyze_cyclic_lon,
    _cftime_to_fractional_year,
    _clean_cf_units,
    _detect_coord_role,
    _detect_diverging,
    _extract_grid_mapping,
    _format_cftime_label,
    _humanize_cf_name,
    _is_cftime_scalar,
    format_cf_label,
)
from .rc import rc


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
    crs: object = None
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

    def to_dict(self) -> dict[str, object]:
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


def extract_cf_metadata(
    da: ArrayLike, *, dataset: ArrayLike | DataContainer | None = None
) -> CFMetadata:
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
        vals_f = np.asarray(getattr(da, "values"), dtype=np.float64)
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
