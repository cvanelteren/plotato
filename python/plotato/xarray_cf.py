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

from ._xarray_cf_metadata import (
    CFMetadata as CFMetadata,
)
from ._xarray_cf_metadata import (
    extract_cf_metadata as extract_cf_metadata,
)
from ._xarray_cf_plot import (
    _prepare_geo_field as _prepare_geo_field,
)
from ._xarray_cf_plot import (
    _select_cftime_ticks as _select_cftime_ticks,
)
from ._xarray_cf_plot import (
    cf_plot as cf_plot,
)
from ._xarray_cf_units import (
    _ABSOLUTE_POSITIVE_UNITS as _ABSOLUTE_POSITIVE_UNITS,
)
from ._xarray_cf_units import (
    _CF_GRID_MAPPING_TO_PLOTATO as _CF_GRID_MAPPING_TO_PLOTATO,
)
from ._xarray_cf_units import (
    _CFTIME_CALENDARS as _CFTIME_CALENDARS,
)
from ._xarray_cf_units import (
    _DIMENSIONLESS_UNITS as _DIMENSIONLESS_UNITS,
)
from ._xarray_cf_units import (
    _DIVERGING_KEYWORDS as _DIVERGING_KEYWORDS,
)
from ._xarray_cf_units import (
    _EPSG_ANY_RE as _EPSG_ANY_RE,
)
from ._xarray_cf_units import (
    _LAT_NAMES as _LAT_NAMES,
)
from ._xarray_cf_units import (
    _LON_NAMES as _LON_NAMES,
)
from ._xarray_cf_units import (
    _TIME_NAMES as _TIME_NAMES,
)
from ._xarray_cf_units import (
    _UNICODE_DOTS_RE as _UNICODE_DOTS_RE,
)
from ._xarray_cf_units import (
    _VERTICAL_NAMES as _VERTICAL_NAMES,
)
from ._xarray_cf_units import (
    _WKT_EPSG_RE as _WKT_EPSG_RE,
)
from ._xarray_cf_units import (
    _analyze_cyclic_lon as _analyze_cyclic_lon,
)
from ._xarray_cf_units import (
    _cftime_to_fractional_year as _cftime_to_fractional_year,
)
from ._xarray_cf_units import (
    _clean_cf_units as _clean_cf_units,
)
from ._xarray_cf_units import (
    _detect_coord_role as _detect_coord_role,
)
from ._xarray_cf_units import (
    _detect_diverging as _detect_diverging,
)
from ._xarray_cf_units import (
    _extract_epsg_from_crs as _extract_epsg_from_crs,
)
from ._xarray_cf_units import (
    _extract_grid_mapping as _extract_grid_mapping,
)
from ._xarray_cf_units import (
    _format_cftime_label as _format_cftime_label,
)
from ._xarray_cf_units import (
    _humanize_cf_name as _humanize_cf_name,
)
from ._xarray_cf_units import (
    _is_cftime_scalar as _is_cftime_scalar,
)
from ._xarray_cf_units import (
    _is_leap_year as _is_leap_year,
)
from ._xarray_cf_units import (
    _month_lengths as _month_lengths,
)
from ._xarray_cf_units import (
    format_cf_label as format_cf_label,
)

__all__ = [
    "CFMetadata",
    "cf_plot",
    "extract_cf_metadata",
    "format_cf_label",
]
