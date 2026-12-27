"""Vector normalization, cyclic longitude wrapping, and antimeridian splitting."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ._geo_io_crs import _detect_axis_role, _is_geographic_crs, _is_xarray_dataarray
from ._geo_io_natural_earth import load_topojson, read_geoparquet
from ._geo_io_shapefile import read_geopackage, read_shapefile
from ._geo_io_warp import reproject_geojson_to_wgs84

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
