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

from ._geo_io_antimeridian import (
    _add_cyclic_xarray_dataarray as _add_cyclic_xarray_dataarray,
)
from ._geo_io_antimeridian import _detect_xarray_lon_dim as _detect_xarray_lon_dim
from ._geo_io_antimeridian import _normalize_geojson_obj as _normalize_geojson_obj
from ._geo_io_antimeridian import add_cyclic as add_cyclic
from ._geo_io_antimeridian import load_geo_vector as load_geo_vector
from ._geo_io_antimeridian import normalize_lon_180 as normalize_lon_180
from ._geo_io_antimeridian import (
    split_antimeridian_polygon as split_antimeridian_polygon,
)
from ._geo_io_antimeridian import (
    split_antimeridian_polyline as split_antimeridian_polyline,
)
from ._geo_io_crs import _EPSG_RE as _EPSG_RE
from ._geo_io_crs import _GEOGRAPHIC_EPSG_CODES as _GEOGRAPHIC_EPSG_CODES
from ._geo_io_crs import _LAT_CANDIDATES as _LAT_CANDIDATES
from ._geo_io_crs import _LON_CANDIDATES as _LON_CANDIDATES
from ._geo_io_crs import _centers_to_extent_1d as _centers_to_extent_1d
from ._geo_io_crs import _cf_ellipsoid_status as _cf_ellipsoid_status
from ._geo_io_crs import _coord_1d_values as _coord_1d_values
from ._geo_io_crs import _crs_to_parseable_str as _crs_to_parseable_str
from ._geo_io_crs import _detect_axis_role as _detect_axis_role
from ._geo_io_crs import _detect_cf_crs as _detect_cf_crs
from ._geo_io_crs import _extract_cf_crs_from_attrs as _extract_cf_crs_from_attrs
from ._geo_io_crs import _finite_float_attr as _finite_float_attr
from ._geo_io_crs import _format_crs_label as _format_crs_label
from ._geo_io_crs import _is_geographic_crs as _is_geographic_crs
from ._geo_io_crs import _is_xarray_dataarray as _is_xarray_dataarray
from ._geo_io_crs import _unwrap_lon_centers as _unwrap_lon_centers
from ._geo_io_crs import parse_builtin_crs as parse_builtin_crs
from ._geo_io_geotiff import _load_geotiff_pure_python as _load_geotiff_pure_python
from ._geo_io_geotiff import load_geotiff as load_geotiff
from ._geo_io_geotiff import load_geotiff_rust as load_geotiff_rust
from ._geo_io_geotiff import read_geotiff as read_geotiff
from ._geo_io_metadata import _TIFF_TYPE_SIZES as _TIFF_TYPE_SIZES
from ._geo_io_metadata import _affine_corners_extent as _affine_corners_extent
from ._geo_io_metadata import _as_list as _as_list
from ._geo_io_metadata import (
    _extract_geotiff_meta_from_tags as _extract_geotiff_meta_from_tags,
)
from ._geo_io_metadata import _read_tiff_ifd_tags as _read_tiff_ifd_tags
from ._geo_io_metadata import detect_xarray_geo_metadata as detect_xarray_geo_metadata
from ._geo_io_natural_earth import _NE_LAYER_FILES as _NE_LAYER_FILES
from ._geo_io_natural_earth import _NE_UPSTREAM_BASE as _NE_UPSTREAM_BASE
from ._geo_io_natural_earth import load_geoparquet as load_geoparquet
from ._geo_io_natural_earth import load_natural_earth as load_natural_earth
from ._geo_io_natural_earth import load_topojson as load_topojson
from ._geo_io_natural_earth import natural_earth_cache_dir as natural_earth_cache_dir
from ._geo_io_natural_earth import read_geoparquet as read_geoparquet
from ._geo_io_natural_earth import (
    store_natural_earth_cache as store_natural_earth_cache,
)
from ._geo_io_shapefile import _find_sibling_file as _find_sibling_file
from ._geo_io_shapefile import _parse_wkb_at as _parse_wkb_at
from ._geo_io_shapefile import _read_dbf_records as _read_dbf_records
from ._geo_io_shapefile import _ring_signed_area as _ring_signed_area
from ._geo_io_shapefile import list_geopackage_layers as list_geopackage_layers
from ._geo_io_shapefile import load_geopackage as load_geopackage
from ._geo_io_shapefile import load_shapefile as load_shapefile
from ._geo_io_shapefile import parse_wkb as parse_wkb
from ._geo_io_shapefile import read_geopackage as read_geopackage
from ._geo_io_shapefile import read_shapefile as read_shapefile
from ._geo_io_warp import _get_pyproj_transformer as _get_pyproj_transformer
from ._geo_io_warp import _reject_malformed_epsg_str as _reject_malformed_epsg_str
from ._geo_io_warp import _unsupported_crs_error as _unsupported_crs_error
from ._geo_io_warp import reproject_coords_to_wgs84 as reproject_coords_to_wgs84
from ._geo_io_warp import reproject_geojson_to_wgs84 as reproject_geojson_to_wgs84
from ._geo_io_warp import warp_raster_to_wgs84_pyproj as warp_raster_to_wgs84_pyproj
