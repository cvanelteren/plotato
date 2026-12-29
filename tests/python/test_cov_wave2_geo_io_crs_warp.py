"""Wave 2 behavioral coverage tests for geo CRS, antimeridian, Natural Earth, GeoParquet, and warp."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from plotato._geo_io_antimeridian import (
    split_antimeridian_polygon,
    split_antimeridian_polyline,
)
from plotato._geo_io_crs import (
    _centers_to_extent_1d,
    _cf_ellipsoid_status,
    _crs_to_parseable_str,
    _detect_axis_role,
    _extract_cf_crs_from_attrs,
    _format_crs_label,
    _is_geographic_crs,
    _unwrap_lon_centers,
    parse_builtin_crs,
)
from plotato._geo_io_metadata import (
    _affine_corners_extent,
    _extract_geotiff_meta_from_tags,
    _read_tiff_ifd_tags,
    detect_xarray_geo_metadata,
)
from plotato._geo_io_natural_earth import (
    load_natural_earth,
    load_topojson,
    natural_earth_cache_dir,
    read_geoparquet,
    store_natural_earth_cache,
)
from plotato._geo_io_warp import (
    _reject_malformed_epsg_str,
    _unsupported_crs_error,
    reproject_coords_to_wgs84,
    reproject_geojson_to_wgs84,
    warp_raster_to_wgs84_pyproj,
)


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def _build_minimal_tiff(
    endian: str = "<",
    *,
    version: int = 42,
    extra_entries: list[tuple[int, int, int, bytes]] | None = None,
) -> bytes:
    entries = list(extra_entries or [])
    hdr = (b"II" if endian == "<" else b"MM") + struct.pack(f"{endian}HI", version, 8)
    body = bytearray(hdr)
    body.extend(struct.pack(f"{endian}H", len(entries)))
    for tag, ttype, count, val4 in entries:
        body.extend(struct.pack(f"{endian}HHI", tag, ttype, count) + val4)
    body.extend(struct.pack(f"{endian}I", 0))
    return bytes(body)


def test_geo_io_metadata_tiff_ifd_and_geokeys() -> None:
    # Pure-Python TIFF IFD parser validation (little/big endian, BigTIFF, bad magic, truncated)
    raw_le = _build_minimal_tiff(
        "<", extra_entries=[(256, 3, 1, struct.pack("<HH", 16, 0))]
    )
    tags_le = _read_tiff_ifd_tags(raw_le)
    assert tags_le[256] == 16 and tags_le["_endian"] == "<"
    raw_be = _build_minimal_tiff(
        ">", extra_entries=[(256, 3, 1, struct.pack(">HH", 32, 0))]
    )
    assert _read_tiff_ifd_tags(raw_be)[256] == 32
    with pytest.raises(ValueError, match="too short"):
        _read_tiff_ifd_tags(b"II")
    with pytest.raises(ValueError, match="Unrecognized"):
        _read_tiff_ifd_tags(b"XX000000")
    with pytest.raises(ImportError, match="BigTIFF"):
        _read_tiff_ifd_tags(_build_minimal_tiff("<", version=43))
    with pytest.raises(ValueError, match="Invalid TIFF magic"):
        _read_tiff_ifd_tags(_build_minimal_tiff("<", version=99))

    # _extract_geotiff_meta_from_tags: user-defined projected GeoKeys (Mercator, TM, PolarStereo, LCC, AEA)
    for ct, extra_keys, doubles in (
        (7, [(3078, 34736, 1, 0)], [30.0]),
        (1, [(3080, 34736, 1, 0), (3081, 34736, 1, 1)], [9.0, 0.0]),
        (15, [(3081, 34736, 1, 0), (3095, 34736, 1, 1)], [70.0, -45.0]),
        (8, [(3078, 34736, 1, 0), (3079, 34736, 1, 1)], [33.0, 45.0]),
        (11, [(3078, 34736, 1, 0), (3079, 34736, 1, 1)], [29.5, 45.5]),
    ):
        gkeys = [
            1,
            1,
            0,
            3 + len(extra_keys),
            1024,
            0,
            1,
            1,
            2048,
            0,
            1,
            4326,
            3075,
            0,
            1,
            ct,
        ]
        for k_t in extra_keys:
            gkeys.extend(k_t)
        tags_p = {
            34735: gkeys,
            34736: doubles,
            33550: [1000.0, 1000.0, 0.0],
            33922: [0.0, 0.0, 0.0, 0.0, 10000.0, 0.0],
            42113: "-999",
        }
        ext, crs_s, nd, is_g, _, _, aff, _ = _extract_geotiff_meta_from_tags(
            tags_p, 10, 10
        )
        assert (
            is_g is False
            and crs_s is not None
            and "+proj=" in crs_s
            and nd == -999.0
            and aff is not None
        )
        assert ext[1] > ext[0]

    # ModelTransformationTag rotated & skewed error & degenerate error
    tags_rot = {
        34264: [
            1.0,
            0.2,
            0.0,
            10.0,
            0.1,
            -1.0,
            0.0,
            20.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    }
    _, _, _, _, _, _, aff_r, is_rot = _extract_geotiff_meta_from_tags(tags_rot, 5, 5)
    assert is_rot is True and aff_r is not None
    assert _affine_corners_extent(aff_r, 5, 5)[1] > 10.0
    with pytest.raises(ValueError, match="3D skewed"):
        _extract_geotiff_meta_from_tags(
            {34264: [1.0, 0.0, 0.5, 0.0, 0.0, -1.0, 0.0, 0.0] + [0.0] * 8}, 5, 5
        )
    with pytest.raises(ValueError, match="Degenerate"):
        _extract_geotiff_meta_from_tags({34264: [0.0] * 16}, 5, 5)
    with pytest.raises(ValueError, match="Truncated GeoKeyDirectoryTag"):
        _extract_geotiff_meta_from_tags({34735: [1, 1]}, 5, 5)


def test_geo_io_metadata_xarray_detection() -> None:
    xr = pytest.importorskip("xarray")

    # 2D (lon, lat) transposed + descending lon + ascending lat + CF nodata
    da2 = xr.DataArray(
        np.arange(12.0).reshape(4, 3),
        dims=("lon", "lat"),
        coords={"lon": [30.0, 20.0, 10.0, 0.0], "lat": [10.0, 20.0, 30.0]},
        attrs={"_FillValue": -9999.0},
    )
    meta2 = detect_xarray_geo_metadata(da2)
    assert meta2["data"].shape == (3, 4)
    assert meta2["nodata"] == -9999.0
    assert meta2["is_geographic"] is True

    # 3D (band, lat, lon) RGB DataArray + rotated affine
    da3 = xr.DataArray(
        np.zeros((3, 4, 5), dtype=np.uint8),
        dims=("band", "y", "x"),
        coords={"y": [10.0, 20.0, 30.0, 40.0], "x": [0.0, 1.0, 2.0, 3.0, 4.0]},
    )
    meta3 = detect_xarray_geo_metadata(da3, affine=[0.0, 1.0, 0.2, 40.0, 0.1, -1.0])
    assert meta3["data"].shape == (4, 5, 3) and meta3["is_rotated"] is True

    with pytest.raises(TypeError, match="xarray.DataArray"):
        detect_xarray_geo_metadata(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="2D"):
        detect_xarray_geo_metadata(
            xr.DataArray(np.zeros((2, 2, 2, 2)), dims=("a", "b", "c", "d"))
        )
    with pytest.raises(ValueError, match="3- or 4-channel"):
        detect_xarray_geo_metadata(
            xr.DataArray(np.zeros((5, 5, 5)), dims=("a", "b", "c"))
        )


def test_geo_io_crs_antimeridian_natural_earth_and_geoparquet(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    # CRS parsing, CF ellipsoid status, unwrap, axis roles, PROJJSON dicts
    assert (
        _detect_axis_role(
            "custom_x", type("C", (), {"attrs": {"units": "degrees_east"}})()
        )
        == "lon"
    )
    assert (
        _detect_axis_role(
            "custom_y", type("C", (), {"attrs": {"units": "degrees_north"}})()
        )
        == "lat"
    )
    assert _unwrap_lon_centers(
        np.array([178.0, 179.0, -179.0, -178.0])
    ).tolist() == pytest.approx([178.0, 179.0, 181.0, 182.0])
    assert _centers_to_extent_1d(np.array([10.0])) == (9.5, 10.5)
    with pytest.raises(ValueError, match="finite"):
        _unwrap_lon_centers(np.array([0.0, np.nan]))

    assert _cf_ellipsoid_status({"earth_radius": 6378137.0}) == "wgs84_sphere"
    assert _cf_ellipsoid_status({"earth_radius": 6371000.0}) == "other"
    assert (
        _cf_ellipsoid_status(
            {"semi_major_axis": 6378137.0, "inverse_flattening": 298.257223563}
        )
        == "wgs84"
    )
    assert (
        _cf_ellipsoid_status(
            {"semi_major_axis": 6378137.0, "semi_minor_axis": 6378137.0}
        )
        == "wgs84_sphere"
    )
    assert _cf_ellipsoid_status({"reference_ellipsoid_name": "Clarke 1866"}) == "other"
    assert _cf_ellipsoid_status({"horizontal_datum_name": "WGS84"}) == "wgs84"

    assert _extract_cf_crs_from_attrs({"epsg_code": 4326}) == "EPSG:4326"
    assert (
        _extract_cf_crs_from_attrs({"grid_mapping_name": "latitude_longitude"})
        == "EPSG:4326"
    )
    assert (
        _extract_cf_crs_from_attrs(
            {
                "grid_mapping_name": "transverse_mercator",
                "longitude_of_central_meridian": 3.0,
                "latitude_of_projection_origin": 0.0,
                "scale_factor_at_central_meridian": 0.9996,
                "false_easting": 500000.0,
                "false_northing": 0.0,
            }
        )
        == "EPSG:32631"
    )
    assert "+proj=stere" in str(
        _extract_cf_crs_from_attrs(
            {
                "grid_mapping_name": "polar_stereographic",
                "latitude_of_projection_origin": 90.0,
                "straight_vertical_longitude_from_pole": -45.0,
                "standard_parallel": 70.0,
            }
        )
    )
    assert (
        _extract_cf_crs_from_attrs(
            {"grid_mapping_name": "mercator", "earth_radius": 6378137.0}
        )
        == "EPSG:3857"
    )

    assert _is_geographic_crs({"type": "GeographicCRS", "name": "WGS 84"}) is True
    assert (
        _is_geographic_crs(
            {"type": "ProjectedCRS", "id": {"authority": "EPSG", "code": 32631}}
        )
        is False
    )
    assert _is_geographic_crs({"id": {"authority": "OGC", "code": "CRS84"}}) is True
    assert _is_geographic_crs("+proj=longlat +datum=WGS84") is True
    assert _is_geographic_crs('GEOGCS["WGS 84"]') is True
    assert _is_geographic_crs('PROJCS["UTM"]') is False
    assert (
        _format_crs_label({"grid_mapping_name": "lambert_conformal_conic"})
        == "CF:lambert_conformal_conic"
    )
    assert _format_crs_label({"id": {"authority": "EPSG", "code": 3857}}) == "EPSG:3857"
    assert (
        _crs_to_parseable_str({"id": {"authority": "EPSG", "code": 3857}})
        == "EPSG:3857"
    )
    assert parse_builtin_crs("EPSG:3857") is not None

    # Antimeridian polygon & polyline splitting
    ring = [
        (175.0, -10.0),
        (-175.0, -10.0),
        (-175.0, 10.0),
        (175.0, 10.0),
        (175.0, -10.0),
    ]
    split_polys = split_antimeridian_polygon(ring)
    assert len(split_polys) >= 2
    split_lines = split_antimeridian_polyline([(170.0, 0.0), (-170.0, 5.0)])
    assert len(split_lines) >= 2

    # Built-in pure-Rust reprojection (EPSG:3857 -> WGS84) & malformed EPSG error
    lons, lats = reproject_coords_to_wgs84(
        [0.0, 111319.49], [0.0, 111325.14], "EPSG:3857"
    )
    assert lons[0] == pytest.approx(0.0, abs=1e-4) and lats[1] == pytest.approx(
        1.0, abs=1e-2
    )
    with pytest.raises(ValueError, match="identical lengths"):
        reproject_coords_to_wgs84([0.0], [0.0, 1.0], "EPSG:3857")
    with pytest.raises(ValueError, match="invalid EPSG"):
        _reject_malformed_epsg_str("EPSG:4326.1", context="test")
    assert "pyproj" in str(_unsupported_crs_error("EPSG:2154"))

    fc_proj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "GeometryCollection",
                    "geometries": [{"type": "Point", "coordinates": [0.0, 0.0]}],
                },
                "properties": {"name": "origin"},
            },
        ],
    }
    fc_wgs = reproject_geojson_to_wgs84(fc_proj, "EPSG:3857")
    assert fc_wgs["features"][0]["geometry"]["geometries"][0][
        "coordinates"
    ] == pytest.approx([0.0, 0.0], abs=1e-5)

    # GeoParquet roundtrip (WKB binary + projected CRS + missing file error)
    wkb_pt = struct.pack("<BIdd", 1, 1, 0.0, 0.0)
    gpq = tmp_path / "pts.geoparquet"
    pq.write_table(pa.table({"site": ["A", "B"], "geometry": [wkb_pt, None]}), gpq)
    fc_gpq = read_geoparquet(gpq, crs="EPSG:3857")
    assert (
        len(fc_gpq["features"]) == 1
        and fc_gpq["features"][0]["properties"]["site"] == "A"
    )
    with pytest.raises(FileNotFoundError):
        read_geoparquet(tmp_path / "does_not_exist.parquet")

    # TopoJSON load from dict/file & Natural Earth offline cache roundtrip
    topo = {
        "type": "Topology",
        "arcs": [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 0.0]]],
        "objects": {
            "box": {
                "type": "GeometryCollection",
                "geometries": [
                    {"type": "Polygon", "arcs": [[0]], "properties": {"k": 1}}
                ],
            }
        },
    }
    fc_topo = load_topojson(topo, object_name="box")
    assert len(fc_topo["features"]) == 1
    topo_file = tmp_path / "box.topojson"
    topo_file.write_text(
        '{"type":"Topology","arcs":[[[0,0],[1,0]]],"objects":{"l":{"type":"GeometryCollection","geometries":[{"type":"LineString","arcs":[0]}]}}}',
        encoding="utf-8",
    )
    assert len(load_topojson(topo_file)["features"]) == 1
    with pytest.raises(TypeError, match="Unsupported TopoJSON"):
        load_topojson(123)  # type: ignore[arg-type]

    assert natural_earth_cache_dir().name
    cached_p = store_natural_earth_cache(
        "50m",
        "coastlines",
        '{"type":"FeatureCollection","features":[]}',
        cache_dir=tmp_path,
    )
    assert cached_p.exists()
    ne_info = load_natural_earth("coast", "medium", cache_dir=tmp_path, download=False)
    assert isinstance(ne_info, dict)
    ne_c = load_natural_earth("country", "low", cache_dir=tmp_path)
    assert isinstance(ne_c, dict)


def test_geo_io_warp_pyproj_scalar_and_rgb() -> None:
    pytest.importorskip("pyproj")

    # Exotic projected CRS (EPSG:2154 Lambert-93 France) scalar bilinear & nearest + RGB float/uint8 nodata
    arr2d = np.linspace(10.0, 50.0, 64, dtype=np.float64).reshape(8, 8)
    arr2d[0, 0] = -9999.0
    extent_2154 = (600000.0, 700000.0, 6800000.0, 6900000.0)

    w_bilin, ext_w = warp_raster_to_wgs84_pyproj(
        arr2d,
        crs="EPSG:2154",
        extent=extent_2154,
        interp="bilinear",
        nodata=-9999.0,
        out_shape=(32, 32),
    )
    assert w_bilin.shape == (32, 32) and np.isfinite(w_bilin).any()
    assert -5.0 < ext_w[0] < ext_w[1] < 10.0

    w_near, _ = warp_raster_to_wgs84_pyproj(
        arr2d, crs="EPSG:2154", extent=extent_2154, interp="nearest", nodata=-9999.0
    )
    assert w_near.shape == (32, 32) and np.isfinite(w_near).any()

    # 3D RGB uint8 & float with nodata sequence and scalar nodata (bilinear & nearest)
    rgb_u8 = np.full((8, 8, 3), 120, dtype=np.uint8)
    rgb_u8[0, 0] = [0, 0, 0]
    w_rgb_b, _ = warp_raster_to_wgs84_pyproj(
        rgb_u8,
        crs="EPSG:2154",
        extent=extent_2154,
        interp="bilinear",
        nodata=(0, 0, 0),  # type: ignore[arg-type]
    )
    assert w_rgb_b.shape == (32, 32, 4) and w_rgb_b.dtype == np.uint8

    rgb_f = np.full((8, 8, 4), 0.5, dtype=np.float32)
    w_rgb_n, _ = warp_raster_to_wgs84_pyproj(
        rgb_f, crs="EPSG:2154", extent=extent_2154, interp="nearest", nodata=0.0
    )
    assert w_rgb_n.shape == (32, 32, 4) and w_rgb_n[:, :, 3].max() > 0

    # Validation errors on affine / extent / nodata length
    with pytest.raises(ValueError, match="requires `extent` or `affine`"):
        warp_raster_to_wgs84_pyproj(arr2d, crs="EPSG:2154")
    with pytest.raises(ValueError, match="Degenerate affine"):
        warp_raster_to_wgs84_pyproj(
            arr2d, crs="EPSG:2154", affine=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
    with pytest.raises(ValueError, match="3 or 4 values"):
        warp_raster_to_wgs84_pyproj(
            rgb_u8, crs="EPSG:2154", extent=extent_2154, nodata=(0, 0)
        )  # type: ignore[arg-type]

    # Single-point pyproj reprojection + PROJJSON fallback id
    lons_p, lats_p = reproject_coords_to_wgs84(
        [650000.0], [6850000.0], {"id": {"authority": "EPSG", "code": 2154}}
    )
    assert 1.0 < lons_p[0] < 4.0 and 48.0 < lats_p[0] < 50.0
