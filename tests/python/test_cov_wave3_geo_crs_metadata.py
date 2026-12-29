"""Wave 3 behavioral tests for _geo_io_crs, _geo_io_metadata, and _geo_io_geotiff."""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from plotato._geo_io_crs import (
    _cf_ellipsoid_status,
    _coord_1d_values,
    _crs_to_parseable_str,
    _detect_cf_crs,
    _extract_cf_crs_from_attrs,
    _finite_float_attr,
    _format_crs_label,
    _is_geographic_crs,
    _unwrap_lon_centers,
    parse_builtin_crs,
)
from plotato._geo_io_geotiff import load_geotiff, load_geotiff_rust
from plotato._geo_io_metadata import (
    _extract_geotiff_meta_from_tags,
    _read_tiff_ifd_tags,
    detect_xarray_geo_metadata,
)


@pytest.fixture(autouse=True)
def _restore_current_figure():
    """Preserve plotato.figure._CURRENT_FIGURE identity across every test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_geo_io_crs_ellipsoids_cf_projjson_and_crs_objects() -> None:
    """_geo_io_crs classifies ellipsoids, CF mappings, PROJJSON dicts, and derived/rotated CRS."""
    assert _coord_1d_values(np.array([1.0])) is None
    assert _coord_1d_values(np.array(["a", "b"])) is None
    np.testing.assert_allclose(_unwrap_lon_centers(np.array([15.0])), [15.0])
    np.testing.assert_allclose(
        _unwrap_lon_centers(np.array([-179.0, 179.0])), [-179.0, -181.0]
    )
    assert np.isnan(_finite_float_attr({"a": "not-a-float"}, "a"))

    # Ellipsoid status edge cases
    assert _cf_ellipsoid_status({"semi_major_axis": "bad"}) == "other"
    assert _cf_ellipsoid_status({"semi_major_axis": 6_370_000.0}) == "other"
    assert (
        _cf_ellipsoid_status(
            {"semi_major_axis": 6_378_137.0, "semi_minor_axis": 6_350_000.0}
        )
        == "other"
    )
    assert _cf_ellipsoid_status({"semi_minor_axis": 6_356_752.0}) == "other"

    # CF CRS extraction: non-WGS84 lat/lon -> dict, non-UTM tmerc -> dict, bare gm_name -> str
    latlon_other = {
        "grid_mapping_name": "latitude_longitude",
        "earth_radius": 6_371_000.0,
    }
    assert isinstance(_extract_cf_crs_from_attrs(latlon_other), dict)
    tmerc_non_utm = {
        "grid_mapping_name": "transverse_mercator",
        "longitude_of_central_meridian": 10.0,
        "scale_factor_at_central_meridian": 1.0,
    }
    assert isinstance(_extract_cf_crs_from_attrs(tmerc_non_utm), dict)
    assert (
        _extract_cf_crs_from_attrs({"grid_mapping_name": "albers_conical_equal_area"})
        == "albers_conical_equal_area"
    )

    # _detect_cf_crs from scalar spatial_ref coordinate value and failing rio accessor
    class _FailRio:
        @property
        def crs(self):
            raise RuntimeError("rio fail")

    da_scalar_ref = SimpleNamespace(
        rio=_FailRio(),
        attrs={},
        coords={
            "spatial_ref": SimpleNamespace(attrs={}, values=np.array("EPSG:32632"))
        },
    )
    assert _detect_cf_crs(da_scalar_ref) == "EPSG:32632"

    # _is_geographic_crs on CRS objects (derived/rotated/raising), PROJJSON, and PROJ4/WKT strings
    rot_crs = SimpleNamespace(
        is_geographic=True,
        is_derived=False,
        to_wkt=lambda: "GEOGCRS[DERIVINGCONVERSION[pole rotation]]",
    )
    assert _is_geographic_crs(rot_crs) is False
    bad_crs = SimpleNamespace(
        is_geographic=True,
        to_wkt=lambda: (_ for _ in ()).throw(RuntimeError("wkt err")),
    )
    assert _is_geographic_crs(bad_crs) is False
    assert _is_geographic_crs({"base_crs": {"name": "WGS 84"}}) is False
    assert _is_geographic_crs({"id": {"authority": "EPSG", "code": "not-int"}}) is False
    assert _is_geographic_crs({"name": "WGS 84 (CRS84)"}) is True
    assert _is_geographic_crs({"name": "Custom Local"}) is False
    assert _is_geographic_crs("") is True
    assert _is_geographic_crs("+proj=ob_tran +o_proj=longlat") is False
    assert _is_geographic_crs("GEOGCRS[rotated_sphere]") is False

    # _format_crs_label and _crs_to_parseable_str
    assert _format_crs_label({"name": "WGS 84"}) == "WGS 84"
    assert _crs_to_parseable_str(None) is None
    assert _crs_to_parseable_str({"deriving_conversion": {}}) is None
    assert (
        _crs_to_parseable_str({"id": {"authority": "OGC", "code": "CRS84"}}) == "CRS:84"
    )
    assert (
        _crs_to_parseable_str(
            {"id": {"authority": "EPSG", "code": "bad"}, "name": "WGS84"}
        )
        == "WGS84"
    )
    assert _crs_to_parseable_str({"unknown": 1}) is None

    derived_proj = SimpleNamespace(
        is_derived=True,
        is_projected=True,
        to_wkt=lambda: "PROJCRS[DERIVINGCONVERSION[x]]",
    )
    assert _crs_to_parseable_str(derived_proj) is None
    epsg_obj = SimpleNamespace(to_epsg=lambda: 3857)
    assert _crs_to_parseable_str(epsg_obj) == "EPSG:3857"
    assert parse_builtin_crs(epsg_obj) == "EPSG:3857"


def test_geo_io_metadata_xarray_duck_and_tiff_tags() -> None:
    """detect_xarray_geo_metadata and TIFF tag parsers handle 2D/3D dims, rotated rio, and GeoKeys."""
    # 2D duck DataArray with unnamed dims -> defaults to (0, 1) and global extent
    da_plain = SimpleNamespace(
        dims=("row", "col"),
        coords={},
        attrs={"_FillValue": "not-a-number"},
        encoding={},
        values=np.arange(12.0).reshape(3, 4),
    )
    meta = detect_xarray_geo_metadata(da_plain)
    assert meta["extent"] == (-180.0, 180.0, -90.0, 90.0)
    assert meta["nodata"] is None

    # 2D with only lon dim recognized
    da_lon_only = SimpleNamespace(
        dims=("x", "row"),
        coords={"x": np.array([0.0, 10.0, 20.0])},
        attrs={},
        encoding={},
        values=np.arange(6.0).reshape(3, 2),
    )
    meta_lo = detect_xarray_geo_metadata(da_lon_only)
    assert meta_lo["data"].shape == (2, 3)

    # 3D (band, row, col) and (row, col, band) RGB duck DataArrays + rotated rioxarray transform
    rio_rot = SimpleNamespace(
        crs="EPSG:32631",
        transform=lambda: SimpleNamespace(
            a=10.0, b=1.5, c=500000.0, d=-1.5, e=-10.0, f=5000000.0
        ),
        bounds=lambda: (_ for _ in ()).throw(RuntimeError("bounds err")),
        nodata="bad-nd",
    )
    da_rgb = SimpleNamespace(
        dims=("channel_x", "r", "c"),
        coords={},
        attrs={},
        encoding={},
        rio=rio_rot,
        values=np.zeros((3, 4, 5), dtype=np.uint8),
    )
    meta_rgb = detect_xarray_geo_metadata(da_rgb)
    assert meta_rgb["data"].shape == (4, 5, 3)
    assert meta_rgb["is_rotated"] is True
    assert meta_rgb["affine"] == [500000.0, 10.0, 1.5, 5000000.0, -1.5, -10.0]

    # _read_tiff_ifd_tags: IFD past EOF, unknown tag type skipped, RATIONAL tag (type 5)
    bad_ifd = b"II" + struct.pack("<HI", 42, 999)
    with pytest.raises(ValueError, match="IFD offset"):
        _read_tiff_ifd_tags(bad_ifd)

    # Build valid classic TIFF header + 2 IFD entries: unknown type 99 + RATIONAL tag 282 (XResolution = 300/1)
    rat_offset = 8 + 2 + 2 * 12 + 4
    tiff_bytes = (
        b"II"
        + struct.pack("<HI", 42, 8)
        + struct.pack("<H", 2)
        + struct.pack("<HHII", 9999, 99, 1, 0)
        + struct.pack("<HHII", 282, 5, 1, rat_offset)
        + struct.pack("<I", 0)
        + struct.pack("<II", 300, 1)
    )
    parsed_tags = _read_tiff_ifd_tags(tiff_bytes)
    assert parsed_tags[282] == pytest.approx(300.0)

    # _extract_geotiff_meta_from_tags: truncated geokeys, ASCII citations (3073/2049), ModelType=3,
    # pixel_is_point, non-rotated ModelTransformationTag, invalid GDAL_NODATA
    with pytest.raises(ValueError, match="Truncated GeoKeyDirectoryTag"):
        _extract_geotiff_meta_from_tags({34735: [1, 1, 0, 5, 1024, 0, 1, 2]}, 10, 10)

    tags_cit = {
        34735: [
            1,
            1,
            0,
            4,
            1024,
            0,
            1,
            1,  # ModelType=1 (Projected)
            1025,
            0,
            1,
            2,  # RasterPixelIsPoint
            3073,
            34737,
            10,
            0,  # PCSCitationGeoKey
            2049,
            34737,
            6,
            11,  # GeogCitationGeoKey
        ],
        34737: "CustomProj|WGS84|",
        33550: [2.0, 2.0, 0.0],
        33922: [0.0, 0.0, 0.0, 100.0, 200.0, 0.0],
        42113: "not-a-float",
    }
    ext, crs_c, nd_c, is_geo_c, fx, fy, aff, is_rot = _extract_geotiff_meta_from_tags(
        tags_cit, 10, 5
    )
    assert crs_c == "CustomProj" and is_geo_c is False and nd_c is None
    assert ext == (99.0, 119.0, 191.0, 201.0) and is_rot is False

    # ModelType=3 (geocentric) + non-rotated ModelTransformationTag (34264)
    tags_m3 = {
        34735: [1, 1, 0, 1, 1024, 0, 1, 3],
        34264: [
            2.0,
            0.0,
            0.0,
            10.0,
            0.0,
            -3.0,
            0.0,
            40.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
    }
    ext3, crs3, _, is_geo3, _, _, _, is_rot3 = _extract_geotiff_meta_from_tags(
        tags_m3, 5, 4
    )
    assert "ModelType=3" in (crs3 or "") and is_geo3 is False and is_rot3 is False
    assert ext3 == (10.0, 20.0, 28.0, 40.0)


def test_geo_io_geotiff_pillow_compressed_fallback_and_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_geotiff handles missing files, native rust_geotiff, and Pillow fallback without importing rasterio."""
    import sys

    missing = tmp_path / "does_not_exist.tif"
    with pytest.raises(FileNotFoundError, match="GeoTIFF file not found"):
        load_geotiff(missing, prefer_rasterio=False)
    with pytest.raises(FileNotFoundError, match="GeoTIFF file not found"):
        load_geotiff_rust(missing)

    # Save an LZW-compressed RGB TIFF via Pillow
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[:, :, 0] = 180
    rgb[:, :, 1] = 90
    tif_path = tmp_path / "compressed_rgb.tif"
    Image.fromarray(rgb, mode="RGB").save(tif_path, compression="tiff_lzw")

    # Block rasterio import so cold rasterio never leaks GDAL_CURL_CA_BUNDLE / PROJ_CURL_CA_BUNDLE
    monkeypatch.setitem(sys.modules, "rasterio", None)

    # First confirm native pure-Rust decoder handles compressed TIFF when rasterio is disabled
    arr_rust, extent_rust, meta_rust = load_geotiff(
        tif_path, band=1, prefer_rasterio=False, prefer_rust=False
    )
    assert arr_rust.shape == (6, 8)
    assert float(arr_rust[0, 0]) == pytest.approx(180.0)
    assert len(extent_rust) == 4
    assert meta_rust["reader"] == "rust_geotiff"

    # Simulate native Rust decoder failure -> must fall back cleanly to pillow+geotiff_tags
    monkeypatch.setattr(
        "plotato._plotato.read_geotiff_rust",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError("simulated rust decoder error")
        ),
    )
    arr_pil, extent_pil, meta_pil = load_geotiff(
        tif_path, band=1, prefer_rasterio=False, prefer_rust=False
    )
    assert meta_pil["reader"] == "pillow+geotiff_tags"
    assert arr_pil.shape == (6, 8)
    assert float(arr_pil[0, 0]) == pytest.approx(180.0)
    assert len(extent_pil) == 4
