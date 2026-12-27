"""Comprehensive tests for Feature #6: Geospatial Raster Reprojection & Vector Overlays."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
from PIL import Image

import plotato as plt
from plotato.geo_io import (
    detect_xarray_geo_metadata,
    load_geo_vector,
    load_geoparquet,
    load_geotiff,
    load_shapefile,
    parse_wkb,
)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic binary fixture builders (pure Python — zero external GIS writers!)
# ─────────────────────────────────────────────────────────────────────────────


def _write_synthetic_geotiff(
    path: Path,
    arr_f32: np.ndarray,
    *,
    lon_min: float = -180.0,
    lon_max: float = 180.0,
    lat_min: float = -90.0,
    lat_max: float = 90.0,
    epsg: int = 4326,
    nodata: float = -9999.0,
) -> Path:
    """Write a standards-compliant classic little-endian float32 GeoTIFF."""
    arr = np.ascontiguousarray(arr_f32, dtype="<f4")
    height, width = arr.shape
    pixel_bytes = arr.tobytes()

    scale_x = (lon_max - lon_min) / width
    scale_y = (lat_max - lat_min) / height

    # Payload blocks appended after IFD
    scale_bytes = struct.pack("<3d", scale_x, scale_y, 0.0)
    tie_bytes = struct.pack("<6d", 0.0, 0.0, 0.0, lon_min, lat_max, 0.0)
    geokeys_bytes = struct.pack(
        "<12H",
        1,
        1,
        0,
        2,  # Header: KeyDirectoryVersion=1, KeyRevision=1.0, NumberOfKeys=2
        1024,
        0,
        1,
        2,  # GTModelTypeGeoKey = ModelTypeGeographic (2)
        2048,
        0,
        1,
        epsg,  # GeographicTypeGeoKey = EPSG:4326
    )
    nodata_bytes = f"{nodata}\x00".encode("ascii")

    # 13 IFD tags sorted in ascending tag order
    n_tags = 13
    ifd_offset = 8
    after_ifd = ifd_offset + 2 + n_tags * 12 + 4

    off_pixels = after_ifd
    off_scale = off_pixels + len(pixel_bytes)
    off_tie = off_scale + len(scale_bytes)
    off_geokeys = off_tie + len(tie_bytes)
    off_nodata = off_geokeys + len(geokeys_bytes)

    def _entry(tag: int, ttype: int, count: int, val_or_off: int) -> bytes:
        return struct.pack("<HHII", tag, ttype, count, val_or_off)

    entries = [
        _entry(256, 4, 1, width),  # ImageWidth (LONG)
        _entry(257, 4, 1, height),  # ImageLength (LONG)
        _entry(258, 3, 1, 32),  # BitsPerSample (SHORT)
        _entry(259, 3, 1, 1),  # Compression = None
        _entry(262, 3, 1, 1),  # PhotometricInterpretation = BlackIsZero
        _entry(273, 4, 1, off_pixels),  # StripOffsets
        _entry(277, 3, 1, 1),  # SamplesPerPixel = 1
        _entry(278, 4, 1, height),  # RowsPerStrip
        _entry(279, 4, 1, len(pixel_bytes)),  # StripByteCounts
        _entry(339, 3, 1, 3),  # SampleFormat = IEEE float (3)
        _entry(33550, 12, 3, off_scale),  # ModelPixelScaleTag (DOUBLE)
        _entry(33922, 12, 6, off_tie),  # ModelTiepointTag (DOUBLE)
        _entry(34735, 3, 12, off_geokeys),  # GeoKeyDirectoryTag (SHORT)
    ]
    # Add GDAL_NODATA tag (42113)
    entries.append(_entry(42113, 2, len(nodata_bytes), off_nodata))
    n_tags = len(entries)
    after_ifd = ifd_offset + 2 + n_tags * 12 + 4
    delta = after_ifd - off_pixels
    if delta != 0:
        off_pixels += delta
        off_scale += delta
        off_tie += delta
        off_geokeys += delta
        off_nodata += delta
        entries = [
            _entry(256, 4, 1, width),
            _entry(257, 4, 1, height),
            _entry(258, 3, 1, 32),
            _entry(259, 3, 1, 1),
            _entry(262, 3, 1, 1),
            _entry(273, 4, 1, off_pixels),
            _entry(277, 3, 1, 1),
            _entry(278, 4, 1, height),
            _entry(279, 4, 1, len(pixel_bytes)),
            _entry(339, 3, 1, 3),
            _entry(33550, 12, 3, off_scale),
            _entry(33922, 12, 6, off_tie),
            _entry(34735, 3, 12, off_geokeys),
            _entry(42113, 2, len(nodata_bytes), off_nodata),
        ]

    header = b"II" + struct.pack("<HI", 42, ifd_offset)
    ifd = struct.pack("<H", n_tags) + b"".join(entries) + struct.pack("<I", 0)
    path.write_bytes(
        header
        + ifd
        + pixel_bytes
        + scale_bytes
        + tie_bytes
        + geokeys_bytes
        + nodata_bytes
    )
    return path


def _write_synthetic_shapefile(base_path: Path) -> Path:
    """Write a minimal valid ESRI Polygon Shapefile (.shp + .dbf) in pure Python."""
    # Two clockwise exterior rings (ESRI Polygon convention)
    polys = [
        [(-10.0, 35.0), (-10.0, 55.0), (20.0, 55.0), (20.0, 35.0), (-10.0, 35.0)],
        [(25.0, 35.0), (25.0, 55.0), (55.0, 55.0), (55.0, 35.0), (25.0, 35.0)],
    ]
    records_bytes = bytearray()
    for idx, ring in enumerate(polys, start=1):
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        content = bytearray()
        content.extend(struct.pack("<i", 5))  # Polygon
        content.extend(struct.pack("<4d", min(xs), min(ys), max(xs), max(ys)))
        content.extend(struct.pack("<ii", 1, len(ring)))
        content.extend(struct.pack("<i", 0))
        for x, y in ring:
            content.extend(struct.pack("<dd", x, y))
        records_bytes.extend(struct.pack(">ii", idx, len(content) // 2))
        records_bytes.extend(content)

    total_words = (100 + len(records_bytes)) // 2
    shp_header = bytearray(100)
    struct.pack_into(">i", shp_header, 0, 9994)
    struct.pack_into(">i", shp_header, 24, total_words)
    struct.pack_into("<ii", shp_header, 28, 1000, 5)
    struct.pack_into("<4d", shp_header, 36, -10.0, 35.0, 55.0, 55.0)
    shp_path = base_path.with_suffix(".shp")
    shp_path.write_bytes(bytes(shp_header) + bytes(records_bytes))

    # Sibling .dbf with columns NAME (C, 10) and SCORE (N, 8, 2)
    dbf_header = bytearray(32)
    dbf_header[0] = 3
    struct.pack_into("<IHH", dbf_header, 4, 2, 32 + 64 + 1, 1 + 10 + 8)

    def _field_desc(name: str, ftype: str, flen: int, fdec: int) -> bytes:
        b = bytearray(32)
        nb = name.encode("ascii")[:11]
        b[: len(nb)] = nb
        b[11] = ord(ftype)
        b[16] = flen
        b[17] = fdec
        return bytes(b)

    f1 = _field_desc("NAME", "C", 10, 0)
    f2 = _field_desc("SCORE", "N", 8, 2)
    rec1 = b" " + f"{'West':<10}".encode("ascii") + f"{25.50:>8.2f}".encode("ascii")
    rec2 = b" " + f"{'East':<10}".encode("ascii") + f"{82.75:>8.2f}".encode("ascii")
    dbf_path = base_path.with_suffix(".dbf")
    dbf_path.write_bytes(bytes(dbf_header) + f1 + f2 + b"\r" + rec1 + rec2 + b"\x1a")
    return shp_path


def _wkb_point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _wkb_linestring(pts: list[tuple[float, float]]) -> bytes:
    out = bytearray(struct.pack("<BII", 1, 2, len(pts)))
    for x, y in pts:
        out.extend(struct.pack("<dd", x, y))
    return bytes(out)


def _wkb_polygon(rings: list[list[tuple[float, float]]]) -> bytes:
    out = bytearray(struct.pack("<BII", 1, 3, len(rings)))
    for ring in rings:
        out.extend(struct.pack("<I", len(ring)))
        for x, y in ring:
            out.extend(struct.pack("<dd", x, y))
    return bytes(out)


def _write_synthetic_geoparquet(path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    poly1 = _wkb_polygon(
        [[(-80.0, 20.0), (-50.0, 20.0), (-50.0, 45.0), (-80.0, 45.0), (-80.0, 20.0)]]
    )
    poly2 = _wkb_polygon(
        [[(10.0, -30.0), (40.0, -30.0), (40.0, 0.0), (10.0, 0.0), (10.0, -30.0)]]
    )
    line1 = _wkb_linestring([(-100.0, 10.0), (-20.0, 40.0), (40.0, 50.0)])
    pt1 = _wkb_point(139.69, 35.69)

    geo_meta = {
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {"geometry": {"encoding": "WKB", "geometry_types": []}},
    }
    schema = pa.schema(
        [
            pa.field("name", pa.string()),
            pa.field("score", pa.float64()),
            pa.field("geometry", pa.binary()),
        ],
        metadata={b"geo": json.dumps(geo_meta).encode("utf-8")},
    )
    table = pa.table(
        {
            "name": ["RegionA", "RegionB", "Track1", "Tokyo"],
            "score": [15.0, 85.0, 50.0, 95.0],
            "geometry": [poly1, poly2, line1, pt1],
        },
        schema=schema,
    )
    pq.write_table(table, path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Part A + B: ax.geo_raster across projections, xarray, GeoTIFF, RGBA
# ─────────────────────────────────────────────────────────────────────────────


def _make_global_field(rows: int = 36, cols: int = 72) -> np.ndarray:
    lat = np.linspace(89.0, -89.0, rows)
    lon = np.linspace(-179.0, 179.0, cols)
    LON, LAT = np.meshgrid(lon, lat)
    return np.cos(np.deg2rad(LAT)) * np.cos(np.deg2rad(LON)) + 0.01 * LAT


@pytest.mark.parametrize(
    "proj",
    [
        "robinson",
        "mollweide",
        "orthographic",
        "plate_carree",
        "equal_earth",
        "natural_earth",
        "healpix",
        "spilhaus",
    ],
)
def test_geo_raster_across_projections_and_exports(proj: str) -> None:
    field = _make_global_field()
    fig, ax = plt.subplots(proj=proj, figsize=(5.0, 3.2), dpi=96)
    m = ax.geo_raster(
        field,
        extent=(-180.0, 180.0, -90.0, 90.0),
        cmap="Viridis",
        interp="bilinear",
        out_shape=(64, 128),
        colorbar=True,
    )
    assert m.vmin < m.vmax

    svg = fig.to_svg()
    assert '<image href="data:image/png;base64,' in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-") and len(pdf) > 1000

    png = fig.to_png(dpi=96, backend="cpu")
    assert png.startswith(b"\x89PNG") and len(png) > 1000


def test_geo_raster_orthographic_corners_are_transparent_not_black() -> None:
    field = np.full((36, 72), 0.75, dtype=np.float64)
    fig, ax = plt.subplots(proj="orthographic", figsize=(4.0, 4.0), dpi=96)
    ax.format(coast=False, grid=False, facecolor="#ffffff")
    ax.geo_raster(
        field,
        extent=(-180.0, 180.0, -90.0, 90.0),
        cmap="Plasma",
        vmin=0.0,
        vmax=1.0,
        out_shape=(80, 80),
    )
    png_bytes = fig.to_png(dpi=96, backend="cpu")
    img = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
    # All four corners of the image lie strictly outside the circular orthographic limb;
    # they must match the white background and NEVER be opaque black corners!
    h, w, _ = img.shape
    for r, c in [(2, 2), (2, w - 3), (h - 3, 2), (h - 3, w - 3)]:
        rgb = img[r, c, :3]
        assert np.all(rgb > 240), f"corner ({r}, {c}) had unexpected color {rgb}"


def test_geo_raster_lon_lat_0_360_nodata_and_rgba() -> None:
    lat = np.linspace(-85.0, 85.0, 36)  # ascending lat
    lon = np.linspace(0.0, 355.0, 72)  # [0, 360] convention
    LON, LAT = np.meshgrid(lon, lat)
    field = np.sin(np.deg2rad(LAT)) + 0.5 * np.cos(np.deg2rad(LON))
    field[10, 20] = -9999.0
    field[12, 22] = np.nan

    fig, axs = plt.subplots(1, 2, proj="robinson", figsize=(9.0, 3.6))
    m = axs[0].geo_raster(
        field,
        lon=lon,
        lat=lat,
        cmap="RdBu_r",
        interp="nearest",
        nodata=-9999.0,
        out_shape=(64, 128),
    )
    axs[0].colorbar(m, loc="b")

    # 3D RGB satellite raster
    rgb = np.zeros((24, 48, 3), dtype=np.uint8)
    rgb[:, :, 0] = 60
    rgb[:, :, 1] = 150
    rgb[:, :, 2] = 220
    axs[1].geo_raster(
        rgb,
        extent=(-180.0, 180.0, -90.0, 90.0),
        interp="bilinear",
        out_shape=(48, 96),
    )
    svg = fig.to_svg()
    assert svg.count('<image href="data:image/png;base64,') >= 2


def test_xarray_cf_grid_mapping_and_mock_rioxarray_autodetect() -> None:
    # 1. CF-convention spatial_ref + grid_mapping + ascending lat + _FillValue
    lats = np.linspace(-80.0, 80.0, 32)
    lons = np.linspace(-170.0, 170.0, 64)
    LON, LAT = np.meshgrid(lons, lats)
    vals = (LAT + 100.0) * 0.5 + 0.05 * LON
    vals[0, 0] = -9999.0  # South-West corner in ascending lat

    da = xr.DataArray(
        vals,
        dims=("latitude", "longitude"),
        coords={
            "latitude": (
                "latitude",
                lats,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "longitude": (
                "longitude",
                lons,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
            "spatial_ref": (
                (),
                0,
                {
                    "grid_mapping_name": "latitude_longitude",
                    "crs_wkt": 'GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]]',
                },
            ),
        },
        attrs={
            "long_name": "Surface Temperature",
            "units": "K",
            "grid_mapping": "spatial_ref",
            "_FillValue": -9999.0,
        },
    )

    meta = detect_xarray_geo_metadata(da)
    assert meta["nodata"] == -9999.0
    assert meta["is_geographic"] is True
    assert "4326" in (meta["crs"] or "")
    # Oriented north-up so row 0 is high latitude (+80 -> ~90) and last row is low (-80 -> ~10)
    assert meta["data"][0, 32] > meta["data"][-1, 32]
    assert meta["extent"][0] < -170.0 and meta["extent"][1] > 170.0
    assert meta["extent"][2] < -80.0 and meta["extent"][3] > 80.0

    # Render directly via ax.geo_raster(da)
    fig, ax = plt.subplots(proj="equal_earth", figsize=(5.2, 3.2))
    m = ax.geo_raster(da, cmap="Viridis", out_shape=(64, 128), colorbar=True)
    assert m.cbar_label and "Surface Temperature" in m.cbar_label
    assert '<image href="data:image/png;base64,' in fig.to_svg()

    # 2. Duck-typed rioxarray accessor detection
    class _FakeRio:
        crs = "EPSG:4326"
        nodata = -32768.0

        def bounds(self) -> tuple[float, float, float, float]:
            return (-20.0, 30.0, 40.0, 70.0)

    class _FakeRioDataArray:
        dims = ("y", "x")
        coords: dict[str, Any] = {}
        attrs: dict[str, Any] = {}
        encoding: dict[str, Any] = {}
        values = np.ones((10, 20), dtype=np.float64) * 5.0
        rio = _FakeRio()

    meta_rio = detect_xarray_geo_metadata(_FakeRioDataArray())
    assert meta_rio["crs"] == "EPSG:4326"
    assert meta_rio["extent"] == (-20.0, 40.0, 30.0, 70.0)
    assert meta_rio["nodata"] == -32768.0


def test_geotiff_pure_python_and_plot_roundtrip(tmp_path: Path) -> None:
    arr = np.arange(16 * 32, dtype=np.float32).reshape(16, 32)
    arr[3, 4] = -9999.0
    tif_path = _write_synthetic_geotiff(
        tmp_path / "synthetic.tif",
        arr,
        lon_min=-120.0,
        lon_max=60.0,
        lat_min=-40.0,
        lat_max=50.0,
        epsg=4326,
        nodata=-9999.0,
    )

    # Explicitly exercise pure-Python TIFF/GeoTIFF tag reader (bypassing rasterio)
    loaded, extent, meta = load_geotiff(tif_path, prefer_rasterio=False)
    assert meta["reader"] == "pure_python"
    assert meta["crs"] == "EPSG:4326"
    assert meta["nodata"] == -9999.0
    assert extent == pytest.approx((-120.0, 60.0, -40.0, 50.0))
    assert loaded.shape == (16, 32)
    assert loaded[3, 4] == pytest.approx(-9999.0)
    assert loaded[0, 1] == pytest.approx(1.0)

    # Plot GeoTIFF path directly on a Mollweide axes
    fig, ax = plt.subplots(proj="mollweide", figsize=(5.2, 3.2))
    m = ax.geo_raster(
        tif_path,
        cmap="Plasma",
        out_shape=(64, 128),
        prefer_rasterio=False,
        colorbar=True,
    )
    assert m.vmin >= 0.0
    assert '<image href="data:image/png;base64,' in fig.to_svg()


# ─────────────────────────────────────────────────────────────────────────────
# Part B: ax.geo_vector (GeoJSON, pure-Python .shp, GeoParquet WKB, __geo_interface__)
# ─────────────────────────────────────────────────────────────────────────────


def test_geo_vector_geojson_all_geometry_types_and_choropleth(tmp_path: Path) -> None:
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"val": 10.0},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[-20, 30], [10, 30], [10, 55], [-20, 55], [-20, 30]]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"val": 90.0},
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        [
                            [
                                [170, -25],
                                [-170, -25],
                                [-170, -10],
                                [170, -10],
                                [170, -25],
                            ]
                        ],
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"val": 50.0},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-74.0, 40.7], [-0.1, 51.5], [139.7, 35.7]],
                },
            },
            {
                "type": "Feature",
                "properties": {"val": 75.0},
                "geometry": {"type": "Point", "coordinates": [2.35, 48.85]},
            },
        ],
    }
    gj_path = tmp_path / "overlay.geojson"
    gj_path.write_text(json.dumps(fc), encoding="utf-8")

    fig, axs = plt.subplots(1, 2, proj="robinson", figsize=(9.5, 3.8))
    axs[0].basemap("minimal")
    m = axs[0].geo_vector(gj_path, column="val", cmap="Viridis", colorbar=True)
    assert m.vmin == pytest.approx(10.0)
    assert m.vmax == pytest.approx(90.0)

    axs[1].basemap("dark")
    ret = axs[1].geo_vector(
        fc,
        facecolor="#38bdf8",
        edgecolor="#f8fafc",
        linewidth=1.0,
        alpha=0.7,
        size=30.0,
    )
    assert ret is axs[1]

    svg = fig.to_svg()
    assert "<polygon" in svg or "<path" in svg
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")
    png = fig.to_png(dpi=96, backend="cpu")
    assert png.startswith(b"\x89PNG")


def test_geo_vector_pure_python_shapefile_reader(tmp_path: Path) -> None:
    shp_path = _write_synthetic_shapefile(tmp_path / "regions")
    fc = load_shapefile(shp_path)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 2
    assert fc["features"][0]["geometry"]["type"] == "Polygon"
    assert fc["features"][0]["properties"]["NAME"] == "West"
    assert fc["features"][0]["properties"]["SCORE"] == pytest.approx(25.5)
    assert fc["features"][1]["properties"]["NAME"] == "East"
    assert fc["features"][1]["properties"]["SCORE"] == pytest.approx(82.75)

    fig, ax = plt.subplots(proj="natural_earth", figsize=(5.2, 3.2))
    ax.basemap("minimal")
    m = ax.geo_vector(shp_path, column="SCORE", cmap="Plasma", colorbar=True)
    assert m.vmin == pytest.approx(25.5)
    assert m.vmax == pytest.approx(82.75)
    assert "<svg" in fig.to_svg()


def test_geo_vector_geoparquet_wkb_reader(tmp_path: Path) -> None:
    # Direct WKB parsing unit checks
    assert parse_wkb(_wkb_point(12.5, -34.25)) == {
        "type": "Point",
        "coordinates": [12.5, -34.25],
    }
    assert parse_wkb(_wkb_linestring([(0.0, 0.0), (10.0, 20.0)])) == {
        "type": "LineString",
        "coordinates": [[0.0, 0.0], [10.0, 20.0]],
    }

    pq_path = _write_synthetic_geoparquet(tmp_path / "world.geoparquet")
    fc = load_geoparquet(pq_path)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 4
    types = [f["geometry"]["type"] for f in fc["features"]]
    assert types == ["Polygon", "Polygon", "LineString", "Point"]
    assert fc["features"][3]["properties"]["name"] == "Tokyo"
    assert fc["features"][3]["properties"]["score"] == pytest.approx(95.0)

    fig, ax = plt.subplots(proj="robinson", figsize=(5.2, 3.2))
    ax.basemap("minimal")
    m = ax.geo_vector(pq_path, column="score", cmap="Viridis", colorbar=True)
    assert m.vmin == pytest.approx(15.0)
    assert m.vmax == pytest.approx(95.0)
    svg = fig.to_svg()
    assert "<svg" in svg
    assert fig.to_pdf().startswith(b"%PDF-")


def test_geo_vector_geo_interface_protocol() -> None:
    class _CustomGeoObj:
        @property
        def __geo_interface__(self) -> dict[str, Any]:
            return {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"metric": 42.0},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [-100, 25],
                                    [-75, 25],
                                    [-75, 45],
                                    [-100, 45],
                                    [-100, 25],
                                ]
                            ],
                        },
                    },
                    {
                        "type": "Feature",
                        "properties": {"metric": 84.0},
                        "geometry": {"type": "Point", "coordinates": [-87.6, 41.8]},
                    },
                ],
            }

    fc = load_geo_vector(_CustomGeoObj())
    assert len(fc["features"]) == 2

    fig, ax = plt.subplots(proj="orthographic", proj_kw={"lon_0": -90.0, "lat_0": 35.0})
    ax.basemap("minimal")
    m = ax.geo_vector(_CustomGeoObj(), column="metric", cmap="Magma", colorbar=True)
    assert m.vmin == pytest.approx(42.0)
    assert m.vmax == pytest.approx(84.0)
    assert "<svg" in fig.to_svg()


# ─────────────────────────────────────────────────────────────────────────────
# Audit Regression Tests (Bugs #1–#6)
# ─────────────────────────────────────────────────────────────────────────────


def _write_projected_or_rotated_geotiff(
    path: Path,
    *,
    projected_epsg: int | None = None,
    rotated_affine: bool = False,
) -> Path:
    arr = np.ones((8, 8), dtype="<f4")
    pixel_bytes = arr.tobytes()

    if projected_epsg is not None:
        geokeys_bytes = struct.pack(
            "<16H",
            1,
            1,
            0,
            3,
            1024,
            0,
            1,
            1,  # ModelTypeProjected
            2048,
            0,
            1,
            4326,  # Base Geographic CRS
            3072,
            0,
            1,
            projected_epsg,  # ProjectedCSTypeGeoKey (e.g. 32631 UTM 31N)
        )
    else:
        geokeys_bytes = struct.pack(
            "<12H",
            1,
            1,
            0,
            2,
            1024,
            0,
            1,
            2,  # ModelTypeGeographic
            2048,
            0,
            1,
            4326,
        )

    if rotated_affine:
        xform_bytes = struct.pack(
            "<16d",
            0.5,
            0.25,
            0.0,
            0.0,  # non-zero shear/rotation b=0.25
            -0.25,
            -0.5,
            0.0,
            10.0,  # non-zero shear/rotation d=-0.25
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )
        n_tags = 12
    else:
        scale_bytes = struct.pack("<3d", 1000.0, 1000.0, 0.0)
        tie_bytes = struct.pack("<6d", 0.0, 0.0, 0.0, 500000.0, 5500000.0, 0.0)
        n_tags = 13

    ifd_offset = 8
    after_ifd = ifd_offset + 2 + n_tags * 12 + 4
    off_pixels = after_ifd

    def _entry(tag: int, ttype: int, count: int, val_or_off: int) -> bytes:
        return struct.pack("<HHII", tag, ttype, count, val_or_off)

    entries = [
        _entry(256, 4, 1, 8),
        _entry(257, 4, 1, 8),
        _entry(258, 3, 1, 32),
        _entry(259, 3, 1, 1),
        _entry(262, 3, 1, 1),
        _entry(273, 4, 1, off_pixels),
        _entry(277, 3, 1, 1),
        _entry(278, 4, 1, 8),
        _entry(279, 4, 1, len(pixel_bytes)),
        _entry(339, 3, 1, 3),
    ]
    extra = bytearray(pixel_bytes)
    if rotated_affine:
        off_xform = off_pixels + len(extra)
        extra.extend(xform_bytes)
        off_gk = off_pixels + len(extra)
        extra.extend(geokeys_bytes)
        entries.append(_entry(34264, 12, 16, off_xform))
        entries.append(_entry(34735, 3, len(geokeys_bytes) // 2, off_gk))
    else:
        off_scale = off_pixels + len(extra)
        extra.extend(scale_bytes)
        off_tie = off_pixels + len(extra)
        extra.extend(tie_bytes)
        off_gk = off_pixels + len(extra)
        extra.extend(geokeys_bytes)
        entries.append(_entry(33550, 12, 3, off_scale))
        entries.append(_entry(33922, 12, 6, off_tie))
        entries.append(_entry(34735, 3, len(geokeys_bytes) // 2, off_gk))

    header = b"II" + struct.pack("<HI", 42, ifd_offset)
    ifd = struct.pack("<H", len(entries)) + b"".join(entries) + struct.pack("<I", 0)
    path.write_bytes(header + ifd + bytes(extra))
    return path


def test_projected_crs_and_rotated_tiff_rejected_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    real_import = builtins.__import__

    def _block_pyproj(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyproj" or name.startswith("pyproj."):
            raise ImportError("pyproj blocked for test")
        return real_import(name, *args, **kwargs)

    # 1. Built-in projected CRS (EPSG:32631, EPSG:2154, EPSG:5070) are detected as non-geographic,
    #    and exotic projected CRS (EPSG:2056 Swiss Oblique Mercator) raises a clear ValueError
    #    when pyproj is unavailable.
    da_utm = xr.DataArray(
        np.ones((8, 8), dtype=np.float64),
        dims=("y", "x"),
        coords={
            "y": np.linspace(5_500_000.0, 5_400_000.0, 8),
            "x": np.linspace(400_000.0, 500_000.0, 8),
            "spatial_ref": ((), 0, {"crs": "EPSG:32631"}),
        },
        attrs={"grid_mapping": "spatial_ref"},
    )
    meta_utm = detect_xarray_geo_metadata(da_utm)
    assert meta_utm["is_geographic"] is False
    assert meta_utm["source_crs"] == "EPSG:32631"

    # Built-in regional projected CRSs (EPSG:2154 Lambert-93, EPSG:5070 CONUS Albers) resolve natively
    lcc_wkt = (
        'PROJCS["RGF93 / Lambert-93",GEOGCS["WGS 84",DATUM["WGS_1984"],'
        'AUTHORITY["EPSG","4326"]],PROJECTION["Lambert_Conformal_Conic_2SP"],AUTHORITY["EPSG","2154"]]'
    )
    da_lcc = da_utm.assign_coords(spatial_ref=((), 0, {"crs_wkt": lcc_wkt}))
    meta_lcc = detect_xarray_geo_metadata(da_lcc)
    assert meta_lcc["is_geographic"] is False
    assert meta_lcc["source_crs"] == "EPSG:2154"

    da_albers = da_utm.assign_coords(spatial_ref=((), 0, {"crs": "EPSG:5070"}))
    meta_albers = detect_xarray_geo_metadata(da_albers)
    assert meta_albers["is_geographic"] is False
    assert meta_albers["source_crs"] == "EPSG:5070"

    # Projected WKT containing nested GEOGCS["WGS 84"] must ALSO be detected as projected
    # and unknown projected EPSG:2056 must NOT falsely match Geographic!
    swiss_wkt = (
        'PROJCS["CH1903+ / LV95",GEOGCS["WGS 84",DATUM["WGS_1984"],'
        'AUTHORITY["EPSG","4326"]],PROJECTION["Hotine_Oblique_Mercator_Azimuth_Center"],'
        'AUTHORITY["EPSG","2056"]]'
    )
    da_swiss = da_utm.assign_coords(spatial_ref=((), 0, {"crs_wkt": swiss_wkt}))
    meta_swiss = detect_xarray_geo_metadata(da_swiss)
    assert meta_swiss["is_geographic"] is False
    assert meta_swiss["source_crs"] is None

    monkeypatch.setattr(builtins, "__import__", _block_pyproj)
    monkeypatch.delitem(__import__("sys").modules, "pyproj", raising=False)

    fig, ax = plt.subplots(proj="robinson")
    with pytest.raises(ValueError, match="pyproj|projected CRS|2056"):
        ax.geo_raster(da_swiss)

    # 2. Exotic projected GeoTIFF (EPSG:2056) rejected cleanly without pyproj in both loaders
    swiss_tif = _write_projected_or_rotated_geotiff(
        tmp_path / "swiss2056.tif", projected_epsg=2056
    )
    with pytest.raises(ValueError, match="pyproj|projected CRS|2056"):
        load_geotiff(swiss_tif, prefer_rasterio=False)
    with pytest.raises(ValueError, match="pyproj|projected CRS|2056"):
        load_geotiff(swiss_tif, prefer_rasterio=True)

    # 3. Built-in UTM 31N, Lambert-93 (EPSG:2154), and rotated GeoTIFF load natively with pyproj blocked!
    utm_tif = _write_projected_or_rotated_geotiff(
        tmp_path / "utm31n.tif", projected_epsg=32631
    )
    arr_utm, _, meta_u = load_geotiff(utm_tif, prefer_rasterio=False)
    assert arr_utm.shape == (8, 8)
    assert meta_u["source_crs"] == "EPSG:32631"

    lcc_tif = _write_projected_or_rotated_geotiff(
        tmp_path / "lcc2154.tif", projected_epsg=2154
    )
    arr_lcc, _, meta_l = load_geotiff(lcc_tif, prefer_rasterio=False)
    assert arr_lcc.shape == (8, 8)
    assert meta_l["source_crs"] == "EPSG:2154"

    rot_tif = _write_projected_or_rotated_geotiff(
        tmp_path / "rotated.tif", rotated_affine=True
    )
    _, _, meta_rot_py = load_geotiff(rot_tif, prefer_rasterio=False)
    assert meta_rot_py["is_rotated"] is True
    assert meta_rot_py["affine"] is not None
    _, _, meta_rot_rio = load_geotiff(rot_tif, prefer_rasterio=True)
    assert meta_rot_rio["is_rotated"] is True
    assert meta_rot_rio["affine"] is not None

    # 4. Exotic projected Shapefile (.prj EPSG:2056) rejected cleanly when pyproj unavailable
    shp_path = _write_synthetic_shapefile(tmp_path / "swiss_shapes")
    shp_path.with_suffix(".prj").write_text(swiss_wkt, encoding="utf-8")
    with pytest.raises(ValueError, match="pyproj|projected CRS"):
        load_shapefile(shp_path)

    # 5. Exotic projected GeoParquet (EPSG:2056) rejected cleanly when pyproj unavailable
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq_swiss = tmp_path / "swiss.geoparquet"
    geo_meta = {
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": {
                    "type": "ProjectedCRS",
                    "name": "CH1903+ / LV95",
                    "id": {"authority": "EPSG", "code": 2056},
                },
            }
        },
    }
    schema = pa.schema(
        [pa.field("geometry", pa.binary())],
        metadata={b"geo": json.dumps(geo_meta).encode("utf-8")},
    )
    pq.write_table(
        pa.table({"geometry": [_wkb_point(2_600_000.0, 1_200_000.0)]}, schema=schema),
        pq_swiss,
    )
    with pytest.raises(ValueError, match="pyproj|projected CRS|2056"):
        load_geoparquet(pq_swiss)


def test_antimeridian_lon_179_minus179_and_xarray_explicit_coords_no_double_flip() -> (
    None
):
    # 1. Antimeridian [179, -179] must span 4 deg [178, 182], NOT 716 deg!
    grid = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
    fig, ax = plt.subplots(proj="plate_carree", figsize=(6.0, 3.0))
    ax.geo_raster(
        grid,
        lon=[179.0, -179.0],
        lat=[10.0, -10.0],
        cmap="Viridis",
        interp="nearest",
        out_shape=(36, 360),
    )
    spec = json.loads(fig._handle.to_json())
    ser = spec["axes"][0]["series"][0]["GeoRaster"]
    vals = np.asarray(ser["values"], dtype=np.float64).reshape(36, 360)
    # Interior longitudes outside [178E, 178W] (cols 4..356) MUST all be NaN!
    assert np.all(np.isnan(vals[:, 4:356])), (
        "non-antimeridian longitudes must not be filled by [179, -179] raster"
    )
    # Row 17 (+2.5N) and row 18 (-2.5S) at 179.5E (col 359) and 179.5W (col 0) match exact cells
    assert vals[17, 359] == pytest.approx(10.0)
    assert vals[17, 0] == pytest.approx(20.0)
    assert vals[18, 359] == pytest.approx(30.0)
    assert vals[18, 0] == pytest.approx(40.0)

    # 2. xarray.DataArray with ascending lat + explicit lon=/lat= must flip ONCE (north=100 at top)
    lats_asc = np.array([-60.0, 0.0, 60.0])
    lons = np.array([-120.0, 0.0, 120.0])
    # Row 0 = South (-60 -> value 0), Row 2 = North (+60 -> value 100)
    data_asc = np.array([[0.0, 0.0, 0.0], [50.0, 50.0, 50.0], [100.0, 100.0, 100.0]])
    da_asc = xr.DataArray(
        data_asc, dims=("lat", "lon"), coords={"lat": lats_asc, "lon": lons}
    )

    fig2, ax2 = plt.subplots(proj="plate_carree", figsize=(5.0, 3.0))
    ax2.geo_raster(
        da_asc, lon=da_asc.lon, lat=da_asc.lat, interp="nearest", out_shape=(30, 60)
    )
    spec2 = json.loads(fig2._handle.to_json())
    vals2 = np.asarray(
        spec2["axes"][0]["series"][0]["GeoRaster"]["values"], dtype=np.float64
    ).reshape(30, 60)
    # Row 3 (north ~ +60°) must be ~100, row 26 (south ~ -60°) must be ~0!
    assert vals2[3, 30] == pytest.approx(100.0), (
        f"expected north=100, got {vals2[3, 30]}"
    )
    assert vals2[26, 30] == pytest.approx(0.0), f"expected south=0, got {vals2[26, 30]}"


def test_rgb_rgba_nodata_masks_to_transparent_alpha_zero() -> None:
    # uint8 RGB with nodata=0 on left half and bright red (255, 40, 40) on right half
    rgb = np.zeros((20, 40, 3), dtype=np.uint8)
    rgb[:, 20:, :] = [255, 40, 40]
    fig, ax = plt.subplots(proj="plate_carree", figsize=(5.0, 2.5))
    ax.geo_raster(
        rgb,
        extent=(-180.0, 180.0, -90.0, 90.0),
        nodata=0,
        interp="nearest",
        out_shape=(20, 40),
    )
    spec = json.loads(fig._handle.to_json())
    rgba_out = np.asarray(
        spec["axes"][0]["series"][0]["GeoRaster"]["rgba"], dtype=np.uint8
    ).reshape(20, 40, 4)
    # Left half (nodata=0) must have alpha == 0; right half must have alpha == 255
    assert np.all(rgba_out[:, :19, 3] == 0)
    assert np.all(rgba_out[:, 21:, 3] == 255)

    # Float RGB with NaN pixel must ALSO become alpha == 0 (never opaque black!)
    rgb_f = np.full((10, 20, 3), 0.8, dtype=np.float64)
    rgb_f[:, :10, 0] = np.nan
    fig2, ax2 = plt.subplots(proj="plate_carree", figsize=(5.0, 2.5))
    ax2.geo_raster(
        rgb_f, extent=(-180.0, 180.0, -90.0, 90.0), interp="nearest", out_shape=(10, 20)
    )
    spec2 = json.loads(fig2._handle.to_json())
    rgba_f = np.asarray(
        spec2["axes"][0]["series"][0]["GeoRaster"]["rgba"], dtype=np.uint8
    ).reshape(10, 20, 4)
    assert np.all(rgba_f[:, :9, 3] == 0)
    assert np.all(rgba_f[:, 11:, 3] == 255)


def test_strict_binary_validation_truncated_tiff_shp_dbf_and_wkb_pointz(
    tmp_path: Path,
) -> None:
    # 1. Truncated TIFF (truncated strip payload and truncated IFD)
    good_tif = _write_synthetic_geotiff(
        tmp_path / "good.tif", np.ones((8, 8), dtype=np.float32)
    )
    good_bytes = good_tif.read_bytes()
    trunc_strip_tif = tmp_path / "trunc_strip.tif"
    trunc_strip_tif.write_bytes(good_bytes[:200])
    with pytest.raises(ValueError, match="Truncated TIFF"):
        load_geotiff(trunc_strip_tif, prefer_rasterio=False)

    trunc_ifd_tif = tmp_path / "trunc_ifd.tif"
    trunc_ifd_tif.write_bytes(good_bytes[:30])
    with pytest.raises(ValueError, match="Truncated TIFF"):
        load_geotiff(trunc_ifd_tif, prefer_rasterio=False)

    # 2. Truncated SHP record
    good_shp = _write_synthetic_shapefile(tmp_path / "good_poly")
    shp_bytes = good_shp.read_bytes()
    trunc_shp = tmp_path / "trunc_poly.shp"
    trunc_shp.write_bytes(shp_bytes[:-20])
    with pytest.raises(ValueError, match="Truncated ESRI Shapefile"):
        load_shapefile(trunc_shp)

    # 3. Truncated DBF header / record
    trunc_dbf_base = tmp_path / "trunc_dbf"
    trunc_dbf_base.with_suffix(".shp").write_bytes(shp_bytes)
    dbf_bytes = good_shp.with_suffix(".dbf").read_bytes()
    trunc_dbf_base.with_suffix(".dbf").write_bytes(dbf_bytes[:-10])
    with pytest.raises(ValueError, match="Truncated DBF"):
        load_shapefile(trunc_dbf_base.with_suffix(".shp"))

    # 4. Truncated WKB PointZ in BOTH little-endian (<) and big-endian (>) byte orders!
    # ISO WKB PointZ = type 1001 requires 1 + 4 + 24 = 29 bytes; provide only 21 bytes (missing Z).
    wkb_pointz_le_trunc = struct.pack("<BIdd", 1, 1001, 10.0, 20.0)
    wkb_pointz_be_trunc = struct.pack(">BIdd", 0, 1001, 10.0, 20.0)
    # EWKB PointZ = type 0x80000001 missing Z
    ewkb_pointz_le_trunc = struct.pack("<BIdd", 1, 0x80000001, 10.0, 20.0)
    ewkb_pointz_be_trunc = struct.pack(">BIdd", 0, 0x80000001, 10.0, 20.0)

    for bad_wkb in (
        wkb_pointz_le_trunc,
        wkb_pointz_be_trunc,
        ewkb_pointz_le_trunc,
        ewkb_pointz_be_trunc,
    ):
        with pytest.raises(ValueError, match="Truncated WKB"):
            parse_wkb(bad_wkb)

    # Valid full 29-byte PointZ in BOTH endians succeeds cleanly
    assert parse_wkb(struct.pack("<BIddd", 1, 1001, 10.0, 20.0, 30.0)) == {
        "type": "Point",
        "coordinates": [10.0, 20.0],
    }
    assert parse_wkb(struct.pack(">BIddd", 0, 1001, 10.0, 20.0, 30.0)) == {
        "type": "Point",
        "coordinates": [10.0, 20.0],
    }


def test_wkt_whitespace_cf_rotated_nonfinite_lon_and_rio_bounds_orientation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plotato.geo_io import (
        _is_geographic_crs,
        _unwrap_lon_centers,
        detect_xarray_geo_metadata,
    )

    # 1. WKT with space before '[' and CF rotated_latitude_longitude MUST be rejected as projected
    assert not _is_geographic_crs(
        'PROJCS ["WGS 84 / UTM zone 31N", GEOGCS["WGS 84", DATUM["WGS_1984"]]]'
    )
    assert not _is_geographic_crs("rotated_latitude_longitude")
    assert _is_geographic_crs("latitude_longitude")
    assert _is_geographic_crs('GEOGCS ["WGS 84", DATUM["WGS_1984"]]')

    # 2. Non-finite longitude raises ValueError cleanly
    with pytest.raises(ValueError, match="finite"):
        _unwrap_lon_centers(np.array([179.0, np.nan]))
    with pytest.raises(ValueError, match="finite"):
        _unwrap_lon_centers(np.array([np.inf, -179.0]))

    # 3. Antimeridian unwrapped xarray coords are NOT clobbered by conflicting rio.bounds()
    da = xr.DataArray(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        dims=("lat", "lon"),
        coords={"lat": [10.0, 0.0], "lon": [179.0, -179.0]},
    )

    class _MockRio:
        crs = "EPSG:4326"
        nodata = None

        @staticmethod
        def bounds():
            return (-180.0, -5.0, 180.0, 15.0)

    monkeypatch.setattr(
        xr.DataArray, "rio", property(lambda self: _MockRio()), raising=False
    )
    ext = detect_xarray_geo_metadata(da)["extent"]
    assert ext[0] == pytest.approx(178.0)
    assert ext[1] == pytest.approx(182.0)

    # 4. Rasterio branch sorts reversed bounds after flipping south-up and westward TIFFs
    class _FakeTransform:
        def __init__(self, a: float, e: float) -> None:
            self.a = a
            self.b = 0.0
            self.d = 0.0
            self.e = e

    class _FakeBounds:
        def __init__(
            self, left: float, bottom: float, right: float, top: float
        ) -> None:
            self.left = left
            self.bottom = bottom
            self.right = right
            self.top = top

    class _FakeSrc:
        def __init__(
            self, data: np.ndarray, tf: _FakeTransform, bounds: _FakeBounds
        ) -> None:
            self._data = data
            self.transform = tf
            self.bounds = bounds
            self.crs = "EPSG:4326"
            self.nodata = None
            self.count = 1
            self.dtypes = ("float64",)

        def read(self, _band: int) -> np.ndarray:
            return self._data.copy()

        def __enter__(self) -> _FakeSrc:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    import sys
    import types

    dummy_tif = tmp_path / "dummy.tif"
    dummy_tif.write_bytes(b"II*\x00")
    raw2x2 = np.array([[1.0, 2.0], [3.0, 4.0]])

    # South-up (e > 0, reversed bottom/top)
    fake_rio_su = types.SimpleNamespace(
        open=lambda _p: _FakeSrc(
            raw2x2, _FakeTransform(1.0, 1.0), _FakeBounds(0.0, 2.0, 2.0, 0.0)
        )
    )
    monkeypatch.setitem(sys.modules, "rasterio", fake_rio_su)
    arr_su, ext_su, _ = load_geotiff(dummy_tif, prefer_rasterio=True)
    assert arr_su.ravel().tolist() == [3.0, 4.0, 1.0, 2.0]
    assert ext_su == (0.0, 2.0, 0.0, 2.0)

    # Westward (a < 0, reversed left/right)
    fake_rio_w = types.SimpleNamespace(
        open=lambda _p: _FakeSrc(
            raw2x2, _FakeTransform(-1.0, -1.0), _FakeBounds(2.0, 0.0, 0.0, 2.0)
        )
    )
    monkeypatch.setitem(sys.modules, "rasterio", fake_rio_w)
    arr_w, ext_w, _ = load_geotiff(dummy_tif, prefer_rasterio=True)
    assert arr_w.ravel().tolist() == [2.0, 1.0, 4.0, 3.0]
    assert ext_w == (0.0, 2.0, 0.0, 2.0)


def test_npstere_boundinglat_60_zero_pixels_south_of_60n_in_cpu_and_pdf() -> None:
    field = np.full((36, 72), 0.85, dtype=np.float64)
    fig, ax = plt.subplots(proj="npstere", figsize=(4.0, 4.0), dpi=96)
    ax.format(boundinglat=60.0, coast=False, grid=False, facecolor="#ffffff")
    ax.geo_raster(
        field,
        extent=(-180.0, 180.0, -90.0, 90.0),
        cmap="Plasma",
        vmin=0.0,
        vmax=1.0,
        out_shape=(96, 96),
    )
    # Verify serialized reprojected raster itself has NaN in all four corners south of 60N
    spec = json.loads(fig._handle.to_json())
    vals = np.asarray(
        spec["axes"][0]["series"][0]["GeoRaster"]["values"], dtype=np.float64
    ).reshape(96, 96)
    for r, c in [(0, 0), (0, 95), (95, 0), (95, 95)]:
        assert np.isnan(vals[r, c]), f"corner ({r}, {c}) south of 60N must be NaN"
    assert np.isfinite(vals[48, 48])

    png_bytes = fig.to_png(dpi=96, backend="cpu")
    img = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
    h, w, _ = img.shape
    for r, c in [(2, 2), (2, w - 3), (h - 3, 2), (h - 3, w - 3)]:
        assert np.all(img[r, c, :3] > 240), f"corner ({r}, {c}) leaked non-white color"
    assert fig.to_pdf().startswith(b"%PDF-")
