"""Tests for projected input CRS reprojection, rotated GeoTIFF affines, and pyproj fallback."""

from __future__ import annotations

import builtins
import io
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
from PIL import Image

import plotato as plt
from plotato import _plotato
from plotato.geo_io import (
    detect_xarray_geo_metadata,
    load_geo_vector,
    load_geoparquet,
    load_geotiff,
    load_shapefile,
    parse_builtin_crs,
    reproject_coords_to_wgs84,
)


def _block_pyproj(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure pyproj cannot be imported, proving pure-Rust zero-dependency execution."""
    real_import = builtins.__import__

    def _guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyproj" or name.startswith("pyproj."):
            raise ImportError("pyproj blocked for pure-Rust test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded)
    for mod_name in [
        k for k in list(sys.modules) if k == "pyproj" or k.startswith("pyproj.")
    ]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)


def _write_geotiff(
    path: Path,
    arr: np.ndarray,
    *,
    epsg: int = 4326,
    extent: tuple[float, float, float, float] | None = None,
    affine: tuple[float, float, float, float, float, float] | None = None,
    nodata: float | None = None,
) -> Path:
    """Write a classic uncompressed GeoTIFF in pure Python (readable by BOTH pure-Python & rasterio)."""
    if arr.ndim == 2:
        h, w = arr.shape
        spp = 1
        data = np.ascontiguousarray(arr, dtype="<f4")
        bps = (32,)
        sf = (3,)
        photo = 1
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        h, w, spp = arr.shape
        data = np.ascontiguousarray(arr, dtype=np.uint8)
        bps = (8,) * spp
        sf = (1,) * spp
        photo = 2
    else:
        raise ValueError(f"Unsupported array shape {arr.shape}")

    pixel_bytes = data.tobytes()

    is_geog = epsg in (4326, 4269)
    geokeys = [
        1,
        1,
        0,
        2,
        1024,
        0,
        1,
        (2 if is_geog else 1),
        (2048 if is_geog else 3072),
        0,
        1,
        epsg,
    ]
    geokeys_bytes = struct.pack(f"<{len(geokeys)}H", *geokeys)

    use_xform = affine is not None
    if use_xform:
        ox, pxx, rx, oy, ry, pxy = affine  # type: ignore[misc]
        xform_bytes = struct.pack(
            "<16d",
            pxx,
            rx,
            0.0,
            ox,
            ry,
            pxy,
            0.0,
            oy,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )
    else:
        assert extent is not None
        x0, x1, y0, y1 = extent
        scale_bytes = struct.pack("<3d", (x1 - x0) / w, (y1 - y0) / h, 0.0)
        tie_bytes = struct.pack("<6d", 0.0, 0.0, 0.0, x0, y1, 0.0)

    nodata_bytes = f"{nodata}\x00".encode("ascii") if nodata is not None else None

    n_entries = (
        11 + (1 if use_xform else 2) + 1 + (1 if nodata_bytes is not None else 0)
    )
    ifd_offset = 8
    data_start = ifd_offset + 2 + n_entries * 12 + 4
    extra = bytearray()

    def _alloc(b: bytes) -> int:
        off = data_start + len(extra)
        extra.extend(b)
        if len(extra) % 2 == 1:
            extra.append(0)
        return off

    def _entry(tag: int, ttype: int, count: int, val_or_off: int) -> bytes:
        return struct.pack("<HHII", tag, ttype, count, val_or_off)

    off_pixels = _alloc(pixel_bytes)
    off_bps = _alloc(struct.pack(f"<{len(bps)}H", *bps)) if len(bps) > 2 else None
    off_sf = _alloc(struct.pack(f"<{len(sf)}H", *sf)) if len(sf) > 2 else None
    off_gk = _alloc(geokeys_bytes)
    off_xform = _alloc(xform_bytes) if use_xform else None
    off_scale = _alloc(scale_bytes) if not use_xform else None
    off_tie = _alloc(tie_bytes) if not use_xform else None
    off_nd = (
        _alloc(nodata_bytes)
        if nodata_bytes is not None and len(nodata_bytes) > 4
        else None
    )

    entries: list[tuple[int, bytes]] = [
        (256, _entry(256, 4, 1, w)),
        (257, _entry(257, 4, 1, h)),
        (
            258,
            _entry(258, 3, len(bps), off_bps)
            if off_bps is not None
            else _entry(258, 3, 1, bps[0]),
        ),
        (259, _entry(259, 3, 1, 1)),
        (262, _entry(262, 3, 1, photo)),
        (273, _entry(273, 4, 1, off_pixels)),
        (277, _entry(277, 3, 1, spp)),
        (278, _entry(278, 4, 1, h)),
        (279, _entry(279, 4, 1, len(pixel_bytes))),
        (284, _entry(284, 3, 1, 1)),
        (
            339,
            _entry(339, 3, len(sf), off_sf)
            if off_sf is not None
            else _entry(339, 3, 1, sf[0]),
        ),
        (34735, _entry(34735, 3, len(geokeys), off_gk)),
    ]
    if use_xform:
        entries.append((34264, _entry(34264, 12, 16, off_xform)))  # type: ignore[arg-type]
    else:
        entries.append((33550, _entry(33550, 12, 3, off_scale)))  # type: ignore[arg-type]
        entries.append((33922, _entry(33922, 12, 6, off_tie)))  # type: ignore[arg-type]
    if nodata_bytes is not None:
        if off_nd is not None:
            entries.append((42113, _entry(42113, 2, len(nodata_bytes), off_nd)))
        else:
            padded = nodata_bytes.ljust(4, b"\x00")
            entries.append(
                (42113, struct.pack("<HHI", 42113, 2, len(nodata_bytes)) + padded)
            )

    entries.sort(key=lambda pair: pair[0])
    header = b"II" + struct.pack("<HI", 42, ifd_offset)
    ifd = (
        struct.pack("<H", len(entries))
        + b"".join(e for _, e in entries)
        + struct.pack("<I", 0)
    )
    path.write_bytes(header + ifd + bytes(extra))
    return path


def _write_point_shapefile(
    base: Path, pts: list[tuple[float, float]], prj_wkt: str
) -> Path:
    """Write a minimal valid ESRI Point Shapefile + .prj in pure Python."""
    records = bytearray()
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    for i, (x, y) in enumerate(pts, start=1):
        content = struct.pack("<idd", 1, x, y)
        records.extend(struct.pack(">ii", i, len(content) // 2))
        records.extend(content)
    total_bytes = 100 + len(records)
    header = struct.pack(
        ">iiiiiii",
        9994,
        0,
        0,
        0,
        0,
        0,
        total_bytes // 2,
    ) + struct.pack(
        "<iidddddddd",
        1000,
        1,
        min(xs),
        min(ys),
        max(xs),
        max(ys),
        0.0,
        0.0,
        0.0,
        0.0,
    )
    shp_path = base.with_suffix(".shp")
    shp_path.write_bytes(header + bytes(records))
    base.with_suffix(".prj").write_text(prj_wkt, encoding="utf-8")
    return shp_path


def _wkb_point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def test_pure_rust_crs_matches_pyproj_authoritative_coordinates() -> None:
    pyproj = pytest.importorskip("pyproj")
    Transformer = pyproj.Transformer

    test_cases = [
        ("EPSG:32631", 2.294481, 48.858370),  # Eiffel Tower (UTM 31N)
        ("EPSG:32756", 151.215297, -33.856784),  # Sydney Opera House (UTM 56S)
        ("EPSG:3857", -74.0060, 40.7128),  # New York (Web Mercator)
        ("EPSG:3413", -38.46, 72.58),  # Greenland Summit (NSIDC North)
        ("EPSG:3031", 166.6667, -77.8419),  # McMurdo Station (Antarctic South)
    ]
    for epsg, lon, lat in test_cases:
        assert parse_builtin_crs(epsg) == epsg
        t = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
        exp_x, exp_y = t.transform(lon, lat)

        rx, ry = _plotato.reproject_coords_from_wgs84(epsg, [lon], [lat])
        err_m = math.hypot(float(rx[0]) - exp_x, float(ry[0]) - exp_y)
        assert err_m < 1e-3, f"{epsg}: forward error {err_m:.6f} m >= 1 mm"

        rlon, rlat = _plotato.reproject_coords_to_wgs84(epsg, [exp_x], [exp_y])
        assert abs(float(rlon[0]) - lon) < 1e-7, f"{epsg}: inverse lon error"
        assert abs(float(rlat[0]) - lat) < 1e-7, f"{epsg}: inverse lat error"


@pytest.mark.parametrize("prefer_rasterio", [False, True])
@pytest.mark.parametrize(
    ("epsg", "extent", "lonlim", "latlim", "probe_lon", "probe_lat"),
    [
        (
            32631,
            (300_000.0, 600_000.0, 5_300_000.0, 5_600_000.0),
            (-1.0, 7.0),
            (47.0, 51.0),
            2.294,
            48.858,
        ),
        (
            32756,
            (250_000.0, 450_000.0, 6_150_000.0, 6_350_000.0),
            (149.5, 153.5),
            (-35.5, -32.0),
            151.215,
            -33.857,
        ),
        (
            3857,
            (-8_600_000.0, -7_900_000.0, 4_700_000.0, 5_300_000.0),
            (-79.0, -69.0),
            (38.0, 44.0),
            -74.006,
            40.713,
        ),
        (
            3413,
            (-400_000.0, 600_000.0, -2_300_000.0, -1_500_000.0),
            (-60.0, -20.0),
            (68.0, 78.0),
            -38.46,
            72.58,
        ),
        (
            3031,
            (-600_000.0, 600_000.0, -1_800_000.0, -600_000.0),
            (130.0, 180.0),
            (-84.0, -72.0),
            166.667,
            -77.842,
        ),
    ],
)
def test_builtin_projected_geotiffs_pure_rust_zero_pyproj(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefer_rasterio: bool,
    epsg: int,
    extent: tuple[float, float, float, float],
    lonlim: tuple[float, float],
    latlim: tuple[float, float],
    probe_lon: float,
    probe_lat: float,
) -> None:
    _block_pyproj(monkeypatch)

    rows, cols = 32, 32
    x0, x1, y0, y1 = extent
    xs = x0 + (np.arange(cols) + 0.5) * ((x1 - x0) / cols)
    ys = y1 - (np.arange(rows) + 0.5) * ((y1 - y0) / rows)
    xx, yy = np.meshgrid(xs, ys)
    lons_g, lats_g = _plotato.reproject_coords_to_wgs84(
        f"EPSG:{epsg}", xx.ravel(), yy.ravel()
    )
    # Encode exact `lat + 0.05 * lon` so we can verify spatial alignment after reprojection!
    field = (
        (np.asarray(lats_g) + 0.05 * np.asarray(lons_g))
        .reshape(rows, cols)
        .astype(np.float32)
    )
    # Inject nodata sentinel in corner cell (0, 0)
    field[0, 0] = -9999.0

    tif_path = _write_geotiff(
        tmp_path / f"epsg_{epsg}_{prefer_rasterio}.tif",
        field,
        epsg=epsg,
        extent=extent,
        nodata=-9999.0,
    )

    fig, ax = plt.subplots(proj="plate_carree", figsize=(4.5, 3.0), dpi=72)
    ax.format(lonlim=lonlim, latlim=latlim, coast=False, grid=False)
    ax.geo_raster(
        tif_path,
        prefer_rasterio=prefer_rasterio,
        cmap="Viridis",
        interp="bilinear",
        out_shape=(80, 100),
    )

    spec = json.loads(fig._handle.to_json())
    ser = spec["axes"][0]["series"][0]["GeoRaster"]
    vals = np.asarray(ser["values"], dtype=np.float64).reshape(80, 100)

    # Probe exact output pixel corresponding to (probe_lon, probe_lat)
    col_p = int(((probe_lon - lonlim[0]) / (lonlim[1] - lonlim[0])) * 100)
    row_p = int(((latlim[1] - probe_lat) / (latlim[1] - latlim[0])) * 80)
    expected = probe_lat + 0.05 * probe_lon
    assert np.isfinite(vals[row_p, col_p]), f"EPSG:{epsg} probe pixel must be finite"
    assert abs(vals[row_p, col_p] - expected) < 0.25, (
        f"EPSG:{epsg} misalignment: got {vals[row_p, col_p]:.3f}, expected {expected:.3f}"
    )
    # Ensure nodata sentinel (-9999.0) never leaked into finite pixels
    finite_vals = vals[np.isfinite(vals)]
    assert finite_vals.size > 50
    assert np.all(finite_vals > -200.0)


@pytest.mark.parametrize("prefer_rasterio", [False, True])
def test_rotated_affine_geotiff_scalar_and_rgba_cpu_pdf_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefer_rasterio: bool,
) -> None:
    _block_pyproj(monkeypatch)

    rows, cols = 32, 32
    theta = math.radians(30.0)
    px = 0.25
    ox = 5.0
    oy = 48.0
    affine = (
        ox,
        px * math.cos(theta),
        px * math.sin(theta),
        oy,
        px * math.sin(theta),
        -px * math.cos(theta),
    )

    # 1. Scalar rotated GeoTIFF
    cols_g, rows_g = np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5)
    lon_g = affine[0] + cols_g * affine[1] + rows_g * affine[2]
    lat_g = affine[3] + cols_g * affine[4] + rows_g * affine[5]
    scalar = (lon_g + 2.0 * lat_g).astype(np.float32)
    tif_scalar = _write_geotiff(
        tmp_path / f"rot_scalar_{prefer_rasterio}.tif", scalar, epsg=4326, affine=affine
    )

    fig, ax = plt.subplots(proj="plate_carree", figsize=(4.0, 4.0), dpi=72)
    ax.format(
        lonlim=(0.0, 20.0),
        latlim=(35.0, 55.0),
        coast=False,
        grid=False,
        facecolor="#ffffff",
    )
    ax.geo_raster(tif_scalar, prefer_rasterio=prefer_rasterio, out_shape=(100, 100))
    spec = json.loads(fig._handle.to_json())
    vals = np.asarray(
        spec["axes"][0]["series"][0]["GeoRaster"]["values"], dtype=np.float64
    ).reshape(100, 100)
    # All 4 outer corners must be NaN (strictly outside rotated footprint)
    assert (
        np.isnan(vals[0, 0])
        and np.isnan(vals[0, 99])
        and np.isnan(vals[99, 0])
        and np.isnan(vals[99, 99])
    )
    # Center of rotated square is at col=16, row=16
    c_lon = affine[0] + 16.0 * affine[1] + 16.0 * affine[2]
    c_lat = affine[3] + 16.0 * affine[4] + 16.0 * affine[5]
    p_col = int((c_lon / 20.0) * 100)
    p_row = int(((55.0 - c_lat) / 20.0) * 100)
    assert abs(vals[p_row, p_col] - (c_lon + 2.0 * c_lat)) < 0.3

    # Verify CPU PNG + PDF render cleanly
    png = fig.to_png(dpi=72, backend="cpu")
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    assert np.any(img[:, :, 0] < 200)
    assert fig.to_pdf().startswith(b"%PDF-")

    # 2. RGBA rotated GeoTIFF with nodata
    rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
    rgba[:, :, :] = [220, 40, 60, 255]
    rgba[:8, :8, 3] = 0
    tif_rgba = _write_geotiff(
        tmp_path / f"rot_rgba_{prefer_rasterio}.tif", rgba, epsg=4326, affine=affine
    )
    fig2, ax2 = plt.subplots(proj="plate_carree", figsize=(4.0, 4.0), dpi=72)
    ax2.format(lonlim=(0.0, 20.0), latlim=(35.0, 55.0), coast=False, grid=False)
    ax2.geo_raster(tif_rgba, prefer_rasterio=prefer_rasterio, out_shape=(80, 80))
    spec2 = json.loads(fig2._handle.to_json())
    out_rgba = np.asarray(
        spec2["axes"][0]["series"][0]["GeoRaster"]["rgba"], dtype=np.uint8
    ).reshape(80, 80, 4)
    assert out_rgba[0, 0, 3] == 0
    assert np.sum(out_rgba[:, :, 3] == 255) > 500


def test_projected_shapefile_and_geoparquet_auto_reproject_pure_rust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_pyproj(monkeypatch)
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    # Eiffel Tower in UTM 31N (EPSG:32631)
    utm_x, utm_y = 448_250.576_820, 5_411_951.588_030
    utm_wkt = (
        'PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984"],'
        'AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],AUTHORITY["EPSG","32631"]]'
    )
    shp = _write_point_shapefile(tmp_path / "paris_utm31n", [(utm_x, utm_y)], utm_wkt)
    fc_shp = load_shapefile(shp)
    lon, lat = fc_shp["features"][0]["geometry"]["coordinates"]
    assert abs(lon - 2.294481) < 1e-5
    assert abs(lat - 48.858370) < 1e-5

    # New York in Web Mercator (EPSG:3857) GeoParquet
    ny_x, ny_y = -8_238_310.235_647, 4_970_071.579_142
    pq_path = tmp_path / "ny_3857.geoparquet"
    geo_meta = {
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": {
                    "type": "ProjectedCRS",
                    "name": "WGS 84 / Pseudo-Mercator",
                    "id": {"authority": "EPSG", "code": 3857},
                },
            }
        },
    }
    schema = pa.schema(
        [pa.field("geometry", pa.binary()), pa.field("city", pa.string())],
        metadata={b"geo": json.dumps(geo_meta).encode("utf-8")},
    )
    pq.write_table(
        pa.table(
            {"geometry": [_wkb_point(ny_x, ny_y)], "city": ["NYC"]}, schema=schema
        ),
        pq_path,
    )
    fc_pq = load_geoparquet(pq_path)
    lon_ny, lat_ny = fc_pq["features"][0]["geometry"]["coordinates"]
    assert abs(lon_ny - (-74.0060)) < 1e-5
    assert abs(lat_ny - 40.7128) < 1e-5

    # End-to-end ax.geo_vector() renders both without pyproj
    fig, ax = plt.subplots(proj="robinson", figsize=(5.0, 3.0))
    ax.geo_vector(shp, color="#e11d48", size=30.0)
    ax.geo_vector(pq_path, color="#2563eb", size=30.0)
    assert fig.to_png(dpi=72, backend="cpu").startswith(b"\x89PNG")


def test_xarray_cf_grid_mapping_projected_crs_pure_rust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_pyproj(monkeypatch)

    # 1. CF transverse_mercator matching UTM 31N
    da_tm = xr.DataArray(
        np.linspace(1.0, 10.0, 16 * 16).reshape(16, 16),
        dims=("y", "x"),
        coords={
            "y": np.linspace(5_550_000.0, 5_350_000.0, 16),
            "x": np.linspace(350_000.0, 550_000.0, 16),
            "tm_ref": (
                (),
                0,
                {
                    "grid_mapping_name": "transverse_mercator",
                    "longitude_of_central_meridian": 3.0,
                    "latitude_of_projection_origin": 0.0,
                    "scale_factor_at_central_meridian": 0.9996,
                    "false_easting": 500_000.0,
                    "false_northing": 0.0,
                },
            ),
        },
        attrs={"grid_mapping": "tm_ref"},
    )
    meta_tm = detect_xarray_geo_metadata(da_tm)
    assert meta_tm["is_geographic"] is False
    assert meta_tm["source_crs"] == "EPSG:32631"
    # Verify UTM meter coords were NOT wrapped mod 360!
    assert meta_tm["extent"][0] > 300_000.0
    assert meta_tm["extent"][1] < 600_000.0

    # 2. CF polar_stereographic matching EPSG:3413
    da_ps = xr.DataArray(
        np.ones((16, 16), dtype=np.float64) * 5.0,
        dims=("y", "x"),
        coords={
            "y": np.linspace(-1_500_000.0, -2_300_000.0, 16),
            "x": np.linspace(-400_000.0, 400_000.0, 16),
            "ps_ref": (
                (),
                0,
                {
                    "grid_mapping_name": "polar_stereographic",
                    "latitude_of_projection_origin": 90.0,
                    "straight_vertical_longitude_from_pole": -45.0,
                    "standard_parallel": 70.0,
                },
            ),
        },
        attrs={"grid_mapping": "ps_ref"},
    )
    meta_ps = detect_xarray_geo_metadata(da_ps)
    assert meta_ps["source_crs"] == "EPSG:3413"

    # 3. CF rotated_latitude_longitude MUST NOT be treated as geographic or built-in!
    da_rot = xr.DataArray(
        np.ones((8, 8)),
        dims=("rlat", "rlon"),
        coords={
            "rlat": np.linspace(-10.0, 10.0, 8),
            "rlon": np.linspace(-10.0, 10.0, 8),
            "rot_pole": ((), 0, {"grid_mapping_name": "rotated_latitude_longitude"}),
        },
        attrs={"grid_mapping": "rot_pole"},
    )
    meta_rot = detect_xarray_geo_metadata(da_rot)
    assert meta_rot["is_geographic"] is False
    assert meta_rot["source_crs"] is None

    fig, ax = plt.subplots(proj="robinson")
    ax.geo_raster(da_tm, out_shape=(64, 128))
    ax.geo_raster(da_ps, out_shape=(64, 128))
    with pytest.raises(ValueError, match="pyproj|rotated_latitude_longitude"):
        ax.geo_raster(da_rot)


def test_exotic_crs_pyproj_fallback_works_and_errors_cleanly_without_pyproj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pyproj = pytest.importorskip("pyproj")
    CRS, Transformer = pyproj.CRS, pyproj.Transformer

    # 1. With pyproj installed: EPSG:2056 (CH1903+ / LV95 Switzerland) raster & vector work accurately!
    t_fwd = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
    t_inv = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
    bern_x, bern_y = t_fwd.transform(7.4474, 46.9480)

    # Vector fallback (Shapefile in EPSG:2056)
    swiss_wkt = CRS.from_epsg(2056).to_wkt()
    shp_swiss = _write_point_shapefile(
        tmp_path / "bern_lv95", [(bern_x, bern_y)], swiss_wkt
    )
    fc = load_shapefile(shp_swiss)
    lon, lat = fc["features"][0]["geometry"]["coordinates"]
    assert abs(lon - 7.4474) < 1e-4
    assert abs(lat - 46.9480) < 1e-4

    # Raster fallback (GeoTIFF in EPSG:2056)
    rows, cols = 24, 24
    ext_swiss = (
        bern_x - 80_000.0,
        bern_x + 80_000.0,
        bern_y - 80_000.0,
        bern_y + 80_000.0,
    )
    xs = np.linspace(ext_swiss[0], ext_swiss[1], cols)
    ys = np.linspace(ext_swiss[3], ext_swiss[2], rows)
    xx, yy = np.meshgrid(xs, ys)
    lons_g, lats_g = t_inv.transform(xx, yy)
    field_swiss = (np.asarray(lats_g) + 0.1 * np.asarray(lons_g)).astype(np.float32)
    tif_swiss = _write_geotiff(
        tmp_path / "swiss_lv95.tif", field_swiss, epsg=2056, extent=ext_swiss
    )

    fig, ax = plt.subplots(proj="plate_carree", figsize=(4.0, 3.0))
    ax.format(lonlim=(5.5, 9.5), latlim=(45.5, 48.5), coast=False, grid=False)
    ax.geo_raster(tif_swiss, out_shape=(60, 80))
    spec = json.loads(fig._handle.to_json())
    vals = np.asarray(
        spec["axes"][0]["series"][0]["GeoRaster"]["values"], dtype=np.float64
    ).reshape(60, 80)
    c_b = int(((7.4474 - 5.5) / 4.0) * 80)
    r_b = int(((48.5 - 46.9480) / 3.0) * 60)
    assert np.isfinite(vals[r_b, c_b])
    assert abs(vals[r_b, c_b] - (46.9480 + 0.1 * 7.4474)) < 0.3

    # 2. Without pyproj: exotic EPSG:2056 raises clear ValueError suggesting `pip install pyproj`,
    #    while built-in regional CRSs (EPSG:2154, EPSG:5070) now reproject natively in pure Rust!
    _block_pyproj(monkeypatch)
    with pytest.raises(ValueError, match="pip install pyproj"):
        load_shapefile(shp_swiss)
    with pytest.raises(ValueError, match="pip install pyproj"):
        reproject_coords_to_wgs84([bern_x], [bern_y], "EPSG:2056")
    fig2, ax2 = plt.subplots(proj="plate_carree")
    with pytest.raises(ValueError, match="pip install pyproj"):
        ax2.geo_raster(tif_swiss)
    with pytest.raises(ValueError, match="pip install pyproj"):
        load_geo_vector(
            {"type": "Point", "coordinates": [bern_x, bern_y]}, crs="EPSG:2056"
        )

    # Native pure-Rust reprojection without pyproj for EPSG:2154 (Paris) and EPSG:5070 (Kansas)
    paris_fc = load_geo_vector(
        {"type": "Point", "coordinates": [652_469.022710, 6_862_035.259422]},
        crs="EPSG:2154",
    )
    p_lon, p_lat = paris_fc["features"][0]["geometry"]["coordinates"]
    assert abs(p_lon - 2.3522) < 1e-4
    assert abs(p_lat - 48.8566) < 1e-4

    k_lons, k_lats = reproject_coords_to_wgs84(
        [-213_089.885977], [1_779_029.171275], "EPSG:5070"
    )
    assert abs(k_lons[0] - (-98.4842)) < 1e-4
    assert abs(k_lats[0] - 39.0119) < 1e-4


# ─────────────────────────────────────────────────────────────────────────────
# Astra Audit Blocker & Minor Regression Tests (All 8 Blockers + 3 Minors)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("epsg", "lon", "lat"),
    [
        ("EPSG:32631", 3.0, 49.0),
        ("EPSG:2154", 3.0, 49.0),
        ("EPSG:5070", -96.0, 40.0),
    ],
)
def test_blocker1_explicit_crs_override_transforms_vector_files_once(
    tmp_path: Path, epsg: str, lon: float, lat: float
) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pyproj = pytest.importorskip("pyproj")
    CRS, Transformer = pyproj.CRS, pyproj.Transformer

    t_fwd = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    x, y = t_fwd.transform(lon, lat)
    crs_obj = CRS.from_user_input(epsg)
    code = int(epsg.split(":")[1])

    # 1. Shapefile with embedded .prj + explicit crs= override must transform ONCE!
    shp = _write_point_shapefile(tmp_path / f"pt_{code}", [(x, y)], crs_obj.to_wkt())
    fc_auto = load_geo_vector(shp)
    fc_override = load_geo_vector(shp, crs=epsg)
    for fc in (fc_auto, fc_override):
        got_lon, got_lat = fc["features"][0]["geometry"]["coordinates"]
        assert abs(got_lon - lon) < 1e-4, f"{epsg} SHP lon mismatch: {got_lon} vs {lon}"
        assert abs(got_lat - lat) < 1e-4, f"{epsg} SHP lat mismatch: {got_lat} vs {lat}"

    # 2. GeoParquet with full PROJJSON AND minimal PROJJSON + explicit crs= override must transform ONCE!
    for label, crs_dict in (
        ("full", crs_obj.to_json_dict()),
        (
            "minimal",
            {
                "type": "ProjectedCRS",
                "name": crs_obj.name,
                "id": {"authority": "EPSG", "code": code},
            },
        ),
    ):
        pq_path = tmp_path / f"pt_{code}_{label}.geoparquet"
        geo_meta = {
            "version": "1.0.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "crs": crs_dict,
                }
            },
        }
        schema = pa.schema(
            [pa.field("geometry", pa.binary())],
            metadata={b"geo": json.dumps(geo_meta).encode("utf-8")},
        )
        pq.write_table(
            pa.table({"geometry": [_wkb_point(x, y)]}, schema=schema), pq_path
        )

        fc_pq_auto = load_geo_vector(pq_path)
        fc_pq_override = load_geo_vector(pq_path, crs=epsg)
        for fc in (fc_pq_auto, fc_pq_override):
            got_lon, got_lat = fc["features"][0]["geometry"]["coordinates"]
            assert abs(got_lon - lon) < 1e-4, (
                f"{epsg} PQ({label}) lon mismatch: {got_lon} vs {lon}"
            )
            assert abs(got_lat - lat) < 1e-4, (
                f"{epsg} PQ({label}) lat mismatch: {got_lat} vs {lat}"
            )


def test_blocker2_explicit_xarray_crs_prevents_meter_longitude_unwrap() -> None:
    # Exact Astra repro: untagged 2x2 DataArray with UTM meter centers [450000, 550000]
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    da_untagged = xr.DataArray(
        arr,
        dims=("y", "x"),
        coords={"x": [450_000.0, 550_000.0], "y": [5_450_000.0, 5_350_000.0]},
    )
    da_tagged = da_untagged.assign_attrs(crs="EPSG:32631")

    meta_override = detect_xarray_geo_metadata(da_untagged, crs="EPSG:32631")
    meta_tagged = detect_xarray_geo_metadata(da_tagged)
    assert meta_override["extent"] == pytest.approx(
        (400_000.0, 600_000.0, 5_300_000.0, 5_500_000.0)
    )
    assert meta_override["extent"] == pytest.approx(meta_tagged["extent"])

    fig1, ax1 = plt.subplots(proj="plate_carree", figsize=(4.0, 4.0))
    ax1.format(lonlim=(1.0, 5.0), latlim=(47.0, 51.0), coast=False, grid=False)
    ax1.geo_raster(da_untagged, crs="EPSG:32631", interp="nearest", out_shape=(80, 80))

    fig2, ax2 = plt.subplots(proj="plate_carree", figsize=(4.0, 4.0))
    ax2.format(lonlim=(1.0, 5.0), latlim=(47.0, 51.0), coast=False, grid=False)
    ax2.geo_raster(da_tagged, interp="nearest", out_shape=(80, 80))

    v1 = np.asarray(
        json.loads(fig1._handle.to_json())["axes"][0]["series"][0]["GeoRaster"][
            "values"
        ],
        dtype=np.float64,
    )
    v2 = np.asarray(
        json.loads(fig2._handle.to_json())["axes"][0]["series"][0]["GeoRaster"][
            "values"
        ],
        dtype=np.float64,
    )
    assert np.sum(np.isfinite(v1)) == np.sum(np.isfinite(v2))
    assert np.sum(np.isfinite(v1)) > 1500
    assert np.allclose(v1[np.isfinite(v1)], v2[np.isfinite(v2)])


def test_blocker3_strict_parser_ellipsoidal_merc_ups_scale_cf_and_nonfinite() -> None:
    pyproj = pytest.importorskip("pyproj")
    Transformer = pyproj.Transformer

    # 1. Ellipsoidal Mercator `+proj=merc +datum=WGS84 +units=m` MUST NOT claim EPSG:3857!
    merc_ell = "+proj=merc +datum=WGS84 +units=m"
    assert parse_builtin_crs(merc_ell) is None
    ex, ey = Transformer.from_crs("EPSG:4326", merc_ell, always_xy=True).transform(
        0.0, 60.0
    )
    got_lon, got_lat = reproject_coords_to_wgs84([ex], [ey], merc_ell)
    assert abs(float(got_lat[0]) - 60.0) < 1e-6

    # 2. Polar Stereographic with k=0.994 (UPS) MUST NOT drop k!
    ups_north = "+proj=stere +lat_0=90 +lon_0=0 +k=0.994 +datum=WGS84"
    assert parse_builtin_crs(ups_north) is None
    ux, uy = Transformer.from_crs("EPSG:4326", ups_north, always_xy=True).transform(
        0.0, 60.0
    )
    ulon, ulat = reproject_coords_to_wgs84([ux], [uy], ups_north)
    assert abs(float(ulat[0]) - 60.0) < 1e-6

    # 3. Non-finite parameters MUST return None from native parser
    for bad in (
        "+proj=merc +a=6378137 +b=6378137 +lon_0=nan",
        "+proj=utm +zone=32 +x_0=NaN",
        "+proj=stere +lat_0=NaN +lat_ts=70",
        "EPSG:+4326",
        "EPSG:4326.1",
    ):
        assert parse_builtin_crs(bad) is None, (
            f"malformed {bad!r} must not parse natively"
        )

    # Minor #2: EPSG:4326.1 MUST NOT be accepted as geographic in Python either
    from plotato.geo_io import _is_geographic_crs

    assert _is_geographic_crs("EPSG:4326.1") is False
    assert _is_geographic_crs("EPSG:+4326") is False

    # 4. CF ellipsoidal mercator & polar_stereographic with k!=1 preserve full CF dict for pyproj
    da_cf_merc = xr.DataArray(
        np.ones((4, 4)),
        dims=("y", "x"),
        coords={
            "x": np.linspace(0.0, 100_000.0, 4),
            "y": np.linspace(8_400_000.0, 8_300_000.0, 4),
            "gm": (
                (),
                0,
                {
                    "grid_mapping_name": "mercator",
                    "longitude_of_projection_origin": 0.0,
                    "semi_major_axis": 6378137.0,
                    "inverse_flattening": 298.257223563,
                },
            ),
        },
        attrs={"grid_mapping": "gm"},
    )
    meta_merc = detect_xarray_geo_metadata(da_cf_merc)
    assert meta_merc["source_crs"] is None
    assert isinstance(meta_merc["crs"], dict)

    da_cf_ups = xr.DataArray(
        np.ones((4, 4)),
        dims=("y", "x"),
        coords={
            "x": np.linspace(-100_000.0, 100_000.0, 4),
            "y": np.linspace(100_000.0, -100_000.0, 4),
            "gm": (
                (),
                0,
                {
                    "grid_mapping_name": "polar_stereographic",
                    "latitude_of_projection_origin": 90.0,
                    "straight_vertical_longitude_from_pole": 0.0,
                    "scale_factor_at_projection_origin": 0.994,
                },
            ),
        },
        attrs={"grid_mapping": "gm"},
    )
    meta_ups = detect_xarray_geo_metadata(da_cf_ups)
    assert meta_ups["source_crs"] is None
    assert isinstance(meta_ups["crs"], dict)


def test_blocker4_rotated_pole_wkt2_and_cf_not_geographic() -> None:
    pyproj = pytest.importorskip("pyproj")
    CRS = pyproj.CRS
    from plotato.geo_io import _is_geographic_crs

    cf_rot = dict(
        grid_mapping_name="rotated_latitude_longitude",
        grid_north_pole_latitude=39.25,
        grid_north_pole_longitude=-162.0,
    )
    crs_rot = CRS.from_cf(cf_rot)
    wkt2 = crs_rot.to_wkt()

    expected_rot = "ROTATED_POLE:-162.000000000:39.250000000:0.000000000"
    assert _is_geographic_crs(wkt2) is False
    assert _is_geographic_crs(crs_rot) is False
    assert _is_geographic_crs(cf_rot) is False
    assert parse_builtin_crs(wkt2) == expected_rot
    assert parse_builtin_crs(crs_rot) == expected_rot
    assert parse_builtin_crs("EPSG:2056") is None

    # Coordinates (0, 0) in rotated pole MUST map to (18.0, 50.75), NOT (0, 0)!
    for spec in (wkt2, crs_rot, cf_rot):
        lon, lat = reproject_coords_to_wgs84([0.0], [0.0], spec)
        assert abs(float(lon[0]) - 18.0) < 1e-4
        assert abs(float(lat[0]) - 50.75) < 1e-4


def test_blocker5_webmercator_dateline_raster_fills_all_1600_pixels() -> None:
    k = 6_378_137.0 * math.pi / 180.0
    extent = (170.0 * k, 190.0 * k, -10.0 * k, 10.0 * k)
    scalar = np.full((20, 20), 1.0, dtype=np.float64)
    rgba = np.full((20, 20, 4), [20, 180, 90, 255], dtype=np.uint8)

    for clon in (0.0, 180.0):
        fig_s, ax_s = plt.subplots(proj="plate_carree", proj_kw={"lon_0": clon})
        ax_s.geo_raster(
            scalar,
            extent=extent,
            crs="EPSG:3857",
            interp="nearest",
            out_shape=(360, 720),
        )
        vals = np.asarray(
            json.loads(fig_s._handle.to_json())["axes"][0]["series"][0]["GeoRaster"][
                "values"
            ],
            dtype=np.float64,
        )
        assert int(np.sum(np.isfinite(vals))) == 1600

        fig_r, ax_r = plt.subplots(proj="plate_carree", proj_kw={"lon_0": clon})
        ax_r.geo_raster(
            rgba, extent=extent, crs="EPSG:3857", interp="nearest", out_shape=(360, 720)
        )
        out_rgba = np.asarray(
            json.loads(fig_r._handle.to_json())["axes"][0]["series"][0]["GeoRaster"][
                "rgba"
            ],
            dtype=np.uint8,
        ).reshape(360, 720, 4)
        assert int(np.sum(out_rgba[:, :, 3] > 0)) == 1600


def test_blocker6_pole_containing_epsg3413_ordinary_axes_includes_full_cap() -> None:
    affine = [-2_300_000.0, 400_000.0, 90_000.0, 1_800_000.0, 80_000.0, -320_000.0]
    grid = np.ones((20, 20), dtype=np.float64)

    fig, ax = plt.subplots()  # ordinary non-geo axes
    ax.geo_raster(
        grid, crs="EPSG:3413", affine=affine, interp="nearest", out_shape=(90, 180)
    )
    ser = json.loads(fig._handle.to_json())["axes"][0]["series"][0]["GeoRaster"]
    # x_bounds and y_bounds in PlateCarree radians or degrees must span full [-180, 180] and reach 90N!
    x0, x1 = ser["x_bounds"]
    _, y1 = ser["y_bounds"]
    assert abs(x0 - (-math.pi)) < 1e-4 or abs(x0 - (-180.0)) < 1e-4
    assert abs(x1 - math.pi) < 1e-4 or abs(x1 - 180.0) < 1e-4
    assert abs(y1 - (math.pi / 2.0)) < 1e-4 or abs(y1 - 90.0) < 1e-4


def test_blocker7_pure_tiff_user_defined_projected_crs_never_falls_back_to_4326(
    tmp_path: Path,
) -> None:
    rasterio = pytest.importorskip("rasterio")
    pyproj = pytest.importorskip("pyproj")
    Transformer = pyproj.Transformer
    from rasterio.transform import from_origin

    merc_proj = "+proj=merc +datum=WGS84 +units=m"
    cx, cy = Transformer.from_crs("EPSG:4326", merc_proj, always_xy=True).transform(
        5.0, 60.0
    )
    px = 25_000.0
    tif_path = tmp_path / "merc_userdef.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=1,
        dtype="float32",
        crs=merc_proj,
        transform=from_origin(cx - 4.0 * px, cy + 4.0 * px, px, px),
    ) as ds:
        ds.write(np.ones((1, 8, 8), dtype=np.float32))

    # Pure-Python reader MUST NOT report source_crs="EPSG:4326"!
    _, _, meta_pure = load_geotiff(tif_path, prefer_rasterio=False)
    assert meta_pure["is_geographic"] is False
    assert meta_pure["source_crs"] != "EPSG:4326"

    # Both rasterio and pure-Python readers must produce the exact same 171 valid pixels!
    counts = []
    for use_rio in (True, False):
        fig, ax = plt.subplots(proj="plate_carree", figsize=(4.0, 4.0))
        ax.format(lonlim=(3.0, 7.0), latlim=(58.0, 62.0), coast=False, grid=False)
        ax.geo_raster(
            tif_path, prefer_rasterio=use_rio, interp="nearest", out_shape=(41, 41)
        )
        vals = np.asarray(
            json.loads(fig._handle.to_json())["axes"][0]["series"][0]["GeoRaster"][
                "values"
            ],
            dtype=np.float64,
        )
        counts.append(int(np.sum(np.isfinite(vals))))
    assert counts[0] == counts[1]
    assert counts[0] > 100


@pytest.mark.parametrize("interp", ["nearest", "bilinear"])
@pytest.mark.parametrize(
    ("epsg", "center_lon", "center_lat", "lonlim", "latlim"),
    [
        ("EPSG:2154", 2.294481, 48.858370, (-1.0, 6.0), (46.5, 51.0)),
        ("EPSG:5070", -96.0, 40.0, (-100.0, -92.0), (37.5, 42.5)),
    ],
)
def test_blocker8_exotic_crs_float_rgb_nodata_masks_without_color_bleed(
    interp: str,
    epsg: str,
    center_lon: float,
    center_lat: float,
    lonlim: tuple[float, float],
    latlim: tuple[float, float],
) -> None:
    pyproj = pytest.importorskip("pyproj")
    Transformer = pyproj.Transformer

    cx, cy = Transformer.from_crs("EPSG:4326", epsg, always_xy=True).transform(
        center_lon, center_lat
    )
    extent = (cx - 200_000.0, cx + 200_000.0, cy - 200_000.0, cy + 200_000.0)

    # Exact Astra repro: float 4x4 RGB with left half (1, 0, 0) [nodata] and right half (0, 1, 0) [valid]
    rgb = np.zeros((4, 4, 3), dtype=np.float64)
    rgb[:, :2, :] = [1.0, 0.0, 0.0]
    rgb[:, 2:, :] = [0.0, 1.0, 0.0]

    fig, ax = plt.subplots(proj="plate_carree", figsize=(4.0, 4.0))
    ax.format(lonlim=lonlim, latlim=latlim, coast=False, grid=False)
    ax.geo_raster(
        rgb,
        extent=extent,
        crs=epsg,
        nodata=(1.0, 0.0, 0.0),
        interp=interp,
        out_shape=(64, 64),
    )
    out_rgba = np.asarray(
        json.loads(fig._handle.to_json())["axes"][0]["series"][0]["GeoRaster"]["rgba"],
        dtype=np.uint8,
    ).reshape(64, 64, 4)

    opaque = out_rgba[:, :, 3] > 0
    assert int(np.sum(opaque)) > 100, f"{epsg}/{interp} must render valid green half"
    # ZERO red leakage from the masked (1, 0, 0) nodata half!
    assert int(np.max(out_rgba[opaque, 0])) == 0, (
        f"{epsg}/{interp}: nodata red leaked into valid pixels (max R={np.max(out_rgba[opaque, 0])})"
    )
    assert int(np.min(out_rgba[opaque, 1])) >= 250, (
        f"{epsg}/{interp}: valid half must remain pure green"
    )
    # Left quarter of the masked footprint must be 100% transparent (alpha == 0)
    assert np.all(out_rgba[24:40, 18:26, 3] == 0)


def test_round2_full_geoparquet_projjson_and_projected_crs_dispatch_natively_without_pyproj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full PROJJSON ProjectedCRS dicts (which contain base_crs) and CRS objects for built-in
    CRSs must dispatch natively in pure Rust even when pyproj is unavailable."""
    pyproj = pytest.importorskip("pyproj")
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    from plotato import geo_io
    import builtins
    import json
    import struct

    cases = [
        (32631, (3.0, 49.0)),
        (32756, (151.2153, -33.8568)),
        (3857, (-74.006, 40.7128)),
        (3413, (-38.45, 72.58)),
        (3031, (166.6686, -77.8419)),
    ]

    # Build full PROJJSON + WKB GeoParquet files BEFORE blocking pyproj
    prepared = []
    for epsg, (lon, lat) in cases:
        crs_obj = pyproj.CRS.from_epsg(epsg)
        projjson = crs_obj.to_json_dict()
        assert "base_crs" in projjson
        tf = pyproj.Transformer.from_crs("EPSG:4326", crs_obj, always_xy=True)
        x, y = tf.transform(lon, lat)
        wkb_pt = struct.pack("<BIdd", 1, 1, float(x), float(y))
        pq_path = tmp_path / f"pt_{epsg}.parquet"
        geo_meta = {
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"],
                    "crs": projjson,
                }
            },
        }
        tbl = pa.table(
            {"geometry": [wkb_pt], "name": [f"epsg_{epsg}"]}
        ).replace_schema_metadata({b"geo": json.dumps(geo_meta).encode("utf-8")})
        pq.write_table(tbl, pq_path)
        prepared.append((epsg, lon, lat, crs_obj, projjson, pq_path))

    # Block pyproj imports completely to prove pure-Rust dispatch!
    real_import = builtins.__import__

    def _block_pyproj(name, *args, **kwargs):
        if name == "pyproj" or name.startswith("pyproj."):
            raise ImportError("blocked pyproj for native dispatch test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pyproj)

    for epsg, lon, lat, crs_obj, projjson, pq_path in prepared:
        assert geo_io.parse_builtin_crs(projjson) == f"EPSG:{epsg}"
        assert geo_io.parse_builtin_crs(crs_obj) == f"EPSG:{epsg}"
        fc = geo_io.load_geo_vector(pq_path)
        got_lon, got_lat = fc["features"][0]["geometry"]["coordinates"]
        assert got_lon == pytest.approx(lon, abs=1e-4), f"EPSG:{epsg} lon mismatch"
        assert got_lat == pytest.approx(lat, abs=1e-4), f"EPSG:{epsg} lat mismatch"


def test_round2_malformed_epsg_rejected_before_pyproj_in_vector_and_raster(
    tmp_path: Path,
) -> None:
    """Malformed EPSG strings like 'EPSG:+4326' or 'EPSG:4326.1' must raise ValueError
    in load_geo_vector and Axes.geo_raster even when pyproj is installed."""
    from plotato import geo_io

    gj_path = tmp_path / "pt.geojson"
    gj_path.write_text(
        '{"type":"FeatureCollection","features":[{"type":"Feature",'
        '"geometry":{"type":"Point","coordinates":[3.0,49.0]},"properties":{}}]}',
        encoding="utf-8",
    )
    for bad in ("EPSG:+4326", "EPSG:4326.1", "EPSG:-4326"):
        with pytest.raises(ValueError, match="invalid EPSG"):
            geo_io.load_geo_vector(gj_path, crs=bad)

        fig, ax = plt.subplots(figsize=(3.0, 2.0), proj="platecarree")
        with pytest.raises(ValueError, match="invalid EPSG"):
            ax.geo_raster(
                np.ones((4, 4), dtype=float),
                extent=(-10.0, 10.0, -10.0, 10.0),
                crs=bad,
            )
