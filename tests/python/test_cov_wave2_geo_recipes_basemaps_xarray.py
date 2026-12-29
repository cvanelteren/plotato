"""Wave 2 behavioral coverage for geo_recipes, basemaps, GeoTIFF/TopoJSON/GeoParquet, and cf_plot."""

from __future__ import annotations

import io
import json
import struct
import types
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from plotato._geo_io_geotiff import _load_geotiff_pure_python, load_geotiff
from plotato._geo_io_natural_earth import (
    load_natural_earth,
    load_topojson,
    read_geoparquet,
)
from plotato._xarray_cf_plot import _prepare_geo_field, cf_plot
from plotato.basemaps import (
    _decode_png_stdlib,
    _decode_tile_rgba,
    _infer_axes_lonlat_extent,
    _resolve_cache_dir,
    _resolve_provider,
    _select_basemap_zoom,
    add_basemap,
)
from plotato.geo_recipes import _pole_safe_thin_grid, geo_stipple, weather_front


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


def _make_png_with_filter(width: int, height: int, ctype: int, filt: int) -> bytes:
    """Build a valid 8-bit PNG using the requested filter type (0..4) for stdlib decoder tests."""
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    raw_rows = bytearray()
    for r in range(height):
        raw_rows.append(filt)
        for c in range(width * bpp):
            raw_rows.append((r * 17 + c * 31) & 0xFF)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, ctype, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _write_uncompressed_geotiff(
    path: Path,
    arr: np.ndarray,
    *,
    pixel_scale: tuple[float, float, float] = (1.0, 1.0, 0.0),
    tiepoint: tuple[float, ...] = (0.0, 0.0, 0.0, -10.0, 20.0, 0.0),
    nodata: str | None = None,
) -> None:
    """Write a minimal valid uncompressed baseline GeoTIFF for pure-Python decoder tests."""
    if arr.ndim == 2:
        height, width = arr.shape
        spp = 1
    else:
        height, width, spp = arr.shape
    bps = arr.dtype.itemsize * 8
    sf = (
        3
        if np.issubdtype(arr.dtype, np.floating)
        else (2 if np.issubdtype(arr.dtype, np.signedinteger) else 1)
    )
    pixel_bytes = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes()

    # Build IFD entries; extra data payloads placed right after IFD
    entries: list[tuple[int, int, int, bytes | int]] = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, spp, struct.pack(f"<{spp}H", *([bps] * spp)) if spp > 1 else bps),
        (259, 3, 1, 1),  # uncompressed
        (273, 4, 1, 0),  # StripOffsets placeholder
        (277, 3, 1, spp),
        (279, 4, 1, len(pixel_bytes)),
        (284, 3, 1, 1),  # chunky planar config
        (339, 3, spp, struct.pack(f"<{spp}H", *([sf] * spp)) if spp > 1 else sf),
        (33550, 12, 3, struct.pack("<3d", *pixel_scale)),
        (33922, 12, 6, struct.pack("<6d", *tiepoint)),
    ]
    if nodata is not None:
        nb = nodata.encode("ascii") + b"\x00"
        entries.append((42113, 2, len(nb), nb))
    entries.sort(key=lambda e: e[0])

    ifd_offset = 8
    ifd_size = 2 + len(entries) * 12 + 4
    data_cursor = ifd_offset + ifd_size
    extra_blobs = bytearray()

    # Reserve pixel strip at end after extra tag payloads
    resolved: list[tuple[int, int, int, bytes]] = []
    for tag, typ, cnt, val in entries:
        if tag == 273:
            resolved.append((tag, typ, cnt, b""))
            continue
        if isinstance(val, int):
            vbytes = struct.pack("<I", val)
        else:
            if len(val) <= 4:
                vbytes = val.ljust(4, b"\x00")
            else:
                off = data_cursor + len(extra_blobs)
                extra_blobs.extend(val)
                if len(extra_blobs) % 2:
                    extra_blobs.append(0)
                vbytes = struct.pack("<I", off)
        resolved.append((tag, typ, cnt, vbytes))

    strip_offset = data_cursor + len(extra_blobs)
    out = bytearray(b"II" + struct.pack("<HI", 42, ifd_offset))
    out.extend(struct.pack("<H", len(resolved)))
    for tag, typ, cnt, vbytes in resolved:
        if tag == 273:
            vbytes = struct.pack("<I", strip_offset)
        out.extend(struct.pack("<HHI", tag, typ, cnt) + vbytes)
    out.extend(struct.pack("<I", 0))
    out.extend(extra_blobs)
    out.extend(pixel_bytes)
    path.write_bytes(bytes(out))


def test_geo_recipes_stipple_thinning_and_weather_front() -> None:
    lon = np.linspace(-60.0, 60.0, 12)
    lat = np.linspace(-40.0, 40.0, 9)
    pvals = np.linspace(0.005, 0.2, lon.size * lat.size).reshape(lat.size, lon.size)
    da = types.SimpleNamespace(
        values=pvals,
        dims=("lat", "lon"),
        coords={
            "lon": types.SimpleNamespace(values=lon, attrs={"units": "degrees_east"}),
            "lat": types.SimpleNamespace(values=lat, attrs={"units": "degrees_north"}),
        },
        attrs={},
    )

    fig, axs = plt.subplots(ncols=2, proj="plate_carree", figsize=(7.0, 3.2))
    # Duck-typed DataArray pvalues auto-detection + alpha threshold
    geo_stipple(axs[0], da, alpha=0.05)
    # Explicit 1D lon/lat + 2D mask (both (nlat, nlon) and transposed (nlon, nlat)) + 1D scatter
    geo_stipple(axs[0], lon, lat, pvalues=pvals, alpha_level=0.03, color="#dc2626")
    geo_stipple(axs[1], lon, lat, mask=(pvals.T < 0.05), color="#2563eb")
    geo_stipple(
        axs[1],
        np.array([0.0, 10.0, 20.0]),
        np.array([5.0, 15.0, 25.0]),
        np.array([True, False, True]),
    )

    # Pole-safe thinning & weather front variants
    lon2d, lat2d = np.meshgrid(
        np.linspace(-180.0, 180.0, 20), np.linspace(-80.0, 80.0, 12)
    )
    tlon, tlat = _pole_safe_thin_grid(
        lon2d,
        lat2d,
        np.ones_like(lon2d, dtype=bool),
        stride_lat=1,
        stride_lon=1,
        pole_safe=True,
        min_spacing_deg=15.0,
    )
    assert tlon.size > 0 and tlon.size == tlat.size

    weather_front(
        axs[1], [-30.0, -10.0, 10.0, 30.0], [10.0, 18.0, 22.0, 15.0], kind="cold"
    )
    weather_front(
        axs[1], [-30.0, -10.0, 10.0, 30.0], [-15.0, -10.0, -5.0, -12.0], kind="warm"
    )
    weather_front(axs[0], [-20.0, 0.0, 20.0], [-20.0, -15.0, -25.0], kind="stationary")

    with pytest.raises(ValueError, match="requires either"):
        geo_stipple(axs[0], lon, lat)
    with pytest.raises(TypeError, match="expects"):
        geo_stipple(axs[0], lon)
    with pytest.raises(ValueError, match="does not match"):
        geo_stipple(axs[0], lon, lat, np.ones((2, 2), dtype=bool))

    svg = fig.to_svg()
    assert "#dc2626" in svg and "#2563eb" in svg


def test_basemaps_stdlib_png_decoder_and_offline_add_basemap(tmp_path: Path) -> None:
    from PIL import Image

    # Exercise all 5 PNG filter modes + grayscale, gray+alpha, RGB, RGBA in _decode_png_stdlib
    for filt in (0, 1, 2, 3, 4):
        for ctype in (0, 2, 4, 6):
            raw_png = _make_png_with_filter(6, 5, ctype=ctype, filt=filt)
            arr = _decode_png_stdlib(raw_png)
            with Image.open(io.BytesIO(raw_png)) as pil_img:
                ref_rgba = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)
            assert arr.shape == (5, 6, 4) and arr.dtype == np.uint8
            assert int(arr.sum()) > 0
            assert np.array_equal(arr, ref_rgba)

    with pytest.raises(ValueError, match="not a valid PNG"):
        _decode_png_stdlib(b"not-a-png")

    # _decode_tile_rgba with ndarray (RGB, RGBA, invalid) & PNG bytes
    rgb_tile = np.full((8, 8, 3), 120, dtype=np.uint8)
    dec_rgb = _decode_tile_rgba(rgb_tile)
    assert dec_rgb.shape == (8, 8, 4) and int(dec_rgb[0, 0, 3]) == 255
    dec_rgba = _decode_tile_rgba(np.full((8, 8, 4), 200, dtype=np.uint8))
    assert dec_rgba.shape == (8, 8, 4)
    with pytest.raises(ValueError, match="shape"):
        _decode_tile_rgba(np.zeros((8, 8), dtype=np.uint8))

    assert _select_basemap_zoom((-10.0, 10.0), (-10.0, 10.0), target_px=400) >= 0
    prov_name, prov_url, _, max_z = _resolve_provider("osm")
    assert prov_name == "osm" and "https://" in prov_url and max_z >= 18
    assert _resolve_cache_dir(tmp_path) == tmp_path

    # Offline add_basemap using custom fetcher + tmp_path tile cache
    sample_png = _make_png_with_filter(16, 16, ctype=6, filt=0)
    calls: list[str] = []

    def _offline_fetcher(z: int, x: int, y: int, url: str) -> bytes:
        calls.append(url)
        return sample_png

    fig, ax = plt.subplots(proj="mercator", figsize=(3.5, 3.0))
    ax.format(lonlim=(-10.0, 10.0), latlim=(-10.0, 10.0))
    lon_ext, lat_ext = _infer_axes_lonlat_extent(ax, None)
    assert lon_ext[0] < lon_ext[1] and lat_ext[0] < lat_ext[1]
    res = add_basemap(
        ax,
        "osm",
        zoom=1,
        cache_dir=tmp_path,
        tile_fetcher=_offline_fetcher,
    )
    assert res is not None and len(calls) >= 1
    assert "<image" in fig.to_svg()


def test_geo_io_geotiff_topojson_geoparquet_and_natural_earth(tmp_path: Path) -> None:
    # Synthetic uncompressed uint8, float32, and RGB GeoTIFFs in tmp_path
    f_u8 = tmp_path / "dem_u8.tif"
    _write_uncompressed_geotiff(
        f_u8, np.arange(20, dtype=np.uint8).reshape(4, 5), nodata="0"
    )
    arr_u8, ext_u8, meta_u8 = _load_geotiff_pure_python(f_u8)
    assert (
        arr_u8.shape == (4, 5)
        and len(ext_u8) == 4
        and meta_u8["reader"] == "pure_python"
    )

    f_f32 = tmp_path / "dem_f32.tif"
    _write_uncompressed_geotiff(
        f_f32,
        np.linspace(-5.0, 5.0, 12, dtype=np.float32).reshape(3, 4),
        pixel_scale=(-1.0, -1.0, 0.0),
    )
    arr_f32, _, _ = _load_geotiff_pure_python(f_f32)
    assert arr_f32.shape == (3, 4)
    arr_f32_top, _, _ = load_geotiff(f_u8, prefer_rasterio=False)
    assert arr_f32_top.shape == (4, 5)

    f_rgb = tmp_path / "rgb.tif"
    _write_uncompressed_geotiff(f_rgb, np.full((3, 4, 3), 128, dtype=np.uint8))
    arr_rgb, _, _ = _load_geotiff_pure_python(f_rgb)
    assert arr_rgb.shape == (3, 4, 3)
    arr_b2, _, _ = _load_geotiff_pure_python(f_rgb, band=2)
    assert arr_b2.shape == (3, 4)

    # Synthetic TopoJSON file
    topo = {
        "type": "Topology",
        "transform": {"scale": [1.0, 1.0], "translate": [0.0, 0.0]},
        "objects": {
            "regions": {
                "type": "GeometryCollection",
                "geometries": [
                    {
                        "type": "Polygon",
                        "properties": {"name": "BoxA"},
                        "arcs": [[0]],
                    }
                ],
            }
        },
        "arcs": [[[0, 0], [10, 0], [0, 10], [-10, 0], [0, -10]]],
    }
    topo_path = tmp_path / "sample.topojson"
    topo_path.write_text(json.dumps(topo), encoding="utf-8")
    fc_topo = load_topojson(topo_path)
    assert fc_topo["type"] == "FeatureCollection" and len(fc_topo["features"]) == 1

    # Synthetic GeoParquet with WKB Point geometry via pyarrow (in base [test])
    import pyarrow as pa
    import pyarrow.parquet as pq

    wkb_point = struct.pack("<BIdd", 1, 1, 12.5, 45.0)
    tbl = pa.table(
        {"name": ["SiteA"], "geometry": pa.array([wkb_point], type=pa.binary())}
    )
    gpq_path = tmp_path / "sites.parquet"
    pq.write_table(tbl, gpq_path)
    fc_gpq = read_geoparquet(gpq_path)
    assert fc_gpq["type"] == "FeatureCollection" and len(fc_gpq["features"]) == 1

    # Bundled Natural Earth coastlines
    ne_fc = load_natural_earth("coastlines")
    assert ne_fc["requested"] == "110m" and len(ne_fc["lines"]) > 0


def test_xarray_cf_plot_duck_typed_geo_1d_and_errors() -> None:
    lon = np.linspace(-180.0, 170.0, 18)
    lat = np.linspace(-75.0, 75.0, 11)
    anom = 2.0 * np.sin(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]

    # 3D with singleton time axis -> exercises singleton squeezing in _prepare_geo_field
    da_3d = types.SimpleNamespace(
        values=anom[None, :, :],
        dims=("time", "lat", "lon"),
        name="sst_anom",
        coords={
            "time": types.SimpleNamespace(values=np.array([0.0]), attrs={}),
            "lat": types.SimpleNamespace(values=lat, attrs={"units": "degrees_north"}),
            "lon": types.SimpleNamespace(values=lon, attrs={"units": "degrees_east"}),
        },
        attrs={"long_name": "SST anomaly", "units": "K"},
    )
    from plotato._xarray_cf_metadata import extract_cf_metadata

    lon_p, lat_p, z_p = _prepare_geo_field(
        da_3d, extract_cf_metadata(da_3d), cyclic_wrap=True
    )
    assert z_p.shape[0] == lat.size and lon_p.size >= lon.size

    # 2D geo cf_plot across contourf, pcolormesh, and contour
    da_2d = types.SimpleNamespace(
        values=anom,
        dims=("lat", "lon"),
        name="sst_anom",
        coords={
            "lat": types.SimpleNamespace(values=lat, attrs={"units": "degrees_north"}),
            "lon": types.SimpleNamespace(values=lon, attrs={"units": "degrees_east"}),
        },
        attrs={"long_name": "SST anomaly", "units": "K"},
    )
    fig_cf, _ = cf_plot(
        da_2d,
        kind="contourf",
        proj="plate_carree",
        levels=7,
        borders=True,
        grid=True,
        labels=True,
    )
    assert "SST anomaly" in fig_cf.to_svg()

    fig_pm, ax_pm = plt.subplots(proj="eqearth", figsize=(4.0, 2.5))
    cf_plot(
        da_2d,
        kind="pcolormesh",
        ax=ax_pm,
        vmin=-2.0,
        vmax=2.0,
        vcenter=0.0,
        cmap="coolwarm",
    )
    assert "<path" in fig_pm.to_svg()

    # 1D non-geo CF DataArray -> line plot
    t = np.linspace(0.0, 10.0, 20)
    da_1d = types.SimpleNamespace(
        values=np.sin(t),
        dims=("time",),
        name="index",
        coords={
            "time": types.SimpleNamespace(
                values=t, attrs={"long_name": "Time", "units": "days"}
            )
        },
        attrs={"long_name": "Climate Index", "units": "1"},
    )
    fig_1d, _ = cf_plot(da_1d, title="Index Series")
    assert "Index Series" in fig_1d.to_svg()

    # Error path in _prepare_geo_field for non-geo array
    with pytest.raises(ValueError, match="longitude/latitude"):
        _prepare_geo_field(da_1d, extract_cf_metadata(da_1d))
