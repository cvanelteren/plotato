"""End-to-end tests for publication TIFF export and pure-Rust GIS readers/auto-dispatch."""

from __future__ import annotations

import builtins
import io
import json
import sqlite3
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import plotato as plt
from plotato import _plotato
from plotato.geo_io import load_geotiff


# ---------------------------------------------------------------------------
# Helpers & pure-Python binary fixture builders (zero GDAL/Fiona/Shapely)
# ---------------------------------------------------------------------------


def _block_modules(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Block importing specified optional modules to prove pure-Rust execution."""
    real_import = builtins.__import__
    prefixes = tuple(f"{n}." for n in names)

    def _guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in names or name.startswith(prefixes):
            raise ImportError(f"{name} blocked for pure-Rust test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded)
    for mod_name in list(sys.modules):
        if mod_name in names or mod_name.startswith(prefixes):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)


def _wkb_point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _wkb_polygon(rings: list[list[tuple[float, float]]]) -> bytes:
    out = bytearray(struct.pack("<BII", 1, 3, len(rings)))
    for ring in rings:
        out.extend(struct.pack("<I", len(ring)))
        for x, y in ring:
            out.extend(struct.pack("<dd", x, y))
    return bytes(out)


def _gpkg_geom(wkb: bytes, srs_id: int) -> bytes:
    """Wrap standard WKB in an OGC GeoPackage Binary ('GP') header (little-endian, no envelope)."""
    # Magic 'GP', version 0, flags=0x01 (little-endian, empty=0, envelope=0), int32 srs_id
    return b"GP" + struct.pack("<BBi", 0, 1, srs_id) + wkb


def _write_polygon_shapefile(
    base_path: Path,
    polys: list[list[tuple[float, float]]],
    rows: list[tuple[str, float]],
    *,
    prj_wkt: str | None = None,
) -> Path:
    """Write a valid ESRI Polygon Shapefile (.shp + .dbf + optional .prj)."""
    records_bytes = bytearray()
    all_x: list[float] = []
    all_y: list[float] = []
    for idx, ring in enumerate(polys, start=1):
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        all_x.extend(xs)
        all_y.extend(ys)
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
    struct.pack_into(
        "<4d", shp_header, 36, min(all_x), min(all_y), max(all_x), max(all_y)
    )
    shp_path = base_path.with_suffix(".shp")
    shp_path.write_bytes(bytes(shp_header) + bytes(records_bytes))

    dbf_header = bytearray(32)
    dbf_header[0] = 3
    struct.pack_into("<IHH", dbf_header, 4, len(rows), 32 + 64 + 1, 1 + 12 + 8)

    def _field_desc(name: str, ftype: str, flen: int, fdec: int) -> bytes:
        b = bytearray(32)
        nb = name.encode("ascii")[:11]
        b[: len(nb)] = nb
        b[11] = ord(ftype)
        b[16] = flen
        b[17] = fdec
        return bytes(b)

    f1 = _field_desc("NAME", "C", 12, 0)
    f2 = _field_desc("SCORE", "N", 8, 2)
    recs = bytearray()
    for name, score in rows:
        recs.extend(b" ")
        recs.extend(f"{name:<12}"[:12].encode("ascii"))
        recs.extend(f"{score:>8.2f}".encode("ascii"))
    base_path.with_suffix(".dbf").write_bytes(
        bytes(dbf_header) + f1 + f2 + b"\r" + bytes(recs) + b"\x1a"
    )

    if prj_wkt is not None:
        base_path.with_suffix(".prj").write_text(prj_wkt, encoding="utf-8")
    return shp_path


def _write_multi_layer_gpkg(path: Path) -> Path:
    """Create a real multi-layer OGC GeoPackage (.gpkg) using stdlib sqlite3."""
    conn = sqlite3.connect(path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL,
                organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL,
                description TEXT
            )
            """
        )
        cur.execute(
            """
            INSERT INTO gpkg_spatial_ref_sys VALUES
            ('WGS 84', 4326, 'EPSG', 4326, 'GEOGCS["WGS 84"]', 'WGS84'),
            ('ETRS89-LAEA', 3035, 'EPSG', 3035, 'PROJCS["ETRS89-extended / LAEA Europe",AUTHORITY["EPSG","3035"]]', 'Europe LAEA')
            """
        )
        cur.execute(
            """
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                data_type TEXT NOT NULL,
                identifier TEXT,
                description TEXT DEFAULT '',
                last_change DATETIME,
                min_x DOUBLE,
                min_y DOUBLE,
                max_x DOUBLE,
                max_y DOUBLE,
                srs_id INTEGER
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL,
                column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL,
                z TINYINT NOT NULL,
                m TINYINT NOT NULL
            )
            """
        )

        # Layer 1: WGS84 polygon regions
        cur.execute(
            """
            CREATE TABLE regions (
                fid INTEGER PRIMARY KEY,
                geom BLOB,
                name TEXT,
                metric REAL
            )
            """
        )
        poly_a = _wkb_polygon(
            [[(0.0, 40.0), (10.0, 40.0), (10.0, 50.0), (0.0, 50.0), (0.0, 40.0)]]
        )
        poly_b = _wkb_polygon(
            [[(12.0, 42.0), (22.0, 42.0), (22.0, 52.0), (12.0, 52.0), (12.0, 42.0)]]
        )
        cur.execute(
            "INSERT INTO regions (fid, geom, name, metric) VALUES (?, ?, ?, ?)",
            (1, _gpkg_geom(poly_a, 4326), "Alpha", 18.5),
        )
        cur.execute(
            "INSERT INTO regions (fid, geom, name, metric) VALUES (?, ?, ?, ?)",
            (2, _gpkg_geom(poly_b, 4326), "Beta", 76.25),
        )
        cur.execute(
            "INSERT INTO gpkg_contents VALUES ('regions', 'features', 'regions', '', '2026-01-01', 0, 40, 22, 52, 4326)"
        )
        cur.execute(
            "INSERT INTO gpkg_geometry_columns VALUES ('regions', 'geom', 'POLYGON', 4326, 0, 0)"
        )

        # Layer 2: EPSG:3035 projected stations (LAEA Europe center = 10E, 52N -> 4321000, 3210000)
        cur.execute(
            """
            CREATE TABLE stations (
                fid INTEGER PRIMARY KEY,
                geometry BLOB,
                city TEXT,
                elev INTEGER
            )
            """
        )
        # Forward-project (10.0, 52.0) and (4.9, 52.37) into EPSG:3035 using Plotato's pure-Rust CRS
        xs_3035, ys_3035 = _plotato.reproject_coords_from_wgs84(
            "EPSG:3035", [10.0, 4.9], [52.0, 52.37]
        )
        cur.execute(
            "INSERT INTO stations (fid, geometry, city, elev) VALUES (?, ?, ?, ?)",
            (1, _gpkg_geom(_wkb_point(xs_3035[0], ys_3035[0]), 3035), "CenterEU", 120),
        )
        cur.execute(
            "INSERT INTO stations (fid, geometry, city, elev) VALUES (?, ?, ?, ?)",
            (2, _gpkg_geom(_wkb_point(xs_3035[1], ys_3035[1]), 3035), "Amsterdam", 2),
        )
        cur.execute(
            "INSERT INTO gpkg_contents VALUES ('stations', 'features', 'stations', '', '2026-01-01', 3900000, 3000000, 4500000, 3400000, 3035)"
        )
        cur.execute(
            "INSERT INTO gpkg_geometry_columns VALUES ('stations', 'geometry', 'POINT', 3035, 0, 0)"
        )
        conn.commit()
    finally:
        conn.close()
    return path


def _packbits_encode(data: bytes) -> bytes:
    """Simple TIFF PackBits encoder (literal runs up to 128 bytes)."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        chunk = data[i : min(i + 128, n)]
        out.append(len(chunk) - 1)
        out.extend(chunk)
        i += len(chunk)
    return bytes(out)


def _lzw_tiff_encode(data: bytes) -> bytes:
    """TIFF 6.0 MSB-first LZW encoder (9..=12-bit early-change)."""
    clear_code = 256
    eoi_code = 257
    bit_buf = 0
    bit_cnt = 0
    out = bytearray()

    def emit(code: int, width: int) -> None:
        nonlocal bit_buf, bit_cnt
        bit_buf = (bit_buf << width) | code
        bit_cnt += width
        while bit_cnt >= 8:
            bit_cnt -= 8
            out.append((bit_buf >> bit_cnt) & 0xFF)

    table: dict[bytes, int] = {bytes([i]): i for i in range(256)}
    next_code = 258
    code_width = 9
    emit(clear_code, code_width)

    if data:
        w = data[:1]
        for b in data[1:]:
            wk = w + bytes([b])
            if wk in table:
                w = wk
            else:
                emit(table[w], code_width)
                if next_code <= 4094:
                    table[wk] = next_code
                    next_code += 1
                    if next_code == (1 << code_width) and code_width < 12:
                        code_width += 1
                else:
                    emit(clear_code, code_width)
                    table = {bytes([i]): i for i in range(256)}
                    next_code = 258
                    code_width = 9
                w = bytes([b])
        emit(table[w], code_width)

    emit(eoi_code, code_width)
    if bit_cnt > 0:
        out.append((bit_buf << (8 - bit_cnt)) & 0xFF)
    return bytes(out)


def _apply_fp_predictor3_f32_le(arr_f32: np.ndarray) -> bytes:
    """Encode float32 array with TIFF Predictor=3 (byte-shuffled + horizontal delta per row).

    Matches libtiff/GDAL/plotato-geo float32 Predictor=3 (MSB plane first, LSB plane last).
    """
    arr = np.ascontiguousarray(arr_f32, dtype="<f4")
    h, w = arr.shape
    raw_be = np.ascontiguousarray(arr_f32, dtype=">f4").view(np.uint8).reshape(h, w, 4)
    out = bytearray()
    for r in range(h):
        planes = bytearray()
        for p in range(4):
            planes.extend(raw_be[r, :, p].tobytes())
        # Horizontal differencing across the whole shuffled row
        diff = bytearray(len(planes))
        diff[0] = planes[0]
        for i in range(1, len(planes)):
            diff[i] = (planes[i] - planes[i - 1]) & 0xFF
        out.extend(diff)
    return bytes(out)


def _write_encoded_geotiff(
    path: Path,
    arr_f32: np.ndarray,
    *,
    epsg: int,
    extent: tuple[float, float, float, float],
    compression: int = 1,
    predictor: int = 1,
    bigtiff: bool = False,
) -> Path:
    """Write a classic TIFF or BigTIFF float32 GeoTIFF with LZW, PackBits, or Deflate+Predictor=3."""
    arr = np.ascontiguousarray(arr_f32, dtype="<f4")
    height, width = arr.shape
    if predictor == 3:
        raw_strip = _apply_fp_predictor3_f32_le(arr)
    else:
        raw_strip = arr.tobytes()

    if compression == 1:
        strip_bytes = raw_strip
    elif compression == 5:
        strip_bytes = _lzw_tiff_encode(raw_strip)
    elif compression == 8:
        strip_bytes = zlib.compress(raw_strip)
    elif compression == 32773:
        strip_bytes = _packbits_encode(raw_strip)
    else:
        raise ValueError(f"unsupported compression {compression}")

    x0, x1, y0, y1 = extent
    scale_bytes = struct.pack("<3d", (x1 - x0) / width, (y1 - y0) / height, 0.0)
    tie_bytes = struct.pack("<6d", 0.0, 0.0, 0.0, x0, y1, 0.0)
    is_geog = epsg in (4326, 4269)
    geokeys = struct.pack(
        "<12H",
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
    )

    if not bigtiff:
        entries: list[tuple[int, int, int, bytes]] = [
            (256, 4, 1, struct.pack("<I", width)),
            (257, 4, 1, struct.pack("<I", height)),
            (258, 3, 1, struct.pack("<H", 32)),
            (259, 3, 1, struct.pack("<H", compression)),
            (262, 3, 1, struct.pack("<H", 1)),
            (273, 4, 1, b"\x00\x00\x00\x00"),  # StripOffsets patched below
            (277, 3, 1, struct.pack("<H", 1)),
            (278, 4, 1, struct.pack("<I", height)),
            (279, 4, 1, struct.pack("<I", len(strip_bytes))),
            (317, 3, 1, struct.pack("<H", predictor)),
            (339, 3, 1, struct.pack("<H", 3)),
            (33550, 12, 3, scale_bytes),
            (33922, 12, 6, tie_bytes),
            (34735, 3, 12, geokeys),
        ]
        entries.sort(key=lambda e: e[0])
        ifd_off = 8
        extra_base = ifd_off + 2 + len(entries) * 12 + 4
        extra = bytearray()
        out = bytearray(b"II" + struct.pack("<HI", 42, ifd_off))
        out.extend(struct.pack("<H", len(entries)))
        strip_patch_pos = -1
        for tag, ttype, count, payload in entries:
            out.extend(struct.pack("<HHI", tag, ttype, count))
            if len(payload) <= 4:
                if tag == 273:
                    strip_patch_pos = len(out)
                out.extend(payload.ljust(4, b"\x00"))
            else:
                off = extra_base + len(extra)
                out.extend(struct.pack("<I", off))
                extra.extend(payload)
        out.extend(struct.pack("<I", 0))
        out.extend(extra)
        strip_off = len(out)
        struct.pack_into("<I", out, strip_patch_pos, strip_off)
        out.extend(strip_bytes)
        path.write_bytes(bytes(out))
        return path

    # BigTIFF (version 43, 8-byte offsets, 20-byte IFD entries)
    entries_bt: list[tuple[int, int, int, bytes]] = [
        (256, 4, 1, struct.pack("<I", width)),
        (257, 4, 1, struct.pack("<I", height)),
        (258, 3, 1, struct.pack("<H", 32)),
        (259, 3, 1, struct.pack("<H", compression)),
        (262, 3, 1, struct.pack("<H", 1)),
        (273, 16, 1, b"\x00" * 8),  # LONG8 StripOffsets patched below
        (277, 3, 1, struct.pack("<H", 1)),
        (278, 4, 1, struct.pack("<I", height)),
        (279, 16, 1, struct.pack("<Q", len(strip_bytes))),
        (317, 3, 1, struct.pack("<H", predictor)),
        (339, 3, 1, struct.pack("<H", 3)),
        (33550, 12, 3, scale_bytes),
        (33922, 12, 6, tie_bytes),
        (34735, 3, 12, geokeys),
    ]
    entries_bt.sort(key=lambda e: e[0])
    ifd_off = 16
    extra_base = ifd_off + 8 + len(entries_bt) * 20 + 8
    extra = bytearray()
    out = bytearray(b"II" + struct.pack("<HHHQ", 43, 8, 0, ifd_off))
    out.extend(struct.pack("<Q", len(entries_bt)))
    strip_patch_pos = -1
    for tag, ttype, count, payload in entries_bt:
        out.extend(struct.pack("<HHQ", tag, ttype, count))
        if len(payload) <= 8:
            if tag == 273:
                strip_patch_pos = len(out)
            out.extend(payload.ljust(8, b"\x00"))
        else:
            off = extra_base + len(extra)
            out.extend(struct.pack("<Q", off))
            extra.extend(payload)
    out.extend(struct.pack("<Q", 0))
    out.extend(extra)
    strip_off = len(out)
    struct.pack_into("<Q", out, strip_patch_pos, strip_off)
    out.extend(strip_bytes)
    path.write_bytes(bytes(out))
    return path


# ---------------------------------------------------------------------------
# 1. Publication .tiff / .tif Figure Export Tests
# ---------------------------------------------------------------------------


def test_figure_to_tiff_dpi_modes_and_lossless_compressions(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(2.0, 1.5), dpi=100.0)
    ax.plot([0.0, 1.0, 2.0], [0.2, 1.4, 0.8], color="#1f77b4", linewidth=2.0)
    ax.format(title="Publication TIFF", xlabel="Time ($t$)", ylabel="Signal ($y$)")

    # Default LZW at 300 DPI: RGB8 journal mode + exact (300, 300) DPI tags
    tiff_300 = fig.to_tiff(dpi=300, backend="cpu")
    assert tiff_300[:4] == b"II*\x00"
    with Image.open(io.BytesIO(tiff_300)) as im300:
        assert im300.mode == "RGB"
        assert im300.size == (600, 450)
        dpi_x, dpi_y = im300.info["dpi"]
        assert abs(dpi_x - 300.0) < 1e-3
        assert abs(dpi_y - 300.0) < 1e-3
        assert im300.info.get("compression") == "tiff_lzw"
        arr_lzw = np.asarray(im300)

    # Exact lossless round-trip vs raw RGBA buffer at 300 DPI
    ref_rgba_300 = fig.to_rgba(dpi=300, backend="cpu")
    assert np.array_equal(arr_lzw, ref_rgba_300[..., :3])

    # 600 DPI Deflate + RGB8
    tiff_600 = fig.to_tiff(dpi=600, compression="deflate", backend="cpu", alpha=False)
    with Image.open(io.BytesIO(tiff_600)) as im600:
        assert im600.mode == "RGB"
        assert im600.size == (1200, 900)
        dpi_x, dpi_y = im600.info["dpi"]
        assert abs(dpi_x - 600.0) < 1e-3
        assert abs(dpi_y - 600.0) < 1e-3
        assert im600.info.get("compression") in ("tiff_adobe_deflate", "tiff_deflate")

    # Uncompressed + explicit alpha=True -> RGBA8 lossless round-trip
    tiff_rgba = fig.to_tiff(dpi=150, compression="none", backend="cpu", alpha=True)
    ref_rgba_150 = fig.to_rgba(dpi=150, backend="cpu")
    with Image.open(io.BytesIO(tiff_rgba)) as im_rgba:
        assert im_rgba.mode == "RGBA"
        assert im_rgba.size == (300, 225)
        dpi_x, dpi_y = im_rgba.info["dpi"]
        assert abs(dpi_x - 150.0) < 1e-3
        assert abs(dpi_y - 150.0) < 1e-3
        assert np.array_equal(np.asarray(im_rgba), ref_rgba_150)

    # fig.save() to .tiff, .tif, transparent=True, and BytesIO buffer
    out_tiff = tmp_path / "figure.tiff"
    ret = fig.save(out_tiff, dpi=300, compression="lzw", backend="cpu")
    assert ret == out_tiff
    with Image.open(out_tiff) as im_disk:
        assert im_disk.mode == "RGB"
        assert im_disk.size == (600, 450)
        assert abs(im_disk.info["dpi"][0] - 300.0) < 1e-3

    out_tif_trans = tmp_path / "transparent.tif"
    fig.save(
        out_tif_trans, dpi=150, compression="deflate", transparent=True, backend="cpu"
    )
    with Image.open(out_tif_trans) as im_t:
        assert im_t.mode == "RGBA"
        arr_t = np.asarray(im_t)
        assert arr_t[0, 0, 3] == 0  # transparent figure corner

    buf = io.BytesIO()
    assert fig.save(buf, format="tiff", dpi=150, backend="cpu") is None
    buf.seek(0)
    with Image.open(buf) as im_buf:
        assert im_buf.mode == "RGB"
        assert im_buf.size == (300, 225)

    # Validation errors
    with pytest.raises(ValueError, match="compression"):
        fig.to_tiff(compression="jpeg")
    with pytest.raises(ValueError, match="dpi"):
        fig.to_tiff(dpi=-10.0)


def test_facet_and_grammar_tiff_export(tmp_path: Path) -> None:
    # Grammar.to_tiff + Grammar.save(".tiff")
    g = plt.grammar(
        {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 3.0]}, x="x", y="y"
    ).geom_line()
    g_bytes = g.to_tiff(dpi=150, compression="lzw", backend="cpu")
    with Image.open(io.BytesIO(g_bytes)) as im:
        assert im.mode == "RGB"
        assert abs(im.info["dpi"][0] - 150.0) < 1e-3
    g_path = tmp_path / "grammar.tiff"
    g.save(g_path, dpi=150, backend="cpu")
    assert g_path.exists() and g_path.stat().st_size > 200

    # FacetGrid.to_tiff + FacetGrid.save(".tif")
    fg = plt.facet(
        {
            "x": [0.0, 1.0, 0.0, 1.0],
            "y": [1.0, 2.0, 2.0, 1.0],
            "g": ["A", "A", "B", "B"],
        },
        x="x",
        y="y",
        col="g",
        kind="line",
    )
    f_bytes = fg.to_tiff(dpi=120, compression="deflate", backend="cpu")
    with Image.open(io.BytesIO(f_bytes)) as im_f:
        assert im_f.mode == "RGB"
        assert abs(im_f.info["dpi"][0] - 120.0) < 1e-3
    f_path = tmp_path / "facet.tif"
    fg.save(f_path, dpi=120, backend="cpu")
    assert f_path.exists() and f_path.stat().st_size > 200


# ---------------------------------------------------------------------------
# 2. Pure-Rust Shapefile, GeoPackage, and GeoParquet Readers + Auto-Dispatch
# ---------------------------------------------------------------------------


def test_read_shapefile_projected_epsg3035_and_axes_auto_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_modules(monkeypatch, "pyproj")

    # Build a European polygon in EPSG:3035 (LAEA Europe) around (10E, 52N)
    wgs_ring = [
        (8.0, 50.0),
        (8.0, 54.0),
        (12.0, 54.0),
        (12.0, 50.0),
        (8.0, 50.0),
    ]
    xs_3035, ys_3035 = _plotato.reproject_coords_from_wgs84(
        "EPSG:3035", [p[0] for p in wgs_ring], [p[1] for p in wgs_ring]
    )
    proj_ring = list(zip(xs_3035, ys_3035))
    epsg3035_wkt = (
        'PROJCS["ETRS89-extended / LAEA Europe",'
        'GEOGCS["ETRS89",DATUM["European_Terrestrial_Reference_System_1989",'
        'SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433]],'
        'PROJECTION["Lambert_Azimuthal_Equal_Area"],'
        'PARAMETER["latitude_of_center",52],PARAMETER["longitude_of_center",10],'
        'PARAMETER["false_easting",4321000],PARAMETER["false_northing",3210000],'
        'UNIT["metre",1],AUTHORITY["EPSG","3035"]]'
    )
    shp_path = _write_polygon_shapefile(
        tmp_path / "eu_laea",
        [proj_ring],
        [("CentralEU", 42.5)],
        prj_wkt=epsg3035_wkt,
    )

    fc = plt.read_shapefile(shp_path)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 1
    feat = fc["features"][0]
    assert feat["properties"]["NAME"] == "CentralEU"
    assert abs(float(feat["properties"]["SCORE"]) - 42.5) < 1e-6
    coords = feat["geometry"]["coordinates"][0]
    lons = [pt[0] for pt in coords]
    lats = [pt[1] for pt in coords]
    assert abs(min(lons) - 8.0) < 1e-3
    assert abs(max(lons) - 12.0) < 1e-3
    assert abs(min(lats) - 50.0) < 1e-3
    assert abs(max(lats) - 54.0) < 1e-3

    # Direct bytes PyO3 wrapper
    fc_bytes = json.loads(
        _plotato.read_shapefile_bytes(
            shp_path.read_bytes(),
            shp_path.with_suffix(".dbf").read_bytes(),
            epsg3035_wkt,
        )
    )
    assert len(fc_bytes["features"]) == 1

    # Auto-dispatch via ax.geojson("*.shp") and ax.choropleth("*.shp", "SCORE")
    fig, ax = plt.subplots(proj="robinson", figsize=(4.0, 2.5))
    ax.geojson(shp_path, facecolor="#4c78a8", edgecolor="#111111")
    svg = fig.to_svg()
    assert svg.startswith("<svg") and "<path" in svg

    fig2, ax2 = plt.subplots(proj="plate_carree", figsize=(4.0, 2.5))
    m = ax2.choropleth(shp_path, "SCORE", cmap="Viridis", colorbar=True)
    assert m.vmin <= 42.5 <= m.vmax
    assert fig2.to_svg().startswith("<svg")


def test_read_geopackage_layers_projected_crs_and_auto_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_modules(monkeypatch, "pyproj")

    gpkg_path = _write_multi_layer_gpkg(tmp_path / "europe.gpkg")

    layers = plt.list_geopackage_layers(gpkg_path)
    assert layers == ["regions", "stations"]

    # Default first layer ("regions")
    fc_regions = plt.read_geopackage(gpkg_path)
    assert fc_regions["type"] == "FeatureCollection"
    assert len(fc_regions["features"]) == 2
    names = {f["properties"]["name"] for f in fc_regions["features"]}
    assert names == {"Alpha", "Beta"}

    # Explicit projected layer ("stations", EPSG:3035 -> auto-reprojected to WGS84)
    fc_stations = plt.read_geopackage(gpkg_path, layer="stations")
    assert len(fc_stations["features"]) == 2
    by_city = {
        f["properties"]["city"]: f["geometry"]["coordinates"]
        for f in fc_stations["features"]
    }
    assert abs(by_city["CenterEU"][0] - 10.0) < 1e-4
    assert abs(by_city["CenterEU"][1] - 52.0) < 1e-4
    assert abs(by_city["Amsterdam"][0] - 4.9) < 1e-4
    assert abs(by_city["Amsterdam"][1] - 52.37) < 1e-4

    # Bytes PyO3 wrapper
    assert _plotato.list_geopackage_layers_bytes(gpkg_path.read_bytes()) == [
        "regions",
        "stations",
    ]

    # Auto-dispatch via ax.geojson("*.gpkg", layer=...) and ax.choropleth("*.gpkg", ..., layer=...)
    fig, ax = plt.subplots(proj="robinson", figsize=(4.0, 2.5))
    ax.geojson(gpkg_path, layer="regions", facecolor="#72b7b2", edgecolor="#222222")
    ax.geojson(gpkg_path, layer="stations", color="#e45756", size=30.0)
    assert fig.to_svg().startswith("<svg")

    fig2, ax2 = plt.subplots(proj="plate_carree", figsize=(4.0, 2.5))
    m = ax2.choropleth(
        gpkg_path, "metric", layer="regions", cmap="Plasma", colorbar=True
    )
    assert abs(m.vmin - 18.5) < 1e-6
    assert abs(m.vmax - 76.25) < 1e-6
    assert fig2.to_svg().startswith("<svg")


def test_read_geoparquet_and_auto_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    has_pa = True
    has_pl = True
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        has_pa = False
    try:
        import polars as pl
    except ImportError:
        has_pl = False

    if not has_pa and not has_pl:
        pytest.skip("Neither pyarrow nor polars is installed")

    _block_modules(monkeypatch, "pyproj")

    # Build a projected EPSG:5070 (CONUS Albers) GeoParquet file
    xs_5070, ys_5070 = _plotato.reproject_coords_from_wgs84(
        "EPSG:5070",
        [-98.0, -94.0, -94.0, -98.0, -98.0],
        [37.0, 37.0, 40.0, 40.0, 37.0],
    )
    poly_wkb = _wkb_polygon([list(zip(xs_5070, ys_5070))])
    pq_path = tmp_path / "conus.geoparquet"

    if has_pa:
        geo_meta = {
            "version": "1.0.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "crs": {
                        "type": "ProjectedCRS",
                        "name": "NAD83 / Conus Albers",
                        "id": {"authority": "EPSG", "code": 5070},
                    },
                }
            },
        }
        schema = pa.schema(
            [
                pa.field("region", pa.string()),
                pa.field("score", pa.float64()),
                pa.field("geometry", pa.binary()),
            ],
            metadata={b"geo": json.dumps(geo_meta).encode("utf-8")},
        )
        pq.write_table(
            pa.table(
                {"region": ["Kansas"], "score": [64.0], "geometry": [poly_wkb]},
                schema=schema,
            ),
            pq_path,
        )
        fc = plt.read_geoparquet(pq_path)
    else:
        df = pl.DataFrame(
            {"region": ["Kansas"], "score": [64.0], "geometry": [poly_wkb]}
        )
        df.write_parquet(pq_path)
        fc = plt.read_geoparquet(pq_path, crs="EPSG:5070")

    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 1
    assert fc["features"][0]["properties"]["region"] == "Kansas"
    ring = fc["features"][0]["geometry"]["coordinates"][0]
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    assert abs(min(lons) - (-98.0)) < 1e-3
    assert abs(max(lons) - (-94.0)) < 1e-3
    assert abs(min(lats) - 37.0) < 1e-3
    assert abs(max(lats) - 40.0) < 1e-3

    # Auto-dispatch via ax.geojson("*.geoparquet") and ax.choropleth("*.geoparquet", "score")
    fig, ax = plt.subplots(proj="plate_carree", figsize=(4.0, 2.5))
    ax.geojson(pq_path, facecolor="#54a24b", edgecolor="#111111")
    assert fig.to_svg().startswith("<svg")

    fig2, ax2 = plt.subplots(proj="plate_carree", figsize=(4.0, 2.5))
    m = ax2.choropleth(pq_path, "score", cmap="Viridis", colorbar=True)
    assert abs(m.vmin - 64.0) < 1e-6

    # Helpful ImportError when neither pyarrow nor polars is available
    _block_modules(monkeypatch, "pyarrow", "polars")
    with pytest.raises(ImportError, match="pyarrow.*polars"):
        plt.read_geoparquet(pq_path)


# ---------------------------------------------------------------------------
# 3. End-to-End Python GeoTIFF (LZW, PackBits, Predictor=3, BigTIFF) & Regional CRS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,epsg,center_lonlat,compression,predictor,bigtiff",
    [
        ("lzw_epsg3035", 3035, (10.0, 52.0), 5, 1, False),
        ("packbits_epsg5070", 5070, (-96.0, 39.0), 32773, 1, False),
        ("pred3_epsg2154", 2154, (2.35, 48.86), 8, 3, False),
        ("bigtiff_epsg27700", 27700, (-1.5, 53.0), 1, 1, True),
    ],
)
def test_geotiff_real_world_codecs_and_regional_crs_into_geo_imshow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    epsg: int,
    center_lonlat: tuple[float, float],
    compression: int,
    predictor: int,
    bigtiff: bool,
) -> None:
    _block_modules(monkeypatch, "pyproj", "rasterio")

    lon0, lat0 = center_lonlat
    cx, cy = _plotato.reproject_coords_from_wgs84(f"EPSG:{epsg}", [lon0], [lat0])
    half_m = 150_000.0
    extent = (cx[0] - half_m, cx[0] + half_m, cy[0] - half_m, cy[0] + half_m)

    yy, xx = np.meshgrid(
        np.linspace(10.0, 50.0, 12, dtype=np.float32),
        np.linspace(0.0, 10.0, 16, dtype=np.float32),
        indexing="ij",
    )
    grid = (yy + xx).astype(np.float32)

    tif_path = _write_encoded_geotiff(
        tmp_path / f"{label}.tif",
        grid,
        epsg=epsg,
        extent=extent,
        compression=compression,
        predictor=predictor,
        bigtiff=bigtiff,
    )

    loaded, det_ext, meta = load_geotiff(tif_path, prefer_rasterio=False)
    assert meta["reader"] == "rust_geotiff"
    assert meta["source_crs"] == f"EPSG:{epsg}"
    assert loaded.shape == grid.shape
    assert np.allclose(loaded, grid, atol=1e-4)
    assert abs(det_ext[0] - extent[0]) < 1.0

    # End-to-end into ax.geo_imshow without rasterio or pyproj
    fig, ax = plt.subplots(proj="plate_carree", figsize=(4.0, 3.0))
    ax.format(
        lonlim=(lon0 - 3.0, lon0 + 3.0),
        latlim=(lat0 - 2.0, lat0 + 2.0),
        coast=False,
        grid=False,
    )
    m = ax.geo_imshow(tif_path, cmap="Viridis", out_shape=(48, 64))
    assert np.isfinite(m.vmin) and np.isfinite(m.vmax) and m.vmax > m.vmin

    spec = json.loads(fig._handle.to_json())
    raster_vals = np.asarray(
        spec["axes"][0]["series"][0]["GeoRaster"]["values"], dtype=np.float64
    )
    finite_vals = raster_vals[np.isfinite(raster_vals)]
    assert finite_vals.size > 100
    assert float(np.min(finite_vals)) >= 9.0
    assert float(np.max(finite_vals)) <= 61.0
    assert fig.to_svg().startswith("<svg")
