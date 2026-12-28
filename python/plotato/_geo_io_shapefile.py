"""Shapefile, GeoPackage, DBF, and WKB vector parsing helpers."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any
from ._typing import TransformLike

from ._geo_io_crs import _is_geographic_crs, parse_builtin_crs
from ._geo_io_warp import _get_pyproj_transformer, reproject_geojson_to_wgs84

# ─────────────────────────────────────────────────────────────────────────────
# Pure-Rust Binary ESRI Shapefile (.shp + .dbf + .prj) & OGC GeoPackage Readers
# ─────────────────────────────────────────────────────────────────────────────


def _find_sibling_file(base: Path, lower_ext: str, upper_ext: str) -> Path | None:
    cand = base.with_suffix(lower_ext)
    if cand.exists():
        return cand
    cand_u = base.with_suffix(upper_ext)
    if cand_u.exists():
        return cand_u
    return None


def read_shapefile(
    path: str | os.PathLike[str],
    *,
    allow_projected: bool = False,
    crs: TransformLike | None = None,
) -> dict[str, Any]:
    """Read an ESRI Shapefile (``.shp`` + optional ``.dbf`` / ``.prj``) in pure Rust.

    Decodes Null, Point, PolyLine, Polygon (with clockwise outer rings and holes),
    and MultiPoint geometries (plus Z/M variants) alongside dBase III/IV attributes,
    with zero external GIS dependencies. Automatically inverse-projects supported
    projected ``.prj`` CRSs (or an explicit ``crs`` override) to WGS84 ``(lon, lat)``
    unless ``allow_projected=True``, falling back to ``pyproj`` when installed for
    exotic CRSs.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.shp`` file (sibling ``.dbf`` and ``.prj`` files are discovered
        automatically).
    allow_projected : bool, default False
        When ``True``, preserve native projected coordinates without reprojecting to WGS84.
    crs : str, Mapping, or CRS-like, optional
        Explicit source CRS overriding any sibling ``.prj`` file.

    Returns
    -------
    dict
        GeoJSON ``FeatureCollection`` dictionary.

    Examples
    --------
    >>> import struct, tempfile
    >>> from pathlib import Path
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     shp = Path(tmpdir) / "stations.shp"
    ...     rec = struct.pack("<Idd", 1, -122.42, 37.77)
    ...     rec_hdr = struct.pack(">II", 1, len(rec) // 2)
    ...     hdr = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(rec_hdr) + len(rec)) // 2)
    ...     hdr += struct.pack("<2i8d", 1000, 1, -122.42, 37.77, -122.42, 37.77, 0.0, 0.0, 0.0, 0.0)
    ...     shp.write_bytes(hdr + rec_hdr + rec)
    ...     fc = plt.read_shapefile(shp)
    >>> assert len(fc["features"]) == 1 and fc["features"][0]["geometry"]["type"] == "Point"
    """
    from . import _plotato

    shp_path = Path(path)
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    # Determine effective CRS: explicit `crs` override replaces sibling .prj so coordinates
    # are NEVER transformed twice!
    prj_path = _find_sibling_file(shp_path, ".prj", ".PRJ")
    prj_text: str | None = None
    if prj_path is not None:
        raw_prj = prj_path.read_text(encoding="utf-8", errors="replace").strip()
        if raw_prj:
            prj_text = raw_prj

    eff_crs: object = crs if crs is not None else prj_text
    needs_reproj = (
        eff_crs is not None and not allow_projected and not _is_geographic_crs(eff_crs)
    )
    builtin_eff = parse_builtin_crs(eff_crs) if needs_reproj else None
    if needs_reproj and builtin_eff is None:
        _get_pyproj_transformer(eff_crs, "EPSG:4326", context=f"Shapefile `{shp_path}`")

    try:
        # When no explicit CRS override and reprojection is enabled (or no .prj), let
        # Rust's read_shapefile_file read .shp/.dbf/.prj directly and reproject built-in CRSs.
        if crs is None and not allow_projected:
            fc_json = _plotato.read_shapefile(str(shp_path))
            fc = json.loads(fc_json)
            if needs_reproj and builtin_eff is None:
                fc = reproject_geojson_to_wgs84(
                    fc, eff_crs, context=f"Shapefile `{shp_path}`"
                )
            return fc

        # With explicit `crs` override or `allow_projected=True`, pass prj=None to Rust
        # so sibling .prj is never applied underneath the override.
        shp_bytes = shp_path.read_bytes()
        dbf_path = _find_sibling_file(shp_path, ".dbf", ".DBF")
        dbf_bytes = dbf_path.read_bytes() if dbf_path is not None else None
        fc = json.loads(_plotato.read_shapefile_bytes(shp_bytes, dbf_bytes, None))
    except ValueError as exc:
        msg = str(exc)
        low = msg.lower()
        if "truncated shapefile" in low or "file too short" in low:
            raise ValueError(f"Truncated ESRI Shapefile `{shp_path}`: {msg}") from exc
        if "truncated dbase" in low or "invalid dbase" in low:
            raise ValueError(f"Truncated DBF `{shp_path}`: {msg}") from exc
        raise

    if needs_reproj:
        return reproject_geojson_to_wgs84(
            fc, eff_crs, context=f"Shapefile `{shp_path}`"
        )
    return fc


load_shapefile = read_shapefile


def list_geopackage_layers(path: str | os.PathLike[str]) -> list[str]:
    """List all vector feature layer names in an OGC GeoPackage (``.gpkg``) in pure Rust.

    Requires zero GDAL, Fiona, SQLite C bindings, or GeoPandas dependencies.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.gpkg`` file.

    Returns
    -------
    list of str
        Feature layer names registered in ``gpkg_contents`` / ``gpkg_geometry_columns``.

    Examples
    --------
    >>> import sqlite3, tempfile
    >>> from pathlib import Path
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     gpkg = Path(tmpdir) / "buoys.gpkg"
    ...     con = sqlite3.connect(gpkg)
    ...     con.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT, identifier TEXT, description TEXT, last_change TEXT, min_x REAL, min_y REAL, max_x REAL, max_y REAL, srs_id INTEGER)")
    ...     con.execute("INSERT INTO gpkg_contents VALUES ('buoys', 'features', 'buoys', '', '', -125, 35, -120, 40, 4326)")
    ...     con.commit(); con.close()
    ...     layers = plt.list_geopackage_layers(gpkg)
    >>> assert layers == ["buoys"]
    """
    from . import _plotato

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoPackage not found: {p}")
    return list(_plotato.list_geopackage_layers(str(p)))


def read_geopackage(
    path: str | os.PathLike[str],
    layer: str | None = None,
    *,
    allow_projected: bool = False,
    crs: TransformLike | None = None,
) -> dict[str, Any]:
    """Read a vector feature layer from an OGC GeoPackage (``.gpkg``) in pure Rust.

    Uses Plotato's embedded pure-Rust SQLite3 B-tree reader and WKB decoder (zero GDAL,
    Fiona, or Shapely required). Automatically inverse-projects supported projected SRS
    layers (including UTM, Web Mercator, Polar Stereographic, EPSG:3035, EPSG:5070,
    EPSG:2154, EPSG:27700) to WGS84 ``(lon, lat)`` degrees.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.gpkg`` file.
    layer : str, optional
        Vector feature layer name to read (defaults to the first layer in ``gpkg_contents``).
    allow_projected : bool, default False
        When ``True``, skip optional explicit ``crs`` reprojection.
    crs : str, Mapping, or CRS-like, optional
        Optional source CRS to reproject untagged geometries into WGS84.

    Returns
    -------
    dict
        GeoJSON ``FeatureCollection`` dictionary.

    Examples
    --------
    >>> import sqlite3, struct, tempfile
    >>> from pathlib import Path
    >>> import plotato as plt
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     gpkg = Path(tmpdir) / "buoys.gpkg"
    ...     con = sqlite3.connect(gpkg)
    ...     con.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)")
    ...     con.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS84', 4326, 'EPSG', 4326, 'GEOGCS[WGS84]')")
    ...     con.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT, identifier TEXT, description TEXT, last_change TEXT, min_x REAL, min_y REAL, max_x REAL, max_y REAL, srs_id INTEGER)")
    ...     con.execute("INSERT INTO gpkg_contents VALUES ('buoys', 'features', 'buoys', '', '', -125, 35, -120, 40, 4326)")
    ...     con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, geometry_type_name TEXT, srs_id INTEGER, z TINYINT, m TINYINT)")
    ...     con.execute("INSERT INTO gpkg_geometry_columns VALUES ('buoys', 'geom', 'POINT', 4326, 0, 0)")
    ...     con.execute("CREATE TABLE buoys (fid INTEGER PRIMARY KEY, site TEXT, geom BLOB)")
    ...     gp_blob = b"GP" + bytes([0, 1]) + struct.pack("<i", 4326) + struct.pack("<BIdd", 1, 1, -122.42, 37.77)
    ...     con.execute("INSERT INTO buoys VALUES (1, 'SF-01', ?)", (gp_blob,))
    ...     con.commit(); con.close()
    ...     fc = plt.read_geopackage(gpkg, layer="buoys")
    >>> assert len(fc["features"]) == 1 and fc["features"][0]["properties"]["site"] == "SF-01"
    """
    from . import _plotato

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoPackage not found: {p}")
    fc = json.loads(_plotato.read_geopackage(str(p), layer=layer))
    if crs is not None and not allow_projected and not _is_geographic_crs(crs):
        fc = reproject_geojson_to_wgs84(fc, crs, context=f"GeoPackage `{p}`")
    return fc


load_geopackage = read_geopackage


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python Shapefile Helpers (retained for internal compatibility)
# ─────────────────────────────────────────────────────────────────────────────


def _ring_signed_area(ring: list[list[float]]) -> float:
    area = 0.0
    n = len(ring)
    if n < 3:
        return 0.0
    for i in range(n - 1):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[i + 1][0], ring[i + 1][1]
        area += (x0 * y1) - (x1 * y0)
    return 0.5 * area


def _read_dbf_records(dbf_path: Path) -> list[dict[str, object]]:
    raw = dbf_path.read_bytes()
    if len(raw) < 32:
        raise ValueError(
            f"Truncated DBF header in `{dbf_path}`: got {len(raw)} bytes, need at least 32"
        )
    num_records = struct.unpack_from("<I", raw, 4)[0]
    header_len = struct.unpack_from("<H", raw, 8)[0]
    record_len = struct.unpack_from("<H", raw, 10)[0]
    if header_len < 33 or header_len > len(raw):
        raise ValueError(
            f"Invalid or truncated DBF header length ({header_len}) in `{dbf_path}` "
            f"(file_len={len(raw)})"
        )
    if record_len == 0:
        raise ValueError(f"Invalid DBF record length 0 in `{dbf_path}`")

    fields: list[tuple[str, str, int, int]] = []
    pos = 32
    found_terminator = False
    while pos < header_len:
        if raw[pos] == 0x0D:
            found_terminator = True
            break
        if pos + 32 > header_len:
            raise ValueError(
                f"Truncated DBF field descriptor at byte {pos} in `{dbf_path}`"
            )
        name = (
            raw[pos : pos + 11]
            .split(b"\x00", 1)[0]
            .decode("utf-8", errors="replace")
            .strip()
        )
        ftype = chr(raw[pos + 11])
        flen = raw[pos + 16]
        fdec = raw[pos + 17]
        fields.append((name, ftype, flen, fdec))
        pos += 32

    if not found_terminator:
        raise ValueError(f"Missing DBF header terminator (0x0D) in `{dbf_path}`")

    expected_rec_len = 1 + sum(f[2] for f in fields)
    if expected_rec_len > record_len:
        raise ValueError(
            f"DBF field widths sum to {expected_rec_len} bytes exceeding record_len={record_len} in `{dbf_path}`"
        )

    expected_end = header_len + num_records * record_len
    if expected_end > len(raw):
        raise ValueError(
            f"Truncated DBF records in `{dbf_path}`: expected {num_records} records "
            f"({expected_end} bytes), file has {len(raw)} bytes"
        )

    records: list[dict[str, object]] = []
    rec_pos = header_len
    for _ in range(num_records):
        rec_bytes = raw[rec_pos : rec_pos + record_len]
        rec_pos += record_len
        offset = 1  # byte 0 is deletion flag
        props: dict[str, object] = {}
        for name, ftype, flen, fdec in fields:
            chunk = rec_bytes[offset : offset + flen]
            offset += flen
            text = chunk.decode("utf-8", errors="replace").strip()
            if ftype in ("N", "F"):
                if not text:
                    props[name] = None
                else:
                    try:
                        props[name] = (
                            int(text) if fdec == 0 and "." not in text else float(text)
                        )
                    except ValueError:
                        props[name] = text
            elif ftype == "L":
                props[name] = text.upper() in ("T", "Y", "1")
            else:
                props[name] = text
        records.append(props)
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python WKB Decoder & GeoParquet Reader (via pyarrow.parquet or polars)
# ─────────────────────────────────────────────────────────────────────────────


def _parse_wkb_at(buf: memoryview, offset: int) -> tuple[dict[str, Any], int]:
    buf_len = len(buf)
    if offset + 5 > buf_len:
        raise ValueError("Truncated WKB geometry buffer")
    byte_order = buf[offset]
    offset += 1
    if byte_order == 1:
        endian = "<"
    elif byte_order == 0:
        endian = ">"
    else:
        raise ValueError(f"Invalid WKB byte order flag {byte_order}")

    raw_type = struct.unpack_from(f"{endian}I", buf, offset)[0]
    offset += 4

    # Handle both EWKB bitflags and ISO WKB +1000/+2000/+3000 codes
    has_z = bool(raw_type & 0x80000000)
    has_m = bool(raw_type & 0x40000000)
    has_srid = bool(raw_type & 0x20000000)
    base_type = raw_type & 0x0FFFFFFF

    if base_type >= 3000:
        has_z = True
        has_m = True
        base_type -= 3000
    elif base_type >= 2000:
        has_m = True
        base_type -= 2000
    elif base_type >= 1000:
        has_z = True
        base_type -= 1000

    if has_srid:
        if offset + 4 > buf_len:
            raise ValueError("Truncated WKB SRID field")
        offset += 4  # skip SRID uint32

    dims = 2 + int(has_z) + int(has_m)
    pt_stride = dims * 8

    def read_u32() -> int:
        nonlocal offset
        if offset + 4 > buf_len:
            raise ValueError("Truncated WKB count header")
        val = int(struct.unpack_from(f"{endian}I", buf, offset)[0])
        offset += 4
        return val

    def read_points(n: int) -> list[list[float]]:
        nonlocal offset
        need = n * pt_stride
        if offset + need > buf_len:
            raise ValueError(
                f"Truncated WKB coordinate sequence: need {need} bytes at offset {offset}, "
                f"buffer has {buf_len} bytes"
            )
        pts: list[list[float]] = []
        for _ in range(n):
            x, y = struct.unpack_from(f"{endian}dd", buf, offset)
            offset += pt_stride
            pts.append([x, y])
        return pts

    if base_type == 1:  # Point (2D / Z / M / ZM)
        if offset + pt_stride > buf_len:
            raise ValueError(
                f"Truncated WKB Point: need {pt_stride} bytes at offset {offset}, "
                f"buffer has {buf_len} bytes"
            )
        x, y = struct.unpack_from(f"{endian}dd", buf, offset)
        offset += pt_stride
        return {"type": "Point", "coordinates": [x, y]}, offset

    if base_type == 2:  # LineString
        n_pts = read_u32()
        return {"type": "LineString", "coordinates": read_points(n_pts)}, offset

    if base_type == 3:  # Polygon
        n_rings = read_u32()
        rings: list[list[list[float]]] = []
        for _ in range(n_rings):
            n_pts = read_u32()
            rings.append(read_points(n_pts))
        return {"type": "Polygon", "coordinates": rings}, offset

    if base_type == 4:  # MultiPoint
        n_geoms = read_u32()
        coords: list[list[float]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            coords.append(sub["coordinates"])
        return {"type": "MultiPoint", "coordinates": coords}, offset

    if base_type == 5:  # MultiLineString
        n_geoms = read_u32()
        lines: list[list[list[float]]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            lines.append(sub["coordinates"])
        return {"type": "MultiLineString", "coordinates": lines}, offset

    if base_type == 6:  # MultiPolygon
        n_geoms = read_u32()
        polys: list[list[list[list[float]]]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            polys.append(sub["coordinates"])
        return {"type": "MultiPolygon", "coordinates": polys}, offset

    if base_type == 7:  # GeometryCollection
        n_geoms = read_u32()
        geoms: list[dict[str, object]] = []
        for _ in range(n_geoms):
            sub, offset = _parse_wkb_at(buf, offset)
            geoms.append(sub)
        return {"type": "GeometryCollection", "geometries": geoms}, offset

    raise ValueError(
        f"Unsupported WKB geometry type code {base_type} (raw={raw_type:#x})"
    )


def parse_wkb(data: bytes | bytearray | memoryview) -> dict[str, object]:
    """Decode OGC/ISO/EWKB geometry bytes into a GeoJSON geometry dict in pure Python.

    Parameters
    ----------
    data : bytes, bytearray, or memoryview
        Binary Well-Known Binary (WKB or PostGIS EWKB) geometry payload.

    Returns
    -------
    dict of str to Any
        Decoded GeoJSON geometry dictionary (``Point``, ``LineString``, ``Polygon``,
        ``Multi*``, or ``GeometryCollection``).
    """
    mv = memoryview(data)
    geom, end_offset = _parse_wkb_at(mv, 0)
    if end_offset > len(mv):
        raise ValueError("Truncated WKB geometry buffer")
    return geom
