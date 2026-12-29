"""Wave 3 behavioral tests for _geo_io_shapefile, _geo_io_natural_earth, and _geo_io_antimeridian."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from plotato._geo_io_antimeridian import (
    _normalize_geojson_obj,
    add_cyclic,
    load_geo_vector,
)
from plotato._geo_io_natural_earth import (
    load_natural_earth,
    load_topojson,
    read_geoparquet,
)
from plotato._geo_io_shapefile import (
    _find_sibling_file,
    _read_dbf_records,
    parse_wkb,
)


def _wkb_point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _wkb_linestring(pts: list[tuple[float, float]]) -> bytes:
    body = b"".join(struct.pack("<dd", x, y) for x, y in pts)
    return struct.pack("<BII", 1, 2, len(pts)) + body


def _wkb_polygon(ring: list[tuple[float, float]]) -> bytes:
    body = b"".join(struct.pack("<dd", x, y) for x, y in ring)
    return struct.pack("<BIII", 1, 3, 1, len(ring)) + body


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


def test_wkb_multipoint_multiline_multipolygon_collection_and_errors() -> None:
    """parse_wkb decodes MultiPoint, MultiLineString, MultiPolygon, GeometryCollection, Z/M, and rejects truncated buffers."""
    p1 = _wkb_point(1.0, 2.0)
    p2 = _wkb_point(3.0, 4.0)
    mp = struct.pack("<BII", 1, 4, 2) + p1 + p2
    assert parse_wkb(mp) == {
        "type": "MultiPoint",
        "coordinates": [[1.0, 2.0], [3.0, 4.0]],
    }

    ls = _wkb_linestring([(0.0, 0.0), (1.0, 1.0)])
    mls = struct.pack("<BII", 1, 5, 1) + ls
    assert parse_wkb(mls) == {
        "type": "MultiLineString",
        "coordinates": [[[0.0, 0.0], [1.0, 1.0]]],
    }

    poly = _wkb_polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)])
    mpoly = struct.pack("<BII", 1, 6, 1) + poly
    parsed_mpoly = parse_wkb(mpoly)
    assert (
        parsed_mpoly["type"] == "MultiPolygon" and len(parsed_mpoly["coordinates"]) == 1
    )

    gc = struct.pack("<BII", 1, 7, 2) + p1 + ls
    parsed_gc = parse_wkb(gc)
    assert (
        parsed_gc["type"] == "GeometryCollection" and len(parsed_gc["geometries"]) == 2
    )

    # ISO WKB PointZM (3001) and PointM (2001)
    pt_zm = struct.pack("<BIdddd", 1, 3001, 5.0, 6.0, 7.0, 8.0)
    assert parse_wkb(pt_zm) == {"type": "Point", "coordinates": [5.0, 6.0]}
    pt_m = struct.pack("<BIddd", 1, 2001, 9.0, 10.0, 11.0)
    assert parse_wkb(pt_m) == {"type": "Point", "coordinates": [9.0, 10.0]}

    # Truncated SRID, truncated count, truncated point, unknown type
    with pytest.raises(ValueError, match="Truncated WKB SRID"):
        parse_wkb(struct.pack("<BI", 1, 0x20000001) + b"\x00")
    with pytest.raises(ValueError, match="Truncated WKB count"):
        parse_wkb(struct.pack("<BI", 1, 2) + b"\x00")
    with pytest.raises(ValueError, match="Truncated WKB"):
        parse_wkb(struct.pack("<BI", 1, 1) + b"\x00\x00")
    with pytest.raises(ValueError, match="Unsupported WKB"):
        parse_wkb(struct.pack("<BI", 1, 99))


def test_dbf_validation_sidecar_geoparquet_and_topojson(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DBF edge cases, uppercase sidecars, GeoParquet JSON/WKB/errors, TopoJSON, and offline NE fetch."""
    # Uppercase sidecar lookup
    shp = tmp_path / "roads.shp"
    shp.write_bytes(b"")
    dbf_upper = tmp_path / "roads.DBF"
    dbf_upper.write_bytes(b"")
    assert _find_sibling_file(shp, ".dbf", ".DBF") == dbf_upper

    # Truncated DBF header / missing 0x0D terminator / record length mismatch / truncated records
    bad_hdr = bytearray(40)
    struct.pack_into("<IHH", bad_hdr, 4, 1, 40, 10)
    bad_hdr[32] = 0x41  # not 0x0D, and 32+32 > 40 -> truncated descriptor
    bad_dbf = tmp_path / "bad.dbf"
    bad_dbf.write_bytes(bytes(bad_hdr))
    with pytest.raises(ValueError, match="DBF"):
        _read_dbf_records(bad_dbf)

    no_term = bytearray(65)
    struct.pack_into("<IHH", no_term, 4, 1, 65, 10)
    no_term[32:43] = b"NAME\x00\x00\x00\x00\x00\x00\x00"
    no_term[43] = ord("C")
    no_term[48] = 5
    no_term[64] = 0x00  # missing 0x0D terminator
    bad_dbf.write_bytes(bytes(no_term))
    with pytest.raises(ValueError):
        _read_dbf_records(bad_dbf)

    # Valid DBF with numeric field having blank + unparseable text
    ok_dbf = bytearray(65 + 2 * 6)
    struct.pack_into("<IHH", ok_dbf, 4, 2, 65, 6)
    ok_dbf[32:43] = b"VAL\x00\x00\x00\x00\x00\x00\x00\x00"
    ok_dbf[43] = ord("N")
    ok_dbf[48] = 5
    ok_dbf[64] = 0x0D
    ok_dbf[65:71] = b"      "  # blank -> None
    ok_dbf[71:77] = b" abcde"  # non-numeric -> raw string fallback
    good_dbf = tmp_path / "good.dbf"
    good_dbf.write_bytes(bytes(ok_dbf))
    recs = _read_dbf_records(good_dbf)
    assert recs == [{"VAL": None}, {"VAL": "abcde"}]

    # GeoParquet with GeoJSON string geometries + invalid geometry error + missing geom column error
    gp_json = tmp_path / "cities.parquet"
    tbl_json = pa.table(
        {
            "geometry": [
                json.dumps({"type": "Point", "coordinates": [4.9, 52.3]}),
                None,
            ],
            "name": ["Amsterdam", "Empty"],
        }
    )
    pq.write_table(tbl_json, gp_json)
    fc_json = read_geoparquet(gp_json)
    assert (
        len(fc_json["features"]) == 1
        and fc_json["features"][0]["properties"]["name"] == "Amsterdam"
    )

    gp_bad_col = tmp_path / "nogeom.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), gp_bad_col)
    with pytest.raises(ValueError, match="geometry"):
        read_geoparquet(gp_bad_col)

    gp_bad_val = tmp_path / "badgeom.parquet"
    pq.write_table(pa.table({"geometry": ["not-geojson"]}), gp_bad_val)
    with pytest.raises(ValueError, match="Unsupported"):
        read_geoparquet(gp_bad_val)

    # TopoJSON from inline JSON string and missing file error
    topo_str = json.dumps(
        {
            "type": "Topology",
            "objects": {
                "pts": {
                    "type": "GeometryCollection",
                    "geometries": [{"type": "Point", "coordinates": [10.0, 20.0]}],
                }
            },
            "arcs": [],
        }
    )
    fc_topo = load_topojson(topo_str)
    assert len(fc_topo["features"]) == 1
    with pytest.raises(FileNotFoundError, match="TopoJSON file not found"):
        load_topojson(tmp_path / "missing.topojson")

    # load_natural_earth alias normalization + mocked offline fetch failure fallback
    import urllib.request

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("offline")),
    )
    info = load_natural_earth(
        resolution="high", layer="boundary", download=True, cache_dir=tmp_path
    )
    assert isinstance(info, dict) and len(info) > 0


def test_antimeridian_load_geo_vector_and_add_cyclic_edges(tmp_path: Path) -> None:
    """load_geo_vector and add_cyclic cover Topology/Feature/Iterable inputs and validation errors."""
    with pytest.raises(TypeError, match="GeoJSON mapping"):
        _normalize_geojson_obj([1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unrecognized GeoJSON"):
        _normalize_geojson_obj({"type": "UnknownGeo"})

    feat = {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [1.0, 2.0]},
        "properties": {},
    }
    assert len(_normalize_geojson_obj(feat)["features"]) == 1

    # Inline JSON string and iterable of features
    fc_str = load_geo_vector(json.dumps(feat))
    assert len(fc_str["features"]) == 1
    fc_iter = load_geo_vector([feat, feat])
    assert len(fc_iter["features"]) == 2
    with pytest.raises(FileNotFoundError):
        load_geo_vector(tmp_path / "nope.geojson")
    with pytest.raises(TypeError):
        load_geo_vector(42)  # type: ignore[arg-type]

    # add_cyclic validation and edge cases
    with pytest.raises(ValueError, match="period"):
        add_cyclic(np.array([1.0, 2.0]), period=-1.0)
    with pytest.raises(ValueError, match="at least 1 dimension"):
        add_cyclic(np.array(5.0))
    with pytest.raises(ValueError):
        add_cyclic(np.array([1.0, 2.0]), axis=3)
    with pytest.raises(ValueError):
        add_cyclic(np.array([1.0, 2.0, 3.0]), coord=np.array([0.0, 180.0]))
    with pytest.raises(ValueError):
        add_cyclic(np.array([1.0, 2.0]), coord=np.array([0.0, np.nan]))

    # Length-1 array and coord pass through unchanged
    a1, c1 = add_cyclic(np.array([7.0]), coord=np.array([0.0]))
    assert a1.tolist() == [7.0] and c1.tolist() == [0.0]
    np.testing.assert_allclose(add_cyclic(np.array([7.0])), [7.0])

    # Duck-typed DataArray fallback in add_cyclic (no xarray required)
    da_duck = SimpleNamespace(
        dims=("lat", "x_lon"),
        coords={"lat": np.array([-10.0, 10.0])},
        values=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        attrs={},
        name="field",
    )
    with pytest.raises(ValueError):
        add_cyclic(da_duck, dim="missing")
    with pytest.raises(ValueError):
        add_cyclic(da_duck, coord=np.array([0.0, 120.0, 240.0]))
    cyc_duck = add_cyclic(da_duck)
    assert np.asarray(cyc_duck.values).shape == (2, 4)
