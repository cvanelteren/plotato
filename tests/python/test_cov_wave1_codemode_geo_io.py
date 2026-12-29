"""Wave 1 behavioral tests for codemode worker, shapefile/WKB/DBF/CRS geo I/O, and data detection."""

from __future__ import annotations

import datetime as dt
import io
import json
import sqlite3
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cftime
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr

from plotato import _codemode_worker as cw
from plotato._data_detect import (
    _get_column,
    _is_cftime_scalar,
    _is_duckdb_relation,
    _is_narwhals_object,
    _is_pandas_dataframe,
    _is_pint_quantity,
    _is_polars_dataframe,
    _is_polars_series,
    _is_polars_temporal_dtype,
    _is_pyarrow_table,
    _is_xarray_dataarray,
    _is_xarray_dataset,
    _to_numpy_1d,
    coerce_coord_scalar,
    datetime_scalar_to_unix_seconds,
    is_cftime_array,
    is_datetime_array,
    is_datetime_scalar,
)
from plotato._geo_io_crs import (
    _centers_to_extent_1d,
    _cf_ellipsoid_status,
    _coord_1d_values,
    _detect_axis_role,
    _detect_cf_crs,
    _extract_cf_crs_from_attrs,
    _is_geographic_crs,
    _is_xarray_dataarray as _geo_is_da,
    _unwrap_lon_centers,
)
from plotato._geo_io_shapefile import (
    _parse_wkb_at,
    _read_dbf_records,
    _ring_signed_area,
    list_geopackage_layers,
    read_geopackage,
    read_shapefile,
)


class TestCodemodeWorker:
    def test_import_policy_restricted_builtins_and_render_formats(self) -> None:
        assert cw._is_allowed_import("numpy") is True
        assert cw._is_allowed_import("plotato.colors") is True
        assert cw._is_allowed_import("") is False
        assert cw._is_allowed_import("_private") is False
        assert cw._is_allowed_import("os") is False
        assert cw._is_allowed_import("plotato.codemode") is False
        assert cw._is_allowed_import("scipy.io.wavfile") is False

        safe_b = cw._make_restricted_builtins()
        safe_imp = safe_b["__import__"]
        assert callable(safe_imp)
        mod_math = safe_imp("math")
        assert hasattr(mod_math, "sin")
        with pytest.raises(ImportError, match="Relative"):
            safe_imp("math", level=1)
        with pytest.raises(ImportError, match="not allowed"):
            safe_imp("os")
        with pytest.raises(ImportError, match="private"):
            safe_imp("plotato", fromlist=("_plotato",))
        with pytest.raises(ImportError, match="not allowed"):
            safe_imp("plotato", fromlist=("codemode",))

        assert cw._png_dimensions(b"not_png") == (None, None)

        # Render all supported output formats via _render_figure
        import plotato as plt

        fig, ax = plt.subplots(figsize=(3.0, 2.0))
        ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5])
        png_res = cw._render_figure(fig, output_format="png", dpi=72.0, backend="cpu")
        assert png_res["mime_type"] == "image/png"
        assert png_res["width_px"] == 216 and png_res["height_px"] == 144
        for fmt, mime in [
            ("svg", "image/svg+xml"),
            ("pdf", "application/pdf"),
            ("html", "text/html"),
            ("typst", "text/plain"),
            ("tiff", "image/tiff"),
            ("json", "application/json"),
        ]:
            res = cw._render_figure(fig, output_format=fmt, dpi=72.0, backend=None)
            assert res["mime_type"] == mime and int(res["size_bytes"]) > 0  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported output_format"):
            cw._render_figure(fig, output_format="bmp", dpi=72.0, backend=None)

    def test_run_payload_restricted_unsafe_errors_and_main(
        self, tmp_path: Path
    ) -> None:
        with patch.object(cw, "_apply_posix_limits", return_value=None):
            # 1. Successful restricted execution with data & fig.show()
            res_ok = cw._run_payload(
                {
                    "code": (
                        "fig, ax = plt.subplots()\n"
                        "ax.plot(data['x'], data['y'])\n"
                        "print('hello_cm')\n"
                        "fig.show()\n"
                    ),
                    "data": {"x": [0.0, 1.0], "y": [2.0, 3.0]},
                    "output_format": "svg",
                    "dpi": 72,
                }
            )
            assert res_ok["ok"] is True
            assert "hello_cm" in str(res_ok["stdout"])
            assert "<svg" in str(res_ok["text"])

            # 2. Restricted mode blocks Figure.save() without creating the target file
            blocked_target = tmp_path / "should_block.svg"
            res_blocked = cw._run_payload(
                {
                    "code": f"fig, ax = plt.subplots(); fig.save({str(blocked_target)!r})",
                    "output_format": "svg",
                }
            )
            assert res_blocked["ok"] is False
            assert res_blocked["error_type"] == "PermissionError"
            assert not blocked_target.exists()

            # 3. No figure created error
            res_nofig = cw._run_payload({"code": "x = 1 + 2", "output_format": "svg"})
            assert res_nofig["ok"] is False and "No Plotato Figure" in str(
                res_nofig["error"]
            )

            # 4. Unsafe mode + resolving figure from created_figures / ax / FacetGrid-like `.fig`
            res_ax = cw._run_payload(
                {
                    "code": "_, ax = plt.subplots(); ax.plot([0, 1], [1, 2])",
                    "output_format": "json",
                    "allow_unsafe": True,
                }
            )
            assert res_ax["ok"] is True and res_ax["output_format"] == "json"

            # 5. Test main() entrypoint with mocked stdin/stdout
            payload_str = json.dumps(
                {
                    "code": "fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])",
                    "output_format": "svg",
                }
            )
            fake_out = io.StringIO()
            with (
                patch("sys.stdin", io.StringIO(payload_str)),
                patch("sys.stdout", fake_out),
            ):
                cw.main()
            parsed = json.loads(fake_out.getvalue())
            assert parsed["ok"] is True and parsed["output_format"] == "svg"


class TestGeoIoShapefileCrsAndDataDetect:
    def test_shapefile_geopackage_dbf_and_wkb_parsing(self, tmp_path: Path) -> None:
        # 1. Valid minimal Shapefile (.shp + .dbf + .prj)
        shp = tmp_path / "pts.shp"
        rec = struct.pack("<Idd", 1, -122.42, 37.77)
        rec_hdr = struct.pack(">II", 1, len(rec) // 2)
        hdr = struct.pack(
            ">7i", 9994, 0, 0, 0, 0, 0, (100 + len(rec_hdr) + len(rec)) // 2
        )
        hdr += struct.pack(
            "<2i8d", 1000, 1, -122.42, 37.77, -122.42, 37.77, 0.0, 0.0, 0.0, 0.0
        )
        shp.write_bytes(hdr + rec_hdr + rec)

        # Build a valid DBF with C, N, F, L fields
        dbf = tmp_path / "pts.dbf"
        field_descs = b""
        for name, ftype, flen, fdec in [
            (b"NAME", b"C", 8, 0),
            (b"COUNT", b"N", 4, 0),
            (b"VAL", b"F", 6, 2),
            (b"ACTIVE", b"L", 1, 0),
        ]:
            field_descs += (
                name.ljust(11, b"\x00")
                + ftype
                + b"\x00" * 4
                + bytes([flen, fdec])
                + b"\x00" * 14
            )
        header_len = 32 + len(field_descs) + 1
        rec_len = 1 + 8 + 4 + 6 + 1
        dbf_hdr = (
            struct.pack("<BBBBIHH", 3, 25, 1, 1, 1, header_len, rec_len) + b"\x00" * 20
        )
        dbf_rec = b" " + b"SF-01   " + b"  42" + b" 12.34" + b"T"
        dbf.write_bytes(dbf_hdr + field_descs + b"\x0d" + dbf_rec)

        recs = _read_dbf_records(dbf)
        assert recs == [{"NAME": "SF-01", "COUNT": 42, "VAL": 12.34, "ACTIVE": True}]

        fc = read_shapefile(shp)
        assert (
            len(fc["features"]) == 1
            and fc["features"][0]["properties"]["NAME"] == "SF-01"
        )
        fc_proj = read_shapefile(shp, allow_projected=True)
        assert len(fc_proj["features"]) == 1
        with pytest.raises(FileNotFoundError):
            read_shapefile(tmp_path / "missing.shp")

        # Truncated DBF errors
        bad_dbf = tmp_path / "bad.dbf"
        bad_dbf.write_bytes(b"short")
        with pytest.raises(ValueError, match="Truncated DBF"):
            _read_dbf_records(bad_dbf)
        bad_dbf.write_bytes(
            struct.pack("<BBBBIHH", 3, 25, 1, 1, 1, 20, 10) + b"\x00" * 20
        )
        with pytest.raises(ValueError, match="Invalid or truncated DBF"):
            _read_dbf_records(bad_dbf)
        bad_dbf.write_bytes(
            struct.pack("<BBBBIHH", 3, 25, 1, 1, 1, 33, 0) + b"\x00" * 21
        )
        with pytest.raises(ValueError, match="record length 0"):
            _read_dbf_records(bad_dbf)

        # Ring signed area
        assert _ring_signed_area([[0.0, 0.0], [1.0, 0.0]]) == 0.0
        assert _ring_signed_area(
            [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]
        ) == pytest.approx(4.0)

        # GeoPackage list + read + missing file
        gpkg = tmp_path / "buoys.gpkg"
        con = sqlite3.connect(gpkg)
        con.execute(
            "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)"
        )
        con.execute(
            "INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS84', 4326, 'EPSG', 4326, 'GEOGCS[WGS84]')"
        )
        con.execute(
            "CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT, identifier TEXT, description TEXT, last_change TEXT, min_x REAL, min_y REAL, max_x REAL, max_y REAL, srs_id INTEGER)"
        )
        con.execute(
            "INSERT INTO gpkg_contents VALUES ('buoys', 'features', 'buoys', '', '', -125, 35, -120, 40, 4326)"
        )
        con.execute(
            "CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, geometry_type_name TEXT, srs_id INTEGER, z TINYINT, m TINYINT)"
        )
        con.execute(
            "INSERT INTO gpkg_geometry_columns VALUES ('buoys', 'geom', 'POINT', 4326, 0, 0)"
        )
        con.execute(
            "CREATE TABLE buoys (fid INTEGER PRIMARY KEY, site TEXT, geom BLOB)"
        )
        gp_blob = (
            b"GP"
            + bytes([0, 1])
            + struct.pack("<i", 4326)
            + struct.pack("<BIdd", 1, 1, -122.42, 37.77)
        )
        con.execute("INSERT INTO buoys VALUES (1, 'SF-01', ?)", (gp_blob,))
        con.commit()
        con.close()
        assert list_geopackage_layers(gpkg) == ["buoys"]
        fc_g = read_geopackage(gpkg, layer="buoys")
        assert len(fc_g["features"]) == 1
        with pytest.raises(FileNotFoundError):
            list_geopackage_layers(tmp_path / "missing.gpkg")
        with pytest.raises(FileNotFoundError):
            read_geopackage(tmp_path / "missing.gpkg")

        # Pure-Python WKB decoder: Point, PointZ (ISO +1000), EWKB SRID, LineString, Polygon, MultiPoint, big-endian, errors
        wkb_pt = struct.pack("<BIdd", 1, 1, 10.0, 20.0)
        g_pt, off = _parse_wkb_at(memoryview(wkb_pt), 0)
        assert g_pt == {"type": "Point", "coordinates": [10.0, 20.0]} and off == len(
            wkb_pt
        )

        wkb_ptz = struct.pack(">BIddd", 0, 1001, 1.0, 2.0, 3.0)
        g_ptz, _ = _parse_wkb_at(memoryview(wkb_ptz), 0)
        assert g_ptz["type"] == "Point" and g_ptz["coordinates"] == [1.0, 2.0]

        wkb_ewkb = struct.pack("<BIIdd", 1, 1 | 0x20000000, 4326, 5.0, 6.0)
        g_ewkb, _ = _parse_wkb_at(memoryview(wkb_ewkb), 0)
        assert g_ewkb["coordinates"] == [5.0, 6.0]

        wkb_ls = struct.pack("<BII4d", 1, 2, 2, 0.0, 0.0, 1.0, 1.0)
        assert _parse_wkb_at(memoryview(wkb_ls), 0)[0]["type"] == "LineString"

        wkb_poly = struct.pack("<BIII8d", 1, 3, 1, 4, 0, 0, 1, 0, 1, 1, 0, 0)
        assert _parse_wkb_at(memoryview(wkb_poly), 0)[0]["type"] == "Polygon"

        with pytest.raises(ValueError, match="Truncated WKB"):
            _parse_wkb_at(memoryview(b"\x01\x01"), 0)
        with pytest.raises(ValueError, match="byte order"):
            _parse_wkb_at(memoryview(b"\x09\x01\x00\x00\x00"), 0)

    def test_geo_io_crs_and_data_detect_helpers(self) -> None:
        # _geo_io_crs helpers
        da = xr.DataArray(
            np.zeros((3, 3)),
            dims=("lat", "lon"),
            coords={"lat": [0.0, 10.0, 20.0], "lon": [179.0, -179.0, -177.0]},
            attrs={"grid_mapping": "crs"},
        )
        assert _geo_is_da(da) is True
        assert _coord_1d_values(da.coords["lat"]).shape == (3,)  # type: ignore[union-attr]
        assert _coord_1d_values(np.array([np.nan, 1.0])) is None
        assert _detect_axis_role("lon", da.coords["lon"]) == "lon"
        assert _detect_axis_role("lat", da.coords["lat"]) == "lat"
        assert (
            _detect_axis_role("foo", SimpleNamespace(attrs={"units": "degrees_east"}))
            == "lon"
        )
        assert (
            _detect_axis_role("bar", SimpleNamespace(attrs={"units": "degrees_north"}))
            == "lat"
        )
        assert _detect_axis_role("z", SimpleNamespace(attrs={})) is None

        unwrapped = _unwrap_lon_centers(np.array([179.0, -179.0, -177.0]))
        assert np.allclose(unwrapped, [179.0, 181.0, 183.0])
        with pytest.raises(ValueError):
            _unwrap_lon_centers(np.array([0.0, np.nan]))
        assert _centers_to_extent_1d(np.array([5.0])) == (4.5, 5.5)
        assert _centers_to_extent_1d(np.array([0.0, 2.0, 4.0])) == (-1.0, 5.0)

        # CF ellipsoid status & grid_mapping extraction
        assert _cf_ellipsoid_status({}) == "unspecified"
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
        assert (
            _cf_ellipsoid_status(
                {"semi_major_axis": 6378137.0, "semi_minor_axis": 6356752.314245}
            )
            == "wgs84"
        )
        assert _cf_ellipsoid_status({"reference_ellipsoid_name": "WGS 84"}) == "wgs84"
        assert (
            _cf_ellipsoid_status({"reference_ellipsoid_name": "Airy 1830"}) == "other"
        )
        assert _cf_ellipsoid_status({"horizontal_datum_name": "CustomDatum"}) == "other"

        assert _extract_cf_crs_from_attrs({"epsg": 4326}) == "EPSG:4326"
        assert _extract_cf_crs_from_attrs({"epsg_code": "3857"}) == "EPSG:3857"
        assert (
            _extract_cf_crs_from_attrs({"grid_mapping_name": "latitude_longitude"})
            == "EPSG:4326"
        )
        assert (
            _extract_cf_crs_from_attrs(
                {
                    "grid_mapping_name": "transverse_mercator",
                    "longitude_of_central_meridian": -123.0,
                    "latitude_of_projection_origin": 0.0,
                    "scale_factor_at_central_meridian": 0.9996,
                    "false_easting": 500000.0,
                    "false_northing": 0.0,
                }
            )
            == "EPSG:32610"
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
        assert isinstance(
            _extract_cf_crs_from_attrs(
                {
                    "grid_mapping_name": "rotated_latitude_longitude",
                    "grid_north_pole_latitude": 39.25,
                }
            ),
            dict,
        )

        da_crs = xr.DataArray(
            np.zeros((2, 2)),
            dims=("y", "x"),
            coords={"spatial_ref": xr.DataArray(0, attrs={"epsg": 4326})},
        )
        assert _detect_cf_crs(da_crs) == "EPSG:4326"
        assert _is_geographic_crs(None) is True
        assert _is_geographic_crs({"grid_mapping_name": "latitude_longitude"}) is True
        assert _is_geographic_crs({"type": "ProjectedCRS"}) is False
        assert _is_geographic_crs({"type": "GeographicCRS"}) is True

        # _data_detect helpers across pandas, xarray, pyarrow, duckdb, pint, cftime, datetimes
        df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.Index([10, 20], name="idx"))
        assert _is_pandas_dataframe(df) is True
        assert _is_polars_dataframe(df) is False
        assert _is_polars_series(df) is False
        assert _is_polars_temporal_dtype(None) is False
        assert _is_polars_temporal_dtype("Datetime(time_unit='ms')") is True
        assert _get_column(df, "idx").tolist() == [10, 20]
        with pytest.raises(KeyError):
            _get_column(df, "missing")

        tbl = pa.table({"a": [1.0, 2.0]})
        assert _is_pyarrow_table(tbl) is True
        assert np.allclose(_get_column(tbl, "a"), [1.0, 2.0])

        ds = xr.Dataset({"v": ("x", [1.0, 2.0])}, coords={"x": [0.0, 1.0]})
        assert _is_xarray_dataset(ds) is True and _is_xarray_dataarray(ds["v"]) is True
        assert np.allclose(_get_column(ds, "x"), [0.0, 1.0])
        assert np.allclose(_get_column(ds["v"], "v"), [1.0, 2.0])
        with pytest.raises(KeyError):
            _get_column(ds, "missing")
        with pytest.raises(KeyError):
            _get_column(ds["v"], "missing")

        fake_nw = SimpleNamespace(to_native=lambda: np.array([1.0, 2.0]))
        assert _is_narwhals_object(fake_nw) is True
        assert np.allclose(_to_numpy_1d(fake_nw), [1.0, 2.0])

        import pint

        ureg = pint.UnitRegistry()
        q = np.array([1.0, 2.0]) * ureg.meter
        assert _is_pint_quantity(q) is True
        assert np.allclose(_to_numpy_1d(q), [1.0, 2.0])

        # Temporal scalar & array detection
        cf_val = cftime.DatetimeNoLeap(2020, 1, 1)
        assert _is_cftime_scalar(cf_val) is True
        assert is_datetime_scalar(cf_val) is False
        assert is_datetime_scalar(dt.date(2025, 1, 1)) is True
        assert is_datetime_scalar(pd.Timestamp("2025-01-01")) is True
        assert is_datetime_scalar(pd.NaT) is True
        assert np.isnan(datetime_scalar_to_unix_seconds(pd.NaT))
        assert np.isnan(datetime_scalar_to_unix_seconds(np.datetime64("NaT")))
        assert datetime_scalar_to_unix_seconds(dt.date(1970, 1, 2)) == pytest.approx(
            86400.0
        )
        assert (
            datetime_scalar_to_unix_seconds(
                dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
            )
            == 0.0
        )
        assert coerce_coord_scalar(dt.date(1970, 1, 2)) == pytest.approx(86400.0)
        assert coerce_coord_scalar(3.5) == 3.5
        with pytest.raises(TypeError):
            datetime_scalar_to_unix_seconds("not_a_dt")

        assert is_cftime_array([None, cf_val]) is True
        assert is_cftime_array(pd.date_range("2025-01-01", periods=2)) is False
        assert is_datetime_array(pd.date_range("2025-01-01", periods=2)) is True
        assert is_datetime_array(np.array([dt.date(2025, 1, 1)], dtype=object)) is True
        assert (
            is_datetime_array(xr.DataArray(pd.date_range("2025-01-01", periods=2)))
            is True
        )

    def test_data_detect_duckdb_relation(self) -> None:
        duckdb = pytest.importorskip("duckdb")
        rel = duckdb.sql("SELECT 1 AS a UNION ALL SELECT 2 AS a")
        assert _is_duckdb_relation(rel) is True
        assert np.allclose(_get_column(rel, "a"), [1.0, 2.0])
        with pytest.raises(KeyError):
            _get_column(rel, "missing")
