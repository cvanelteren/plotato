"""Wave 1 behavioral tests for patch scale bridge, annotation coordinates, and geo warping."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import plotato as plt
from plotato._annotate_helpers_coords import (
    _coord_spec_for_axis,
    _data_to_axes_frac,
    _frac_to_data_coord,
    _get_axes_metrics_pt,
    _get_axes_scale_and_inversion,
    _resolve_axis_coord,
    resolve_coord,
)
from plotato._geo_io_warp import (
    _get_pyproj_transformer,
    _reject_malformed_epsg_str,
    _unsupported_crs_error,
    reproject_coords_to_wgs84,
    reproject_geojson_to_wgs84,
    warp_raster_to_wgs84_pyproj,
)
from plotato._patches_scale_bridge import (
    _display_to_data_pt,
    _extract_cartesian_transform_state,
    _scale_forward_scalar,
    _scale_inverse_scalar,
)


class TestScaleBridgeAndAnnotateCoords:
    def test_scale_forward_and_inverse_all_variants(self) -> None:
        assert math.isnan(_scale_forward_scalar(float("nan"), "Linear"))
        assert math.isnan(_scale_inverse_scalar(float("nan"), "Linear"))
        assert _scale_forward_scalar(3.0, "Linear") == 3.0
        assert _scale_inverse_scalar(3.0, "Linear") == 3.0

        specs_and_vals = [
            ({"Log": {"base": 10.0}}, 100.0),
            ({"Symlog": {"linthresh": 1.0, "linscale": 1.0, "base": 10.0}}, 0.5),
            ({"Symlog": {"linthresh": 1.0, "linscale": 1.0, "base": 10.0}}, -25.0),
            ({"Power": {"gamma": 2.0, "inverse": False}}, -3.0),
            ({"Power": {"gamma": 2.0, "inverse": True}}, 9.0),
            ({"Asinh": {"linear_width": 2.0}}, -5.0),
            ({"MercatorLat": {"thresh": 85.0}}, 45.0),
            ("Logit", 0.25),
            ("Inverse", 4.0),
            ("SineLat", 30.0),
        ]
        for spec, val in specs_and_vals:
            fwd = _scale_forward_scalar(val, spec)
            inv = _scale_inverse_scalar(fwd, spec)
            assert inv == pytest.approx(val, rel=1e-6), f"Failed roundtrip for {spec!r}"

        # Edge cases: non-positive log/inverse, zero power, bad base
        assert math.isnan(_scale_forward_scalar(-1.0, {"Log": {"base": 10.0}}))
        assert math.isnan(_scale_inverse_scalar(1.0, {"Log": {"base": 0.5}}))
        assert _scale_forward_scalar(0.0, {"Power": {"gamma": 2.0}}) == 0.0
        assert _scale_inverse_scalar(0.0, {"Power": {"gamma": 2.0}}) == 0.0
        assert math.isnan(_scale_forward_scalar(0.0, "Inverse"))
        assert math.isnan(_scale_inverse_scalar(0.0, "Inverse"))

    def test_extract_cartesian_state_and_annotate_coords(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([1.0, 10.0, 100.0], [2.0, 4.0, 8.0])
        ax.format(xscale="log", yreverse=True)
        twx = ax.twinx()
        twx.plot([1.0, 10.0, 100.0], [10.0, 20.0, 30.0])
        twy = ax.twiny()
        twy.plot([0.0, 5.0, 10.0], [2.0, 4.0, 8.0])
        assert "<svg" in fig.to_svg()

        spec_doc = json.loads(fig._handle.to_json())
        layout_doc = json.loads(fig._handle.layout_json())

        st_main = _extract_cartesian_transform_state(spec_doc, layout_doc, ax._id)
        st_twx = _extract_cartesian_transform_state(spec_doc, layout_doc, twx._id)
        st_twy = _extract_cartesian_transform_state(spec_doc, layout_doc, twy._id)
        assert st_main is not None and st_twx is not None and st_twy is not None
        xd, yd = _display_to_data_pt(
            0.5 * st_main["width_pt"], 0.5 * st_main["height_pt"], st_main
        )
        assert math.isfinite(xd) and math.isfinite(yd)

        # Annotate coordinate helpers on main + twin axes
        w_pt, h_pt, dpi = _get_axes_metrics_pt(ax)
        assert w_pt > 0.0 and h_pt > 0.0 and dpi > 0.0
        assert _get_axes_scale_and_inversion(twx)[0] == {"Log": {"base": 10.0}}
        assert _get_axes_scale_and_inversion(twy)[3] is True

        # _frac_to_data_coord & _data_to_axes_frac with Log scale + inverted
        log_spec = {"Log": {"base": 10.0}}
        mid_log = _frac_to_data_coord(
            0.5, 1.0, 100.0, scale_spec=log_spec, inverted=False
        )
        assert mid_log == pytest.approx(10.0, rel=1e-5)
        assert _data_to_axes_frac(
            10.0, 1.0, 100.0, scale_spec=log_spec, inverted=False
        ) == pytest.approx(0.5, rel=1e-5)
        assert _data_to_axes_frac(
            10.0, 1.0, 100.0, scale_spec=log_spec, inverted=True
        ) == pytest.approx(0.5, rel=1e-5)

        # All _resolve_axis_coord coordinate systems
        for coord in (
            "data",
            "axes fraction",
            "figure fraction",
            "offset points",
            "offset pixels",
            "axes points",
            "figure points",
            "axes pixels",
            "figure pixels",
        ):
            val = _resolve_axis_coord(
                0.5,
                coord,
                0.0,
                10.0,
                200.0,
                100.0,
                2.0,
                box_origin_pt=20.0,
                fig_span_pt=300.0,
            )
            assert math.isfinite(val)
        with pytest.raises(ValueError):
            _resolve_axis_coord(0.5, "unknown_coord", 0.0, 10.0, 200.0, 100.0, 0.0)

        # Transform proxies via _coord_spec_for_axis & resolve_coord
        assert _coord_spec_for_axis(ax, ax.transData, "x")[0] == "data"
        assert _coord_spec_for_axis(ax, ax.transAxes, "x")[0] == "axes fraction"
        assert _coord_spec_for_axis(ax, fig.transFigure, "x")[0] == "figure fraction"
        assert (
            _coord_spec_for_axis(ax, ax.get_xaxis_transform(), "y")[0]
            == "axes fraction"
        )
        assert (
            _coord_spec_for_axis(ax, ax.get_yaxis_transform(), "x")[0]
            == "axes fraction"
        )

        rx, ry = resolve_coord(ax, (0.5, 0.5), ("axes fraction", "axes fraction"))
        assert math.isfinite(rx) and math.isfinite(ry)
        rx2, ry2 = resolve_coord(ax, (10.0, 10.0), "offset points", ref_xy=(10.0, 4.0))
        assert math.isfinite(rx2) and math.isfinite(ry2)


class TestGeoIoWarp:
    def test_reproject_coords_and_geojson_builtin_crs(self) -> None:
        assert "pyproj" in str(_unsupported_crs_error("EPSG:99999"))
        with pytest.raises(ValueError, match="invalid EPSG"):
            _reject_malformed_epsg_str("EPSG:abc", context="Test")

        # Built-in EPSG:3857 reprojection without requiring pyproj
        lon_b, lat_b = reproject_coords_to_wgs84(
            [0.0, 111319.49], [0.0, 111325.14], "EPSG:3857"
        )
        assert lon_b[0] == pytest.approx(0.0, abs=1e-4) and lat_b[1] == pytest.approx(
            1.0, abs=1e-2
        )

        with pytest.raises(ValueError):
            reproject_coords_to_wgs84([0.0], [0.0, 1.0], "EPSG:3857")

        fc_wgs = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"id": 1},
                    "geometry": {"type": "Point", "coordinates": [2.35, 48.85]},
                }
            ],
        }
        assert reproject_geojson_to_wgs84(fc_wgs, "EPSG:4326") is fc_wgs
        assert (
            reproject_geojson_to_wgs84(
                {"type": "FeatureCollection", "features": []}, "EPSG:3857"
            )["features"]
            == []
        )

    def test_reproject_and_warp_raster_pyproj(self) -> None:
        pytest.importorskip("pyproj")

        # Exotic pyproj EPSG:2154 (Lambert-93) + PROJJSON fallback
        lon_ex, lat_ex = reproject_coords_to_wgs84([652469.0], [6862035.0], "EPSG:2154")
        assert 2.0 < lon_ex[0] < 3.0 and 48.0 < lat_ex[0] < 49.5

        t_projjson = _get_pyproj_transformer(
            {"id": {"authority": "EPSG", "code": 2154}}, "EPSG:4326"
        )
        assert t_projjson is not None

        # GeoJSON batch reprojection including GeometryCollection & empty features
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"id": 1},
                    "geometry": {
                        "type": "GeometryCollection",
                        "geometries": [
                            {"type": "Point", "coordinates": [652469.0, 6862035.0]},
                            {
                                "type": "LineString",
                                "coordinates": [
                                    [652469.0, 6862035.0],
                                    [660000.0, 6865000.0],
                                ],
                            },
                        ],
                    },
                }
            ],
        }
        fc_wgs = reproject_geojson_to_wgs84(fc, "EPSG:2154")
        pt_coords = fc_wgs["features"][0]["geometry"]["geometries"][0]["coordinates"]
        assert 2.0 < pt_coords[0] < 3.0 and 48.0 < pt_coords[1] < 49.5
        assert (
            reproject_geojson_to_wgs84(
                {"type": "FeatureCollection", "features": []}, "EPSG:2154"
            )["features"]
            == []
        )

        # Raster warping via pyproj: 2D scalar (bilinear + nodata), 3D RGB (nearest), affine, and errors
        grid_2d = np.arange(16, dtype=np.float64).reshape(4, 4)
        grid_2d[0, 0] = -9999.0
        warped_2d, ext_wgs = warp_raster_to_wgs84_pyproj(
            grid_2d,
            crs="EPSG:2154",
            extent=(600000.0, 700000.0, 6800000.0, 6900000.0),
            interp="bilinear",
            nodata=-9999.0,
            out_shape=(32, 32),
        )
        assert (
            warped_2d.shape == (32, 32)
            and ext_wgs[0] < ext_wgs[1]
            and ext_wgs[2] < ext_wgs[3]
        )

        rgb_3d = np.full((4, 4, 3), 120, dtype=np.uint8)
        warped_rgb, _ = warp_raster_to_wgs84_pyproj(
            rgb_3d,
            crs="EPSG:2154",
            affine=[600000.0, 25000.0, 0.0, 6900000.0, 0.0, -25000.0],
            interp="nearest",
        )
        assert warped_rgb.ndim == 3 and warped_rgb.shape[2] == 4

        with pytest.raises(ValueError, match="extent"):
            warp_raster_to_wgs84_pyproj(grid_2d, crs="EPSG:2154")
        with pytest.raises(ValueError, match="6 finite"):
            warp_raster_to_wgs84_pyproj(grid_2d, crs="EPSG:2154", affine=[1.0, 2.0])
        with pytest.raises(ValueError, match="Degenerate"):
            warp_raster_to_wgs84_pyproj(
                grid_2d, crs="EPSG:2154", affine=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            )
