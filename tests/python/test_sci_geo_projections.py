"""Tests for the 15 new geographic projections and presets across SVG, PDF, and WGPU PNG."""

from __future__ import annotations

import io
import json
import math
from typing import Any

import numpy as np
import pytest
from PIL import Image

import plotato as plt
from plotato._plotato import FigureHandle


ALL_15_PROJECTIONS: tuple[str, ...] = (
    "healpix",
    "spilhaus",
    "oblique_mercator",
    "natural_earth",
    "natural_earth2",
    "wagner4",
    "wagner7",
    "bonne",
    "two_point_equidistant",
    "gall_peters",
    "behrmann",
    "lambert_cylindrical",
    "hobo_dyer",
    "europp",
    "osgb",
)

# Representative configuration kwargs for each of the 15 projections and presets.
PROJECTION_RENDER_CASES: list[tuple[str, dict[str, Any]]] = [
    ("healpix", {"center_lon": 15.0}),
    ("spilhaus", {}),
    (
        "oblique_mercator",
        {
            "center_lon": 12.0,
            "center_lat": 46.0,
            "azimuth_deg": 30.0,
            "lonlim": (-20.0, 45.0),
            "latlim": (25.0, 68.0),
        },
    ),
    ("natural_earth", {"center_lon": -10.0}),
    ("natural_earth2", {"center_lon": 20.0}),
    ("wagner4", {"center_lon": 0.0}),
    ("wagner7", {"center_lon": 0.0}),
    ("bonne", {"center_lon": 10.0, "std_parallel": 45.0}),
    (
        "two_point_equidistant",
        {"lon1": -74.0, "lat1": 40.7, "lon2": 139.7, "lat2": 35.7},
    ),
    ("gall_peters", {"center_lon": 0.0}),
    ("behrmann", {"center_lon": 0.0}),
    ("lambert_cylindrical", {"center_lon": 0.0}),
    ("hobo_dyer", {"center_lon": 10.0}),
    ("europp", {"lonlim": (-12.0, 32.0), "latlim": (35.0, 70.0)}),
    ("osgb", {"lonlim": (-9.0, 3.0), "latlim": (49.0, 61.0)}),
]


def _make_geo_figure(
    proj_name: str,
    *,
    figsize: tuple[float, float] = (5.5, 3.4),
    show_coastlines: bool = True,
    show_graticules: bool = True,
    show_borders: bool = False,
    ocean_color: str | None = "#e0f2fe",
    land_color: str | None = "#d1fae5",
    **extra_kw: Any,
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig._handle.set_axes_projection_geo(
        0,
        projection=proj_name,
        show_coastlines=show_coastlines,
        show_graticules=show_graticules,
        show_borders=show_borders,
        ocean_color=ocean_color,
        land_color=land_color,
        **extra_kw,
    )
    return fig, ax


def _axes_geo_spec(handle: FigureHandle, axes_id: int = 0) -> dict[str, Any]:
    doc = json.loads(handle.to_json())
    for ax in doc["axes"]:
        if int(ax["id"]) == axes_id:
            return ax["projection"]["Geo"]
    raise AssertionError(f"Geo axes {axes_id} not found in figure spec")


def _axes_layout(handle: FigureHandle, axes_id: int = 0) -> dict[str, Any]:
    doc = json.loads(handle.layout_json())
    for ax in doc["axes"]:
        if int(ax["axes_id"]) == axes_id:
            return ax
    raise AssertionError(f"Axes layout {axes_id} not found")


def _assert_valid_svg(svg: str, *, min_len: int = 1000) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert "<path" in svg or "<polygon" in svg or "<rect" in svg
    assert len(svg) > min_len
    assert "NaN" not in svg
    assert "inf" not in svg.lower().replace("info", "")


def _assert_valid_pdf(pdf_bytes: bytes, *, min_len: int = 1000) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > min_len


def _assert_valid_wgpu_png(
    png_bytes: bytes,
    *,
    expected_size: tuple[int, int] | None = None,
    min_unique_colors: int = 10,
) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 1000

    with Image.open(io.BytesIO(png_bytes)) as img:
        arr = np.asarray(img)
    assert arr.ndim == 3 and arr.shape[2] in (3, 4)
    if expected_size is not None:
        exp_w, exp_h = expected_size
        assert arr.shape[1] == exp_w
        assert arr.shape[0] == exp_h
    # Confirm non-blank raster output with multiple distinct colors
    unique_colors = np.unique(arr.reshape(-1, arr.shape[2]), axis=0)
    assert len(unique_colors) >= min_unique_colors


def test_available_geo_projections_includes_all_15_new_and_presets() -> None:
    """All 15 new projections and presets appear in available_geo_projections()."""
    avail = plt.available_geo_projections()
    assert len(avail) >= 58
    assert len(set(avail)) == len(avail)
    for name in ALL_15_PROJECTIONS:
        assert name in avail, f"missing '{name}' in available_geo_projections()"

    # Presets already registered in figure.py also instantiate directly via subplots(proj=...)
    for preset in ("gall_peters", "behrmann", "lambert_cylindrical"):
        fig, ax = plt.subplots(proj=preset, figsize=(5.0, 3.0))
        assert ax._is_geo_projection()
        _assert_valid_svg(fig.to_svg())


@pytest.mark.parametrize(
    "alias,kw,expected_variant,expected_fields",
    [
        ("healpix", {"center_lon": 25.0}, "Healpix", {"center_lon": 25.0}),
        ("hpx", {"center_lon": -30.0}, "Healpix", {"center_lon": -30.0}),
        ("spilhaus", {}, "Spilhaus", {}),
        (
            "oblique_mercator",
            {"center_lon": 12.0, "center_lat": 46.0, "azimuth_deg": 35.0},
            "ObliqueMercator",
            {"center_lon": 12.0, "center_lat": 46.0, "azimuth_deg": 35.0},
        ),
        (
            "omerc",
            {"center_lon": -75.0, "center_lat": 40.0, "azimuth_deg": -20.0},
            "ObliqueMercator",
            {"center_lon": -75.0, "center_lat": 40.0, "azimuth_deg": -20.0},
        ),
        ("hotine", {}, "ObliqueMercator", {"azimuth_deg": 45.0}),
        ("natural_earth", {"center_lon": -15.0}, "NaturalEarth", {"center_lon": -15.0}),
        ("ne1", {}, "NaturalEarth", {"center_lon": 0.0}),
        ("natearth", {}, "NaturalEarth", {"center_lon": 0.0}),
        (
            "natural_earth2",
            {"center_lon": 40.0},
            "NaturalEarthII",
            {"center_lon": 40.0},
        ),
        ("ne2", {}, "NaturalEarthII", {"center_lon": 0.0}),
        ("natearth2", {}, "NaturalEarthII", {"center_lon": 0.0}),
        ("wagner4", {"center_lon": 18.0}, "WagnerIV", {"center_lon": 18.0}),
        ("wag4", {}, "WagnerIV", {"center_lon": 0.0}),
        ("putp2p", {}, "WagnerIV", {"center_lon": 0.0}),
        ("wagner7", {"center_lon": -45.0}, "WagnerVII", {"center_lon": -45.0}),
        ("wag7", {}, "WagnerVII", {"center_lon": 0.0}),
        (
            "bonne",
            {"center_lon": 5.0, "std_parallel": 52.0},
            "Bonne",
            {"center_lon": 5.0, "std_parallel": 52.0},
        ),
        (
            "werner",
            {"center_lon": 10.0},
            "Bonne",
            {"center_lon": 10.0, "std_parallel": 90.0},
        ),
        (
            "two_point_equidistant",
            {"lon1": -74.0, "lat1": 40.7, "lon2": 139.7, "lat2": 35.7},
            "TwoPointEquidistant",
            {"lon1": -74.0, "lat1": 40.7, "lon2": 139.7, "lat2": 35.7},
        ),
        (
            "tpeqd",
            {},
            "TwoPointEquidistant",
            {"lon1": -60.0, "lat1": 30.0, "lon2": 60.0, "lat2": 30.0},
        ),
        (
            "gall_peters",
            {"center_lon": 15.0},
            "CylindricalEqualArea",
            {"center_lon": 15.0, "std_parallel": 45.0},
        ),
        (
            "peters",
            {},
            "CylindricalEqualArea",
            {"center_lon": 0.0, "std_parallel": 45.0},
        ),
        (
            "behrmann",
            {"center_lon": -20.0},
            "CylindricalEqualArea",
            {"center_lon": -20.0, "std_parallel": 30.0},
        ),
        (
            "lambert_cylindrical",
            {},
            "CylindricalEqualArea",
            {"center_lon": 0.0, "std_parallel": 0.0},
        ),
        (
            "cea",
            {"center_lon": 10.0},
            "CylindricalEqualArea",
            {"center_lon": 10.0, "std_parallel": 0.0},
        ),
        (
            "hobo_dyer",
            {"center_lon": -10.0},
            "CylindricalEqualArea",
            {"center_lon": -10.0, "std_parallel": 37.5},
        ),
        (
            "hobo-dyer",
            {},
            "CylindricalEqualArea",
            {"center_lon": 0.0, "std_parallel": 37.5},
        ),
        ("europp", {}, "UTM", {"zone": 32, "southern": False}),
        ("euro-pp", {}, "UTM", {"zone": 32, "southern": False}),
        ("osgb", {}, "TransverseMercator", {"center_lon": -2.0, "center_lat": 49.0}),
        ("bng", {}, "TransverseMercator", {"center_lon": -2.0, "center_lat": 49.0}),
    ],
)
def test_all_15_geo_projections_and_aliases_spec_wiring(
    alias: str,
    kw: dict[str, Any],
    expected_variant: str,
    expected_fields: dict[str, Any],
) -> None:
    """Canonical names, aliases, and kwargs populate the exact Rust GeoProjection spec."""
    fig, ax = _make_geo_figure(alias, show_coastlines=False, show_graticules=True, **kw)
    assert ax._is_geo_projection() is True
    geo = _axes_geo_spec(fig._handle)
    proj = geo["projection"]

    if expected_variant == "Spilhaus":
        assert proj == "Spilhaus"
    else:
        assert isinstance(proj, dict) and expected_variant in proj
        fields = proj[expected_variant]
        for k, v in expected_fields.items():
            if isinstance(v, float):
                assert fields[k] == pytest.approx(v, abs=1e-9)
            else:
                assert fields[k] == v


@pytest.mark.parametrize("proj_name,kw", PROJECTION_RENDER_CASES)
def test_all_15_projections_render_svg_pdf_wgpu_png(
    proj_name: str, kw: dict[str, Any]
) -> None:
    """Every new geo projection and preset renders cleanly to SVG, PDF, and WGPU PNG."""
    fig, ax = _make_geo_figure(
        proj_name,
        figsize=(5.0, 3.0),
        show_coastlines=True,
        show_graticules=True,
        show_borders=True,
        **kw,
    )
    ax.format(title=f"Projection ({proj_name})")
    # Overlay sample track, point markers, and a geodesic arc
    if proj_name in ("europp", "osgb"):
        lons = [-5.0, -1.5, 2.5]
        lats = [51.0, 53.5, 55.5]
        dist_km = ax.great_circle(-3.2, 55.95, 2.35, 48.85, color="#e11d48", lw=1.6)
    else:
        lons = [-60.0, 0.0, 60.0]
        lats = [-20.0, 15.0, 35.0]
        dist_km = ax.great_circle(-74.0, 40.7, 2.35, 48.85, color="#e11d48", lw=1.6)
    assert dist_km > 0.0

    ax.plot(lons, lats, color="#2563eb", lw=1.5)
    ax.scatter(lons, lats, color="#f59e0b", s=36.0)

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert f"Projection ({proj_name})" in svg

    pdf = fig.to_pdf()
    _assert_valid_pdf(pdf)

    png = fig.to_png(backend="wgpu", dpi=80.0)
    _assert_valid_wgpu_png(png, expected_size=(400, 240))


@pytest.mark.parametrize("proj_name,kw", PROJECTION_RENDER_CASES)
def test_geo_projection_json_roundtrip_and_layout_sanity(
    proj_name: str, kw: dict[str, Any]
) -> None:
    """JSON serialization roundtrip preserves projection params, layout bounds, and outputs."""
    fig, ax = _make_geo_figure(
        proj_name,
        figsize=(4.5, 2.8),
        show_coastlines=True,
        show_graticules=True,
        show_lakes=True,
        round_boundary=True,
        **kw,
    )
    ax.tissot([0.0, 10.0], [20.0, 45.0], radius_km=350.0, color="#38bdf8", alpha=0.35)

    orig_json = fig._handle.to_json()
    rt_handle = FigureHandle.from_json(orig_json)

    orig_doc = json.loads(orig_json)
    rt_doc = json.loads(rt_handle.to_json())
    assert rt_doc["axes"][0]["projection"] == orig_doc["axes"][0]["projection"]
    orig_patches = orig_doc["axes"][0]["patches"]
    rt_patches = rt_doc["axes"][0]["patches"]
    assert len(rt_patches) == len(orig_patches) == 2
    for p_orig, p_rt in zip(orig_patches, rt_patches):
        np.testing.assert_allclose(
            p_rt["Polygon"]["points"],
            p_orig["Polygon"]["points"],
            rtol=1e-12,
            atol=1e-12,
        )

    orig_lay = _axes_layout(fig._handle)
    rt_lay = _axes_layout(rt_handle)
    assert rt_lay["x_bounds"] == pytest.approx(
        orig_lay["x_bounds"], rel=1e-12, abs=1e-12
    )
    assert rt_lay["y_bounds"] == pytest.approx(
        orig_lay["y_bounds"], rel=1e-12, abs=1e-12
    )

    pb = rt_lay["plot_box"]
    assert math.isfinite(pb["width"]) and pb["width"] > 0.0
    assert math.isfinite(pb["height"]) and pb["height"] > 0.0

    orig_svg = fig._handle.to_svg()
    rt_svg = rt_handle.to_svg()
    assert rt_svg == orig_svg
    _assert_valid_svg(rt_svg)
    _assert_valid_pdf(rt_handle.to_pdf())
    _assert_valid_wgpu_png(
        rt_handle.to_png_with_backend(80.0, "wgpu"),
        expected_size=(360, 224),
    )


def test_basemap_and_choropleth_on_new_projections() -> None:
    """Basemap presets and country choropleths work cleanly on the new projections."""
    data = {"USA": 72.0, "BRA": 64.0, "FRA": 85.0, "JPN": 90.0, "AUS": 79.0}
    for proj_name in ("natural_earth", "wagner4", "spilhaus", "hobo_dyer"):
        fig, ax = _make_geo_figure(proj_name, figsize=(5.2, 3.0))
        ax.format(basemap="minimal", title=f"Choropleth ({proj_name})")
        mappable = ax.choropleth(data, country=True, cmap="Viridis", colorbar=True)
        assert isinstance(mappable, plt.Mappable)
        assert mappable.vmin == pytest.approx(64.0)
        assert mappable.vmax == pytest.approx(90.0)
        _assert_valid_svg(fig.to_svg())
        _assert_valid_pdf(fig.to_pdf())
        _assert_valid_wgpu_png(fig.to_png(backend="wgpu", dpi=72.0))


def test_mathematical_projection_bounds_and_symmetry() -> None:
    """Layout bounds match analytic mathematical bounds for each new projection & preset."""
    # 1. HEALPix: [-pi, pi] x [-pi/2, pi/2]
    fig_hpx, _ = _make_geo_figure("healpix")
    lay_hpx = _axes_layout(fig_hpx._handle)
    assert lay_hpx["x_bounds"] == pytest.approx([-math.pi, math.pi], abs=1e-9)
    assert lay_hpx["y_bounds"] == pytest.approx(
        [-0.5 * math.pi, 0.5 * math.pi], abs=1e-9
    )

    # 2. Spilhaus: normalized unit square [-1, 1]^2
    fig_spil, _ = _make_geo_figure("spilhaus")
    lay_spil = _axes_layout(fig_spil._handle)
    assert lay_spil["x_bounds"] == pytest.approx([-1.0, 1.0], abs=1e-9)
    assert lay_spil["y_bounds"] == pytest.approx([-1.0, 1.0], abs=1e-9)

    # 3. Wagner IV: exact 2:1 aspect ratio and symmetric bounds
    fig_w4, _ = _make_geo_figure("wagner4")
    lay_w4 = _axes_layout(fig_w4._handle)
    assert lay_w4["x_bounds"][0] == pytest.approx(-lay_w4["x_bounds"][1], abs=1e-9)
    assert lay_w4["y_bounds"][0] == pytest.approx(-lay_w4["y_bounds"][1], abs=1e-9)
    assert lay_w4["x_bounds"][1] == pytest.approx(2.0 * lay_w4["y_bounds"][1], abs=1e-9)

    # 4. Natural Earth, Natural Earth II, Wagner VII: symmetric finite bounds
    for name in ("natural_earth", "natural_earth2", "wagner7"):
        fig_n, _ = _make_geo_figure(name)
        lay_n = _axes_layout(fig_n._handle)
        xb, yb = lay_n["x_bounds"], lay_n["y_bounds"]
        assert xb[0] < 0.0 < xb[1]
        assert yb[0] < 0.0 < yb[1]
        assert xb[0] == pytest.approx(-xb[1], abs=1e-9)
        assert yb[0] == pytest.approx(-yb[1], abs=1e-9)

    # 5. Cylindrical equal-area presets: x_max = pi * cos(phi1), y_max = 1 / cos(phi1)
    for preset, std_lat in (
        ("lambert_cylindrical", 0.0),
        ("behrmann", 30.0),
        ("hobo_dyer", 37.5),
        ("gall_peters", 45.0),
    ):
        fig_c, _ = _make_geo_figure(preset)
        lay_c = _axes_layout(fig_c._handle)
        cos_phi1 = math.cos(math.radians(std_lat))
        exp_xmax = math.pi * cos_phi1
        exp_ymax = 1.0 / cos_phi1
        assert lay_c["x_bounds"] == pytest.approx([-exp_xmax, exp_xmax], abs=1e-9)
        assert lay_c["y_bounds"] == pytest.approx([-exp_ymax, exp_ymax], abs=1e-9)

    # 6. Two-Point Equidistant default (-60, 30) to (60, 30): ellipse a = pi - d, b = sqrt(pi * (pi - 2*d))
    fig_tp, _ = _make_geo_figure("two_point_equidistant")
    lay_tp = _axes_layout(fig_tp._handle)
    phi = math.radians(30.0)
    cos_2d = math.sin(phi) ** 2 + (math.cos(phi) ** 2) * math.cos(math.radians(120.0))
    d = 0.5 * math.acos(cos_2d)
    exp_a = math.pi - d
    exp_b = math.sqrt(math.pi * (math.pi - 2.0 * d))
    assert lay_tp["x_bounds"] == pytest.approx([-exp_a, exp_a], abs=1e-9)
    assert lay_tp["y_bounds"] == pytest.approx([-exp_b, exp_b], abs=1e-9)


def test_boundary_cases_antimeridian_poles_and_special_limits() -> None:
    """Boundary values, special mathematical limits, antimeridian crossings, and NaNs render cleanly."""
    # Bonne std_parallel=0.0 matches Sinusoidal bounds [-pi, pi] x [-pi/2, pi/2]
    fig_sinu, _ = _make_geo_figure("bonne", std_parallel=0.0)
    lay_sinu = _axes_layout(fig_sinu._handle)
    assert lay_sinu["x_bounds"] == pytest.approx([-math.pi, math.pi], abs=1e-9)
    assert lay_sinu["y_bounds"] == pytest.approx(
        [-0.5 * math.pi, 0.5 * math.pi], abs=1e-9
    )
    _assert_valid_svg(fig_sinu.to_svg())

    # Bonne std_parallel=+-90.0 (Werner cordiform limit) renders across all 3 backends
    for sp in (90.0, -90.0):
        fig_w, _ = _make_geo_figure("bonne", std_parallel=sp)
        _assert_valid_svg(fig_w.to_svg())
        _assert_valid_pdf(fig_w.to_pdf())
        _assert_valid_wgpu_png(fig_w.to_png(backend="wgpu", dpi=72.0))

    # Oblique Mercator special azimuth limits (0, 90, -90, 360)
    for az in (0.0, 90.0, -90.0, 360.0):
        fig_om, _ = _make_geo_figure(
            "oblique_mercator", center_lon=0.0, center_lat=0.0, azimuth_deg=az
        )
        _assert_valid_svg(fig_om.to_svg())

    # Two-Point Equidistant degenerate coincident & antipodal point pairs do not panic
    for lon1, lat1, lon2, lat2 in [
        (10.0, 20.0, 10.0, 20.0),
        (0.0, 0.0, 180.0, 0.0),
        (0.0, 0.0, 179.0, 0.0),
    ]:
        fig_deg, _ = _make_geo_figure(
            "tpeqd", lon1=lon1, lat1=lat1, lon2=lon2, lat2=lat2
        )
        _assert_valid_svg(fig_deg.to_svg(), min_len=400)
        _assert_valid_pdf(fig_deg.to_pdf(), min_len=400)
        _assert_valid_wgpu_png(
            fig_deg.to_png(backend="wgpu", dpi=72.0),
            min_unique_colors=4,
        )

    # Extreme +/-180 deg, +/-90 deg, shifted center_lon=180, round_boundary toggle, and NaN gaps
    for proj_name in ("healpix", "spilhaus", "natural_earth2", "wagner7"):
        fig_ext, ax_ext = _make_geo_figure(
            proj_name,
            center_lon=180.0 if proj_name != "spilhaus" else None,
            round_boundary=False,
        )
        ax_ext.plot(
            [-180.0, -170.0, float("nan"), 170.0, 180.0, 0.0],
            [-90.0, 0.0, 10.0, 0.0, 90.0, float("inf")],
            color="#0ea5e9",
            lw=1.5,
        )
        ax_ext.scatter(
            [-180.0, 0.0, 180.0, float("nan")],
            [-89.5, 0.0, 89.5, 10.0],
            color="#ef4444",
            s=28.0,
        )
        _assert_valid_svg(fig_ext.to_svg())
        _assert_valid_pdf(fig_ext.to_pdf())
        _assert_valid_wgpu_png(fig_ext.to_png(backend="wgpu", dpi=72.0))


@pytest.mark.parametrize(
    "proj_name,bad_kw",
    [
        ("not_a_real_geo_projection", {}),
        ("healpix", {"center_lon": float("nan")}),
        ("natural_earth", {"center_lon": float("inf")}),
        ("oblique_mercator", {"azimuth_deg": float("nan")}),
        ("oblique_mercator", {"center_lat": float("-inf")}),
        ("bonne", {"std_parallel": 90.1}),
        ("bonne", {"std_parallel": -90.1}),
        ("bonne", {"std_parallel": float("nan")}),
        ("cylindrical_equal_area", {"std_parallel": 90.0}),
        ("cylindrical_equal_area", {"std_parallel": -90.0}),
        ("two_point_equidistant", {"lon1": float("nan")}),
        ("two_point_equidistant", {"lon2": float("inf")}),
        ("two_point_equidistant", {"lat1": 90.5}),
        ("two_point_equidistant", {"lat2": -90.5}),
        ("wagner4", {"lonlim": (float("nan"), 10.0)}),
        ("wagner7", {"latlim": (-10.0, float("inf"))}),
        ("europp", {"lon_step": 0.0}),
        ("osgb", {"lat_step": -5.0}),
    ],
)
def test_geo_projection_invalid_parameter_boundaries(
    proj_name: str, bad_kw: dict[str, Any]
) -> None:
    """Out-of-domain or non-finite projection boundary inputs raise ValueError cleanly."""
    fig = plt.figure(figsize=(4.0, 3.0))
    with pytest.raises(ValueError):
        fig._handle.set_axes_projection_geo(0, projection=proj_name, **bad_kw)
