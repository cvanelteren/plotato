"""Wave 3 long-tail behavioral tests for geo raster/vectors/contour, WCS, CVD, geo recipes, and numeric tickers."""

from __future__ import annotations

import types

import numpy as np
import pytest

import plotato as plt
from plotato._tickers_numeric_fmt import (
    AutoFormatter,
    LogFormatter,
    SciFormatter,
    SigFigFormatter,
    SimpleFormatter,
)
from plotato.cvd import (
    CheckFinding,
    CheckReport,
    _coerce_rgba_f64,
    _validate_severity,
    check_palette,
    simulate_cvd,
    validate_figure_spec,
)
from plotato.geo_recipes import (
    _catmull_rom_resample,
    _extract_stipple_inputs,
    _pole_safe_thin_grid,
    _spherical_thin_points,
    geo_stipple,
    weather_front,
)
from plotato.wcs import (
    WcsTransform,
    _extract_skycoord_lonlat,
    _resolve_coord_index,
    _to_deg,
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


def test_geo_raster_vectors_and_contour_branches() -> None:
    """Verify geo_raster validation/orientations, geo_vector geometry types, and geo_contour/streamplot."""
    fig, ax = plt.subplots(proj="plate_carree")
    arr2d = np.arange(16, dtype=np.float64).reshape(4, 4)

    # Validation errors on geo_raster
    with pytest.raises(ValueError, match="2D scalar or 3D"):
        ax.geo_raster(np.zeros((2, 2, 2, 2)))
    with pytest.raises(ValueError, match="affine must have 6"):
        ax.geo_raster(arr2d, affine=[0, 1, 2])
    with pytest.raises(ValueError, match="at least 2 elements"):
        ax.geo_raster(arr2d, lon=[0.0], lat=[0.0, 1.0])
    with pytest.raises(ValueError, match="lon array must have at least 2"):
        ax.geo_raster(arr2d, lon=[0.0])
    with pytest.raises(ValueError, match="lat array must have at least 2"):
        ax.geo_raster(arr2d, lat=[0.0])
    with pytest.raises(ValueError, match="extent must have 4"):
        ax.geo_raster(arr2d, extent=(0, 1, 2))
    with pytest.raises(ValueError, match="out_shape must be positive"):
        ax.geo_raster(arr2d, extent=(-10, 10, -10, 10), out_shape=(0, 4))
    with pytest.raises(ValueError, match="3 \\(RGB\\) or 4 \\(RGBA\\)"):
        ax.geo_raster(np.zeros((4, 4, 2), dtype=np.uint8), extent=(-10, 10, -10, 10))

    # Reversed lon only, reversed lat only, and non-geo axes with EPSG:4326
    ax.geo_raster(arr2d, lon=np.array([20.0, 10.0, 0.0, -10.0]))
    ax.geo_raster(arr2d, lat=np.array([-20.0, -10.0, 0.0, 10.0]))
    fig_cart, ax_cart = plt.subplots()
    ax_cart.geo_raster(arr2d, extent=(0, 10, 0, 10), source_crs="EPSG:4326")
    assert "<image" in fig_cart.to_svg() or "<rect" in fig_cart.to_svg()

    # geo_vector with GeometryCollection, MultiLineString, MultiPoint, None geom, empty coords, bad prop value, none colors
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": None, "properties": {"v": 1.0}},
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": []},
                "properties": {"v": 2.0},
            },
            {
                "type": "Feature",
                "geometry": {
                    "type": "GeometryCollection",
                    "geometries": [
                        {
                            "type": "MultiLineString",
                            "coordinates": [
                                [[0, 0], [5, 5]],
                                [[10, 0], [15, 5]],
                                [[1, 1]],
                            ],
                        },
                        {"type": "MultiPoint", "coordinates": [[2.0, 3.0], [4.0, 5.0]]},
                        {
                            "type": "Polygon",
                            "coordinates": [
                                [[-5, -5], [5, -5], [5, 5], [-5, 5], [-5, -5]]
                            ],
                        },
                    ],
                },
                "properties": {"v": "not-a-number"},
            },
        ],
    }
    fig_v, ax_v = plt.subplots(proj="plate_carree")
    ax_v.geo_vector(fc, column="v")
    ax_v.geo_vector(fc, facecolor="none", edgecolor="none", color="none")
    svg_v = fig_v.to_svg()
    assert "<path" in svg_v or "<circle" in svg_v

    # geo_streamplot & geo_contourf non-DataArray path on Cartesian axes (auto-promotes to plate_carree + cyclic_wrap + coast + title)
    fig_c, ax_c = plt.subplots()
    lon = np.linspace(0.0, 330.0, 12)
    lat = np.linspace(-60.0, 60.0, 7)
    z = np.sin(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]
    ax_c.geo_contourf(lon, lat, z, cyclic_wrap=True, coast=True, title="Cyclic Field")
    assert "Cyclic Field" in fig_c.to_svg()

    fig_s, ax_s = plt.subplots()
    u = np.ones((7, 12))
    v = np.zeros((7, 12))
    ax_s.geo_streamplot(lon, lat, u, v)
    assert "<path" in fig_s.to_svg()


def test_wcs_helpers_proxies_and_errors() -> None:
    """Verify WCS helper conversions, coordinate errors, span estimation, and repr strings."""
    assert _to_deg(None) is None

    # Duck-typed SkyCoord with transform_to
    class FakeAngle:
        def __init__(self, deg: float) -> None:
            self.deg = deg

        def to_value(self, _unit: str) -> float:
            return self.deg

    class FakeSkyCoord:
        def __init__(self, frame_name: str, lon: float, lat: float) -> None:
            self.frame = types.SimpleNamespace(name=frame_name)
            self.spherical = types.SimpleNamespace(
                lon=FakeAngle(lon), lat=FakeAngle(lat)
            )

        def transform_to(self, target: str) -> FakeSkyCoord:
            return FakeSkyCoord(target, 123.0, -45.0)

    lon_d, lat_d, frame_d = _extract_skycoord_lonlat(
        FakeSkyCoord("icrs", 10.0, 20.0), target_frame="galactic"
    )
    assert (
        lon_d[0] == pytest.approx(123.0)
        and lat_d[0] == pytest.approx(-45.0)
        and frame_d.lower() == "galactic"
    )

    with pytest.raises(IndexError):
        _resolve_coord_index(2)
    with pytest.raises(KeyError):
        _resolve_coord_index("bad_key")
    with pytest.raises(TypeError):
        _resolve_coord_index(3.14)  # type: ignore[arg-type]

    fig, ax = plt.subplots(
        proj="wcs",
        proj_kw={"crpix": (32.0, 32.0), "crval": (180.0, 0.0), "cdelt": (-0.05, 0.05)},
    )
    ax.imshow(np.zeros((64, 64), dtype=np.float64), origin="lower")
    tf = WcsTransform(ax, frame="world")
    assert "WcsTransform(" in repr(tf)
    with pytest.raises(ValueError, match="requires both lon and lat"):
        tf.world_to_pixel(180.0)

    coords = ax.coords
    assert "WcsCoordsProxy(" in repr(coords)
    c0, c1 = coords[0], coords[1]
    assert "WcsAxisCoord(" in repr(c0)
    with pytest.raises(ValueError, match="number must be >= 1"):
        c0.set_ticks(number=0)
    assert c0.set_ticks(number=4) is c0
    assert c1.set_ticks(number=4) is c1
    assert c0._estimate_axis_span_deg() is not None
    assert c1._estimate_axis_span_deg() is not None

    ov = ax.get_coords_overlay("galactic")
    assert "WcsOverlayProxy(" in repr(ov)
    ov0, ov1 = ov[0], ov[1]
    assert "overlay=" in repr(ov0)
    assert ov0._estimate_axis_span_deg() is not None
    ov0.set_ticklabel_visible(True)
    ov1.set_ticklabel_visible(False)
    ov0.set_ticklabel_position("t")
    ov1.set_ticklabel_position("r")
    assert "<svg" in fig.to_svg() and "<text" in fig.to_svg()


def test_cvd_validation_formatting_and_simulation_edges() -> None:
    """Verify CVD input validation, CheckFinding/CheckReport string/HTML output, and simulate_cvd."""
    with pytest.raises(TypeError, match="severity must be a float"):
        _validate_severity(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="3 \\(RGB\\) or 4 \\(RGBA\\)"):
        _coerce_rgba_f64((1.0, 2.0))
    with pytest.raises(ValueError, match="invalid color channel"):
        _coerce_rgba_f64((True, 0.0, 0.0))
    with pytest.raises(TypeError, match="invalid color channel"):
        _coerce_rgba_f64((0.5, "x", 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid color specification"):
        _coerce_rgba_f64(12345)  # type: ignore[arg-type]

    f_dict = {
        "severity": "info",
        "code": "C001",
        "category": "color",
        "message": "Informational finding",
        "axes_index": 0,
        "suggestion": "Try another color",
        "details": {"element": "line_0"},
    }
    finding = CheckFinding.from_dict(f_dict)
    assert finding["element"] == "line_0"
    assert "[INFO:C001] (axes 0)" in str(finding)
    assert "Suggestion: Try another color" in str(finding)

    rep = CheckReport(
        ok=False,
        score=90,
        error_count=0,
        warning_count=0,
        info_count=1,
        journal=None,
        findings=[finding],
        summary="1 info",
    )
    assert len(rep.infos) == 1
    assert "Informational finding" in str(rep)
    html = rep._repr_html_()
    assert "C001" in html and "Try another color" in html

    with pytest.raises(TypeError, match="spec must be"):
        validate_figure_spec(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="kind must be a str"):
        simulate_cvd("#ff0000", kind=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape \\(H, W, 3\\) or \\(H, W, 4\\)"):
        simulate_cvd(np.zeros((2, 2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="finite and in \\[0.0, 1.0\\]"):
        simulate_cvd(np.full((2, 2, 3), 2.5, dtype=np.float32))
    with pytest.raises(ValueError, match="uint8 or floating dtype"):
        simulate_cvd(np.zeros((2, 2, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="3 \\(RGB\\) or 4 \\(RGBA\\)"):
        simulate_cvd((0.2, 0.4))
    with pytest.raises(TypeError, match="color_or_image must be"):
        simulate_cvd(object())  # type: ignore[arg-type]

    # severity=0.0 identity fast-path for 3-tuple RGB
    assert simulate_cvd((0.2, 0.5, 0.8), severity=0.0) == (0.2, 0.5, 0.8)

    with pytest.raises(ValueError, match="min_delta_e must be"):
        check_palette(["#ff0000", "#00ff00"], min_delta_e=0.0)
    with pytest.raises(TypeError, match="each entry in kinds must be a str"):
        check_palette(["#ff0000", "#00ff00"], kinds=[123])  # type: ignore[list-item]


def test_geo_recipes_stipple_and_weather_front_branches() -> None:
    """Verify spherical/pole thinning, stipple array shapes/errors, and weather front edge cases."""
    lons1 = np.array([10.0])
    lats1 = np.array([20.0])
    tl, ta = _spherical_thin_points(lons1, lats1, 0.0)
    assert tl.size == 1 and ta.size == 1

    # Pole-safe thinning with pole row (>= 89.25) and empty mask
    lon2d, lat2d = np.meshgrid(np.linspace(-180, 180, 8), np.array([-45.0, 0.0, 89.5]))
    mask_pole = np.ones_like(lon2d, dtype=bool)
    plon, plat = _pole_safe_thin_grid(
        lon2d,
        lat2d,
        mask_pole,
        stride_lat=1,
        stride_lon=1,
        min_spacing_deg=10.0,
        pole_safe=True,
    )
    assert np.any(plat >= 89.0)
    elon, elat = _pole_safe_thin_grid(
        lon2d,
        lat2d,
        np.zeros_like(lon2d, dtype=bool),
        stride_lat=1,
        stride_lon=1,
        min_spacing_deg=10.0,
        pole_safe=True,
    )
    assert elon.size == 0 and elat.size == 0

    # _extract_stipple_inputs validation & numeric non-bool mask
    _, _, bm, is_g, _ = _extract_stipple_inputs(
        (lon2d, lat2d, np.array([[0, 1] * 4] * 3, dtype=float)),
        mask=None,
        pvalues=None,
        alpha_level=None,
        alpha=0.5,
    )
    assert is_g is True and bm.dtype == bool
    with pytest.raises(ValueError, match="must share shape"):
        _extract_stipple_inputs(
            (lon2d, lat2d, np.ones((2, 2), dtype=bool)),
            mask=None,
            pvalues=None,
            alpha_level=None,
            alpha=None,
        )
    with pytest.raises(ValueError, match="equal length"):
        _extract_stipple_inputs(
            (np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([True])),
            mask=None,
            pvalues=None,
            alpha_level=None,
            alpha=None,
        )
    with pytest.raises(ValueError, match="Unsupported shapes"):
        _extract_stipple_inputs(
            (lon2d, np.array([0.0, 1.0]), np.array([True, False])),
            mask=None,
            pvalues=None,
            alpha_level=None,
            alpha=None,
        )

    # geo_stipple on Cartesian axes (auto-promotes) and bad stride tuple
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="stride tuple must have length 2"):
        geo_stipple(ax, lon2d, lat2d, mask_pole, stride=(1, 2, 3))  # type: ignore[arg-type]
    geo_stipple(ax, lon2d, lat2d, mask_pole, stride=(1, 1))
    assert "<circle" in fig.to_svg() or "<path" in fig.to_svg()

    # Catmull-rom short array & weather_front validation + degenerate zero-length path
    rx, ry = _catmull_rom_resample(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert rx.size == 2 and ry.size == 2
    with pytest.raises(ValueError, match="equal-length lon and lat"):
        weather_front(ax, [0.0], [0.0])
    assert weather_front(ax, [5.0, 5.0], [10.0, 10.0]) is ax


def test_geo_stipple_xarray_dataarray_variants() -> None:
    """Verify geo_stipple DataArray branches (missing coords, transposed dims, 2D coords, bool/numeric)."""
    xr = pytest.importorskip("xarray")

    da_bad = xr.DataArray(np.ones((3, 4)), dims=("a", "b"))
    with pytest.raises(ValueError, match="CF-detectable longitude and latitude"):
        _extract_stipple_inputs(
            (da_bad,), mask=None, pvalues=None, alpha_level=None, alpha=None
        )

    # Transposed (lon, lat) bool DataArray
    da_bool = xr.DataArray(
        np.array([[True, False], [False, True], [True, True]]),
        dims=("lon", "lat"),
        coords={"lon": [0.0, 10.0, 20.0], "lat": [-10.0, 10.0]},
    )
    lo, la, bm, is_g, _ = _extract_stipple_inputs(
        (da_bool,), mask=None, pvalues=None, alpha_level=None, alpha=None
    )
    assert is_g is True and lo.shape == la.shape == bm.shape == (2, 3)

    # 2D curvilinear coords + float non-p-value DataArray
    lon2, lat2 = np.meshgrid([0.0, 10.0], [-5.0, 5.0])
    da_2d = xr.DataArray(
        np.array([[0.0, 2.0], [3.0, 0.0]]),
        dims=("y", "x"),
        coords={"lon": (("y", "x"), lon2), "lat": (("y", "x"), lat2)},
    )
    _, _, bm2, _, _ = _extract_stipple_inputs(
        (da_2d,), mask=None, pvalues=None, alpha_level=None, alpha=0.6
    )
    assert int(bm2.sum()) == 2


def test_tickers_numeric_formatters_edge_cases() -> None:
    """Verify AutoFormatter, SimpleFormatter, SciFormatter, LogFormatter, and SigFigFormatter edges."""
    af = AutoFormatter(precision=2, zerotrim=True, prefix="$", suffix="m")
    assert af.format_data(float("nan")) == ""
    assert af.format_data(1.50) == "$1.5m"
    assert af.format_data(-1e-16) == "$0m"
    assert af.to_plotato_spec()["kind"] == "auto"
    af_free = AutoFormatter()
    assert "e" in af_free.format_data(1e6).lower()
    assert af_free.format_data(-0.0000000000000001) == "0"

    sf = SimpleFormatter(zerotrim=True)
    assert sf.format_data(float("inf")) == ""
    assert sf.format_data(1.2345) == "1.2345"
    assert sf.format_data(-1e-13) == "0"

    with pytest.raises(ValueError, match="precision must be >= 0"):
        SciFormatter(precision=-1)
    sci = SciFormatter(precision=1)
    assert sci.format_data(float("nan")) == ""
    assert "10" in sci.format_data(9.99e3)  # rounds mantissa >= 10 -> carries exponent
    assert sci.format_data(100.0).startswith("10")

    with pytest.raises(ValueError, match="base must be > 1"):
        LogFormatter(base=1.0)
    lf = LogFormatter(base=10.0, labelOnlyBase=False, minor_thresholds=(2.0, 0.5))
    assert lf.format_data(float("nan")) == ""
    assert lf.format_data(0.0) == "0"
    assert lf.format_ticks([10.0]) == ["10¹"]
    assert lf.format_ticks([1.0, 10.0, 100.0]) == ["1", "10¹", "10²"]
    # Trigger _numdec > t_all and _numdec > t_few minor suppression
    lf._numdec = 5.0
    assert lf.format_data(20.0) == ""
    lf._numdec = 1.0
    assert lf.format_data(15.0) == ""  # non-integer mantissa
    assert lf.format_data(30.0) == ""  # mantissa 3 not in (2, 5)
    lf_zero = LogFormatter(base=10.0, labelOnlyBase=False, minor_thresholds=(0.0, 0.0))
    lf_zero._numdec = 0.0
    assert lf_zero.format_data(20.0) == ""
    lf_b2 = LogFormatter(base=2.0, labelOnlyBase=False)
    assert lf_b2.format_data(4.0) != ""

    with pytest.raises(ValueError, match="sigfig must be >= 1"):
        SigFigFormatter(sigfig=0)
    with pytest.raises(ValueError, match="base must be finite"):
        SigFigFormatter(base=0.0)
    sff = SigFigFormatter(sigfig=2)
    assert sff._decimal_place(0.0) == 0
    assert sff.format_data(float("nan")) == ""
    assert sff.format_data(0.0) == "0"
    assert sff.format_data(-1e-16) == "0"
