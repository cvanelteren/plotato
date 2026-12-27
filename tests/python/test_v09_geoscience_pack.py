"""Comprehensive offline unit and multi-backend render tests for v0.9 geoscience recipes,
cached slippy basemaps, and Day-1 soak polish fixes.

Zero network access: slippy basemap tests inject deterministic synthetic PNG
tiles via `tile_fetcher` and verify persistent disk-cache hit behavior.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import plotato as plt
import pytest
from PIL import Image
from plotato.basemaps import _decode_png_stdlib


def _assert_all_backends_render(fig: plt.Figure, tmp_path: Path, stem: str) -> None:
    """Verify SVG, PDF, PNG, and TIFF exports all produce valid non-empty output."""
    svg = fig.to_svg()
    assert "<svg" in svg and len(svg) > 500

    pdf_path = tmp_path / f"{stem}.pdf"
    png_path = tmp_path / f"{stem}.png"
    tif_path = tmp_path / f"{stem}.tif"
    fig.save(str(pdf_path))
    fig.save(str(png_path), dpi=100)
    fig.save(str(tif_path), dpi=100)

    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    tif_bytes = tif_path.read_bytes()
    assert tif_bytes[:2] in (b"II", b"MM") and len(tif_bytes) > 500


def _make_synthetic_png_tile(z: int, x: int, y: int, size: int = 32) -> bytes:
    """Generate a deterministic synthetic RGBA PNG tile keyed by (z, x, y)."""
    arr = np.empty((size, size, 4), dtype=np.uint8)
    arr[:, :, 0] = (40 + 37 * x + 11 * z) % 256
    arr[:, :, 1] = (90 + 53 * y + 17 * z) % 256
    arr[:, :, 2] = (150 + 29 * (x + y)) % 256
    arr[:, :, 3] = 255
    # Distinct corner marker to verify mosaic orientation
    arr[:4, :4, :3] = 250
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


class _DuckCoord:
    def __init__(
        self, values: Any, attrs: dict[str, Any] | None = None, name: str | None = None
    ) -> None:
        self.values = np.asarray(values)
        self.attrs = attrs or {}
        self.name = name


class _DuckDataArray:
    def __init__(
        self,
        values: Any,
        *,
        dims: tuple[str, ...],
        coords: dict[str, Any],
        attrs: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> None:
        self.values = np.asarray(values)
        self.dims = dims
        self.coords = coords
        self.attrs = attrs or {}
        self.name = name

    @property
    def ndim(self) -> int:
        return self.values.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


# ---------------------------------------------------------------------------
# 1. Pole-safe geo_stipple
# ---------------------------------------------------------------------------


def test_geo_stipple_pole_safe_reduces_high_latitude_clustering(tmp_path: Path) -> None:
    lon = np.linspace(-180.0, 180.0, 73)
    lat = np.linspace(-88.0, 88.0, 45)
    all_sig = np.ones((lat.size, lon.size), dtype=bool)

    _fig_raw, ax_raw = plt.subplots(proj="robin")
    info_raw = ax_raw.geo_stipple(lon, lat, all_sig, pole_safe=False)

    fig_safe, ax_safe = plt.subplots(proj="robin")
    info_safe = ax_safe.geo_stipple(
        lon, lat, all_sig, pole_safe=True, color="#111111", size=4.0
    )

    raw_polar = int(np.sum(np.abs(info_raw["lat"]) >= 75.0))
    safe_polar = int(np.sum(np.abs(info_safe["lat"]) >= 75.0))
    raw_eq = int(np.sum(np.abs(info_raw["lat"]) <= 15.0))
    safe_eq = int(np.sum(np.abs(info_safe["lat"]) <= 15.0))

    assert safe_polar < raw_polar * 0.35
    assert safe_eq == raw_eq
    assert info_safe["n_points"] < info_raw["n_points"]
    _assert_all_backends_render(fig_safe, tmp_path, "geo_stipple_robin")


def test_geo_stipple_min_spacing_deg_and_pvalues_and_xarray(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-85.0, 85.0, 35)
    pvals = rng.uniform(0.0, 0.25, size=(lat.size, lon.size))

    fig, ax = plt.subplots(proj="npstere")
    info = ax.geo_stipple(
        lon,
        lat,
        pvalues=pvals,
        alpha=0.05,
        pole_safe=True,
        min_spacing_deg=12.0,
        marker="+",
        size=8.0,
        color="#0F172A",
        zorder=5,
    )
    assert info["n_points"] > 0
    # Verify pairwise spherical separation >= min_spacing_deg
    lrad = np.deg2rad(info["lon"])
    brad = np.deg2rad(info["lat"])
    vecs = np.column_stack(
        [np.cos(brad) * np.cos(lrad), np.cos(brad) * np.sin(lrad), np.sin(brad)]
    )
    dots = vecs @ vecs.T
    np.fill_diagonal(dots, -1.0)
    assert float(np.max(dots)) <= math.cos(math.radians(12.0)) + 1e-6

    # xarray / duck CF DataArray with [0, 360] longitudes wrapped to [-180, 180]
    da_p = _DuckDataArray(
        pvals,
        dims=("lat", "lon"),
        coords={
            "lat": _DuckCoord(
                lat, {"standard_name": "latitude", "units": "degrees_north"}
            ),
            "lon": _DuckCoord(
                lon, {"standard_name": "longitude", "units": "degrees_east"}
            ),
        },
        name="p_value",
    )
    _fig_da, ax_da = plt.subplots(proj="plate_carree")
    info_da = ax_da.geo_stipple(da_p, alpha_level=0.04, pole_safe=True, stride=(1, 1))
    assert info_da["n_points"] > 0
    assert float(np.min(info_da["lon"])) >= -180.0
    assert float(np.max(info_da["lon"])) <= 180.0
    _assert_all_backends_render(fig, tmp_path, "geo_stipple_npstere")


# ---------------------------------------------------------------------------
# 2. Pressure cross-section, Hovmoller & Synoptic Weather Fronts
# ---------------------------------------------------------------------------


def test_pressure_section_log_p_altitude_contours_and_winds(tmp_path: Path) -> None:
    lat = np.linspace(-80.0, 80.0, 33)
    p_pa = np.array(
        [100000, 85000, 70000, 50000, 30000, 20000, 10000, 5000, 2000, 1000],
        dtype=float,
    )
    lat2d, p2d = np.meshgrid(lat, p_pa / 100.0)
    u_jet = 35.0 * np.exp(
        -(((np.abs(lat2d) - 35.0) / 15.0) ** 2) - (np.log(p2d / 200.0) / 0.8) ** 2
    )
    theta = 290.0 * (1000.0 / p2d) ** 0.286 - 20.0 * np.sin(np.deg2rad(lat2d)) ** 2
    w_vel = 0.4 * np.sin(np.deg2rad(2.0 * lat2d))

    fig, ax = plt.subplots()
    m = ax.pressure_section(
        lat,
        p_pa,  # auto-converted from Pa to hPa
        u_jet,
        contours=theta,
        contour_levels=6,
        u=u_jet,
        w=w_vel,
        wind_kind="quiver",
        wind_stride=(2, 4),
        cmap="BuRd",
        title="Zonal-mean jet",
    )
    assert m is not None
    spec = json.loads(fig.to_json())
    cfg = spec["axes"][0]["config"]
    assert "Log" in cfg["yscale"]
    assert cfg["invert_y"] is True  # inverted: 1000 hPa bottom -> 10 hPa top
    assert cfg["ylim"] == pytest.approx([10.0, 1000.0])
    svg = fig.to_svg()
    assert "Pressure" in svg
    assert "altitude" in svg.lower()
    _assert_all_backends_render(fig, tmp_path, "pressure_section")

    # Also exercise wind_kind="barbs" + DataArray path
    da = _DuckDataArray(
        u_jet,
        dims=("plev", "lat"),
        coords={
            "plev": _DuckCoord(p_pa, {"units": "Pa", "standard_name": "air_pressure"}),
            "lat": _DuckCoord(lat, {"units": "deg", "long_name": "Latitude"}),
        },
        attrs={"long_name": "Zonal wind", "units": "m s-1"},
    )
    fig2, ax2 = plt.subplots()
    ax2.pressure_section(
        da, kind="pcolormesh", u=u_jet, w=w_vel, wind_kind="barbs", wind_stride=(2, 5)
    )
    assert "<svg" in fig2.to_svg()


def test_hovmoller_vertical_horizontal_diverging_and_datetimes(tmp_path: Path) -> None:
    lon = np.linspace(0.0, 360.0, 49)
    days = np.arange("2025-01-01", "2025-02-20", dtype="datetime64[D]")
    t_num = np.arange(days.size, dtype=float)
    lon2d, t2d = np.meshgrid(lon, t_num)
    olr_anom = 24.0 * np.sin(np.deg2rad(2.0 * lon2d) - 2.0 * np.pi * t2d / 25.0)

    fig_v, ax_v = plt.subplots()
    mv = ax_v.hovmoller(
        lon,
        days,
        olr_anom,
        orientation="vertical",
        contours=olr_anom,
        contour_levels=[-15.0, 0.0, 15.0],
        title="Vertical Hovmoller",
    )
    assert mv.colormap == "BuRd"
    assert abs(mv.vmin + mv.vmax) < 1e-6  # auto-symmetric around 0
    svg_v = fig_v.to_svg()
    assert "2025-01-01" in svg_v
    _assert_all_backends_render(fig_v, tmp_path, "hovmoller_vertical")

    # Horizontal orientation with Python datetime.date sequence
    py_dates = [
        dt.date(2025, 1, 1) + dt.timedelta(days=int(k)) for k in range(days.size)
    ]
    fig_h, ax_h = plt.subplots()
    mh = ax_h.hovmoller(
        lon,
        py_dates,
        olr_anom,
        orientation="horizontal",
        kind="pcolormesh",
        title="Horizontal Hovmoller",
    )
    assert mh.colormap == "BuRd"
    assert "2025-01-01" in fig_h.to_svg()


def test_weather_front_all_four_synoptic_types(tmp_path: Path) -> None:
    fig, ax = plt.subplots(proj="merc")
    ax.format(lonlim=(-30.0, 30.0), latlim=(34.0, 66.0), coast=True)
    ax.weather_front(
        [-24, -18, -12, -5, 2], [40, 44, 49, 53, 56], kind="cold", side=-1, label="Cold"
    )
    ax.weather_front(
        [2, 8, 15, 22], [56, 54, 51, 47], kind="warm", side=1, label="Warm"
    )
    ax.weather_front(
        [-10, -4, 2], [60, 58, 56], kind="occluded", side=1, label="Occluded"
    )
    ax.weather_front(
        [-22, -14, -6, 2],
        [38, 37.5, 38.5, 39],
        kind="stationary",
        side=1,
        label="Stationary",
    )

    spec = json.loads(fig.to_json())
    patches = spec["axes"][0]["patches"]
    # Multiple triangle & semicircle symbol polygons added across the 4 fronts
    assert len(patches) >= 20
    _assert_all_backends_render(fig, tmp_path, "weather_fronts_merc")

    with pytest.raises(ValueError, match="weather_front kind"):
        ax.weather_front([0, 1], [0, 1], kind="supercell")


# ---------------------------------------------------------------------------
# 3. Seismology Beachballs & Geological Stratigraphic Columns
# ---------------------------------------------------------------------------


def test_beachball_sdr_moment_tensors_and_geo_catalog(tmp_path: Path) -> None:
    # Verify exact Aki & Richards strike-dip-rake conversion for thrust fault
    m_thrust = plt.moment_tensor_from_sdr(0.0, 45.0, 90.0)
    assert m_thrust[0] == pytest.approx(1.0, abs=1e-6)
    assert m_thrust[2] == pytest.approx(-1.0, abs=1e-6)

    fig, ax = plt.subplots()
    r_ss = ax.beachball(
        (0.0, 90.0, 0.0),
        xy=(0.0, 0.0),
        radius=0.9,
        projection="schmidt",
        facecolor="#1D4ED8",
    )
    r_rev = ax.beachball(
        (0.0, 45.0, 90.0),
        xy=(2.2, 0.0),
        radius=0.9,
        projection="schmidt",
        facecolor="#DC2626",
    )
    r_norm = ax.beachball(
        (0.0, 45.0, -90.0),
        xy=(4.4, 0.0),
        radius=0.9,
        projection="wulff",
        facecolor="#059669",
    )
    r_exp = ax.beachball([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], xy=(0.0, 2.4), radius=0.9)
    r_imp = ax.beachball([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0], xy=(2.2, 2.4), radius=0.9)
    r_clvd = ax.beachball([-2.0, 1.0, 1.0, 0.0, 0.0, 0.0], xy=(4.4, 2.4), radius=0.9)
    ax.format(xlim=(-1.4, 5.8), ylim=(-1.4, 3.8), aspect=1.0)

    # Double-couple equal-area beachballs have ~50% compressional area
    assert 0.43 <= r_ss["compressional_fraction"] <= 0.57
    assert 0.43 <= r_rev["compressional_fraction"] <= 0.57
    assert 0.25 <= r_norm["compressional_fraction"] <= 0.75
    assert r_exp["compressional_fraction"] > 0.94
    assert r_imp["compressional_fraction"] == pytest.approx(0.0, abs=1e-6)
    # CLVD ring has an outer compressional loop + inner dilatational hole
    assert r_clvd["n_patches"] == 2
    assert 0.2 < r_clvd["compressional_fraction"] < 0.85
    _assert_all_backends_render(fig, tmp_path, "beachballs_2d")

    # Vectorized earthquake catalog on GeoAxes
    fig_g, ax_g = plt.subplots(proj="merc")
    ax_g.format(lonlim=(132.0, 148.0), latlim=(32.0, 43.0), coast=True)
    cat = ax_g.beachballs(
        [(15.0, 85.0, 5.0), (195.0, 25.0, 85.0), [0.6, -0.4, -0.2, 0.3, -0.2, 0.4]],
        [136.5, 141.8, 143.5],
        [35.2, 37.9, 39.6],
        radii=[0.6, 0.9, 0.75],
        facecolors=["#1D4ED8", "#DC2626", "#7C3AED"],
    )
    assert len(cat) == 3
    # Higher latitude beachball has larger rx/ry cos(lat) correction
    assert (
        cat[2]["radius"][0] / cat[2]["radius"][1]
        > cat[0]["radius"][0] / cat[0]["radius"][1]
    )
    _assert_all_backends_render(fig_g, tmp_path, "beachballs_geo")


def test_stratigraphic_column_all_12_lithologies_and_modes(tmp_path: Path) -> None:
    lithologies = list(plt.geo_seismo_strat.LITHOLOGY_STYLES.keys())
    assert len(lithologies) == 12
    beds = [
        {
            "thickness": 2.5 + 0.3 * i,
            "lithology": lith,
            "formation": f"Unit {i + 1} ({lith})",
        }
        for i, lith in enumerate(lithologies)
    ]

    fig, ax = plt.subplots()
    ax.stratigraphic_column(
        beds, depth_mode="depth", title="Full 12-Lithology Core Log"
    )
    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["invert_y"] is True  # inverted depth axis
    svg = fig.to_svg()
    assert "Unit 1 (sandstone)" in svg
    assert "Depth" in svg
    _assert_all_backends_render(fig, tmp_path, "stratigraphic_column")

    # Height mode with explicit top/bottom and pandas DataFrame (if installed)
    beds_h = [
        {
            "top": 0.0,
            "bottom": 3.0,
            "lithology": "conglomerate",
            "grain_size": "gravel",
            "label": "Basal Cgl",
        },
        {
            "top": 3.0,
            "bottom": 8.0,
            "lithology": "sandstone",
            "grain_size": 0.85,
            "label": "Channel Sst",
        },
        {
            "top": 8.0,
            "bottom": 12.0,
            "lithology": "shale",
            "grain_size": "clay",
            "label": "Floodplain Sh",
        },
    ]
    fig_h, ax_h = plt.subplots()
    ax_h.stratigraphic_column(beds_h, depth_mode="height", show_grain_axis=True)
    assert json.loads(fig_h.to_json())["axes"][0]["config"]["invert_y"] is False


# ---------------------------------------------------------------------------
# 4. Cached Slippy Web-Tile Basemaps (100% offline with mock tile_fetcher)
# ---------------------------------------------------------------------------


def test_add_basemap_offline_tile_fetcher_cache_hits_and_reprojection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers = plt.available_basemap_providers()
    for expected in (
        "osm",
        "carto_positron",
        "carto_dark",
        "carto_voyager",
        "esri_imagery",
        "esri_topo",
        "opentopomap",
    ):
        assert expected in providers

    calls: list[tuple[int, int, int, str]] = []

    def mock_fetcher(z: int, x: int, y: int, url: str) -> bytes:
        calls.append((z, x, y, url))
        return _make_synthetic_png_tile(z, x, y, size=32)

    cache_dir = tmp_path / "tile_cache"
    monkeypatch.setenv("PLOTATO_TILE_CACHE_DIR", str(cache_dir))

    # First render: cold cache -> fetches tiles & persists to disk
    fig1, ax1 = plt.subplots(proj="merc")
    ax1.format(lonlim=(-4.0, 12.0), latlim=(45.0, 54.0), coast=True)
    m1 = ax1.add_basemap(
        "carto_positron",
        zoom=4,
        tile_fetcher=mock_fetcher,
        out_shape=(64, 96),
        alpha=0.9,
    )
    info1 = m1.basemap_info
    assert info1["provider"] == "carto_positron"
    assert info1["zoom"] == 4
    assert info1["n_tiles"] >= 1
    assert info1["cache_hits"] == 0
    assert info1["cache_misses"] == info1["n_tiles"]
    assert len(calls) == info1["n_tiles"]
    assert "CARTO" in fig1.to_svg()
    _assert_all_backends_render(fig1, tmp_path, "basemap_merc")

    # Second render: warm disk cache -> 100% cache hits, 0 fetcher calls!
    fig2, ax2 = plt.subplots(proj="robin")
    ax2.format(lonlim=(-4.0, 12.0), latlim=(45.0, 54.0), coast=True)
    m2 = ax2.add_basemap(
        "carto_positron",
        zoom=4,
        tile_fetcher=mock_fetcher,
        out_shape=(64, 96),
        attribution=False,
    )
    info2 = m2.basemap_info
    assert info2["cache_hits"] == info1["n_tiles"]
    assert info2["cache_misses"] == 0
    assert len(calls) == info1["n_tiles"]  # ZERO new fetches!
    assert "CARTO" not in fig2.to_svg()
    _assert_all_backends_render(fig2, tmp_path, "basemap_robin")

    # Custom URL template + auto zoom
    custom_calls: list[str] = []

    def custom_fetcher(z: int, x: int, y: int, url: str) -> bytes:
        custom_calls.append(url)
        return _make_synthetic_png_tile(z, x, y, size=16)

    fig3, ax3 = plt.subplots(proj="lcc")
    ax3.format(lonlim=(0.0, 10.0), latlim=(46.0, 52.0))
    m3 = ax3.add_basemap(
        "https://tiles.example.test/{z}/{x}/{y}.png",
        zoom="auto",
        target_px=256,
        tile_fetcher=custom_fetcher,
        use_cache=False,
        out_shape=(48, 64),
        attribution="Synthetic Tiles",
    )
    assert m3.basemap_info["n_tiles"] == len(custom_calls) >= 1
    assert all("tiles.example.test" in u for u in custom_calls)
    assert "Synthetic Tiles" in fig3.to_svg()

    # Verify stdlib PNG fallback decodes synthetic RGBA tiles accurately
    raw_png = _make_synthetic_png_tile(3, 4, 2, size=16)
    decoded = _decode_png_stdlib(raw_png)
    assert decoded.shape == (16, 16, 4)
    assert int(decoded[0, 0, 0]) == 250


# ---------------------------------------------------------------------------
# 5. Four Day-1 Soak & Dogfooding Polish Fixes
# ---------------------------------------------------------------------------


def test_use_style_context_manager_and_backward_compatibility() -> None:
    orig_theme = str(plt.rc["theme"])
    orig_grid = plt.rc["grid"]
    orig_alpha = plt.rc["grid.alpha"]

    try:
        # Context manager restores rc on normal exit
        with plt.use_style(["dark", {"grid": False, "grid.alpha": 0.42}]) as active:
            assert active == "dark"
            assert isinstance(active, str)
            assert plt.rc["theme"] == "dark"
            assert plt.rc["grid"] is False
            assert plt.rc["grid.alpha"] == pytest.approx(0.42)
        assert plt.rc["theme"] == orig_theme
        assert plt.rc["grid"] == orig_grid
        assert plt.rc["grid.alpha"] == orig_alpha

        # Context manager restores rc even when an exception is raised inside block
        with pytest.raises(RuntimeError, match="boom"), plt.use_style("dark"):
            assert plt.rc["theme"] == "dark"
            raise RuntimeError("boom")
        assert plt.rc["theme"] == orig_theme

        # Direct call (no `with`) still applies immediately & returns str equal to theme
        ret = plt.use_style("dark")
        assert ret == "dark"
        assert plt.rc["theme"] == "dark"
    finally:
        plt.rc["theme"] = orig_theme
        plt.rc["grid"] = orig_grid
        plt.rc["grid.alpha"] = orig_alpha


def test_ax_fill_forwards_facecolor_fc_and_zorder() -> None:
    fig, ax = plt.subplots()
    ax.fill([0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 1.5, 1.5], facecolor="#D95840", zorder=7)
    ax.fill(
        [0.5, 1.5, 1.0], [0.2, 0.2, 1.2], fc="#28B7B4", ec="#111111", lw=1.2, zorder=9
    )

    spec = json.loads(fig.to_json())
    p0 = spec["axes"][0]["patches"][0]["Polygon"]
    p1 = spec["axes"][0]["patches"][1]["Polygon"]

    assert p0["zorder"] == 7
    assert p0["facecolor"]["r"] == pytest.approx(0xD9 / 255.0, abs=0.01)
    assert p0["facecolor"]["g"] == pytest.approx(0x58 / 255.0, abs=0.01)
    assert p0["facecolor"]["b"] == pytest.approx(0x40 / 255.0, abs=0.01)

    assert p1["zorder"] == 9
    assert p1["facecolor"]["r"] == pytest.approx(0x28 / 255.0, abs=0.01)
    assert p1["facecolor"]["g"] == pytest.approx(0xB7 / 255.0, abs=0.01)
    assert p1["edgewidth"] == pytest.approx(1.2, abs=1e-4)


def test_pcolormesh_plus_contour_default_discrete_preserves_color_norm() -> None:
    x = np.linspace(0.0, 10.0, 20)
    y = np.linspace(0.0, 10.0, 20)
    X, Y = np.meshgrid(x, y)
    Z = X + Y

    # Case 1: Continuous pcolormesh (discrete=False) + contour(discrete=None)
    fig, ax = plt.subplots()
    ax.pcolormesh(
        X, Y, Z, cmap="viridis", vmin=0.0, vmax=20.0, discrete=False, colorbar="r"
    )
    norm_before = json.loads(fig.to_json())["axes"][0]["config"]["color_norm"]
    ax.contour(X, Y, Z, levels=[8.0, 14.0], colors=["#FFFFFF"], linewidths=0.8)
    norm_after = json.loads(fig.to_json())["axes"][0]["config"]["color_norm"]
    assert norm_before == "Linear"
    assert norm_after == "Linear"

    # Case 2: Log-norm pcolormesh + contour(discrete=None) preserves Log norm
    fig2, ax2 = plt.subplots()
    ax2.pcolormesh(X, Y, Z + 1.0, cmap="viridis", norm="log", discrete=False)
    norm2_before = json.loads(fig2.to_json())["axes"][0]["config"]["color_norm"]
    ax2.contour(X, Y, Z + 1.0, levels=[5.0, 12.0], color="#111111")
    norm2_after = json.loads(fig2.to_json())["axes"][0]["config"]["color_norm"]
    assert norm2_after == norm2_before


def test_symmetry_geometry_chaos_has_no_deprecated_format_kwargs() -> None:
    src = Path("examples/symmetry_geometry_chaos.py").read_text(encoding="utf-8")
    assert "coastlinewidth=" not in src
    assert "suptitle_size=" not in src
    assert "suptitle_color=" not in src
