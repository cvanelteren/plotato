"""Tests for pure-Rust Wave-7 geographic cartography bindings in Plotato."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from _helpers import _assert_valid_pdf, _assert_valid_png, _assert_valid_svg


def test_top_level_geo_helpers() -> None:
    """``builtin_countries()``, ``available_basemaps()``, and ``haversine_km()`` work cleanly."""
    countries = plt.builtin_countries()
    assert len(countries) >= 170
    iso3_set = {iso3 for iso3, _iso2, _name in countries}
    for code in ("USA", "FRA", "NOR", "BRA", "JPN", "NLD", "AUS"):
        assert code in iso3_set

    basemaps = plt.available_basemaps()
    assert len(basemaps) == 6
    assert set(basemaps) == {
        "physical",
        "dark",
        "minimal",
        "voyager",
        "ocean",
        "blueprint",
    }

    assert plt.haversine_km(0.0, 0.0, 0.0, 0.0) == pytest.approx(0.0, abs=1e-9)
    nyc_to_lon = plt.haversine_km(-74.0060, 40.7128, -0.1276, 51.5072)
    assert 5540.0 < nyc_to_lon < 5600.0
    assert plt.haversine_km(-0.1276, 51.5072, -74.0060, 40.7128) == pytest.approx(
        nyc_to_lon, rel=1e-9
    )


class _BlockCartopyImport:
    """Meta-path finder that blocks and records any attempt to import cartopy."""

    def __init__(self) -> None:
        self.attempted: list[str] = []

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: object = None,
    ) -> None:
        if fullname == "cartopy" or fullname.startswith("cartopy."):
            self.attempted.append(fullname)
            raise ModuleNotFoundError(
                f"Blocked import of {fullname!r} in zero-cartopy test"
            )
        return None


def test_country_choropleth_zero_cartopy_all_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Country choropleth runs purely in Rust across SVG, PDF, and CPU PNG without Cartopy."""
    for mod_name in [
        name for name in sys.modules if name == "cartopy" or name.startswith("cartopy.")
    ]:
        monkeypatch.delitem(sys.modules, mod_name)
    blocker = _BlockCartopyImport()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
    assert "cartopy" not in sys.modules

    data = {
        "USA": 82.0,
        "FRA": 74.0,
        "NOR": 91.0,
        "BRA": 64.0,
        "JPN": 88.0,
        "NLD": 93.0,
        "AUS": 79.0,
    }
    fig, ax = plt.subplots(proj="robin", figsize=(7.5, 4.2))
    ax.format(basemap="minimal", title="Zero-Cartopy Country Choropleth")
    mappable = ax.choropleth(
        data,
        country=True,
        cmap="Viridis",
        colorbar=True,
        label="Index",
    )
    assert isinstance(mappable, plt.Mappable)
    assert mappable.vmin == pytest.approx(64.0)
    assert mappable.vmax == pytest.approx(93.0)

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(backend="cpu"))

    assert not blocker.attempted
    assert not any(
        name == "cartopy" or name.startswith("cartopy.") for name in sys.modules
    )


def test_country_choropleth_sequence_form_and_missing_kw() -> None:
    """Country choropleth also accepts ``(codes, values)`` sequences and ``missing_kw``."""
    fig, ax = plt.subplots(proj="eqearth", figsize=(6.5, 3.8))
    mappable = ax.choropleth(
        ["USA", "CAN", "MEX", "DEU"],
        [10.0, 20.0, 30.0, 40.0],
        country=True,
        cmap="Plasma",
        vmin=0.0,
        vmax=50.0,
        missing_kw={"color": "#d8dee9", "alpha": 0.7},
        colorbar=False,
    )
    assert isinstance(mappable, plt.Mappable)
    assert mappable.vmin == pytest.approx(0.0)
    assert mappable.vmax == pytest.approx(50.0)
    _assert_valid_svg(fig.to_svg())


def test_geojson_string_and_path_choropleth(tmp_path: Path) -> None:
    """GeoJSON string and ``.geojson`` file paths route straight to Rust choropleth."""
    geojson_obj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "West", "val": 12.5},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-20.0, 35.0],
                            [0.0, 35.0],
                            [0.0, 55.0],
                            [-20.0, 55.0],
                            [-20.0, 35.0],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"name": "East", "val": 47.5},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [0.0, 35.0],
                            [25.0, 35.0],
                            [25.0, 55.0],
                            [0.0, 55.0],
                            [0.0, 35.0],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"name": "Missing", "val": None},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [25.0, 35.0],
                            [45.0, 35.0],
                            [45.0, 55.0],
                            [25.0, 55.0],
                            [25.0, 35.0],
                        ]
                    ],
                },
            },
        ],
    }
    geojson_str = json.dumps(geojson_obj)

    fig1, ax1 = plt.subplots(proj="pcarree", figsize=(6.0, 3.6))
    m1 = ax1.choropleth(geojson_str, "val", cmap="Fire", label="Metric")
    assert isinstance(m1, plt.Mappable)
    assert m1.vmin == pytest.approx(12.5)
    assert m1.vmax == pytest.approx(47.5)
    _assert_valid_svg(fig1.to_svg())

    geojson_path = tmp_path / "regions.geojson"
    geojson_path.write_text(geojson_str, encoding="utf-8")
    fig2, ax2 = plt.subplots(proj="pcarree", figsize=(6.0, 3.6))
    m2 = ax2.choropleth(geojson_path, "val", cmap="Viridis", colorbar=False)
    assert m2.vmin == pytest.approx(12.5)
    assert m2.vmax == pytest.approx(47.5)
    _assert_valid_svg(fig2.to_svg())

    # Legacy FeatureCollection dict & raw polygon list paths still work
    fig3, ax3 = plt.subplots(figsize=(5.0, 4.0))
    m3 = ax3.choropleth(geojson_obj, "val", colorbar=False)
    assert isinstance(m3, plt.Mappable)
    _assert_valid_svg(fig3.to_svg())


@pytest.mark.parametrize(
    "proj,proj_kw",
    [
        ("robin", {}),
        ("eqearth", {}),
        ("ortho", {"lon0": -160.0, "lat0": 35.0}),
        ("npstere", {"boundinglat": 30.0}),
    ],
)
def test_cartographic_overlays_across_projections(
    proj: str, proj_kw: dict[str, float]
) -> None:
    """Great circles (incl. antimeridian), Tissot, north arrow, scalebar, and basemap work across projections."""
    fig, ax = plt.subplots(proj=proj, proj_kw=proj_kw, figsize=(6.5, 4.5))
    ax.format(basemap="dark", title=f"Geo overlays ({proj})")

    # Tokyo -> San Francisco across the ±180° antimeridian
    dist_km = ax.great_circle(
        139.69,
        35.69,
        -122.42,
        37.77,
        color="#38bdf8",
        lw=2.0,
        n_arrows=2,
        label="TYO-SFO",
    )
    expected = plt.haversine_km(139.69, 35.69, -122.42, 37.77)
    assert dist_km == pytest.approx(expected, rel=1e-6)
    assert 8200.0 < dist_km < 8400.0

    lon_grid, lat_grid = np.meshgrid(
        np.arange(-150.0, 180.0, 60.0),
        np.arange(-30.0, 75.0, 30.0),
    )
    n_patches = ax.tissot(
        lon_grid,
        lat_grid,
        radius_km=450.0,
        color="#f59e0b",
        edgecolor="#fbbf24",
        alpha=0.32,
    )
    assert n_patches > 0

    ret = ax.north_arrow(x=0.92, y=0.86, size=0.10)
    assert ret is ax

    sb_km = ax.geo_scalebar(x=0.08, y=0.08, units="km", segments=4)
    assert sb_km > 0.0

    _assert_valid_svg(fig.to_svg())


def test_basemap_method_overrides_and_validation() -> None:
    """``ax.basemap(...)`` and ``ax.format(basemap=...)`` apply presets before explicit overrides."""
    fig, ax = plt.subplots(proj="robin", figsize=(6.4, 3.8))
    assert ax.basemap("voyager") is ax

    # Explicit overrides passed alongside basemap in format() must take precedence
    ax.format(basemap="dark", landcolor="#1e40af", borders=True)
    spec = json.loads(fig._handle.to_json())
    geo = spec["axes"][0]["projection"]["Geo"]
    assert geo["show_borders"] is True
    lc = geo["land_color"]
    assert lc["r"] == pytest.approx(30 / 255.0, abs=1e-3)
    assert lc["g"] == pytest.approx(64 / 255.0, abs=1e-3)
    assert lc["b"] == pytest.approx(175 / 255.0, abs=1e-3)

    # Scalebar miles + explicit length
    sb_mi = ax.geo_scalebar(length=1000.0, units="mi", segments=2)
    assert sb_mi == pytest.approx(1000.0)

    with pytest.raises(ValueError):
        ax.basemap("not_a_real_basemap")

    with pytest.raises(ValueError):
        ax.geo_scalebar(units="furlongs")
