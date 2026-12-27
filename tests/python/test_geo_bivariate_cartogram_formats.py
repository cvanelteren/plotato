"""Offline tests for bivariate choropleths, Dorling/contiguous cartograms,
regional geo inset zoom callouts, multi-resolution Natural Earth cache,
and pure-Rust TopoJSON / GeoTIFF (uncompressed & deflate) / GeoParquet WKB loaders.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from plotato import _plotato, geo_io


def _make_topojson_grid() -> str:
    """Two adjacent quantized squares sharing a central edge (reversed via ~1 = -2)."""
    topo = {
        "type": "Topology",
        "transform": {"scale": [0.1, 0.1], "translate": [0.0, 40.0]},
        "arcs": [
            [[0, 0], [100, 0]],
            [[100, 0], [0, 100]],
            [[100, 100], [-100, 0], [0, -100]],
            [[100, 0], [100, 0], [0, 100], [-100, 0]],
        ],
        "objects": {
            "regions": {
                "type": "GeometryCollection",
                "geometries": [
                    {
                        "type": "Polygon",
                        "id": "west",
                        "properties": {
                            "name": "West",
                            "x": 20.0,
                            "y": 80.0,
                            "pop": 40.0,
                        },
                        "arcs": [[0, 1, 2]],
                    },
                    {
                        "type": "Polygon",
                        "id": "east",
                        "properties": {
                            "name": "East",
                            "x": 85.0,
                            "y": 30.0,
                            "pop": 160.0,
                        },
                        "arcs": [[3, -2]],
                    },
                ],
            }
        },
    }
    return json.dumps(topo)


def _encode_wkb_polygon(ring: list[tuple[float, float]]) -> bytes:
    parts = [struct.pack("<BIII", 1, 3, 1, len(ring))]
    for x, y in ring:
        parts.append(struct.pack("<dd", float(x), float(y)))
    return b"".join(parts)


def _make_grid_rings(
    nx: int, ny: int, step: float = 8.0
) -> list[list[tuple[float, float]]]:
    rings = []
    for r in range(ny):
        for c in range(nx):
            x0 = -10.0 + c * step
            y0 = 30.0 + r * step
            rings.append(
                [
                    (x0, y0),
                    (x0 + step, y0),
                    (x0 + step, y0 + step),
                    (x0, y0 + step),
                ]
            )
    return rings


# ---------------------------------------------------------------------------
# 1. Bivariate Choropleths (3x3 / 4x4, Palettes, Binning, Diamond/Square Legend)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "palette",
    ["stevens_blue_pink", "joshua_teal_purple", "brown_teal"],
)
@pytest.mark.parametrize("n_bins", [3, 4])
@pytest.mark.parametrize("legend_shape", ["diamond", "square"])
def test_bivariate_country_choropleth_palettes_and_legends(
    palette: str, n_bins: int, legend_shape: str
) -> None:
    fig, ax = plt.subplots(proj="robinson", refwidth=5.0)
    data = {
        "USA": (85.0, 92.0),
        "CAN": (80.0, 88.0),
        "FRA": (72.0, 79.0),
        "DEU": (76.0, 84.0),
        "BRA": (45.0, 52.0),
        "IND": (22.0, 38.0),
        "CHN": (58.0, 66.0),
        "JPN": (88.0, 94.0),
        "AUS": (82.0, 85.0),
        "NGA": (18.0, 29.0),
        "ZAF": (41.0, 48.0),
        "MEX": (49.0, 55.0),
    }
    res = ax.bivariate_choropleth(
        data,
        country=True,
        n_bins=n_bins,
        palette=palette,
        binning="quantile",
        legend=True,
        legend_shape=legend_shape,
        x_label="GDP per capita",
        y_label="Life expectancy",
    )
    assert res["n_bins"] == n_bins
    assert len(res["x_edges"]) == n_bins + 1
    assert len(res["y_edges"]) == n_bins + 1
    assert len(res["palette"]) == n_bins
    assert all(len(row) == n_bins for row in res["palette"])

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    assert "NaN" not in svg
    assert "GDP per capita" in svg
    assert "Life expectancy" in svg

    pdf = fig.to_pdf()
    assert pdf[:4] == b"%PDF"


def test_bivariate_binning_modes_and_custom_palette() -> None:
    rings = _make_grid_rings(3, 3)
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    ys = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]

    # Equal binning + 4-corner custom palette resampled to 3x3
    fig, ax = plt.subplots(proj="platecarree", refwidth=4.4)
    res_eq = ax.bivariate_choropleth(
        rings,
        xs,
        ys,
        n_bins=3,
        palette="custom",
        custom_colors=[["#f0f0f0", "#e63946"], ["#457b9d", "#1d3557"]],
        binning="equal",
        legend_shape="square",
    )
    assert res_eq["bins"][0] == (0, 2)
    assert res_eq["bins"][4] == (1, 1)
    assert res_eq["bins"][8] == (2, 0)
    assert len(res_eq["palette"]) == 3

    # Manual breaks + NaN handling
    xs_nan = list(xs)
    xs_nan[4] = float("nan")
    fig2, ax2 = plt.subplots(proj="platecarree", refwidth=4.4)
    res_man = ax2.bivariate_choropleth(
        rings,
        xs_nan,
        ys,
        n_bins=3,
        binning="manual",
        x_breaks=[3.0, 6.0],
        y_breaks=[3.0, 6.0],
        legend=False,
    )
    assert res_man["bins"][0] == (0, 2)
    assert res_man["bins"][4] is None
    assert res_man["bins"][8] == (2, 0)
    assert "<svg" in fig2.to_svg()


# ---------------------------------------------------------------------------
# 2. Dorling & Contiguous Area Cartograms
# ---------------------------------------------------------------------------


def test_dorling_cartogram_non_overlap_and_area_proportionality() -> None:
    rings = _make_grid_rings(3, 3, step=4.0)
    vals = [100.0, 25.0, 400.0, 16.0, 144.0, 64.0, 225.0, 36.0, 81.0]
    colors = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
    lbls = [f"R{i}" for i in range(9)]

    fig, ax = plt.subplots(refwidth=4.5)
    res = ax.cartogram(
        rings,
        vals,
        kind="dorling",
        color_values=colors,
        labels=lbls,
        padding=0.1,
        show_labels=True,
        colorbar=True,
        label="Metric",
    )
    assert res["kind"] == "dorling"
    assert res["max_overlap"] <= 1e-6
    circles = res["circles"]
    assert len(circles) == 9

    # Independent pairwise non-overlap check
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            d = math.hypot(
                circles[i]["x"] - circles[j]["x"],
                circles[i]["y"] - circles[j]["y"],
            )
            min_d = circles[i]["radius"] + circles[j]["radius"] + 0.1
            assert d >= min_d - 1e-5, f"circles {i} and {j} overlap: d={d} < {min_d}"

    # Verify area proportionality: r_2^2 / r_0^2 == 400 / 100 == 4.0
    area_ratio = (circles[2]["radius"] ** 2) / (circles[0]["radius"] ** 2)
    assert abs(area_ratio - 4.0) < 1e-5

    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg
    assert "R2" in svg


def test_dorling_country_cartogram_on_robinson() -> None:
    fig, ax = plt.subplots(proj="robinson", refwidth=5.2)
    pop = {
        "USA": 335.0,
        "CHN": 1410.0,
        "IND": 1430.0,
        "BRA": 216.0,
        "NGA": 223.0,
        "DEU": 84.0,
        "FRA": 68.0,
        "GBR": 67.0,
        "JPN": 124.0,
        "AUS": 26.0,
    }
    res = ax.cartogram(
        pop,
        country=True,
        kind="dorling",
        cmap="Plasma",
        show_labels=True,
        colorbar=True,
    )
    assert len(res["circles"]) == 10
    assert res["max_overlap"] <= 1e-6
    png = fig.to_png(dpi=96, backend="cpu")
    assert png[:4] == b"\x89PNG"


def test_contiguous_cartogram_reduces_area_error() -> None:
    rings = _make_grid_rings(2, 2, step=10.0)
    vals = [40.0, 10.0, 10.0, 40.0]

    fig, ax = plt.subplots(refwidth=4.2)
    res = ax.cartogram(
        rings,
        vals,
        kind="contiguous",
        cmap="YlOrRd",
        grid_size=40,
        diffusion_passes=3,
        colorbar=True,
    )
    assert res["kind"] == "contiguous"
    assert res["final_area_error"] < res["initial_area_error"] * 0.5
    assert res["deformed_areas"][0] > res["deformed_areas"][1] * 2.0
    assert res["deformed_areas"][3] > res["deformed_areas"][2] * 2.0

    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg


# ---------------------------------------------------------------------------
# 3. Regional Inset Zoom Callouts with Geodesic Leader Lines
# ---------------------------------------------------------------------------


def test_geo_inset_zoom_europe_and_island_callout() -> None:
    fig, ax = plt.subplots(proj="robinson", refwidth=6.0)
    ax.basemap("minimal")
    ax.choropleth(
        {"USA": 72, "FRA": 88, "DEU": 91, "ITA": 79, "ESP": 74, "GBR": 85},
        country=True,
        cmap="Viridis",
        colorbar=False,
    )
    inset_eu = ax.geo_inset_zoom(
        extent=(-12.0, 30.0, 35.0, 62.0),
        bounds=(0.03, 0.04, 0.30, 0.34),
        edgecolor="#d62728",
        title="Europe",
    )
    inset_hi = ax.geo_inset_zoom(
        extent=(-161.0, -154.0, 18.5, 22.5),
        bounds=(0.70, 0.04, 0.26, 0.24),
        edgecolor="#1d4ed8",
        dashed=True,
        title="Hawaii",
    )
    assert inset_eu is not ax
    assert inset_hi is not ax

    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg
    assert "Europe" in svg
    assert "Hawaii" in svg
    assert "#d62728" in svg.lower()
    assert "#1d4ed8" in svg.lower()
    # Geodesic/straight connector lines are rendered as <line ... stroke="#d62728" / "#1d4ed8">
    assert "<line " in svg

    pdf = fig.to_pdf()
    assert pdf[:4] == b"%PDF"
    png = fig.to_png(dpi=96, backend="cpu")
    assert png[:4] == b"\x89PNG"


# ---------------------------------------------------------------------------
# 4. Multi-Resolution Natural Earth Cache (50m/10m + Offline Fallback to 110m)
# ---------------------------------------------------------------------------


def test_natural_earth_cache_offline_fallback_and_seeded_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PLOTATO_OFFLINE", "1")
    cache_dir = tmp_path / "ne_cache"

    # Uncached 50m & 10m cleanly fall back to bundled 110m offline
    fb50 = geo_io.load_natural_earth(
        "countries", "50m", cache_dir=cache_dir, download=True
    )
    assert fb50["requested"] == "50m"
    assert fb50["resolved"] == "110m"
    assert fb50["used_fallback"] is True
    assert fb50["from_cache"] is False
    assert len(fb50["countries"]) >= 170

    fb10 = geo_io.load_natural_earth(
        "coastlines", "10m", cache_dir=cache_dir, download=True
    )
    assert fb10["resolved"] == "110m"
    assert fb10["used_fallback"] is True
    assert len(fb10["lines"]) >= 100

    # Seed a 50m GeoJSON country layer & 10m TopoJSON coastline layer offline
    synthetic_50m = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"ISO_A3": "TST", "ISO_A2": "TS", "NAME": "Testia"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-4, 46], [4, 46], [4, 52], [-4, 52], [-4, 46]]],
                },
            }
        ],
    }
    stored_50 = geo_io.store_natural_earth_cache(
        "50m", "countries", synthetic_50m, cache_dir=cache_dir
    )
    assert stored_50.exists()

    hit50 = geo_io.load_natural_earth("countries", "50m", cache_dir=cache_dir)
    assert hit50["resolved"] == "50m"
    assert hit50["from_cache"] is True
    assert hit50["used_fallback"] is False
    assert len(hit50["countries"]) == 1
    assert hit50["countries"][0][0] == "TST"

    # Seed 10m TopoJSON coastlines and verify ax.coastlines(resolution="10m") uses cache
    synthetic_10m_topo = {
        "type": "Topology",
        "arcs": [[[-10.0, 48.0], [0.0, 50.0], [10.0, 51.0]]],
        "objects": {
            "coast": {
                "type": "GeometryCollection",
                "geometries": [{"type": "LineString", "arcs": [0]}],
            }
        },
    }
    geo_io.store_natural_earth_cache(
        "10m", "coastlines", synthetic_10m_topo, cache_dir=cache_dir
    )
    fig, ax = plt.subplots(proj="platecarree", refwidth=4.0)
    ax.coastlines(resolution="10m", cache_dir=cache_dir)
    ax.bivariate_choropleth(
        {"TST": (10.0, 20.0)},
        country=True,
        resolution="50m",
        cache_dir=cache_dir,
        legend=False,
    )
    assert "<svg" in fig.to_svg()


# ---------------------------------------------------------------------------
# 5. Pure-Rust Format Loaders: TopoJSON, GeoTIFF (Uncompressed & Deflate), GeoParquet WKB
# ---------------------------------------------------------------------------


def test_topojson_native_rust_arc_decoding_and_plotting(tmp_path: Path) -> None:
    topo_str = _make_topojson_grid()
    topo_path = tmp_path / "regions.topojson"
    topo_path.write_text(topo_str, encoding="utf-8")

    names = _plotato.topojson_object_names(topo_str)
    assert names == ["regions"]

    fc = geo_io.load_topojson(topo_path)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 2
    # West polygon exterior ring: (0,40) -> (10,40) -> (10,50) -> (0,50) -> (0,40)
    west_ring = fc["features"][0]["geometry"]["coordinates"][0]
    assert np.allclose(west_ring[0], [0.0, 40.0])
    assert np.allclose(west_ring[1], [10.0, 40.0])
    assert np.allclose(west_ring[2], [10.0, 50.0])

    # East polygon reverses shared arc 1 (~1 = -2) cleanly
    east_ring = fc["features"][1]["geometry"]["coordinates"][0]
    assert np.allclose(east_ring[0], [10.0, 40.0])
    assert np.allclose(east_ring[1], [20.0, 40.0])
    assert np.allclose(east_ring[2], [20.0, 50.0])
    assert np.allclose(east_ring[3], [10.0, 50.0])

    # Unified loader handles .topojson automatically
    fc_vec = geo_io.load_geo_vector(topo_path)
    assert len(fc_vec["features"]) == 2

    # Direct plotting in choropleth, bivariate_choropleth, and cartogram
    fig, ax = plt.subplots(proj="platecarree", refwidth=4.5)
    res = ax.bivariate_choropleth(topo_path, "x", "y", n_bins=3, legend_shape="diamond")
    assert len(res["bins"]) == 2
    assert "<svg" in fig.to_svg()

    fig2, ax2 = plt.subplots(proj="platecarree", refwidth=4.5)
    c_res = ax2.cartogram(topo_path, "pop", kind="dorling")
    assert len(c_res["circles"]) == 2
    assert c_res["max_overlap"] <= 1e-6


@pytest.mark.parametrize("deflate", [False, True])
def test_geotiff_pure_rust_uncompressed_and_deflate_read_and_plot(
    tmp_path: Path, deflate: bool
) -> None:
    ny, nx = 24, 36
    lon = np.linspace(-20.0, 40.0, nx)
    lat = np.linspace(65.0, 30.0, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)
    grid = (np.sin(np.deg2rad(lon2d * 4.0)) * np.cos(np.deg2rad(lat2d * 3.0))).astype(
        np.float32
    )
    grid[0, 0] = -9999.0

    extent = (-20.0, 40.0, 30.0, 65.0)
    raw = _plotato.encode_geotiff_f32_rust(
        grid.astype(np.float64), extent, epsg=4326, nodata=-9999.0, deflate=deflate
    )
    tif_path = tmp_path / f"synthetic_{'deflate' if deflate else 'raw'}.tif"
    tif_path.write_bytes(raw)

    # Direct pure-Rust reader works for both uncompressed and Deflate GeoTIFFs
    arr_r, ext_r, meta_r = geo_io.load_geotiff_rust(tif_path)
    assert meta_r["reader"] == "rust_geotiff"
    assert meta_r["compression"] == (8 if deflate else 1)
    assert meta_r["crs"] == "EPSG:4326"
    assert meta_r["nodata"] == -9999.0
    assert np.allclose(ext_r, extent)
    assert arr_r.shape == (ny, nx)
    assert np.allclose(arr_r, grid, atol=1e-5)

    # Unified load_geotiff(..., prefer_rasterio=False) also handles both cleanly
    arr, ext, meta = geo_io.load_geotiff(tif_path, prefer_rasterio=False)
    if deflate:
        assert meta["reader"] == "rust_geotiff"
    assert meta["crs"] == "EPSG:4326"
    assert meta["nodata"] == -9999.0
    assert np.allclose(ext, extent)
    assert np.allclose(arr, grid, atol=1e-5)

    # End-to-end plot on a projected map
    fig, ax = plt.subplots(proj="robinson", refwidth=4.6)
    m = ax.geo_raster(
        tif_path, prefer_rasterio=False, cmap="Plasma", out_shape=(64, 128)
    )
    ax.colorbar(m, loc="b")
    ax.format(coast=True)
    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg


def test_geoparquet_rust_wkb_ingestion_and_bivariate_plot(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    rings = _make_grid_rings(2, 2, step=6.0)
    wkbs = [_encode_wkb_polygon(r + [r[0]]) for r in rings]
    geo_meta = {
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": {"id": {"authority": "EPSG", "code": 4326}},
            }
        },
    }
    schema = pa.schema(
        [
            ("name", pa.string()),
            ("income", pa.float64()),
            ("edu", pa.float64()),
            ("pop", pa.float64()),
            ("geometry", pa.binary()),
        ],
        metadata={b"geo": json.dumps(geo_meta).encode("utf-8")},
    )
    table = pa.table(
        {
            "name": ["NW", "NE", "SW", "SE"],
            "income": [30.0, 75.0, 50.0, 95.0],
            "edu": [40.0, 85.0, 20.0, 90.0],
            "pop": [50.0, 120.0, 30.0, 200.0],
            "geometry": wkbs,
        },
        schema=schema,
    )
    pq_path = tmp_path / "regions.geoparquet"
    pq.write_table(table, pq_path)

    fc = geo_io.load_geoparquet(pq_path)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 4
    assert fc["features"][0]["geometry"]["type"] == "Polygon"
    assert fc["features"][3]["properties"]["name"] == "SE"

    fig, ax = plt.subplots(proj="platecarree", refwidth=4.4)
    res = ax.bivariate_choropleth(
        pq_path, "income", "edu", n_bins=3, legend_shape="diamond"
    )
    assert len(res["bins"]) == 4
    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg
