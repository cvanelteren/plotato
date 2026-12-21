#!/usr/bin/env python3
"""Generate publication-grade pure-Rust geographic cartography showcase SVGs.

Outputs:
  - website/public/generated/geo_choropleth_routes.svg
      1x2 plate: Zero-Cartopy World Country Choropleth (Robinson) and
      Trans-Oceanic Great-Circle Flight Routes across the antimeridian (EqualEarth, dark).
  - website/public/generated/geo_basemaps_tissot.svg
      2x2 plate: Physical basemap (Robinson), Voyager + EqualEarth Tissot's indicatrix,
      Blueprint + Mercator Tissot's indicatrix, and Ocean + NorthPolarStereo polar routes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
try:
    import plotato as pt
except ImportError:
    if str(REPO_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python"))
    import plotato as pt

SVG_OUT_DIR = REPO_ROOT / "website" / "public" / "generated"


def generate_choropleth_routes_plate() -> Path:
    """Generate Plate 1: Country Choropleth + Trans-Oceanic Great-Circle Routes."""
    fig, axs = pt.subplots(
        1,
        2,
        proj=["robin", "eqearth"],
        figsize=(13.0, 4.9),
        wspace=0.07,
    )

    # ------------------------------------------------------------------
    # (a) Zero-Cartopy World Country Choropleth (Robinson)
    # ------------------------------------------------------------------
    ax_l = axs[0]
    ax_l.format(
        basemap="minimal",
        oceancolor="#ddebf7",
        coast=True,
        coastcolor="#64748b",
        longrid=True,
        latgrid=True,
        title="World Country Choropleth (Zero Cartopy)",
        titlesize=11.0,
    )

    country_scores: dict[str, float] = {
        # North & Central America
        "CAN": 84.0,
        "USA": 71.0,
        "MEX": 52.0,
        "CRI": 91.0,
        # South America
        "BRA": 83.0,
        "COL": 74.0,
        "PER": 61.0,
        "CHL": 78.0,
        "ARG": 58.0,
        "URY": 92.0,
        # Europe
        "NOR": 97.0,
        "SWE": 94.0,
        "FIN": 88.0,
        "ISL": 99.0,
        "DNK": 90.0,
        "NLD": 82.0,
        "GBR": 79.0,
        "FRA": 86.0,
        "DEU": 77.0,
        "ESP": 81.0,
        "PRT": 85.0,
        "ITA": 73.0,
        "CHE": 93.0,
        "AUT": 87.0,
        "POL": 48.0,
        "UKR": 55.0,
        "TUR": 62.0,
        # Africa
        "MAR": 66.0,
        "EGY": 44.0,
        "ETH": 76.0,
        "KEN": 80.0,
        "NGA": 34.0,
        "ZAF": 39.0,
        "NAM": 68.0,
        "DZA": 28.0,
        # Asia & Middle East
        "SAU": 24.0,
        "IND": 56.0,
        "CHN": 69.0,
        "JPN": 72.0,
        "KOR": 64.0,
        "VNM": 60.0,
        "THA": 51.0,
        "IDN": 42.0,
        "KAZ": 36.0,
        "RUS": 45.0,
        # Oceania
        "AUS": 75.0,
        "NZL": 91.0,
    }

    ax_l.choropleth(
        country_scores,
        country=True,
        cmap="Viridis",
        vmin=20.0,
        vmax=100.0,
        edgecolor="#ffffff",
        edgewidth=0.45,
        alpha=0.95,
        missing_kw={"color": "#e5e3dc", "alpha": 0.95},
        colorbar="b",
        colorbar_kw={"label": "Clean Energy Readiness Index (0–100)", "length": 0.78},
    )
    ax_l.geo_scalebar(
        x=0.14,
        y=0.09,
        length=8000.0,
        units="km",
        segments=4,
        color="#1e293b",
        bg_color="#f8fafc",
    )
    ax_l.north_arrow(
        x=0.93,
        y=0.84,
        size=0.11,
        color="#1e293b",
        accent_color="#cbd5e1",
    )

    # ------------------------------------------------------------------
    # (b) Trans-Oceanic Great-Circle Routes (EqualEarth, dark basemap)
    # ------------------------------------------------------------------
    ax_r = axs[1]
    ax_r.format(
        basemap="dark",
        title="Trans-Oceanic Great-Circle Routes (±180° Split)",
        titlesize=11.0,
    )

    cities: dict[str, tuple[float, float]] = {
        "Amsterdam": (4.90, 52.37),
        "New York": (-74.01, 40.71),
        "San Francisco": (-122.42, 37.77),
        "Tokyo": (139.69, 35.69),
        "Singapore": (103.82, 1.35),
        "Sydney": (151.21, -33.87),
        "São Paulo": (-46.63, -23.55),
        "Cape Town": (18.42, -33.92),
    }

    routes: list[tuple[str, str, str, str | None]] = [
        ("Tokyo", "San Francisco", "#38bdf8", "Trans-Pacific (±180° split)"),
        ("San Francisco", "Sydney", "#38bdf8", None),
        ("Amsterdam", "New York", "#fbbf24", "Trans-Atlantic / Eurasia"),
        ("Amsterdam", "Tokyo", "#fbbf24", None),
        ("New York", "São Paulo", "#fb7185", "South Atlantic"),
        ("Amsterdam", "Cape Town", "#fb7185", None),
        ("Tokyo", "Singapore", "#34d399", "Asia–Pacific"),
        ("Singapore", "Sydney", "#34d399", None),
    ]

    for src, dst, col, lbl in routes:
        lon0, lat0 = cities[src]
        lon1, lat1 = cities[dst]
        ax_r.great_circle(
            lon0,
            lat0,
            lon1,
            lat1,
            color=col,
            lw=1.85,
            alpha=0.94,
            n_points=128,
            n_arrows=1,
            arrow_size=7.0,
            endpoint_markers=True,
            marker_size=26.0,
            label=lbl,
        )

    label_offsets: dict[str, tuple[float, float, str]] = {
        "Amsterdam": (-4.0, 10.5, "right"),
        "New York": (-6.0, 9.5, "right"),
        "San Francisco": (-5.0, -10.5, "right"),
        "Tokyo": (6.0, -9.5, "left"),
        "Singapore": (-6.5, -9.5, "right"),
        "Sydney": (-8.0, -7.5, "right"),
        "São Paulo": (7.5, -5.5, "left"),
        "Cape Town": (7.5, -7.0, "left"),
    }
    for name, (lon, lat) in cities.items():
        dlon, dlat, ha = label_offsets[name]
        ax_r.text(
            lon + dlon,
            lat + dlat,
            name,
            fontsize=7.7,
            color="#f1f5f9",
            fontweight="bold",
            ha=ha,
            va="center",
        )

    ax_r.geo_scalebar(
        x=0.11,
        y=0.12,
        length=8000.0,
        units="km",
        segments=4,
        color="#e2e8f0",
        bg_color="#1e293b",
    )
    ax_r.north_arrow(
        x=0.95,
        y=0.87,
        size=0.10,
        color="#1e293b",
        accent_color="#cbd5e1",
    )
    ax_r.legend(loc="b", ncol=2, frameon=False, fontsize=8.0)

    fig.format(
        abc="a)",
        abcloc="l",
        suptitle="Pure-Rust Cartography: Native Country Choropleths & Geodesic Routes",
        suptitlesize=13.0,
    )

    out_path = SVG_OUT_DIR / "geo_choropleth_routes.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.save(str(out_path))
    return out_path


def generate_basemaps_tissot_plate() -> Path:
    """Generate Plate 2: Basemap Presets, Tissot Distortion, and Trans-Polar Routes."""
    fig, axs = pt.subplots(
        2,
        2,
        proj=["robin", "eqearth", "merc", "npstere"],
        proj_kw=[{}, {}, {}, {"boundinglat": 48.0}],
        figsize=(12.4, 7.8),
        wspace=0.14,
        hspace=0.26,
    )

    # ------------------------------------------------------------------
    # (a) Physical basemap on Robinson with Natural Earth 110m features
    # ------------------------------------------------------------------
    ax_a = axs[0, 0]
    ax_a.format(
        basemap="physical",
        borders=True,
        rivers=True,
        lakes=True,
        title="Physical Basemap · Robinson (NE 110m)",
        titlesize=10.5,
    )
    ax_a.geo_scalebar(
        x=0.12,
        y=0.09,
        length=10000.0,
        units="km",
        segments=4,
        color="#1e293b",
        bg_color="#f8fafc",
    )
    ax_a.north_arrow(
        x=0.93,
        y=0.84,
        size=0.11,
        color="#1e293b",
        accent_color="#cbd5e1",
    )

    # ------------------------------------------------------------------
    # (b) Voyager basemap + EqualEarth Tissot's indicatrix (equal-area)
    # ------------------------------------------------------------------
    ax_b = axs[0, 1]
    ax_b.format(
        basemap="voyager",
        title="Voyager · EqualEarth + Tissot (r = 450 km)",
        titlesize=10.5,
    )
    lon_eq, lat_eq = np.meshgrid(
        np.arange(-150.0, 180.0, 60.0),
        np.arange(-60.0, 90.0, 30.0),
    )
    ax_b.tissot(
        lon_eq,
        lat_eq,
        radius_km=450.0,
        color="#e05a47",
        edgecolor="#9f2b1c",
        edgewidth=0.85,
        alpha=0.38,
    )

    # ------------------------------------------------------------------
    # (c) Blueprint basemap + Mercator Tissot's indicatrix (conformal inflation)
    # ------------------------------------------------------------------
    ax_c = axs[1, 0]
    ax_c.format(
        basemap="blueprint",
        latlim=(-65.0, 74.0),
        title="Blueprint · Mercator + Tissot (Conformal Inflation)",
        titlesize=10.5,
    )
    lon_m, lat_m = np.meshgrid(
        np.arange(-150.0, 180.0, 60.0),
        np.array([-50.0, -25.0, 0.0, 25.0, 50.0, 63.0]),
    )
    ax_c.tissot(
        lon_m,
        lat_m,
        radius_km=450.0,
        color="#38bdf8",
        edgecolor="#f0f9ff",
        edgewidth=0.95,
        alpha=0.36,
    )

    # ------------------------------------------------------------------
    # (d) Ocean basemap + NorthPolarStereo trans-polar great-circle routes
    # ------------------------------------------------------------------
    ax_d = axs[1, 1]
    ax_d.format(
        basemap="ocean",
        round=True,
        title="Ocean · Polar Routes",
        titlesize=10.5,
    )

    polar_routes: list[tuple[tuple[float, float], tuple[float, float], str, str]] = [
        ((-0.13, 51.51), (139.69, 35.69), "#d97706", "London → Tokyo"),
        ((-74.01, 40.71), (116.41, 39.90), "#e11d48", "New York → Beijing"),
        ((4.90, 52.37), (-122.42, 37.77), "#0284c7", "Amsterdam → San Francisco"),
    ]
    for (lon0, lat0), (lon1, lat1), col, lbl in polar_routes:
        ax_d.great_circle(
            lon0,
            lat0,
            lon1,
            lat1,
            color=col,
            lw=2.1,
            alpha=0.95,
            n_points=128,
            n_arrows=1,
            arrow_size=6.8,
            endpoint_markers=True,
            marker_size=28.0,
            label=lbl,
        )

    # Crisp dark-ink labels inside the polar cap with clear separation
    ax_d.text(
        -5.5,
        55.0,
        "London",
        fontsize=7.8,
        color="#0f172a",
        fontweight="bold",
        ha="right",
        va="center",
    )
    ax_d.text(
        11.0,
        54.5,
        "Amsterdam",
        fontsize=7.8,
        color="#0f172a",
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax_d.legend(loc="b", ncol=2, frameon=False, fontsize=8.0)

    fig.format(
        abc="a)",
        abcloc="l",
        suptitle="Curated Basemap Presets, Tissot's Indicatrix & Polar Geodesics",
        suptitlesize=13.0,
    )

    out_path = SVG_OUT_DIR / "geo_basemaps_tissot.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.save(str(out_path))
    return out_path


def generate_hawkeye_europe_plate() -> Path:
    """Generate Plate 3: Regional Europe Map with Orthographic Hawkeye Locator Globe."""
    fig, ax = pt.subplots(
        1,
        1,
        proj="merc",
        figsize=(7.4, 6.0),
    )
    ax.format(
        basemap="physical",
        lonlim=(-12.0, 30.0),
        latlim=(35.0, 64.0),
        borders=True,
        rivers=True,
        lakes=True,
        lonlabels="b",
        latlabels="l",
        title="European Rail & Clean Grid Corridor with Hawkeye Locator Globe",
        titlesize=11.5,
    )

    eu_scores = {
        "NOR": 96.0,
        "SWE": 94.0,
        "DNK": 92.0,
        "FIN": 89.0,
        "NLD": 86.0,
        "DEU": 82.0,
        "AUT": 87.0,
        "CHE": 91.0,
        "FRA": 84.0,
        "ESP": 79.0,
        "PRT": 85.0,
        "GBR": 81.0,
        "IRL": 78.0,
        "BEL": 76.0,
        "ITA": 72.0,
        "POL": 54.0,
        "CZE": 62.0,
        "HUN": 58.0,
        "ROU": 61.0,
        "GRC": 68.0,
        "HRV": 70.0,
        "SVK": 66.0,
        "SVN": 74.0,
        "EST": 73.0,
        "LVA": 75.0,
        "LTU": 71.0,
        "BGR": 57.0,
    }
    ax.choropleth(
        eu_scores,
        country=True,
        cmap="Viridis",
        vmin=45.0,
        vmax=100.0,
        edgecolor="#ffffff",
        edgewidth=0.55,
        alpha=0.88,
        missing_kw={"color": "#e5e1d8", "alpha": 0.92},
        colorbar="r",
        colorbar_kw={"label": "Renewable Share (%)"},
    )

    corridors = [
        ((-0.13, 51.51), (4.90, 52.37)),
        ((4.90, 52.37), (13.40, 52.52)),
        ((4.90, 52.37), (2.35, 48.86)),
        ((2.35, 48.86), (-3.70, 40.42)),
        ((2.35, 48.86), (8.54, 47.37)),
        ((8.54, 47.37), (12.50, 41.90)),
        ((13.40, 52.52), (18.07, 59.33)),
    ]
    for (lon0, lat0), (lon1, lat1) in corridors:
        ax.great_circle(
            lon0,
            lat0,
            lon1,
            lat1,
            color="#e11d48",
            lw=1.7,
            alpha=0.92,
            n_points=48,
            n_arrows=0,
            endpoint_markers=True,
            marker_size=22.0,
        )

    for cname, (cx, cy), (dx, dy), ha in [
        ("London", (-0.13, 51.51), (-0.9, 0.7), "right"),
        ("Amsterdam", (4.90, 52.37), (0.0, 1.3), "center"),
        ("Paris", (2.35, 48.86), (-0.8, -0.9), "right"),
        ("Madrid", (-3.70, 40.42), (-0.5, 1.25), "right"),
        ("Berlin", (13.40, 52.52), (0.9, 0.5), "left"),
        ("Zurich", (8.54, 47.37), (0.9, 0.2), "left"),
        ("Rome", (12.50, 41.90), (0.9, -0.6), "left"),
        ("Stockholm", (18.07, 59.33), (1.0, 0.2), "left"),
    ]:
        ax.text(
            cx + dx,
            cy + dy,
            cname,
            fontsize=7.6,
            color="#0f172a",
            fontweight="bold",
            ha=ha,
            va="center",
        )

    # Hawkeye Orthographic locator globe highlighting the European map extent
    ax.hawkeye(
        (-12.0, 30.0, 35.0, 64.0),
        proj="ortho",
        bounds=[0.02, 0.58, 0.27, 0.39],
        box_color="#e11d48",
        box_lw=2.0,
    )

    ax.geo_scalebar(
        x=0.05,
        y=0.06,
        length=1000.0,
        units="km",
        segments=4,
        color="#1e293b",
        bg_color="#f8fafc",
    )
    ax.north_arrow(
        x=0.94,
        y=0.87,
        size=0.11,
        color="#1e293b",
        accent_color="#cbd5e1",
    )

    out_path = SVG_OUT_DIR / "geo_hawkeye_europe.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.save(str(out_path))
    return out_path


def main() -> None:
    p1 = generate_choropleth_routes_plate()
    p2 = generate_basemaps_tissot_plate()
    p3 = generate_hawkeye_europe_plate()
    print(f"Wrote {p1} ({p1.stat().st_size:,} bytes)")
    print(f"Wrote {p2} ({p2.stat().st_size:,} bytes)")
    print(f"Wrote {p3} ({p3.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
