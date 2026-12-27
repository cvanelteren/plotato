"""Tests for WMO wind barbs, projection-aware geodesic vector transforms/quiver,
and pole-safe spherical RK4 streamlines."""

from __future__ import annotations

import re

import numpy as np
import plotato as plt


def test_transform_vectors_polar_lcc_robinson_mercator_and_ortho() -> None:
    """Verify pure-Rust Jacobian vector rotation preserves angles, magnitude, and pole safety."""
    # 1. North Polar Stereo (including exact North Pole lat=90.0)
    lon = np.array([0.0, 90.0, 180.0, -90.0, 90.0])
    lat = np.array([60.0, 60.0, 70.0, 75.0, 90.0])
    u = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    v = np.zeros_like(u)

    ut, vt = plt.transform_vectors("npstere", lon, lat, u, v, center_lon=0.0)
    assert ut.shape == lon.shape and vt.shape == lon.shape
    np.testing.assert_allclose(np.hypot(ut, vt), 10.0, atol=1e-7)
    # lon=0 -> +X; lon=90 -> +Y; lon=180 -> -X; lon=-90 -> -Y; exact pole at lon=90 -> +Y
    np.testing.assert_allclose(ut, [10.0, 0.0, -10.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(vt, [0.0, 10.0, 0.0, -10.0, 10.0], atol=1e-3)

    # 2. Lambert Conformal Conic: verify exact meridian convergence tilt
    fig, ax = plt.subplots(proj="lcc", proj_kw={"lon_0": -95.0, "lat_0": 39.0})
    lon2d, lat2d = np.meshgrid(np.array([-110.0, -95.0, -80.0]), np.array([35.0, 45.0]))
    u2d = np.zeros_like(lon2d)
    v2d = np.full_like(lat2d, 20.0)
    ut2, vt2 = ax.transform_vectors(lon2d, lat2d, u2d, v2d)
    assert ut2.shape == (2, 3) and vt2.shape == (2, 3)
    np.testing.assert_allclose(np.hypot(ut2, vt2), 20.0, atol=1e-7)
    # Central meridian (-95E): pure north stays vertical
    np.testing.assert_allclose(ut2[:, 1], 0.0, atol=1e-3)
    # West tilts right (+X), East tilts left (-X)
    assert np.all(ut2[:, 0] > 1.0)
    assert np.all(ut2[:, 2] < -1.0)

    # 3. Robinson: parallel stays horizontal, meridian tilts inward at high latitudes
    ut_e, vt_e = plt.transform_vectors(
        "robin", [90.0, 180.0], [60.0, 30.0], [15.0, 10.0], [0.0, 0.0]
    )
    np.testing.assert_allclose(ut_e, [15.0, 10.0], atol=1e-3)
    np.testing.assert_allclose(vt_e, [0.0, 0.0], atol=1e-3)
    ut_n, vt_n = plt.transform_vectors("robin", [90.0], [60.0], [0.0], [15.0])
    assert ut_n[0] < -1.0 and vt_n[0] > 10.0
    np.testing.assert_allclose(np.hypot(ut_n, vt_n), 15.0, atol=1e-7)

    # 4. Mercator: conformal 45 deg preserved at 60N
    ut_m, vt_m = plt.transform_vectors("merc", [30.0], [60.0], [10.0], [10.0])
    np.testing.assert_allclose(ut_m, [10.0], atol=1e-3)
    np.testing.assert_allclose(vt_m, [10.0], atol=1e-3)

    # 5. Orthographic: far hemisphere masked to NaN
    ut_o, vt_o = plt.transform_vectors(
        "ortho",
        [0.0, 180.0],
        [0.0, 0.0],
        [10.0, 10.0],
        [0.0, 0.0],
        center_lon=0.0,
        center_lat=0.0,
    )
    assert np.isfinite(ut_o[0]) and np.isfinite(vt_o[0])
    assert np.isnan(ut_o[1]) and np.isnan(vt_o[1])


def test_geo_wind_barbs_wmo_sh_flip_increments_and_colormapping() -> None:
    """Verify WMO barb decomposition, automatic SH flip, custom increments, and speed/C colormapping."""
    # Auto Southern Hemisphere flip check on PlateCarree:
    # Two westerly 10-kt stations at +30N (NH) and -30S (SH).
    fig_flip, ax_flip = plt.subplots(proj="pcarree")
    ax_flip.barbs(
        [0.0, 0.0],
        [30.0, -30.0],
        [10.0, 10.0],
        [0.0, 0.0],
        color="#111111",
        length=16.0,
    )
    svg_flip = fig_flip.to_svg()
    # Extract line segments colored #111111 (2 shafts + 2 full barbs = 4 lines).
    lines = re.findall(
        r'<line x1="([0-9.\-]+)" y1="([0-9.\-]+)" x2="([0-9.\-]+)" y2="([0-9.\-]+)" stroke="#111111"',
        svg_flip,
    )
    assert len(lines) == 4, f"expected 2 shafts + 2 full barbs, got {len(lines)}"
    coords = [tuple(float(v) for v in m) for m in lines]
    # Shafts are horizontal (y1 == y2); barbs have dy != 0.
    barbs = [seg for seg in coords if abs(seg[3] - seg[1]) > 1.0]
    assert len(barbs) == 2
    # Smaller y on screen is North (+30N); larger y is South (-30S).
    barbs.sort(key=lambda s: s[1])
    nh_barb, sh_barb = barbs[0], barbs[1]
    # NH barb points UP (y2 < y1); SH barb auto-flips DOWN (y2 > y1)!
    assert nh_barb[3] < nh_barb[1], f"NH barb should point upward: {nh_barb}"
    assert sh_barb[3] > sh_barb[1], f"SH barb should flip downward: {sh_barb}"

    # Full WMO + custom metric increments + speed/C colormapping + colorbar across SVG/PDF/PNG
    fig, axs = plt.subplots(ncols=2, proj=("robin", "npstere"), refwidth=4.0)
    m0 = axs[0].barbs(
        [-120.0, -60.0, 0.0, 60.0, 120.0],
        [40.0, 20.0, -20.0, -40.0, 50.0],
        [0.0, 5.0, 10.0, 50.0, 65.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        cmap="Plasma",
        colorbar="b",
    )
    assert hasattr(m0, "colormap")
    axs[0].format(coast=True, title="WMO Barbs (Speed Cmap)")

    # Custom metric increments (half=2.5, full=5.0, flag=25.0) + explicit scalar C + explicit flip_barb array
    m1 = axs[1].barbs(
        [0.0, 90.0, 180.0, -90.0],
        [60.0, 60.0, 60.0, 60.0],
        [2.5, 5.0, 25.0, 32.5],
        [0.0, 0.0, 0.0, 0.0],
        [10.0, 20.0, 30.0, 40.0],
        barb_increments={"half": 2.5, "full": 5.0, "flag": 25.0},
        flip_barb=[False, True, False, True],
        cmap="Viridis",
    )
    assert hasattr(m1, "colormap")
    axs[1].format(coast=True, title="Metric Barbs (Polar)")

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    assert "<circle " in svg  # calm station
    assert "<polygon " in svg  # 50+ kt / 25+ m/s pennants
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF")
    png = fig.to_png(dpi=96.0)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_geo_quiver_and_pole_safe_spherical_streamlines() -> None:
    """Verify automatic Geo quiver rotation and pole-safe spherical RK4 streamlines."""
    lons = np.linspace(0.0, 350.0, 36)
    lats = np.linspace(-90.0, 90.0, 19)
    LON, LAT = np.meshgrid(lons, lats)
    lon_r = np.deg2rad(LON)
    lat_r = np.deg2rad(LAT)
    # Cross-polar jet + wavy zonal flow
    U = 12.0 * np.cos(2.0 * lat_r) + 6.0 + 5.0 * np.sin(lon_r)
    V = 5.0 * np.sin(lat_r) * np.cos(lon_r) + 3.0 * np.cos(2.0 * lon_r)
    speed = np.hypot(U, V)

    fig, axs = plt.subplots(
        ncols=3,
        proj=("robin", "npstere", "lcc"),
        refwidth=3.6,
    )

    # 0: Global Robinson spherical streamlines with vary_linewidth + speed cmap
    m0 = axs[0].geo_streamplot(
        lons,
        lats,
        U,
        V,
        density=0.8,
        cmap="Plasma",
        vary_linewidth=True,
        colorbar="b",
    )
    assert hasattr(m0, "colormap")
    axs[0].format(coast=True, title="Global Spherical Streamlines")

    # 1: North Polar Stereo cross-polar streamlines with 2D linewidth array
    lw_2d = 0.5 + 1.8 * (speed / np.max(speed))
    axs[1].streamplot(
        lons,
        lats,
        U,
        V,
        density=0.9,
        linewidth=lw_2d,
        color="#1d4ed8",
    )
    axs[1].format(coast=True, boundinglat=25.0, title="Cross-Polar RK4 Streamlines")

    # 2: Lambert Conformal geodesic quiver
    q_lon, q_lat = np.meshgrid(
        np.linspace(-125.0, -65.0, 7), np.linspace(25.0, 55.0, 5)
    )
    q_u = 10.0 * np.ones_like(q_lon)
    q_v = 5.0 * np.sin(np.deg2rad(q_lon))
    axs[2].quiver(q_lon, q_lat, q_u, q_v, color="#0f766e")
    axs[2].format(coast=True, borders=True, title="LCC Geodesic Quiver")

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    assert "<polygon " in svg  # arrowheads
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF")
    png = fig.to_png(dpi=96.0)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
