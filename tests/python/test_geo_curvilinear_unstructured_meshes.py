"""Comprehensive tests for Geo Feature 2: curvilinear 2D grids, unstructured spherical meshes
(HEALPix RING/NESTED, ICON/triangular, MPAS/Voronoi, H3 hexagons), and fast pure-Rust raster warping.
"""

from __future__ import annotations

import io
import json
import math

import numpy as np
import plotato as plt
import pytest
from PIL import Image
from plotato._plotato import (
    h3_hex_ring,
    healpix_ang2pix,
    healpix_boundaries,
    healpix_nest2ring,
    healpix_pix2ang,
    healpix_ring2nest,
)


def _rotated_pole_grid(
    nrows: int = 20, ncols: int = 28
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic CORDEX-style rotated-pole curvilinear grid over Europe & North Atlantic."""
    pole_lon = math.radians(-162.0)
    pole_lat = math.radians(39.25)
    sin_p, cos_p = math.sin(pole_lat), math.cos(pole_lat)

    rlon_1d = np.deg2rad(np.linspace(-28.0, 28.0, ncols + 1))
    rlat_1d = np.deg2rad(np.linspace(-22.0, 22.0, nrows + 1))
    RLON, RLAT = np.meshgrid(rlon_1d, rlat_1d)

    xr = np.cos(RLAT) * np.cos(RLON)
    yr = np.cos(RLAT) * np.sin(RLON)
    zr = np.sin(RLAT)

    xg = sin_p * xr + cos_p * zr
    yg = yr
    zg = -cos_p * xr + sin_p * zr

    lat2d = np.rad2deg(np.arctan2(zg, np.hypot(xg, yg)))
    lon2d = ((np.rad2deg(np.arctan2(yg, xg) + pole_lon) + 180.0) % 360.0) - 180.0

    # Smooth synthetic temperature-like field
    u = np.linspace(0.0, 2.0 * np.pi, ncols)
    v = np.linspace(-1.0, 1.0, nrows)
    UU, VV = np.meshgrid(u, v)
    values = 15.0 + 10.0 * np.cos(VV) * np.sin(UU)
    return lon2d, lat2d, values


def _tripolar_ocean_grid(
    nrows: int = 20, ncols: int = 40
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic tripolar-like ocean grid with Arctic fold and antimeridian wraparound."""
    j = np.linspace(0.0, 1.0, nrows)
    i = np.linspace(0.0, 1.0, ncols)
    II, JJ = np.meshgrid(i, j)
    base_lat = -65.0 + 150.0 * JJ
    lon2d = -180.0 + 360.0 * II + 15.0 * np.sin(np.pi * JJ)
    arctic = np.where(
        base_lat > 60.0,
        8.0 * ((base_lat - 60.0) / 30.0) * np.cos(4.0 * np.pi * II),
        0.0,
    )
    lat2d = np.clip(base_lat + arctic, -89.0, 89.0)
    values = np.cos(np.deg2rad(lat2d)) * np.sin(np.deg2rad(2.0 * lon2d))
    return lon2d, lat2d, values


# ---------------------------------------------------------------------------
# 1. Pure-Rust HEALPix RING & NESTED indexing accuracy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nside", [1, 2, 4, 8, 16])
def test_healpix_ring_nested_bijection_and_roundtrip(nside: int) -> None:
    npix = 12 * nside * nside
    seen_ring = set()
    for p in range(npix):
        r = healpix_nest2ring(nside, p)
        assert healpix_ring2nest(nside, r) == p
        seen_ring.add(r)

        lon_n, lat_n = healpix_pix2ang(nside, p, nest=True)
        lon_r, lat_r = healpix_pix2ang(nside, r, nest=False)
        dlon = abs(((lon_n - lon_r + 180.0) % 360.0) - 180.0)
        assert dlon < 1e-10
        assert abs(lat_n - lat_r) < 1e-10

        assert healpix_ang2pix(nside, lon_r, lat_r, nest=False) == r
        assert healpix_ang2pix(nside, lon_n, lat_n, nest=True) == p

    assert len(seen_ring) == npix

    # Boundaries check
    bnd = healpix_boundaries(nside, 0, nest=False, step=2)
    assert len(bnd) == 8
    for lon, lat in bnd:
        assert -180.0 <= lon <= 180.0
        assert -90.0 <= lat <= 90.0


def test_healpix_ring_and_nested_render_identically_across_projections() -> None:
    nside = 16
    npix = 12 * nside * nside
    ring_vals = np.empty(npix, dtype=np.float64)
    nest_vals = np.empty(npix, dtype=np.float64)
    for p in range(npix):
        lon, lat = healpix_pix2ang(nside, p, nest=False)
        v = math.sin(math.radians(lat)) + 0.5 * math.cos(math.radians(lon))
        ring_vals[p] = v
        nest_vals[healpix_ring2nest(nside, p)] = v

    for proj in ("moll", "eqearth", "robin", "ortho", "healpix"):
        fig_r, ax_r = plt.subplots(proj=proj, figsize=(4.5, 2.6))
        mr = ax_r.healpix(
            ring_vals,
            nest=False,
            cmap="Plasma",
            vmin=-1.5,
            vmax=1.5,
            out_shape=(96, 192),
        )
        ax_r.format(coast=True)

        fig_n, ax_n = plt.subplots(proj=proj, figsize=(4.5, 2.6))
        mn = ax_n.healpix(
            nest_vals,
            ordering="nested",
            cmap="Plasma",
            vmin=-1.5,
            vmax=1.5,
            out_shape=(96, 192),
        )
        ax_n.format(coast=True)

        assert mr.vmin == pytest.approx(mn.vmin)
        assert mr.vmax == pytest.approx(mn.vmax)

        png_r = fig_r.to_png(dpi=96, backend="cpu")
        png_n = fig_n.to_png(dpi=96, backend="cpu")
        img_r = np.asarray(Image.open(io.BytesIO(png_r)).convert("RGBA"))
        img_n = np.asarray(Image.open(io.BytesIO(png_n)).convert("RGBA"))
        assert np.array_equal(img_r, img_n), f"RING vs NESTED mismatch on {proj}"


def test_healpix_vector_diamond_mode_and_validation() -> None:
    nside = 4
    npix = 12 * nside * nside
    vals = np.linspace(-1.0, 1.0, npix)

    fig, ax = plt.subplots(proj="eqearth", figsize=(5.0, 3.0))
    m = ax.healpix(
        vals,
        nest=True,
        rasterize=False,
        boundary_step=2,
        cmap="Viridis",
        edgecolor="white",
        linewidth=0.3,
        colorbar="b",
    )
    assert m.vmin == pytest.approx(-1.0)
    assert m.vmax == pytest.approx(1.0)

    svg = fig.to_svg()
    assert "<polygon " in svg
    assert "NaN" not in svg
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF")

    # Invalid length (not 12 * nside^2 for power-of-2 nside) must raise ValueError
    fig_bad, ax_bad = plt.subplots(proj="moll")
    with pytest.raises(ValueError, match="12 \\* nside\\^2"):
        ax_bad.healpix(np.zeros(100))


# ---------------------------------------------------------------------------
# 2. Curvilinear 2D grids (rotated-pole CORDEX & tripolar ocean grids)
# ---------------------------------------------------------------------------


def test_curvilinear_rotated_pole_pcolormesh_corners_and_centers() -> None:
    lon2d_corners, lat2d_corners, values = _rotated_pole_grid(18, 24)
    # Also derive cell centers (18, 24)
    lon2d_centers = 0.25 * (
        lon2d_corners[:-1, :-1]
        + lon2d_corners[:-1, 1:]
        + lon2d_corners[1:, :-1]
        + lon2d_corners[1:, 1:]
    )
    lat2d_centers = 0.25 * (
        lat2d_corners[:-1, :-1]
        + lat2d_corners[:-1, 1:]
        + lat2d_corners[1:, :-1]
        + lat2d_corners[1:, 1:]
    )

    fig, axs = plt.subplots(ncols=2, proj="lcc", figsize=(8.0, 3.6))
    m0 = axs[0].pcolormesh(
        lon2d_corners,
        lat2d_corners,
        values,
        cmap="RdBu_r",
        edgecolor="#ffffff",
        lw=0.2,
    )
    axs[0].format(coast=True, title="CORDEX Corners")
    axs[0].colorbar(m0, loc="b")

    m1 = axs[1].pcolormesh(lon2d_centers, lat2d_centers, values, cmap="RdBu_r")
    axs[1].format(coast=True, title="CORDEX Centers")

    # Verify spec stored full 2D curvilinear corners ((18+1)*(24+1) = 475) rather than collapsing to 1D!
    doc = json.loads(fig.to_json())
    qm0 = doc["axes"][0]["series"][0]["QuadMesh"]
    qm1 = doc["axes"][1]["series"][0]["QuadMesh"]
    assert len(qm0["x_edges"]) == 19 * 25
    assert len(qm0["y_edges"]) == 19 * 25
    assert len(qm1["x_edges"]) == 19 * 25
    assert len(qm1["y_edges"]) == 19 * 25

    svg = fig.to_svg()
    assert "NaN" not in svg
    assert "<polygon " in svg
    assert fig.to_pdf().startswith(b"%PDF")
    assert fig.to_png(dpi=96, backend="cpu").startswith(b"\x89PNG")


def test_curvilinear_tripolar_grid_culls_dateline_jumps_and_degenerate_cells() -> None:
    lon2d, lat2d, values = _tripolar_ocean_grid(20, 40)
    # Inject a NaN cell to verify masking
    values[5, 10] = np.nan

    fig, ax = plt.subplots(proj="robin", figsize=(6.0, 3.4))
    ax.pcolormesh(lon2d, lat2d, values, cmap="Viridis")
    ax.format(coast=True, borders=True)

    svg = fig.to_svg()
    assert "NaN" not in svg
    assert "<polygon " in svg

    # Verify no rendered quad polygon stretches > 45% of the canvas width (zero dateline streaks!)
    import re

    poly_matches = re.findall(r'<polygon points="([^"]+)"', svg)
    assert len(poly_matches) > 400
    max_width_pt = 6.0 * 72.0 * 0.45
    for pts_str in poly_matches:
        xs = [float(pair.split(",")[0]) for pair in pts_str.split()]
        assert max(xs) - min(xs) < max_width_pt, (
            f"dateline streak detected: span={max(xs) - min(xs):.1f}pt"
        )

    assert fig.to_pdf().startswith(b"%PDF")
    assert fig.to_png(dpi=96, backend="cpu").startswith(b"\x89PNG")

    # Round-trip JSON with NaN cell in curvilinear QuadMesh
    restored = plt.Figure.from_json(fig.to_json())
    assert restored.to_svg().count("<polygon ") == svg.count("<polygon ")


def test_curvilinear_xarray_auxiliary_coords_auto_detected() -> None:
    xr = pytest.importorskip("xarray")
    lon2d, lat2d, values = _rotated_pole_grid(12, 16)
    lon_c = 0.25 * (lon2d[:-1, :-1] + lon2d[:-1, 1:] + lon2d[1:, :-1] + lon2d[1:, 1:])
    lat_c = 0.25 * (lat2d[:-1, :-1] + lat2d[:-1, 1:] + lat2d[1:, :-1] + lat2d[1:, 1:])
    da = xr.DataArray(
        values,
        dims=("rlat", "rlon"),
        coords={
            "lat": (("rlat", "rlon"), lat_c),
            "lon": (("rlat", "rlon"), lon_c),
        },
        name="tas",
    )
    fig, ax = plt.subplots(proj="eqearth", figsize=(5.0, 3.0))
    ax.pcolormesh(da, cmap="Plasma")
    doc = json.loads(fig.to_json())
    qm = doc["axes"][0]["series"][0]["QuadMesh"]
    assert len(qm["x_edges"]) == 13 * 17
    assert "<polygon " in fig.to_svg()


# ---------------------------------------------------------------------------
# 3. Unstructured spherical meshes (ICON/tri, MPAS/Voronoi, H3 hexagons)
# ---------------------------------------------------------------------------


def test_geo_mesh_icon_triangular_per_face_and_per_vertex() -> None:
    # Build icosahedral-like global triangular grid
    lats_1d = np.linspace(-75.0, 75.0, 9)
    lons_1d = np.linspace(-165.0, 165.0, 15)
    LLON, LLAT = np.meshgrid(lons_1d, lats_1d)
    lons = LLON.ravel()
    lats = LLAT.ravel()
    nr, nc = LLON.shape
    tris = []
    for r in range(nr - 1):
        for c in range(nc - 1):
            i00 = r * nc + c
            i10 = r * nc + c + 1
            i01 = (r + 1) * nc + c
            i11 = (r + 1) * nc + c + 1
            tris.append([i00, i10, i11])
            tris.append([i00, i11, i01])
    tri_arr = np.asarray(tris, dtype=np.int64)
    face_vals = np.sin(np.linspace(0.0, 4.0 * np.pi, len(tri_arr)))
    vert_vals = np.cos(np.deg2rad(lats)) * np.sin(np.deg2rad(lons))

    fig, axs = plt.subplots(ncols=2, proj="robin", figsize=(8.5, 3.4))
    m_face = axs[0].geo_mesh(
        (lons, lats),
        face_vals,
        triangles=tri_arr,
        mesh_type="icon",
        cmap="Viridis",
        edgecolor="#111827",
        lw=0.2,
    )
    axs[0].format(coast=True, title="ICON Per-Face")
    axs[0].colorbar(m_face, loc="b")

    m_vert = axs[1].geo_mesh(
        (lons, lats, tri_arr),
        vert_vals,
        mesh_type="tri_mesh",
        cmap="Plasma",
    )
    axs[1].format(coast=True, title="Triangular Per-Vertex")
    assert m_vert.vmax > m_vert.vmin

    svg = fig.to_svg()
    assert "NaN" not in svg
    assert "<polygon " in svg
    assert fig.to_pdf().startswith(b"%PDF")
    assert fig.to_png(dpi=96, backend="cpu").startswith(b"\x89PNG")


def test_geo_mesh_voronoi_mpas_and_h3_hexagons_and_csr() -> None:
    # 1. Mixed Voronoi/MPAS ragged cells (pentagons + hexagons, including dateline straddler!)
    ragged_cells = [
        # Dateline-straddling hexagon centered at lon=179.5, lat=15.0
        h3_hex_ring(179.5, 15.0, 500.0, 0.0),
        # Mid-Atlantic pentagon
        [(-40.0, 20.0), (-30.0, 18.0), (-26.0, 27.0), (-35.0, 34.0), (-44.0, 28.0)],
        # European hexagon
        h3_hex_ring(10.0, 48.0, 450.0, 15.0),
        # Southern ocean hexagon
        h3_hex_ring(-60.0, -45.0, 550.0, 30.0),
    ]
    ragged_vals = np.array([1.0, 2.5, 4.0, 3.0])

    # 2. 3D NaN-padded array (n_cells, 6, 2)
    padded = np.full((len(ragged_cells), 6, 2), np.nan, dtype=np.float64)
    for idx, ring in enumerate(ragged_cells):
        arr = np.asarray(ring, dtype=np.float64)
        padded[idx, : len(arr), :] = arr

    fig, axs = plt.subplots(ncols=2, proj="eqearth", figsize=(8.5, 3.6))
    axs[0].geo_mesh(
        ragged_cells,
        ragged_vals,
        mesh_type="voronoi",
        cmap="Cividis",
        edgecolor="white",
        lw=0.4,
        colorbar="b",
    )
    axs[0].format(coast=True, title="MPAS / Voronoi Ragged")

    axs[1].geo_mesh(
        padded,
        ragged_vals,
        mesh_type="h3_hex",
        cmap="Inferno",
        edgecolor="#0f172a",
        lw=0.35,
    )
    axs[1].format(coast=True, title="H3 / 3D Padded")

    svg = fig.to_svg()
    assert "NaN" not in svg
    assert "<polygon " in svg
    assert fig.to_pdf().startswith(b"%PDF")
    assert fig.to_png(dpi=96, backend="cpu").startswith(b"\x89PNG")

    # 3. Direct flat CSR tuple + JSON round-trip with NaN cell
    lons_csr = np.array([0.0, 15.0, 15.0, 0.0, 20.0, 35.0, 27.5], dtype=np.float64)
    lats_csr = np.array([0.0, 0.0, 15.0, 15.0, 5.0, 5.0, 20.0], dtype=np.float64)
    offsets_csr = [0, 4, 7]
    vals_csr = np.array([10.0, np.nan], dtype=np.float64)
    fig_csr, ax_csr = plt.subplots(proj="ortho", proj_kw={"lon_0": 15.0, "lat_0": 10.0})
    ax_csr.geo_mesh((lons_csr, lats_csr, offsets_csr), vals_csr, cmap="Viridis")
    restored = plt.Figure.from_json(fig_csr.to_json())
    assert "<polygon " in restored.to_svg()


def test_geo_mesh_healpix_dispatch() -> None:
    nside = 4
    vals = np.linspace(0.0, 1.0, 12 * nside * nside)
    fig, ax = plt.subplots(proj="moll")
    m = ax.geo_mesh(vals, mesh_type="healpix", nest=False, out_shape=(64, 128))
    assert m.vmin == pytest.approx(0.0)
    assert m.vmax == pytest.approx(1.0)
    assert "data:image/png;base64," in fig.to_svg()


# ---------------------------------------------------------------------------
# 4. Fast pure-Rust raster warping via ax.geo_imshow across core projections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "proj",
    [
        "eqearth",
        "robin",
        "moll",
        "lcc",
        "laea",
        "npstere",
        "spstere",
        "aea",
        "merc",
        "pcarree",
        "ortho",
    ],
)
def test_geo_imshow_core_scientific_projections(proj: str) -> None:
    lat = np.linspace(-88.0, 88.0, 36)
    lon = np.linspace(-180.0, 180.0, 72)
    LON, LAT = np.meshgrid(lon, lat)
    field = np.cos(np.deg2rad(LAT)) * np.sin(np.deg2rad(2.0 * LON))

    fig, ax = plt.subplots(proj=proj, figsize=(4.0, 2.8))
    m = ax.geo_imshow(
        field,
        extent=(-180.0, 180.0, -88.0, 88.0),
        origin="lower",
        interpolation="bilinear",
        cmap="RdBu_r",
        out_shape=(64, 128),
    )
    ax.format(coast=True)
    assert np.isfinite(m.vmin) and np.isfinite(m.vmax)

    svg = fig.to_svg()
    assert "data:image/png;base64," in svg
    assert "NaN" not in svg
    assert fig.to_pdf().startswith(b"%PDF")
