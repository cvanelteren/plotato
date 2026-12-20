"""Wave B tests: Geo innerborders, 42-projection parameter wiring, and WCS 2D reprojection + slices."""

from __future__ import annotations

import json
import numpy as np
import pytest

import plotato as mp


def _axes_proj_dict(fig: mp.Figure, axes_id: int = 0) -> dict:
    doc = json.loads(fig._handle.to_json())
    for ax in doc["axes"]:
        if int(ax["id"]) == axes_id:
            return ax["projection"]
    raise AssertionError(f"axes {axes_id} not found")


# ---------------------------------------------------------------------------
# 1. Geo world_innerborders() end-to-end across Core, SVG, PDF, WGPU, Typst, Python
# ---------------------------------------------------------------------------


def test_innerborders_format_bool_and_string_color_across_backends():
    # Plain map without innerborders
    fig_plain, ax_plain = mp.subplots(proj="lcc", figsize=(5, 3.5))
    ax_plain.format(coast=True, borders=True, lonlim=(-130, -60), latlim=(20, 55))
    svg_plain = fig_plain.to_svg()
    pdf_plain = fig_plain.to_pdf()
    png_plain = fig_plain.to_png()

    # Map with innerborders=True (default #808080, 0.45pt)
    fig_ib, ax_ib = mp.subplots(proj="lcc", figsize=(5, 3.5))
    ax_ib.format(
        coast=True,
        borders=True,
        innerborders=True,
        lonlim=(-130, -60),
        latlim=(20, 55),
    )
    proj_geo = _axes_proj_dict(fig_ib)["Geo"]
    assert proj_geo["show_innerborders"] is True
    assert proj_geo["innerborders_color"] is None

    svg_ib = fig_ib.to_svg()
    pdf_ib = fig_ib.to_pdf()
    png_ib = fig_ib.to_png()
    typ_ib = fig_ib.to_typst()

    assert len(svg_ib) > len(svg_plain), "SVG should emit innerborders geometry"
    assert "#808080" in svg_ib
    assert len(pdf_ib) > len(pdf_plain), "PDF should emit innerborders geometry"
    assert pdf_ib.startswith(b"%PDF-")
    assert png_ib.startswith(b"\x89PNG")
    assert png_ib != png_plain, "WGPU PNG should reflect innerborders"
    assert len(typ_ib) > 0

    # String shorthand innerborders="gray" and explicit innerborderscolor="#cc4400"
    fig_str, ax_str = mp.subplots(proj="robinson")
    ax_str.format(coast=True, innerborders="gray")
    proj_str = _axes_proj_dict(fig_str)["Geo"]
    assert proj_str["show_innerborders"] is True
    assert proj_str["innerborders_color"] is not None

    fig_col, ax_col = mp.subplots(proj="platecarree")
    ax_col.format(coast=True, innerborders=True, innerborderscolor="#cc4400")
    svg_col = fig_col.to_svg()
    assert "#cc4400" in svg_col

    # Creation-time via Proj(...)
    fig_proj, _ = mp.subplots(
        proj=mp.Proj("lcc", innerborders=True, innerborderscolor="#336699")
    )
    proj_p = _axes_proj_dict(fig_proj)["Geo"]
    assert proj_p["show_innerborders"] is True
    assert "#336699" in fig_proj.to_svg()


# ---------------------------------------------------------------------------
# 2. All 43 projections + kwargs for the 12 new GeoProjection variants
# ---------------------------------------------------------------------------


def test_available_geo_projections_lists_all_43_and_all_42_render_svg():
    names = mp.available_geo_projections()
    assert len(names) == 43
    assert "globe" in names
    two_d = [n for n in names if n != "globe"]
    assert len(two_d) == 42

    for name in two_d:
        fig, ax = mp.subplots(proj=name, figsize=(3.2, 2.2))
        ax.format(coast=True)
        svg = fig.to_svg()
        assert "<svg" in svg, f"projection {name!r} failed to render SVG"


def test_new_12_projection_kwargs_via_proj():
    # RotatedPole
    fig_rp, _ = mp.subplots(
        proj=mp.Proj("rotpole", pole_lon=15.0, pole_lat=42.0, central_rotated_lon=5.0)
    )
    rp = _axes_proj_dict(fig_rp)["Geo"]["projection"]["RotatedPole"]
    assert rp["pole_lon"] == pytest.approx(15.0)
    assert rp["pole_lat"] == pytest.approx(42.0)
    assert rp["central_rotated_lon"] == pytest.approx(5.0)
    assert "<svg" in fig_rp.to_svg()

    # UTM
    fig_utm, _ = mp.subplots(proj=mp.Proj("utm", zone=33, southern=True))
    utm = _axes_proj_dict(fig_utm)["Geo"]["projection"]["UTM"]
    assert utm["zone"] == 33
    assert utm["southern"] is True
    assert "<svg" in fig_utm.to_svg()

    # NearsidePerspective
    fig_ns, _ = mp.subplots(
        proj=mp.Proj(
            "nsper", center_lon=-75.0, center_lat=40.0, satellite_height=2_500_000.0
        )
    )
    ns = _axes_proj_dict(fig_ns)["Geo"]["projection"]["NearsidePerspective"]
    assert ns["center_lon"] == pytest.approx(-75.0)
    assert ns["center_lat"] == pytest.approx(40.0)
    assert ns["satellite_height"] == pytest.approx(2_500_000.0)
    assert "<svg" in fig_ns.to_svg()

    # CylindricalEqualArea + Behrmann + Gall-Peters
    fig_cea, _ = mp.subplots(proj=mp.Proj("cea", center_lon=10.0, std_parallel=25.0))
    cea = _axes_proj_dict(fig_cea)["Geo"]["projection"]["CylindricalEqualArea"]
    assert cea["center_lon"] == pytest.approx(10.0)
    assert cea["std_parallel"] == pytest.approx(25.0)

    fig_beh, _ = mp.subplots(proj=mp.Proj("behrmann"))
    beh = _axes_proj_dict(fig_beh)["Geo"]["projection"]["CylindricalEqualArea"]
    assert beh["std_parallel"] == pytest.approx(30.0)

    fig_pet, _ = mp.subplots(proj=mp.Proj("peters"))
    pet = _axes_proj_dict(fig_pet)["Geo"]["projection"]["CylindricalEqualArea"]
    assert pet["std_parallel"] == pytest.approx(45.0)

    # Remaining new aliases
    for alias in (
        "igh",
        "eck1",
        "eck2",
        "eck3",
        "eck5",
        "eck6",
        "cass",
        "poly",
        "gall",
    ):
        fig_a, ax_a = mp.subplots(proj=mp.Proj(alias))
        ax_a.format(coast=True)
        assert "<svg" in fig_a.to_svg()


# ---------------------------------------------------------------------------
# 3. WCS 2D image/contour frame reprojection, slices=, and WcsCoordsProxy.set_ticks
# ---------------------------------------------------------------------------


def _make_wcs_proj(nx: int = 40, ny: int = 32) -> mp.Proj:
    return mp.Proj(
        "wcs",
        projection="TAN",
        crpix=(nx / 2.0, ny / 2.0),
        crval=(266.405, -28.936),
        cdelt=(-0.05, 0.05),
        frame="ICRS",
    )


def test_wcs_slices_on_3d_and_4d_cubes():
    wcs_proj = _make_wcs_proj(nx=24, ny=18)
    fig, ax = mp.subplots(proj=wcs_proj)

    # 3D cube in NumPy C-order (nz=5, ny=18, nx=24)
    cube3 = np.arange(5 * 18 * 24, dtype=np.float64).reshape(5, 18, 24)
    m1 = ax.imshow(cube3, slices=("x", "y", 2), cmap="Viridis")
    assert m1.vmin == pytest.approx(float(cube3[2].min()))
    assert m1.vmax == pytest.approx(float(cube3[2].max()))

    # FITS-order (0, "y", "x") slices last NumPy axis and transposes to (ny=18, nx=5)
    fig2, ax2 = mp.subplots(proj=wcs_proj)
    m2 = ax2.imshow(cube3, slices=(0, "y", "x"), cmap="Fire")
    expected_plane = cube3[:, :, 0].T
    assert m2.vmin == pytest.approx(float(expected_plane.min()))
    assert m2.vmax == pytest.approx(float(expected_plane.max()))

    # 4D cube (nstokes=2, nfreq=3, ny=18, nx=24)
    cube4 = np.linspace(0.0, 10.0, 2 * 3 * 18 * 24).reshape(2, 3, 18, 24)
    fig3, ax3 = mp.subplots(proj=wcs_proj)
    m3 = ax3.pcolormesh(cube4, slices=("x", "y", 1, 0), cmap="Plasma")
    assert 1.5 < m3.vmin <= float(cube4[0, 1].min())
    assert float(cube4[0, 1].max()) <= m3.vmax < 3.5

    # contour / contourf with slices=
    fig4, ax4 = mp.subplots(proj=wcs_proj)
    ax4.contourf(cube3, slices=("x", "y", 1), levels=6)
    ax4.contour(cube3, slices=("x", "y", 1), levels=6, color="white")
    assert "<svg" in fig4.to_svg()


def test_wcs_2d_frame_reprojection_imshow_pcolormesh_contour():
    wcs_proj = _make_wcs_proj(nx=36, ny=30)
    fig, ax = mp.subplots(proj=wcs_proj, figsize=(5, 4))

    # Build a 2D Gaussian field defined in Galactic (l, b) around the Galactic Center
    # (RA=266.405, Dec=-28.936 is very close to l≈0 deg, b≈0 deg)
    l_1d = np.linspace(-1.0, 1.0, 28)
    b_1d = np.linspace(-0.8, 0.8, 24)
    L, B = np.meshgrid(l_1d, b_1d)
    Z = np.exp(-((L / 0.4) ** 2 + (B / 0.25) ** 2))

    # 1. imshow with galactic extent & transform
    m_img = ax.imshow(
        Z,
        extent=[float(l_1d[0]), float(l_1d[-1]), float(b_1d[0]), float(b_1d[-1])],
        origin="lower",
        transform=ax.get_transform("galactic"),
        cmap="Fire",
    )
    assert np.isfinite(m_img.vmin) and np.isfinite(m_img.vmax)
    assert m_img.vmax > 0.8

    # 2. contour in Galactic frame over the ICRS WCS axes
    ax.contour(
        L,
        B,
        Z,
        levels=[0.2, 0.5, 0.8],
        color="white",
        transform=ax.get_transform("galactic"),
    )
    assert "<svg" in fig.to_svg()
    assert fig.to_pdf().startswith(b"%PDF-")

    # 3. pcolormesh & contourf in FK5 and Ecliptic frames
    fig2, ax2 = mp.subplots(proj=wcs_proj)
    ra_1d = np.linspace(265.6, 267.2, 20)
    dec_1d = np.linspace(-29.6, -28.2, 18)
    RA, DEC = np.meshgrid(ra_1d, dec_1d)
    Z2 = np.sin((RA - 266.4) * 3.0) * np.cos((DEC + 28.9) * 3.0)
    ax2.pcolormesh(RA, DEC, Z2, transform=ax2.get_transform("fk5"), cmap="Viridis")
    ax2.contourf(Z, transform=ax2.get_transform("ecliptic"), levels=5, alpha=0.4)
    assert "<svg" in fig2.to_svg()


def test_wcs_coords_set_ticks_number_and_values():
    wcs_proj = _make_wcs_proj(nx=40, ny=32)
    fig, ax = mp.subplots(proj=wcs_proj)
    ax.coords[0].set_ticks(number=5)
    ax.coords[1].set_ticks(values=[-29.5, -29.0, -28.5])

    wcs_spec = _axes_proj_dict(fig)["Wcs"]
    assert wcs_spec["spacing_lon_deg"] is not None
    assert wcs_spec["spacing_lon_deg"] > 0.0
    assert wcs_spec["spacing_lat_deg"] == pytest.approx(0.5)
    assert "<svg" in fig.to_svg()
