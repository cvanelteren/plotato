"""Comprehensive UltraPlot-in-Rust parity test suite for Plotato."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import plotato as mp
from plotato import Axes, AxesGrid, Colormap, Cycle, Figure, rc, scale_luminance
from plotato.wcs import WcsCoordsProxy, WcsOverlayProxy, WcsTransform, _to_deg


def _assert_valid_svg(svg: str) -> ET.Element:
    assert isinstance(svg, str)
    assert svg.startswith("<svg ")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    return root


# ---------------------------------------------------------------------------
# 1. rc global config & context manager
# ---------------------------------------------------------------------------


def test_rc_defaults_dict_context_and_reset() -> None:
    rc.reset()
    try:
        assert isinstance(rc, dict)
        assert rc["theme"] == "ultraplot"
        assert rc["dpi"] == 150.0
        assert rc["font.size"] == 9.0
        assert rc["cmap"] == "Fire"
        assert rc["cycle"] == "colorblind"
        assert rc["grid"] is True
        assert rc["abc"] is False
        assert rc["abcloc"] == "l"
        assert rc["linewidth"] == 1.5
        assert rc["facecolor"] == "#FFFFFF"
        assert rc["refwidth"] == 2.7

        # Alias access
        assert rc["fontsize"] == 9.0
        assert rc["abc.loc"] == "l"
        assert rc["axes.grid"] is True

        with rc.context(
            theme="dark",
            dpi=200.0,
            cmap="Viridis",
            grid=False,
            abc="(a)",
            abcloc="ul",
            custom_key=123,
        ):
            assert rc["theme"] == "dark"
            assert rc["dpi"] == 200.0
            assert rc["cmap"] == "Viridis"
            assert rc["grid"] is False
            assert rc["abc"] == "(a)"
            assert rc["abcloc"] == "ul"
            assert rc["custom_key"] == 123

            fig, axs = mp.subplots(1, 2)
            spec = json.loads(fig.to_json())
            assert spec["dpi"] == 200.0
            assert spec["abc"] is not None
            assert axs[0]._default_cmap() == "Viridis"
            svg = fig.to_svg()
            _assert_valid_svg(svg)
            assert "(a)" in svg
            assert "(b)" in svg

            # Nested context overrides and restores cleanly
            with rc.context({"font.size": 11.0, "dpi": 96.0}):
                assert rc["font.size"] == 11.0
                assert rc["dpi"] == 96.0
            assert rc["font.size"] == 9.0
            assert rc["dpi"] == 200.0

        # Exited outer context restores everything and removes temporary keys
        assert rc["theme"] == "ultraplot"
        assert rc["dpi"] == 150.0
        assert rc["cmap"] == "Fire"
        assert rc["grid"] is True
        assert rc["abc"] is False
        assert "custom_key" not in rc

        # Exception inside context still restores state
        with pytest.raises(RuntimeError):
            with rc.context(dpi=300.0):
                assert rc["dpi"] == 300.0
                raise RuntimeError("boom")
        assert rc["dpi"] == 150.0

        # Manual mutation and reset()
        rc["theme"] = "publication"
        rc["dpi"] = 300.0
        rc.reset()
        assert rc["theme"] == "ultraplot"
        assert rc["dpi"] == 150.0
        assert not rc.is_explicit("theme")
    finally:
        rc.reset()


def test_rc_defaults_do_not_override_dark_theme_facecolor() -> None:
    rc.reset()
    fig, ax = mp.subplots(theme="dark")
    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"].get("facecolor") is None
    _assert_valid_svg(fig.to_svg())


# ---------------------------------------------------------------------------
# 2. Colormap, Cycle, scale_luminance
# ---------------------------------------------------------------------------


def test_colormap_cycle_and_scale_luminance() -> None:
    cm = Colormap("viridis")
    assert cm.to_plotato_name() == "Viridis"
    assert cm.sample(0.0).lower() == "#440154"
    assert cm.sample(1.0).lower() == "#fde725"

    cm_r = Colormap("viridis_r")
    assert cm_r.reverse is True
    assert cm_r.to_plotato_name() == "Viridis_r"
    assert cm_r.sample(0.0).lower() == "#fde725"
    assert cm_r.sample(1.0).lower() == "#440154"

    cm_slice = Colormap("viridis", left=0.25, right=0.75)
    assert cm_slice.sample(0.0).lower() == cm.sample(0.25).lower()
    assert cm_slice.sample(1.0).lower() == cm.sample(0.75).lower()

    cm_disc = Colormap("Plasma", discrete=4)
    cols = cm_disc.colors()
    assert len(cols) == 4
    assert cm_disc.sample(0.01) == cm_disc.sample(0.20)

    cm_dbl_rev = cm_r.reversed()
    assert cm_dbl_rev.reverse is False
    assert cm_dbl_rev.to_plotato_name() == "Viridis"

    cyc_named = Cycle("colorblind10")
    assert len(cyc_named) == 10
    assert cyc_named[0] == cyc_named[10]

    cyc_cmap = Cycle("viridis", samples=5)
    assert len(cyc_cmap) == 5
    assert cyc_cmap[0].lower() == "#440154"
    assert cyc_cmap[4].lower() == "#fde725"

    cyc_custom = Cycle(["#ff0000", "#00ff00", "#0000ff"])
    assert len(cyc_custom) == 3
    assert cyc_custom.color_at(4) == "#00ff00"

    darker = scale_luminance("#4682b4", 0.5)
    lighter = scale_luminance("#4682b4", 1.3)
    assert darker.startswith("#") and len(darker) == 7
    assert lighter.startswith("#") and len(lighter) == 7

    # Darker hex RGB sum should be strictly less than lighter hex RGB sum
    def _sum_rgb(h: str) -> int:
        return int(h[1:3], 16) + int(h[3:5], 16) + int(h[5:7], 16)

    assert _sum_rgb(darker) < _sum_rgb("#4682b4") < _sum_rgb(lighter)

    # Wire Colormap and Cycle directly into Plotato plotting calls
    fig, ax = mp.subplots()
    ax.format(cycle=cyc_cmap)
    ax.plot([0, 1, 2], [0, 1, 4], label="A")
    m = ax.imshow(np.arange(16).reshape(4, 4), cmap=cm_r)
    assert m.colormap == "Viridis_r"
    _assert_valid_svg(fig.to_svg())


# ---------------------------------------------------------------------------
# 3. Integer mosaic subplots
# ---------------------------------------------------------------------------


def test_integer_mosaic_subplots() -> None:
    fig, axs = mp.subplots([[1, 1, 2], [3, 4, 2]], refwidth=2.0)
    assert isinstance(fig, Figure)
    assert isinstance(axs, AxesGrid)
    assert axs.shape == (2, 3)
    assert len(axs) == 4
    # Spanning cell lookup
    assert axs[0, 0] is axs[0]
    assert axs[0, 1] is axs[0]
    assert axs[0, 2] is axs[1]
    assert axs[1, 2] is axs[1]
    assert axs[1, 0] is axs[2]
    assert axs[1, 1] is axs[3]

    x = np.linspace(0, 1, 20)
    for idx, ax in enumerate(axs):
        ax.plot(x, np.sin(x * (idx + 1) * np.pi))
    axs.format(xlabel="x")
    svg = fig.to_svg()
    _assert_valid_svg(svg)

    # Mosaic with empty cell (0)
    fig0, axs0 = mp.subplots([[1, 0, 2], [3, 3, 2]])
    assert len(axs0) == 3
    with pytest.raises(IndexError):
        _ = axs0[0, 1]
    _assert_valid_svg(fig0.to_svg())

    # Invalid non-rectangular mosaic raises ValueError
    with pytest.raises(ValueError, match="contiguous rectangle"):
        mp.subplots([[1, 2], [2, 1]])


# ---------------------------------------------------------------------------
# 4. 8 corner/side titles + colorbar(extend="both")
# ---------------------------------------------------------------------------


def test_extra_titles_eight_positions() -> None:
    fig, ax = mp.subplots()
    ax.plot([0, 1, 2], [0, 1, 0])
    ax.format(
        title="Center",
        ltitle="Left",
        rtitle="Right",
        ultitle="UL",
        uctitle="UC",
        urtitle="UR",
        lltitle="LL",
        lctitle="LC",
        lrtitle="LR",
        xreverse=True,
        yreverse=True,
        xrotation=30.0,
        yrotation=15.0,
        xmargin=0.1,
        ymargin=0.1,
    )
    svg = fig.to_svg()
    _assert_valid_svg(svg)
    for lbl in ("Center", "Left", "Right", "UL", "UC", "UR", "LL", "LC", "LR"):
        assert lbl in svg, f"Expected title {lbl!r} in SVG"


@pytest.mark.parametrize("extend", ["neither", "min", "max", "both"])
def test_colorbar_extend_modes(extend: str) -> None:
    fig, ax = mp.subplots()
    m = ax.imshow(np.linspace(0, 1, 16).reshape(4, 4), cmap="Viridis")
    ax.colorbar(m, extend=extend, label=f"ext={extend}")
    _assert_valid_svg(fig.to_svg())

    fig2, axs = mp.subplots(1, 2)
    m0 = axs[0].imshow(np.arange(9).reshape(3, 3), cmap="Fire")
    axs[1].imshow(np.arange(9).reshape(3, 3), cmap="Fire")
    fig2.colorbar(m0, loc="r", extend=extend)
    _assert_valid_svg(fig2.to_svg())


def test_colorbar_invalid_extend_raises() -> None:
    fig, ax = mp.subplots()
    m = ax.imshow(np.arange(4).reshape(2, 2))
    with pytest.raises(ValueError, match="extend"):
        ax.colorbar(m, extend="invalid")


# ---------------------------------------------------------------------------
# 5. UltraPlot Axes aliases: alty/altx/dualx/dualy/panel/inset
# ---------------------------------------------------------------------------


def test_ultraplot_axes_aliases() -> None:
    fig, ax = mp.subplots()
    x = np.linspace(0, 10, 25)
    ax.plot(x, np.sin(x), label="sin")

    ax_ry = ax.alty()
    ax_ry.plot(x, np.cos(x) * 100.0, color="red")
    ax_ry.set_ylabel("Right Y")

    ax_tx = ax.altx()
    ax_tx.plot(x * 2.0, np.sin(x), color="green")
    ax_tx.set_xlabel("Top X")

    ax.dualx("top", functions=(lambda v: v * 2.0, lambda v: v / 2.0), label="2x")
    ax.dualy("right", ticks=[-1.0, 0.0, 1.0], labels=["lo", "mid", "hi"], label="State")

    p_top = ax.panel_axes("t", width=0.45)
    p_top.hist(x, bins=8)

    ins = ax.inset([0.55, 0.55, 0.35, 0.35])
    ins.plot(x[:8], np.sin(x[:8]))

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Right Y" in svg
    assert "Top X" in svg


# ---------------------------------------------------------------------------
# 6. All 12 Geo projections + Globe + proj dict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "proj_name",
    [
        "hammer",
        "aitoff",
        "sinu",
        "eck4",
        "npstere",
        "spstere",
        "pcarree",
        "robin",
        "moll",
        "merc",
        "ortho",
        "eqearth",
        "globe",
    ],
)
def test_all_geo_projections_and_globe(proj_name: str) -> None:
    fig, ax = mp.subplots(proj=proj_name)
    assert isinstance(ax, Axes)
    ax.format(title=proj_name)
    _assert_valid_svg(fig.to_svg())


def test_proj_dict_one_based_indexing() -> None:
    fig, axs = mp.subplots(1, 2, proj={1: "ortho", 2: "taylor"})
    assert len(axs) == 2
    axs[1].plot_corr([0.9, 0.7], [1.0, 1.3], label="Models")
    _assert_valid_svg(fig.to_svg())

    with pytest.raises(ValueError, match="1-based"):
        mp.subplots(1, 2, proj={0: "ortho"})


# ---------------------------------------------------------------------------
# 7. Taylor diagram with plot_corr / scatter_corr
# ---------------------------------------------------------------------------


def test_taylor_diagram_plot_and_scatter_corr() -> None:
    fig, ax = mp.subplots(
        proj="taylor",
        proj_kw={"quadrant": 1, "std_max": 2.0, "ref_std": 1.0, "show_rmsd": True},
    )
    corrs = np.array([1.0, 0.92, 0.78, 0.55])
    stds = np.array([1.0, 1.15, 1.4, 0.85])
    ax.plot_corr(corrs, stds, label="Curve")
    m = ax.scatter_corr(corrs, stds, c=corrs, cmap="Viridis", s=24.0)
    assert m is not None
    spec = json.loads(fig.to_json())
    line_series = [s for s in spec["axes"][0]["series"] if "Line" in s]
    assert line_series
    xs = line_series[0]["Line"]["x"]
    ys = line_series[0]["Line"]["y"]
    np.testing.assert_allclose(xs, stds * corrs, atol=1e-12)
    np.testing.assert_allclose(ys, stds * np.sqrt(1.0 - corrs**2), atol=1e-12)
    _assert_valid_svg(fig.to_svg())


# ---------------------------------------------------------------------------
# 8. Specialized UltraPlot plot types
# ---------------------------------------------------------------------------


def test_specialized_plot_types_render_cleanly() -> None:
    rng = np.random.default_rng(7)

    # raincloud (vertical & horizontal)
    fig, axs = mp.subplots(1, 2)
    groups = [
        rng.normal(0.0, 1.0, 80),
        rng.normal(1.5, 0.7, 80),
        rng.normal(-0.5, 1.2, 80),
    ]
    axs[0].raincloud(groups, labels=["A", "B", "C"])
    axs[1].raincloud(
        groups,
        labels=["A", "B", "C"],
        orientation="h",
        colors=["#2b5b84", "#c85a32", "#2a7b76"],
    )
    _assert_valid_svg(fig.to_svg())

    # sankey
    fig, ax = mp.subplots()
    flows = [
        ("Solar", "Grid", 40.0),
        ("Wind", "Grid", 30.0),
        ("Grid", "Homes", 45.0),
        ("Grid", "Industry", 25.0),
    ]
    ax.sankey(flows, show_values=True)
    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Solar" in svg and "Homes" in svg

    # treemap
    fig, ax = mp.subplots()
    ax.treemap(
        {"Compute": 50, "Storage": 25, "Network": 15, "Other": 10}, show_values=True
    )
    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Compute" in svg

    # ribbon
    fig, ax = mp.subplots()
    ax.ribbon(
        {
            "Alpha": [10, 25, 15, 30],
            "Beta": [20, 15, 35, 10],
            "Gamma": [15, 20, 10, 25],
        },
        x=[2020, 2021, 2022, 2023],
    )
    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Alpha" in svg

    # parametric
    fig, ax = mp.subplots()
    t = np.linspace(0, 4 * np.pi, 160)
    m = ax.parametric(
        np.cos(t), np.sin(t), c=t, cmap=Colormap("viridis", left=0.1, right=0.9)
    )
    ax.colorbar(m, label="t")
    _assert_valid_svg(fig.to_svg())

    # heatmap
    fig, ax = mp.subplots()
    mat = np.array([[1.0, 0.4, -0.2], [0.4, 1.0, 0.7], [-0.2, 0.7, 1.0]])
    ax.heatmap(
        mat,
        xlabels=["X", "Y", "Z"],
        ylabels=["X", "Y", "Z"],
        cmap="BuRd",
        annot=True,
        fmt=".2f",
    )
    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "0.70" in svg

    # curved_quiver
    fig, ax = mp.subplots()
    gx, gy = np.meshgrid(np.linspace(-2, 2, 16), np.linspace(-2, 2, 16))
    ax.curved_quiver(gx, gy, -gy, gx, density=1.0, cmap="Ice")
    _assert_valid_svg(fig.to_svg())

    # area & areax
    fig, axs = mp.subplots(1, 2)
    xs = np.linspace(0, 5, 40)
    axs[0].area(xs, np.sin(xs) + 1.2, y2=0.2, alpha=0.4)
    axs[1].areax(xs, np.cos(xs) + 1.2, x2=0.0, alpha=0.4)
    _assert_valid_svg(fig.to_svg())

    # hist2d
    fig, ax = mp.subplots()
    ax.hist2d(
        rng.normal(size=500), rng.normal(size=500), bins=20, cmap="Fire", cbar=True
    )
    _assert_valid_svg(fig.to_svg())

    # kde (vertical & horizontal + rug)
    fig, axs = mp.subplots(1, 2)
    sample = rng.normal(2.0, 0.8, 120)
    axs[0].kde(sample, fill=True, rug=True, label="v-kde")
    axs[1].kde(sample, fill=True, horizontal=True, label="h-kde")
    _assert_valid_svg(fig.to_svg())

    # radar
    fig, ax = mp.subplots()
    ax.radar(
        {"Model A": [0.9, 0.7, 0.8, 0.6, 0.85], "Model B": [0.6, 0.9, 0.7, 0.95, 0.65]},
        labels=["Acc", "Speed", "Mem", "Robust", "Scale"],
    )
    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Speed" in svg


# ---------------------------------------------------------------------------
# 9. Full Astropy WCSAxes Drop-In Parity
# ---------------------------------------------------------------------------


def test_wcs_unit_helper_and_proxy_types() -> None:
    u = pytest.importorskip("astropy.units")
    assert abs(_to_deg(1.5) - 1.5) < 1e-12  # type: ignore[operator]
    assert abs(_to_deg(60.0 * u.arcmin) - 1.0) < 1e-12  # type: ignore[operator]
    assert abs(_to_deg(3600.0 * u.arcsec) - 1.0) < 1e-12  # type: ignore[operator]


def test_wcs_sip_accuracy_galactic_overlay_and_astropy_api() -> None:
    astropy_wcs = pytest.importorskip("astropy.wcs")
    coords_mod = pytest.importorskip("astropy.coordinates")
    u = pytest.importorskip("astropy.units")

    WCS, Sip = astropy_wcs.WCS, astropy_wcs.Sip
    SkyCoord = coords_mod.SkyCoord

    w = WCS(naxis=2)
    w.wcs.crpix = [128.0, 128.0]
    w.wcs.crval = [180.0, 30.0]
    w.wcs.cd = np.array([[-0.002, 0.0001], [0.0001, 0.002]])
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    w.wcs.radesys = "ICRS"

    a = np.zeros((3, 3))
    b = np.zeros((3, 3))
    ap = np.zeros((3, 3))
    bp = np.zeros((3, 3))
    a[2, 0] = 2.0e-5
    a[1, 1] = -1.5e-5
    b[0, 2] = 1.8e-5
    b[1, 1] = 1.0e-5
    # Fit accurate inverse coefficients matching Astropy SIP expectations
    ap[2, 0] = -2.0e-5
    ap[1, 1] = 1.5e-5
    bp[0, 2] = -1.8e-5
    bp[1, 1] = -1.0e-5
    w.sip = Sip(a, b, ap, bp, [128.0, 128.0])

    fig, ax = mp.subplots(proj=w)
    img = np.random.default_rng(1).normal(size=(256, 256))
    ax.imshow(img, origin="lower", cmap="Inferno")

    # Drop-in Astropy WCSAxes coords API
    assert isinstance(ax.coords, WcsCoordsProxy)
    ax.coords.grid(True, color="white", alpha=0.5, ls="--", lw=0.7)
    ax.coords[0].set_axislabel("Right Ascension (J2000)")
    ax.coords["ra"].set_major_formatter("hh:mm:ss")
    ax.coords["ra"].set_ticks(spacing=10.0 * u.arcmin)
    ax.coords[0].set_ticklabel_visible(True)
    ax.coords[1].set_axislabel("Declination (J2000)")
    ax.coords["dec"].set_major_formatter("dd:mm:ss")
    ax.coords["dec"].set_ticks(spacing=0.1)
    ax.coords[1].set_ticklabel_visible(True)

    # Galactic overlay
    overlay = ax.get_coords_overlay("galactic")
    assert isinstance(overlay, WcsOverlayProxy)
    overlay.grid(True, color="cyan", alpha=0.6, ls=":", lw=0.7)
    overlay[0].set_axislabel("Galactic l")
    overlay[1].set_axislabel("Galactic b")

    # Beam & scalebar using Astropy Quantity
    ax.add_beam(
        30.0 * u.arcsec, 15.0 * u.arcsec, pa=45.0, corner="bottom left", frame=True
    )
    ax.add_scalebar(
        5.0 * u.arcmin, label="5'", corner="bottom right", linewidth=1.8, frame=True
    )

    # Batch SIP pixel -> world accuracy (< 1e-6 deg vs Astropy)
    px_pts = np.array([50.0, 127.0, 200.0, 180.0])
    py_pts = np.array([60.0, 127.0, 190.0, 80.0])
    ra_mp, dec_mp = ax.get_transform("world").pixel_to_world(px_pts, py_pts)
    ra_ap, dec_ap = w.all_pix2world(px_pts, py_pts, 0)
    np.testing.assert_allclose(ra_mp, ra_ap, atol=1e-6)
    np.testing.assert_allclose(dec_mp, dec_ap, atol=1e-6)

    # World -> pixel round-trip accuracy using SIP inverse
    px_rt, py_rt = ax.get_transform("world").world_to_pixel(ra_ap, dec_ap)
    px_ap, py_ap = w.all_world2pix(ra_ap, dec_ap, 0)
    np.testing.assert_allclose(px_rt, px_ap, atol=1e-3)
    np.testing.assert_allclose(py_rt, py_ap, atol=1e-3)

    # Galactic transform accuracy (< 1e-4 deg vs Astropy SkyCoord)
    gal_coord = SkyCoord(ra=ra_ap * u.deg, dec=dec_ap * u.deg, frame="icrs").galactic
    glon_mp, glat_mp = ax.get_transform("galactic").pixel_to_world(px_pts, py_pts)
    dlon = ((glon_mp - gal_coord.l.deg + 180.0) % 360.0) - 180.0
    np.testing.assert_allclose(dlon, 0.0, atol=1e-4)
    np.testing.assert_allclose(glat_mp, gal_coord.b.deg, atol=1e-4)

    # transform="world" / WcsTransform / SkyCoord on plot, scatter, text, annotate
    tx_world = ax.get_transform("world")
    assert isinstance(tx_world, WcsTransform)
    ax.plot(ra_ap, dec_ap, color="yellow", transform="world")
    ax.scatter(gal_coord, s=25.0, color="cyan", transform="galactic")
    ax.text(ra_ap[1], dec_ap[1], "Center", color="white", transform=tx_world)
    ax.annotate(
        "Target",
        xy=(ra_ap[2], dec_ap[2]),
        xytext=(ra_ap[0], dec_ap[0]),
        transform="world",
    )

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Right Ascension (J2000)" in svg
    assert "5'" in svg or "5&apos;" in svg
    assert "Galactic l" in svg
    assert "Galactic b" in svg
    assert fig.to_png().startswith(b"\x89PNG\r\n\x1a\n")
    assert fig.to_pdf().startswith(b"%PDF-")
