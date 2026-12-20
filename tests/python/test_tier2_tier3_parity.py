"""End-to-end tests for Tier 2 & Tier 3 UltraPlot parity features."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import plotato as mp


def _assert_all_backends(fig: mp.Figure) -> None:
    svg = fig.to_svg()
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")
    png = fig.to_png(dpi=96)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    "proj",
    ["lcc", "aea", "laea", "aeqd", "stere", "gnom", "tmerc", "mill", "eqdc", "geos"],
)
def test_tier2_ten_new_native_earth_projections(proj: str) -> None:
    assert len(mp.available_geo_projections()) >= 43
    fig, ax = mp.subplots(proj=proj)
    ax.format(coast=True, borders=True, lakes=True)
    ax.plot([-60.0, 0.0, 60.0], [20.0, 40.0, 30.0], color="red6")
    _assert_all_backends(fig)


def test_tier2_regional_geo_labels_dms_lakes_and_pacific_center() -> None:
    # Regional North America Lambert Conformal with lakes + DMS labels + custom colors
    fig, axs = mp.subplots(
        ncols=3,
        proj={1: "lcc", 2: "npstere", 3: "robin"},
        proj_kw={
            1: {"center_lon": -95.0, "center_lat": 40.0},
            3: {"center_lon": 180.0},
        },
    )
    axs[0].format(
        lonlim=(-130.0, -60.0),
        latlim=(20.0, 60.0),
        labels=True,
        dms=True,
        lakes=True,
        coast=True,
        borders=True,
        coastcolor="gray8",
        lakecolor="blue2",
        title="Regional LCC + Lakes + DMS",
    )
    axs[1].format(
        boundinglat=55.0,
        labels=True,
        coast=True,
        round=True,
        title="Arctic NPstere (boundinglat=55)",
    )
    axs[2].format(
        coast=True,
        labels=True,
        lonlines=60.0,
        latlines=30.0,
        title="Pacific-Centered Robinson",
    )
    _assert_all_backends(fig)


def test_tier2_polar_compass_sector_annular_log_and_taylor_q1_q4() -> None:
    theta = np.linspace(0.0, np.pi, 40)
    r = 1.0 + 0.5 * np.sin(2.0 * theta)

    fig, axs = mp.subplots(
        ncols=2, proj={1: "polar", 2: "taylor"}, proj_kw={2: {"quadrant": 2}}
    )
    axs[0].plot(theta, r, color="blue6")
    axs[0].format(
        theta0="N",
        thetadir=-1,
        thetalim=(0.0, 180.0),
        r0=0.2,
        rlabelpos=45.0,
        thetalabel="Bearing",
        rlabel="Range",
        title="Polar Compass Sector",
    )
    axs[1].scatter_corr([0.9, 0.5, -0.4, -0.8], [1.1, 0.85, 0.95, 1.2])
    axs[1].format(
        quadrant=2,
        corrlocator=[-0.95, -0.7, -0.3, 0.0, 0.3, 0.7, 0.95],
        thetaunit="corr",
        corrlabel="Correlation",
        title="Taylor Q2 + Custom Ticks",
    )
    _assert_all_backends(fig)

    # Also check Taylor Q3 & Q4 with deg/rad units
    for q, unit in [(3, "deg"), (4, "rad")]:
        tfig, tax = mp.subplots(proj="taylor", proj_kw={"quadrant": q})
        tax.scatter_corr([0.8, -0.6], [1.0, 0.9])
        tax.format(thetaunit=unit, corrlabel="Angle")
        _assert_all_backends(tfig)


def test_tier2_live_declarative_rust_locators_and_formatters() -> None:
    fig, ax = mp.subplots()
    x = np.linspace(0.0, 1.0, 30)
    y = np.linspace(0.0, 100.0, 30)
    Z = np.outer(y, x)
    m = ax.pcolormesh(x, y, Z, cmap="thermal")
    ax.format(
        xlocator=mp.MultipleLocator(0.25),
        xformatter=mp.PercentFormatter(xmax=1.0),
        ylocator=mp.LinearLocator(5),
        yformatter=mp.SigFigFormatter(sigfig=2, base=5),
    )
    ax.colorbar(
        m,
        loc="r",
        locator=mp.MultipleLocator(25.0),
        formatter=mp.SimpleFormatter(precision=0, suffix=" K"),
    )

    spec = json.loads(fig.to_json())
    cfg = spec["axes"][0]["config"]
    assert cfg["x_locator"] is not None
    assert cfg["x_formatter"] is not None
    assert cfg["y_locator"] is not None
    assert cfg["y_formatter"] is not None
    # Verify live Rust spec used rather than frozen xticks
    assert cfg["xticks"] is None
    _assert_all_backends(fig)


def test_tier2_rust_catalog_in_python_hsluv_gridspec_bytesio_and_animation(
    tmp_path: Path,
) -> None:
    # Rust-backed 190 cmaps, 26 cycles, 1598 named colors directly in Python
    cm_thermal = mp.Colormap("thermal")
    cm_batlow = mp.Colormap("batlow")
    cm_roma_r = mp.Colormap("roma_r")
    assert not cm_thermal.is_custom_or_sliced()
    assert len(cm_batlow.to_lut(256)) == 256
    assert cm_roma_r.sample(0.0) != cm_roma_r.sample(1.0)
    cyc = mp.Cycle("FlatUI")
    assert len(cyc) >= 4
    assert mp.to_hex("blue5").startswith("#")
    assert mp.to_hex(("Viridis", 0.5)).startswith("#")
    assert mp.to_hex(("colorblind", 1)) == "#d55e00"

    # HSLuv & HPLuv spaces
    hsluv_xyz = mp.to_xyz("#0072b2", space="hsluv")
    hpl_xyz = mp.to_xyz("#0072b2", space="hpl")
    assert len(hsluv_xyz) == 3 and len(hpl_xyz) == 3
    assert mp.to_hex(hsluv_xyz, space="hsluv").startswith("#")

    # Public GridSpec + BytesIO save
    gs = mp.GridSpec(2, 2, width_ratios=[1.2, 1.0], wspace="10pt", hspace="12pt")
    assert gs[0, :].to_grid_span() == (0, 1, 0, 2)
    fig, axs = mp.subplots(gs)
    axs.plot([0, 1, 2], [0, 1, 0.5])
    buf_png = io.BytesIO()
    fig.save(buf_png, format="png", dpi=96)
    assert buf_png.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    buf_svg = io.StringIO()
    fig.save(buf_svg, format="svg")
    assert buf_svg.getvalue().startswith("<svg")

    # FuncAnimation & ArtistAnimation (.gif + .mp4 when ffmpeg available)
    afig, aax = mp.subplots()

    def update(i: int) -> None:
        aax.clear()
        aax.plot([0, 1, 2], [0, 0.5 + 0.2 * i, 1.0])

    anim = mp.FuncAnimation(afig, update, frames=3, interval=60)
    gif_path = tmp_path / "out.gif"
    anim.save(gif_path, dpi=72)
    assert gif_path.exists() and gif_path.stat().st_size > 100
    if shutil.which("ffmpeg"):
        mp4_path = tmp_path / "out.mp4"
        anim.save(mp4_path, dpi=72)
        assert mp4_path.exists() and mp4_path.stat().st_size > 100

    frames = [afig.to_rgba(dpi=72) for _ in range(2)]
    aa = mp.ArtistAnimation(afig, frames, interval=80)
    assert "<img" in aa._repr_html_() or "<canvas" in aa._repr_html_()


def test_tier3_deep_plot_types_scientific_and_spectral() -> None:
    rng = np.random.default_rng(11)
    fig, axs = mp.subplots(nrows=2, ncols=3, share=False)

    # 1. RK12 curved_quiver with Rust-only cmOcean thermal
    gx = np.linspace(-2.0, 2.0, 16)
    X, Y = np.meshgrid(gx, gx)
    U, V = -Y, X
    axs[0, 0].curved_quiver(
        gx, gx, U, V, grains=8, color=np.hypot(U, V), cmap="thermal", colorbar="r"
    )

    # 2. Hierarchical nested treemap
    axs[0, 1].treemap({"A": {"a1": 10, "a2": 20}, "B": {"b1": 15, "b2": 25}})

    # 3. Circular phylogeny
    axs[0, 2].phylogeny("((A:1,B:1):1,(C:1,D:1):1);", circular=True)

    # 4. SHAP beeswarm with Rust-only Crameri roma_r
    sv = rng.normal(0.0, 1.0, size=(30, 3))
    axs[1, 0].beeswarm(
        sv, labels=["F1", "F2", "F3"], feature_values=sv, cmap="roma_r", colorbar="r"
    )

    # 5. Contour + zero-arg clabel + quiverkey + axline + arrow + broken_barh + eventplot
    Z = np.sin(X) * np.cos(Y)
    axs[1, 1].contour(gx, gx, Z, levels=6)
    axs[1, 1].clabel()
    axs[1, 1].quiverkey(0.8, 0.9, 1.0, "1 m/s")
    axs[1, 1].axline((0.0, 0.0), slope=0.5)
    axs[1, 1].arrow(-1.0, -1.0, 0.5, 0.5)

    # 6. Spectral / correlation suite (psd, acorr)
    t = np.linspace(0.0, 2.0, 256)
    sig = np.sin(2.0 * np.pi * 10.0 * t) + 0.3 * rng.normal(size=t.size)
    axs[1, 2].psd(sig, Fs=128.0)

    _assert_all_backends(fig)

    # Quick smoke checks for remaining scientific/spectral helpers + demos
    sfig, saxs = mp.subplots(ncols=4, share=False)
    saxs[0].broken_barh([(1, 3), (6, 2)], (1, 0.8))
    saxs[0].eventplot([[1.5, 2.5, 5.0], [2.0, 4.0]])
    saxs[1].specgram(sig, Fs=128.0)
    saxs[2].acorr(sig[:64], maxlags=12)
    saxs[3].table([["1.0", "2.0"], ["3.0", "4.0"]], colLabels=["X", "Y"])
    _assert_all_backends(sfig)

    dfig, _ = mp.show_colorspaces(luminance=65)
    assert dfig.to_svg().startswith("<svg")
    cfig, _ = mp.show_channels("Fire", "batlow")
    assert cfig.to_svg().startswith("<svg")
