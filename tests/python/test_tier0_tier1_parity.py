"""End-to-end tests for Tier 0 bug fixes and Tier 1 UltraPlot parity features."""

from __future__ import annotations

import json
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


def test_tier0_colorbar_norm_land_ocean_gridminor_xbounds_yrotation() -> None:
    x = np.linspace(0.0, 1.0, 20)
    y = np.linspace(-1.0, 1.0, 20)
    X, Y = np.meshgrid(x, y)
    Z = X * Y

    fig, ax = mp.subplots()
    m = ax.pcolormesh(X, Y, Z, cmap="RdBu_r", norm=mp.DivergingNorm(0.0))
    # Tier 0 #1: colorbar(norm=...) no longer raises NameError
    ax.colorbar(
        m,
        norm=mp.DivergingNorm(0.0, fair=True),
        length=0.7,
        drawedges=True,
        reverse=True,
    )
    # Tier 0 #3, #4, #5: real minor gridlines, real spine bounds, yrotation, per-axis abc
    ax.format(
        xlim=(0.0, 1.0),
        ylim=(-1.0, 1.0),
        xbounds=(0.1, 0.9),
        ybounds=(-0.8, 0.8),
        gridminor=True,
        yrotation=30.0,
        xtickloc="top",
        xtickdir="in",
        xlabelsize=11.0,
        abc="(a)",
        abcloc="ur",
    )
    spec = json.loads(fig.to_json())
    cfg = spec["axes"][0]["config"]
    assert cfg["xlim"] == [0.0, 1.0]
    assert cfg["x_bounds"] == [0.1, 0.9]
    assert cfg["y_bounds"] == [-0.8, 0.8]
    assert cfg["grid_minor_x"] is True
    assert cfg["grid_minor_y"] is True
    assert cfg["tick_rotation_y"] == pytest.approx(30.0)
    assert cfg["abc_override"] == "(a)"
    _assert_all_backends(fig)

    # Tier 0 #2 + #6: Geo land=True/ocean=True + 2D gridded contourf/pcolormesh overlay
    gfig, gax = mp.subplots(proj="robin")
    lon = np.linspace(-180.0, 180.0, 36)
    lat = np.linspace(-80.0, 80.0, 18)
    LON, LAT = np.meshgrid(lon, lat)
    field = np.cos(np.deg2rad(LAT)) * np.sin(np.deg2rad(LON))
    gax.format(land=True, ocean=True, coast=True, borders=True)
    gax.contourf(lon, lat, field, levels=8, cmap="batlow", colorbar="r")
    _assert_all_backends(gfig)


def test_tier0_custom_sliced_colormaps_and_190_catalog() -> None:
    cmaps = mp.available_colormaps()
    assert len(cmaps) >= 190
    for expected in (
        "Fire",
        "Viridis",
        "BuRd",
        "batlow",
        "roma",
        "vik",
        "thermal",
        "haline",
        "rocket",
    ):
        assert expected in cmaps

    # Custom sliced, merged, cut, and shifted colormaps render natively in Rust
    sliced = mp.Colormap("Viridis", left=0.2, right=0.8)
    merged = mp.Colormap("Blues_r", "Reds")
    cut = mp.Colormap("RdBu").cut(0.15)
    shifted = mp.Colormap("twilight").shifted(90.0)

    Z = np.outer(np.linspace(-1.0, 1.0, 16), np.linspace(0.0, 1.0, 16))
    fig, axs = mp.subplots(ncols=4, share=False)
    for ax, cm, title in zip(
        axs, [sliced, merged, cut, shifted], ["Sliced", "Merged", "Cut", "Shifted"]
    ):
        ax.imshow(Z, cmap=cm, colorbar="b")
        ax.format(title=title)
    spec = json.loads(fig.to_json())
    assert len(spec["custom_colormaps"]) >= 4
    _assert_all_backends(fig)


def test_tier0_new_scales_and_norms_native_rust() -> None:
    x = np.linspace(0.1, 5.0, 25)
    y = np.exp(x * 0.4)
    for sc in [
        mp.ExpScale(),
        mp.CutoffScale(1.0, 2.0),
        mp.AsinhScale(0.5),
        mp.Scale("quadratic"),
        mp.Scale("cubic"),
        mp.Scale("db"),
    ]:
        fig, ax = mp.subplots()
        ax.plot(x, y, color="blue5")  # Open Color native lookup!
        ax.format(xscale=sc)
        _assert_all_backends(fig)

    Z = np.outer(np.linspace(-2.0, 10.0, 16), np.linspace(0.1, 5.0, 16))
    for nm in [
        mp.SegmentedNorm([-2.0, 0.0, 2.0, 10.0, 50.0]),
        mp.DivergingNorm(vcenter=0.0, fair=True),
        mp.PowerNorm(0.5),
        mp.SymLogNorm(1.0),
        mp.CenteredNorm(vcenter=5.0),
        mp.DiscreteNorm([0.5, 2.0, 10.0, 40.0], norm=mp.LogNorm()),
    ]:
        fig, ax = mp.subplots()
        m = ax.imshow(
            np.abs(Z) + 0.2 if isinstance(nm, mp.DiscreteNorm) else Z,
            cmap="vik",
            norm=nm,
        )
        ax.colorbar(m, loc="r")
        _assert_all_backends(fig)


def test_tier1_rc_theme_override_and_config_helpers(tmp_path: Path) -> None:
    with mp.rc.context(
        {"font.size": 12.0, "axes.edgecolor": "gray7", "grid.alpha": 0.25}
    ):
        assert mp.rc.find("font.size") == 12.0
        assert mp.rc.fill({"fontsize": "font.size"}) == {"fontsize": 12.0}
        assert "font.size" in mp.rc.changed
        assert "alpha" in mp.rc.category("grid")

        rc_file = tmp_path / "ultraplotrc"
        mp.rc.save(rc_file)
        assert rc_file.exists()

        fig, ax = mp.subplots()
        ax.plot([0, 1, 2], [0, 1, 0.5], color="red6")
        spec = json.loads(fig.to_json())
        assert spec["theme_override"]["font_size"] == pytest.approx(12.0)
        _assert_all_backends(fig)

    assert mp.rc["font.size"] == pytest.approx(9.0)


def test_tier1_grid_journal_spacing_superlabels_getattr_and_dict_format() -> None:
    fig, axs = mp.subplots(
        nrows=2,
        ncols=2,
        journal="nat2",
        wspace="10pt",
        hspace="12pt",
        leftlabels=["Row 1", "Row 2"],
        toplabels=["Col A", "Col B"],
        sharex=2,
    )
    x = np.linspace(0.0, 2.0 * np.pi, 30)
    # AxesGrid.__getattr__ broadcasting
    axs.plot(x, np.sin(x))
    # Dict-keyed per-axes overrides (1-based UltraPlot indexing)
    axs.format(title={1: "One", 2: "Two", 3: "Three", 4: "Four"})
    spec = json.loads(fig.to_json())
    assert spec["grid"]["left_labels"] == ["Row 1", "Row 2"]
    assert spec["grid"]["top_labels"] == ["Col A", "Col B"]
    assert spec["grid"]["share_x_level"] == 2
    assert [a["config"]["title"] for a in spec["axes"]] == [
        "One",
        "Two",
        "Three",
        "Four",
    ]
    _assert_all_backends(fig)


def test_tier1_cross_cutting_plotting_stats_negpos_stacked_legends_and_text() -> None:
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 6.0, 25)
    ens = np.sin(x)[:, None] + rng.normal(0.0, 0.25, size=(25, 12))

    fig, axs = mp.subplots(nrows=2, ncols=2, share=False)
    # 1. 2D statistical reduction + on-the-fly legend
    axs[0, 0].plot(
        x, ens, means=True, shadestds=1, fadestds=2, label="Ensemble", legend="ur"
    )
    axs[0, 0].text(1.5, 0.8, "Peak", rotation=25.0, border=True, bbox=True)
    axs[0, 0].curvedtext(x[:12], np.sin(x[:12]) - 0.5, "CURVED")

    # 2. Split-sign bar + stacked bar + bar_label
    vals = np.array([1.2, -0.8, 1.5, -0.4, 0.9])
    axs[0, 1].bar(np.arange(5), vals, negpos=True)
    mp.bar_label(axs[0, 1], np.arange(5), vals)

    # 3. 2D robust + symmetric + vcenter + on-the-fly colorbar
    Z = rng.normal(0.0, 1.0, size=(16, 16))
    Z[0, 0] = 50.0  # outlier
    axs[1, 0].pcolormesh(
        Z, cmap="RdBu_r", robust=True, symmetric=True, vcenter=0.0, colorbar="r"
    )

    # 4. fill_between(where=, negpos=), stairs, ecdf, legend ordering & sizelegend(area=True)
    y = np.sin(x)
    axs[1, 1].fill_between(x, y, 0.0, where=y > -0.5, negpos=True)
    mp.stairs(axs[1, 1], [0.2, 0.6, 0.4, 0.8], [0, 1.5, 3.0, 4.5, 6.0])
    mp.ecdf(axs[1, 1], rng.normal(3.0, 1.0, 40), label="ECDF")
    axs[1, 1].sizelegend([10, 40, 90], area=True, loc="ll")
    axs[1, 1].legend(order="F", center=True, alphabetize=True, facecolor="#f8f9fa")

    _assert_all_backends(fig)
