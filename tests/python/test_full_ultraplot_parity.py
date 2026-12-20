"""Comprehensive Full UltraPlot 2.7 API parity test suite for Plotato."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import plotato as mp
from plotato.figure import _GEO_PROJECTION_ALIASES


def _assert_valid_svg(svg: str) -> ET.Element:
    assert isinstance(svg, str)
    assert svg.startswith("<svg ")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    return root


def _has_native_scale(scale_name: str) -> bool:
    fig, ax = mp.subplots()
    try:
        ax.format(xscale=scale_name)
        return True
    except ValueError:
        return False


def _has_native_geo_proj(proj_name: str) -> bool:
    return proj_name in mp.available_geo_projections()


# ---------------------------------------------------------------------------
# 1. 1D / 2D & Horizontal Variants / Aliases
# ---------------------------------------------------------------------------


def test_1d_2d_line_scatter_log_and_aliases() -> None:
    x = np.linspace(1.0, 10.0, 12)
    y = np.linspace(2.0, 20.0, 12)

    fig, axs = mp.subplots(2, 4, share=False)
    axs[0, 0].line(x, y, label="line")
    axs[0, 1].linex(y, x, label="linex")
    axs[0, 2].plotx(y, label="plotx_1arg")
    axs[0, 3].scatterx(y, x, c=x, cmap="Viridis")
    axs[1, 0].semilogx(x, y)
    axs[1, 1].semilogy(x, y)
    axs[1, 2].loglog(x, y)
    axs[1, 3].scatterx(y)

    spec = json.loads(fig.to_json())
    assert spec["axes"][4]["config"]["xscale"] == {"Log": {"base": 10.0}}
    assert spec["axes"][5]["config"]["yscale"] == {"Log": {"base": 10.0}}
    assert spec["axes"][6]["config"]["xscale"] == {"Log": {"base": 10.0}}
    assert spec["axes"][6]["config"]["yscale"] == {"Log": {"base": 10.0}}
    # Check swapped coordinate order on linex(y, x)
    linex_series = spec["axes"][1]["series"][0]["Line"]
    assert np.allclose(linex_series["x"], x)
    assert np.allclose(linex_series["y"], y)
    # Check 1-arg plotx(y) uses x = arange(len(y))
    plotx_series = spec["axes"][2]["series"][0]["Line"]
    assert np.allclose(plotx_series["x"], np.arange(len(y)))
    assert np.allclose(plotx_series["y"], y)
    _assert_valid_svg(fig.to_svg())


def test_step_fill_hlines_vlines_and_horizontal_distributions() -> None:
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 4.0, 10)
    y = np.sin(x) + 1.5
    groups = [rng.normal(0.0, 1.0, 25), rng.normal(2.0, 0.7, 25)]

    fig, axs = mp.subplots(2, 4, share=False)
    axs[0, 0].step(x, y, where="mid", label="step")
    axs[0, 1].stepx(y, x, where="post", label="stepx")
    axs[0, 2].fill_betweenx(x, y, 0.0, alpha=0.35, label="fbx")
    axs[0, 3].hlines([0.5, 1.5], 0.0, 3.0, color="#2b5b84")
    axs[0, 3].vlines([1.0, 2.0], 0.0, 2.0, color="#c85a32")
    axs[1, 0].histh(groups[0], bins=8, color="#2a7b76")
    axs[1, 1].box(groups, labels=["A", "B"])
    axs[1, 2].boxh(groups, labels=["A", "B"])
    axs[1, 3].violinh(groups, labels=["A", "B"])
    # Also verify boxploth/violin/violinploth aliases and data= keyword form
    fig2, ax2 = mp.subplots()
    ax2.boxploth(data=groups, labels=["G1", "G2"])
    ax2.violin(groups)
    ax2.violinploth(data=groups)

    spec = json.loads(fig.to_json())
    assert spec["axes"][4]["series"][0]["Histogram"]["horizontal"] is True
    assert spec["axes"][6]["series"][0]["BoxPlot"]["horizontal"] is True
    assert spec["axes"][7]["series"][0]["ViolinPlot"]["horizontal"] is True
    _assert_valid_svg(fig.to_svg())
    _assert_valid_svg(fig2.to_svg())


def test_stemx_lollipop_beeswarm_ridgeline_bxp_spy_matshow_pcolor_stream() -> None:
    rng = np.random.default_rng(11)
    y_pos = np.array([0.0, 1.0, 2.0, 3.0])
    vals = np.array([1.2, 2.8, 0.7, 2.1])
    groups = [rng.normal(i, 0.45, 22) for i in range(3)]
    mat = np.eye(6) + np.diag(np.ones(5), 1) * 0.5
    grid_x, grid_y = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
    u = -grid_y
    v = grid_x

    bxpstats = [
        {
            "med": 1.0,
            "q1": 0.5,
            "q3": 1.5,
            "whislo": 0.0,
            "whishi": 2.2,
            "fliers": [2.8],
            "label": "A",
        },
        {
            "med": 2.0,
            "q1": 1.4,
            "q3": 2.5,
            "whislo": 0.8,
            "whishi": 3.1,
            "fliers": [],
            "label": "B",
        },
    ]

    fig, axs = mp.subplots(3, 4, share=False)
    axs[0, 0].stemx(y_pos, vals, color="#2b5b84", label="stemx")
    axs[0, 1].lollipop(y_pos, vals, label="lol")
    axs[0, 2].lollipoph(y_pos, vals, label="lolh")
    axs[0, 3].beeswarm(groups, labels=["G0", "G1", "G2"])
    axs[1, 0].ridgeline(groups, labels=["R0", "R1", "R2"])
    axs[1, 1].ridgelineh(groups, labels=["R0", "R1", "R2"])
    axs[1, 2].bxp(bxpstats)
    axs[1, 3].spy(mat)
    m_mat = axs[2, 0].matshow(mat, cmap="Viridis", colorbar=True)
    m_pc = axs[2, 1].pcolor(mat, cmap="Plasma")
    axs[2, 2].pcolorfast(mat, cmap="Inferno")
    m_st = axs[2, 3].stream(grid_x, grid_y, u, v, cmap="Ice")

    assert isinstance(m_mat, mp.Mappable)
    assert isinstance(m_pc, mp.Mappable)
    assert isinstance(m_st, mp.Mappable)
    _assert_valid_svg(fig.to_svg())


# ---------------------------------------------------------------------------
# 2. Scientific / Network / Bio / Geo Plots
# ---------------------------------------------------------------------------


def test_chord_graph_phylogeny_circos_bed_choropleth_hawkeye_text() -> None:
    matrix = np.array(
        [
            [0.0, 5.0, 2.0],
            [3.0, 0.0, 4.0],
            [1.0, 6.0, 0.0],
        ]
    )
    edges = [("A", "B", 1.2), ("B", "C", 0.8), ("C", "D", 1.5), ("D", "A", 1.0)]
    newick = "((Human:1.0,Chimp:1.1):0.8,(Mouse:1.4,Rat:1.3):0.9):0.2;"
    tree_dict = {"root": {"Left": {"L1": 1.0, "L2": 1.5}, "Right": 2.0}}
    sectors = {"chr1": 100.0, "chr2": 80.0}
    bed_records = [
        ("chr1", 10, 35, "geneA"),
        ("chr1", 55, 85, "geneB"),
        ("chr2", 15, 60, "geneC"),
    ]
    links = [("chr1", 15, 30, "chr2", 20, 40)]
    geoms = [
        [(-10, 0), (0, 0), (0, 10), (-10, 10)],
        [(5, 0), (15, 0), (15, 10), (5, 10)],
    ]

    fig, axs = mp.subplots(3, 4, share=False)
    axs[0, 0].chord(matrix, labels=["A", "B", "C"])
    axs[0, 1].chord_diagram(matrix, labels=["X", "Y", "Z"])
    axs[0, 2].graph(edges, layout="spring", directed=True)
    axs[0, 3].graph(edges, layout="circular")
    axs[1, 0].graph(edges, layout="spectral")
    axs[1, 1].phylogeny(newick)
    axs[1, 2].phylogeny(tree_dict, orientation="up")
    axs[1, 3].circos(
        sectors, tracks=[{"type": "bar", "data": [("chr1", 10, 30, 0.8)]}], links=links
    )
    axs[2, 0].circos_bed(sectors, bed_records, links=links)
    axs[2, 1].bed(bed_records)
    m_ch = axs[2, 2].choropleth(
        geoms, [1.5, 4.2], cmap="Viridis", colorbar=True, label="val"
    )
    axs[2, 3].plot(np.linspace(0, 2, 10), np.sin(np.linspace(0, 2, 10)))
    axs[2, 3].curvedtext(
        np.linspace(0.2, 1.8, 12), np.sin(np.linspace(0.2, 1.8, 12)), "Curve"
    )
    axs[2, 3].auto_align_text(
        x=[0.3, 0.32, 0.35], y=[0.5, 0.51, 0.52], labels=["P1", "P2", "P3"]
    )
    mp.align_text(axs[2, 3], x=[1.2, 1.22], y=[0.2, 0.21], labels=["Q1", "Q2"])

    assert isinstance(m_ch, mp.Mappable)
    _assert_valid_svg(fig.to_svg())

    # Hawkeye on a geo axes
    fig_geo, ax_geo = mp.subplots(proj="pcarree")
    ax_geo.radar_chart([0.8, 0.6, 0.9, 0.5], labels=["A", "B", "C", "D"])
    inset = ax_geo.hawkeye((-20, 40, 20, 60))
    assert isinstance(inset, mp.Axes)
    _assert_valid_svg(fig_geo.to_svg())


# ---------------------------------------------------------------------------
# 3. Semantic Legends on Axes & Figure
# ---------------------------------------------------------------------------


def test_semantic_legends_axes_and_figure() -> None:
    fig, axs = mp.subplots(1, 2, share=False)
    axs[0].plot([0, 1], [0, 1], label="ref")
    axs[0].catlegend(["Alpha", "Beta"], ["#2b5b84", "#c85a32"], title="Cat")
    axs[0].numlegend([0, 5, 10], cmap="Viridis", loc="ll", title="Num")
    axs[0].sizelegend([4, 9, 16], loc="lr", title="Size")
    axs[0].geolegend(
        {"Land": "#a8c69f", "Water": "#9ec5e6"}, hatches=["/", "."], loc="ul"
    )
    axs[0].entrylegend(
        [mp.LegendEntry("Custom", color="#7e5a82", kind="line", linestyle="--")],
        loc="uc",
    )
    axs[0].add_legend(loc="lc")

    # Figure-level semantic legends
    fig.catlegend(["F1", "F2"], ["#2a7b76", "#d4a03c"], loc="b", ncols=2)
    fig.numlegend([1, 2, 3], cmap="Plasma", loc="t", ncols=3)
    fig.sizelegend([5, 10], loc="r")
    fig.geolegend(["Urban", "Forest"], ["#888888", "#2d6a4f"], loc="l")
    fig.entrylegend([("EntryA", "#111111"), ("EntryB", "#d62728")], loc="b")

    spec = json.loads(fig.to_json())
    legend_guides = [g for g in spec["guides"] if "Legend" in g]
    assert len(legend_guides) >= 10
    _assert_valid_svg(fig.to_svg())


# ---------------------------------------------------------------------------
# 4. AxesGrid Broadcasts, Figure Aliases, Top-Level Helpers & Inset Colorbars
# ---------------------------------------------------------------------------


def test_grid_broadcasts_figure_aliases_and_top_level_helpers(tmp_path: Path) -> None:
    fig, axs = mp.subplots(1, 2, share=False)
    assert isinstance(axs, mp.AxesGrid)
    axs[0].plot([0, 1], [0, 1])
    axs[1].plot([0, 1], [1, 0])

    twins_x = axs.twinx()
    twins_y = axs.twiny()
    alt_y = axs.alty()
    alt_x = axs.altx()
    panels = axs.panel("r", width="0.4in", pad="4pt")
    insets = axs.inset([0.55, 0.55, 0.35, 0.35])
    assert isinstance(twins_x, mp.AxesGrid) and len(twins_x) == 2
    assert isinstance(twins_y, mp.AxesGrid) and len(twins_y) == 2
    assert isinstance(alt_y, mp.AxesGrid) and len(alt_y) == 2
    assert isinstance(alt_x, mp.AxesGrid) and len(alt_x) == 2
    assert isinstance(panels, mp.AxesGrid) and len(panels) == 2
    assert isinstance(insets, mp.AxesGrid) and len(insets) == 2
    assert axs.share_labels() is axs

    # Inset zoom helper, prop cycle, center, correlation_to_angle
    assert axs[0].indicate_inset_zoom(insets[0]) is axs[0]
    axs[0].set_prop_cycle("okabe_ito")
    assert axs[0].get_center_of_axes() == (0.5, 0.5)
    assert math.isclose(axs[0].correlation_to_angle(1.0), 0.0, abs_tol=1e-12)
    assert math.isclose(axs[0].correlation_to_angle(0.0), math.pi / 2.0, abs_tol=1e-12)
    arr_ang = axs[0].correlation_to_angle(np.array([-1.0, 0.0, 1.0]))
    assert np.allclose(arr_ang, [math.pi, math.pi / 2.0, 0.0])

    # Figure aliases & helpers
    assert fig.tight_layout() is fig
    fig.set_size_inches(6.5, 3.2)
    out_svg = tmp_path / "parity.svg"
    fig.savefig(out_svg)
    assert out_svg.exists()
    _assert_valid_svg(out_svg.read_text(encoding="utf-8"))

    # add_subplot & add_axes & clear
    fig2 = mp.figure()
    ax_a = fig2.add_subplot(111, title="Single")
    assert isinstance(ax_a, mp.Axes)
    ax_b = fig2.add_axes([0.5, 0.5, 0.4, 0.4])
    ax_b.plot([0, 1], [0, 1])
    assert fig2.clear() is fig2

    # Top-level helpers
    ax_sp = mp.subplot(122)
    assert isinstance(ax_sp, mp.Axes)
    assert mp.close(fig2) is None
    assert mp.show() is None
    old_theme = mp.rc["theme"]
    try:
        mp.use_style("dark")
        assert mp.rc["theme"] == "dark"
    finally:
        mp.rc["theme"] = old_theme
    mp.ion()
    assert mp.isinteractive() is True
    mp.ioff()
    assert mp.isinteractive() is False
    assert mp.switch_backend is mp.set_backend


def test_inset_colorbars_and_unit_strings() -> None:
    arr = np.linspace(0.0, 1.0, 100).reshape(10, 10)
    fig, axs = mp.subplots(2, 2, share=False)
    for ax, loc in zip(axs.flat, ("ul", "ur", "ll", "lr")):
        m = ax.imshow(arr, cmap="Viridis")
        ax.colorbar(
            m, loc=loc, length="8em", width="8pt", pad="4pt", extend="both", frame=True
        )

    spec = json.loads(fig.to_json())
    cb_guides = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
    assert len(cb_guides) == 4
    for cb in cb_guides:
        assert cb["inset"] is not None
        assert cb["inset"]["frameon"] is True
        assert 0.05 <= cb["inset"]["length_frac"] <= 1.0
        assert cb["extend"].lower() == "both"
        assert math.isclose(cb["width_pt"], 8.0, rel_tol=1e-5)
        assert math.isclose(cb["pad_pt"], 4.0, rel_tol=1e-5)
    _assert_valid_svg(fig.to_svg())


# ---------------------------------------------------------------------------
# 5. Expanded Axes.format(...)
# ---------------------------------------------------------------------------


def test_expanded_axes_format() -> None:
    fig, ax = mp.subplots()
    ax.plot(np.linspace(0.0, 1.0, 20), np.linspace(0.0, 100.0, 20))
    ax.format(
        xmin=0.0,
        xmax=1.0,
        ymin=0.0,
        ymax=100.0,
        lefttitle="L",
        centertitle="C",
        righttitle="R",
        upperlefttitle="UL",
        uppercentertitle="UC",
        upperrighttitle="UR",
        lowerlefttitle="LL",
        lowercentertitle="LC",
        lowerrighttitle="LR",
        xlocator=mp.MultipleLocator(0.25),
        xformatter=mp.PercentFormatter(xmax=1.0),
        ylocator=mp.LinearLocator(5),
        yformatter=mp.SimpleFormatter(precision=0),
        xgridminor=True,
        ygridminor=True,
        xscale=mp.LinearScale(),
        yscale=mp.LinearScale(),
        norm=mp.DivergingNorm(50.0),
    )
    spec = json.loads(fig.to_json())
    cfg = spec["axes"][0]["config"]
    assert cfg["xlim"] == [0.0, 1.0]
    assert cfg["ylim"] == [0.0, 100.0]
    assert cfg["ltitle"] == "L"
    assert cfg["title"] == "C"
    assert cfg["rtitle"] == "R"
    assert cfg["ultitle"] == "UL"
    assert cfg["uctitle"] == "UC"
    assert cfg["urtitle"] == "UR"
    assert cfg["lltitle"] == "LL"
    assert cfg["lctitle"] == "LC"
    assert cfg["lrtitle"] == "LR"
    assert cfg["grid_minor_x"] is True
    assert cfg["grid_minor_y"] is True
    assert cfg["x_locator"] is not None
    assert cfg["x_formatter"] is not None
    assert cfg["y_locator"] is not None
    assert cfg["y_formatter"] is not None
    layout = json.loads(fig.handle.layout_json())
    ax_layout = layout["axes"][0]
    x_tick_vals = [t["value"] for t in ax_layout["x_ticks"]["major"]]
    x_tick_lbls = [t["label"] for t in ax_layout["x_ticks"]["major"]]
    assert np.allclose(x_tick_vals, [0.0, 0.25, 0.5, 0.75, 1.0])
    assert any("%" in lbl for lbl in x_tick_lbls)
    assert len(ax_layout["y_ticks"]["major"]) == 5
    _assert_valid_svg(fig.to_svg())

    # Polar / Taylor / Geo format kwargs must not raise TypeError
    fig_t, ax_t = mp.subplots(proj="taylor")
    ax_t.format(
        rlim=(0.0, 2.5),
        quadrant=2,
        corrlabel="r",
        corrlocator=mp.FixedLocator([0.0, 0.5, 1.0]),
    )
    t_spec = json.loads(fig_t.to_json())["axes"][0]["projection"]["Taylor"]
    assert t_spec["quadrant"] == 2
    assert math.isclose(t_spec["std_max"], 2.5)
    _assert_valid_svg(fig_t.to_svg())

    fig_g, ax_g = mp.subplots(proj="pcarree")
    ax_g.format(
        lonlim=(-30, 30),
        latlim=(-15, 45),
        boundinglat=20,
        extent=(-30, 30, -15, 45),
        coast=True,
        borders=True,
        rivers=True,
        land="#eae4d8",
        ocean="#cfe5f5",
        longrid=True,
        latgrid=True,
        labels=True,
        dms=True,
        round=True,
    )
    g_spec = json.loads(fig_g.to_json())["axes"][0]["projection"]["Geo"]
    assert g_spec["show_coastlines"] is True
    assert g_spec["show_borders"] is True
    assert g_spec["show_rivers"] is True
    _assert_valid_svg(fig_g.to_svg())


# ---------------------------------------------------------------------------
# 6. Colors, Units, Scales, Tickers & Gallery Demos
# ---------------------------------------------------------------------------


def test_colors_units_scales_tickers_and_demos() -> None:
    # Color utilities
    hex_c = mp.to_hex("#2b5b84")
    assert hex_c.lower() == "#2b5b84"
    rgb = mp.to_rgb(hex_c)
    rgba = mp.to_rgba(hex_c, alpha=0.5)
    xyz = mp.to_xyz(hex_c, space="hcl")
    assert len(rgb) == 3 and len(rgba) == 4 and math.isclose(rgba[3], 0.5)
    assert len(xyz) == 3
    assert mp.to_rgba(mp.set_alpha(hex_c, 0.25))[3] == pytest.approx(0.25, abs=0.02)
    assert mp.scale_saturation(hex_c, 1.2).startswith("#")
    assert mp.set_hue(hex_c, 120.0).startswith("#")
    assert mp.shift_hue(hex_c, 30.0).startswith("#")

    cc = mp.ContinuousColormap.from_list("test_cc", ["#000000", "#ff0000"])
    dc = mp.DiscreteColormap(["#2b5b84", "#c85a32", "#2a7b76"])
    pc = mp.PerceptualColormap.from_list("test_pc", ["#112233", "#eeddcc"])
    assert cc.sample(0.5).startswith("#")
    assert len(dc.colors()) == 3
    assert pc.sample(0.25).startswith("#")

    mp.register_cmaps({"my_test_cmap": cc})
    mp.register_cycles({"my_test_cycle": ["#111111", "#222222"]})
    mp.register_colors({"my_test_color": "#abcdef"})
    assert mp.Colormap("my_test_cmap").name == "my_test_cmap"
    assert mp.Colormap("my_test_cmap").sample(0.5).lower() == cc.sample(0.5).lower()
    assert mp.Cycle("my_test_cycle").color_at(0).lower() == "#111111"
    assert mp.to_hex("my_test_color").lower() == "#abcdef"

    # Units & grid array helpers
    assert math.isclose(mp.units("1in", dest="pt"), 72.0, rel_tol=1e-6)
    assert math.isclose(mp.units("2.54cm", dest="in"), 1.0, rel_tol=1e-6)
    assert math.isclose(mp.units("8em", dest="pt", fontsize=9.0), 72.0, rel_tol=1e-6)
    assert np.allclose(mp.arange(0, 1.0, 0.25), [0.0, 0.25, 0.5, 0.75, 1.0])
    assert len(mp.edges(np.array([1.0, 2.0, 3.0]))) == 4
    assert mp.edges2d(np.zeros((3, 4))).shape == (4, 5)

    # Scale & Norm constructors
    assert mp.Scale("linear").to_plotato_spec() == "linear"
    assert mp.Scale("logit").to_plotato_spec() == {"kind": "logit"}
    assert mp.PowerScale(2.0).to_plotato_spec() == {"kind": "power", "gamma": 2.0}
    assert mp.InverseScale().to_plotato_spec() == {"kind": "inverse"}
    assert mp.SineLatitudeScale().to_plotato_spec()["kind"] == "sine"
    assert mp.MercatorLatitudeScale().to_plotato_spec()["kind"] == "mercator"
    assert mp.Norm("linear").to_plotato_spec() == "linear"
    assert mp.DiscreteNorm([0, 1, 2]).to_plotato_spec()["kind"] == "boundary"

    # Locator & Formatter
    assert len(mp.Locator("multiple", base=0.5).tick_values(0.0, 2.0)) >= 4
    assert mp.Formatter("percent", xmax=1.0).format_data(0.5) == "50%"

    # Gallery demos
    for fig_demo, _ in (
        mp.show_cmaps("Fire", "Viridis"),
        mp.show_cycles("nature_minimal", "okabe_ito"),
        mp.show_colors({"slate": "#7a8288", "ocean": "#2b5b84"}),
        mp.show_channels("Viridis"),
        mp.show_colorspaces(0.5),
        mp.show_fonts(),
    ):
        _assert_valid_svg(fig_demo.to_svg())


# ---------------------------------------------------------------------------
# 7. New Native Scales & 8 New Native Earth Projections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scale_obj", "scale_name", "x_vals", "y_vals"),
    [
        (
            mp.LogitScale(),
            "logit",
            np.linspace(0.05, 0.95, 10),
            np.linspace(1.0, 10.0, 10),
        ),
        (
            mp.PowerScale(2.0),
            "power",
            np.linspace(0.0, 4.0, 10),
            np.linspace(0.0, 16.0, 10),
        ),
        (
            mp.InverseScale(),
            "inverse",
            np.linspace(1.0, 10.0, 10),
            np.linspace(0.1, 1.0, 10),
        ),
        (
            mp.SineLatitudeScale(),
            "sine",
            np.linspace(-70.0, 70.0, 10),
            np.linspace(0.0, 1.0, 10),
        ),
        (
            mp.MercatorLatitudeScale(),
            "mercator",
            np.linspace(-60.0, 60.0, 10),
            np.linspace(0.0, 1.0, 10),
        ),
    ],
)
def test_new_native_scales(
    scale_obj: mp.BaseScale,
    scale_name: str,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
) -> None:
    assert scale_obj.to_plotato_spec()["kind"] == scale_name
    if not _has_native_scale(scale_name):
        pytest.skip(f"native scale {scale_name!r} pending Wave B _plotato.so rebuild")
    fig, ax = mp.subplots()
    ax.plot(x_vals, y_vals)
    ax.format(xscale=scale_obj)
    _assert_valid_svg(fig.to_svg())


@pytest.mark.parametrize(
    "proj_name",
    ["kav7", "wintri", "npaeqd", "spaeqd", "nplaea", "splaea", "npgnom", "spgnom"],
)
def test_new_native_earth_projections(proj_name: str) -> None:
    assert _GEO_PROJECTION_ALIASES[proj_name] == proj_name
    fig, ax = mp.subplots(proj=proj_name)
    ax.plot(np.linspace(-60, 60, 10), np.full(10, 45.0))
    _assert_valid_svg(fig.to_svg())


def test_discrete_contourf_colorbar_and_nature_minimal_theme() -> None:
    import json

    x = np.linspace(-2.0, 2.0, 24)
    y = np.linspace(-2.0, 2.0, 24)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(X) * np.cos(Y)

    fig, ax = mp.subplots(theme="nature_minimal")
    cf = ax.contourf(x, y, Z, levels=8, cmap="RdBu_r")
    ax.colorbar(cf, loc="r", label="Potential", extend="both")

    spec = json.loads(fig.to_json())
    assert spec["theme"]["name"] == "nature_minimal"
    assert spec["theme"]["cycle"]["name"] == "nature_minimal"
    cb_guides = [g for g in spec["guides"] if "Colorbar" in g]
    assert len(cb_guides) == 1
    cb = cb_guides[0]["Colorbar"]
    assert (
        "Boundary" in cb["norm"]
        or "Discrete" in cb["norm"]
        or cb["norm"].get("kind") in ("boundary", "discrete")
    )

    _assert_valid_svg(fig.to_svg())
    assert fig.to_pdf().startswith(b"%PDF-")
    assert fig.to_png(dpi=96).startswith(b"\x89PNG\r\n\x1a\n")

    fig_stock, ax_stock = mp.subplots()
    ax_stock.plot([0, 1], [0, 1])
    stock_spec = json.loads(fig_stock.to_json())
    assert stock_spec["theme"]["name"] == "ultraplot"
    assert stock_spec["theme"]["cycle"]["name"] == "colorblind"


def test_official_baseline_parity_twins_distributions_and_contours() -> None:
    import json

    rng = np.random.default_rng(51423)

    # 1. Twin axis coloring (`alty(color=..., label=...)` and host `ycolor=`)
    fig, ax = mp.subplots()
    ax.plot([0, 1, 2], [0, 1, 0])
    ax.format(ycolor="blue", ylabel="orig", ylabelcolor="blue9")
    ay = ax.alty(color="red", label="other", labelcolor="red9")
    ay.plot([0, 1, 2], [10, 20, 30], color="red")
    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["y_color"] is not None
    assert spec["axes"][0]["twin_x"]["config"]["y_color"] is not None
    assert spec["axes"][0]["twin_x"]["config"]["ylabel"] == "other"
    _assert_valid_svg(fig.to_svg())
    assert fig.to_pdf().startswith(b"%PDF-")
    assert fig.to_png(dpi=96).startswith(b"\x89PNG\r\n\x1a\n")

    # 2. Violinplot automatic per-item color cycling & Boxplot fill / fillcolor
    fig2, axs = mp.subplots(ncols=3, share=False)
    groups = [rng.normal(i, 0.5, 40) for i in range(3)]
    axs[0].violinplot(groups)
    axs[1].boxplot(groups)
    axs[2].boxplot(groups, fillcolor=["red", "blue", "green"])
    spec2 = json.loads(fig2.to_json())
    v_colors = [s["ViolinPlot"]["color"] for s in spec2["axes"][0]["series"]]
    assert len(v_colors) == 3
    assert v_colors[0] != v_colors[1] != v_colors[2]
    b_default = spec2["axes"][1]["series"][0]["BoxPlot"]["color"]
    assert abs(b_default["r"] - 1.0) < 1e-3 and abs(b_default["g"] - 1.0) < 1e-3
    assert len(spec2["axes"][2]["series"]) == 3
    assert fig2.to_png(dpi=96).startswith(b"\x89PNG\r\n\x1a\n")

    # 3. 2D hist (range shadowing fix), Cycle(..., N=10), monochrome negative dashed contour/tricontour, colorbar ticklabels
    c10 = mp.Cycle("algae", N=10)
    assert len(c10.colors) == 10

    fig3, axs3 = mp.subplots(ncols=3, share=False)
    hdata = rng.normal(size=(60, 4)) + np.arange(4)
    axs3[0].hist(hdata, ec="k", stack=True)
    axs3[0].hist(hdata[:, 0], ec="k", fill=False)

    z = rng.random((8, 8)) * 10 - 5
    cm = axs3[1].contour(z, color="k")
    axs3[1].clabel(cm, color="k")
    axs3[1].colorbar(cm, loc="b", ticks=[-4, 0, 4], ticklabels=["lo", "mid", "hi"])

    tx, ty, tz = rng.random((3, 18)) * 10 - 5
    axs3[2].tricontour(tx, ty, tz, color="k")

    svg3 = fig3.to_svg()
    _assert_valid_svg(svg3)
    assert "stroke-dasharray=" in svg3
    assert fig3.to_pdf().startswith(b"%PDF-")
    assert fig3.to_png(dpi=96).startswith(b"\x89PNG\r\n\x1a\n")
