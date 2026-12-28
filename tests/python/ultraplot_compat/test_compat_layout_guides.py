"""UltraPlot-compatible figure, layout, axes, format, colorbar, legend, and text tests for Plotato."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import plotato as uplt
from plotato import GridSpec, LegendEntry, SubplotGrid


def _assert_nonblank_png(fig: uplt.Figure, dpi: float = 72.0) -> bytes:
    """Render to PNG and RGBA and assert valid PNG header plus non-uniform pixel content."""
    png = fig.to_png(dpi=dpi)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 200
    rgba = fig.to_rgba(dpi=dpi)
    assert rgba.ndim == 3 and rgba.shape[2] == 4
    assert rgba.shape[0] > 20 and rgba.shape[1] > 20
    # Ensure rendered canvas is not completely uniform (blank)
    rgb = rgba[:, :, :3]
    assert int(np.ptp(rgb)) > 10
    return png


def _layout(fig: uplt.Figure) -> dict:
    return json.loads(fig.layout_json())


def _spec(fig: uplt.Figure) -> dict:
    return json.loads(fig.to_json())


# ---------------------------------------------------------------------------
# 1. figure() & subplots(): mosaics, sizing, spacing, sharing, GridSpec
# ---------------------------------------------------------------------------


def test_mosaic_1d_2d_int_and_string() -> None:
    # 1D mosaic array
    fig1, axs1 = uplt.subplots(array=[1, 1, 2], refwidth=1.5)
    assert isinstance(axs1, SubplotGrid)
    assert len(axs1) == 2
    assert axs1.shape == (1, 3)
    assert axs1[0, 0] is axs1[0, 1]
    assert axs1[0, 2] is axs1[1]
    lay1 = _layout(fig1)
    assert (
        lay1["axes"][0]["plot_box"]["width"]
        > lay1["axes"][1]["plot_box"]["width"] * 1.8
    )

    # 2D int mosaic with empty slot 0
    fig2, axs2 = uplt.subplots(array=[[1, 0, 2], [3, 3, 2]])
    assert len(axs2) == 3
    assert axs2[0, 0] is axs2[0]
    assert axs2[0, 2] is axs2[1]
    assert axs2[1, 2] is axs2[1]
    assert axs2[1, 0] is axs2[2]
    assert axs2[1, 1] is axs2[2]
    with pytest.raises(IndexError):
        _ = axs2[0, 1]

    # 2D string mosaic
    fig3, axs3 = uplt.subplots(array=[["A", "A", "B"], ["C", "D", "B"]])
    assert len(axs3) == 4
    assert axs3[0, 0] is axs3[0, 1]
    assert axs3[0, 2] is axs3[1, 2]
    axs3.plot([0, 1], [0, 1])
    _assert_nonblank_png(fig3)

    # Non-rectangular mosaic raises ValueError
    with pytest.raises(ValueError, match="contiguous rectangle"):
        uplt.subplots(array=[[1, 2], [2, 1]])


def test_uneven_spans_geometry() -> None:
    fig, axs = uplt.subplots(
        array=[[2, 1, 4], [2, 3, 5]],
        refnum=2,
        refwidth=1.4,
        span=False,
    )
    assert len(axs) == 5
    lay = _layout(fig)
    boxes = {a["axes_id"]: a["plot_box"] for a in lay["axes"]}
    # Subplot id=2 at (0, 0) spans 2 rows vertically; id=1 at (0, 1) is 1x1
    pb_span = boxes[axs[0, 0]._id]
    pb_single = boxes[axs[0, 1]._id]
    assert pb_span["height"] > pb_single["height"] * 1.8
    axs.plot([0, 1, 2], [0, 1, 0.5])
    _assert_nonblank_png(fig)


@pytest.mark.parametrize(
    "refwidth,kwargs,setup_fn,ref",
    [
        (1.5, {"ncols": 2}, None, None),
        (
            1.5,
            {"array": [[1, 1, 2, 2], [0, 3, 3, 0]]},
            lambda axs: axs[1].panel_axes("left"),
            3,
        ),
        (
            2.0,
            {"array": [[1, 1, 2], [3, 4, 5], [3, 4, 6]], "hratios": (2, 1, 1)},
            lambda axs: (
                axs[2].panel_axes("right", width=0.5),
                axs[0].panel_axes("bottom", width=0.5),
                axs[3].panel_axes("left", width=0.5),
            ),
            None,
        ),
    ],
)
def test_ref_refnum_refwidth_auto_layout(refwidth, kwargs, setup_fn, ref) -> None:
    kw = dict(kwargs)
    kw["refwidth"] = refwidth
    if ref is not None:
        kw["ref"] = ref
    fig, axs = uplt.subplots(**kw)
    if setup_fn is not None:
        setup_fn(axs)
    fig.auto_layout()
    actual_w, _ = axs[fig._refnum - 1]._get_size_inches()
    assert actual_w == pytest.approx(refwidth, rel=1e-3)
    _assert_nonblank_png(fig)


def test_wratios_and_hratios() -> None:
    fig, axs = uplt.subplots(
        nrows=2,
        ncols=3,
        wratios=(1.0, 2.5, 1.0),
        hratios=(2.0, 1.0),
        share=False,
    )
    assert fig.gridspec.wratios == [1.0, 2.5, 1.0]
    assert fig.gridspec.hratios == [2.0, 1.0]
    lay = _layout(fig)
    pbs = [a["plot_box"] for a in lay["axes"]]
    # Top row columns: col 1 width is ~2.5x col 0 width
    assert pbs[1]["width"] == pytest.approx(2.5 * pbs[0]["width"], rel=0.05)
    assert pbs[2]["width"] == pytest.approx(pbs[0]["width"], rel=0.05)
    # Row 0 height is ~2.0x row 1 height
    assert pbs[0]["height"] == pytest.approx(2.0 * pbs[3]["height"], rel=0.05)
    _assert_nonblank_png(fig)


def test_spacing_wspace_hspace_space_and_pads() -> None:
    fig_tight, axs_tight = uplt.subplots(
        nrows=2, ncols=2, outerpad="4pt", innerpad="4pt", panelpad="2pt"
    )
    axs_tight[0].panel("r", width="0.3in")

    fig_loose, axs_loose = uplt.subplots(
        nrows=2, ncols=2, outerpad="28pt", innerpad="36pt", panelpad="18pt"
    )
    axs_loose[0].panel("r", width="0.3in")

    lt = _layout(fig_tight)["axes"]
    ll = _layout(fig_loose)["axes"]

    # outerpad shifts outer left margin
    assert ll[0]["plot_box"]["x"] > lt[0]["plot_box"]["x"] + 15.0
    # innerpad enlarges both column and row gaps
    gap_x_tight = lt[1]["plot_box"]["x"] - (
        lt[0]["plot_box"]["x"] + lt[0]["plot_box"]["width"]
    )
    gap_x_loose = ll[1]["plot_box"]["x"] - (
        ll[0]["plot_box"]["x"] + ll[0]["plot_box"]["width"]
    )
    assert gap_x_loose > gap_x_tight + 20.0

    gap_y_tight = lt[2]["plot_box"]["y"] - (
        lt[0]["plot_box"]["y"] + lt[0]["plot_box"]["height"]
    )
    gap_y_loose = ll[2]["plot_box"]["y"] - (
        ll[0]["plot_box"]["y"] + ll[0]["plot_box"]["height"]
    )
    assert gap_y_loose > gap_y_tight + 20.0

    # panelpad increases panel-to-parent gap (while preserving minimum tick-clearance)
    pgap_tight = lt[0]["panels"][0]["axes"]["plot_box"]["x"] - (
        lt[0]["plot_box"]["x"] + lt[0]["plot_box"]["width"]
    )
    pgap_loose = ll[0]["panels"][0]["axes"]["plot_box"]["x"] - (
        ll[0]["plot_box"]["x"] + ll[0]["plot_box"]["width"]
    )
    assert pgap_tight >= 2.0
    assert pgap_loose == pytest.approx(18.0, abs=0.5)
    assert pgap_loose > pgap_tight + 6.0

    # space= / wspace= / hspace= on figure
    fig_sp, _ = uplt.subplots(nrows=2, ncols=2, wspace="12pt", hspace="24pt")
    gs = fig_sp.gridspec
    assert gs.wspace == "12.0pt"
    assert gs.hspace == "24.0pt"


def test_span_spanx_spany_labels() -> None:
    fig_both, axs_both = uplt.subplots(2, 2, span=True, share="labs")
    axs_both.format(xlabel="Shared X", ylabel="Shared Y")
    lay_both = _layout(fig_both)
    span_texts = [s["text"] for s in lay_both["span_labels"]]
    assert "Shared X" in span_texts
    assert "Shared Y" in span_texts

    fig_xonly, axs_xonly = uplt.subplots(2, 2, spanx=True, spany=False, share="labs")
    axs_xonly.format(xlabel="Only X Span", ylabel="Local Y")
    lay_xonly = _layout(fig_xonly)
    span_texts_x = [s["text"] for s in lay_xonly["span_labels"]]
    assert span_texts_x == ["Only X Span"]
    assert lay_xonly["axes"][0]["ylabel"]["text"] == "Local Y"

    fig_none, axs_none = uplt.subplots(2, 2, span=False, share=0)
    axs_none.format(xlabel="Per X", ylabel="Per Y")
    lay_none = _layout(fig_none)
    assert lay_none["span_labels"] == []
    assert all(
        a["xlabel"]["text"] == "Per X" and a["ylabel"]["text"] == "Per Y"
        for a in lay_none["axes"]
    )
    _assert_nonblank_png(fig_both)


def test_align_labels_with_panel_and_large_ticks() -> None:
    fig, axs = uplt.subplots(
        [[2, 1, 4], [2, 3, 5]],
        refnum=2,
        refwidth=1.5,
        align=1,
        span=0,
    )
    fig.format(xlabel="xlabel", ylabel="ylabel", abc="A.", abcloc="ul")
    axs[0].set_ylim(10000, 20000)
    pax = axs[-1].panel_axes("bottom", share=False)
    pax.plot([0, 1], [0, 5])
    assert fig._layout_options["align"] is True
    lay = _layout(fig)
    assert len(lay["axes"]) == 5
    assert len(lay["axes"][-1]["panels"]) == 1
    _assert_nonblank_png(fig)


@pytest.mark.parametrize(
    "share,expected_pair,expect_inner_x_vis,expect_inner_y_vis,expect_global_lims",
    [
        (0, (0, 0), True, True, False),
        (1, (1, 1), True, True, False),
        ("labs", (1, 1), True, True, False),
        (2, (2, 2), True, True, False),
        ("lims", (2, 2), True, True, False),
        (3, (3, 3), False, False, False),
        (4, (4, 4), False, False, True),
    ],
)
def test_five_level_axis_sharing(
    share,
    expected_pair,
    expect_inner_x_vis,
    expect_inner_y_vis,
    expect_global_lims,
) -> None:
    fig, axs = uplt.subplots(nrows=2, ncols=2, share=share)
    axs[0, 0].plot([0, 10], [0, 10])
    axs[1, 1].plot([0, 100], [0, 100])
    axs.format(xlabel="X", ylabel="Y")

    assert fig.get_axis_sharing() == expected_pair
    lay = _layout(fig)
    ax0, ax1, ax2, ax3 = lay["axes"]
    assert ax0["show_x_ticklabels"] is expect_inner_x_vis
    assert ax1["show_y_ticklabels"] is expect_inner_y_vis
    assert ax2["show_x_ticklabels"] is True
    assert ax2["show_y_ticklabels"] is True

    if expect_global_lims:
        assert ax0["x_bounds"] == ax3["x_bounds"]
        assert ax0["y_bounds"] == ax3["y_bounds"]
    elif expected_pair[0] >= 2:
        # Column-shared X, row-shared Y
        assert ax0["x_bounds"] == ax2["x_bounds"]
        assert ax1["x_bounds"] == ax3["x_bounds"]
        assert ax0["y_bounds"] == ax1["y_bounds"]
        assert ax2["y_bounds"] == ax3["y_bounds"]
        assert ax0["x_bounds"] != ax1["x_bounds"]
    else:
        assert ax0["x_bounds"] != ax2["x_bounds"]


def test_get_and_set_axis_sharing() -> None:
    fig, axs = uplt.subplots(nrows=2, ncols=2, share=True)
    assert fig.get_axis_sharing() == (3, 3)

    fig.set_axis_sharing(2, which="x")
    fig.set_axis_sharing("labs", which="y")
    assert fig.get_axis_sharing() == (2, 1)

    fig.set_axis_sharing(4, which="both")
    assert fig.get_axis_sharing() == (4, 4)

    with pytest.raises(ValueError, match="which"):
        fig.set_axis_sharing(1, which="z")


def test_subplotgrid_format_indexing_and_properties() -> None:
    fig, axs = uplt.subplots(nrows=2, ncols=2, share=False)
    assert isinstance(axs, SubplotGrid)
    assert axs.figure is fig
    assert axs.gridspec == fig.gridspec
    assert axs.shape == (2, 2)
    assert len(axs.flat) == 4

    # Flat & slice & list indexing
    assert axs[0] is axs[0, 0]
    assert axs[3] is axs[1, 1]
    sub_slice = axs[0:2]
    assert isinstance(sub_slice, SubplotGrid) and len(sub_slice) == 2
    sub_list = axs[[0, 3]]
    assert isinstance(sub_list, SubplotGrid) and len(sub_list) == 2
    assert sub_list[0] is axs[0] and sub_list[1] is axs[3]

    # Grid broadcasting & 1-based dict overrides
    axs.plot([0, 1, 2], [0, 1, 4])
    axs.format(
        title={1: "T1", 2: "T2", 3: "T3", 4: "T4"},
        suptitle="Grid Demo",
    )
    assert [ax.get_title() for ax in axs] == ["T1", "T2", "T3", "T4"]
    _assert_nonblank_png(fig)


def test_gridspec_iteration_copy_and_fig_subplot() -> None:
    gs = GridSpec(2, 2, wratios=[1.5, 1.0], wspace="10pt", hspace="8pt")
    specs = list(gs)
    assert len(specs) == 4
    assert specs[0].to_grid_span() == (0, 1, 0, 1)
    assert gs[0, :].to_grid_span() == (0, 1, 0, 2)
    assert gs[1].to_grid_span() == (0, 1, 1, 2)

    gs_copy = gs.copy(left="12pt", wspace="0pt")
    assert gs_copy.wspace == "0pt"
    assert gs_copy.left == "12pt"
    assert gs.wspace == "10pt"

    fig = uplt.figure()
    axs = fig.add_subplots(gs_copy)
    assert len(axs) == 4
    ax2 = fig.subplot(2, proj="polar")
    assert ax2 is axs[0, 1]
    assert _spec(fig)["axes"][1]["projection"] == "Polar"
    axs[0, 0].plot([0, 1], [0, 1])
    axs[0, 1].plot([0, np.pi], [0.5, 1.0])
    _assert_nonblank_png(fig)


def test_suptitle_and_superlabels() -> None:
    fig, axs = uplt.subplots(
        nrows=2,
        ncols=2,
        leftlabels=["Row 1", "Row 2"],
        rightlabels=["R1", "R2"],
        toplabels=["Col A", "Col B"],
        bottomlabels=["Bot A", "Bot B"],
    )
    fig.suptitle("Main Figure Title", va="bottom")
    axs.plot([0, 1], [0, 1])

    spec = _spec(fig)
    assert spec["suptitle"] == "Main Figure Title"
    assert spec["grid"]["left_labels"] == ["Row 1", "Row 2"]
    assert spec["grid"]["right_labels"] == ["R1", "R2"]
    assert spec["grid"]["top_labels"] == ["Col A", "Col B"]
    assert spec["grid"]["bottom_labels"] == ["Bot A", "Bot B"]

    lay = _layout(fig)
    assert lay["suptitle"]["text"] == "Main Figure Title"
    svg = fig.to_svg()
    for lbl in ("Main Figure Title", "Row 1", "R2", "Col A", "Bot B"):
        assert lbl in svg
    _assert_nonblank_png(fig)


# ---------------------------------------------------------------------------
# 2. Axes.format() & Proxies
# ---------------------------------------------------------------------------


def test_format_xlim_ylim_and_bounds() -> None:
    fig, ax = uplt.subplots()
    ax.plot([-5, 15], [-2, 12])
    ax.format(xlim=(-10, 15), ylim=(-5, 15), xbounds=(0, 10), ybounds=(0, 10))
    assert ax.get_xlim() == (-10.0, 15.0)
    assert ax.get_ylim() == (-5.0, 15.0)

    lay = _layout(fig)["axes"][0]
    assert lay["x_bounds"] == [-10.0, 15.0]
    assert lay["y_bounds"] == [-5.0, 15.0]
    assert lay["spine_x_bounds"] == [0.0, 10.0]
    assert lay["spine_y_bounds"] == [0.0, 10.0]

    # Partial updates via xmin/xmax/ymin/ymax
    ax.format(xmin=-2.0, ymax=8.0)
    assert ax.get_xlim() == (-2.0, 15.0)
    assert ax.get_ylim() == (-5.0, 8.0)
    _assert_nonblank_png(fig)


def test_format_spine_tick_and_ticklabel_locations() -> None:
    fig, ax = uplt.subplots()
    ax.plot([-2, 2], [-2, 2])
    ax.format(
        xloc="top",
        yloc="right",
        xspineloc="zero",
        yspineloc="center",
        xtickloc="top",
        ytickloc="right",
        xticklabelloc="top",
        yticklabelloc="right",
    )
    lay = _layout(fig)["axes"][0]
    assert lay["x_spine_loc"] == "zero"
    assert lay["y_spine_loc"] == "center"
    assert lay["x_tick_loc"] == "Top"
    assert lay["y_tick_loc"] == "Right"
    assert ax._is_ticklabel_on("top") is True
    assert ax._is_ticklabel_on("right") is True

    fig2, ax2 = uplt.subplots()
    ax2.format(xticklabelloc="neither", yticklabelloc="none")
    assert ax2._is_ticklabel_on("bottom") is False
    assert ax2._is_ticklabel_on("left") is False
    _assert_nonblank_png(fig)


@pytest.mark.parametrize("val", [5, 5.0, "1em", "10pt", "2px"])
@pytest.mark.parametrize("kw", ["xticklen", "yticklen", "xtickwidth", "ytickwidth"])
def test_format_ticklen_and_tickwidth_units(kw, val) -> None:
    fig, ax = uplt.subplots()
    ax.format(**{kw: val})
    lay = _layout(fig)["axes"][0]
    key_map = {
        "xticklen": "xtick_len_pt",
        "yticklen": "ytick_len_pt",
        "xtickwidth": "xtick_width_pt",
        "ytickwidth": "ytick_width_pt",
    }
    assert lay[key_map[kw]] > 0.0


def test_format_ticklen_ratios_and_invalid_type() -> None:
    fig, ax = uplt.subplots()
    ax.format(xticklen=20.0, yticklen=40.0, xtickwidth=2.0, ytickwidth="4pt")
    ax.format(xticklenratio=0.5, yticklenratio=0.25, xtickwidthratio=0.5)
    lay = _layout(fig)["axes"][0]
    # In UltraPlot, ticklenratio / tickwidthratio scale minor-to-major ticks while keeping major values intact
    assert lay["xtick_len_pt"] == pytest.approx(20.0)
    assert lay["ytick_len_pt"] == pytest.approx(40.0)
    assert ax._format_meta["xticklenratio"] == pytest.approx(0.5)
    assert ax._format_meta["yticklenratio"] == pytest.approx(0.25)
    assert lay["xtick_width_pt"] == pytest.approx(2.0)
    assert lay["ytick_width_pt"] == pytest.approx(4.0)
    assert ax._format_meta["xtickwidthratio"] == pytest.approx(0.5)

    with pytest.raises((TypeError, ValueError)):
        ax.format(xticklen=object())


def test_format_grid_and_gridminor() -> None:
    fig, axs = uplt.subplots(ncols=2, share=False)
    axs[0].plot([0, 10], [0, 10])
    axs[0].format(grid=True, xgridminor=True, ygridminor=False)
    axs[1].plot([0, 10], [0, 10])
    axs[1].format(gridminor=True)

    lay = _layout(fig)["axes"]
    assert lay[0]["grid_minor_x"] is True
    assert lay[0]["grid_minor_y"] is False
    assert lay[1]["grid_minor_x"] is True
    assert lay[1]["grid_minor_y"] is True
    assert len(lay[0]["x_ticks"]["minor"]) > 0
    _assert_nonblank_png(fig)


def test_format_colors_opencolor_and_xkcd() -> None:
    fig, ax = uplt.subplots()
    ax.plot([0, 1, 2], [1, 2, 0], color="xkcd:sky blue")
    ax.format(
        fc="blue2",
        xcolor="xkcd:crimson",
        ycolor="green7",
        labelcolor="gray8",
    )
    cfg = _spec(fig)["axes"][0]["config"]
    assert cfg["facecolor"] is not None
    # OpenColor blue2 has dominant blue channel
    assert cfg["facecolor"]["b"] > cfg["facecolor"]["r"]
    # xkcd:crimson has dominant red channel
    assert cfg["x_color"]["r"] > cfg["x_color"]["b"]
    # green7 has dominant green channel
    assert cfg["y_color"]["g"] > cfg["y_color"]["r"]
    _assert_nonblank_png(fig)


def test_format_title_loc_pad_border_bbox() -> None:
    fig, axs = uplt.subplots(ncols=2, share=False)
    axs[0].format(
        title="Outer Left",
        titleloc="left",
        titlepad="14pt",
        titleborder=True,
        titlebbox=True,
    )
    axs[1].format(
        title="Inner UL",
        titleloc="upper left",
        titleborder=False,
        titlebbox=True,
    )
    lay0, lay1 = _layout(fig)["axes"]
    assert lay0["title"]["text"] == "Outer Left"
    assert lay0["title"]["align"] == "Left"
    assert lay0["title_border"] is True
    assert lay0["title_bbox"] is True

    assert lay1["title"] is None
    assert any(t["text"] == "Inner UL" for t in lay1["extra_titles"])
    assert lay1["title_border"] is False
    assert lay1["title_bbox"] is True
    _assert_nonblank_png(fig)


def test_format_nine_title_positions() -> None:
    fig, ax = uplt.subplots()
    ax.plot([0, 1], [0, 1])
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
    )
    assert ax.get_title() == "Center"
    assert ax.get_title("l") == "Left"
    assert ax.get_title("r") == "Right"

    lay = _layout(fig)["axes"][0]
    assert lay["title"]["text"] == "Center"
    extra = [t["text"] for t in lay["extra_titles"]]
    assert set(extra) == {"Left", "Right", "UL", "UC", "UR", "LL", "LC", "LR"}
    _assert_nonblank_png(fig)


def test_format_abc_loc_pad_border_bbox() -> None:
    fig, axs = uplt.subplots(ncols=2)
    axs.format(abc="A.", abcloc="ul")
    for ax in axs:
        ax.format(abcpad="10pt", abcborder=True, abcbbox=True)
    lay = _layout(fig)["axes"]
    assert lay[0]["abc_label"]["text"] == "A."
    assert lay[1]["abc_label"]["text"] == "B."
    assert lay[0]["abc_border"] is True
    assert lay[0]["abc_bbox"] is True

    axs[0].format(abcborder=False)
    assert _layout(fig)["axes"][0]["abc_border"] is False
    _assert_nonblank_png(fig)


def test_axes_tick_params_proxy() -> None:
    fig, ax = uplt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        color="navy",
        labelsize=10,
        labelcolor="darkred",
        labelrotation=25,
        length=6,
        width=1.4,
        top=True,
        bottom=False,
        left=False,
        right=True,
    )
    cfg = _spec(fig)["axes"][0]["config"]
    assert cfg["tick_dir_x"] == "In"
    assert cfg["tick_dir_y"] == "In"
    assert cfg["x_tick_loc"] == "Top"
    assert cfg["y_tick_loc"] == "Right"
    assert cfg["tick_label_size_x"] == 10.0
    assert cfg["tick_rotation_x"] == 25.0
    assert cfg["xtick_len_pt"] == 6.0
    assert cfg["xtick_width_pt"] == 1.4

    with pytest.raises(ValueError, match="axis"):
        ax.tick_params(axis="z")
    with pytest.raises(ValueError, match="which"):
        ax.tick_params(which="invalid")
    _assert_nonblank_png(fig)


def test_axes_spines_visibility_proxy() -> None:
    fig, ax = uplt.subplots()
    ax.plot([0, 1], [0, 1])
    assert all(ax.spines[s].get_visible() for s in ("top", "bottom", "left", "right"))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    assert ax.spines["top"].get_visible() is False
    assert ax.spines["right"].get_visible() is False
    assert ax.spines["bottom"].get_visible() is True
    assert ax.spines["left"].get_visible() is True

    ax.format(spines="none")
    cfg = _spec(fig)["axes"][0]["config"]
    assert cfg["spines"] == {
        "top": False,
        "bottom": False,
        "left": False,
        "right": False,
    }
    ax.format(spines="all")
    assert _spec(fig)["axes"][0]["config"]["spines"] == {
        "top": True,
        "bottom": True,
        "left": True,
        "right": True,
    }
    _assert_nonblank_png(fig)


def test_axes_public_getters() -> None:
    fig, ax = uplt.subplots()
    ax.plot([0, 5], [10, 20])
    ax.set_title("My Title")
    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_xlim(-1.0, 6.0)
    ax.set_ylim(5.0, 25.0)
    ax.format(ltitle="Left T", rtitle="Right T")

    assert ax.get_title() == "My Title"
    assert ax.get_title("l") == "Left T"
    assert ax.get_title("r") == "Right T"
    assert ax.get_xlabel() == "X Axis"
    assert ax.get_ylabel() == "Y Axis"
    assert ax.get_xlim() == (-1.0, 6.0)
    assert ax.get_ylim() == (5.0, 25.0)
    assert len(ax.get_xticks()) >= 2
    assert len(ax.get_yticks()) >= 2
    assert len(ax.get_xticklabels()) >= 2
    assert len(ax.get_yticklabels()) >= 2


# ---------------------------------------------------------------------------
# 3. Panels, Twins, Duals, Insets
# ---------------------------------------------------------------------------


def test_stacked_panels_and_independent_limits() -> None:
    fig, ax = uplt.subplots()
    ax.plot([0, 10], [0, 10])
    ax.format(xlim=(0, 10), ylim=(0, 10))

    p1 = ax.panel("r", width="0.4in", share=False)
    p2 = ax.panel_axes("right", width="0.4in", share=False)
    p1.plot([0, 1], [100, 200])
    p1.format(ylim=(100, 200), ylabel="P1")
    p2.plot([0, 1], [-5, 5])
    p2.format(ylim=(-5, 5), ylabel="P2")

    lay = _layout(fig)["axes"][0]
    panels = lay["panels"]
    assert len(panels) == 2
    assert panels[0]["side"] == "Right"
    assert panels[1]["side"] == "Right"
    # Second stacked panel sits strictly to the right of the first
    pb1 = panels[0]["axes"]["plot_box"]
    pb2 = panels[1]["axes"]["plot_box"]
    assert pb2["x"] > pb1["x"] + pb1["width"]
    assert panels[0]["axes"]["y_bounds"] == [100.0, 200.0]
    assert panels[1]["axes"]["y_bounds"] == [-5.0, 5.0]
    assert lay["y_bounds"] == [0.0, 10.0]
    _assert_nonblank_png(fig)


@pytest.mark.parametrize("kind", ("inset", "panel", "alternate"))
def test_auxiliary_axes_format_preserves_figure_sharing(kind: str) -> None:
    fig, axs = uplt.subplots(nrows=2, share=True)
    if kind == "inset":
        aux = axs[0].inset_axes((0.2, 0.2, 0.4, 0.4))
    elif kind == "panel":
        aux = axs[0].panel_axes("right")
    else:
        aux = axs[0].altx()

    before = fig.get_axis_sharing()
    aux.format(xlim=(-1, 0), ylim=(-2, 0), xlabel="local", ylabel="local")
    assert fig.get_axis_sharing() == before


def test_twinx_twiny_altx_alty_with_colors() -> None:
    fig, ax = uplt.subplots()
    x = np.linspace(0, 10, 30)
    ax.plot(x, np.sin(x), color="black")

    ax_ry = ax.alty(color="red6", ylabel="Right Y", lim=(-2.0, 2.0))
    ax_ry.plot(x, np.cos(x), color="red6")

    ax_tx = ax.altx(xcolor="blue6", xlabel="Top X", lim=(0.0, 100.0))
    ax_tx.plot(x * 10.0, np.sin(x), color="blue6")

    ax_ty2 = ax.twinx(ycolor="green6")
    assert ax_ty2 is not None
    ax_tx2 = ax.twiny(color="orange6")
    assert ax_tx2 is not None

    lay = _layout(fig)["axes"][0]
    assert lay["twin_x"] is not None
    assert lay["twin_y"] is not None
    svg = fig.to_svg()
    assert "Right Y" in svg and "Top X" in svg
    _assert_nonblank_png(fig)


def test_dualx_and_dualy_transforms_and_log() -> None:
    fig, ax = uplt.subplots()
    x = np.linspace(1.0, 10.0, 25)
    ax.plot(x, x * 2.0)
    ax.format(xscale="log", xlim=(0.1, 10.0), ylim=(0.0, 20.0))

    ax.dualx("top", functions=(lambda v: 1.0 / v, lambda v: 1.0 / v), label="1/x")
    ax.dualy(
        "right",
        functions=(lambda v: v * 1.8 + 32.0, lambda v: (v - 32.0) / 1.8),
        label="F",
    )

    lay = _layout(fig)["axes"][0]
    sec = lay["secondary_axes"]
    assert len(sec) == 2
    assert sec[0]["side"] == "Top"
    assert sec[0]["label"]["text"] == "1/x"
    assert len(sec[0]["ticks"]) >= 3
    assert all(math.isfinite(float(t[0])) for t in sec[0]["ticks"])
    assert sec[1]["side"] == "Right"
    assert sec[1]["label"]["text"] == "F"

    with pytest.raises(ValueError, match="location"):
        ax.dualx("left")
    with pytest.raises(ValueError, match="location"):
        ax.dualy("top")
    _assert_nonblank_png(fig)


def test_inset_axes_zoom_kw_and_transform() -> None:
    fig, ax = uplt.subplots()
    x = np.linspace(0, 10, 40)
    ax.plot(x, np.sin(x))
    ax.format(xlim=(0, 10), ylim=(-2, 2))

    ix_axes = ax.inset_axes(
        [0.55, 0.55, 0.35, 0.35],
        transform="axes",
        zoom_kw={"ec": "red6", "lw": 2.0, "ls": "--", "fc": "yellow2", "alpha": 0.35},
    )
    ix_axes.plot(x[:10], np.sin(x[:10]))

    ix_data = ax.inset_axes(([1.0, -1.0, 3.0, 2.0], "data"), zoom=False)
    ix_data.plot(x[:10], np.cos(x[:10]))

    lay = _layout(fig)["axes"][0]
    parent_pb = lay["plot_box"]
    insets = lay["insets"]
    assert len(insets) == 2
    assert insets[0]["axes"]["plot_box"]["width"] == pytest.approx(
        0.35 * parent_pb["width"], rel=0.02
    )
    assert insets[0]["indicator_rect"] is not None
    assert len(insets[0]["connectors"]) > 0
    # Data transform: width 3.0 out of xlim span 10.0 -> 0.3 * parent width
    assert insets[1]["axes"]["plot_box"]["width"] == pytest.approx(
        0.30 * parent_pb["width"], rel=0.02
    )
    assert insets[1]["indicator_rect"] is None
    _assert_nonblank_png(fig)


def test_subplotgrid_broadcasts_for_panels_twins_and_insets() -> None:
    fig, axs = uplt.subplots(ncols=2, share=False)
    axs.plot([0, 1], [0, 1])
    for method in ("twinx", "twiny", "altx", "alty", "panel"):
        res = getattr(axs, method)()
        assert isinstance(res, SubplotGrid)
        assert len(res) == 2
    ins = axs.inset([0.6, 0.6, 0.3, 0.3])
    assert isinstance(ins, SubplotGrid) and len(ins) == 2
    _assert_nonblank_png(fig)


# ---------------------------------------------------------------------------
# 4. Colorbars, Legends, Semantic Legends, Text
# ---------------------------------------------------------------------------


def test_colorbar_outer_spanning_stacked_and_inset() -> None:
    fig, axs = uplt.subplots(nrows=2, ncols=2, share=False)
    z = np.arange(16, dtype=float).reshape(4, 4)
    m0 = axs[0, 0].pcolormesh(z, cmap="Viridis")
    m1 = axs[0, 1].pcolormesh(z, cmap="Plasma")
    axs[1, 0].pcolormesh(z, cmap="Fire")
    axs[1, 1].pcolormesh(z, cmap="Ice")

    # Stacked right colorbars on axs[0, 0]
    axs[0, 0].colorbar(m0, loc="r", label="inner_r")
    axs[0, 0].colorbar(m0, loc="r", label="outer_r")
    # Inset colorbar on axs[0, 1]
    axs[0, 1].colorbar(m1, loc="ur", label="inset_cb", frame=True)
    # Spanning bottom colorbar on figure
    fig.colorbar(m0, loc="b", ax=axs[1, :], label="span_bottom")

    lay = _layout(fig)
    cbs = lay["colorbars"]
    assert len(cbs) == 4
    # Stacked right colorbars step outward in x
    assert (
        cbs[1]["bar_rect"]["x"] > cbs[0]["bar_rect"]["x"] + cbs[0]["bar_rect"]["width"]
    )
    # Spanning bottom colorbar spans wider than a single subplot
    single_w = lay["axes"][2]["plot_box"]["width"]
    assert cbs[3]["bar_rect"]["width"] > single_w * 1.8
    _assert_nonblank_png(fig)


def test_colorbar_align_and_shrink_length_equivalence() -> None:
    bounds = []
    for kw in ("length", "shrink"):
        fig, ax = uplt.subplots()
        m = ax.imshow(np.arange(9).reshape(3, 3))
        ax.colorbar(m, loc="right", align="top", **{kw: 0.45})
        lay = _layout(fig)
        bounds.append(lay["colorbars"][0]["bar_rect"])
    assert bounds[0]["width"] == pytest.approx(bounds[1]["width"])
    assert bounds[0]["height"] == pytest.approx(bounds[1]["height"])

    fig2, axs2 = uplt.subplots(ncols=2)
    m0 = axs2[0].pcolormesh(np.arange(9).reshape(3, 3))
    axs2[0].colorbar(m0, loc="right", shrink=0.5, align="top")
    axs2[0].colorbar(m0, loc="right", shrink=0.5, align="bottom")
    axs2[1].colorbar(m0, loc="top", shrink=0.5, align="left")
    axs2[1].colorbar(m0, loc="bottom", shrink=0.5, align="right")

    cb_aligns = [
        g["Colorbar"]["align"] for g in _spec(fig2)["guides"] if "Colorbar" in g
    ]
    assert cb_aligns == ["Start", "End", "Start", "End"]

    with pytest.raises(ValueError, match="horizontal"):
        axs2[0].colorbar("magma", loc="right", align="left")
    with pytest.raises(ValueError, match="vertical"):
        axs2[0].colorbar("magma", loc="top", align="bottom")
    _assert_nonblank_png(fig2)


@pytest.mark.parametrize("extend", ["neither", "min", "max", "both"])
def test_colorbar_extend_modes_and_extendrect(extend: str) -> None:
    fig, ax = uplt.subplots()
    m = ax.imshow(np.linspace(0, 1, 16).reshape(4, 4), cmap="Viridis")
    ax.colorbar(m, loc="r", extend=extend, extendrect=True, label=f"ext={extend}")
    cb = _layout(fig)["colorbars"][0]
    assert cb["extend"].lower() == extend
    assert cb["extend_rect"] is True
    _assert_nonblank_png(fig)


def test_colorbar_extend_invalid_raises() -> None:
    fig, ax = uplt.subplots()
    m = ax.imshow(np.arange(4).reshape(2, 2))
    with pytest.raises(ValueError, match="extend"):
        ax.colorbar(m, extend="invalid")


def test_colorbar_styling_ticks_labels_reverse_drawedges() -> None:
    fig, ax = uplt.subplots()
    m = ax.pcolormesh(np.arange(16, dtype=float).reshape(4, 4), cmap="magma")
    ax.colorbar(
        m,
        loc="right",
        ticklen=0,
        tickloc="left",
        labelloc="top",
        label="Intensity",
        labelweight="bold",
        labelrotation=90,
        drawedges=True,
        reverse=True,
    )
    cb = _layout(fig)["colorbars"][0]
    assert cb["tick_len_pt"] == pytest.approx(0.0)
    assert cb["tick_loc"] == "Left"
    assert cb["draw_edges"] is True
    assert cb["reverse"] is True
    assert cb["label"]["text"] == "Intensity"
    assert cb["label"]["weight"] == "Bold"
    assert cb["label"]["rotation_deg"] == pytest.approx(90.0)
    _assert_nonblank_png(fig)


def test_colorbar_color_list_mappable_and_queue(tmp_path: Path) -> None:
    fig, axs = uplt.subplots(ncols=2)
    axs[0].colorbar(["r", "b", "g"], loc="b", label="RGB")
    m1 = axs[0].imshow(np.array([[0.0, 1.0], [0.5, 0.8]]), cmap="Viridis")
    m2 = axs[1].imshow(np.array([[0.2, 2.5], [1.0, 1.5]]), cmap="Viridis")
    axs[0].colorbar(m1, loc="r", queue=True)
    axs[0].colorbar(m2, loc="r", label="Merged", queue=True)
    assert len(fig._guide_queue) == 1

    out_png = tmp_path / "queued_cb.png"
    fig.save(out_png)
    assert len(fig._guide_queue) == 0
    assert out_png.exists() and out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    cbs = _layout(fig)["colorbars"]
    merged = [c for c in cbs if c.get("label") and c["label"]["text"] == "Merged"]
    assert len(merged) == 1
    assert merged[0]["vmin"] == pytest.approx(0.0)
    assert merged[0]["vmax"] == pytest.approx(2.5)


def test_legend_align_order_center_alphabetize() -> None:
    fig, axs = uplt.subplots(ncols=2, share=False)
    for ax in axs:
        ax.plot([0, 1], [0, 1], label="Charlie")
        ax.plot([0, 1], [1, 0], label="Alpha")
        ax.plot([0, 1], [0.5, 0.5], label="Bravo")

    axs[0].legend(
        loc="bottom", align="right", ncol=2, order="F", center=True, alphabetize=True
    )
    axs[1].legend(loc="left", align="bottom", ncol=1, alphabetize=True, reverse=True)
    fig.legend(loc="top", align="left", ncol=3, alphabetize=True)

    lay = _layout(fig)
    assert len(lay["legends"]) == 3
    # Alphabetized then laid out column-major (order='F') across 2 columns: [Alpha, Charlie, Bravo]
    labels_0 = [item["entry"]["label"] for item in lay["legends"][0]["items"]]
    assert labels_0 == ["Alpha", "Charlie", "Bravo"]
    # Single-column alphabetized + reversed
    labels_1 = [item["entry"]["label"] for item in lay["legends"][1]["items"]]
    assert labels_1 == ["Charlie", "Bravo", "Alpha"]
    # Top 3-col alphabetized across both subplots (6 labeled artists)
    labels_2 = [item["entry"]["label"] for item in lay["legends"][2]["items"]]
    assert labels_2 == ["Alpha", "Alpha", "Bravo", "Bravo", "Charlie", "Charlie"]

    leg_aligns = [g["Legend"]["align"] for g in _spec(fig)["guides"] if "Legend" in g]
    assert leg_aligns == ["End", "End", "Start"]

    with pytest.raises(ValueError, match="horizontal"):
        axs[0].legend(loc="left", align="right")
    _assert_nonblank_png(fig)


def test_legend_frame_fancybox_shadow_and_units() -> None:
    fig, ax = uplt.subplots()
    ax.plot([0, 1], [0, 1], label="short")
    ax.plot([0, 1], [1, 0], label="longer label")
    ax.legend(
        loc="bottom",
        ncol=2,
        fancybox=False,
        shadow=True,
        frame=True,
        facecolor="#f8f9fa",
        edgecolor="red8",
        framealpha=0.9,
        columnspacing="2em",
    )
    leg = _layout(fig)["legends"][0]
    assert leg["fancybox"] is False
    assert leg["shadow"] is True
    assert leg["frameon"] is True
    assert leg["framealpha"] == pytest.approx(0.9)

    with pytest.raises(ValueError):
        ax.legend(loc="bottom", ncol=2, columnspacing="15x")
    _assert_nonblank_png(fig)


def test_legend_tuple_handles_and_queue() -> None:
    from matplotlib import legend_handler

    fig, ax = uplt.subplots()
    x = np.linspace(0, 1, 10)
    (l1,) = ax.plot(x, x)
    (l2,) = ax.plot(x, 1.0 - x, linestyle="--")
    p1 = ax.fill_between(x, x * 0.8, x * 1.2, alpha=0.3)

    ax.legend(
        [(l1, p1)],
        ["Mean + Band"],
        loc="bottom",
        queue=True,
        handler_map={tuple: legend_handler.HandlerTuple(pad=0, ndivide=2)},
    )
    ax.legend([(l2,)], ["Dashed"], loc="bottom", queue=True)
    assert len(fig._guide_queue) == 1

    lay = _layout(fig)
    assert len(fig._guide_queue) == 0
    assert len(lay["legends"]) == 1
    assert [it["entry"]["label"] for it in lay["legends"][0]["items"]] == [
        "Mean + Band",
        "Dashed",
    ]
    _assert_nonblank_png(fig)


def test_legend_entry_and_entrylegend() -> None:
    fig, ax = uplt.subplots()
    entries = [
        LegendEntry("Trend", color="red7", kind="line", linestyle="--", linewidth=2.5),
        LegendEntry(
            "Samples", color="blue7", kind="marker", marker="s", markersize=8.0
        ),
        LegendEntry(
            "Region", color="green6", kind="patch", alpha=0.6, edgecolor="black"
        ),
    ]
    raw_entries, raw_labels = ax.entrylegend(entries, add=False)
    assert len(raw_entries) == 3
    assert raw_labels == ["Trend", "Samples", "Region"]
    assert len(_layout(fig)["legends"]) == 0

    proxy = ax.entrylegend(entries, loc="ur", title="Entries")
    assert [t.get_text() for t in proxy.get_texts()] == ["Trend", "Samples", "Region"]
    fig.entrylegend([("FigA", "violet6"), ("FigB", "orange6")], loc="b", ncols=2)

    lay = _layout(fig)
    assert len(lay["legends"]) == 2
    _assert_nonblank_png(fig)


def test_catlegend_styles_aliases_and_add_flag() -> None:
    fig, ax = uplt.subplots()
    handles, labels = ax.catlegend(
        ["A", "B", "C"],
        colors=["red6", "green6", "blue6"],
        marker=["o", "s", "^"],
        ms=10,
        lw=2.0,
        alpha=0.7,
        line=True,
        add=False,
    )
    assert labels == ["A", "B", "C"]
    assert [h.marker for h in handles] == ["o", "s", "^"]
    assert all(h.markersize == 10.0 for h in handles)
    assert all(h.linewidth == 2.0 for h in handles)
    assert all(h.alpha == 0.7 for h in handles)

    with pytest.raises(TypeError):
        ax.catlegend(["A"], label="Forbidden")

    ax.catlegend({"Group 1": "red6", "Group 2": "teal6"}, loc="ul", title="Categories")
    fig.catlegend(["F1", "F2"], "colorblind", loc="b", ncols=2)
    lay = _layout(fig)
    assert len(lay["legends"]) == 2
    _assert_nonblank_png(fig)


def test_numlegend_sampling_norms_and_add_flag() -> None:
    fig, ax = uplt.subplots()
    ents, lbls = ax.numlegend(
        [1, 10, 100],
        cmap="Viridis",
        norm=uplt.LogNorm(1, 100),
        fmt="{:.0f}",
        add=False,
    )
    assert lbls == ["1", "10", "100"]
    assert ents[0].color != ents[2].color

    ax.numlegend(vmin=0.0, vmax=10.0, n=5, cmap="Plasma", loc="ll", title="Levels")
    fig.numlegend([0, 5, 10], cmap="Fire", loc="r")
    assert len(_layout(fig)["legends"]) == 2
    _assert_nonblank_png(fig)


def test_sizelegend_area_scaling_and_add_flag() -> None:
    fig, ax = uplt.subplots()
    ents_area, lbls_area = ax.sizelegend([4, 16, 64], area=True, add=False)
    assert lbls_area == ["4", "16", "64"]
    assert [e.markersize for e in ents_area] == pytest.approx([2.0, 4.0, 8.0])

    ents_lin, _ = uplt.sizelegend(
        ax, values=[0, 50, 100], smin=10.0, smax=50.0, area=False, add=False
    )
    assert [e.markersize for e in ents_lin] == pytest.approx([10.0, 30.0, 50.0])

    with pytest.raises(ValueError, match=">= 0"):
        ax.sizelegend([-1.0, 5.0], add=False)

    ax.sizelegend([10, 40, 90], loc="lr", title="Magnitude")
    fig.sizelegend([5, 20], loc="l")
    assert len(_layout(fig)["legends"]) == 2
    _assert_nonblank_png(fig)


def test_geolegend_hatches_shorthands_and_add_flag() -> None:
    fig, ax = uplt.subplots()
    ents, lbls = ax.geolegend(
        [("Tri", "triangle"), ("Hex", "hexagon")],
        hatches=["/", "."],
        facecolor="none",
        edgecolor="black",
        add=False,
    )
    assert lbls == ["Tri", "Hex"]
    assert all(e.kind == "patch" for e in ents)
    assert [e.hatch for e in ents] == ["/", "."]

    ax.geolegend(
        {"Land": "#a8c69f", "Water": "#9ec5e6"},
        hatches=["/", "."],
        loc="ul",
        title="Cover",
    )
    fig.geolegend(["Urban", "Forest"], ["#888888", "#2d6a4f"], loc="b", ncols=2)
    assert len(_layout(fig)["legends"]) == 2
    _assert_nonblank_png(fig)


def test_curvedtext_and_align_text() -> None:
    fig, ax = uplt.subplots()
    x = np.linspace(0.0, 2.0 * np.pi, 60)
    y = np.sin(x)
    ax.plot(x, y)
    ax.curvedtext(x, y, "Sine Wave", fontsize=10.0, color="blue7", border=True)

    # Crowded points for align_text / auto_align_text
    pts_x = [1.5, 1.52, 1.55, 4.5, 4.53]
    pts_y = [0.5, 0.51, 0.52, -0.5, -0.49]
    ax.scatter(pts_x, pts_y, color="red6")
    ax.auto_align_text(x=pts_x, y=pts_y, labels=[f"P{i}" for i in range(5)], arrow=True)
    uplt.extra_plots.align_text(
        ax, [(3.0, 0.0, "MidA"), (3.01, 0.01, "MidB")], pad=0.04
    )

    with pytest.raises(ValueError):
        ax.curvedtext([0.0], [0.0], "too short")
    with pytest.raises(ValueError):
        uplt.extra_plots.align_text(ax, x=[0.0, 1.0], y=[0.0], labels=["a", "b"])

    spec = _spec(fig)
    anns = spec["axes"][0]["annotations"]
    assert len(anns) >= 10
    _assert_nonblank_png(fig)
