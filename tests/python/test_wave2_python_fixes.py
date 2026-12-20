"""Regression tests for Wave 2 Python fixes (NaN round-tripping, transform shims, colors, dedup, edge cases)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import plotato as pl
import pytest
from plotato.annotate_helpers import resolve_coord
from plotato.axes import _Affine2D, _Bbox
from plotato.colors import ContinuousColormap, to_hex
from plotato.external import ExternalSlotPayload, composite_html


# ---------------------------------------------------------------------------
# 1. Stop silent NaN -> 0.0 corruption on FigureSpec JSON round-trip
# ---------------------------------------------------------------------------


def test_line_nan_gap_not_corrupted_to_zero_on_dirty_sync() -> None:
    fig, axs = pl.subplots(1, 2, share=True)
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [10.0, 20.0, float("nan"), 40.0, 50.0]
    axs[0].plot(x, y, label="signal")
    axs[1].plot([0.0, 1.0], [15.0, 25.0])
    # Trigger `dirty = True` inside `_sync_spec_for_render` (suptitle propagation + sharing)
    axs[0].format(suptitle="NaN gap check", xlabel="Time", ylabel="Value")
    axs[1].format(xlabel="Time", ylabel="Value")

    svg = fig.to_svg()
    assert "<svg" in svg

    spec = json.loads(fig.to_json())
    line_series = [s["Line"] for s in spec["axes"][0]["series"] if "Line" in s]
    assert len(line_series) == 2
    assert line_series[0]["x"] == [0.0, 1.0]
    assert line_series[0]["y"] == [10.0, 20.0]
    assert line_series[0]["label"] == "signal"
    assert line_series[1]["x"] == [3.0, 4.0]
    assert line_series[1]["y"] == [40.0, 50.0]
    assert line_series[1]["label"] is None
    for seg in line_series:
        assert 0.0 not in seg["y"]


def test_scatter_bar_fillbetween_nan_not_corrupted_to_zero() -> None:
    fig, ax = pl.subplots()
    ax.scatter(
        [1.0, 2.0, 3.0],
        [10.0, float("nan"), 30.0],
        s=[20.0, 30.0, 40.0],
        label="pts",
    )
    ax.bar([1.0, 2.0, 3.0], [5.0, float("nan"), 15.0])
    ax.fill_between(
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, float("nan"), 5.0, 6.0],
        [1.0, 1.5, 2.0, 2.5, 3.0],
        label="band",
    )
    ax.format(suptitle="Drop/split NaN without zeroing")

    svg = fig.to_svg()
    assert "<svg" in svg

    spec = json.loads(fig.to_json())
    series = spec["axes"][0]["series"]

    scatters = [s["Scatter"] for s in series if "Scatter" in s]
    assert len(scatters) == 1
    assert scatters[0]["x"] == [1.0, 3.0]
    assert scatters[0]["y"] == [10.0, 30.0]
    assert scatters[0]["sizes"] == [20.0, 40.0]

    bars = [s["Bar"] for s in series if "Bar" in s]
    assert len(bars) == 1
    assert bars[0]["positions"] == [1.0, 3.0]
    assert bars[0]["heights"] == [5.0, 15.0]

    fills = [s["FillBetween"] for s in series if "FillBetween" in s]
    assert len(fills) == 2
    assert fills[0]["x"] == [0.0, 1.0]
    assert fills[0]["label"] == "band"
    assert fills[1]["x"] == [3.0, 4.0]
    assert fills[1]["label"] is None


def test_image_quadmesh_and_errorbar_preserve_nan_across_roundtrip() -> None:
    fig, axs = pl.subplots(1, 3)
    img = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float64)
    axs[0].imshow(img)
    axs[1].pcolormesh([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], img)
    axs[2].errorbar(
        [1.0, 2.0, 3.0],
        [5.0, 6.0, 7.0],
        yerr=[0.5, float("nan"), 0.8],
        marker="o",
    )
    axs[0].format(suptitle="Grid and errorbar NaN preservation")

    svg = fig.to_svg()
    assert "<svg" in svg

    spec = json.loads(fig.to_json())
    img_spec = [s["Image"] for s in spec["axes"][0]["series"] if "Image" in s][0]
    assert img_spec["data"] == [1.0, None, 3.0, 4.0]

    qm_spec = [s["QuadMesh"] for s in spec["axes"][1]["series"] if "QuadMesh" in s][0]
    assert qm_spec["z"] == [1.0, None, 3.0, 4.0]

    eb_spec = [s["ErrorBar"] for s in spec["axes"][2]["series"] if "ErrorBar" in s][0]
    assert eb_spec["yerr"] == [0.5, None, 0.8]


def test_delaxes_and_share_preserve_nan_without_zeroing() -> None:
    fig, axs = pl.subplots(1, 2)
    axs[0].plot([0.0, 1.0, 2.0, 3.0], [10.0, float("nan"), 30.0, 40.0])
    axs[1].plot([0.0, 1.0], [1.0, 2.0])

    fig.set_axis_sharing(True)
    fig.delaxes(axs[1])
    svg = fig.to_svg()
    assert "<svg" in svg

    spec = json.loads(fig.to_json())
    lines = [s["Line"] for s in spec["axes"][0]["series"] if "Line" in s]
    assert len(lines) == 2
    assert lines[0]["y"] == [10.0]
    assert lines[1]["y"] == [30.0, 40.0]


# ---------------------------------------------------------------------------
# 2. Pure-Python _Bbox and _Affine2D shims (no matplotlib.transforms import)
# ---------------------------------------------------------------------------


def test_bbox_and_affine2d_shims_behavior() -> None:
    bb = _Bbox.from_bounds(10.0, 20.0, 30.0, 40.0)
    assert (bb.x0, bb.y0, bb.x1, bb.y1) == (10.0, 20.0, 40.0, 60.0)
    assert (bb.width, bb.height) == (30.0, 40.0)
    assert bb.bounds == (10.0, 20.0, 30.0, 40.0)

    null_bb = _Bbox.null()
    assert math.isinf(null_bb.x0) and null_bb.x0 > 0
    assert math.isinf(null_bb.x1) and null_bb.x1 < 0

    t1 = _Affine2D().translate(2.0, 3.0)
    t2 = _Affine2D().scale(10.0, 20.0)
    # Matplotlib composition: (t1 + t2) applies t1 first, then t2
    composed = t1 + t2
    pt = composed.transform_point((1.0, 2.0))
    assert np.allclose(pt, [30.0, 100.0])

    rot = _Affine2D().rotate_deg(90.0)
    assert np.allclose(rot.transform_point((1.0, 0.0)), [0.0, 1.0], atol=1e-12)
    pts = rot.transform([[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(pts, [[0.0, 1.0], [-1.0, 0.0]], atol=1e-12)
    assert np.allclose(
        rot.inverted().transform_point((0.0, 1.0)), [1.0, 0.0], atol=1e-12
    )


def test_axes_and_figure_transforms_work_without_matplotlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.transforms", None)

    fig, ax = pl.subplots(dpi=144.0)
    sc = ax.scatter([1.0, 4.0], [2.0, 6.0])
    txt = ax.text(2.0, 3.0, "hello")
    ticks = ax.xaxis.set_ticks([1.0, 4.0], ["one", "four"])

    tr = fig.dpi_scale_trans
    assert isinstance(tr, _Affine2D)
    assert np.allclose(tr.transform_point((1.0, 2.0)), [144.0, 288.0])

    dl = sc.get_datalim()
    assert isinstance(dl, _Bbox)
    assert dl.extents == pytest.approx((1.0, 2.0, 4.0, 6.0))

    ax_bb = ax.get_window_extent()
    assert isinstance(ax_bb, _Bbox)
    assert ax_bb.width > 0.0 and ax_bb.height > 0.0

    txt_bb = txt.get_window_extent()
    assert isinstance(txt_bb, _Bbox) and txt_bb.width > 0.0

    tick_bb = ticks[0].label1.get_window_extent()
    assert isinstance(tick_bb, _Bbox) and tick_bb.width > 0.0

    xtl = ax.get_xticklabels()
    assert len(xtl) == 2
    assert isinstance(xtl[0].get_window_extent(), _Bbox)


def test_no_unguarded_matplotlib_transforms_imports_in_package() -> None:
    pkg_dir = Path(pl.__file__).resolve().parent
    for py_file in pkg_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "matplotlib.transforms" not in text, (
            f"Unexpected matplotlib.transforms reference in {py_file.name}"
        )


# ---------------------------------------------------------------------------
# 3. ContinuousColormap.reversed() and Rust plotato-style named color parity
# ---------------------------------------------------------------------------


def test_continuous_colormap_reversed_actually_reverses() -> None:
    cm = ContinuousColormap.from_list("rb", ["#ff0000", "#00ff00", "#0000ff"])
    cm_r = cm.reversed()

    assert cm_r.name == "rb_r"
    assert cm_r.sample(0.0).lower() == "#0000ff"
    assert cm_r.sample(1.0).lower() == "#ff0000"
    assert cm_r.sample(0.0).lower() == cm.sample(1.0).lower()
    assert cm_r.sample(1.0).lower() == cm.sample(0.0).lower()

    cm_rr = cm_r.reversed()
    assert cm_rr.name == "rb"
    assert cm_rr.sample(0.0).lower() == "#ff0000"
    assert cm_rr.sample(1.0).lower() == "#0000ff"

    # Also verify sliced + gamma ContinuousColormap reverses properly without double-gamma
    cm_slice = ContinuousColormap(
        ["#000000", "#808080", "#ffffff"],
        name="gscale",
        gamma=2.0,
        left=0.2,
        right=0.8,
    )
    cm_slice_r = cm_slice.reversed()
    assert cm_slice_r.sample(0.0).lower() == cm_slice.sample(1.0).lower()
    assert cm_slice_r.sample(1.0).lower() == cm_slice.sample(0.0).lower()


@pytest.mark.parametrize(
    "name",
    [
        "k",
        "black",
        "w",
        "white",
        "r",
        "red",
        "g",
        "green",
        "b",
        "blue",
        "c",
        "cyan",
        "m",
        "magenta",
        "y",
        "yellow",
        "orange",
        "purple",
        "gray",
        "grey",
    ],
)
def test_basic_named_colors_match_rust_plotato_style(name: str) -> None:
    fig, ax = pl.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0], color=name)
    spec = json.loads(fig.to_json())
    col = spec["axes"][0]["series"][0]["Line"]["color"]
    rust_hex = to_hex((col["r"], col["g"], col["b"])).lower()
    py_hex = to_hex(name).lower()
    assert py_hex == rust_hex, f"Mismatch for {name!r}: py={py_hex} vs rust={rust_hex}"


# ---------------------------------------------------------------------------
# 4. Deduplicated extra_plots vs plot_types plotters
# ---------------------------------------------------------------------------


def test_deduplicated_plotters_and_bipartite_ribbon_on_axes() -> None:
    from plotato import extra_plots, plot_types

    assert plot_types.ribbon is extra_plots.ribbon
    assert plot_types.treemap is extra_plots.treemap
    assert plot_types.sankey is extra_plots.sankey
    assert plot_types.curved_quiver is extra_plots.curved_quiver

    fig, axs = pl.subplots(1, 2)
    flows = [
        {"src": "Solar", "dst": "Grid", "mw": 40.0},
        {"src": "Wind", "dst": "Grid", "mw": 35.0},
        {"src": "Solar", "dst": "Storage", "mw": 15.0},
    ]
    axs[0].ribbon(flows, source_col="src", target_col="dst", value_col="mw")
    axs[1].treemap({"Alpha": 60.0, "Beta": 30.0, "Tiny": 1.0}, show_values=True)

    svg = fig.to_svg()
    assert "<svg" in svg
    assert "Solar" in svg and "Grid" in svg


# ---------------------------------------------------------------------------
# 5. annotate_helpers, legends, and external.composite_html edge cases
# ---------------------------------------------------------------------------


def test_annotate_helpers_figure_fraction_uses_layout_plot_box() -> None:
    fig, axs = pl.subplots(2, 2)
    for ax in axs:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)

    lay = json.loads(fig._handle.layout_json())
    fig_w = float(lay["figure_width_pt"])
    fig_h = float(lay["figure_height_pt"])

    # (0.5, 0.5) in figure fraction is the figure center, which lies to the right/below
    # top-left axes (axs[0, 0]) and to the left/above bottom-right axes (axs[1, 1]).
    tl_x, tl_y = resolve_coord(axs[0, 0], (0.5, 0.5), "figure fraction")
    br_x, br_y = resolve_coord(axs[1, 1], (0.5, 0.5), "figure fraction")
    assert tl_x > 10.0 and tl_y < 0.0
    assert br_x < 0.0 and br_y > 10.0

    # Mapping a specific axes' plot_box center in figure fraction must land at (5.0, 5.0)
    pb_br = [a["plot_box"] for a in lay["axes"] if a["axes_id"] == axs[1, 1]._id][0]
    cx_frac = (float(pb_br["x"]) + 0.5 * float(pb_br["width"])) / fig_w
    cy_frac = (fig_h - (float(pb_br["y"]) + 0.5 * float(pb_br["height"]))) / fig_h
    assert resolve_coord(
        axs[1, 1], (cx_frac, cy_frac), "figure fraction"
    ) == pytest.approx((5.0, 5.0))

    # Also verify "figure points" resolves against the figure origin
    cx_pt = float(pb_br["x"]) + 0.5 * float(pb_br["width"])
    cy_pt = fig_h - (float(pb_br["y"]) + 0.5 * float(pb_br["height"]))
    assert resolve_coord(axs[1, 1], (cx_pt, cy_pt), "figure points") == pytest.approx(
        (5.0, 5.0)
    )


def test_entrylegend_and_catlegend_forward_fancybox_shadow_align() -> None:
    fig, ax = pl.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    fig.entrylegend(
        [("Series A", "#1f77b4"), ("Series B", "#d62728")],
        loc="b",
        fancybox=True,
        shadow=True,
        align="left",
    )
    ax.catlegend(
        {"Cat 1": "#2ca02c", "Cat 2": "#9467bd"},
        loc="t",
        fancybox=False,
        shadow=True,
        align="right",
    )

    spec = json.loads(fig.to_json())
    legends = [g["Legend"] for g in spec["guides"] if "Legend" in g]
    assert len(legends) == 2

    assert legends[0]["fancybox"] is True
    assert legends[0]["shadow"] is True
    assert legends[0]["align"] == "Start"

    assert legends[1]["fancybox"] is False
    assert legends[1]["shadow"] is True
    assert legends[1]["align"] == "End"


def test_composite_html_targets_figure_svg_past_preceding_icons() -> None:
    fig, ax = pl.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    layout_str = fig._handle.layout_json()
    base_html = fig.to_html()

    # Prepend an icon SVG before the figure and append a badge SVG after the figure
    icon_svg = '<svg class="nav-icon" width="16" height="16"><circle cx="8" cy="8" r="6"/></svg>'
    badge_svg = '<svg class="footer-badge" width="20" height="20"><rect width="20" height="20"/></svg>'
    wrapped_html = base_html.replace(
        '<div class="mp-toolbar">',
        f'{icon_svg}\n<div class="mp-toolbar">',
        1,
    ).replace(
        "</body>",
        f"{badge_svg}\n</body>",
        1,
    )

    payload = ExternalSlotPayload(
        axes_id=ax._id,
        box_mode="plot",
        rgba=np.zeros((4, 4, 4), dtype=np.uint8),
        dpi=150.0,
        svg_raw='<svg viewBox="0 0 100 100"><rect id="ext-slot-marker" width="50" height="50"/></svg>',
    )
    out_html = composite_html(wrapped_html, {ax._id: payload}, layout_str)

    # Icon and badge SVGs must remain completely untouched
    assert icon_svg in out_html
    assert badge_svg in out_html
    # Injected snippet must be inside the figure's `data-mp-svg="1"` SVG
    marker_pos = out_html.index("ext-slot-marker")
    fig_svg_start = out_html.index('data-mp-svg="1"')
    badge_pos = out_html.index('class="footer-badge"')
    assert fig_svg_start < marker_pos < badge_pos
