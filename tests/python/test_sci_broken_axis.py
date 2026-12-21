"""Tests for pure-Rust broken and split-scale axes (ascending, descending, 2D, and data splitting)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import plotato as plt
from plotato._plotato import compute_segment_ratios_py, split_xy_segments
from plotato.sci_proj.broken_axis import AxisSegment


def _assert_valid_svg(svg: str, *, expected_text: str | None = None) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 400
    if expected_text is not None:
        assert expected_text in svg


def _assert_valid_pdf(pdf_bytes: bytes) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def _assert_valid_png(png_bytes: bytes) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500


def test_ascending_broken_x_axes_three_segments_spines_ratios_and_slashes() -> None:
    """Three-segment ascending broken X-axis configures ratios, spines, ticks, and slashes."""
    bax = plt.broken_axes(
        xlims=((0.0, 10.0), (40.0, 60.0), (90.0, 100.0)),
        d=0.015,
        figsize=(9.0, 3.6),
    )
    assert bax.shape == (1, 3)

    x = np.array([0.0, 5.0, 15.0, 45.0, 55.0, 75.0, 95.0, 100.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 4.5, 2.5, 1.5])
    bax.plot(x, y, label="Signal")
    bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Ascending Broken X")
    bax.legend(loc="ur")

    spec = json.loads(bax.fig.to_json())
    assert spec["grid"]["width_ratios"] == pytest.approx([0.25, 0.5, 0.25])

    ax0, ax1, ax2 = spec["axes"]
    assert ax0["config"]["xlim"] == pytest.approx([0.0, 10.0])
    assert ax1["config"]["xlim"] == pytest.approx([40.0, 60.0])
    assert ax2["config"]["xlim"] == pytest.approx([90.0, 100.0])
    assert not any(ax["config"]["invert_x"] for ax in (ax0, ax1, ax2))

    assert ax0["config"]["spines"] == {
        "left": True,
        "right": False,
        "top": True,
        "bottom": True,
    }
    assert ax1["config"]["spines"] == {
        "left": False,
        "right": False,
        "top": True,
        "bottom": True,
    }
    assert ax2["config"]["spines"] == {
        "left": False,
        "right": True,
        "top": True,
        "bottom": True,
    }

    assert ax0["config"]["y_formatter"] is None
    assert ax1["config"]["y_formatter"] == "Null"
    assert ax2["config"]["y_formatter"] == "Null"
    assert ax1["config"]["ytick_len_pt"] == pytest.approx(0.0)
    assert ax2["config"]["ytick_len_pt"] == pytest.approx(0.0)

    # Diagonal slash markers on open break boundaries
    assert len(ax0["annotations"]) == 2
    assert all(
        a["in_axes_fraction"] and a["text"] == "/" and a["x"] == pytest.approx(1.0)
        for a in ax0["annotations"]
    )
    assert len(ax1["annotations"]) == 4
    assert {(a["x"], a["y"]) for a in ax1["annotations"]} == {
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (1.0, 1.0),
    }
    assert len(ax2["annotations"]) == 2
    assert all(
        a["in_axes_fraction"] and a["text"] == "/" and a["x"] == pytest.approx(0.0)
        for a in ax2["annotations"]
    )

    # Legend label is emitted only on the first segment so legend has no duplicates
    labels = [
        ax["series"][0]["Line"]["label"]
        for ax in (ax0, ax1, ax2)
        if ax["series"] and "Line" in ax["series"][0]
    ]
    assert labels == ["Signal", None, None]

    svg = bax.to_svg()
    _assert_valid_svg(svg, expected_text="Ascending Broken X")
    assert "/>/<" in svg or ">/</" in svg
    _assert_valid_pdf(bax.to_pdf())
    _assert_valid_png(bax.to_png(dpi=96.0, backend="cpu"))


def test_descending_broken_x_ir_split_scale_and_interpolation() -> None:
    """Descending IR split-scale ((4000, 2000), (2000, 400)) inverts X and interpolates at 2000."""
    bax = plt.broken_axes(
        xlims=((4000.0, 2000.0, 1.0), (2000.0, 400.0, 2.0)),
        d=0.02,
        figsize=(8.4, 3.8),
    )

    # Series intentionally omits an explicit sample at x=2000 to verify linear boundary interpolation.
    wn = np.array([4000.0, 3000.0, 2500.0, 1500.0, 1000.0, 400.0])
    transmittance = np.array([0.90, 0.25, 0.80, 0.40, 0.70, 0.95])
    bax.plot(wn, transmittance, color="#1f77b4", lw=2.0, label="Sample IR")
    bax.format(
        xlabel=r"Wavenumber ($\tilde{\nu}$, cm$^{-1}$)",
        ylabel="Transmittance ($T$)",
        title="Split-Scale IR Spectrum",
    )
    bax.legend(loc="ll")

    spec = json.loads(bax.fig.to_json())
    assert spec["grid"]["width_ratios"] == pytest.approx([1.0 / 3.0, 2.0 / 3.0])

    ax_hi, ax_lo = spec["axes"]
    assert ax_hi["config"]["xlim"] == pytest.approx([2000.0, 4000.0])
    assert ax_hi["config"]["invert_x"] is True
    assert ax_lo["config"]["xlim"] == pytest.approx([400.0, 2000.0])
    assert ax_lo["config"]["invert_x"] is True

    line_hi = ax_hi["series"][0]["Line"]
    line_lo = ax_lo["series"][0]["Line"]
    assert line_hi["x"] == pytest.approx([4000.0, 3000.0, 2500.0, 2000.0])
    assert line_hi["y"][-1] == pytest.approx(0.6)
    assert line_lo["x"] == pytest.approx([2000.0, 1500.0, 1000.0, 400.0])
    assert line_lo["y"][0] == pytest.approx(0.6)
    assert line_hi["color"] == line_lo["color"]
    assert line_hi["label"] == "Sample IR"
    assert line_lo["label"] is None

    _assert_valid_svg(bax.to_svg(), expected_text="Split-Scale IR Spectrum")
    _assert_valid_pdf(bax.to_pdf())
    _assert_valid_png(bax.to_png(dpi=96.0, backend="cpu"))


def test_ascending_and_descending_broken_y_axes() -> None:
    """Broken Y-axes support ascending auto-reordering, descending segments, and rotated slashes."""
    # Ascending ylims should automatically order top-to-bottom in grid rows
    bax_asc = plt.broken_axes(ylims=((0.0, 10.0), (80.0, 100.0)), figsize=(5.2, 5.6))
    assert bax_asc.shape == (2, 1)
    assert bax_asc.ylims is not None
    assert (bax_asc.ylims[0].lo, bax_asc.ylims[0].hi) == (80.0, 100.0)
    assert (bax_asc.ylims[1].lo, bax_asc.ylims[1].hi) == (0.0, 10.0)

    x = np.linspace(0.0, 10.0, 41)
    y = np.concatenate([np.full(20, 4.0), [50.0], np.full(20, 92.0)])
    bax_asc.plot(x, y, label="Step jump")
    bax_asc.format(
        xlabel="Index ($n$)", ylabel="Signal ($S$)", title="Ascending Broken Y"
    )

    spec_asc = json.loads(bax_asc.fig.to_json())
    assert spec_asc["grid"]["height_ratios"] == pytest.approx([2.0 / 3.0, 1.0 / 3.0])
    top_ax, bot_ax = spec_asc["axes"]
    assert top_ax["config"]["ylim"] == pytest.approx([80.0, 100.0])
    assert bot_ax["config"]["ylim"] == pytest.approx([0.0, 10.0])
    assert top_ax["config"]["invert_y"] is False
    assert bot_ax["config"]["invert_y"] is False
    assert top_ax["config"]["spines"] == {
        "left": True,
        "right": True,
        "top": True,
        "bottom": False,
    }
    assert bot_ax["config"]["spines"] == {
        "left": True,
        "right": True,
        "top": False,
        "bottom": True,
    }
    assert top_ax["config"]["x_formatter"] == "Null"
    assert top_ax["config"]["xtick_len_pt"] == pytest.approx(0.0)
    assert bot_ax["config"]["x_formatter"] is None

    assert len(top_ax["annotations"]) == 2
    assert all(
        a["in_axes_fraction"]
        and a["y"] == pytest.approx(0.0)
        and a["rotation_deg"] == pytest.approx(30.0)
        for a in top_ax["annotations"]
    )
    assert len(bot_ax["annotations"]) == 2
    assert all(
        a["in_axes_fraction"]
        and a["y"] == pytest.approx(1.0)
        and a["rotation_deg"] == pytest.approx(30.0)
        for a in bot_ax["annotations"]
    )

    _assert_valid_svg(bax_asc.to_svg(), expected_text="Ascending Broken Y")
    _assert_valid_pdf(bax_asc.to_pdf())
    _assert_valid_png(bax_asc.to_png(dpi=96.0, backend="cpu"))

    # Descending / mixed 3-segment broken Y-axis
    bax_desc = plt.broken_axes(
        ylims=((100.0, 80.0), (50.0, 40.0), (10.0, 0.0)),
        d=8.0,
        figsize=(5.0, 6.0),
    )
    bax_desc.scatter([1.0, 2.0, 3.0], [90.0, 45.0, 4.0], color="#d95f02")
    bax_desc.format(xlabel="Sample ($k$)", ylabel="Depth ($z$)")
    spec_desc = json.loads(bax_desc.fig.to_json())
    assert [ax["config"]["invert_y"] for ax in spec_desc["axes"]] == [True, True, True]
    assert spec_desc["axes"][1]["config"]["spines"] == {
        "left": True,
        "right": True,
        "top": False,
        "bottom": False,
    }
    assert len(spec_desc["axes"][1]["annotations"]) == 4
    # Explicit point size > 1 is preserved within [4, 36]
    assert spec_desc["axes"][1]["annotations"][0]["font_size"] == pytest.approx(8.0)

    _assert_valid_svg(bax_desc.to_svg())
    _assert_valid_pdf(bax_desc.to_pdf())
    _assert_valid_png(bax_desc.to_png(dpi=96.0, backend="cpu"))


def test_2d_broken_xy_grid_no_floating_corner_slashes_and_artists() -> None:
    """2D broken X+Y grid suppresses interior slashes and routes plot/scatter/fill/guides."""
    bax = plt.broken_axes(
        xlims=((0.0, 10.0), (90.0, 100.0)),
        ylims=((0.0, 10.0), (90.0, 100.0)),
        figsize=(6.4, 6.0),
    )
    assert bax.shape == (2, 2)

    xs = np.array([0.0, 5.0, 10.0, 90.0, 95.0, 100.0])
    ys = np.array([1.0, 8.0, 10.0, 90.0, 94.0, 99.0])
    bax.plot(xs, ys, label="Curve")
    mappable = bax.scatter(
        [2.0, 95.0, 5.0],
        [4.0, 96.0, 92.0],
        s=[30.0, 80.0, 50.0],
        c=[0.1, 0.9, 0.5],
        cmap="Viridis",
        label="Pts",
    )
    assert mappable.vmin == pytest.approx(0.1)
    assert mappable.vmax == pytest.approx(0.9)
    bax.fill_between(
        [0.0, 5.0, 95.0, 100.0],
        [0.5, 2.0, 91.0, 93.0],
        [1.5, 4.0, 95.0, 98.0],
        alpha=0.25,
    )
    bax.axhline(5.0, ls="--", color="#555555")
    bax.axvline(95.0, ls=":", color="#555555")
    bax.format(
        xlabel="Horizontal ($x$)", ylabel="Vertical ($y$)", title="2D Broken Grid"
    )
    bax.legend(loc="ul")

    spec = json.loads(bax.fig.to_json())
    # Top-left panel (row 0, col 0): outer spines are top & left -> slashes only at (0, 0) and (1, 1), never (1, 0)
    tl_slashes = {(a["x"], a["y"]) for a in spec["axes"][0]["annotations"]}
    assert tl_slashes == {(0.0, 0.0), (1.0, 1.0)}
    # Top-right panel (row 0, col 1): outer spines are top & right -> slashes at (1, 0) and (0, 1)
    tr_slashes = {(a["x"], a["y"]) for a in spec["axes"][1]["annotations"]}
    assert tr_slashes == {(1.0, 0.0), (0.0, 1.0)}
    # Bottom-left panel (row 1, col 0): outer spines are bottom & left -> slashes at (0, 1) and (1, 0)
    bl_slashes = {(a["x"], a["y"]) for a in spec["axes"][2]["annotations"]}
    assert bl_slashes == {(0.0, 1.0), (1.0, 0.0)}
    # Bottom-right panel (row 1, col 1): outer spines are bottom & right -> slashes at (1, 1) and (0, 0)
    br_slashes = {(a["x"], a["y"]) for a in spec["axes"][3]["annotations"]}
    assert br_slashes == {(1.0, 1.0), (0.0, 0.0)}

    _assert_valid_svg(bax.to_svg(), expected_text="2D Broken Grid")
    _assert_valid_pdf(bax.to_pdf())
    _assert_valid_png(bax.to_png(dpi=96.0, backend="cpu"))


def test_slash_suppression_and_minimal_theme_spines() -> None:
    """Zero/None slash size emits no annotations; minimal theme omits top/right slashes."""
    bax_no_slash = plt.broken_axes(xlims=((0.0, 10.0), (90.0, 100.0)), d=0.0)
    spec_none = json.loads(bax_no_slash.fig.to_json())
    assert all(len(ax["annotations"]) == 0 for ax in spec_none["axes"])

    bax_none_d = plt.broken_axes(xlims=((0.0, 10.0), (90.0, 100.0)), d=None)
    spec_none_d = json.loads(bax_none_d.fig.to_json())
    assert all(len(ax["annotations"]) == 0 for ax in spec_none_d["axes"])

    bax_min = plt.broken_axes(
        xlims=((0.0, 10.0), (90.0, 100.0)),
        theme="nature_minimal",
        d=0.02,
    )
    spec_min = json.loads(bax_min.fig.to_json())
    # nature_minimal hides top spine, so only bottom spine receives break slashes
    assert len(spec_min["axes"][0]["annotations"]) == 1
    assert spec_min["axes"][0]["annotations"][0]["y"] == pytest.approx(0.0)
    assert len(spec_min["axes"][1]["annotations"]) == 1
    assert spec_min["axes"][1]["annotations"][0]["y"] == pytest.approx(0.0)


def test_rust_split_xy_segments_and_ratios_edge_cases() -> None:
    """Direct Rust bindings handle clipping, spanning edges, re-entry NaNs, and invalid values."""
    # 1. Ascending gap boundary interpolation
    x = [0.0, 5.0, 15.0, 25.0, 30.0]
    y = [0.0, 10.0, 30.0, 50.0, 60.0]
    parts = split_xy_segments(x, y, [(0.0, 10.0), (20.0, 30.0)])
    assert parts[0][0] == pytest.approx([0.0, 5.0, 10.0])
    assert parts[0][1] == pytest.approx([0.0, 10.0, 20.0])
    assert parts[1][0] == pytest.approx([20.0, 25.0, 30.0])
    assert parts[1][1] == pytest.approx([40.0, 50.0, 60.0])

    # 2. Single edge spanning completely across a segment
    span = split_xy_segments([0.0, 100.0], [0.0, 50.0], [(20.0, 40.0)])
    assert span[0][0] == pytest.approx([20.0, 40.0])
    assert span[0][1] == pytest.approx([10.0, 20.0])

    # 3. Re-entry inserts NaN break so disconnected branches are never joined
    rx, ry = split_xy_segments(
        [0.0, 5.0, 15.0, 5.0, 0.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [(0.0, 10.0)],
    )[0]
    assert len(rx) == 7
    assert np.isnan(rx[3]) and np.isnan(ry[3])
    assert rx[:3] == pytest.approx([0.0, 5.0, 10.0])
    assert ry[:3] == pytest.approx([0.0, 1.0, 1.5])
    assert rx[4:] == pytest.approx([10.0, 5.0, 0.0])
    assert ry[4:] == pytest.approx([2.5, 3.0, 4.0])

    # 4. NaN/Inf/empty inputs never panic or raise
    weird = split_xy_segments(
        [0.0, float("nan"), 5.0, float("inf"), 8.0],
        [1.0, 2.0, 3.0],
        [(0.0, 10.0)],
    )
    assert len(weird[0][0]) == len(weird[0][1])
    assert split_xy_segments([], [], [(0.0, 10.0)]) == [([], [])]

    ratios = compute_segment_ratios_py([(0.0, 10.0), (50.0, 80.0)])
    assert ratios == pytest.approx([0.25, 0.75])
    ir_ratios = compute_segment_ratios_py([(4000.0, 2000.0, 1.0), (2000.0, 400.0, 2.0)])
    assert ir_ratios == pytest.approx([1.0 / 3.0, 2.0 / 3.0])


def test_format_tick_filtering_spine_preservation_and_validation() -> None:
    """Tick filtering, spine preservation, NaN plotting, and argument guards behave cleanly."""
    bax = plt.broken_axes(xlims=((0.0, 10.0), (90.0, 100.0)))
    # Non-finite points in plot/scatter must not raise or crash backends
    bax.plot([0.0, np.nan, 5.0, np.inf, 95.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    bax.scatter([2.0, np.nan, 98.0], [1.0, 5.0, 6.0])
    bax.format(xticks=[0, 5, 10, 50, 90, 100], spines=True)

    spec = json.loads(bax.fig.to_json())
    assert spec["axes"][0]["config"]["xticks"] == pytest.approx([0.0, 5.0, 10.0])
    assert spec["axes"][1]["config"]["xticks"] == pytest.approx([90.0, 100.0])
    # Interior broken spines remain hidden even after format(spines=True)
    assert spec["axes"][0]["config"]["spines"]["right"] is False
    assert spec["axes"][1]["config"]["spines"]["left"] is False

    _assert_valid_svg(bax.to_svg())
    _assert_valid_pdf(bax.to_pdf())
    _assert_valid_png(bax.to_png(dpi=96.0, backend="cpu"))

    with pytest.raises(ValueError):
        bax.format(xlim=(0.0, 100.0))
    with pytest.raises(ValueError):
        plt.broken_axes()
    with pytest.raises(ValueError):
        plt.broken_axes(xlims=(0.0, 10.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AxisSegment(float("nan"), 10.0)
    with pytest.raises(ValueError):
        AxisSegment(0.0, 10.0, weight=-1.0)


def test_oo_broken_axis_x_only_options_and_shared_y_limits() -> None:
    """ax.broken_axis(xlims=...) embeds isolated insets, syncs Y-limits, and supports options."""
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    bax = ax.broken_axis(
        xlims=[(0.0, 10.0), (90.0, 100.0)],
        diag_size=0.02,
        tilt=60.0,
        wspace=0.06,
        width_ratios=[1.0, 2.0],
        despine=True,
    )
    assert bax.shape == (1, 2)
    assert bax.host_ax is ax
    assert getattr(ax, "_nested_container_hidden", False) is True

    # Segment 0 has y in [0, 2], segment 1 has y in [8, 10] -> shared unbroken Y-limits must match
    bax.plot(
        [0.0, 5.0, 10.0, 90.0, 95.0, 100.0],
        [0.0, 1.0, 2.0, 8.0, 9.0, 10.0],
        label="Jump",
    )
    bax.fill_between(
        [0.0, 10.0, 90.0, 100.0], [0.0, 1.5, 7.5, 9.5], [0.5, 2.0, 8.5, 10.0], alpha=0.2
    )
    bax.format(
        xlabel="Time ($t$)",
        ylabel="Amplitude ($A$)",
        title="OO Broken X",
        legend="ur",
    )

    spec = json.loads(fig.to_json())
    host_spec = spec["axes"][0]
    assert host_spec["config"]["title"] == "OO Broken X"
    assert spec["suptitle"] is None
    assert len(host_spec["insets"]) == 2

    ins0, ins1 = host_spec["insets"]
    # Width ratios [1, 2] with wspace=0.06 -> avail=0.94 -> w0=0.94/3, w1=1.88/3
    assert ins0["bounds_frac"] == pytest.approx([0.0, 0.0, 0.94 / 3.0, 1.0])
    assert ins1["bounds_frac"] == pytest.approx(
        [0.94 / 3.0 + 0.06, 0.0, 1.88 / 3.0, 1.0]
    )

    # Shared unbroken Y-limits synchronized across both segments
    assert ins0["axes"]["config"]["ylim"] == pytest.approx(
        ins1["axes"]["config"]["ylim"]
    )
    assert ins0["axes"]["config"]["ylim"][0] < 0.0
    assert ins0["axes"]["config"]["ylim"][1] > 10.0

    # despine=True hides top and right outer spines -> 1 slash on bottom spine per segment, tilted
    assert ins0["axes"]["config"]["spines"] == {
        "left": True,
        "right": False,
        "top": False,
        "bottom": True,
    }
    assert ins1["axes"]["config"]["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": True,
    }
    assert len(ins0["axes"]["annotations"]) == 1
    assert ins0["axes"]["annotations"][0]["rotation_deg"] == pytest.approx(-15.0)
    assert len(ins1["axes"]["annotations"]) == 1
    assert ins1["axes"]["annotations"][0]["rotation_deg"] == pytest.approx(-15.0)

    # Centered xlabel on bottom-left inset, ylabel on top-left inset
    assert ins0["axes"]["config"]["xlabel"] == "Time ($t$)"
    assert ins0["axes"]["config"]["xlabel_pos"] == pytest.approx(0.5 / (0.94 / 3.0))
    assert ins0["axes"]["config"]["ylabel"] == "Amplitude ($A$)"
    assert ins1["axes"]["config"]["xlabel"] is None
    assert ins1["axes"]["config"]["ylabel"] is None

    # Deduplicated legend created via bax.format(legend="ur")
    assert len(spec["guides"]) == 1
    assert "Legend" in spec["guides"][0]

    _assert_valid_svg(fig.to_svg(), expected_text="OO Broken X")
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


def test_oo_broken_axis_y_only_and_2d_and_descending() -> None:
    """ax.broken_axis() handles Y-only, 2D X+Y, descending segments, and alias ax.broken_axes()."""
    # 1. Y-only with ascending auto-reordering and shared unbroken X-limits
    fig_y, ax_y = plt.subplots(figsize=(5.2, 5.4))
    bax_y = ax_y.broken_axis(
        ylims=[(0.0, 10.0), (80.0, 100.0)],
        hspace=0.06,
        height_ratios=[2.0, 1.0],
    )
    assert bax_y.shape == (2, 1)
    assert bax_y.ylims is not None
    assert (bax_y.ylims[0].lo, bax_y.ylims[0].hi) == (80.0, 100.0)
    assert (bax_y.ylims[1].lo, bax_y.ylims[1].hi) == (0.0, 10.0)
    bax_y.scatter([0.0, 2.0, 10.0], [4.0, 88.0, 95.0], color="#d55e00", label="Pts")
    bax_y.format(xlabel="Sample ($k$)", ylabel="Signal ($S$)", title="OO Broken Y")

    spec_y = json.loads(fig_y.to_json())
    top_ins, bot_ins = spec_y["axes"][0]["insets"]
    # Top row sits above bottom row in [0..1] bottom-up coords
    assert top_ins["bounds_frac"][1] > bot_ins["bounds_frac"][1]
    assert top_ins["bounds_frac"][3] == pytest.approx(2.0 * bot_ins["bounds_frac"][3])
    assert top_ins["axes"]["config"]["xlim"] == pytest.approx(
        bot_ins["axes"]["config"]["xlim"]
    )
    assert top_ins["axes"]["config"]["x_formatter"] == "Null"
    assert bot_ins["axes"]["config"]["x_formatter"] is None
    _assert_valid_svg(fig_y.to_svg(), expected_text="OO Broken Y")
    _assert_valid_pdf(fig_y.to_pdf())
    _assert_valid_png(fig_y.to_png(dpi=96.0, backend="cpu"))

    # 2. 2D broken X + Y inside one axes slot (no floating interior corner slashes)
    fig_2d, ax_2d = plt.subplots(figsize=(6.2, 5.8))
    bax_2d = ax_2d.broken_axis(
        xlims=[(0.0, 10.0), (90.0, 100.0)],
        ylims=[(0.0, 10.0), (90.0, 100.0)],
        wspace=0.06,
        hspace=0.08,
    )
    assert bax_2d.shape == (2, 2)
    bax_2d.plot(
        [0.0, 5.0, 10.0, 90.0, 95.0, 100.0],
        [1.0, 8.0, 10.0, 90.0, 94.0, 99.0],
        label="Diag",
    )
    bax_2d.axhline(5.0, ls="--", color="#555555")
    bax_2d.axvline(95.0, ls=":", color="#555555")
    bax_2d.format(xlabel="X ($x$)", ylabel="Y ($y$)", title="OO 2D Broken")

    spec_2d = json.loads(fig_2d.to_json())
    insets_2d = spec_2d["axes"][0]["insets"]
    assert len(insets_2d) == 4
    assert {(a["x"], a["y"]) for a in insets_2d[0]["axes"]["annotations"]} == {
        (0.0, 0.0),
        (1.0, 1.0),
    }
    assert {(a["x"], a["y"]) for a in insets_2d[1]["axes"]["annotations"]} == {
        (1.0, 0.0),
        (0.0, 1.0),
    }
    assert {(a["x"], a["y"]) for a in insets_2d[2]["axes"]["annotations"]} == {
        (0.0, 1.0),
        (1.0, 0.0),
    }
    assert {(a["x"], a["y"]) for a in insets_2d[3]["axes"]["annotations"]} == {
        (1.0, 1.0),
        (0.0, 0.0),
    }
    _assert_valid_svg(fig_2d.to_svg(), expected_text="OO 2D Broken")
    _assert_valid_pdf(fig_2d.to_pdf())
    _assert_valid_png(fig_2d.to_png(dpi=96.0, backend="cpu"))

    # 3. Descending IR split-scale via ax.broken_axes() alias
    fig_ir, ax_ir = plt.subplots(figsize=(7.2, 3.6))
    bax_ir = ax_ir.broken_axes(
        xlims=((4000.0, 2000.0, 1.0), (2000.0, 400.0, 2.0)),
        wspace=0.0,
        d=0.015,
    )
    wn = np.array([4000.0, 3000.0, 2500.0, 1500.0, 1000.0, 400.0])
    tr = np.array([0.90, 0.25, 0.80, 0.40, 0.70, 0.95])
    bax_ir.plot(wn, tr, color="#1f77b4", label="IR")
    bax_ir.format(xlabel=r"Wavenumber ($\tilde{\nu}$)", ylabel="Transmittance ($T$)")
    spec_ir = json.loads(fig_ir.to_json())
    ir_hi, ir_lo = spec_ir["axes"][0]["insets"]
    assert ir_hi["axes"]["config"]["invert_x"] is True
    assert ir_lo["axes"]["config"]["invert_x"] is True
    assert ir_hi["axes"]["series"][0]["Line"]["y"][-1] == pytest.approx(0.6)
    assert ir_lo["axes"]["series"][0]["Line"]["y"][0] == pytest.approx(0.6)
    _assert_valid_svg(fig_ir.to_svg())
    _assert_valid_pdf(fig_ir.to_pdf())
    _assert_valid_png(fig_ir.to_png(dpi=96.0, backend="cpu"))


def test_oo_broken_axis_rejects_already_plotted_axes() -> None:
    """Calling ax.broken_axis() on an axes with existing series raises ValueError without data loss."""
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], label="Existing")

    with pytest.raises(ValueError, match="already contains plotted series"):
        ax.broken_axis(xlims=[(0.0, 1.0), (2.0, 3.0)])

    spec = json.loads(fig.to_json())
    assert len(spec["axes"][0]["series"]) == 1
    assert len(spec["axes"][0]["insets"]) == 0
    assert getattr(ax, "_nested_container_hidden", False) is False

    # Validation failure on an empty axes also leaves the axes untouched
    fig_empty, ax_empty = plt.subplots()
    with pytest.raises(ValueError):
        ax_empty.broken_axis()
    spec_empty = json.loads(fig_empty.to_json())
    assert len(spec_empty["axes"][0]["insets"]) == 0
    assert getattr(ax_empty, "_nested_container_hidden", False) is False


def test_oo_broken_axis_preserves_sibling_axes_guides_and_parent_grid_ratios() -> None:
    """Regression: embedded 2-segment broken_axis inside 1x2 figure preserves siblings, guides, and ratios."""
    fig, axs = plt.subplots(ncols=2, width_ratios=[1.0, 1.4], figsize=(9.2, 3.8))
    orig_handle = fig._handle

    # Populate sibling axs[0] with line + scatter + legend + colorbar
    axs[0].plot([0.0, 1.0, 2.0], [1.0, 2.5, 2.0], label="Sibling Line")
    mappable = axs[0].scatter(
        [0.4, 1.2, 1.8],
        [1.4, 2.2, 1.9],
        c=[0.1, 0.5, 0.9],
        cmap="Viridis",
        label="Sibling Scatter",
    )
    axs[0].legend(loc="ul")
    axs[0].colorbar(mappable, loc="b")
    axs[0].format(
        xlabel="Control ($x$)", ylabel="Response ($y$)", title="Sibling Panel"
    )

    # Convert axs[1] into a 2-segment broken X-axis (segment count == parent ncols == 2!)
    bax = axs[1].broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])
    bax.plot(
        [0.0, 4.0, 10.0, 90.0, 96.0, 100.0],
        [0.5, 1.8, 1.2, 2.1, 2.8, 2.4],
        color="#d55e00",
        label="Broken Signal",
    )
    bax.format(
        xlabel="Broken Time ($t$)",
        ylabel="Broken Signal ($S$)",
        title="Broken Panel",
        legend="ur",
    )

    # Parent figure handle identity is preserved (no Figure.subplots replacement!)
    assert fig._handle is orig_handle

    spec = json.loads(fig.to_json())
    # Parent figure grid width_ratios are 100% untouched despite 2 segments matching ncols=2
    assert spec["grid"]["width_ratios"] == pytest.approx([1.0, 1.4])
    assert len(spec["axes"]) == 2
    assert spec["suptitle"] is None

    # Sibling axs[0] still has both series intact
    ax0_spec = spec["axes"][0]
    assert len(ax0_spec["series"]) == 2
    assert ax0_spec["config"]["title"] == "Sibling Panel"

    # Sibling legend, sibling colorbar, and broken-axis legend are all intact
    guide_kinds = [next(iter(g.keys())) for g in spec["guides"]]
    assert guide_kinds.count("Legend") == 2
    assert guide_kinds.count("Colorbar") == 1

    # Host axs[1] is hidden with 2 child broken insets and local panel title
    ax1_spec = spec["axes"][1]
    assert ax1_spec["config"]["title"] == "Broken Panel"
    assert ax1_spec["config"]["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }
    assert len(ax1_spec["insets"]) == 2
    assert ax1_spec["insets"][0]["axes"]["config"]["xlim"] == pytest.approx([0.0, 10.0])
    assert ax1_spec["insets"][1]["axes"]["config"]["xlim"] == pytest.approx(
        [90.0, 100.0]
    )

    # Re-formatting spines on bax still never touches parent width_ratios
    bax.format(spines=True)
    spec_after = json.loads(fig.to_json())
    assert spec_after["grid"]["width_ratios"] == pytest.approx([1.0, 1.4])

    svg = fig.to_svg()
    _assert_valid_svg(svg, expected_text="Sibling Panel")
    assert "Broken Panel" in svg
    assert "Sibling Line" in svg
    assert "Broken Signal" in svg
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


def _parse_svg_viewbox_and_texts(
    svg: str,
) -> tuple[tuple[float, float, float, float], list[tuple[float, float, str]]]:
    root = ET.fromstring(svg)
    vb = tuple(float(v) for v in root.attrib["viewBox"].split())
    assert len(vb) == 4
    texts: list[tuple[float, float, str]] = []
    for elem in root.iter():
        if elem.tag.endswith("text"):
            x = float(elem.attrib["x"])
            y = float(elem.attrib["y"])
            content = "".join(elem.itertext()).strip()
            texts.append((x, y, content))
    return (vb[0], vb[1], vb[2], vb[3]), texts


def _assert_all_svg_texts_in_viewbox(svg: str) -> list[tuple[float, float, str]]:
    (vx, vy, vw, vh), texts = _parse_svg_viewbox_and_texts(svg)
    assert texts, "Expected at least one <text> element in SVG"
    out_of_bounds = [
        (x, y, txt)
        for x, y, txt in texts
        if not (vx <= x <= vx + vw and vy <= y <= vy + vh)
    ]
    assert not out_of_bounds, (
        f"SVG <text> elements escaped viewBox ({vx}, {vy}, {vw}, {vh}): {out_of_bounds}"
    )
    return texts


def test_oo_broken_axis_transactional_rollback_on_invalid_init_fmt() -> None:
    """Failed conversion (invalid xlim or bogus xscale) rolls back host completely."""
    for bad_kw in ({"xlim": (1.0, 2.0)}, {"xscale": "bogus"}):
        fig, axs = plt.subplots(ncols=2, figsize=(8.0, 3.4))
        axs[1].plot([0.0, 1.0, 2.0], [2.0, 3.0, 4.0], label="Sibling")
        host = axs[0]
        before_spec = json.loads(fig.to_json())

        with pytest.raises(ValueError):
            host.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)], **bad_kw)

        after_spec = json.loads(fig.to_json())
        host_after = after_spec["axes"][0]
        assert host_after["insets"] == []
        assert host._insets == []
        assert (
            host_after["config"]["spines"] == before_spec["axes"][0]["config"]["spines"]
        )
        assert (
            host_after["config"]["xticks"] == before_spec["axes"][0]["config"]["xticks"]
        )
        assert (
            host_after["config"]["yticks"] == before_spec["axes"][0]["config"]["yticks"]
        )
        assert getattr(host, "_nested_container_hidden", False) is False
        assert getattr(host, "_broken_axis_converted", False) is False
        # Sibling survived untouched
        assert len(after_spec["axes"][1]["series"]) == 1

        # Host can still be plotted into and rendered normally after rollback
        host.plot([0.0, 1.0, 2.0], [1.0, 4.0, 2.0], label="Recovered")
        host.format(title="Still Works")
        _assert_valid_svg(fig.to_svg(), expected_text="Still Works")


def test_oo_broken_axis_rejects_double_conversion_and_occupied_hosts() -> None:
    """Double conversion and hosts with insets/patches/annotations/twins/panels/guides raise ValueError."""
    # 1. Double conversion must raise and keep only the first 2 insets (never 4)
    fig, ax = plt.subplots()
    bax = ax.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])
    bax.plot([0.0, 5.0, 95.0, 100.0], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="already been converted"):
        ax.broken_axis(xlims=[(0.0, 5.0), (50.0, 60.0)])
    spec = json.loads(fig.to_json())
    assert len(spec["axes"][0]["insets"]) == 2

    # 2. Existing inset
    _fig_in, ax_in = plt.subplots()
    ax_in.inset_axes([0.5, 0.5, 0.4, 0.4], indicate_zoom=False)
    with pytest.raises(ValueError, match="insets"):
        ax_in.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])

    # 3. Existing annotation
    _fig_ann, ax_ann = plt.subplots()
    ax_ann.annotate("Existing", (0.5, 0.5))
    with pytest.raises(ValueError, match="annotations"):
        ax_ann.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])

    # 4. Existing twin axes
    _fig_tw, ax_tw = plt.subplots()
    ax_tw.twinx()
    with pytest.raises(ValueError, match="twin"):
        ax_tw.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])

    # 5. Existing marginal panel
    _fig_pan, ax_pan = plt.subplots()
    ax_pan.panel("r")
    with pytest.raises(ValueError, match="panels"):
        ax_pan.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])

    # 6. Existing patch
    _fig_pat, ax_pat = plt.subplots()
    ax_pat.axvspan(0.2, 0.5)
    with pytest.raises(ValueError, match="patches|series"):
        ax_pat.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])

    # 7. Existing guide (legend) attached directly to host axes
    _fig_lg, ax_lg = plt.subplots()
    ax_lg.legend(labels=["Manual"], loc="ur")
    with pytest.raises(ValueError, match="legend|colorbar"):
        ax_lg.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])


@pytest.mark.parametrize("proj", ["robin", "polar", "3d", "ternary", "taylor"])
def test_oo_broken_axis_rejects_non_cartesian_hosts(proj: str) -> None:
    """Non-Cartesian host projections raise ValueError before mutating the axes."""
    fig, ax = plt.subplots(proj=proj)
    before = json.loads(fig.to_json())
    with pytest.raises(ValueError, match="Cartesian"):
        ax.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])
    after = json.loads(fig.to_json())
    assert after["axes"][0]["insets"] == []
    assert after["axes"][0]["config"] == before["axes"][0]["config"]


def test_oo_broken_axis_spacing_unit_validation() -> None:
    """Embedded ax.broken_axis() rejects physical units and accepts fractions / percentages."""
    for bad_unit in ("10pt", "0.5in", "1cm", "5mm", "1em"):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="physical spacing unit"):
            ax.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)], wspace=bad_unit)
        assert json.loads(fig.to_json())["axes"][0]["insets"] == []

    fig_f, ax_f = plt.subplots()
    ax_f.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)], wspace=0.08)
    ins_f = json.loads(fig_f.to_json())["axes"][0]["insets"]
    gap_f = ins_f[1]["bounds_frac"][0] - (
        ins_f[0]["bounds_frac"][0] + ins_f[0]["bounds_frac"][2]
    )
    assert gap_f == pytest.approx(0.08)

    fig_p, ax_p = plt.subplots()
    ax_p.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)], wspace="8%")
    ins_p = json.loads(fig_p.to_json())["axes"][0]["insets"]
    gap_p = ins_p[1]["bounds_frac"][0] - (
        ins_p[0]["bounds_frac"][0] + ins_p[0]["bounds_frac"][2]
    )
    assert gap_p == pytest.approx(0.08)


def test_oo_broken_axis_slot_isolation_and_per_host_abc() -> None:
    """Embedded BrokenAxes rejects figure-global options and routes abc only to host_ax."""
    fig, axs = plt.subplots(ncols=2, width_ratios=[1.0, 1.5], figsize=(8.8, 3.6))
    axs[1].plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5])
    bax = axs[0].broken_axis(
        xlims=[(0.0, 10.0), (90.0, 100.0)],
        abc=True,
        abcloc="ul",
    )
    bax.plot([0.0, 5.0, 95.0, 100.0], [1.0, 3.0, 2.0, 4.0])

    spec = json.loads(fig.to_json())
    assert spec["abc"] is None
    assert spec["axes"][0]["config"]["abc_override"] == "a."
    assert spec["axes"][1]["config"]["abc_override"] is None

    svg = fig.to_svg()
    assert ">a.<" in svg
    assert ">b.<" not in svg

    before_grid = dict(spec["grid"])
    for bad_kw in (
        {"wspace": 0.8},
        {"hspace": 0.5},
        {"suptitle": "Leaked"},
        {"span": False},
        {"sharex": False},
        {"refwidth": 5.0},
    ):
        with pytest.raises(ValueError, match="Global figure layout"):
            bax.format(**bad_kw)

    after_spec = json.loads(fig.to_json())
    assert after_spec["grid"] == before_grid
    assert after_spec["suptitle"] is None


def test_oo_broken_axis_partial_unbroken_endpoint_tracking() -> None:
    """Setting ymin=1 preserves ymin=1 while auto-expanding ymax across subsequent plots."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bax = ax.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])
    bax.plot([0.0, 5.0, 10.0, 90.0, 95.0, 100.0], [0.0, 3.0, 5.0, 7.0, 9.0, 10.0])
    bax.format(ymin=1.0)

    spec_mid = json.loads(fig.to_json())
    for ins in spec_mid["axes"][0]["insets"]:
        assert ins["axes"]["config"]["ylim"][0] == pytest.approx(1.0)
        assert ins["axes"]["config"]["ylim"][1] >= 10.0

    # Plotting a second series up to y=800 must auto-expand ymax >= 800 while keeping ymin == 1
    bax.plot(
        [0.0, 5.0, 10.0, 90.0, 95.0, 100.0], [2.0, 120.0, 240.0, 500.0, 650.0, 800.0]
    )
    spec_after = json.loads(fig.to_json())
    ylims = [ins["axes"]["config"]["ylim"] for ins in spec_after["axes"][0]["insets"]]
    assert ylims[0] == pytest.approx(ylims[1])
    assert ylims[0][0] == pytest.approx(1.0)
    assert ylims[0][1] >= 800.0

    # Symmetric test for xmin on a Y-broken axis
    fig_y, ax_y = plt.subplots(figsize=(5.0, 5.0))
    bax_y = ax_y.broken_axis(ylims=[(0.0, 10.0), (90.0, 100.0)])
    bax_y.plot([0.0, 5.0, 10.0], [2.0, 92.0, 96.0])
    bax_y.format(xmin=2.0)
    bax_y.plot([4.0, 50.0, 200.0], [4.0, 94.0, 98.0])
    spec_y = json.loads(fig_y.to_json())
    xlims = [ins["axes"]["config"]["xlim"] for ins in spec_y["axes"][0]["insets"]]
    assert xlims[0] == pytest.approx(xlims[1])
    assert xlims[0][0] == pytest.approx(2.0)
    assert xlims[0][1] >= 200.0


def test_broken_axis_spine_refresh_updates_and_clears_owned_slashes() -> None:
    """format(spines=True) adds newly visible outer-spine slashes; spines=False clears them cleanly."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bax = ax.broken_axis(
        xlims=[(0.0, 10.0), (90.0, 100.0)],
        despine=True,
        tilt=60.0,
        d=0.02,
    )
    bax.plot([0.0, 5.0, 10.0, 90.0, 95.0, 100.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    # Initially despine=True -> only bottom spine gets a tilted slash per segment
    spec0 = json.loads(fig.to_json())
    for ins in spec0["axes"][0]["insets"]:
        anns = ins["axes"]["annotations"]
        assert len(anns) == 1
        assert anns[0]["y"] == pytest.approx(0.0)
        assert anns[0]["rotation_deg"] == pytest.approx(-15.0)

    # Enabling all outer spines adds matching top-spine tilted slashes without duplicating bottom slashes
    bax.format(spines=True)
    bax.format(spines=True)  # Idempotency check
    spec1 = json.loads(fig.to_json())
    ins0_1, ins1_1 = spec1["axes"][0]["insets"]
    assert ins0_1["axes"]["config"]["spines"] == {
        "left": True,
        "right": False,
        "top": True,
        "bottom": True,
    }
    assert ins1_1["axes"]["config"]["spines"] == {
        "left": False,
        "right": True,
        "top": True,
        "bottom": True,
    }
    assert {(a["x"], a["y"]) for a in ins0_1["axes"]["annotations"]} == {
        (1.0, 0.0),
        (1.0, 1.0),
    }
    assert {(a["x"], a["y"]) for a in ins1_1["axes"]["annotations"]} == {
        (0.0, 0.0),
        (0.0, 1.0),
    }
    assert all(
        a["rotation_deg"] == pytest.approx(-15.0)
        for ins in (ins0_1, ins1_1)
        for a in ins["axes"]["annotations"]
    )

    # Preserve user-owned annotations while clearing owned break slashes on spines=False
    bax[0, 0].annotate("UserNote", (5.0, 2.5))
    bax.format(spines=False)
    spec2 = json.loads(fig.to_json())
    ins0_2, ins1_2 = spec2["axes"][0]["insets"]
    assert [a["text"] for a in ins0_2["axes"]["annotations"]] == ["UserNote"]
    assert ins1_2["axes"]["annotations"] == []


def test_oo_broken_axis_svg_text_bounds_default_x_y_2d_resize_and_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All SVG <text> elements stay strictly within viewBox and never overlap sibling slots."""
    monkeypatch.setenv("PLOTATO_NO_RC", "1")

    # 1. Exact 7.6 x 3.6 default X-only repro
    fig_x, ax_x = plt.subplots(figsize=(7.6, 3.6))
    bax_x = ax_x.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])
    bax_x.plot([0.0, 5.0, 10.0, 90.0, 95.0, 100.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    bax_x.format(xlabel="XLABEL", ylabel="YLABEL", title="TITLE")
    texts_x = _assert_all_svg_texts_in_viewbox(fig_x.to_svg())
    text_set_x = {t for _, _, t in texts_x}
    assert {"XLABEL", "YLABEL", "TITLE"} <= text_set_x

    # 2. After shrinking via fig.set_size_inches(4.0, 2.0)
    fig_x.set_size_inches(4.0, 2.0)
    _assert_all_svg_texts_in_viewbox(fig_x.to_svg())

    # 3. Y-only break
    fig_y, ax_y = plt.subplots(figsize=(5.0, 5.2))
    bax_y = ax_y.broken_axis(ylims=[(0.0, 10.0), (80.0, 100.0)])
    bax_y.plot([0.0, 5.0, 10.0], [2.0, 88.0, 96.0])
    bax_y.format(xlabel="Y_XLABEL", ylabel="Y_YLABEL", title="Y_TITLE")
    _assert_all_svg_texts_in_viewbox(fig_y.to_svg())

    # 4. 2D X+Y break
    fig_2d, ax_2d = plt.subplots(figsize=(6.2, 5.6))
    bax_2d = ax_2d.broken_axis(
        xlims=[(0.0, 10.0), (90.0, 100.0)],
        ylims=[(0.0, 10.0), (90.0, 100.0)],
    )
    bax_2d.plot([0.0, 5.0, 10.0, 90.0, 95.0, 100.0], [1.0, 6.0, 9.0, 91.0, 95.0, 99.0])
    bax_2d.format(xlabel="XY_XLABEL", ylabel="XY_YLABEL", title="XY_TITLE")
    _assert_all_svg_texts_in_viewbox(fig_2d.to_svg())

    # 5. 1x2 grid: all text inside page and left-slot text does not overlap right sibling plot box / text
    fig_g, axs_g = plt.subplots(ncols=2, figsize=(9.2, 3.8))
    bax_l = axs_g[0].broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])
    bax_l.plot([0.0, 5.0, 10.0, 90.0, 95.0, 100.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    bax_l.format(xlabel="LEFT_X", ylabel="LEFT_Y", title="LEFT_TITLE")
    axs_g[1].plot([0.0, 1.0, 2.0], [2.0, 3.0, 4.0])
    axs_g[1].format(xlabel="RIGHT_X", ylabel="RIGHT_Y", title="RIGHT_TITLE")

    texts_g = _assert_all_svg_texts_in_viewbox(fig_g.to_svg())
    layout_g = json.loads(fig_g._handle.layout_json())
    right_box = layout_g["axes"][1]["plot_box"]
    right_box_x = float(right_box["x"])
    left_texts = {
        txt: x
        for x, _, txt in texts_g
        if txt in {"LEFT_X", "LEFT_Y", "LEFT_TITLE", "90", "95", "100"}
    }
    right_ylabel_x = next(x for x, _, txt in texts_g if txt == "RIGHT_Y")
    assert left_texts, "Expected left broken-axis text elements"
    assert all(x < right_box_x for x in left_texts.values()), (
        f"Left broken-axis text overlapped right sibling plot_box (x={right_box_x}): {left_texts}"
    )
    assert all(x < right_ylabel_x for x in left_texts.values()), (
        f"Left broken-axis text overlapped right sibling ylabel (x={right_ylabel_x}): {left_texts}"
    )


def test_oo_broken_axis_inplace_handle_preserves_sibling_twins_and_ms_mirror() -> None:
    """Spine refresh and failed conversion rollback mutate in place without detaching twins or splitting sibling MS mirror."""
    # 1. Spine refresh path (init spines=True + format(spines=False/True))
    fig, axs = plt.subplots(ncols=2, figsize=(9.0, 3.8))
    twin = axs[1].twinx()
    axs[1].ms_mirror(
        [50.0, 77.0, 105.0],
        [40.0, 100.0, 60.0],
        [50.0, 77.0, 120.0],
        [30.0, 90.0, 50.0],
    )
    orig_handle_id = id(fig._handle)
    sib_before = json.loads(fig.to_json())["axes"][1]
    orig_ms_series_count = len(sib_before["series"])
    assert orig_ms_series_count >= 2
    assert any(None in s["Line"]["x"] for s in sib_before["series"] if "Line" in s)

    bax = axs[0].broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)], spines=True)
    bax.format(spines=False)
    bax.format(spines=True)

    assert id(fig._handle) == orig_handle_id
    assert id(twin._handle) == orig_handle_id
    sib_after_refresh = json.loads(fig.to_json())["axes"][1]
    assert sib_after_refresh == sib_before
    assert len(sib_after_refresh["series"]) == orig_ms_series_count

    twin.plot([0.0, 1.0], [9.0, 10.0])
    spec_after_twin_plot = json.loads(fig.to_json())
    assert len(spec_after_twin_plot["axes"][1]["twin_x"]["series"]) == 1

    # 2. Failed conversion rollback path
    fig_rb, axs_rb = plt.subplots(ncols=2, figsize=(9.0, 3.8))
    twin_rb = axs_rb[1].twinx()
    axs_rb[1].ms_mirror(
        [50.0, 77.0, 105.0],
        [40.0, 100.0, 60.0],
        [50.0, 77.0, 120.0],
        [30.0, 90.0, 50.0],
    )
    rb_handle_id = id(fig_rb._handle)
    rb_before = json.loads(fig_rb.to_json())
    rb_ms_series_count = len(rb_before["axes"][1]["series"])
    assert rb_ms_series_count >= 2
    assert any(
        None in s["Line"]["x"] for s in rb_before["axes"][1]["series"] if "Line" in s
    )

    with pytest.raises(ValueError):
        axs_rb[0].broken_axis(
            xlims=[(0.0, 10.0), (90.0, 100.0)],
            xscale="not-a-valid-scale",
        )

    assert id(fig_rb._handle) == rb_handle_id
    assert id(twin_rb._handle) == rb_handle_id
    rb_after = json.loads(fig_rb.to_json())
    assert rb_after == rb_before
    assert len(rb_after["axes"][1]["series"]) == rb_ms_series_count

    twin_rb.plot([0.0, 1.0], [9.0, 10.0])
    assert len(json.loads(fig_rb.to_json())["axes"][1]["twin_x"]["series"]) == 1


def test_oo_broken_axis_rejects_external_slots_and_mapping_abc() -> None:
    """External slots/mode and mapping-valued abc kwargs are rejected cleanly."""
    # External mode
    fig_ext, ax_ext = plt.subplots()
    ax_ext.set_external(True)
    with pytest.raises(ValueError, match="external"):
        ax_ext.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])

    # External Matplotlib/Seaborn slot
    fig_slot, ax_slot = plt.subplots()
    fig_slot._external_slots[ax_slot._id] = object()
    with pytest.raises(ValueError, match="external"):
        ax_slot.broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])

    # Mapping-valued abc kwargs at creation and in format()
    fig_abc, axs_abc = plt.subplots(ncols=2)
    with pytest.raises(ValueError, match="Mapping-valued ABC"):
        axs_abc[0].broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)], abc={0: "x"})
    assert json.loads(fig_abc.to_json())["axes"][0]["insets"] == []

    bax = axs_abc[0].broken_axis(xlims=[(0.0, 10.0), (90.0, 100.0)])
    for bad_abc in ({"abc": {0: "x"}}, {"abcloc": {0: "ul"}}):
        with pytest.raises(ValueError, match="Mapping-valued ABC"):
            bax.format(**bad_abc)
    spec_abc = json.loads(fig_abc.to_json())
    assert spec_abc["abc"] is None
    assert spec_abc["axes"][1]["config"]["abc_override"] is None
    for ins in spec_abc["axes"][0]["insets"]:
        assert ins["axes"]["config"]["abc_override"] is None

    # Clearing a converted host resets conversion flags so it can be reused
    axs_abc[0].clear()
    bax_reused = axs_abc[0].broken_axis(xlims=[(0.0, 5.0), (50.0, 60.0)])
    bax_reused.plot([0.0, 2.0, 55.0], [1.0, 2.0, 3.0])
    assert len(json.loads(fig_abc.to_json())["axes"][0]["insets"]) == 2
