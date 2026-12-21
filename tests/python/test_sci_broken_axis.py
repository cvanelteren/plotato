"""Tests for pure-Rust broken and split-scale axes (ascending, descending, 2D, and data splitting)."""

from __future__ import annotations

import json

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
