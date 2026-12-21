"""Comprehensive tests for pure-Rust smart label placement (`adjust_text`)
and publication journal layout presets (`journal_preset`, `available_journals`,
`apply_journal`, `subplots(..., journal=..., columns=...)`).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import plotato as plt

SVG_NS = "{http://www.w3.org/2000/svg}"


def _estimate_text_size_pt(
    text: str, font_size_pt: float, bold: bool = False
) -> tuple[float, float]:
    """Mirror `plotato_style::estimate_text_size` for verifying rendered SVG `<text>` boxes."""
    if not text:
        return (0.0, font_size_pt)
    bold_factor = 1.06 if bold else 1.0
    lines = text.split("\n")
    max_w = 0.0
    for line in lines:
        w = 0.0
        for ch in line:
            if ch in "ilI!|.,:;'":
                adv = 0.28
            elif ch in "fjrt()[]-":
                adv = 0.36
            elif ch == " ":
                adv = 0.28
            elif ch in "mwMW":
                adv = 0.84
            elif "A" <= ch <= "Z":
                adv = 0.68
            elif "0" <= ch <= "9":
                adv = 0.56
            else:
                adv = 0.55
            w += adv * font_size_pt * bold_factor
        max_w = max(max_w, w)
    return (max_w, len(lines) * font_size_pt * 1.22)


def _extract_svg_label_boxes(
    svg: str,
    target_labels: set[str],
    *,
    bold: bool = False,
) -> dict[str, tuple[float, float, float, float]]:
    """Parse SVG `<text>` elements matching `target_labels` into `(x0, y0, x1, y1)` AABBs."""
    root = ET.fromstring(svg)
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for elem in root.iter(f"{SVG_NS}text"):
        txt = "".join(elem.itertext()).strip()
        if txt not in target_labels:
            continue
        x = float(elem.attrib["x"])
        y = float(elem.attrib["y"])
        fs_raw = elem.attrib.get("font-size", "8.0").replace("pt", "").replace("px", "")
        fs = float(fs_raw)
        tw, th = _estimate_text_size_pt(txt, fs, bold=bold)
        anchor = elem.attrib.get("text-anchor", "start")
        if anchor == "middle":
            x0, x1 = x - 0.5 * tw, x + 0.5 * tw
        elif anchor == "end":
            x0, x1 = x - tw, x
        else:
            x0, x1 = x, x + tw
        y0, y1 = y - 0.5 * th, y + 0.5 * th
        boxes[txt] = (x0, y0, x1, y1)
    return boxes


def _count_box_overlaps(
    boxes: dict[str, tuple[float, float, float, float]],
) -> list[tuple[str, str]]:
    items = list(boxes.items())
    overlaps: list[tuple[str, str]] = []
    eps = 1e-2
    for i in range(len(items)):
        name_a, (ax0, ay0, ax1, ay1) = items[i]
        for j in range(i + 1, len(items)):
            name_b, (bx0, by0, bx1, by1) = items[j]
            if (
                ax0 + eps < bx1
                and bx0 + eps < ax1
                and ay0 + eps < by1
                and by0 + eps < ay1
            ):
                overlaps.append((name_a, name_b))
    return overlaps


def _extract_clip_box(svg: str) -> tuple[float, float, float, float]:
    """Extract the axes `<clipPath><rect .../>` plot box in SVG point coordinates."""
    root = ET.fromstring(svg)
    for cp in root.iter(f"{SVG_NS}clipPath"):
        for rect in cp.iter(f"{SVG_NS}rect"):
            x = float(rect.attrib["x"])
            y = float(rect.attrib["y"])
            w = float(rect.attrib["width"])
            h = float(rect.attrib["height"])
            if w > 50.0 and h > 50.0:
                return (x, y, x + w, y + h)
    raise AssertionError("Could not locate axes clipPath rect in SVG")


# ---------------------------------------------------------------------------
# Part A: Smart Label Placement (`adjust_text`)
# ---------------------------------------------------------------------------


def test_adjust_text_dense_25_point_cluster_zero_svg_overlaps_and_clamped():
    xs = [0.44 + 0.03 * (i % 5) for i in range(25)]
    ys = [0.44 + 0.03 * (i // 5) for i in range(25)]
    labels = [f"G{i + 1:02d}" for i in range(25)]

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.scatter(xs, ys, s=16, color="#2b5b84")
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), title="Dense 25-Point Cluster")
    placed = ax.adjust_text(
        xs,
        ys,
        labels,
        pad_pt=2.5,
        point_pad_pt=4.0,
        max_iter=150,
        draw_arrows=True,
        fontsize=7.5,
    )

    assert len(placed) == 25
    assert any(p["needs_arrow"] for p in placed)

    svg = fig.to_svg()
    boxes = _extract_svg_label_boxes(svg, set(labels))
    assert len(boxes) == 25, f"Expected all 25 SVG labels, found {len(boxes)}"

    overlaps = _count_box_overlaps(boxes)
    assert overlaps == [], f"Found overlapping SVG <text> boxes: {overlaps}"

    # Verify every label text box stays strictly within the axes clip frame
    px0, py0, px1, py1 = _extract_clip_box(svg)
    for name, (x0, y0, x1, y1) in boxes.items():
        assert x0 >= px0 - 0.5 and x1 <= px1 + 0.5, (
            f"Label {name} X [{x0:.2f}, {x1:.2f}] clipped outside [{px0:.2f}, {px1:.2f}]"
        )
        assert y0 >= py0 - 0.5 and y1 <= py1 + 0.5, (
            f"Label {name} Y [{y0:.2f}, {y1:.2f}] clipped outside [{py0:.2f}, {py1:.2f}]"
        )


def test_adjust_text_coincident_anchors_deterministic_and_leaders():
    xs = [0.5] * 10
    ys = [0.5] * 10
    labels = [f"L{i}" for i in range(10)]

    def _render(draw_arrows: bool) -> tuple[str, list[dict]]:
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        ax.scatter(xs, ys)
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        res = plt.adjust_text(
            ax,
            xs,
            ys,
            labels,
            draw_arrows=draw_arrows,
            arrow_color="#884422",
            arrow_lw=0.8,
            fontsize=8.0,
        )
        return fig.to_svg(), res

    svg1, res1 = _render(draw_arrows=True)
    svg2, res2 = _render(draw_arrows=True)
    assert svg1 == svg2, "Smart label placement must be 100% deterministic"
    assert res1 == res2

    boxes = _extract_svg_label_boxes(svg1, set(labels))
    assert len(boxes) == 10
    assert _count_box_overlaps(boxes) == []
    assert "#884422" in svg1

    svg_no_arrows, _ = _render(draw_arrows=False)
    assert "#884422" not in svg_no_arrows


def test_adjust_text_log_and_symlog_scales():
    xs = [10.0, 11.0, 12.0, 13.0, 14.0, 11.5]
    ys = [100.0, 108.0, 115.0, 104.0, 112.0, 102.0]
    labels = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.scatter(xs, ys)
    ax.format(xscale="log", yscale="log", xlim=(1.0, 1000.0), ylim=(1.0, 10000.0))
    placed = ax.adjust_text(xs, ys, labels, fontsize=8.0)

    assert len(placed) == len(labels)
    for p in placed:
        assert np.isfinite(p["label_x"]) and p["label_x"] > 0.0
        assert np.isfinite(p["label_y"]) and p["label_y"] > 0.0

    svg = fig.to_svg()
    boxes = _extract_svg_label_boxes(svg, set(labels))
    assert len(boxes) == len(labels)
    assert _count_box_overlaps(boxes) == []

    # Symlog test
    fig2, ax2 = plt.subplots(figsize=(5.0, 3.8))
    sx = [-10.0, -9.5, 0.0, 0.2, 10.0, 10.5]
    sy = [-5.0, -4.8, 0.0, 0.1, 5.0, 5.2]
    slbls = ["S1", "S2", "S3", "S4", "S5", "S6"]
    ax2.scatter(sx, sy)
    ax2.format(xscale="symlog", xlim=(-100.0, 100.0), ylim=(-10.0, 10.0))
    ax2.adjust_text(sx, sy, slbls)
    svg2 = fig2.to_svg()
    boxes2 = _extract_svg_label_boxes(svg2, set(slbls))
    assert len(boxes2) == len(slbls)
    assert _count_box_overlaps(boxes2) == []


def test_adjust_text_volcano_and_custom_obstacles_and_errors():
    fc = np.array([-3.1, -2.9, -2.7, -0.2, 0.1, 2.4, 2.5, 2.6, 2.7, 2.8])
    pv = np.array([1e-6, 2e-6, 3e-6, 0.8, 0.5, 1e-7, 1.5e-7, 2e-7, 3e-7, 5e-7])
    y_neglog = -np.log10(pv)
    top_idx = [0, 1, 2, 5, 6, 7, 8, 9]
    top_genes = ["BRCA1", "TP53", "PTEN", "EGFR", "MYC", "HER2", "KRAS", "CDK4"]

    fig, ax = plt.subplots(journal="nature", columns=1.5)
    ax.volcano(fc, pv, top_n_labels=0)
    placed = ax.adjust_text(
        fc[top_idx],
        y_neglog[top_idx],
        top_genes,
        obstacles=(fc, y_neglog),
        bold=True,
        color="#111827",
        arrow_color="#64748b",
    )
    assert len(placed) == len(top_genes)

    svg = fig.to_svg()
    boxes = _extract_svg_label_boxes(svg, set(top_genes), bold=True)
    assert len(boxes) == len(top_genes)
    assert _count_box_overlaps(boxes) == []

    # Export SVG, PDF, PNG all succeed
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-") and len(pdf) > 500
    png = fig.to_png(dpi=120, backend="cpu")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 500

    # Error handling for mismatched lengths & unexpected kwargs
    with pytest.raises(ValueError, match="identical lengths"):
        ax.adjust_text([0.0, 1.0], [0.0], ["A", "B"])
    with pytest.raises(TypeError, match="unexpected keyword"):
        ax.adjust_text([0.0], [0.0], ["A"], bogus_kwarg=123)


# ---------------------------------------------------------------------------
# Part B: One-Line Publication Journal Layout Presets
# ---------------------------------------------------------------------------


EXPECTED_JOURNALS = {
    "nature": (89.0, 120.0, 183.0, "sans-serif", 7.0, 6.0, 8.0, 0.75),
    "science": (55.0, 120.0, 183.0, "sans-serif", 7.0, 6.0, 8.0, 0.75),
    "pnas": (87.0, 114.0, 178.0, "sans-serif", 7.5, 6.5, 8.5, 0.8),
    "ieee": (88.9, 135.4, 181.9, "serif", 8.0, 7.0, 9.0, 0.8),
    "aps": (86.0, 132.0, 178.0, "serif", 8.0, 7.0, 9.0, 0.8),
    "cell": (85.0, 114.0, 174.0, "sans-serif", 7.0, 6.0, 8.0, 0.75),
    "lancet": (85.0, 130.0, 175.0, "sans-serif", 7.5, 6.5, 8.5, 0.75),
    "nejm": (85.0, 130.0, 175.0, "sans-serif", 7.5, 6.5, 8.5, 0.75),
}


def test_available_journals_and_exact_mm_to_inch_dimensions():
    names = plt.available_journals()
    assert set(names) == set(EXPECTED_JOURNALS.keys())
    assert len(names) == 8

    for name, (
        c1,
        c15,
        c2,
        fam,
        lbl_pt,
        tick_pt,
        abc_pt,
        lw,
    ) in EXPECTED_JOURNALS.items():
        for cols, exp_mm in [(1, c1), (1.5, c15), (2, c2)]:
            info = plt.journal_preset(name, columns=cols)
            assert info["name"] == name
            assert info["width_mm"] == pytest.approx(exp_mm, abs=1e-9)
            assert info["width_in"] == pytest.approx(exp_mm / 25.4, abs=1e-9)
            assert info["dpi"] == pytest.approx(300.0)
            assert info["font_family"] == fam
            assert info["label_size"] == pytest.approx(lbl_pt)
            assert info["tick_label_size"] == pytest.approx(tick_pt)
            assert info["abc_size"] == pytest.approx(abc_pt)
            assert info["abc_bold"] is True
            assert info["linewidth"] == pytest.approx(lw)

        info_aspect = plt.journal_preset(name, columns=2, aspect=2.0)
        assert info_aspect["height_in"] == pytest.approx((c2 / 25.4) / 2.0, abs=1e-9)


@pytest.mark.parametrize("journal_name", sorted(EXPECTED_JOURNALS.keys()))
def test_subplots_and_apply_journal_end_to_end_exports(journal_name: str):
    c1, _, c2, fam, _, _, _, _ = EXPECTED_JOURNALS[journal_name]

    fig, ax = plt.subplots(journal=journal_name, columns=2, aspect=1.8)
    ax.plot([0.0, 1.0, 2.0, 3.0], [0.4, 1.5, 1.2, 2.4], label="Signal")
    ax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title=journal_name.upper())

    svg = fig.to_svg()
    assert svg.startswith("<svg ")
    # Verify exact SVG canvas width in points (`width_in * 72`)
    m_w = re.search(r'width="([0-9.]+)', svg)
    assert m_w is not None
    expected_w_pt = (c2 / 25.4) * 72.0
    assert float(m_w.group(1)) == pytest.approx(expected_w_pt, abs=0.5)
    if fam == "serif":
        assert "Serif" in svg or "Times" in svg or "serif" in svg
    else:
        assert "Helvetica" in svg or "Arial" in svg or "sans-serif" in svg

    # Apply 1-column preset dynamically via fig.apply_journal(...)
    fig.apply_journal(journal_name, columns=1, aspect=1.2)
    svg1 = fig.to_svg()
    m_w1 = re.search(r'width="([0-9.]+)', svg1)
    assert m_w1 is not None
    assert float(m_w1.group(1)) == pytest.approx((c1 / 25.4) * 72.0, abs=0.5)

    # PDF + CPU PNG export
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-") and len(pdf) > 400
    png = fig.to_png(dpi=150, backend="cpu")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 400


def test_journal_preset_backward_compat_and_error_handling():
    # Legacy UltraPlot shorthand codes still work cleanly
    fig_nat2, ax_nat2 = plt.subplots(journal="nat2")
    ax_nat2.plot([0, 1], [0, 1])
    svg = fig_nat2.to_svg()
    assert svg.startswith("<svg ")

    # Aliases work (e.g. PRL -> APS)
    prl = plt.journal_preset("PRL", columns=1)
    assert prl["name"] == "aps"
    assert prl["width_mm"] == pytest.approx(86.0)

    # Invalid journal / columns / aspect / overflow raise ValueError WITHOUT mutating FigureSpec
    with pytest.raises(ValueError, match="unknown journal preset"):
        plt.journal_preset("totally_fake_journal")
    with pytest.raises(ValueError, match="columns"):
        plt.journal_preset("nature", columns=0)
    with pytest.raises(ValueError, match="columns"):
        plt.journal_preset("nature", columns=-1)
    with pytest.raises(ValueError, match="columns"):
        plt.journal_preset("nature", columns=float("nan"))
    with pytest.raises(ValueError, match="out-of-range"):
        plt.journal_preset("nature", columns=1e308)
    with pytest.raises(ValueError, match="out-of-range"):
        plt.journal_preset("nature", columns=1, aspect=1e308)
    with pytest.raises(ValueError, match="aspect"):
        plt.journal_preset("nature", columns=1, aspect=-1.0)
    with pytest.raises(ValueError, match="Unknown journal"):
        plt.subplots(journal="totally_fake_journal")
    with pytest.raises(ValueError, match="out-of-range"):
        plt.subplots(journal="nature", columns=1e308)

    fig, _ = plt.subplots(journal="nature", columns=1)
    before_json = fig.to_json()
    for bad_kw in [
        {"name": "totally_fake_journal"},
        {"name": "nature", "columns": 0},
        {"name": "nature", "columns": -1},
        {"name": "nature", "columns": float("nan")},
        {"name": "nature", "columns": 1e308},
        {"name": "nature", "columns": 1, "aspect": 1e308},
    ]:
        with pytest.raises(ValueError):
            fig.apply_journal(**bad_kw)
    after_json = fig.to_json()
    assert after_json == before_json
    assert '"size_in": [\n    null' not in after_json


def test_adjust_text_bare_axes_solved_bounds_and_oob_clamping():
    # Regression #1a: 6 coincident labels at (0.5, 0.5) on bare 5x3 axes (no series)
    # must separate cleanly with 0 SVG <text> overlaps and stay inside the plot box.
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    xs = [0.5] * 6
    ys = [0.5] * 6
    labels = [f"B{i}" for i in range(6)]
    placed = ax.adjust_text(xs, ys, labels, fontsize=8.0)
    assert len(placed) == 6

    svg = fig.to_svg()
    boxes = _extract_svg_label_boxes(svg, set(labels))
    assert len(boxes) == 6
    assert _count_box_overlaps(boxes) == []
    px0, py0, px1, py1 = _extract_clip_box(svg)
    for name, (x0, y0, x1, y1) in boxes.items():
        assert x0 >= px0 - 0.5 and x1 <= px1 + 0.5, f"{name} escaped X plot box"
        assert y0 >= py0 - 0.5 and y1 <= py1 + 0.5, f"{name} escaped Y plot box"

    # Regression #1b: single (10, 20) label on bare 5x3 axes (solved bounds [0, 1] x [0, 1])
    # must clamp cleanly inside the plot box instead of flying to (3344, -3510).
    fig2, ax2 = plt.subplots(figsize=(5.0, 3.0))
    placed2 = ax2.adjust_text([10.0], [20.0], ["FarPt"], fontsize=8.0)
    assert len(placed2) == 1
    assert 0.0 <= placed2[0]["label_x"] <= 1.0
    assert 0.0 <= placed2[0]["label_y"] <= 1.0
    svg2 = fig2.to_svg()
    boxes2 = _extract_svg_label_boxes(svg2, {"FarPt"})
    assert len(boxes2) == 1
    px0, py0, px1, py1 = _extract_clip_box(svg2)
    x0, y0, x1, y1 = boxes2["FarPt"]
    assert x0 >= px0 - 0.5 and x1 <= px1 + 0.5
    assert y0 >= py0 - 0.5 and y1 <= py1 + 0.5


def test_adjust_text_log_scale_filters_unprojectable_anchors_1_to_1():
    # Regression #2: on log scale with x = [-1, 0, 1], returned placements count MUST
    # match emitted SVG annotations count 1-to-1 (only x = 1.0).
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.scatter([0.5, 1.0, 10.0], [1.0, 2.0, 3.0])
    ax.format(xscale="log", xlim=(0.1, 100.0), ylim=(0.0, 5.0))
    placed = ax.adjust_text(
        [-1.0, 0.0, 1.0],
        [2.0, 2.0, 2.0],
        ["NegX", "ZeroX", "PosX"],
        fontsize=8.0,
    )
    assert len(placed) == 1
    assert placed[0]["text"] == "PosX"
    assert np.isfinite(placed[0]["label_x"]) and placed[0]["label_x"] > 0.0

    svg = fig.to_svg()
    boxes = _extract_svg_label_boxes(svg, {"NegX", "ZeroX", "PosX"})
    assert set(boxes.keys()) == {"PosX"}
