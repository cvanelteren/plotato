"""Regression tests for the 6 UltraPlot/Matplotlib parity fixes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

import plotato as plt


class TestLegendCenterLocations:
    @pytest.mark.parametrize(
        "loc",
        [
            "cr",
            "center right",
            "center_right",
            "center-right",
            "cl",
            "center left",
            "center_left",
            "center-left",
            "c",
            "center",
        ],
    )
    def test_center_legend_locations_accepted_and_positioned(self, loc: str) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 0], label="curve")
        ax.legend(loc=loc)
        svg = fig.to_svg()
        assert "curve" in svg
        lay = json.loads(fig._handle.layout_json())
        assert len(lay["legends"]) == 1
        pb = lay["axes"][0]["plot_box"]
        lr = lay["legends"][0]["box_rect"]
        pb_cy = pb["y"] + 0.5 * pb["height"]
        lr_cy = lr["y"] + 0.5 * lr["height"]
        # Vertically centered inside the axes
        assert abs(lr_cy - pb_cy) < 2.0
        if loc in ("cl", "center left", "center_left", "center-left"):
            assert lr["x"] < pb["x"] + 0.35 * pb["width"]
        elif loc in ("cr", "center right", "center_right", "center-right"):
            assert lr["x"] + lr["width"] > pb["x"] + 0.65 * pb["width"]
        else:
            pb_cx = pb["x"] + 0.5 * pb["width"]
            lr_cx = lr["x"] + 0.5 * lr["width"]
            assert abs(lr_cx - pb_cx) < 2.0


class TestColorbarWidthUnits:
    def test_bottom_colorbar_float_width_in_inches_renders_visible_strip(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots()
        data = np.linspace(0.0, 1.2, 24).reshape(4, 6)
        im = ax.imshow(data, cmap="YlGnBu", vmin=0.0, vmax=1.2)
        ax.colorbar(im, loc="b", width=0.12, label="Probe lift")

        lay = json.loads(fig._handle.layout_json())
        assert len(lay["colorbars"]) == 1
        bar = lay["colorbars"][0]["bar_rect"]
        # 0.12 in = 8.64 pt (NOT 0.12 pt!)
        assert bar["height"] == pytest.approx(0.12 * 72.0, rel=0.05)
        assert bar["width"] > 40.0

        png = tmp_path / "cb.png"
        fig.save(png, dpi=150)
        assert png.stat().st_size > 1000

    def test_figure_colorbar_width_in_inches_and_string_pt(self) -> None:
        fig, ax = plt.subplots()
        im = ax.imshow(np.arange(16, dtype=float).reshape(4, 4), cmap="viridis")
        fig.colorbar(im, loc="b", width=0.15)
        lay = json.loads(fig._handle.layout_json())
        bar = lay["colorbars"][0]["bar_rect"]
        assert bar["height"] == pytest.approx(0.15 * 72.0, rel=0.05)

        fig2, ax2 = plt.subplots()
        im2 = ax2.imshow(np.arange(16, dtype=float).reshape(4, 4), cmap="viridis")
        ax2.colorbar(im2, loc="b", width="10pt")
        lay2 = json.loads(fig2._handle.layout_json())
        assert lay2["colorbars"][0]["bar_rect"]["height"] == pytest.approx(
            10.0, rel=0.05
        )


class TestAutoReverseMultiBranchAndXlim:
    def test_cubic_cusp_does_not_auto_invert_x_with_multi_branch_or_explicit_xlim(
        self,
    ) -> None:
        fig, ax = plt.subplots()
        u = 0.8
        y_grid = np.linspace(-1.55, 1.55, 400)
        h_curve = y_grid**3 - 3.0 * (u**2) * y_grid
        stable_lo = y_grid <= -u
        stable_hi = y_grid >= u
        unstable = (~stable_lo) & (~stable_hi)

        # Stable branches have increasing h; unstable branch has strictly decreasing h
        ax.plot(h_curve[stable_lo], y_grid[stable_lo])
        ax.plot(h_curve[stable_hi], y_grid[stable_hi])
        ax.plot(h_curve[unstable], y_grid[unstable])
        ax.format(xlim=(-1.8, 1.8), ylim=(-1.55, 1.55))

        assert not ax.xaxis_inverted()
        spec = json.loads(fig._handle.to_json())
        assert spec["axes"][0]["config"]["invert_x"] is False

    def test_explicit_ascending_xlim_clears_prior_auto_inversion(self) -> None:
        fig, ax = plt.subplots()
        # Single decreasing series triggers auto-reverse initially
        ax.plot([3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0])
        assert ax.xaxis_inverted()

        # Explicit ascending xlim clears auto-inversion unless xreverse=True
        ax.format(xlim=(0.0, 3.0))
        assert not ax.xaxis_inverted()
        spec = json.loads(fig._handle.to_json())
        assert spec["axes"][0]["config"]["invert_x"] is False

    def test_explicit_xreverse_true_honored_with_ascending_xlim(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        ax.format(xlim=(0.0, 2.0), xreverse=True)
        assert ax.xaxis_inverted()
        spec = json.loads(fig._handle.to_json())
        assert spec["axes"][0]["config"]["invert_x"] is True

    def test_decreasing_then_increasing_series_clears_auto_inversion(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([3.0, 2.0, 1.0], [1.0, 2.0, 3.0])
        assert ax.xaxis_inverted()
        ax.plot([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
        assert not ax.xaxis_inverted()


class TestMathAccentsAndPositionedScripts:
    def test_hats_and_non_unicode_scripts_render_cleanly_in_svg_pdf_and_png(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label=r"$\hat{D}, \hat{\lambda}, \hat{\alpha}$")
        ax.format(
            title=r"$x_{\mathrm{crit}}, r_{\mathrm{switch}}, x^*, h_\pm, t_{2.4}$",
            xlabel=r"Estimate $\hat{\lambda}_{\mathrm{exit}}$",
            ylabel=r"Threshold $x_{\mathrm{crit}}$",
        )
        ax.legend(loc="ur")

        svg = fig.to_svg()
        # No raw LaTeX accent leakage or literal fallback strings
        assert r"\hat" not in svg
        assert "x_(crit)" not in svg
        assert "r_(switch)" not in svg
        assert "x^*" not in svg
        assert "h_±" not in svg
        assert "t_(2.4)" not in svg
        assert "λ_(exit)" not in svg
        # Combining circumflex present for D, λ, α
        assert "D\u0302" in svg
        assert "λ\u0302" in svg
        assert "α\u0302" in svg
        # Positioned tspan spans emitted for subscripts/superscripts
        assert "<tspan" in svg and ">crit</tspan>" in svg
        assert ">switch</tspan>" in svg
        assert ">*</tspan>" in svg
        assert ">±</tspan>" in svg
        assert ">2.4</tspan>" in svg

        # Also verify PDF, CPU PNG, and WGPU PNG render cleanly without errors
        pdf_path = tmp_path / "math.pdf"
        cpu_png = tmp_path / "math_cpu.png"
        wgpu_png = tmp_path / "math_wgpu.png"
        fig.save(pdf_path)
        fig.save(cpu_png, dpi=150, backend="cpu")
        fig.save(wgpu_png, dpi=150, backend="wgpu")
        assert pdf_path.stat().st_size > 1000
        assert cpu_png.stat().st_size > 1000
        assert wgpu_png.stat().st_size > 1000


class TestAnnotateKwargsAndMultilineBbox:
    def test_annotate_accepts_va_and_fontweight(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 0])
        ax.annotate(
            "Peak",
            xy=(1.0, 1.0),
            xytext=(1.3, 0.8),
            va="top",
            ha="left",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#222222"},
        )
        ax.annotate(
            "Direct",
            xy=(0.5, 0.5),
            va="bottom",
            weight="bold",
        )
        svg = fig.to_svg()
        assert "Peak" in svg
        assert "Direct" in svg
        assert 'font-weight="bold"' in svg

    def test_multiline_text_va_top_bbox_stays_inside_top_spine(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots(refwidth=3.85, refaspect=1.12)
        ax.plot([0, 10], [0, 1.5])
        ax.format(xlim=(0, 10), ylim=(0, 1.8))
        summary_box = (
            "N06 Gate-Flip AUROC:\n"
            "  $P_t$: 0.99 (15% noise: 0.96)\n"
            "  Passive $x_t$-CSD: 0.51\n"
            "N07 Tail AUROC: 0.98\n"
            "  Hill $\\hat{\\alpha}$: 2.35 vs 8.10"
        )
        ax.text(
            0.96,
            0.93,
            summary_box,
            transform="axes",
            va="top",
            ha="right",
            fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8E1", ec="#8D6E63", lw=0.8),
        )

        lay = json.loads(fig._handle.layout_json())
        pb = lay["axes"][0]["plot_box"]
        svg = fig.to_svg()

        # Find the cream callout box rect (#fff8e1) and verify its top is below the top spine!
        m = re.search(
            r'<rect x="([0-9.\-]+)" y="([0-9.\-]+)" width="([0-9.\-]+)" height="([0-9.\-]+)"[^>]*fill="#fff8e1"',
            svg,
        )
        assert m is not None, "Expected cream callout bbox <rect> in SVG"
        rect_y = float(m.group(2))
        rect_h = float(m.group(4))
        assert rect_y >= pb["y"], (
            f"bbox top ({rect_y:.2f}) protruded past top spine ({pb['y']:.2f})"
        )
        assert rect_y + rect_h <= pb["y"] + pb["height"]

        # Verify PDF and PNG render cleanly too
        fig.save(tmp_path / "bbox.pdf")
        fig.save(tmp_path / "bbox.png", dpi=150)
