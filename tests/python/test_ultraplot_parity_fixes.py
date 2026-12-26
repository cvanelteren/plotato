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
        # Vector accents emitted above base letters via rich mathtext (no sunken combining marks)
        assert "D\u0302" not in svg
        assert ">D</text>" in svg
        assert ">λ</text>" in svg
        assert ">α</text>" in svg
        assert '<path d="M ' in svg
        # Positioned tspan spans emitted for subscripts/superscripts
        assert "<tspan" in svg and ">crit</tspan>" in svg
        assert ">switch</tspan>" in svg
        assert ">*</tspan>" in svg
        assert ">±</tspan>" in svg
        assert ">2.4</tspan>" in svg
        assert ">exit</text>" in svg or ">exit</tspan>" in svg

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


class TestDashMarkersAndLinespacing:
    @pytest.mark.parametrize("marker", ["_", "|", "hline", "vline"])
    def test_hline_and_vline_markers_render_across_backends(
        self, marker: str, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots()
        ax.scatter(
            [0.0, 1.0, 2.0],
            [0.2, 0.8, 0.5],
            marker=marker,
            s=64,
            color="#0072B2",
            label=f"mk {marker}",
        )
        ax.plot(
            [0.0, 1.0, 2.0],
            [0.1, 0.4, 0.7],
            marker=marker,
            ms=7,
            lw=1.0,
            color="#D55E00",
        )
        ax.legend(loc="ul")

        svg = fig.to_svg()
        assert "<path" in svg
        pdf_p = tmp_path / f"mk_{marker.replace('|', 'v')}.pdf"
        wgpu_p = tmp_path / f"mk_{marker.replace('|', 'v')}_wgpu.png"
        cpu_p = tmp_path / f"mk_{marker.replace('|', 'v')}_cpu.png"
        fig.save(pdf_p)
        fig.save(wgpu_p, dpi=150, backend="wgpu")
        fig.save(cpu_p, dpi=150, backend="cpu")
        assert pdf_p.stat().st_size > 1000
        assert wgpu_p.stat().st_size > 1000
        assert cpu_p.stat().st_size > 1000

    def test_text_and_annotate_linespacing_controls_bbox_and_svg_dy(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.text(
            0.1,
            0.9,
            "Line A\nLine B\nLine C",
            transform="axes",
            va="top",
            ha="left",
            fontsize=9.0,
            linespacing=1.6,
            bbox=dict(fc="#EEF2FF", ec="#333333", pad=2.0),
        )
        ax.text(
            0.6,
            0.9,
            "Line A\nLine B\nLine C",
            transform="axes",
            va="top",
            ha="left",
            fontsize=9.0,
            linespacing=0.95,
            bbox=dict(fc="#FEF3C7", ec="#333333", pad=2.0),
        )
        ax.annotate(
            "Note 1\nNote 2",
            xy=(0.5, 0.5),
            xytext=(0.3, 0.3),
            linespacing=1.5,
            arrowprops={"arrowstyle": "->", "color": "#222222"},
        )

        svg = fig.to_svg()
        assert 'dy="1.60em"' in svg
        assert 'dy="0.95em"' in svg
        assert 'dy="1.50em"' in svg

        m_wide = re.search(r'<rect[^>]*height="([0-9.]+)"[^>]*fill="#eef2ff"', svg)
        m_tight = re.search(r'<rect[^>]*height="([0-9.]+)"[^>]*fill="#fef3c7"', svg)
        assert m_wide is not None and m_tight is not None
        assert float(m_wide.group(1)) > float(m_tight.group(1)) + 10.0

        fig.save(tmp_path / "ls.pdf")
        fig.save(tmp_path / "ls_wgpu.png", dpi=150, backend="wgpu")
        fig.save(tmp_path / "ls_cpu.png", dpi=150, backend="cpu")


class TestHlinesAxhlineSpinesAndXlabelPos:
    def test_hlines_vlines_axhline_axvline_accept_zorder_and_clip_on(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots()
        # Default axhline/axvline draw behind hlines/vlines; explicit zorder is honored
        ax.axhline(0.5, color="#CFD5DB", ls="--", lw=0.8, zorder=1)
        ax.axvline(0.5, color="#CFD5DB", ls="--", lw=0.8)
        ax.hlines(
            [0.3, 0.7],
            [0.1, 0.2],
            [0.9, 0.8],
            color="#1D4E89",
            lw=2.0,
            zorder=3,
            clip_on=False,
        )
        ax.vlines(
            [0.3, 0.7],
            [0.2, 0.6],
            [0.4, 0.8],
            color="#1A1D21",
            lw=1.8,
            zorder=4,
            clip_on=False,
        )
        ax.axhline(0.9, color="#D55E00", lw=1.2, zorder=10)

        spec = json.loads(fig._handle.to_json())
        patches = spec["axes"][0]["patches"]
        assert patches[0]["HLine"]["zorder"] == 1
        assert patches[1]["VLine"]["zorder"] is None
        assert patches[2]["HLine"]["zorder"] == 10

        svg = fig.to_svg()
        # Default vline (#cfd5db) and zorder=1 hline must appear BEFORE zorder=3 hlines (#1d4e89)
        pos_ref = svg.find('stroke="#cfd5db"')
        pos_data = svg.find('stroke="#1d4e89"')
        pos_top = svg.find('stroke="#d55e00"')
        assert 0 < pos_ref < pos_data < pos_top

        fig.save(tmp_path / "lines.pdf")
        fig.save(tmp_path / "lines_wgpu.png", dpi=150, backend="wgpu")
        fig.save(tmp_path / "lines_cpu.png", dpi=150, backend="cpu")

    def test_yspineloc_none_spine_proxy_and_string_specs(self) -> None:
        # 1. yspineloc="none" must NOT re-enable top/right spines hidden via rc
        old_top = plt.rc["axes.spines.top"]
        old_right = plt.rc["axes.spines.right"]
        try:
            plt.rc["axes.spines.top"] = False
            plt.rc["axes.spines.right"] = False
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1])
            ax.format(yspineloc="none", xspineloc="bottom")
            spec = json.loads(fig._handle.to_json())
            sp = spec["axes"][0]["config"]["spines"]
            assert sp == {"left": False, "right": False, "top": False, "bottom": True}

            # 2. ax.spines["left"].set_visible(False) must actually hide left spine
            fig2, ax2 = plt.subplots()
            ax2.plot([0, 1], [0, 1])
            ax2.spines["left"].set_visible(False)
            spec2 = json.loads(fig2._handle.to_json())
            sp2 = spec2["axes"][0]["config"]["spines"]
            assert sp2 == {"left": False, "right": False, "top": False, "bottom": True}
        finally:
            plt.rc["axes.spines.top"] = old_top
            plt.rc["axes.spines.right"] = old_right

        # 3. String specs spines="bottom", "b", "lb", "bottom, left"
        for spec_str, expected in [
            ("bottom", {"left": False, "right": False, "top": False, "bottom": True}),
            ("b", {"left": False, "right": False, "top": False, "bottom": True}),
            ("lb", {"left": True, "right": False, "top": False, "bottom": True}),
            (
                "bottom, left",
                {"left": True, "right": False, "top": False, "bottom": True},
            ),
        ]:
            fig_s, ax_s = plt.subplots()
            ax_s.plot([0, 1], [0, 1])
            ax_s.format(spines=spec_str)
            sp_s = json.loads(fig_s._handle.to_json())["axes"][0]["config"]["spines"]
            assert sp_s == expected, f"spines={spec_str!r} produced {sp_s}"

    def test_set_xlabel_x_and_set_ylabel_y_position_labels(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 15], [0, 100])
        ax.set_xlabel("Time (years)", x=0.37)
        ax.set_ylabel("Adoption (%)", y=0.75)

        lay = json.loads(fig._handle.layout_json())
        pb = lay["axes"][0]["plot_box"]
        xl = lay["axes"][0]["xlabel"]
        yl = lay["axes"][0]["ylabel"]
        assert xl["x"] == pytest.approx(pb["x"] + 0.37 * pb["width"], abs=0.5)
        assert yl["y"] == pytest.approx(pb["y"] + (1.0 - 0.75) * pb["height"], abs=0.5)


class TestAtsLineageParityFixes:
    def test_descending_x_respects_autoformat_false_and_explicit_xlim(self) -> None:
        # 1. Explicit autoformat=False suppresses descending-x inversion
        fig, ax = plt.subplots()
        ax.plot([60.0, 50.0, 40.0, 25.0], [1.0, 2.0, 3.0, 4.0], autoformat=False)
        spec = json.loads(fig._handle.to_json())
        assert spec["axes"][0]["config"]["invert_x"] is False
        assert ax.xaxis_inverted() is False

        # 2. rc["autoformat"] = False also suppresses descending-x inversion
        old_af = plt.rc["autoformat"]
        try:
            plt.rc["autoformat"] = False
            fig2, ax2 = plt.subplots()
            ax2.plot([60.0, 50.0, 40.0, 25.0], [1.0, 2.0, 3.0, 4.0])
            spec2 = json.loads(fig2._handle.to_json())
            assert spec2["axes"][0]["config"]["invert_x"] is False
            assert ax2.xaxis_inverted() is False
        finally:
            plt.rc["autoformat"] = old_af

        # 3. Subsequent ascending xlim=(25, 60) clears auto-inversion
        fig3, ax3 = plt.subplots()
        ax3.plot([60.0, 50.0, 40.0, 25.0], [1.0, 2.0, 3.0, 4.0])
        assert ax3.xaxis_inverted() is True
        ax3.format(xlim=(25.0, 60.0))
        spec3 = json.loads(fig3._handle.to_json())
        assert spec3["axes"][0]["config"]["invert_x"] is False
        assert ax3.xaxis_inverted() is False

    def test_hollow_markers_in_plot_and_line2d_legend(self, tmp_path: Path) -> None:
        from plotato.patches import Line2D

        fig, ax = plt.subplots()
        ax.plot(
            [0, 1, 2, 3],
            [1.0, 2.0, 1.5, 2.5],
            color="#1D4E89",
            marker="o",
            markersize=7,
            mfc="white",
            mec="#1D4E89",
            mew=1.5,
            label="Observed",
        )
        # Auto-mec when only mfc is provided
        ax.plot(
            [0, 1, 2, 3],
            [0.5, 1.0, 0.8, 1.4],
            color="#D95F02",
            marker="s",
            mfc="white",
            label="Auto edge",
        )
        h = Line2D(
            [0],
            [0],
            color="#1D4E89",
            linestyle="none",
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor="#D95F02",
            markeredgewidth=1.4,
            label="Custom Hollow",
        )
        ax.legend(handles=[h], loc="upper left")

        spec = json.loads(fig._handle.to_json())
        line0 = spec["axes"][0]["series"][0]["Line"]
        assert line0["markerfacecolor"]["r"] == pytest.approx(1.0, abs=0.02)
        assert line0["markeredgecolor"]["b"] > 0.5
        assert line0["markeredgewidth"] == pytest.approx(1.5)

        line1 = spec["axes"][0]["series"][1]["Line"]
        assert line1["markerfacecolor"]["r"] == pytest.approx(1.0, abs=0.02)
        assert line1["markeredgecolor"] is not None

        svg = fig.to_svg()
        assert 'fill="#ffffff"' in svg
        assert 'stroke="#1d4e89"' in svg
        assert 'stroke="#d95f02"' in svg

        fig.save(tmp_path / "hollow.pdf")
        fig.save(tmp_path / "hollow_wgpu.png", dpi=150, backend="wgpu")
        fig.save(tmp_path / "hollow_cpu.png", dpi=150, backend="cpu")

    def test_patch_edgecolor_none_in_legend_draws_no_border(
        self, tmp_path: Path
    ) -> None:
        from plotato.patches import Patch

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        p = Patch(facecolor="#D95F02", edgecolor="none", label="Borderless")
        ax.legend(handles=[p], loc="upper left")

        spec = json.loads(fig._handle.to_json())
        leg_guides = [g["Legend"] for g in spec["guides"] if "Legend" in g]
        assert leg_guides
        entry = leg_guides[0]["entries"][0]
        assert entry["edgecolor"] is not None
        assert entry["edgecolor"]["a"] == pytest.approx(0.0)

        svg = fig.to_svg()
        assert 'fill="#d95f02" stroke="none"' in svg

        fig.save(tmp_path / "patch_none.pdf")
        fig.save(tmp_path / "patch_none_wgpu.png", dpi=150, backend="wgpu")
        fig.save(tmp_path / "patch_none_cpu.png", dpi=150, backend="cpu")

    def test_serif_font_family_honored_in_svg_pdf_and_png(self, tmp_path: Path) -> None:
        from PIL import Image

        old_fam = plt.rc["font.family"]
        old_ser = list(plt.rc["font.serif"])
        try:
            # Baseline sans-serif render
            fig_sans, ax_sans = plt.subplots(figsize=(3.5, 2.2))
            ax_sans.plot([0, 1], [0, 1])
            ax_sans.set_title("Typography Serif Check 123")
            ax_sans.set_xlabel("Time ($t$)")
            sans_png = tmp_path / "sans.png"
            fig_sans.save(sans_png, dpi=150, backend="wgpu")

            # Serif render via rc["font.family"] = "serif" + rc["font.serif"]
            plt.rc["font.family"] = "serif"
            plt.rc["font.serif"] = ["STIXGeneral", "DejaVu Serif"]
            fig_ser, ax_ser = plt.subplots(figsize=(3.5, 2.2))
            ax_ser.plot([0, 1], [0, 1])
            ax_ser.set_title("Typography Serif Check 123")
            ax_ser.set_xlabel("Time ($t$)")

            svg = fig_ser.to_svg()
            assert "STIXGeneral" in svg or "DejaVu Serif" in svg

            ser_pdf = tmp_path / "serif.pdf"
            ser_png = tmp_path / "serif.png"
            fig_ser.save(ser_pdf)
            fig_ser.save(ser_png, dpi=150, backend="wgpu")

            pdf_bytes = ser_pdf.read_bytes()
            # Must embed a serif font (STIX / DejaVuSerif / TeXGyreTermes / LiberationSerif), NOT TeXGyreHeros
            assert b"TeXGyreHeros" not in pdf_bytes
            assert any(
                tok in pdf_bytes
                for tok in (
                    b"STIX",
                    b"DejaVuSerif",
                    b"Termes",
                    b"LiberationSerif",
                    b"NotoSerif",
                    b"Serif",
                )
            )

            # WGPU PNG pixels must differ from sans-serif render
            a_sans = np.asarray(Image.open(sans_png))
            a_ser = np.asarray(Image.open(ser_png))
            assert a_sans.shape == a_ser.shape
            assert int(np.count_nonzero(a_sans != a_ser)) > 50
        finally:
            plt.rc["font.family"] = old_fam
            plt.rc["font.serif"] = old_ser

    def test_fill_between_step_set_drawstyle_and_axvspan_kwargs(
        self, tmp_path: Path
    ) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y1 = np.array([1.0, 2.0, 1.5, 3.0])
        y2 = np.array([0.5, 0.8, 0.6, 1.0])

        fig, ax = plt.subplots()
        ax.fill_between(x, y1, y2, step="post", alpha=0.25, color="#1D4E89")
        ax.fill_between(x, y1 + 2.0, y2 + 2.0, step="pre", alpha=0.25, color="#D95F02")
        ax.fill_between(x, y1 + 4.0, y2 + 4.0, step="mid", alpha=0.25, color="#2CA02C")
        (line,) = ax.plot(x, y1, color="#1D4E89", lw=1.6)
        line.set_drawstyle("steps-post")
        ax.axvspan(1.0, 2.0, color="#888888", alpha=0.2, linewidth=0, zorder=1)
        ax.axhspan(
            0.5,
            1.5,
            color="#cccccc",
            alpha=0.2,
            edgecolor="#333333",
            linewidth=1.0,
            zorder=5,
        )

        spec = json.loads(fig._handle.to_json())
        fb_post = spec["axes"][0]["series"][0]["FillBetween"]
        fb_pre = spec["axes"][0]["series"][1]["FillBetween"]
        fb_mid = spec["axes"][0]["series"][2]["FillBetween"]
        assert len(fb_post["x"]) == 2 * len(x) - 1
        assert len(fb_pre["x"]) == 2 * len(x) - 1
        assert len(fb_mid["x"]) == 2 * len(x)

        line_spec = spec["axes"][0]["series"][3]["Line"]
        assert line_spec["step"] == "Post"

        vspan = spec["axes"][0]["patches"][0]["VSpan"]
        hspan = spec["axes"][0]["patches"][1]["HSpan"]
        assert vspan["linewidth"] == pytest.approx(0.0)
        assert vspan["zorder"] == 1
        assert hspan["linewidth"] == pytest.approx(1.0)
        assert hspan["zorder"] == 5

        fig.save(tmp_path / "step_span.pdf")
        fig.save(tmp_path / "step_span_wgpu.png", dpi=150, backend="wgpu")
        fig.save(tmp_path / "step_span_cpu.png", dpi=150, backend="cpu")

    def test_use_style_dict_and_cycler_prop_cycle(self) -> None:
        from cycler import cycler

        old_grid = plt.rc["grid"]
        old_cyc = plt.rc["cycle"]
        try:
            plt.use_style({"axes.grid": True, "grid.alpha": 0.4})
            plt.rc["axes.prop_cycle"] = cycler(color=["#1D4E89", "#D95F02", "#2CA02C"])
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1])
            ax.plot([0, 1], [1, 0])
            spec = json.loads(fig._handle.to_json())
            c0 = spec["axes"][0]["series"][0]["Line"]["color"]
            c1 = spec["axes"][0]["series"][1]["Line"]["color"]
            # #1D4E89 -> blue dominant; #D95F02 -> red dominant
            assert c0["b"] > c0["r"]
            assert c1["r"] > c1["b"]
        finally:
            plt.rc["grid"] = old_grid
            plt.rc["cycle"] = old_cyc

    def test_axes_legacy_helpers_box_aspect_axis_off_anchor(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 2])
        ax.set_box_aspect(0.75)
        ax.set_anchor("NW")
        assert ax.get_anchor() == "NW"
        ax.set_axis_off()
        spec = json.loads(fig._handle.to_json())
        assert spec["axes"][0]["config"]["axis_on"] is False
        svg_off = fig.to_svg()
        assert "<line " not in svg_off
        ax.set_axis_on()
        spec_on = json.loads(fig._handle.to_json())
        assert spec_on["axes"][0]["config"].get("axis_on", True) is True
        svg_on = fig.to_svg()
        assert "<line " in svg_on


class TestPerturbParityFixes:
    def test_figure_text_and_savefig_facecolor_and_transparent(
        self, tmp_path: Path
    ) -> None:
        from PIL import Image

        fig, ax = plt.subplots(figsize=(4.0, 2.8))
        ax.plot([0, 1, 2], [0, 1, 0.5], color="#1D4E89", lw=1.8)
        ax.format(spines="bottom left", xlabel="Time ($t$)", ylabel="Signal ($y$)")
        # Verify #25 space-separated shorthand "bottom left"
        sp = json.loads(fig._handle.to_json())["axes"][0]["config"]["spines"]
        assert sp == {"left": True, "right": False, "top": False, "bottom": True}

        # Verify #24 Figure.text with rich styling
        fig.text(
            0.5,
            0.96,
            "Figure Banner Title",
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#111827",
        )
        fig.text(
            0.02,
            0.02,
            "Source: synthetic plate",
            ha="left",
            va="bottom",
            fontsize=8,
            color="#555555",
            bbox={"fc": "#F3F4F6", "ec": "#D1D5DB", "pad": 2.0},
        )
        spec = json.loads(fig._handle.to_json())
        assert len(spec["annotations"]) == 2
        assert spec["annotations"][0]["text"] == "Figure Banner Title"

        # Verify SVG, PDF, Typst, and PNG export with facecolor= override and restore
        tinted_svg = tmp_path / "tinted.svg"
        fig.savefig(
            tinted_svg, facecolor="#F5F0E6", edgecolor="none", bbox_inches="tight"
        )
        svg_txt = tinted_svg.read_text(encoding="utf-8")
        assert "Figure Banner Title" in svg_txt
        assert "Source: synthetic plate" in svg_txt
        assert 'fill="#f5f0e6"' in svg_txt

        # Subsequent export without facecolor must NOT retain #F5F0E6
        plain_svg = fig.to_svg()
        assert 'fill="#f5f0e6"' not in plain_svg

        # PNG with facecolor= paints corner pixel with requested color
        tinted_png = tmp_path / "tinted_wgpu.png"
        fig.savefig(tinted_png, dpi=120, backend="wgpu", facecolor="#F5F0E6")
        arr = np.asarray(Image.open(tinted_png))
        assert abs(int(arr[0, 0, 0]) - 0xF5) <= 3
        assert abs(int(arr[0, 0, 1]) - 0xF0) <= 3
        assert abs(int(arr[0, 0, 2]) - 0xE6) <= 3

        # Transparent PNG/SVG export
        trans_png = tmp_path / "trans_cpu.png"
        fig.savefig(trans_png, dpi=100, backend="cpu", transparent=True)
        arr_t = np.asarray(Image.open(trans_png))
        assert int(arr_t[0, 0, 3]) == 0

        # PDF and Typst export succeed with figure text and facecolor
        pdf_p = tmp_path / "banner.pdf"
        fig.savefig(pdf_p, facecolor="#F5F0E6")
        assert pdf_p.stat().st_size > 1500
        typ_src = fig.to_typst()
        assert "Figure Banner Title" in typ_src

    def test_axvspan_paints_behind_plot_and_scatter_by_default(self) -> None:
        fig, ax = plt.subplots()
        ax.axvspan(0.2, 0.6, color="#E2E8F0", alpha=0.6)
        ax.plot([0, 1], [0, 1], color="#1D4E89", lw=2.0)
        ax.scatter([0.4], [0.4], color="#D95F02", s=40)
        ax.axhline(0.5, color="#94A3B8", zorder=1)
        ax.axvline(0.5, color="#94A3B8", zorder=1)
        ax.text(0.5, 0.85, "Above", va="top", fontweight="bold")
        ax.annotate(
            "Pt", xy=(0.4, 0.4), xytext=(0.7, 0.7), va="center", fontweight="bold"
        )
        svg = fig.to_svg()
        assert 0 < svg.find("#e2e8f0") < svg.find("#1d4e89") < svg.find("#d95f02")
