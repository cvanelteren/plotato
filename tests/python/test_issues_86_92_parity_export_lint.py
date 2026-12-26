"""End-to-end Python regression tests for issues #86-#92."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from plotato import rc


class TestIssue86ContrastBarAndPatchBackdrops:
    def test_white_annotation_on_dark_bar_passes_and_low_contrast_warns(self) -> None:
        fig, ax = plt.subplots()
        ax.bar([1.0, 2.0], [10.0, 8.0], width=0.8, color="#102030")
        ax.text(1.0, 5.0, "OK", color="white", ha="center", va="center")

        report = fig.check()
        ann_warns = [
            f
            for f in report.findings
            if f.code == "low_text_contrast" and "annotation" in f.message
        ]
        assert ann_warns == []

        # Low-contrast dark annotation inside dark bar still warns
        ax.text(2.0, 4.0, "Low", color="#182838", ha="center", va="center")
        report2 = fig.check()
        ann_warns2 = [
            f
            for f in report2.findings
            if f.code == "low_text_contrast" and "annotation" in f.message
        ]
        assert len(ann_warns2) == 1

    def test_white_annotation_on_dark_patches_passes(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 10.0], [0.0, 10.0], alpha=0.0)
        ax.axhspan(2.0, 4.0, color="#141a24", alpha=1.0)
        ax.axvspan(6.0, 8.0, color="#141a24", alpha=1.0)
        ax.text(3.0, 3.0, "HSpan", color="white", ha="center", va="center")
        ax.text(7.0, 8.0, "VSpan", color="white", ha="center", va="center")

        report = fig.check()
        ann_warns = [
            f
            for f in report.findings
            if f.code == "low_text_contrast" and "annotation" in f.message
        ]
        assert ann_warns == []


class TestIssue87MultiletterMathrmSubscripts:
    def test_multiletter_subscripts_render_without_unicode_latin_or_mono_fallback(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.format(
            xlabel=r"$V_{\mathrm{tip}}, V_{\mathrm{min}}, V_{\mathrm{eff}}, x_{\mathrm{crit}}$",
            ylabel=r"$V_{\mathrm{min}}$",
            title=r"$V_{\mathrm{tip}}$ vs $V_{\mathrm{eff}}$",
        )

        svg = fig.to_svg()
        for sub in ("tip", "min", "eff", "crit"):
            assert f">{sub}</tspan>" in svg
        for bad in ("ₜ", "ᵢ", "ₚ", "ₘ", "ₙ", "ₑ", "ₓ"):
            assert bad not in svg
        assert "Mono" not in svg

        pdf = fig.to_pdf()
        assert pdf.startswith(b"%PDF-") and len(pdf) > 1000
        png = fig.to_png(dpi=96.0)
        assert png.startswith(b"\x89PNG") and len(png) > 500


class TestIssue88UppercaseMathAccents:
    def test_hat_and_tex_accents_use_vector_primitives_across_backends(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0], label=r"$\Delta \ln \hat{D}$")
        ax.format(
            xlabel=r"$\hat{D} + \tilde{D} + \bar{D} + \dot{D} + \ddot{D}$",
            ylabel=r"$\vec{D} + \check{D} + \breve{D} + \acute{D} + \grave{D}$",
        )
        ax.legend(loc="ur")

        svg = fig.to_svg()
        # No sunken Unicode combining circumflex on uppercase D
        assert "D\u0302" not in svg
        assert ">D</text>" in svg
        assert '<path d="M ' in svg

        pdf = fig.to_pdf()
        assert pdf.startswith(b"%PDF-") and len(pdf) > 1500
        rgba_fast = fig.to_rgba(dpi=96.0, fast=True)
        rgba_qual = fig.to_rgba(dpi=96.0, fast=False)
        assert rgba_fast.shape == rgba_qual.shape


class TestIssue89FigureSuptitleStyling:
    def test_suptitle_forwards_color_x_y_ha_va_across_svg_pdf_png(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0])
        fig.suptitle(
            "Left Red Suptitle",
            color="#cc2244",
            x=0.06,
            y=0.95,
            ha="left",
            va="top",
        )

        svg = fig.to_svg()
        assert "#cc2244" in svg
        m = re.search(r"<text[^>]*>Left Red Suptitle</text>", svg)
        assert m is not None
        tag = m.group(0)
        assert 'fill="#cc2244"' in tag
        assert 'text-anchor="start"' in tag

        # Changing y and va shifts vertical placement
        fig2, ax2 = plt.subplots()
        ax2.plot([0.0, 1.0], [0.0, 1.0])
        fig2.suptitle(
            "Lower Right Suptitle",
            color="#1155aa",
            x=0.94,
            y=0.90,
            horizontalalignment="right",
            verticalalignment="bottom",
        )
        svg2 = fig2.to_svg()
        m2 = re.search(r"<text[^>]*>Lower Right Suptitle</text>", svg2)
        assert m2 is not None
        assert 'fill="#1155aa"' in m2.group(0)
        assert 'text-anchor="end"' in m2.group(0)

        # Verify PDF and PNG also render cleanly with colored suptitle
        assert fig.to_pdf().startswith(b"%PDF-")
        rgba = fig.to_rgba(dpi=96.0, fast=True)
        # Red suptitle pixels (#cc2244) must appear near the top-left of the image
        top_left = rgba[: rgba.shape[0] // 4, : rgba.shape[1] // 2]
        red_mask = (
            (top_left[:, :, 0] > 160)
            & (top_left[:, :, 1] < 80)
            & (top_left[:, :, 2] < 110)
        )
        assert int(np.sum(red_mask)) > 10


class TestIssue90ThickLineCapParity:
    def test_thick_line_default_cap_matches_between_cpu_direct_and_wgpu(self) -> None:
        fig, ax = plt.subplots(figsize=(3.0, 1.5))
        ax.plot([2.0, 8.0], [1.0, 1.0], color="#cc1122", linewidth=16.0)
        ax.format(
            xlim=(0.0, 10.0),
            ylim=(0.0, 2.0),
            spines="none",
            xticks=[],
            yticks=[],
            grid=False,
        )

        rgba_cpu = fig.to_rgba(dpi=96.0, fast=True)
        rgba_wgpu = fig.to_rgba(dpi=96.0, fast=False)
        assert rgba_cpu.shape == rgba_wgpu.shape

        def _red_span(arr: np.ndarray) -> tuple[int, int]:
            mask = (arr[:, :, 0] > 160) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
            xs = np.where(mask.any(axis=0))[0]
            assert xs.size > 0
            return int(xs[0]), int(xs[-1])

        cpu_lo, cpu_hi = _red_span(rgba_cpu)
        wgpu_lo, wgpu_hi = _red_span(rgba_wgpu)
        assert abs((cpu_hi - cpu_lo) - (wgpu_hi - wgpu_lo)) <= 2


class TestIssue91RcFontSizeCascade:
    def test_rc_font_size_cascades_and_explicit_overrides_win(self) -> None:
        def _extract_font_size(svg: str, needle: str) -> float:
            m = re.search(
                rf'<text[^>]*font-size="([0-9.]+)"[^>]*>{re.escape(needle)}</text>',
                svg,
            )
            assert m is not None, f"could not find text element for {needle!r}"
            return float(m.group(1))

        with rc.context({"font.size": 13.5}):
            fig, ax = plt.subplots()
            ax.plot([0.0, 1.0], [0.0, 1.0])
            ax.format(xlabel="XLabel", ylabel="YLabel", title="AxTitle")
            fig.suptitle("FigTitle")
            svg = fig.to_svg()

        # Default font.size is 9.0 -> scale = 1.5
        assert _extract_font_size(svg, "XLabel") == pytest.approx(13.5, abs=0.1)
        assert _extract_font_size(svg, "AxTitle") == pytest.approx(15.0, abs=0.1)
        assert _extract_font_size(svg, "FigTitle") == pytest.approx(16.2, abs=0.1)
        # Tick labels (default 8.6) cascade to 8.6 * 1.5 = 12.9
        assert 'font-size="12.90"' in svg

        # Explicit individual overrides must win over the font.size cascade
        with rc.context(
            {
                "font.size": 13.5,
                "axes.labelsize": 11.0,
                "xtick.labelsize": 7.5,
                "axes.titlesize": 16.0,
                "figure.titlesize": 18.0,
            }
        ):
            fig2, ax2 = plt.subplots()
            ax2.plot([0.0, 1.0], [0.0, 1.0])
            ax2.format(xlabel="XLabel", title="AxTitle")
            fig2.suptitle("FigTitle")
            svg2 = fig2.to_svg()

        assert _extract_font_size(svg2, "XLabel") == pytest.approx(11.0, abs=0.1)
        assert _extract_font_size(svg2, "AxTitle") == pytest.approx(16.0, abs=0.1)
        assert _extract_font_size(svg2, "FigTitle") == pytest.approx(18.0, abs=0.1)
        assert 'font-size="7.50"' in svg2


class TestIssue92SvgExplicitAlphabeticBaseline:
    def test_svg_omits_dominant_baseline_central(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0], label="Curve")
        ax.format(xlabel="Time ($t$)", ylabel="Signal ($y$)", title="Panel")
        ax.text(0.5, 0.5, "Note", bbox={"facecolor": "#eeeeee"})
        ax.legend(loc="ur")
        fig.suptitle("Top Title")

        svg = fig.to_svg()
        assert 'dominant-baseline="central"' not in svg
        assert "dominant-baseline=" not in svg
