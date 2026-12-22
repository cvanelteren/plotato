"""Parity regression tests for tipping-perspective figure fixes across SVG, CPU, WGPU, and PDF.

Covers:
1. Patch / series `zorder` interleaving (including `FancyBboxPatch` cards and curved `FancyArrowPatch` shafts).
2. Matplotlib CCW-positive text rotation (`ax.text`, `ax.annotate`, `fig.text`).
3. Inline mathtext variable italics (`"Driving force ($x$)"`) with TeX upright exceptions.
4. `ax.text(..., fontstyle="italic")` and `style="italic"` (plus `ax.annotate` & `fig.text`).
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import plotato as plt
from plotato.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)


def _has_pdf_rasterizer() -> bool:
    try:
        import fitz  # noqa: F401 # type: ignore[import-untyped]

        return True
    except ImportError:
        return shutil.which("pdftoppm") is not None


def _png_bytes_to_rgb(png_bytes: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))


def _pdf_bytes_to_rgb(pdf_bytes: bytes, dpi: int = 144) -> np.ndarray:
    """Rasterize the first page of `pdf_bytes` to an RGB numpy array via PyMuPDF or Poppler `pdftoppm`."""
    try:
        import fitz  # type: ignore[import-untyped]

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            page = doc[0]
            mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            return (
                np.frombuffer(pix.samples, dtype=np.uint8)
                .reshape(pix.height, pix.width, 3)
                .copy()
            )
        finally:
            doc.close()
    except ImportError:
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "out.pdf"
            prefix = Path(td) / "page"
            pdf_path.write_bytes(pdf_bytes)
            subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-r",
                    str(dpi),
                    "-singlefile",
                    str(pdf_path),
                    str(prefix),
                ],
                check=True,
                capture_output=True,
            )
            return np.asarray(Image.open(prefix.with_suffix(".png")).convert("RGB"))


def _render_all_raster_backends(
    fig: plt.Figure, dpi: int = 144
) -> dict[str, np.ndarray]:
    pdf_bytes = fig.to_pdf()
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 200
    out: dict[str, np.ndarray] = {
        "cpu": _png_bytes_to_rgb(fig.to_png(dpi=dpi, backend="cpu")),
    }
    if _has_pdf_rasterizer():
        out["pdf"] = _pdf_bytes_to_rgb(pdf_bytes, dpi=dpi)
    try:
        out["wgpu"] = _png_bytes_to_rgb(fig.to_png(dpi=dpi, backend="wgpu"))
    except RuntimeError:
        pass
    return out


def _force_cpu_svg_fallback(ax: plt.Axes) -> None:
    """Add an invisible hatched patch so `can_render_direct_cpu` falls back to SVG+resvg."""
    ax.add_rect(
        0.0, 0.0, 1e-4, 1e-4, facecolor="none", edgecolor="none", alpha=0.0, hatch="/"
    )


def _ink_slant_dx(img: np.ndarray) -> float:
    """Return `(mean_x of top 30% ink rows) - (mean_x of bottom 30% ink rows)` for dark glyphs."""
    dark = np.any(img < 140, axis=-1)
    ys, xs = np.where(dark)
    assert xs.size > 30, f"Expected dark glyph ink, found only {xs.size} pixels"
    y0, y1 = int(ys.min()), int(ys.max())
    h = max(1, y1 - y0)
    top_mask = ys <= y0 + 0.30 * h
    bot_mask = ys >= y1 - 0.30 * h
    assert np.any(top_mask) and np.any(bot_mask)
    return float(xs[top_mask].mean() - xs[bot_mask].mean())


# ---------------------------------------------------------------------------
# 1. Patch / series zorder interleaving
# ---------------------------------------------------------------------------


class TestPatchSeriesZorderInterleaving:
    def test_fancy_bbox_zorder1_behind_plot_and_curved_arrow_zorder4(self) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[])

        card = FancyBboxPatch(
            (0.10, 0.10),
            0.80,
            0.80,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor="#ffffff",
            edgecolor="#333333",
            linewidth=1.2,
            zorder=1,
        )
        ax.add_patch(card)

        ax.plot([0.20, 0.80], [0.50, 0.50], color="#ee1111", linewidth=4.5, zorder=4)

        arrow = FancyArrowPatch(
            (0.22, 0.25),
            (0.78, 0.75),
            connectionstyle="arc3,rad=0.28",
            arrowstyle="-|>",
            mutation_scale=16.0,
            color="#1144ee",
            linewidth=3.5,
            zorder=4,
        )
        ax.add_patch(arrow)

        svg = fig.to_svg()
        card_m = re.search(r'<polygon[^>]*fill="#ffffff"', svg, re.IGNORECASE)
        red_m = re.search(
            r'<(?:polyline|path|line)[^>]*stroke="#ee1111"', svg, re.IGNORECASE
        )
        blue_shaft_m = re.search(
            r'<(?:polyline|path|line)[^>]*stroke="#1144ee"', svg, re.IGNORECASE
        )
        blue_head_m = re.search(r'<polygon[^>]*fill="#1144ee"', svg, re.IGNORECASE)
        assert card_m is not None, "Expected white FancyBboxPatch polygon in SVG"
        assert red_m is not None, "Expected red plot polyline in SVG"
        assert blue_shaft_m is not None, (
            "Expected blue curved arrow shaft polyline in SVG"
        )
        assert blue_head_m is not None, "Expected blue curved arrowhead polygon in SVG"
        assert card_m.start() < red_m.start(), (
            "zorder=1 card must draw BEFORE zorder=4 plot"
        )
        assert card_m.start() < blue_shaft_m.start(), (
            "zorder=1 card must draw BEFORE zorder=4 curved arrow shaft"
        )
        assert blue_shaft_m.start() < blue_head_m.start(), (
            "curved arrow head should draw over shaft"
        )

        # Verify actual rendered pixels across CPU, PDF, and WGPU
        for name, img in _render_all_raster_backends(fig, dpi=120).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            blue_px = int(
                np.sum((img[..., 2] > 180) & (img[..., 0] < 80) & (img[..., 1] < 120))
            )
            assert red_px > 400, (
                f"[{name}] Expected red zorder=4 line visible over white card, got {red_px}px"
            )
            assert blue_px > 400, (
                f"[{name}] Expected blue zorder=4 curved arrow shaft visible over white card, got {blue_px}px"
            )

    def test_fancy_bbox_zorder5_hides_plot_zorder2(self) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[])

        ax.plot([0.20, 0.80], [0.50, 0.50], color="#ee1111", linewidth=5.0, zorder=2)
        card = FancyBboxPatch(
            (0.10, 0.10),
            0.80,
            0.80,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor="#ffffff",
            edgecolor="#333333",
            linewidth=1.2,
            zorder=5,
        )
        ax.add_patch(card)

        svg = fig.to_svg()
        red_m = re.search(
            r'<(?:polyline|path|line)[^>]*stroke="#ee1111"', svg, re.IGNORECASE
        )
        card_m = re.search(r'<polygon[^>]*fill="#ffffff"', svg, re.IGNORECASE)
        assert red_m is not None and card_m is not None
        assert red_m.start() < card_m.start(), (
            "zorder=2 plot must draw BEFORE zorder=5 card"
        )

        for name, img in _render_all_raster_backends(fig, dpi=120).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            assert red_px == 0, (
                f"[{name}] Expected zorder=5 white card to hide zorder=2 red line, got {red_px}px"
            )

    @pytest.mark.parametrize("kind", ["rect", "circle", "polygon", "straight_arrow"])
    def test_all_patch_primitives_honor_explicit_zorder(self, kind: str) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[])

        if kind == "rect":
            ax.add_patch(
                Rectangle(
                    (0.1, 0.1),
                    0.8,
                    0.8,
                    facecolor="#ffffff",
                    edgecolor="#333333",
                    zorder=1,
                )
            )
            ax.plot([0.2, 0.8], [0.5, 0.5], color="#ee1111", lw=4.5, zorder=4)
        elif kind == "circle":
            ax.add_patch(
                Circle(
                    (0.5, 0.5), 0.4, facecolor="#ffffff", edgecolor="#333333", zorder=1
                )
            )
            ax.plot([0.2, 0.8], [0.5, 0.5], color="#ee1111", lw=4.5, zorder=4)
        elif kind == "polygon":
            ax.add_patch(
                Polygon(
                    [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)],
                    facecolor="#ffffff",
                    edgecolor="#333333",
                    zorder=1,
                )
            )
            ax.plot([0.2, 0.8], [0.5, 0.5], color="#ee1111", lw=4.5, zorder=4)
        else:
            ax.add_patch(
                Rectangle(
                    (0.1, 0.1),
                    0.8,
                    0.8,
                    facecolor="#ffffff",
                    edgecolor="#333333",
                    zorder=1,
                )
            )
            ax.add_patch(
                FancyArrowPatch(
                    (0.2, 0.5),
                    (0.8, 0.5),
                    arrowstyle="-|>",
                    mutation_scale=14,
                    color="#ee1111",
                    lw=4.0,
                    zorder=4,
                )
            )

        for name, img in _render_all_raster_backends(fig, dpi=110).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            assert red_px > 250, (
                f"[{name}/{kind}] Expected zorder=4 red ink over zorder=1 white patch, got {red_px}px"
            )


# ---------------------------------------------------------------------------
# 2. Matplotlib CCW-positive text rotation sign
# ---------------------------------------------------------------------------


class TestTextRotationSign:
    def test_rotation_90_emits_svg_neg90_and_reads_bottom_to_top_across_backends(
        self,
    ) -> None:
        # Heavy start ("MMMM") and tiny end ("."):
        #   rotation=+90 (CCW, bottom-to-top) -> heavy "MMMM" sits at BOTTOM (larger y in screen Y-down)
        #   rotation=-90 (CW, top-to-bottom)  -> heavy "MMMM" sits at TOP    (smaller y in screen Y-down)
        fig_ccw, ax_ccw = plt.subplots(figsize=(3.5, 3.5))
        ax_ccw.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_ccw.text(
            0.5,
            0.5,
            "MMMM      .",
            rotation=90,
            fontsize=22,
            ha="center",
            va="center",
            color="black",
        )

        fig_cw, ax_cw = plt.subplots(figsize=(3.5, 3.5))
        ax_cw.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_cw.text(
            0.5,
            0.5,
            "MMMM      .",
            rotation=-90,
            fontsize=22,
            ha="center",
            va="center",
            color="black",
        )

        svg_ccw = fig_ccw.to_svg()
        svg_cw = fig_cw.to_svg()
        assert 'transform="rotate(-90.00,' in svg_ccw, (
            f"Expected rotate(-90.00 in SVG, got:\n{svg_ccw}"
        )
        assert 'transform="rotate(90.00,' in svg_cw, (
            f"Expected rotate(90.00 in SVG, got:\n{svg_cw}"
        )

        ccw_imgs = _render_all_raster_backends(fig_ccw, dpi=120)
        cw_imgs = _render_all_raster_backends(fig_cw, dpi=120)
        for name in ccw_imgs:
            ys_ccw = np.where(np.any(ccw_imgs[name] < 140, axis=-1))[0]
            ys_cw = np.where(np.any(cw_imgs[name] < 140, axis=-1))[0]
            assert ys_ccw.size > 100 and ys_cw.size > 100
            h = ccw_imgs[name].shape[0]
            mean_ccw = float(ys_ccw.mean())
            mean_cw = float(ys_cw.mean())
            assert mean_ccw > 0.5 * h + 8.0, (
                f"[{name}] rotation=90 should put start 'MMMM' in lower half (y > {0.5 * h + 8:.1f}), got {mean_ccw:.1f}"
            )
            assert mean_cw < 0.5 * h - 8.0, (
                f"[{name}] rotation=-90 should put start 'MMMM' in upper half (y < {0.5 * h - 8:.1f}), got {mean_cw:.1f}"
            )

    def test_rotation_45_tilts_upward_right_across_backends(self) -> None:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[])
        ax.text(
            0.5,
            0.5,
            "UPWARD RIGHT",
            rotation=45,
            fontsize=18,
            ha="center",
            va="center",
            color="black",
        )

        svg = fig.to_svg()
        assert 'transform="rotate(-45.00,' in svg

        for name, img in _render_all_raster_backends(fig, dpi=120).items():
            ys, xs = np.where(np.any(img < 140, axis=-1))
            assert xs.size > 100
            # In Y-down coordinates, tilting upward-right means larger x correlates with smaller y (cov < 0)
            cov_xy = float(np.cov(xs.astype(float), ys.astype(float))[0, 1])
            assert cov_xy < -100.0, (
                f"[{name}] rotation=+45 must tilt upward-right (cov(x, y_down) < 0), got {cov_xy:.1f}"
            )

    def test_rotation_vertical_and_annotate_and_figure_text(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        ax.text(0.2, 0.5, "Vert", rotation="vertical")
        ax.annotate("Ann90", xy=(0.5, 0.5), rotation=90)
        fig.text(0.85, 0.5, "Fig45", rotation=45)
        svg = fig.to_svg()
        assert svg.count('transform="rotate(-90.00,') >= 2
        assert 'transform="rotate(-45.00,' in svg


# ---------------------------------------------------------------------------
# 3. Inline mathtext variable italics
# ---------------------------------------------------------------------------


class TestInlineMathtextItalics:
    def test_xlabel_and_text_italicize_variables_and_keep_upright_exceptions(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.5))
        ax.plot([0, 1], [0, 1])
        ax.format(xlabel="Driving force ($x$)", ylabel="System state ($y$)")
        ax.text(0.5, 0.75, "Driving force ($x$)", ha="center")
        ax.text(0.5, 0.55, r"$\mathrm{x}$", ha="center")
        ax.text(0.5, 0.35, r"$\sin(x)$", ha="center")
        ax.text(0.5, 0.15, r"$2 + 3$", ha="center")

        svg = fig.to_svg()
        # Both xlabel and ax.text emit italic <tspan> on x and upright prose around it
        assert svg.count('Driving force (<tspan font-style="italic">x</tspan>)') == 2, (
            f"Expected both xlabel and ax.text to italicize $x$ in SVG:\n{svg}"
        )
        assert 'System state (<tspan font-style="italic">y</tspan>)' in svg
        # \sin(x): upright sin(, italic x, upright )
        assert 'sin(<tspan font-style="italic">x</tspan>)' in svg
        # \mathrm{x} and $2 + 3$ remain completely upright
        assert re.search(r">x</text>", svg) is not None, (
            "Expected upright \\mathrm{x} in SVG"
        )
        assert re.search(r">2 \+ 3</text>", svg) is not None, (
            "Expected upright $2 + 3$ in SVG"
        )

    def test_inline_math_italic_glyph_slant_across_cpu_pdf_wgpu(self) -> None:
        fig_it, ax_it = plt.subplots(figsize=(2.5, 2.5))
        ax_it.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_it.text(
            0.5, 0.5, "$I$", fontsize=54, ha="center", va="center", color="black"
        )

        fig_rm, ax_rm = plt.subplots(figsize=(2.5, 2.5))
        ax_rm.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_rm.text(
            0.5,
            0.5,
            r"$\mathrm{I}$",
            fontsize=54,
            ha="center",
            va="center",
            color="black",
        )

        it_imgs = _render_all_raster_backends(fig_it, dpi=144)
        rm_imgs = _render_all_raster_backends(fig_rm, dpi=144)
        for name in it_imgs:
            dx_it = _ink_slant_dx(it_imgs[name])
            dx_rm = _ink_slant_dx(rm_imgs[name])
            assert dx_it > 3.0, (
                f"[{name}] Expected italic $I$ to slant right (dx > 3px), got {dx_it:.2f}px"
            )
            assert abs(dx_rm) < 1.2, (
                f"[{name}] Expected upright \\mathrm{{I}} to be vertical (|dx| < 1.2px), got {dx_rm:.2f}px"
            )


# ---------------------------------------------------------------------------
# 4. ax.text(..., fontstyle="italic") / style="italic"
# ---------------------------------------------------------------------------


class TestTextFontstyleItalic:
    @pytest.mark.parametrize("kwarg", ["fontstyle", "style"])
    def test_text_fontstyle_and_style_italic_across_all_backends(
        self, kwarg: str
    ) -> None:
        fig_it, ax_it = plt.subplots(figsize=(2.8, 2.5))
        ax_it.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_it.text(
            0.5,
            0.5,
            "IIII",
            fontsize=54,
            ha="center",
            va="center",
            color="black",
            **{kwarg: "italic"},
        )

        fig_up, ax_up = plt.subplots(figsize=(2.8, 2.5))
        ax_up.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_up.text(
            0.5,
            0.5,
            "IIII",
            fontsize=54,
            ha="center",
            va="center",
            color="black",
            **{kwarg: "normal"},
        )

        svg_it = fig_it.to_svg()
        svg_up = fig_up.to_svg()
        assert 'font-style="italic"' in svg_it
        assert 'font-style="italic"' not in svg_up

        it_imgs = _render_all_raster_backends(fig_it, dpi=144)
        up_imgs = _render_all_raster_backends(fig_up, dpi=144)
        for name in it_imgs:
            dx_it = _ink_slant_dx(it_imgs[name])
            dx_up = _ink_slant_dx(up_imgs[name])
            assert dx_it > 3.0, (
                f"[{name}/{kwarg}] Expected italic slant > 3px, got {dx_it:.2f}px"
            )
            assert abs(dx_up) < 1.2, (
                f"[{name}/{kwarg}] Expected upright |slant| < 1.2px, got {dx_up:.2f}px"
            )

    def test_annotate_and_figure_text_support_fontstyle_italic(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        ax.annotate("Italic ann", xy=(0.4, 0.5), fontstyle="italic")
        fig.text(0.5, 0.92, "Italic fig", style="italic")

        svg = fig.to_svg()
        assert svg.count('font-style="italic"') >= 2
        assert fig.to_pdf().startswith(b"%PDF-")
        assert fig.to_png(dpi=96, backend="cpu").startswith(b"\x89PNG\r\n\x1a\n")


# ---------------------------------------------------------------------------
# 5. Audit regression tests (unstyled arrows, rotated clipping, twin/Taylor zorder,
#    rotated rich math pivot, outer-italic + upright math)
# ---------------------------------------------------------------------------


class TestAuditRegressions:
    @pytest.mark.parametrize(
        "extra_kw", [{}, {"fontstyle": "normal"}, {"style": "normal"}]
    )
    def test_unstyled_short_arrow_preserves_full_shaft_and_alignment(
        self, extra_kw: dict[str, str]
    ) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.5))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[])
        ax.annotate(
            "HELLO",
            xy=(0.4, 0.5),
            xytext=(0.3, 0.5),
            arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 2.0},
            **extra_kw,
        )

        svg = fig.to_svg()
        # Native unstyled arrow draws text with text-anchor="end" (right-aligned left of tail)
        # and emits a full ~25+ pt shaft line between xytext and xy.
        assert 'text-anchor="end"' in svg, (
            f"Expected native auto-right text anchor in SVG:\n{svg}"
        )
        line_m = re.search(
            r'<line[^>]*x1="([0-9.]+)"[^>]*y1="([0-9.]+)"[^>]*x2="([0-9.]+)"[^>]*y2="([0-9.]+)"',
            svg,
        )
        assert line_m is not None, f"Expected native arrow shaft <line> in SVG:\n{svg}"
        x1, y1, x2, y2 = (float(line_m.group(i)) for i in range(1, 5))
        shaft_len = float(np.hypot(x2 - x1, y2 - y1))
        assert shaft_len > 18.0, (
            f"Expected full unclipped shaft (>18 pt), got {shaft_len:.2f} pt"
        )

    @pytest.mark.parametrize(
        "arrowprops",
        [
            {"arrowstyle": "->", "color": "#111111", "lw": 2.0},
            {
                "arrowstyle": "-|>",
                "connectionstyle": "arc3,rad=.1",
                "color": "#111111",
                "lw": 2.0,
            },
        ],
    )
    @pytest.mark.parametrize("force_fallback", [False, True])
    def test_rotated_text_arrow_clipping_stops_outside_rotated_bbox(
        self, arrowprops: dict[str, object], force_fallback: bool
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 4.0))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[])
        ax.annotate(
            "WWWWWW",
            xy=(0.5, 0.9),
            xytext=(0.5, 0.43),
            rotation=90,
            fontsize=16,
            ha="center",
            va="center",
            color="#ee1111",
            bbox={"facecolor": "none", "edgecolor": "#1133ee", "pad": 2, "lw": 1},
            arrowprops=dict(arrowprops),
        )
        if force_fallback:
            _force_cpu_svg_fallback(ax)

        for name, img in _render_all_raster_backends(fig, dpi=144).items():
            blue_mask = (img[..., 2] > 170) & (img[..., 0] < 90) & (img[..., 1] < 120)
            black_mask = (img[..., 0] < 70) & (img[..., 1] < 70) & (img[..., 2] < 70)
            blue_ys = np.where(blue_mask)[0]
            black_ys = np.where(black_mask)[0]
            assert blue_ys.size > 50, f"[{name}] Expected blue rotated bbox border"
            assert black_ys.size > 20, (
                f"[{name}] Expected black arrow ink above rotated bbox"
            )
            top_blue_y = int(blue_ys.min())
            max_black_y = int(black_ys.max())
            assert max_black_y <= top_blue_y + 1, (
                f"[{name}] Arrow shaft penetrated rotated blue bbox "
                f"(max_black_y={max_black_y} > top_blue_y={top_blue_y})"
            )

    @pytest.mark.parametrize("twin_kind", ["twinx", "twiny", "extra_twinx"])
    def test_twin_axes_zorder_interleaving_across_backends(
        self, twin_kind: str
    ) -> None:
        # Case A: zorder=1 white card behind zorder=4 red line + blue curved arrow
        fig_a, host_a = plt.subplots(figsize=(4.2, 3.2))
        host_a.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        if twin_kind == "twinx":
            tw_a = host_a.twinx()
            tw_a.format(ylim=(0.0, 1.0), spines="none", yticks=[])
        elif twin_kind == "twiny":
            tw_a = host_a.twiny()
            tw_a.format(xlim=(0.0, 1.0), spines="none", xticks=[])
        else:
            t1 = host_a.twinx()
            t1.format(ylim=(0.0, 1.0), spines="none", yticks=[])
            tw_a = host_a.twinx()
            tw_a.format(ylim=(0.0, 1.0), spines="none", yticks=[])

        tw_a.add_patch(
            FancyBboxPatch(
                (0.10, 0.10),
                0.80,
                0.80,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor="#ffffff",
                edgecolor="#333333",
                linewidth=1.2,
                zorder=1,
            )
        )
        tw_a.plot([0.20, 0.80], [0.50, 0.50], color="#ee1111", linewidth=4.5, zorder=4)
        tw_a.add_patch(
            FancyArrowPatch(
                (0.22, 0.25),
                (0.78, 0.75),
                connectionstyle="arc3,rad=0.25",
                arrowstyle="-|>",
                mutation_scale=15.0,
                color="#1144ee",
                linewidth=3.5,
                zorder=4,
            )
        )

        for name, img in _render_all_raster_backends(fig_a, dpi=110).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            blue_px = int(
                np.sum((img[..., 2] > 180) & (img[..., 0] < 80) & (img[..., 1] < 120))
            )
            assert red_px > 250, (
                f"[{name}/{twin_kind}] Expected zorder=4 red line over card, got {red_px}px"
            )
            assert blue_px > 250, (
                f"[{name}/{twin_kind}] Expected zorder=4 blue arrow over card, got {blue_px}px"
            )

        # Case B: zorder=5 white card hides zorder=2 red line
        fig_b, host_b = plt.subplots(figsize=(4.2, 3.2))
        host_b.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        if twin_kind == "twinx":
            tw_b = host_b.twinx()
            tw_b.format(ylim=(0.0, 1.0), spines="none", yticks=[])
        elif twin_kind == "twiny":
            tw_b = host_b.twiny()
            tw_b.format(xlim=(0.0, 1.0), spines="none", xticks=[])
        else:
            t1 = host_b.twinx()
            t1.format(ylim=(0.0, 1.0), spines="none", yticks=[])
            tw_b = host_b.twinx()
            tw_b.format(ylim=(0.0, 1.0), spines="none", yticks=[])

        tw_b.plot([0.20, 0.80], [0.50, 0.50], color="#ee1111", linewidth=5.0, zorder=2)
        tw_b.add_patch(
            FancyBboxPatch(
                (0.10, 0.10),
                0.80,
                0.80,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor="#ffffff",
                edgecolor="#333333",
                linewidth=1.2,
                zorder=5,
            )
        )

        for name, img in _render_all_raster_backends(fig_b, dpi=110).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            assert red_px == 0, (
                f"[{name}/{twin_kind}] Expected zorder=5 card to hide zorder=2 red line, got {red_px}px"
            )

    def test_taylor_axes_zorder_interleaving_across_backends(self) -> None:
        # Case A: zorder=1 card behind zorder=4 red line + blue curved arrow
        fig_a, ax_a = plt.subplots(figsize=(4.2, 3.8), proj="taylor")
        ax_a.format(std_max=2.0)
        ax_a.add_patch(
            FancyBboxPatch(
                (0.25, 0.25),
                1.0,
                1.0,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#ffffff",
                edgecolor="#333333",
                linewidth=1.2,
                zorder=1,
            )
        )
        ax_a.plot([0.35, 1.15], [0.75, 0.75], color="#ee1111", linewidth=4.5, zorder=4)
        ax_a.add_patch(
            FancyArrowPatch(
                (0.40, 0.40),
                (1.05, 1.05),
                connectionstyle="arc3,rad=0.22",
                arrowstyle="-|>",
                mutation_scale=14.0,
                color="#1144ee",
                linewidth=3.5,
                zorder=4,
            )
        )

        for name, img in _render_all_raster_backends(fig_a, dpi=110).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            blue_px = int(
                np.sum((img[..., 2] > 180) & (img[..., 0] < 80) & (img[..., 1] < 120))
            )
            assert red_px > 180, (
                f"[{name}/taylor] Expected zorder=4 red line over card, got {red_px}px"
            )
            assert blue_px > 180, (
                f"[{name}/taylor] Expected zorder=4 blue arrow over card, got {blue_px}px"
            )

        # Case B: zorder=5 card hides zorder=2 red line
        fig_b, ax_b = plt.subplots(figsize=(4.2, 3.8), proj="taylor")
        ax_b.format(std_max=2.0)
        ax_b.plot([0.35, 1.15], [0.75, 0.75], color="#ee1111", linewidth=5.0, zorder=2)
        ax_b.add_patch(
            FancyBboxPatch(
                (0.25, 0.25),
                1.0,
                1.0,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#ffffff",
                edgecolor="#333333",
                linewidth=1.2,
                zorder=5,
            )
        )

        for name, img in _render_all_raster_backends(fig_b, dpi=110).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            assert red_px == 0, (
                f"[{name}/taylor] Expected zorder=5 card to hide zorder=2 red line, got {red_px}px"
            )

    @pytest.mark.parametrize("target", ["axes", "figure"])
    @pytest.mark.parametrize(
        "font_family", [None, "Arial, DejaVu Sans Mono", "DejaVu Serif"]
    )
    def test_rotated_rich_mathtext_stays_inside_bbox(
        self, target: str, font_family: str | None
    ) -> None:
        with plt.rc.context({"font.family": font_family} if font_family else {}):
            fig, ax = plt.subplots(figsize=(3.5, 3.5))
            ax.format(
                xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
            )
            kw = {
                "rotation": 90,
                "fontsize": 18,
                "ha": "center",
                "va": "top",
                "color": "#ee1111",
                "bbox": {
                    "facecolor": "none",
                    "edgecolor": "#1133ee",
                    "pad": 3,
                    "lw": 1.2,
                },
            }
            if target == "axes":
                ax.text(0.5, 0.5, r"$\frac{x^2}{y}$", **kw)
            else:
                fig.text(0.5, 0.5, r"$\frac{x^2}{y}$", **kw)

            for name, img in _render_all_raster_backends(fig, dpi=144).items():
                blue_mask = (
                    (img[..., 2] > 170) & (img[..., 0] < 90) & (img[..., 1] < 120)
                )
                red_mask = (img[..., 0] > 170) & (img[..., 1] < 90) & (img[..., 2] < 90)
                bys, bxs = np.where(blue_mask)
                rys, rxs = np.where(red_mask)
                assert bys.size > 40, (
                    f"[{name}/{target}/{font_family}] Expected blue bbox"
                )
                assert rys.size > 20, (
                    f"[{name}/{target}/{font_family}] Expected red rotated math ink"
                )
                assert rxs.min() >= bxs.min() - 1 and rxs.max() <= bxs.max() + 1, (
                    f"[{name}/{target}/{font_family}] Math X [{rxs.min()}, {rxs.max()}] "
                    f"escaped blue box X [{bxs.min()}, {bxs.max()}]"
                )
                assert rys.min() >= bys.min() - 1 and rys.max() <= bys.max() + 1, (
                    f"[{name}/{target}/{font_family}] Math Y [{rys.min()}, {rys.max()}] "
                    f"escaped blue box Y [{bys.min()}, {bys.max()}]"
                )

    @pytest.mark.parametrize("force_fallback", [False, True])
    def test_outer_italic_preserves_explicit_upright_math_across_backends(
        self, force_fallback: bool
    ) -> None:
        fig_mix, ax_mix = plt.subplots(figsize=(5.5, 2.2))
        ax_mix.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_mix.text(
            0.5,
            0.5,
            r"Note: $\mathrm{III} + \sin(x) + 2\Omega$",
            fontsize=18,
            ha="center",
            va="center",
            style="italic",
        )
        svg = fig_mix.to_svg()
        assert 'font-style="italic"' in svg
        assert '<tspan font-style="normal">III' in svg, (
            f"Expected upright \\mathrm{{III}} in SVG:\n{svg}"
        )
        assert "sin(" in svg and 'font-style="normal"' in svg
        assert "2Ω" in svg or "2&#x3a9;" in svg or "Ω</tspan>" in svg

        # Pixel-level slant check: \mathrm{III} inside outer style="italic" MUST stay vertical!
        fig_up, ax_up = plt.subplots(figsize=(2.8, 2.5))
        ax_up.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_up.text(
            0.5,
            0.5,
            r"$\mathrm{III}$",
            fontsize=54,
            ha="center",
            va="center",
            color="black",
            style="italic",
        )
        if force_fallback:
            _force_cpu_svg_fallback(ax_up)

        fig_it, ax_it = plt.subplots(figsize=(2.8, 2.5))
        ax_it.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_it.text(
            0.5,
            0.5,
            "III",
            fontsize=54,
            ha="center",
            va="center",
            color="black",
            style="italic",
        )
        if force_fallback:
            _force_cpu_svg_fallback(ax_it)

        up_imgs = _render_all_raster_backends(fig_up, dpi=144)
        it_imgs = _render_all_raster_backends(fig_it, dpi=144)
        for name in up_imgs:
            dx_up = _ink_slant_dx(up_imgs[name])
            dx_it = _ink_slant_dx(it_imgs[name])
            assert abs(dx_up) < 1.2, (
                f"[{name}/fallback={force_fallback}] Expected upright \\mathrm{{III}} inside outer "
                f"style='italic' (|dx| < 1.2px), got {dx_up:.2f}px"
            )
            assert dx_it > 3.0, (
                f"[{name}/fallback={force_fallback}] Expected outer italic prose 'III' to slant "
                f"(dx > 3px), got {dx_it:.2f}px"
            )
