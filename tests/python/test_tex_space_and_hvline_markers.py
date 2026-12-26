r"""Regression tests for Plotato 0.5.0 parity fixes:

1. TeX command-terminating space in mathtext (`$\Delta x$`, `$\alpha y$`, `$\partial t$`,
   `$\nabla f$`, `$\hbar \omega$`, `$\frac{\Delta x}{\Delta t}$`, `$\Delta x_i$`) while
   preserving explicit spacing (`$\Delta\ x$`), upright math functions (`$\sin x$`),
   binary operators/relations (`$\theta + 1$`, `$\mathbb{E}[X] \in \mathbb{R}$`, `$a \times b$`,
   `$x \to y$`), and `\text{...}` prose spaces across SVG, CPU PNG, WGPU PNG, PDF, and Typst.
2. Native `"_"` (`HLine`) and `"|"` (`VLine`) markers in `ax.plot`, `ax.scatter`,
   format strings (`"r_"`, `"b|"`), `Line2D` handles, and `ax.legend()` / `fig.legend()`
   across SVG, CPU PNG, WGPU PNG, PDF, and Typst.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import plotato as plt
from plotato.patches import Line2D


def _has_pdf_rasterizer() -> bool:
    try:
        import fitz  # noqa: F401 # type: ignore[import-untyped]

        return True
    except ImportError:
        return shutil.which("pdftoppm") is not None


def _has_typst() -> bool:
    return shutil.which("typst") is not None


def _png_bytes_to_rgb(png_bytes: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))


def _pdf_bytes_to_rgb(pdf_bytes: bytes, dpi: int = 144) -> np.ndarray:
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


def _extract_pdf_text(pdf_bytes: bytes) -> str | None:
    try:
        import fitz  # type: ignore[import-untyped]

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            return "\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()
    except ImportError:
        if shutil.which("pdftotext") is None:
            return None
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "out.pdf"
            pdf_path.write_bytes(pdf_bytes)
            proc = subprocess.run(
                ["pdftotext", str(pdf_path), "-"],
                check=True,
                capture_output=True,
                text=True,
            )
            return proc.stdout


def _force_cpu_svg_fallback(ax: plt.Axes) -> None:
    """Add an invisible hatched patch so `can_render_direct_cpu` falls back to SVG+resvg."""
    ax.add_rect(
        0.0, 0.0, 1e-4, 1e-4, facecolor="none", edgecolor="none", alpha=0.0, hatch="/"
    )


def _render_all_backends(
    fig: plt.Figure,
    ax_for_fallback: plt.Axes | None = None,
    dpi: int = 144,
    include_typst: bool = True,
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
    if include_typst and _has_typst():
        out["typst"] = _png_bytes_to_rgb(fig.to_png(dpi=dpi, backend="typst"))
    if ax_for_fallback is not None:
        _force_cpu_svg_fallback(ax_for_fallback)
        out["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=dpi, backend="cpu"))
    return out


def _ink_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    assert xs.size > 0, "Expected non-empty ink mask"
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


# ---------------------------------------------------------------------------
# Fix 1: TeX command-terminating space in mathtext
# ---------------------------------------------------------------------------


class TestTexCommandTerminatingSpace:
    def test_svg_swallows_command_space_and_preserves_explicit_and_operator_spaces(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines="none", xticks=[], yticks=[]
        )
        ax.text(0.1, 0.90, r"$\Delta x$", fontsize=14)
        ax.text(0.1, 0.78, r"$\alpha y$", fontsize=14)
        ax.text(0.1, 0.66, r"$\partial t$", fontsize=14)
        ax.text(0.1, 0.54, r"$\nabla f$", fontsize=14)
        ax.text(0.1, 0.42, r"$\hbar \omega$", fontsize=14)
        ax.text(0.1, 0.30, r"$\frac{\Delta x}{\Delta t}$", fontsize=14)
        ax.text(0.1, 0.18, r"$\Delta x_i$", fontsize=14)

        ax.text(0.55, 0.90, r"$\Delta\ x$", fontsize=14)
        ax.text(0.55, 0.78, r"$\sin x$", fontsize=14)
        ax.text(0.55, 0.66, r"$\theta + 1$", fontsize=14)
        ax.text(0.55, 0.54, r"$\mathbb{E}[X] \in \mathbb{R}$", fontsize=14)
        ax.text(0.55, 0.42, r"$a \times b$", fontsize=14)
        ax.text(0.55, 0.30, r"$x \to y$", fontsize=14)
        ax.text(0.55, 0.18, r"$\text{hello world}$", fontsize=14)

        svg = fig.to_svg()

        # Swallowed command-terminating spaces
        plain_texts = [
            re.sub(r"<[^>]+>", "", m)
            for m in re.findall(r"<text[^>]*>(.*?)</text>", svg, re.DOTALL)
        ]
        assert 'Δ<tspan font-style="italic">x</tspan>' in svg
        assert '<tspan font-style="italic">αy</tspan>' in svg
        assert '∂<tspan font-style="italic">t</tspan>' in svg
        assert "∇f" in plain_texts
        assert re.search(r'>∇</tspan><tspan[^>]*font-style="italic">f</tspan>', svg)
        assert 'ℏ<tspan font-style="italic">ω</tspan>' in svg
        assert (
            'Δ<tspan font-style="italic">x</tspan><tspan font-size="' in svg
            and ">i</tspan>" in svg
        )
        assert '∂ <tspan font-style="italic">t</tspan>' not in svg
        assert "∇ f" not in plain_texts
        assert 'ℏ <tspan font-style="italic">ω</tspan>' not in svg
        assert "α y" not in plain_texts

        # Rich 2D fraction spans must not contain a space after Δ
        assert re.search(r">Δ </text>", svg) is None

        # Preserved explicit, operator, relation, function, and prose spaces
        assert 'Δ <tspan font-style="italic">x</tspan>' in svg
        assert 'sin <tspan font-style="italic">x</tspan>' in svg
        assert '<tspan font-style="italic">θ</tspan> + 1' in svg
        assert "hello world" in plain_texts
        assert "×" in svg
        assert "→" in svg
        assert "∈" in svg

        # PDF text extraction check when fitz or pdftotext is available
        pdf_bytes = fig.to_pdf()
        assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 400
        pdf_text = _extract_pdf_text(pdf_bytes)
        if pdf_text is not None:
            assert "Δx" in pdf_text, f"Expected 'Δx' in PDF text, got:\n{pdf_text}"
            assert "αy" in pdf_text, f"Expected 'αy' in PDF text, got:\n{pdf_text}"
            assert "∂t" in pdf_text, f"Expected '∂t' in PDF text, got:\n{pdf_text}"
            assert "hello world" in pdf_text

    def test_tight_delta_x_is_narrower_than_explicit_space_across_all_backends(
        self,
    ) -> None:
        fig_tight, ax_tight = plt.subplots(figsize=(3.0, 1.8))
        ax_tight.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines="none", xticks=[], yticks=[]
        )
        ax_tight.text(
            0.5, 0.5, r"$\Delta x$", ha="center", va="center", fontsize=26, color="#000"
        )

        fig_spaced, ax_spaced = plt.subplots(figsize=(3.0, 1.8))
        ax_spaced.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines="none", xticks=[], yticks=[]
        )
        ax_spaced.text(
            0.5,
            0.5,
            r"$\Delta\ x$",
            ha="center",
            va="center",
            fontsize=26,
            color="#000",
        )

        tight_imgs = _render_all_backends(fig_tight, ax_tight, dpi=144)
        spaced_imgs = _render_all_backends(fig_spaced, ax_spaced, dpi=144)

        for name in tight_imgs:
            tx0, _, tx1, _ = _ink_bbox(np.any(tight_imgs[name] < 140, axis=-1))
            sx0, _, sx1, _ = _ink_bbox(np.any(spaced_imgs[name] < 140, axis=-1))
            w_tight = tx1 - tx0
            w_spaced = sx1 - sx0
            assert w_spaced >= w_tight + 5, (
                f"[{name}] Expected $\\Delta\\ x$ (w={w_spaced}px) strictly wider than "
                f"$\\Delta x$ (w={w_tight}px)"
            )

    def test_fraction_delta_x_over_delta_t_renders_cleanly_across_all_backends(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(3.2, 2.2))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines="none", xticks=[], yticks=[]
        )
        ax.text(
            0.5,
            0.5,
            r"$\frac{\Delta x}{\Delta t} + \sin x$",
            ha="center",
            va="center",
            fontsize=20,
            color="#000",
        )

        typ_src = fig.to_typst()
        assert "frac(Delta x, Delta t)" in typ_src
        assert "sin x" in typ_src

        imgs = _render_all_backends(fig, ax, dpi=120)
        for name, img in imgs.items():
            dark = int(np.sum(np.any(img < 140, axis=-1)))
            assert dark > 200, (
                f"[{name}] Expected visible fraction+sin glyph ink, got {dark}px"
            )


# ---------------------------------------------------------------------------
# Fix 2: Native "_" (HLine) and "|" (VLine) markers across all renderers
# ---------------------------------------------------------------------------


class TestHLineAndVLineMarkers:
    def test_format_strings_and_aliases_parse_to_hline_and_vline(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.plot([0.0, 1.0], [1.0, 1.0], "r_", label="fmt hline")
        ax.plot([0.0, 1.0], [2.0, 2.0], "b|", label="fmt vline")
        ax.scatter([0.5], [3.0], marker="_", color="C0", label="scatter hline")
        ax.scatter([0.5], [4.0], marker="|", color="C1", label="scatter vline")
        ax.scatter([0.5], [5.0], marker="hline", color="C2", label="alias hline")
        ax.scatter([0.5], [6.0], marker="vline", color="C3", label="alias vline")

        spec = json.loads(fig.to_json())
        series = spec["axes"][0]["series"]
        assert series[0]["Line"]["marker"] == "HLine"
        assert series[1]["Line"]["marker"] == "VLine"
        assert series[2]["Scatter"]["marker"] == "HLine"
        assert series[3]["Scatter"]["marker"] == "VLine"
        assert series[4]["Scatter"]["marker"] == "HLine"
        assert series[5]["Scatter"]["marker"] == "VLine"

    @pytest.mark.parametrize("api", ["plot", "scatter"])
    def test_hline_wider_than_tall_and_vline_taller_than_wide_across_all_backends(
        self, api: str
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 3.0))
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines="none",
            xticks=[],
            yticks=[],
        )
        if api == "plot":
            ax.plot(
                [0.25],
                [0.50],
                linestyle="none",
                marker="_",
                markersize=22.0,
                color="#ee1111",
            )
            ax.plot(
                [0.75],
                [0.50],
                linestyle="none",
                marker="|",
                markersize=22.0,
                color="#1133ee",
            )
        else:
            ax.scatter([0.25], [0.50], s=484.0, marker="_", color="#ee1111")
            ax.scatter([0.75], [0.50], s=484.0, marker="|", color="#1133ee")

        svg = fig.to_svg()
        assert 'stroke="#ee1111"' in svg.lower()
        assert 'stroke="#1133ee"' in svg.lower()

        imgs = _render_all_backends(fig, ax, dpi=144)
        for name, img in imgs.items():
            red = (img[:, :, 0] > 170) & (img[:, :, 1] < 90) & (img[:, :, 2] < 90)
            blue = (img[:, :, 2] > 170) & (img[:, :, 0] < 90) & (img[:, :, 1] < 110)

            rx0, ry0, rx1, ry1 = _ink_bbox(red)
            rw, rh = rx1 - rx0 + 1, ry1 - ry0 + 1
            assert rw > 1.8 * rh and rw >= 16, (
                f"[{name}/{api}] HLine '_' must be clearly wider than tall, got {rw}x{rh}"
            )

            bx0, by0, bx1, by1 = _ink_bbox(blue)
            bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
            assert bh > 1.8 * bw and bh >= 16, (
                f"[{name}/{api}] VLine '|' must be clearly taller than wide, got {bw}x{bh}"
            )

    def test_scatter_hline_vline_with_explicit_edgecolor_and_transparent_face(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 2.8))
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines="none",
            xticks=[],
            yticks=[],
        )
        ax.scatter(
            [0.3],
            [0.5],
            s=400.0,
            marker="_",
            facecolor="none",
            edgecolor="#ee1111",
            linewidths=2.5,
        )
        ax.scatter(
            [0.7],
            [0.5],
            s=400.0,
            marker="|",
            color="#1133ee",
            edgecolor="none",
        )

        imgs = _render_all_backends(fig, ax, dpi=120)
        for name, img in imgs.items():
            red = (img[:, :, 0] > 170) & (img[:, :, 1] < 90) & (img[:, :, 2] < 90)
            blue = (img[:, :, 2] > 170) & (img[:, :, 0] < 90) & (img[:, :, 1] < 110)
            rx0, ry0, rx1, ry1 = _ink_bbox(red)
            bx0, by0, bx1, by1 = _ink_bbox(blue)
            assert (rx1 - rx0 + 1) > 1.5 * (ry1 - ry0 + 1), (
                f"[{name}] HLine with facecolor='none' + red edgecolor failed"
            )
            assert (by1 - by0 + 1) > 1.5 * (bx1 - bx0 + 1), (
                f"[{name}] VLine with blue color + edgecolor='none' failed"
            )

    def test_legend_swatches_and_line2d_handles_for_hline_and_vline(self) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.2))
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines="none",
            xticks=[],
            yticks=[],
        )
        ax.scatter([0.1], [0.1], s=140.0, marker="_", color="#ee1111", label="HLine")
        ax.scatter([0.1], [0.9], s=140.0, marker="|", color="#1133ee", label="VLine")
        ax.legend(loc="center right", frameon=False, fontsize=11)

        # Also verify Line2D artist with marker="_" and marker="|" preserves markers (not dropped to None)
        fig2, ax2 = plt.subplots(figsize=(4.0, 3.0))
        ax2.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        h1 = Line2D(
            [0.2, 0.4],
            [0.5, 0.5],
            linestyle="none",
            marker="_",
            color="#ee1111",
            label="L2D H",
        )
        h2 = Line2D(
            [0.6, 0.8],
            [0.5, 0.5],
            linestyle="none",
            marker="|",
            color="#1133ee",
            label="L2D V",
        )
        ax2.add_artist(h1)
        ax2.add_artist(h2)
        ax2.legend(handles=[h1, h2], loc="upper right")
        spec2 = json.loads(fig2.to_json())
        line_markers = [
            s["Line"]["marker"] for s in spec2["axes"][0]["series"] if "Line" in s
        ]
        assert "HLine" in line_markers, f"Line2D marker='_' dropped: {line_markers}"
        assert "VLine" in line_markers, f"Line2D marker='|' dropped: {line_markers}"

        # Verify legend swatches render visibly in right half of fig across all backends
        svg = fig.to_svg()
        assert "HLine" in svg and "VLine" in svg
        imgs = _render_all_backends(fig, ax, dpi=144)
        for name, img in imgs.items():
            mid_x = img.shape[1] // 2
            right_half = img[:, mid_x:, :]
            red = (
                (right_half[:, :, 0] > 160)
                & (right_half[:, :, 1] < 95)
                & (right_half[:, :, 2] < 95)
            )
            blue = (
                (right_half[:, :, 2] > 160)
                & (right_half[:, :, 0] < 95)
                & (right_half[:, :, 1] < 115)
            )
            rx0, ry0, rx1, ry1 = _ink_bbox(red)
            bx0, by0, bx1, by1 = _ink_bbox(blue)
            rw, rh = rx1 - rx0 + 1, ry1 - ry0 + 1
            bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
            assert rw > rh, (
                f"[{name}] HLine legend swatch must be wider than tall, got {rw}x{rh}"
            )
            assert bh > bw, (
                f"[{name}] VLine legend swatch must be taller than wide, got {bw}x{bh}"
            )

    def test_mixed_size_scatter_preserves_small_marker_orientation_across_backends(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines="none",
            xticks=[],
            yticks=[],
        )
        ax.scatter(
            [0.3, 0.3], [0.25, 0.75], s=[36.0, 1600.0], marker="_", color="#ee1111"
        )
        ax.scatter(
            [0.7, 0.7], [0.25, 0.75], s=[36.0, 1600.0], marker="|", color="#1133ee"
        )

        imgs = _render_all_backends(fig, ax, dpi=144)
        for name, img in imgs.items():
            # Bottom half holds the small (s=36) markers (y=0.25)
            bot = img[img.shape[0] // 2 :, :, :]
            red = (bot[:, :, 0] > 160) & (bot[:, :, 1] < 95) & (bot[:, :, 2] < 95)
            blue = (bot[:, :, 2] > 160) & (bot[:, :, 0] < 95) & (bot[:, :, 1] < 115)
            rx0, ry0, rx1, ry1 = _ink_bbox(red)
            bx0, by0, bx1, by1 = _ink_bbox(blue)
            rw, rh = rx1 - rx0 + 1, ry1 - ry0 + 1
            bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
            assert rw > 1.8 * rh, (
                f"[{name}] Small mixed-size '_' marker reversed orientation: {rw}x{rh}"
            )
            assert bh > 1.8 * bw, (
                f"[{name}] Small mixed-size '|' marker reversed orientation: {bw}x{bh}"
            )

    def test_zero_linewidth_scatter_with_edgecolor_and_dense_pdf_thickness_continuity(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines="none",
            xticks=[],
            yticks=[],
        )
        ax.scatter(
            [0.3],
            [0.5],
            s=484.0,
            marker="_",
            facecolor="none",
            edgecolor="#ee1111",
            linewidths=0.0,
        )
        ax.scatter(
            [0.7],
            [0.5],
            s=484.0,
            marker="|",
            facecolor="none",
            edgecolor="#1133ee",
            linewidths=0.0,
        )
        imgs = _render_all_backends(fig, ax, dpi=144)
        for name, img in imgs.items():
            red = (img[:, :, 0] > 160) & (img[:, :, 1] < 95) & (img[:, :, 2] < 95)
            blue = (img[:, :, 2] > 160) & (img[:, :, 0] < 95) & (img[:, :, 1] < 115)
            rx0, ry0, rx1, ry1 = _ink_bbox(red)
            bx0, by0, bx1, by1 = _ink_bbox(blue)
            assert (rx1 - rx0 + 1) > 1.8 * (ry1 - ry0 + 1), (
                f"[{name}] linewidths=0 HLine with edgecolor dropped or misshaped"
            )
            assert (by1 - by0 + 1) > 1.8 * (bx1 - bx0 + 1), (
                f"[{name}] linewidths=0 VLine with edgecolor dropped or misshaped"
            )

        if _has_pdf_rasterizer():
            thicknesses: list[int] = []
            for n in (3000, 3001):
                f_d, a_d = plt.subplots(figsize=(4.5, 3.2))
                a_d.format(
                    xlim=(0.0, 1.0),
                    ylim=(0.0, 1.0),
                    grid=False,
                    spines="none",
                    xticks=[],
                    yticks=[],
                )
                a_d.scatter([0.5] * n, [0.5] * n, s=484.0, marker="_", color="#ee1111")
                im = _pdf_bytes_to_rgb(f_d.to_pdf(), dpi=144)
                red = (im[:, :, 0] > 160) & (im[:, :, 1] < 95) & (im[:, :, 2] < 95)
                _, ry0, _, ry1 = _ink_bbox(red)
                thicknesses.append(ry1 - ry0 + 1)
            assert abs(thicknesses[0] - thicknesses[1]) <= 2, (
                f"PDF dense scatter threshold thickness discontinuity: {thicknesses}"
            )

    @pytest.mark.parametrize("proj", ["polar", "robin", "ortho", "taylor"])
    def test_projected_edge_only_line_markers_render_across_backends(
        self, proj: str
    ) -> None:
        proj_kw = {"std_max": 1.5} if proj == "taylor" else None
        fig, ax = plt.subplots(figsize=(4.5, 3.2), proj=proj, proj_kw=proj_kw)
        if proj == "polar":
            ax.format(rlim=(0.0, 1.0))
            pts_x, pts_y = [0.4], [0.62]
        elif proj == "taylor":
            pts_x, pts_y = [0.5], [0.5]
        else:
            pts_x, pts_y = [0.0], [0.0]

        ax.plot(
            pts_x,
            pts_y,
            marker="_",
            markersize=22.0,
            linestyle="none",
            color="none",
            markeredgewidth=2.5,
            markeredgecolor="#ee1111",
        )
        imgs = _render_all_backends(fig, dpi=144)
        for name, img in imgs.items():
            red = (img[:, :, 0] > 160) & (img[:, :, 1] < 95) & (img[:, :, 2] < 95)
            rx0, ry0, rx1, ry1 = _ink_bbox(red)
            rw, rh = rx1 - rx0 + 1, ry1 - ry0 + 1
            assert rw > 1.5 * rh, (
                f"[{proj}/{name}] Edge-only '_' marker failed: {rw}x{rh}"
            )

    def test_escaped_brace_and_typst_mathrm_command_spacing(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 2.5))
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines="none",
            xticks=[],
            yticks=[],
        )
        ax.text(0.5, 0.5, r"$\Delta \{x\}$", fontsize=18)
        svg = fig.to_svg()
        plain_texts = [
            re.sub(r"<[^>]+>", "", m)
            for m in re.findall(r"<text[^>]*>(.*?)</text>", svg, re.DOTALL)
        ]
        assert "Δ{x}" in plain_texts, f"Expected 'Δ{{x}}' in SVG, got {plain_texts}"

        if _has_typst():
            widths: list[int] = []
            for expr in (r"$\Delta \mathrm{x}$", r"$\Delta\mathrm{x}$"):
                f_t, a_t = plt.subplots(figsize=(4.0, 2.5))
                a_t.format(
                    xlim=(0.0, 1.0),
                    ylim=(0.0, 1.0),
                    grid=False,
                    spines="none",
                    xticks=[],
                    yticks=[],
                )
                a_t.text(
                    0.5, 0.5, expr, fontsize=18, va="center", ha="center", color="#000"
                )
                im = _png_bytes_to_rgb(f_t.to_png(backend="typst", dpi=120))
                x0, _, x1, _ = _ink_bbox(np.any(im < 135, axis=-1))
                widths.append(x1 - x0 + 1)
            assert widths[0] == widths[1], (
                f"Typst $\\Delta \\mathrm{{x}}$ vs $\\Delta\\mathrm{{x}}$ width mismatch: {widths}"
            )
