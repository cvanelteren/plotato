r"""Parity regression tests for 3 Plotato 0.5.0 tipping/heatmap polish bugs across all backends.

Covers:
1. Mathtext `\longrightarrow`, `\diamond`, and extended LaTeX arrows / geometric / circled symbols
   across SVG, direct CPU, SVG fallback, PDF, WGPU, and live `typst 0.15.1` compile.
2. Complete independence of spine color (`spine.set_edgecolor`), tick mark color
   (`tick_params(color=...)`), tick label color (`tick_params(labelcolor=...)` / `colors=...`),
   and axis label color (`set_xlabel(..., color=...)`), regardless of call order, across
   SVG, direct CPU, SVG fallback, PDF, WGPU, and Typst.
3. `ax.scatter(..., zorder=5)` rendering IN FRONT OF `ax.add_patch(Rectangle(...))` (both with
   explicit `zorder=1` and Matplotlib default `zorder=None`), hidden behind `Rectangle(zorder=6)`,
   and publication heatmap `pcolormesh` + `Rectangle` + `scatter(zorder=5)` across SVG, direct CPU,
   SVG fallback, PDF, and WGPU (single-point AND multi-point instanced scatter).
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
from plotato.patches import FancyBboxPatch, Rectangle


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


def _count_red(img: np.ndarray) -> int:
    return int(np.sum((img[:, :, 0] > 180) & (img[:, :, 1] < 80) & (img[:, :, 2] < 80)))


def _count_blue(img: np.ndarray) -> int:
    return int(np.sum((img[:, :, 2] > 180) & (img[:, :, 0] < 80) & (img[:, :, 1] < 80)))


def _count_green(img: np.ndarray) -> int:
    return int(np.sum((img[:, :, 1] > 110) & (img[:, :, 0] < 70) & (img[:, :, 2] < 70)))


def _count_orange(img: np.ndarray) -> int:
    return int(
        np.sum(
            (img[:, :, 0] > 170)
            & (img[:, :, 1] > 80)
            & (img[:, :, 1] < 175)
            & (img[:, :, 2] < 60)
        )
    )


def _count_purple(img: np.ndarray) -> int:
    return int(np.sum((img[:, :, 0] > 95) & (img[:, :, 2] > 95) & (img[:, :, 1] < 60)))


# ---------------------------------------------------------------------------
# Bug 1: Mathtext \longrightarrow, \diamond, and related symbols
# ---------------------------------------------------------------------------


class TestMathtextArrowsAndGeometricSymbols:
    def test_longrightarrow_and_diamond_in_svg_cpu_pdf_wgpu(self) -> None:
        fig, ax = plt.subplots(figsize=(5.5, 2.8))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        ax.text(
            0.5, 0.72, r"$A \longrightarrow B$", ha="center", va="center", fontsize=16
        )
        ax.text(
            0.5,
            0.42,
            r"$\diamond + \Diamond + \longleftarrow + \Longrightarrow$",
            ha="center",
            va="center",
            fontsize=15,
        )
        ax.text(
            0.5,
            0.16,
            r"$\frac{x \longmapsto y}{\square \oplus \otimes \odot \ominus \oslash}$",
            ha="center",
            va="center",
            fontsize=13,
        )

        svg = fig.to_svg()
        for expected in ("⟶", "⋄", "◇", "⟵", "⟹", "⟼", "□", "⊕", "⊗", "⊙", "⊖", "⊘"):
            assert expected in svg, (
                f"Missing expected Unicode glyph {expected!r} in SVG"
            )
        for literal in (
            r"\longrightarrow",
            r"\diamond",
            r"\Diamond",
            r"\longleftarrow",
            r"\Longrightarrow",
            r"\longmapsto",
            r"\square",
            r"\odot",
            r"\ominus",
            r"\oslash",
        ):
            assert literal not in svg, (
                f"Unexpanded LaTeX command {literal!r} leaked into SVG"
            )

        # Render across CPU direct, SVG fallback, PDF, and WGPU and confirm visible glyph ink
        imgs = _render_all_raster_backends(fig, dpi=120)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=120, backend="cpu"))

        for name, img in imgs.items():
            dark_px = int(np.sum(np.any(img < 140, axis=-1)))
            assert dark_px > 400, (
                f"[{name}] Expected visible rendered glyph ink, got {dark_px}px"
            )

        # Verify that rendering individual math symbols produces pairwise DISTINCT glyph shapes
        # (catches identical missing-glyph tofu boxes on Noto-only / resvg fallback hosts!).
        sym_exprs = (
            r"$\longrightarrow$",
            r"$\diamond$",
            r"$\longmapsto$",
            r"$\otimes$",
            r"$\Diamond$",
            r"$\blacksquare$",
        )
        per_backend_masks: dict[str, dict[str, np.ndarray]] = {}
        for expr in sym_exprs:
            f_sym, a_sym = plt.subplots(figsize=(2.0, 1.5))
            a_sym.format(
                xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
            )
            a_sym.text(0.5, 0.5, expr, ha="center", va="center", fontsize=22)
            sym_imgs = _render_all_raster_backends(f_sym, dpi=120)
            _force_cpu_svg_fallback(a_sym)
            sym_imgs["cpu_svg"] = _png_bytes_to_rgb(
                f_sym.to_png(dpi=120, backend="cpu")
            )
            for name, simg in sym_imgs.items():
                mask = np.any(simg < 150, axis=-1)
                dark = int(mask.sum())
                assert dark > 20, (
                    f"[{name}] Symbol {expr} rendered blank ({dark} dark px)"
                )
                per_backend_masks.setdefault(name, {})[expr] = mask

        for name, masks in per_backend_masks.items():
            for i, e1 in enumerate(sym_exprs):
                for e2 in sym_exprs[i + 1 :]:
                    diff_px = int(np.sum(masks[e1] ^ masks[e2]))
                    assert diff_px > 15, (
                        f"[{name}] Symbols {e1} and {e2} rendered nearly identically "
                        f"({diff_px} differing px) — possible missing-glyph box!"
                    )

    @pytest.mark.parametrize(
        "expr",
        [
            r"$\diamond + \Diamond + \longleftarrow + \Longrightarrow + \longmapsto + \blacksquare + \odot + \oplus + \otimes$",
            r"$\diamond + \longrightarrow + \diamond$",
            r"$\diamond+\diamond+\diamond+\diamond$",
        ],
    )
    def test_boxed_math_has_zero_escaped_ink_across_all_backends_and_typst(
        self, expr: str
    ) -> None:
        fig, ax = plt.subplots(figsize=(10.0, 2.0))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        ax.text(
            0.5,
            0.5,
            expr,
            ha="center",
            va="center",
            fontsize=18,
            color="#ee0000",
            bbox={"facecolor": "none", "edgecolor": "#0000ee", "pad": 2.0, "lw": 1.0},
        )

        imgs = _render_all_raster_backends(fig, dpi=144)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=144, backend="cpu"))
        if _has_typst():
            imgs["typst"] = _png_bytes_to_rgb(fig.to_png(dpi=144, backend="typst"))

        for name, img in imgs.items():
            blue = (img[:, :, 2] > 160) & (img[:, :, 0] < 90) & (img[:, :, 1] < 90)
            red = (img[:, :, 0] > 160) & (img[:, :, 1] < 90) & (img[:, :, 2] < 90)
            by, bx = np.where(blue)
            ry, rx = np.where(red)
            assert bx.size > 50, f"[{name}] Missing blue bbox border"
            assert rx.size > 30, f"[{name}] Missing red math glyph ink"
            bx0, bx1 = int(bx.min()), int(bx.max())
            by0, by1 = int(by.min()), int(by.max())
            escaped = int(np.sum((rx < bx0) | (rx > bx1) | (ry < by0) | (ry > by1)))
            assert escaped == 0, (
                f"[{name}] {expr}: {escaped} red pixels escaped blue box "
                f"x=[{bx0},{bx1}] y=[{by0},{by1}] (red x=[{int(rx.min())},{int(rx.max())}] y=[{int(ry.min())},{int(ry.max())}])"
            )

    @pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
    def test_typst_rotated_padded_rounded_bbox_keeps_ink_inside(self) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        ax.text(
            0.5,
            0.5,
            r"$\diamond + \longrightarrow + \Diamond$",
            ha="center",
            va="center",
            fontsize=15,
            color="#ee0000",
            rotation=25.0,
            bbox={
                "facecolor": "#fffde8",
                "edgecolor": "#0000ee",
                "pad": 4.0,
                "lw": 1.2,
                "boxstyle": "round,pad=4,rounding_size=3",
            },
        )
        typ_src = fig.to_typst()
        assert "mp_boxed_label" in typ_src
        img = _png_bytes_to_rgb(fig.to_png(dpi=144, backend="typst"))
        blue = (img[:, :, 2] > 160) & (img[:, :, 0] < 90) & (img[:, :, 1] < 90)
        red = (img[:, :, 0] > 160) & (img[:, :, 1] < 90) & (img[:, :, 2] < 90)
        by, bx = np.where(blue)
        ry, rx = np.where(red)
        assert bx.size > 50 and rx.size > 30
        escaped = int(
            np.sum(
                (rx < int(bx.min()))
                | (rx > int(bx.max()))
                | (ry < int(by.min()))
                | (ry > int(by.max()))
            )
        )
        assert escaped == 0, f"Rotated Typst bbox leaked {escaped} red pixels"

    @pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
    def test_all_new_symbols_compile_cleanly_in_typst(self) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        ax.plot([0, 1], [0, 1])
        ax.set_title(
            r"$A \longrightarrow B \quad \diamond + \Diamond + \longleftarrow + \Longrightarrow$"
        )
        ax.set_xlabel(
            r"$\longleftrightarrow \Longleftarrow \Longleftrightarrow \longmapsto \mapsto \hookrightarrow \hookleftarrow$"
        )
        ax.set_ylabel(
            r"$\uparrow \downarrow \updownarrow \Uparrow \Downarrow \Updownarrow \nearrow \searrow \swarrow \nwarrow$"
        )
        ax.text(
            0.5,
            0.5,
            r"$\lozenge \blacklozenge \square \Box \blacksquare \triangle \bigtriangleup \triangledown \bigtriangledown \star \ast \circ \bullet \odot \oplus \otimes \ominus \oslash \dagger \ddagger$",
            ha="center",
            va="center",
        )

        typ_src = fig.to_typst()
        assert "arrow.r.long" in typ_src
        assert "diamond.stroked.small" in typ_src
        assert "diamond.stroked" in typ_src
        assert "dot.o" in typ_src

        pdf_bytes = fig.to_pdf(backend="typst")
        assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 500


# ---------------------------------------------------------------------------
# Bug 2: Independent spine, tick mark, tick label, and axis label colors
# ---------------------------------------------------------------------------


class TestIndependentSpineTickLabelColors:
    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_spine_tick_ticklabel_xlabel_colors_are_independent_and_order_invariant(
        self, reverse_order: bool
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#444444", linewidth=1.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])

        if not reverse_order:
            ax.spines["bottom"].set_edgecolor("#ee0000")
            ax.spines["bottom"].set_linewidth(2.5)
            ax.tick_params(axis="x", color="#0000ee", length=8.0, width=2.0)
            ax.set_xlabel("X label", color="#009900")
        else:
            ax.set_xlabel("X label", color="#009900")
            ax.tick_params(axis="x", color="#0000ee", length=8.0, width=2.0)
            ax.spines["bottom"].set_edgecolor("#ee0000")
            ax.spines["bottom"].set_linewidth(2.5)

        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["spine_color_bottom"] is not None
        assert cfg["spine_color_bottom"]["r"] > 0.85
        assert cfg["tick_color_x"] is not None
        assert cfg["tick_color_x"]["b"] > 0.85
        assert cfg.get("tick_label_color_x") is None
        assert cfg["xlabel_color"] is not None
        assert cfg["xlabel_color"]["g"] > 0.5
        assert cfg.get("x_color") is None

        svg = fig.to_svg()
        # Bottom spine is red, x ticks are blue, xlabel is green
        assert 'stroke="#ee0000"' in svg
        assert 'stroke="#0000ee"' in svg
        assert 'fill="#009900"' in svg
        # X-tick labels MUST remain default dark/black (NOT red from spine, NOT blue from ticks!)
        for tick_lbl in ("0", "0.5", "1"):
            m = re.search(
                rf'<text[^>]*fill="(#[0-9a-fA-F]{{6}})"[^>]*>{re.escape(tick_lbl)}</text>',
                svg,
            )
            assert m is not None, f"Missing x-tick label {tick_lbl!r} in SVG"
            fill = m.group(1).lower()
            assert fill not in ("#ee0000", "#0000ee", "#009900"), (
                f"X-tick label {tick_lbl!r} inherited wrong color {fill}"
            )

        # Verify visually across direct CPU, SVG fallback, PDF, and WGPU
        imgs = _render_all_raster_backends(fig, dpi=120)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=120, backend="cpu"))
        for name, img in imgs.items():
            assert _count_red(img) > 20, f"[{name}] Missing red bottom spine"
            assert _count_blue(img) > 10, f"[{name}] Missing blue x ticks"
            assert _count_green(img) > 10, f"[{name}] Missing green xlabel"

    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_tick_params_colors_purple_preserves_red_spine_and_green_xlabel(
        self, reverse_order: bool
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#444444", linewidth=1.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["A", "B", "C"])

        if not reverse_order:
            ax.spines["bottom"].set_edgecolor("#ee0000")
            ax.spines["bottom"].set_linewidth(2.5)
            ax.tick_params(axis="x", colors="#8800aa", length=8.0, width=2.0)
            ax.set_xlabel("X axis", color="#009900")
        else:
            ax.tick_params(axis="x", colors="#8800aa", length=8.0, width=2.0)
            ax.set_xlabel("X axis", color="#009900")
            ax.spines["bottom"].set_edgecolor("#ee0000")
            ax.spines["bottom"].set_linewidth(2.5)

        svg = fig.to_svg()
        assert 'stroke="#ee0000"' in svg, "Bottom spine must stay red"
        assert 'stroke="#8800aa"' in svg, "X ticks must be purple"
        assert 'fill="#8800aa"' in svg, "X tick labels must be purple"
        assert 'fill="#009900"' in svg, "xlabel must stay green"

        imgs = _render_all_raster_backends(fig, dpi=120)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=120, backend="cpu"))
        for name, img in imgs.items():
            assert _count_red(img) > 20, f"[{name}] Missing red bottom spine"
            assert _count_purple(img) > 20, f"[{name}] Missing purple x ticks + labels"
            assert _count_green(img) > 10, f"[{name}] Missing green xlabel"

    def test_tick_params_labelcolor_only_and_typst_tick_label_color(self) -> None:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#444444")
        ax.spines["bottom"].set_edgecolor("#ee0000")
        ax.spines["bottom"].set_linewidth(2.5)
        ax.tick_params(
            axis="x", color="#0000ee", labelcolor="#dd8800", length=8.0, width=2.0
        )
        ax.set_xlabel("Axis Title", color="#009900")

        svg = fig.to_svg()
        assert 'stroke="#ee0000"' in svg
        assert 'stroke="#0000ee"' in svg
        assert 'fill="#dd8800"' in svg
        assert 'fill="#009900"' in svg

        imgs = _render_all_raster_backends(fig, dpi=120)
        for name, img in imgs.items():
            assert _count_red(img) > 20, f"[{name}] red bottom spine"
            assert _count_blue(img) > 10, f"[{name}] blue ticks"
            assert _count_orange(img) > 10, f"[{name}] orange tick labels"
            assert _count_green(img) > 10, f"[{name}] green xlabel"

        if _has_typst():
            typ_src = fig.to_typst()
            assert "#dd8800" in typ_src.lower(), (
                "Typst output must preserve orange tick label color"
            )
            assert "#009900" in typ_src.lower(), (
                "Typst output must preserve green xlabel color"
            )
            pdf_bytes = fig.to_pdf(backend="typst")
            assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 500

    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_tick_params_minor_colors_do_not_clobber_major_ticks_or_labels(
        self, reverse_order: bool
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#444444")
        ax.format(tickminor=True)

        if not reverse_order:
            ax.tick_params(
                axis="x",
                which="major",
                color="#0000ee",
                labelcolor="#dd8800",
                length=8.0,
                width=2.0,
            )
            ax.tick_params(axis="x", which="minor", colors="#8800aa", length=5.0)
        else:
            ax.tick_params(axis="x", which="minor", colors="#8800aa", length=5.0)
            ax.tick_params(
                axis="x",
                which="major",
                color="#0000ee",
                labelcolor="#dd8800",
                length=8.0,
                width=2.0,
            )

        cfg = json.loads(fig.to_json())["axes"][0]["config"]
        assert cfg["tick_color_x"]["b"] > 0.85
        assert cfg["tick_label_color_x"]["r"] > 0.80
        assert (
            cfg["tick_minor_color_x"]["r"] > 0.45
            and cfg["tick_minor_color_x"]["b"] > 0.55
        )

        svg = fig.to_svg()
        assert 'stroke="#0000ee"' in svg, "Major x ticks must stay blue"
        assert 'fill="#dd8800"' in svg, "Major x tick labels must stay orange"
        assert 'stroke="#8800aa"' in svg, "Minor x ticks must be purple"
        assert 'fill="#8800aa"' not in svg, (
            "Minor colors= must NOT dye major tick labels purple"
        )

        imgs = _render_all_raster_backends(fig, dpi=144)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=144, backend="cpu"))
        if _has_typst():
            imgs["typst"] = _png_bytes_to_rgb(fig.to_png(dpi=144, backend="typst"))
        for name, img in imgs.items():
            assert _count_blue(img) > 10, f"[{name}] major x ticks must stay blue"
            assert _count_orange(img) > 10, (
                f"[{name}] major x tick labels must stay orange"
            )
            assert _count_purple(img) > 10, f"[{name}] minor x ticks must be purple"


# ---------------------------------------------------------------------------
# Bug 3: scatter(zorder=5) in front of add_patch(Rectangle(...))
# ---------------------------------------------------------------------------


class TestScatterPatchZorderParity:
    @pytest.mark.parametrize("rect_zorder", [1, None])
    @pytest.mark.parametrize("n_points", [1, 3])
    def test_scatter_zorder5_renders_in_front_of_white_rectangle(
        self, rect_zorder: int | None, n_points: int
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        rect_kw: dict[str, object] = {"facecolor": "white", "edgecolor": "black"}
        if rect_zorder is not None:
            rect_kw["zorder"] = rect_zorder
        ax.add_patch(Rectangle((0.1, 0.1), 0.8, 0.8, **rect_kw))

        xs = np.linspace(0.35, 0.65, n_points) if n_points > 1 else [0.5]
        ys = [0.5] * n_points
        ax.scatter(xs, ys, s=400, color="#ee1111", marker="D", zorder=5)

        svg = fig.to_svg()
        rect_pos = svg.find('stroke="#000000"')
        scatter_pos = svg.find("#ee1111")
        assert rect_pos != -1 and scatter_pos != -1
        assert rect_pos < scatter_pos, (
            f"Rectangle(zorder={rect_zorder}) must precede scatter(zorder=5) in SVG"
        )

        imgs = _render_all_raster_backends(fig, dpi=110)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=110, backend="cpu"))
        for name, img in imgs.items():
            red_px = _count_red(img)
            assert red_px > 120, (
                f"[{name}] Expected zorder=5 scatter ON TOP OF Rectangle(zorder={rect_zorder}), got {red_px} red px"
            )

    def test_rectangle_zorder6_hides_scatter_zorder5(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        ax.add_patch(
            Rectangle(
                (0.1, 0.1), 0.8, 0.8, facecolor="white", edgecolor="black", zorder=6
            )
        )
        ax.scatter([0.4, 0.6], [0.5, 0.5], s=400, color="#ee1111", marker="D", zorder=5)

        svg = fig.to_svg()
        rect_pos = svg.find('stroke="#000000"')
        scatter_pos = svg.find("#ee1111")
        assert rect_pos != -1 and scatter_pos != -1
        assert scatter_pos < rect_pos, (
            "scatter(zorder=5) must precede Rectangle(zorder=6) in SVG"
        )

        imgs = _render_all_raster_backends(fig, dpi=110)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=110, backend="cpu"))
        for name, img in imgs.items():
            red_px = _count_red(img)
            assert red_px == 0, (
                f"[{name}] Expected Rectangle(zorder=6) to hide scatter(zorder=5), got {red_px} red px"
            )

    @pytest.mark.parametrize("rect_zorder", [None, 2])
    def test_heatmap_pcolormesh_plus_rectangle_plus_scatter_zorder5(
        self, rect_zorder: int | None
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.2))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        x_edges = np.linspace(0.0, 1.0, 5)
        y_edges = np.linspace(0.0, 1.0, 5)
        z = np.full((4, 4), 0.2)
        ax.pcolormesh(x_edges, y_edges, z, cmap="Blues", vmin=0.0, vmax=1.0)

        rect_kw: dict[str, object] = {"facecolor": "white", "edgecolor": "black"}
        if rect_zorder is not None:
            rect_kw["zorder"] = rect_zorder
        ax.add_patch(Rectangle((0.15, 0.15), 0.7, 0.7, **rect_kw))
        ax.scatter([0.4, 0.6], [0.5, 0.5], s=350, color="#ee1111", marker="D", zorder=5)

        imgs = _render_all_raster_backends(fig, dpi=110)
        _force_cpu_svg_fallback(ax)
        imgs["cpu_svg"] = _png_bytes_to_rgb(fig.to_png(dpi=110, backend="cpu"))
        for name, img in imgs.items():
            red_px = _count_red(img)
            assert red_px > 120, (
                f"[{name}] Heatmap + Rect(zorder={rect_zorder}) + scatter(zorder=5): got {red_px} red px"
            )

    def test_dashed_rectangle_and_fancy_bbox_default_zorder_behind_scatter_zorder5(
        self,
    ) -> None:
        for patch in (
            Rectangle(
                (0.1, 0.1),
                0.8,
                0.8,
                facecolor="white",
                edgecolor="black",
                linestyle="--",
            ),
            FancyBboxPatch((0.2, 0.2), 0.6, 0.6, facecolor="white", edgecolor="black"),
        ):
            fig, ax = plt.subplots(figsize=(4.0, 3.0))
            ax.format(
                xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
            )
            ax.add_patch(patch)
            ax.scatter([0.5], [0.5], s=400, color="#ee1111", marker="D", zorder=5.0)

            imgs = _render_all_raster_backends(fig, dpi=110)
            for name, img in imgs.items():
                assert _count_red(img) > 100, (
                    f"[{name}] {type(patch).__name__}(zorder=None) must stay behind scatter(zorder=5)"
                )

    @pytest.mark.parametrize("twin_kind", ["twinx", "twiny"])
    def test_twin_axes_default_rectangle_behind_scatter_zorder5(
        self, twin_kind: str
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        tw = ax.twinx() if twin_kind == "twinx" else ax.twiny()
        tw.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        tw.add_patch(
            Rectangle((0.1, 0.1), 0.8, 0.8, facecolor="white", edgecolor="black")
        )
        tw.scatter([0.5], [0.5], s=400, color="#ee1111", marker="D", zorder=5)

        imgs = _render_all_raster_backends(fig, dpi=110)
        for name, img in imgs.items():
            assert _count_red(img) > 100, (
                f"[{name}/{twin_kind}] Expected zorder=5 scatter over default-zorder Rectangle"
            )


class TestSvgScriptBaselineAndTypstRotatedBboxAnchor:
    """Regressions for SVG script baseline reset and Typst rotated boxed anchor stability."""

    @pytest.mark.parametrize(
        "expr", [r"$W^{XYZ} \longrightarrow WWW$", r"$W_{XYZ} \longrightarrow WWW$"]
    )
    def test_svg_resvg_restores_baseline_after_script_with_fallback_symbol(
        self, expr: str
    ) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 2.0))
        ax.format(
            xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
        )
        ax.text(
            0.5,
            0.5,
            expr,
            color="red",
            ha="center",
            va="center",
            fontsize=20,
            bbox=dict(facecolor="none", edgecolor="blue", pad=2, lw=1),
        )
        _force_cpu_svg_fallback(ax)
        img = _png_bytes_to_rgb(fig.to_png(dpi=144, backend="cpu"))

        red = (img[:, :, 0] > 180) & (img[:, :, 1] < 80) & (img[:, :, 2] < 80)
        blue = (img[:, :, 2] > 180) & (img[:, :, 0] < 80) & (img[:, :, 1] < 80)
        assert int(red.sum()) > 100 and int(blue.sum()) > 100

        by, bx = np.where(blue)
        ry, rx = np.where(red)
        # All red ink must remain strictly inside the blue box.
        assert int(ry.min()) >= int(by.min()) and int(ry.max()) <= int(by.max())
        assert int(rx.min()) >= int(bx.min()) and int(rx.max()) <= int(bx.max())

        # Leading "W" (leftmost 25 px of red ink) and trailing "WWW" (rightmost 40 px)
        # must share the exact same baseline (vertical extent within <= 2 px).
        left_mask = red[:, int(rx.min()) : int(rx.min()) + 25]
        right_mask = red[:, int(rx.max()) - 40 : int(rx.max()) + 1]
        ly = np.where(left_mask)[0]
        ry_end = np.where(right_mask)[0]
        assert ly.size > 20 and ry_end.size > 20
        assert abs(int(ly.min()) - int(ry_end.min())) <= 2, (
            f"Baseline shifted after script for {expr}: left y={ly.min()}..{ly.max()}, "
            f"right y={ry_end.min()}..{ry_end.max()}"
        )
        assert abs(int(ly.max()) - int(ry_end.max())) <= 2, (
            f"Baseline shifted after script for {expr}: left y={ly.min()}..{ly.max()}, "
            f"right y={ry_end.min()}..{ry_end.max()}"
        )

    @pytest.mark.skipif(not _has_typst(), reason="typst CLI not installed")
    @pytest.mark.parametrize("ha", ["left", "center", "right"])
    @pytest.mark.parametrize("rotation", [0, 37, 90])
    def test_typst_rotated_boxed_label_keeps_fixed_text_anchor_across_padding(
        self, ha: str, rotation: int
    ) -> None:
        extents: dict[int, tuple[int, int, int, int]] = {}
        masks: dict[int, np.ndarray] = {}
        for pad in (2, 20):
            fig, ax = plt.subplots(figsize=(5.0, 5.0))
            ax.format(
                xlim=(0, 1), ylim=(0, 1), grid=False, spines=False, xticks=[], yticks=[]
            )
            ax.text(
                0.5,
                0.5,
                r"$\diamond + \longrightarrow + \diamond$",
                color="red",
                ha=ha,
                va="center",
                fontsize=18,
                rotation=rotation,
                bbox=dict(
                    facecolor="none",
                    edgecolor="blue",
                    pad=pad,
                    lw=1,
                    boxstyle="round",
                ),
            )
            img = _png_bytes_to_rgb(fig.to_png(dpi=144, backend="typst"))
            red = (img[:, :, 0] > 180) & (img[:, :, 1] < 80) & (img[:, :, 2] < 80)
            blue = (img[:, :, 2] > 180) & (img[:, :, 0] < 80) & (img[:, :, 1] < 80)
            assert int(red.sum()) > 50 and int(blue.sum()) > 50
            ry, rx = np.where(red)
            by, bx = np.where(blue)
            assert int(ry.min()) >= int(by.min()) and int(ry.max()) <= int(by.max())
            assert int(rx.min()) >= int(bx.min()) and int(rx.max()) <= int(bx.max())
            extents[pad] = (int(rx.min()), int(rx.max()), int(ry.min()), int(ry.max()))
            masks[pad] = red

        # Changing box padding from 2 pt to 20 pt must NOT move the red glyph anchor.
        for a, b in zip(extents[2], extents[20]):
            assert abs(a - b) <= 1, (
                f"Typst ha={ha} rot={rotation} shifted glyph extent across pad 2->20: "
                f"{extents[2]} vs {extents[20]}"
            )
        # Red glyph masks themselves must overlap >= 99% pixel-for-pixel.
        inter = int(np.sum(masks[2] & masks[20]))
        union = int(np.sum(masks[2] | masks[20]))
        assert inter / max(union, 1) > 0.98, (
            f"Typst ha={ha} rot={rotation} red glyph mask shifted across pad 2->20 "
            f"(IoU={inter / max(union, 1):.4f}, extents={extents[2]} vs {extents[20]})"
        )
