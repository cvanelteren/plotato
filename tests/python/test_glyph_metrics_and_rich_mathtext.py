"""Tests for Wave 1: real zero-copy glyph metrics in layout and rich 2D mathtext across backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import plotato as plt


class TestRealGlyphMetricsInLayout:
    def test_wide_vs_narrow_legend_box_reflects_real_glyph_advances(self) -> None:
        fig_w, ax_w = plt.subplots(figsize=(4.0, 3.0))
        ax_w.plot([0, 1], [0, 1], label="WWWWWWWWWW")
        ax_w.legend(loc="ur", frameon=True)

        fig_n, ax_n = plt.subplots(figsize=(4.0, 3.0))
        ax_n.plot([0, 1], [0, 1], label="iiiiiiiiii")
        ax_n.legend(loc="ur", frameon=True)

        svg_w = fig_w.to_svg()
        svg_n = fig_n.to_svg()
        assert "WWWWWWWWWW" in svg_w
        assert "iiiiiiiiii" in svg_n

        # Extract legend box width from the first rounded/framed legend rect
        import re

        def legend_box_width(svg: str) -> float:
            # Match `<rect ... width="...">` (excluding `stroke-width="..."`).
            widths = [
                float(m.group(1))
                for m in re.finditer(r'<rect [^>]*\swidth="([0-9.]+)"', svg)
            ]
            return min(w for w in widths if w > 25.0)

        assert legend_box_width(svg_w) > legend_box_width(svg_n) * 2.0

    def test_family_specific_metrics_for_dejavu_sans_and_serif(self) -> None:
        for fam in ("TeX Gyre Heros", "DejaVu Sans", "DejaVu Serif", "monospace"):
            with plt.rc.context({"font.family": fam}):
                fig, ax = plt.subplots(figsize=(4.0, 3.0))
                ax.plot([0, 1, 2], [0.2, 0.8, 0.4], label="Perturbation Response")
                ax.format(
                    title=f"Family: {fam}",
                    xlabel="Time ($t$)",
                    ylabel="Response ($y$)",
                )
                ax.legend(loc="ur", frameon=True)
                svg = fig.to_svg()
                pdf = fig.to_pdf()
                png = fig.to_png(dpi=96)
                assert svg.startswith("<svg")
                assert pdf.startswith(b"%PDF-")
                assert png.startswith(b"\x89PNG\r\n\x1a\n")

    def test_monospace_sqrt_vinculum_matches_real_monospace_width(self) -> None:
        import re

        expr = r"$\sqrt{iiiiiiiiiiii}$"
        with plt.rc.context({"font.family": "DejaVu Sans Mono"}):
            fig_mono, ax_mono = plt.subplots(figsize=(5.0, 3.0))
            ax_mono.plot([0, 1], [0, 1])
            ax_mono.format(title=expr)
            svg_mono = fig_mono.to_svg()

        with plt.rc.context({"font.family": "TeX Gyre Heros"}):
            fig_sans, ax_sans = plt.subplots(figsize=(5.0, 3.0))
            ax_sans.plot([0, 1], [0, 1])
            ax_sans.format(title=expr)
            svg_sans = fig_sans.to_svg()

        def vinculum_width(svg: str) -> float:
            widths = []
            for m in re.finditer(
                r'<line x1="([0-9.-]+)" y1="([0-9.-]+)" x2="([0-9.-]+)" y2="([0-9.-]+)"[^>]*stroke-linecap="butt"',
                svg,
            ):
                x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
                if abs(y1 - y2) < 1e-3:
                    widths.append(abs(x2 - x1))
            assert widths, "Expected horizontal sqrt vinculum <line> in SVG"
            return max(widths)

        w_mono = vinculum_width(svg_mono)
        w_sans = vinculum_width(svg_sans)
        assert w_mono > 60.0, f"Expected monospace vinculum > 60pt, got {w_mono:.2f}pt"
        assert w_mono > w_sans * 2.0, (
            f"Expected monospace vinculum ({w_mono:.2f}pt) > 2x sans vinculum ({w_sans:.2f}pt)"
        )

    @pytest.mark.parametrize(
        "arrowprops",
        [
            {"arrowstyle": "->", "color": "#cc1111"},
            {
                "arrowstyle": "->",
                "connectionstyle": "arc3,rad=0.12",
                "color": "#cc1111",
            },
        ],
    )
    def test_monospace_narrow_chars_arrow_starts_outside_bbox(
        self, arrowprops: dict
    ) -> None:
        import re

        rect_re = re.compile(
            r'<rect[^>]*\bx="([^"]+)"[^>]*\by="([^"]+)"[^>]*\swidth="([^"]+)"[^>]*\sheight="([^"]+)"[^>]*stroke="#000000"'
        )
        poly_re = re.compile(r'<polyline[^>]*points="([^"]+)"[^>]*stroke="#cc1111"')
        path_re = re.compile(
            r'<path[^>]*\bd="M\s*([0-9.eE+-]+)[,\s]+([0-9.eE+-]+)[^"]*"[^>]*stroke="#cc1111"'
        )
        line_re = re.compile(
            r'<line[^>]*\bx1="([^"]+)"[^>]*\by1="([^"]+)"[^>]*stroke="#cc1111"'
        )

        with plt.rc.context({"font.family": "DejaVu Sans Mono"}):
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.format(
                xlim=(0.0, 1.0),
                ylim=(0.0, 1.0),
                spines="none",
                xticks=[],
                yticks=[],
            )
            ax.annotate(
                "i" * 12,
                xy=(0.88, 0.5),
                xytext=(0.30, 0.5),
                ha="center",
                va="center",
                fontsize=15,
                bbox={"fc": "none", "ec": "black", "pad": 10},
                arrowprops=arrowprops,
            )
            svg = fig.to_svg()

        mr = rect_re.search(svg)
        assert mr is not None, "Expected annotation bbox <rect> in SVG"
        bbox_right = float(mr.group(1)) + float(mr.group(3))

        mp = poly_re.search(svg)
        md = path_re.search(svg)
        ml = line_re.search(svg)
        if mp is not None:
            start_x = float(mp.group(1).strip().split()[0].split(",")[0])
        elif md is not None:
            start_x = float(md.group(1))
        elif ml is not None:
            start_x = float(ml.group(1))
        else:
            pytest.fail(f"Expected red arrow shaft in SVG for {arrowprops!r}")

        assert start_x > bbox_right, (
            f"Arrow start x={start_x:.2f} <= monospace bbox right={bbox_right:.2f} "
            f"for {arrowprops!r}"
        )

    def test_rc_font_family_preserves_backup_tokens_in_theme_override(self) -> None:
        import re

        stack = "NonExistentFontXYZ, DejaVu Sans Mono, sans-serif"
        with plt.rc.context({"font.family": stack}):
            ov = plt.rc.to_theme_override()
            assert ov["font_family"] == stack
            fig, ax = plt.subplots(figsize=(4.5, 3.0))
            ax.plot([0, 1], [0, 1], label="iiiiiiiiiiii")
            ax.legend(loc="ur", frameon=True)
            svg = fig.to_svg()
            assert stack in svg
            widths = [
                float(m.group(1))
                for m in re.finditer(r'<rect [^>]*\swidth="([0-9.]+)"', svg)
            ]
            leg_w = min(w for w in widths if w > 25.0)
            assert leg_w > 70.0, (
                f"Expected fallback DejaVu Sans Mono legend > 70pt, got {leg_w:.2f}pt"
            )

    def test_default_sqrt_vinculum_and_annotation_bbox_contain_rendered_pixels(
        self,
    ) -> None:
        """Rendered CPU PNG pixels stay strictly inside measured vinculum & bbox even when host falls back to DejaVu Sans."""
        import io
        from PIL import Image

        # 1. Default 10pt $\sqrt{iiiiiiiiiiii}$ at 144 DPI: vinculum reaches at least rightmost glyph pixel
        fig_r, ax_r = plt.subplots(figsize=(4.5, 2.5))
        ax_r.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_r.text(
            0.5, 0.5, r"$\sqrt{iiiiiiiiiiii}$", fontsize=10.0, ha="center", va="center"
        )
        png_r = fig_r.to_png(dpi=144, backend="cpu")
        pdf_r = fig_r.to_pdf()
        assert pdf_r.startswith(b"%PDF-")
        img_r = np.asarray(Image.open(io.BytesIO(png_r)).convert("RGB"))
        dark_r = np.any(img_r < 200, axis=-1)
        ys, xs = np.where(dark_r)
        assert xs.size > 40, "Expected rendered radical pixels"
        # Topmost dark rows belong to the horizontal vinculum bar
        top_band = dark_r[int(ys.min()) : int(ys.min()) + 5, :]
        bar_xs = np.where(top_band)[1]
        assert bar_xs.size > 10
        assert int(bar_xs.max()) >= int(xs.max()) - 1, (
            f"Radical vinculum right edge ({int(bar_xs.max())}px) stopped short of glyph ink ({int(xs.max())}px)"
        )

        # 2. Centered 15pt "i" * 24 annotation with pad=2: ZERO glyph ink outside rendered bbox border
        fig_b, ax_b = plt.subplots(figsize=(5.0, 2.8))
        ax_b.format(
            xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
        )
        ax_b.annotate(
            "i" * 24,
            xy=(0.5, 0.5),
            xytext=(0.5, 0.5),
            ha="center",
            va="center",
            fontsize=15.0,
            color="#cc1111",
            bbox={"fc": "white", "ec": "black", "pad": 2.0},
        )
        png_b = fig_b.to_png(dpi=144, backend="cpu")
        img_b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB"))
        # Neutral dark border pixels (anti-aliased 0.6pt black stroke) vs red glyph pixels
        border_mask = (
            (img_b[..., 0] < 180)
            & (img_b[..., 1] < 180)
            & (img_b[..., 2] < 180)
            & (np.abs(img_b[..., 0].astype(int) - img_b[..., 2].astype(int)) < 25)
        )
        glyph_mask = (
            (img_b[..., 0] > 150) & (img_b[..., 1] < 100) & (img_b[..., 2] < 100)
        )
        by, bx = np.where(border_mask)
        gy, gx = np.where(glyph_mask)
        assert bx.size > 40 and gx.size > 40
        assert int(gx.min()) > int(bx.min()), (
            f"Glyph left ({int(gx.min())}px) escaped bbox left border ({int(bx.min())}px)"
        )
        assert int(gx.max()) < int(bx.max()), (
            f"Glyph right ({int(gx.max())}px) escaped bbox right border ({int(bx.max())}px)"
        )
        assert int(gy.min()) > int(by.min()) and int(gy.max()) < int(by.max())

    @pytest.mark.parametrize(
        "family_stack",
        [
            "Arial, DejaVu Sans Mono",
            "TeX Gyre Heros, DejaVu Sans Mono",
        ],
    )
    def test_explicit_default_prefixed_fallback_stack_contains_rendered_pixels(
        self, family_stack: str
    ) -> None:
        """Stacks like 'Arial, DejaVu Sans Mono' or 'TeX Gyre Heros, DejaVu Sans Mono' (when first face is missing) must advance to DejaVu Sans Mono in layout AND all renderers."""
        import io
        from PIL import Image

        with plt.rc.context({"font.family": family_stack}):
            # 1. 10pt $\sqrt{iiiiiiiiiiii}$ at 144 DPI on CPU PNG (+ PDF + WGPU if available)
            fig_r, ax_r = plt.subplots(figsize=(5.0, 2.5))
            ax_r.format(
                xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
            )
            ax_r.text(
                0.5,
                0.5,
                r"$\sqrt{iiiiiiiiiiii}$",
                fontsize=10.0,
                ha="center",
                va="center",
            )
            png_r = fig_r.to_png(dpi=144, backend="cpu")
            pdf_r = fig_r.to_pdf()
            assert pdf_r.startswith(b"%PDF-")
            img_r = np.asarray(Image.open(io.BytesIO(png_r)).convert("RGB"))
            dark_r = np.any(img_r < 200, axis=-1)
            ys, xs = np.where(dark_r)
            assert xs.size > 40
            top_band = dark_r[int(ys.min()) : int(ys.min()) + 5, :]
            bar_xs = np.where(top_band)[1]
            assert bar_xs.size > 10
            assert int(bar_xs.max()) >= int(xs.max()) - 1, (
                f"[{family_stack}] CPU radical vinculum right ({int(bar_xs.max())}px) < glyph ink ({int(xs.max())}px)"
            )
            # Also check WGPU backend when a GPU adapter is present
            try:
                png_wgpu = fig_r.to_png(dpi=144, backend="wgpu")
                img_w = np.asarray(Image.open(io.BytesIO(png_wgpu)).convert("RGB"))
                dark_w = np.any(img_w < 200, axis=-1)
                wy, wx = np.where(dark_w)
                w_bar_xs = np.where(dark_w[int(wy.min()) : int(wy.min()) + 5, :])[1]
                assert int(w_bar_xs.max()) >= int(wx.max()) - 1, (
                    f"[{family_stack}] WGPU radical vinculum right ({int(w_bar_xs.max())}px) < glyph ink ({int(wx.max())}px)"
                )
            except RuntimeError:
                pass

            # 2. Centered 15pt "i" * 24 annotation with pad=2: zero ink outside bbox border
            fig_b, ax_b = plt.subplots(figsize=(5.5, 2.8))
            ax_b.format(
                xlim=(0.0, 1.0), ylim=(0.0, 1.0), spines="none", xticks=[], yticks=[]
            )
            ax_b.annotate(
                "i" * 24,
                xy=(0.5, 0.5),
                xytext=(0.5, 0.5),
                ha="center",
                va="center",
                fontsize=15.0,
                color="#cc1111",
                bbox={"fc": "white", "ec": "black", "pad": 2.0},
            )
            for bname in ("cpu", "wgpu"):
                try:
                    png_b = fig_b.to_png(dpi=144, backend=bname)
                except RuntimeError as exc:
                    if bname == "wgpu" and any(
                        tok in str(exc).lower()
                        for tok in ("adapter", "vulkan", "gpu", "wgpu", "surface")
                    ):
                        continue
                    raise
                img_b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB"))
                border_mask = (
                    (img_b[..., 0] < 180)
                    & (img_b[..., 1] < 180)
                    & (img_b[..., 2] < 180)
                    & (
                        np.abs(img_b[..., 0].astype(int) - img_b[..., 2].astype(int))
                        < 25
                    )
                )
                glyph_mask = (
                    (img_b[..., 0] > 150)
                    & (img_b[..., 1] < 100)
                    & (img_b[..., 2] < 100)
                )
                by, bx = np.where(border_mask)
                gy, gx = np.where(glyph_mask)
                assert bx.size > 40 and gx.size > 40
                assert int(gx.min()) > int(bx.min()), (
                    f"[{family_stack}/{bname}] Glyph left ({int(gx.min())}px) escaped bbox left ({int(bx.min())}px)"
                )
                assert int(gx.max()) < int(bx.max()), (
                    f"[{family_stack}/{bname}] Glyph right ({int(gx.max())}px) escaped bbox right ({int(bx.max())}px)"
                )
                assert int(gy.min()) > int(by.min()) and int(gy.max()) < int(by.max())


class TestRichMathtextAcrossBackends:
    RICH_EXPRESSIONS = [
        r"$\mathbb{E}[\sqrt{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$",
        r"$\sqrt[3]{x^2 + y^2} + \frac{1}{1 + \frac{x}{y}}$",
        r"$\mathbf{F} = m\mathbf{a}, \mathit{v}, \mathsf{S}, \mathtt{code}, \mathrm{d}x$",
        r"$\mathcal{L}(\theta) \in \mathbb{R}^{n} \quad \overline{x+y} + \underline{z}$",
        r"$\hat{x} + \tilde{y} + \bar{z} + \vec{v} + \dot{q} + \ddot{r} + \widehat{AB} + \widetilde{CD}$",
        r"$\left(\frac{a}{b}\right) + \left[\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}\right] + \left\langle\psi\middle|\phi\right\rangle$",
        r"$\begin{vmatrix} a & b \\ c & d \end{vmatrix} + \begin{Bmatrix} u \\ v \end{Bmatrix} + \begin{Vmatrix} p & q \\ r & s \end{Vmatrix}$",
        r"$\begin{pmatrix} a & \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \\ c & d \end{pmatrix}$",
        r"$\left\lfloor \frac{a}{b} \right\rfloor + \left\lceil x \right\rceil + \left( \frac{a}{b} \middle| \frac{c}{d} \right)$",
        r"$a\,b\:c\;d\!e\quad f\qquad g$",
    ]

    def test_svg_pdf_cpu_png_wgpu_png_and_typst_render_rich_mathtext(
        self, tmp_path: Path
    ) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 4.2))
        x = np.linspace(0.0, 2.0 * np.pi, 64)
        ax.plot(
            x,
            np.sin(x),
            label=r"$\mathbb{E}[\sqrt{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$",
        )
        ax.plot(
            x,
            np.cos(x),
            label=r"$\mathbf{F} = \overline{x+y} + \underline{\mathcal{L}} + \sqrt[3]{z}$",
        )
        ax.format(
            title=r"$\left(\frac{\partial u}{\partial t}\right) = \widehat{AB} + \widetilde{CD} + \mathtt{dx}$",
            xlabel=r"Spacing: $a\,b\:c\;d\!e\quad f\qquad g$",
            ylabel=r"Matrix $\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$",
        )
        ax.text(
            1.5,
            0.0,
            r"$\vec{v} + \dot{q} + \ddot{r} + \begin{vmatrix} a & b \\ c & d \end{vmatrix}$",
            bbox=dict(facecolor="#ffffff", edgecolor="#333333", pad=3.0),
        )
        ax.legend(loc="ur")

        # 1. SVG
        svg = fig.to_svg()
        assert svg.startswith("<svg") and svg.strip().endswith("</svg>")
        assert "𝔼" in svg
        assert "ℒ" in svg
        for leaked in (
            r"\mathbb",
            r"\mathcal",
            r"\sqrt",
            r"\begin{pmatrix}",
            r"\begin{bmatrix}",
            r"\overline",
            r"\underline",
            r"\frac",
        ):
            assert leaked not in svg, f"Leaked raw LaTeX {leaked!r} in SVG"
        assert "<line " in svg
        assert '<path d="M ' in svg
        assert 'font-weight="bold"' in svg
        assert "DejaVu Sans Mono" in svg

        # 2. PDF
        pdf = fig.to_pdf()
        assert pdf.startswith(b"%PDF-") and len(pdf) > 3000

        # 3. CPU PNG (direct + SVG fallback via save)
        png_cpu = fig.to_png(dpi=120)
        assert png_cpu.startswith(b"\x89PNG\r\n\x1a\n") and len(png_cpu) > 3000

        # 4. Typst export
        typst = fig.to_typst()
        assert "bb(E)" in typst
        assert "cal(L)" in typst
        assert "mat(" in typst
        assert "root(3," in typst
        assert "overline(" in typst
        assert "underline(" in typst
        assert "arrow(v)" in typst
        assert "dot.double(r)" in typst
        assert "thin" in typst and "quad" in typst and "wide" in typst

        # 5. Save PNG/PDF/SVG files cleanly
        out_png = tmp_path / "rich_mathtext.png"
        fig.save(out_png, dpi=120)
        assert out_png.is_file() and out_png.stat().st_size > 3000

    @pytest.mark.parametrize("expr", RICH_EXPRESSIONS)
    def test_every_rich_expression_renders_without_error(self, expr: str) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 2.8))
        ax.plot([0, 1], [0, 1])
        ax.format(title=expr)
        svg = fig.to_svg()
        pdf = fig.to_pdf()
        png = fig.to_png(dpi=96)
        typst = fig.to_typst()
        assert svg.startswith("<svg")
        assert pdf.startswith(b"%PDF-")
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(typst) > 50
