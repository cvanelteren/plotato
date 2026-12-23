"""Regression tests for Plotato 0.5.0 parity fixes:
1. FancyArrowPatch arrowhead sizing (default mutation_scale=1.0, point-space geometry, curved & non-square aspect).
2. Axes ylabel/xlabel rotation (rotation=0 horizontal layout gutter, rotation=90/45/30, format kwargs).
3. pcolormesh + DiscreteColormap + BoundaryNorm + colorbar + edgecolor/linewidth across all backends.
"""

from __future__ import annotations

import io
import json
import re
from typing import Any

import numpy as np
import pytest

import plotato as plt
from plotato.patches import FancyArrowPatch


def _decode_png(png_bytes: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _pdf_rasterizer_available() -> bool:
    import shutil

    for mod in ("fitz", "pypdfium2"):
        try:
            __import__(mod)
            return True
        except Exception:
            pass
    return shutil.which("pdftoppm") is not None


def _render_pdf_to_rgb(pdf_bytes: bytes, dpi: int = 144) -> np.ndarray | None:
    """Render PDF bytes to RGB array using PyMuPDF, pypdfium2, or pdftoppm."""
    try:
        import fitz  # type: ignore[import-untyped]

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        doc.close()
        return arr.copy()
    except ImportError:
        pass
    try:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]

        doc = pdfium.PdfDocument(pdf_bytes)
        page = doc[0]
        bm = page.render(scale=dpi / 72.0)
        pil_img = bm.to_pil().convert("RGB")
        arr = np.asarray(pil_img, dtype=np.uint8)
        page.close()
        doc.close()
        return arr
    except ImportError:
        pass
    import shutil
    import subprocess
    import tempfile

    if shutil.which("pdftoppm") is not None:
        with tempfile.TemporaryDirectory() as td:
            pdf_path = f"{td}/out.pdf"
            out_prefix = f"{td}/page"
            with open(pdf_path, "wb") as fh:
                fh.write(pdf_bytes)
            subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-r",
                    str(dpi),
                    "-singlefile",
                    pdf_path,
                    out_prefix,
                ],
                check=True,
                capture_output=True,
            )
            with open(f"{out_prefix}.png", "rb") as fh:
                return _decode_png(fh.read())
    return None


def _is_wgpu_adapter_unavailable(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "no suitable graphics adapter",
            "adapter",
            "no gpu",
            "wgpu unavailable",
            "vulkan",
            "failed to find an appropriate adapter",
        )
    )


def _render_all_raster_backends(
    fig: Any, *, dpi: int = 120, include_svg_fallback: bool = True
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    out["cpu_direct"] = _decode_png(fig.to_png(dpi=dpi, backend="cpu"))
    try:
        out["wgpu"] = _decode_png(fig.to_png(dpi=dpi, backend="wgpu"))
    except RuntimeError as exc:
        if not _is_wgpu_adapter_unavailable(exc):
            raise
    pdf_bytes = fig.to_pdf()
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 500
    pdf_rgb = _render_pdf_to_rgb(pdf_bytes, dpi=dpi)
    if _pdf_rasterizer_available():
        assert pdf_rgb is not None, "PDF rasterizer available but returned None"
    if pdf_rgb is not None:
        out["pdf"] = pdf_rgb
    if include_svg_fallback and getattr(fig, "_axes", None):
        ax0 = fig._axes[0]
        ax0.add_rect(
            0.0,
            0.0,
            1e-4,
            1e-4,
            facecolor="none",
            edgecolor="none",
            alpha=0.0,
            hatch="/",
        )
        out["svg_fallback"] = _decode_png(fig.to_png(dpi=dpi, backend="cpu"))
    return out


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ---------------------------------------------------------------------------
# Bug 1: FancyArrowPatch arrowhead sizing & aspect-ratio parity
# ---------------------------------------------------------------------------


class TestFancyArrowPatchParity:
    def test_explicit_head_length_width_default_mutation_scale_matches_mpl(
        self,
    ) -> None:
        """FancyArrowPatch(arrowstyle='-|>,head_length=6.5,head_width=3.8') defaults
        mutation_scale=1.0 (not 10.0), producing a ~6.5 pt x 7.6 pt head instead of a
        giant ~97 pt x 76 pt triangle.
        """
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(xlim=(0, 10), ylim=(0, 1))
        arr = FancyArrowPatch(
            (1.0, 0.5),
            (9.0, 0.5),
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            color="#d62728",
            lw=1.5,
        )
        assert arr.get_mutation_scale() == pytest.approx(1.0)
        ax.add_patch(arr)

        svg = fig.to_svg()
        poly_m = re.search(r'<polygon\s+points="([^"]+)"[^>]*fill="#d62728"', svg)
        assert poly_m is not None, "Expected filled arrowhead polygon in SVG"
        pts = [
            tuple(float(v) for v in pair.split(","))
            for pair in poly_m.group(1).strip().split()
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        head_len_pt = max(xs) - min(xs)
        head_wid_pt = max(ys) - min(ys)
        assert head_len_pt == pytest.approx(6.5, abs=0.4)
        assert head_wid_pt == pytest.approx(7.6, abs=0.4)

        # Verify raster backends do NOT blow up the arrowhead across the canvas
        for name, img in _render_all_raster_backends(fig, dpi=120).items():
            red_mask = (img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80)
            ys_px, xs_px = np.where(red_mask)
            assert ys_px.size > 20, f"[{name}] Expected visible red arrow"
            # Total vertical span of a horizontal arrow with 7.6 pt head at 120 dpi is ~13 px
            span_y_pt = (ys_px.max() - ys_px.min()) * 72.0 / 120.0
            assert 4.0 <= span_y_pt <= 16.0, (
                f"[{name}] Arrowhead vertical span {span_y_pt:.1f} pt out of expected range"
            )

    def test_mutation_scale_16_default_curve_matches_mpl(self) -> None:
        """FancyArrowPatch(arrowstyle='-|>', mutation_scale=16) yields ~6.4 pt x 6.4 pt head."""
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(xlim=(0, 10), ylim=(0, 1))
        arr = FancyArrowPatch(
            (1.0, 0.5),
            (9.0, 0.5),
            arrowstyle="-|>",
            mutation_scale=16.0,
            color="#1f77b4",
            lw=1.5,
        )
        ax.add_patch(arr)

        svg = fig.to_svg()
        poly_m = re.search(r'<polygon\s+points="([^"]+)"[^>]*fill="#1f77b4"', svg)
        assert poly_m is not None
        pts = [
            tuple(float(v) for v in pair.split(","))
            for pair in poly_m.group(1).strip().split()
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        assert (max(xs) - min(xs)) == pytest.approx(6.4, abs=0.4)
        assert (max(ys) - min(ys)) == pytest.approx(6.4, abs=0.4)

    def test_curved_arrow_and_nonsquare_aspect_ratio_no_distortion(self) -> None:
        """Curved arc3 arrows on extreme 100:1 data aspect ratios keep exact point-sized heads."""
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(xlim=(0, 100), ylim=(0, 1))
        arr1 = FancyArrowPatch(
            (10.0, 0.35),
            (90.0, 0.65),
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            connectionstyle="arc3,rad=0.2",
            color="#2ca02c",
            lw=1.5,
        )
        arr2 = FancyArrowPatch(
            (90.0, 0.25),
            (10.0, 0.75),
            arrowstyle="-|>",
            connectionstyle="arc3,rad=-0.2",
            mutation_scale=16.0,
            color="#9467bd",
            lw=1.5,
        )
        ax.add_patch(arr1)
        ax.add_patch(arr2)

        svg = fig.to_svg()
        for hex_col in ("#2ca02c", "#9467bd"):
            poly_m = re.search(
                rf'<polygon\s+points="([^"]+)"[^>]*fill="{hex_col}"', svg
            )
            assert poly_m is not None, f"Missing curved arrowhead polygon for {hex_col}"
            pts = [
                tuple(float(v) for v in pair.split(","))
                for pair in poly_m.group(1).strip().split()
            ]
            assert len(pts) == 3
            # Measure triangle side lengths in SVG points (tip-to-wings & base width)
            p0, p1, p2 = pts
            base_w = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            mid_base = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            tip_len = float(np.hypot(p0[0] - mid_base[0], p0[1] - mid_base[1]))
            assert 4.5 <= tip_len <= 9.0, f"{hex_col} tip_len={tip_len:.2f} pt"
            assert 4.5 <= base_w <= 10.0, f"{hex_col} base_w={base_w:.2f} pt"

    def test_curved_arrow_resize_and_late_limits_preserve_exact_head_size(self) -> None:
        """Curved FancyArrowPatch recomputes live geometry on set_size_inches and late xlim/ylim."""

        def _measure_head_pt(svg: str, color: str) -> tuple[float, float]:
            m = re.search(rf'<polygon\s+points="([^"]+)"[^>]*fill="{color}"', svg)
            assert m is not None, f"Missing polygon for {color}"
            pts = [
                tuple(float(v) for v in pair.split(","))
                for pair in m.group(1).strip().split()
            ]
            assert len(pts) == 3
            p0, p1, p2 = pts
            base_w = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            mid_base = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            tip_len = float(np.hypot(p0[0] - mid_base[0], p0[1] - mid_base[1]))
            return (tip_len, base_w)

        # Case A: resize 5x3 -> 10x3 preserves ~6.40 x 6.40 pt head
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(xlim=(0, 10), ylim=(0, 1))
        ax.add_patch(
            FancyArrowPatch(
                (1.0, 0.5),
                (9.0, 0.5),
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.25",
                mutation_scale=16.0,
                color="#1f77b4",
                lw=1.5,
            )
        )
        hl1, hw1 = _measure_head_pt(fig.to_svg(), "#1f77b4")
        assert hl1 == pytest.approx(6.4, abs=0.4)
        assert hw1 == pytest.approx(6.4, abs=0.4)

        fig.set_size_inches(10.0, 3.0)
        hl2, hw2 = _measure_head_pt(fig.to_svg(), "#1f77b4")
        assert hl2 == pytest.approx(6.4, abs=0.4)
        assert hw2 == pytest.approx(6.4, abs=0.4)

        # Case B: added BEFORE xlim/ylim are set still yields ~6.40 x 6.40 pt head
        fig_late, ax_late = plt.subplots(figsize=(5.0, 3.0))
        ax_late.add_patch(
            FancyArrowPatch(
                (1.0, 0.5),
                (9.0, 0.5),
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.25",
                mutation_scale=16.0,
                color="#d62728",
                lw=1.5,
            )
        )
        ax_late.format(xlim=(0, 10), ylim=(0, 1))
        hl3, hw3 = _measure_head_pt(fig_late.to_svg(), "#d62728")
        assert hl3 == pytest.approx(6.4, abs=0.4)
        assert hw3 == pytest.approx(6.4, abs=0.4)

    def test_log_scale_curved_head_and_straight_shrink_exact_pt(self) -> None:
        """Log-scale curved arrows keep visible heads across all backends, and straight
        shrinkA=shrinkB=12 trims exactly 12 pt at both ends in screen points."""
        # Curved arrow on xscale='log'
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(xscale="log", xlim=(1.0, 1000.0), ylim=(0.0, 1.0))
        ax.add_patch(
            FancyArrowPatch(
                (2.0, 0.5),
                (10.0, 0.5),
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.25",
                mutation_scale=16.0,
                color="#d62728",
                lw=1.5,
            )
        )
        svg = fig.to_svg()
        m = re.search(r'<polygon\s+points="([^"]+)"[^>]*fill="#d62728"', svg)
        assert m is not None, "Expected visible curved arrowhead on log axis in SVG"
        pts = [
            tuple(float(v) for v in pair.split(","))
            for pair in m.group(1).strip().split()
        ]
        p0, p1, p2 = pts
        base_w = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        mid_base = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
        tip_len = float(np.hypot(p0[0] - mid_base[0], p0[1] - mid_base[1]))
        assert tip_len == pytest.approx(6.4, abs=0.6)
        assert base_w == pytest.approx(6.4, abs=0.6)

        for name, img in _render_all_raster_backends(fig, dpi=120).items():
            red_px = int(
                np.sum((img[..., 0] > 180) & (img[..., 1] < 80) & (img[..., 2] < 80))
            )
            assert red_px > 25, (
                f"[{name}] Missing red curved arrow on log axis ({red_px}px)"
            )

        # Straight arrow on xscale='log' with shrinkA=12, shrinkB=12
        fig2, ax2 = plt.subplots(figsize=(5.0, 3.0))
        ax2.format(xscale="log", xlim=(1.0, 1000.0), ylim=(0.0, 1.0))
        ax2.add_patch(
            FancyArrowPatch(
                (10.0, 0.5),
                (900.0, 0.5),
                arrowstyle="-|>",
                mutation_scale=16.0,
                shrinkA=12.0,
                shrinkB=12.0,
                color="#1f77b4",
                lw=1.8,
            )
        )
        svg2 = fig2.to_svg()
        layout2 = json.loads(fig2._handle.layout_json())
        pb2 = layout2["axes"][0]["plot_box"]
        x_a_pt = pb2["x"] + (np.log10(10.0) / 3.0) * pb2["width"]
        x_b_pt = pb2["x"] + (np.log10(900.0) / 3.0) * pb2["width"]
        line_m = re.search(
            r'<line\s+x1="([^"]+)"\s+y1="[^"]+"\s+x2="([^"]+)"[^>]*stroke="#1f77b4"',
            svg2,
        )
        poly_m = re.search(r'<polygon\s+points="([^"]+)"[^>]*fill="#1f77b4"', svg2)
        assert line_m is not None and poly_m is not None
        x1_actual = float(line_m.group(1))
        poly_xs = [float(p.split(",")[0]) for p in poly_m.group(1).strip().split()]
        tip_x_actual = max(poly_xs)
        assert x1_actual == pytest.approx(x_a_pt + 12.0, abs=0.5)
        assert tip_x_actual == pytest.approx(x_b_pt - 12.0, abs=0.5)

    def test_inverted_axis_arc3_bends_upward_and_linear_arc_shrink_exact(self) -> None:
        """Inverted xlim=(100, 0) with rad=+0.28 bends UPWARD (matching Matplotlib),
        and linear arc shrinkA=12 trims exactly 12 pt along the curve."""
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.format(xlim=(100.0, 0.0), ylim=(0.0, 1.0))
        ax.add_patch(
            FancyArrowPatch(
                (10.0, 0.5),
                (90.0, 0.5),
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.28",
                mutation_scale=16.0,
                color="#2ca02c",
                lw=1.5,
            )
        )
        svg = fig.to_svg()
        layout = json.loads(fig._handle.layout_json())
        pb = layout["axes"][0]["plot_box"]
        chord_y_svg = pb["y"] + 0.5 * pb["height"]

        def _extract_stroke_pts(svg_text: str, color: str) -> list[tuple[float, float]]:
            pm = re.search(rf'<path[^>]*d="([^"]+)"[^>]*stroke="{color}"', svg_text)
            if pm is not None:
                nums = [
                    float(v)
                    for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", pm.group(1))
                ]
                return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            pl_m = re.search(
                rf'<polyline[^>]*points="([^"]+)"[^>]*stroke="{color}"', svg_text
            )
            assert pl_m is not None, f"Missing path/polyline for {color}"
            return [
                tuple(float(v) for v in pair.split(","))
                for pair in pl_m.group(1).strip().split()
            ]

        pl_pts = _extract_stroke_pts(svg, "#2ca02c")
        assert len(pl_pts) >= 5
        mid_y_svg = pl_pts[len(pl_pts) // 2][1]
        assert mid_y_svg < chord_y_svg - 15.0, (
            f"Expected inverted arc3 rad=+0.28 to bow UPWARD (mid_y={mid_y_svg:.2f} < chord={chord_y_svg:.2f})"
        )

        # Linear arc with shrinkA=12 trims 12.0 ± 0.5 pt along the curve
        fig2, ax2 = plt.subplots(figsize=(5.0, 3.0))
        ax2.format(xlim=(0.0, 100.0), ylim=(0.0, 1.0))
        ax2.add_patch(
            FancyArrowPatch(
                (10.0, 0.5),
                (90.0, 0.5),
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.28",
                mutation_scale=16.0,
                shrinkA=12.0,
                color="#9467bd",
                lw=1.5,
            )
        )
        svg2 = fig2.to_svg()
        layout2 = json.loads(fig2._handle.layout_json())
        pb2 = layout2["axes"][0]["plot_box"]
        p_a_svg = (pb2["x"] + 0.10 * pb2["width"], pb2["y"] + 0.5 * pb2["height"])
        pl2_pts = _extract_stroke_pts(svg2, "#9467bd")
        assert len(pl2_pts) >= 5
        dist_start = float(
            np.hypot(pl2_pts[0][0] - p_a_svg[0], pl2_pts[0][1] - p_a_svg[1])
        )
        assert dist_start == pytest.approx(12.0, abs=0.5)

    def test_grid_replacement_does_not_leak_stale_fancy_arrows(self) -> None:
        """Replacing a figure's grid via `f.subplots(1, 2)` clears stale `_fancy_arrow_axes`
        so user line data on the new axes is never overwritten."""
        f, a = plt.subplots(figsize=(5.0, 3.0))
        a.format(xlim=(0, 100), ylim=(0, 1))
        a.add_patch(
            FancyArrowPatch(
                (10.0, 0.5),
                (90.0, 0.5),
                arrowstyle="-|>",
                mutation_scale=16.0,
                connectionstyle="arc3,rad=0.28",
            )
        )
        g = f.subplots(1, 2)
        g[0].plot([0.0, 1.0], [9.0, 10.0])
        f.to_svg()
        spec = json.loads(f.to_json())
        line0 = spec["axes"][0]["series"][0]["Line"]
        assert line0["x"] == [0.0, 1.0]
        assert line0["y"] == [9.0, 10.0]

    def test_autoscaled_curved_arrows_converge_without_drift_or_collapse(self) -> None:
        """Curved FancyArrowPatch with NO explicit xlim/ylim decouples autolimits from
        generated Bezier bulge & arrowheads: exact 6.4x6.4 pt head and byte-identical
        consecutive `to_svg()` outputs for both diagonal and horizontal arrows."""

        def _measure_head(svg: str, color: str) -> tuple[float, float]:
            m = re.search(rf'<polygon\s+points="([^"]+)"[^>]*fill="{color}"', svg)
            assert m is not None
            pts = [
                tuple(float(v) for v in pair.split(","))
                for pair in m.group(1).strip().split()
            ]
            p0, p1, p2 = pts
            base_w = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            mid_base = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            tip_len = float(np.hypot(p0[0] - mid_base[0], p0[1] - mid_base[1]))
            return (tip_len, base_w)

        # Case A: diagonal arrow with NO explicit limits
        f_diag, a_diag = plt.subplots(figsize=(5.0, 3.0))
        a_diag.add_patch(
            FancyArrowPatch(
                (10.0, 0.35),
                (90.0, 0.65),
                arrowstyle="-|>",
                mutation_scale=16.0,
                connectionstyle="arc3,rad=0.28",
                color="#1f77b4",
            )
        )
        svg1 = f_diag.to_svg()
        svg2 = f_diag.to_svg()
        svg3 = f_diag.to_svg()
        assert svg1 == svg2 == svg3, "Consecutive renders must be byte-identical"
        hl, hw = _measure_head(svg1, "#1f77b4")
        assert hl == pytest.approx(6.4, abs=0.4)
        assert hw == pytest.approx(6.4, abs=0.4)

        # Case B: horizontal arrow with NO explicit limits (ylim must not collapse!)
        f_horiz, a_horiz = plt.subplots(figsize=(5.0, 3.0))
        a_horiz.add_patch(
            FancyArrowPatch(
                (10.0, 0.5),
                (90.0, 0.5),
                arrowstyle="-|>",
                mutation_scale=16.0,
                connectionstyle="arc3,rad=0.28",
                color="#d62728",
            )
        )
        h_svg1 = f_horiz.to_svg()
        yb1 = json.loads(f_horiz._handle.layout_json())["axes"][0]["y_bounds"]
        h_svg2 = f_horiz.to_svg()
        yb2 = json.loads(f_horiz._handle.layout_json())["axes"][0]["y_bounds"]
        h_svg3 = f_horiz.to_svg()
        assert h_svg1 == h_svg2 == h_svg3, (
            "Horizontal autoscale renders must be byte-identical"
        )
        assert yb1 == yb2 and (yb1[1] - yb1[0]) > 0.01
        hl_h, hw_h = _measure_head(h_svg1, "#d62728")
        assert hl_h == pytest.approx(6.4, abs=0.4)
        assert hw_h == pytest.approx(6.4, abs=0.4)

        # Case C: one-sided xlim=(0, 100) + inbounds=True (auto-y must not shrink or distort head!)
        f_inx, a_inx = plt.subplots(figsize=(5.0, 3.0))
        a_inx.format(xlim=(0.0, 100.0), inbounds=True)
        a_inx.add_patch(
            FancyArrowPatch(
                (10.0, 0.5),
                (90.0, 0.5),
                arrowstyle="-|>",
                mutation_scale=16.0,
                connectionstyle="arc3,rad=0.28",
                color="#2ca02c",
            )
        )
        inx_svg1 = f_inx.to_svg()
        inx_yb1 = json.loads(f_inx._handle.layout_json())["axes"][0]["y_bounds"]
        inx_svg2 = f_inx.to_svg()
        inx_yb2 = json.loads(f_inx._handle.layout_json())["axes"][0]["y_bounds"]
        inx_svg3 = f_inx.to_svg()
        assert inx_svg1 == inx_svg2 == inx_svg3
        assert inx_yb1 == inx_yb2 and (inx_yb1[1] - inx_yb1[0]) > 0.01
        hl_inx, hw_inx = _measure_head(inx_svg1, "#2ca02c")
        assert hl_inx == pytest.approx(6.4, abs=0.4)
        assert hw_inx == pytest.approx(6.4, abs=0.4)

        # Case D: one-sided ylim=(0, 1) + inbounds=True (auto-x must not drift or distort head!)
        f_iny, a_iny = plt.subplots(figsize=(5.0, 3.0))
        a_iny.format(ylim=(0.0, 1.0), inbounds=True)
        a_iny.add_patch(
            FancyArrowPatch(
                (50.0, 0.1),
                (50.0, 0.9),
                arrowstyle="-|>",
                mutation_scale=16.0,
                connectionstyle="arc3,rad=0.28",
                color="#9467bd",
            )
        )
        iny_svg1 = f_iny.to_svg()
        iny_xb1 = json.loads(f_iny._handle.layout_json())["axes"][0]["x_bounds"]
        iny_svg2 = f_iny.to_svg()
        iny_xb2 = json.loads(f_iny._handle.layout_json())["axes"][0]["x_bounds"]
        iny_svg3 = f_iny.to_svg()
        assert iny_svg1 == iny_svg2 == iny_svg3
        assert iny_xb1 == iny_xb2 and (iny_xb1[1] - iny_xb1[0]) > 0.01
        hl_iny, hw_iny = _measure_head(iny_svg1, "#9467bd")
        assert hl_iny == pytest.approx(6.4, abs=0.4)
        assert hw_iny == pytest.approx(6.4, abs=0.4)


# ---------------------------------------------------------------------------
# Bug 2: ylabel / xlabel rotation parity across all backends
# ---------------------------------------------------------------------------


class TestAxisLabelRotationParity:
    def test_ylabel_rotation_zero_is_horizontal_and_clears_yticks_and_border(
        self,
    ) -> None:
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        ax.plot([0, 1, 2], [0, 50, 100])
        ax.set_ylabel("HorizontalState", rotation=0)

        layout = json.loads(fig._handle.layout_json())
        al = layout["axes"][0]
        yl = al["ylabel"]
        assert yl is not None
        assert yl["text"] == "HorizontalState"
        assert yl["rotation_deg"] == pytest.approx(0.0, abs=1e-6)
        pb = al["plot_box"]
        # Center x must sit comfortably inside left margin and clear y-ticks
        # Rough horizontal text width for 15 chars at ~9-10pt is ~65-80 pt.
        assert yl["x"] > 20.0, f"Horizontal ylabel clipped at left edge: x={yl['x']}"
        assert pb["x"] - yl["x"] > 35.0, (
            f"Horizontal ylabel too close to plot_box/yticks: pb.x={pb['x']}, yl.x={yl['x']}"
        )

        # SVG must NOT rotate the ylabel by -90
        svg = fig.to_svg()
        yl_line = next((ln for ln in svg.splitlines() if ">HorizontalState<" in ln), "")
        assert yl_line, "Expected HorizontalState text in SVG"
        assert "rotate(" not in yl_line, (
            f"Unexpected rotate() on rotation=0 ylabel: {yl_line}"
        )

        # Typst must NOT rotate the ylabel by -90deg
        typ = fig.to_typst()
        assert "HorizontalState" in typ
        for ln in typ.splitlines():
            if "HorizontalState" in ln:
                assert "rotate(" not in ln and "-90" not in ln, (
                    f"Unexpected rotation on Typst rotation=0 ylabel: {ln}"
                )

        # Raster backends: ink around ylabel must be wider than tall (horizontal!)
        dpi = 120
        sx = dpi / 72.0
        for name, img in _render_all_raster_backends(fig, dpi=dpi).items():
            # Crop region strictly to the left of y-tick labels around ylabel.y
            # Right edge of ylabel box is approximately yl.x + 0.5*est_w;
            # check pixels left of plot_box.x - 24pt (well left of y-ticks "100").
            x_end = max(1, int((pb["x"] - 26.0) * sx))
            y_c = int(yl["y"] * sx)
            y0 = max(0, y_c - int(18 * sx))
            y1 = min(img.shape[0], y_c + int(18 * sx))
            crop = img[y0:y1, 0:x_end]
            dark = np.any(crop < 140, axis=-1)
            ys_px, xs_px = np.where(dark)
            assert xs_px.size > 30, f"[{name}] Expected visible horizontal ylabel ink"
            ink_w = int(xs_px.max() - xs_px.min())
            ink_h = int(ys_px.max() - ys_px.min())
            assert ink_w > 2.5 * ink_h, (
                f"[{name}] Expected horizontal ylabel ink (w={ink_w}, h={ink_h})"
            )
            # Must not touch left canvas edge (x=0)
            assert int(xs_px.min()) >= 2, (
                f"[{name}] Horizontal ylabel clipped at left edge: min_x={xs_px.min()}"
            )

    def test_ylabel_90_45_and_xlabel_30_and_format_kwargs(self) -> None:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.plot([0, 1, 2], [0, 1, 2])
        ax.set_ylabel("VerticalLabel", rotation=90)
        svg90 = fig.to_svg()
        ln90 = next((ln for ln in svg90.splitlines() if ">VerticalLabel<" in ln), "")
        assert "rotate(-90" in ln90

        fig2, ax2 = plt.subplots(figsize=(4.5, 3.2))
        ax2.plot([0, 1, 2], [0, 1, 2])
        ax2.set_ylabel("TiltedY", rotation=45)
        ax2.set_xlabel("TiltedXLabel", rotation=30)
        svg2 = fig2.to_svg()
        lny = next((ln for ln in svg2.splitlines() if ">TiltedY<" in ln), "")
        lnx = next((ln for ln in svg2.splitlines() if ">TiltedXLabel<" in ln), "")
        assert "rotate(-45" in lny
        assert "rotate(-30" in lnx

        layout2 = json.loads(fig2._handle.layout_json())
        fig_h = layout2["figure_height_pt"]
        xl = layout2["axes"][0]["xlabel"]
        yl = layout2["axes"][0]["ylabel"]
        assert yl["x"] > 10.0
        assert xl["y"] < fig_h - 6.0

        # Also test via ax.format(ylabelrotation=0, xlabelrotation=30)
        fig3, ax3 = plt.subplots(figsize=(4.5, 3.0))
        ax3.plot([0, 1], [0, 1])
        ax3.format(
            ylabel="FmtY",
            ylabelrotation=0,
            xlabel="FmtX",
            xlabelrotation=30,
        )
        svg3 = fig3.to_svg()
        ln3y = next((ln for ln in svg3.splitlines() if ">FmtY<" in ln), "")
        ln3x = next((ln for ln in svg3.splitlines() if ">FmtX<" in ln), "")
        assert "rotate(" not in ln3y
        assert "rotate(-30" in ln3x

    def test_spanning_grid_labels_preserve_uniform_rotation_and_keep_mismatched_separate(
        self,
    ) -> None:
        """2x2 subplots with uniform rotated labels preserve rotation on collapsed span labels;
        mismatched per-axis rotations stay separate and unmerged."""
        fig, axs = plt.subplots(2, 2, figsize=(6.0, 4.5), span=True)
        for ax in axs:
            ax.plot([0, 1], [0, 10])
        axs.format(
            xlabel="SharedXLabel",
            xlabelrotation=30,
            ylabel="SharedYLabel",
            ylabelrotation=0,
        )
        svg = fig.to_svg()
        x_lines = [ln for ln in svg.splitlines() if ">SharedXLabel<" in ln]
        y_lines = [ln for ln in svg.splitlines() if ">SharedYLabel<" in ln]
        assert len(x_lines) == 1, (
            f"Expected 1 collapsed SharedXLabel, got {len(x_lines)}"
        )
        assert len(y_lines) == 1, (
            f"Expected 1 collapsed SharedYLabel, got {len(y_lines)}"
        )
        assert "rotate(-30" in x_lines[0], (
            f"Expected -30 deg on spanning xlabel: {x_lines[0]}"
        )
        assert "rotate(" not in y_lines[0], (
            f"Expected horizontal spanning ylabel: {y_lines[0]}"
        )

        # Mismatched rotations must NOT collapse
        fig2, axs2 = plt.subplots(2, 2, figsize=(6.0, 4.5), span=True)
        for ax in axs2:
            ax.plot([0, 1], [0, 10])
        axs2[0].format(ylabel="YAxis", ylabelrotation=0)
        axs2[2].format(
            ylabel="YAxis", ylabelrotation=90, xlabel="XAxis", xlabelrotation=0
        )
        axs2[3].format(xlabel="XAxis", xlabelrotation=30)
        svg2 = fig2.to_svg()
        x2_lines = [ln for ln in svg2.splitlines() if ">XAxis<" in ln]
        y2_lines = [ln for ln in svg2.splitlines() if ">YAxis<" in ln]
        assert len(x2_lines) == 2
        assert len(y2_lines) == 2
        assert any("rotate(" not in ln for ln in x2_lines)
        assert any("rotate(-30" in ln for ln in x2_lines)
        assert any("rotate(" not in ln for ln in y2_lines)
        assert any("rotate(-90" in ln for ln in y2_lines)


# ---------------------------------------------------------------------------
# Bug 3: pcolormesh + DiscreteColormap + BoundaryNorm + colorbar + edgecolor
# ---------------------------------------------------------------------------


class TestDiscretePcolormeshColorbarParity:
    def test_five_color_discrete_pcolormesh_colorbar_and_white_edges_all_backends(
        self,
    ) -> None:
        colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
        cmap = plt.DiscreteColormap(colors)
        norm = plt.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], 5)
        z = np.array([[0, 1, 2, 3, 4]], dtype=float)

        fig, ax = plt.subplots(figsize=(5.2, 2.6))
        m = ax.pcolormesh(z, cmap=cmap, norm=norm, edgecolor="white", linewidth=2.0)
        fig.colorbar(m, ticks=[0, 1, 2, 3, 4])

        # Inspect mappable & FigureSpec directly
        assert m.levels == [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
        assert m.vmin == pytest.approx(-0.5)
        assert m.vmax == pytest.approx(4.5)

        svg = fig.to_svg()

        # (3a) Colorbar must have EXACTLY 5 bands (10 gradient stops / 5 crisp rects), NOT 6!
        grad_m = re.search(
            r'<linearGradient id="cb-grad-0"[^>]*>(.*?)</linearGradient>',
            svg,
            re.DOTALL,
        )
        assert grad_m is not None
        stop_colors = re.findall(r'stop-color="(#[0-9a-fA-F]{6})"', grad_m.group(1))
        assert len(stop_colors) == 10, f"Expected 5 bands (10 stops), got {stop_colors}"
        band_colors = [stop_colors[2 * i].lower() for i in range(5)]
        assert band_colors == colors, (
            f"Expected exact 5 colorbar band colors {colors}, got {band_colors}"
        )

        # (3b) QuadMesh SVG cell fills must match colors[0..5] EXACTLY (no shift on value 3!)
        cb_marker = svg.find('fill="url(#cb-grad-0)"')
        assert cb_marker > 0
        axes_svg = svg[:cb_marker]
        cell_fills = [
            c.lower()
            for c in re.findall(r'<rect[^>]*fill="(#[0-9a-fA-F]{6})"', axes_svg)
            if c.lower() != "#ffffff"
        ]
        assert cell_fills == colors, (
            f"Expected exact 5 cell fill colors {colors}, got {cell_fills}"
        )

        # (3c) All 5 explicit colorbar tick labels "0".."4" must be present in SVG & Typst
        cb_svg = svg[cb_marker:]
        cb_tick_texts = re.findall(r"<text[^>]*>([^<]+)</text>", cb_svg)
        assert cb_tick_texts == ["0", "1", "2", "3", "4"], (
            f"Expected all 5 colorbar ticks ['0'..'4'], got {cb_tick_texts}"
        )

        typ = fig.to_typst()
        for lbl in ("0", "1", "2", "3", "4"):
            assert f"[{lbl}]" in typ or f'"{lbl}"' in typ, (
                f"Expected colorbar tick {lbl!r} in Typst output"
            )

        # (3d) SVG must contain white cell edge strokes
        assert 'stroke="#ffffff"' in axes_svg and 'stroke-width="2.00"' in axes_svg

        # Pixel-level verification across CPU direct, SVG fallback, WGPU, and PDF!
        layout = json.loads(fig._handle.layout_json())
        pb = layout["axes"][0]["plot_box"]
        cb_bar = layout["colorbars"][0]["bar_rect"]
        dpi = 120
        sx = dpi / 72.0

        for name, img in _render_all_raster_backends(fig, dpi=dpi).items():
            # Verify each of the 5 pcolormesh cell centers has the EXACT expected RGB color
            for k, expected_hex in enumerate(colors):
                cx = int((pb["x"] + (k + 0.5) / 5.0 * pb["width"]) * sx)
                cy = int((pb["y"] + 0.5 * pb["height"]) * sx)
                actual = img[cy, cx].astype(int)
                expected = np.array(_hex_to_rgb(expected_hex), dtype=int)
                diff = int(np.max(np.abs(actual - expected)))
                assert diff <= 6, (
                    f"[{name}] Cell {k} color mismatch: got {actual.tolist()}, expected {expected.tolist()}"
                )

            # Verify white cell edges between adjacent cells (4 internal boundaries)
            for k in range(1, 5):
                ex = int(round((pb["x"] + (k / 5.0) * pb["width"]) * sx))
                cy = int((pb["y"] + 0.5 * pb["height"]) * sx)
                # Sample a tiny horizontal window [ex-2..ex+2] for bright white edge pixels
                strip = img[cy, max(0, ex - 2) : min(img.shape[1], ex + 3)]
                max_bright = int(np.max(np.min(strip, axis=-1)))
                assert max_bright >= 235, (
                    f"[{name}] Missing white cell edge at boundary {k} (x={ex}), strip={strip.tolist()}"
                )

            # Verify each of the 5 vertical colorbar band centers matches colors[k]
            for k, expected_hex in enumerate(colors):
                bx = int((cb_bar["x"] + 0.5 * cb_bar["width"]) * sx)
                # Bottom-to-top: band 0 is at bottom, band 4 is at top
                by = int(
                    (cb_bar["y"] + (1.0 - (k + 0.5) / 5.0) * cb_bar["height"]) * sx
                )
                actual = img[by, bx].astype(int)
                expected = np.array(_hex_to_rgb(expected_hex), dtype=int)
                diff = int(np.max(np.abs(actual - expected)))
                assert diff <= 6, (
                    f"[{name}] Colorbar band {k} mismatch: got {actual.tolist()}, expected {expected.tolist()}"
                )

    def test_compact_colorbar_never_drops_explicit_ticks(self) -> None:
        """Even on a short 1.1-inch figure, explicit ticks=[0, 1, 2, 3, 4] must ALL render."""
        colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
        cmap = plt.DiscreteColormap(colors)
        norm = plt.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], 5)
        z = np.array([[0, 1, 2, 3, 4]], dtype=float)

        fig, ax = plt.subplots(figsize=(5.0, 1.1))
        m = ax.pcolormesh(z, cmap=cmap, norm=norm)
        fig.colorbar(m, ticks=[0, 1, 2, 3, 4])

        svg = fig.to_svg()
        cb_marker = svg.find('fill="url(#cb-grad-0)"')
        assert cb_marker > 0
        cb_ticks = re.findall(r"<text[^>]*>([^<]+)</text>", svg[cb_marker:])
        assert cb_ticks == ["0", "1", "2", "3", "4"]

        # Ensure all raster backends render cleanly too
        _render_all_raster_backends(fig, dpi=100)

    @pytest.mark.parametrize("n_colors", [3, 4, 5, 6, 7])
    def test_discrete_colormap_boundary_norm_general_n(self, n_colors: int) -> None:
        """Bin-center mapping matches exact DiscreteColormap colors for arbitrary N."""
        palette = [
            "#e41a1c",
            "#377eb8",
            "#4daf4a",
            "#984ea3",
            "#ff7f00",
            "#a65628",
            "#f781bf",
        ][:n_colors]
        bounds = [i - 0.5 for i in range(n_colors + 1)]
        cmap = plt.DiscreteColormap(palette)
        norm = plt.BoundaryNorm(bounds, n_colors)
        z = np.array([list(range(n_colors))], dtype=float)

        fig, ax = plt.subplots(figsize=(4.8, 2.4))
        m = ax.pcolormesh(z, cmap=cmap, norm=norm)
        fig.colorbar(m, ticks=list(range(n_colors)))

        svg = fig.to_svg()
        cb_marker = svg.find('fill="url(#cb-grad-0)"')
        assert cb_marker > 0
        cell_fills = [
            c.lower()
            for c in re.findall(r'<rect[^>]*fill="(#[0-9a-fA-F]{6})"', svg[:cb_marker])
            if c.lower() != "#ffffff"
        ]
        assert cell_fills == palette

        grad_m = re.search(
            r'<linearGradient id="cb-grad-0"[^>]*>(.*?)</linearGradient>',
            svg,
            re.DOTALL,
        )
        assert grad_m is not None
        stop_colors = re.findall(r'stop-color="(#[0-9a-fA-F]{6})"', grad_m.group(1))
        assert len(stop_colors) == 2 * n_colors
        assert [stop_colors[2 * i].lower() for i in range(n_colors)] == palette

        cb_ticks = re.findall(r"<text[^>]*>([^<]+)</text>", svg[cb_marker:])
        assert cb_ticks == [str(i) for i in range(n_colors)]

    def test_matplotlib_listed_colormap_and_boundary_norm_interop(self) -> None:
        mcolors = pytest.importorskip("matplotlib.colors")
        palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
        cmap = mcolors.ListedColormap(palette)
        norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], 5)
        z = np.array([[0, 1, 2, 3, 4]], dtype=float)

        fig, ax = plt.subplots(figsize=(4.8, 2.4))
        m = ax.pcolormesh(z, cmap=cmap, norm=norm, edgecolor="white", linewidth=1.5)
        fig.colorbar(m, ticks=[0, 1, 2, 3, 4])

        svg = fig.to_svg()
        cb_marker = svg.find('fill="url(#cb-grad-0)"')
        assert cb_marker > 0
        cell_fills = [
            c.lower()
            for c in re.findall(r'<rect[^>]*fill="(#[0-9a-fA-F]{6})"', svg[:cb_marker])
            if c.lower() != "#ffffff"
        ]
        assert cell_fills == palette
        assert 'stroke="#ffffff"' in svg[:cb_marker]

    def test_wgpu_large_quadmesh_over_10000_cells_draws_edges(self) -> None:
        """101x101 (10,201 > 10,000 cells) QuadMesh with edgecolor='white' must still render
        cell edges on WGPU (and CPU), differing substantially from edgecolor=None."""
        rng = np.random.default_rng(7)
        z = rng.uniform(0.0, 1.0, size=(101, 101))

        fig_no_edge, ax0 = plt.subplots(figsize=(8.0, 8.0))
        ax0.pcolormesh(z, cmap="viridis")

        fig_white_edge, ax1 = plt.subplots(figsize=(8.0, 8.0))
        ax1.pcolormesh(z, cmap="viridis", edgecolor="white", linewidth=1.5)

        cpu_no = _decode_png(fig_no_edge.to_png(dpi=144, backend="cpu"))
        cpu_ed = _decode_png(fig_white_edge.to_png(dpi=144, backend="cpu"))
        cpu_diff = float(np.mean(np.abs(cpu_ed.astype(float) - cpu_no.astype(float))))
        assert cpu_diff > 10.0, (
            f"CPU 101x101 white edges barely differed: {cpu_diff:.2f}"
        )

        try:
            wgpu_no = _decode_png(fig_no_edge.to_png(dpi=144, backend="wgpu"))
            wgpu_ed = _decode_png(fig_white_edge.to_png(dpi=144, backend="wgpu"))
        except RuntimeError as exc:
            if _is_wgpu_adapter_unavailable(exc):
                pytest.skip(f"WGPU adapter unavailable: {exc}")
            raise
        wgpu_diff = float(
            np.mean(np.abs(wgpu_ed.astype(float) - wgpu_no.astype(float)))
        )
        assert wgpu_diff > 10.0, (
            f"WGPU 101x101 (>10k cells) dropped cell edges: mean abs diff={wgpu_diff:.2f}"
        )
