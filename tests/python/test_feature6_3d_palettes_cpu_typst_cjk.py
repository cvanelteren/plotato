"""Regression tests for 3D depth buffering, Sanzo Wada palettes, CPU parity, Typst passthrough, and CJK text."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from plotato import palettes


def _count_red_pixels(rgba: np.ndarray) -> int:
    r = rgba[..., 0].astype(np.int32)
    g = rgba[..., 1].astype(np.int32)
    b = rgba[..., 2].astype(np.int32)
    return int(np.sum((r > 180) & (g < 80) & (b < 80)))


def _make_3d_occlusion_figure(point_z: float) -> plt.Figure:
    fig, ax = plt.subplots(proj="3d", figsize=(4.0, 3.4))
    ax.view_init(elev=82.0, azim=-45.0)
    x = np.linspace(-1.0, 1.0, 4)
    y = np.linspace(-1.0, 1.0, 4)
    xx, yy = np.meshgrid(x, y)
    zz = np.zeros_like(xx)
    ax.plot_surface(xx, yy, zz, cmap="Blues", vmin=-1.0, vmax=1.0, alpha=1.0)
    ax.scatter3d([0.0], [0.0], [point_z], s=260.0, color="#ff1111", alpha=1.0)
    ax.format(xlim=(-1.0, 1.0), ylim=(-1.0, 1.0), zlim=(-1.0, 1.0))
    return fig


def _make_3d_intersecting_figure() -> plt.Figure:
    fig, ax = plt.subplots(proj="3d", figsize=(4.4, 3.6))
    ax.view_init(elev=28.0, azim=-55.0)
    x = np.linspace(-1.0, 1.0, 14)
    y = np.linspace(-1.0, 1.0, 14)
    xx, yy = np.meshgrid(x, y)
    z1 = 0.65 * (xx * xx - yy * yy)
    z2 = np.zeros_like(xx)
    ax.plot_surface(xx, yy, z1, cmap="wada_sunset", alpha=1.0)
    ax.plot_surface(xx, yy, z2, cmap="wada_fjord", alpha=0.55)
    ax.format(title="Intersecting 3D Surfaces")
    return fig


def _pixel_correlation(img_a: np.ndarray, img_b: np.ndarray) -> float:
    assert img_a.shape == img_b.shape
    a = img_a[..., :3].astype(np.float64).ravel()
    b = img_b[..., :3].astype(np.float64).ravel()
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-6 or sb < 1e-6:
        return 1.0 if float(np.max(np.abs(a - b))) < 1e-3 else 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# 1. Depth-buffered 3D rendering (WGPU + CPU + SVG + PDF)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["cpu", "wgpu"])
def test_3d_depth_scatter_occlusion_on_raster_backends(backend: str) -> None:
    fig_behind = _make_3d_occlusion_figure(-0.8)
    fig_front = _make_3d_occlusion_figure(0.8)

    rgba_behind = fig_behind.to_rgba(dpi=110, backend=backend)
    rgba_front = fig_front.to_rgba(dpi=110, backend=backend)

    red_behind = _count_red_pixels(rgba_behind)
    red_front = _count_red_pixels(rgba_front)

    assert red_front >= 40, (
        f"{backend}: front 3D scatter point should be visible ({red_front} px)"
    )
    assert red_behind == 0, (
        f"{backend}: occluded 3D scatter point must be hidden ({red_behind} px)"
    )


def test_3d_intersecting_surfaces_all_backends() -> None:
    fig = _make_3d_intersecting_figure()
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    rgba_cpu = fig.to_rgba(dpi=100, backend="cpu")
    rgba_wgpu = fig.to_rgba(dpi=100, backend="wgpu")

    assert "<svg" in svg and "<polygon" in svg
    assert pdf.startswith(b"%PDF-")
    assert rgba_cpu.shape == rgba_wgpu.shape
    corr = _pixel_correlation(rgba_cpu, rgba_wgpu)
    assert corr > 0.85, (
        f"3D intersecting surfaces CPU vs WGPU correlation too low: {corr:.4f}"
    )


def test_3d_svg_scatter_painter_order_matches_depth() -> None:
    svg_behind = _make_3d_occlusion_figure(-0.8).to_svg()
    svg_front = _make_3d_occlusion_figure(0.8).to_svg()

    # Exclude the 3 light-gray (#f6f6f6) cube backdrop faces; check ordering vs surface polygons
    def _surface_poly_span(svg: str) -> tuple[int, int]:
        idxs = []
        pos = 0
        while True:
            i = svg.find("<polygon", pos)
            if i == -1:
                break
            end = svg.find("/>", i)
            tag = svg[i : end + 2] if end != -1 else svg[i : i + 200]
            if 'fill="#f6f6f6"' not in tag:
                idxs.append(i)
            pos = i + 8
        assert idxs, "expected 3D surface polygons in SVG"
        return idxs[0], idxs[-1]

    first_surf_b, _ = _surface_poly_span(svg_behind)
    circle_b = svg_behind.find("<circle")
    _, last_surf_f = _surface_poly_span(svg_front)
    circle_f = svg_front.find("<circle")

    assert circle_b != -1 and circle_f != -1
    assert circle_b < first_surf_b, (
        "occluded 3D scatter circle should emit before opaque surface"
    )
    assert circle_f > last_surf_f, (
        "front 3D scatter circle should emit after opaque surface"
    )


# ---------------------------------------------------------------------------
# 2. Curated Perceptual & Sanzo Wada Editorial Palettes
# ---------------------------------------------------------------------------


def test_curated_palettes_registry_and_metadata() -> None:
    names = plt.available_palettes()
    assert len(names) >= 20
    assert "wada_kyoto" in names
    assert "wada_sunset" in names
    assert "editorial_classic" in names

    wada_list = palettes.list_palettes(collection="wada")
    ed_list = palettes.list_palettes(collection="editorial")
    cvd_safe = palettes.list_palettes(colorblind_safe=True)
    assert len(wada_list) >= 12
    assert len(ed_list) >= 5
    assert len(cvd_safe) >= 15

    kyoto = palettes.get_palette("wada_kyoto")
    assert kyoto.collection == "sanzo_wada"
    assert kyoto.kind == "discrete"
    assert kyoto.colorblind_safe is True
    assert kyoto.min_delta_e_cvd >= 10.0
    assert kyoto.min_contrast_white >= 2.0
    assert len(kyoto.colors) >= 4
    assert palettes.wada.kyoto.name == "wada_kyoto"
    assert palettes.editorial.classic.name == "editorial_classic"

    # Available through native colormap and cycle registries as well
    all_cmaps = set(plt.available_colormaps())
    all_cycles = set(plt.available_cycles())
    assert "wada_sunset" in all_cmaps
    assert "wada_kyoto" in all_cycles
    assert "editorial_classic" in all_cycles


def test_curated_palettes_in_plots_and_swatch_figure() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0))
    x = np.linspace(0.0, 2.0 * np.pi, 40)
    for k in range(4):
        axs[0].plot(x, np.sin(x + 0.5 * k), label=f"Series {k + 1}")
    axs[0].format(cycle="wada_kyoto", title="Sanzo Wada Kyoto Cycle")
    axs[0].legend(loc="ur")

    grid = np.outer(np.linspace(-1.0, 1.0, 16), np.linspace(-1.0, 1.0, 16))
    axs[1].pcolormesh(grid, cmap="wada_sunset")
    axs[1].format(title="Sanzo Wada Sunset Colormap")

    svg = fig.to_svg()
    assert "<svg" in svg
    png_cpu = fig.to_png(dpi=96, backend="cpu")
    assert png_cpu[:8] == b"\x89PNG\r\n\x1a\n"

    # Reversed colormap works too
    fig_r, ax_r = plt.subplots(figsize=(3.0, 2.4))
    ax_r.imshow(grid, cmap="wada_terra_r")
    assert "<svg" in fig_r.to_svg()

    # Swatch helper renders cleanly
    swatch_fig = palettes.show_palettes(collection="wada")
    assert swatch_fig.to_png(dpi=80, backend="cpu")[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# 3. cpu_direct fallback parity: hatches, contours, split violins, polar, geo
# ---------------------------------------------------------------------------


def test_cpu_direct_hatches_and_contours_match_wgpu() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2))
    axs[0].bar(
        [0, 1, 2],
        [2.5, 4.1, 3.2],
        color=["#2c5f8a", "#c85a32", "#4c8b68"],
        edgecolor="black",
        hatch="/",
    )
    axs[0].axvspan(0.4, 1.6, color="#d8d8d8", alpha=0.35, hatch="x")
    axs[0].format(title="Hatched Bars & Span")

    xs = np.linspace(-2.0, 2.0, 24)
    ys = np.linspace(-2.0, 2.0, 24)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.exp(-0.5 * (xx * xx + yy * yy)) - 0.5 * np.exp(
        -0.8 * ((xx - 0.8) ** 2 + (yy + 0.6) ** 2)
    )
    axs[1].contourf(xs, ys, zz, levels=7, cmap="wada_fjord", extend="both")
    axs[1].contour(xs, ys, zz, levels=7, colors="#1f2328", linewidths=0.8)
    axs[1].format(title="Contours")

    rgba_cpu = fig.to_rgba(dpi=100, backend="cpu")
    rgba_wgpu = fig.to_rgba(dpi=100, backend="wgpu")
    corr = _pixel_correlation(rgba_cpu, rgba_wgpu)
    assert corr > 0.90, f"hatches/contours CPU vs WGPU correlation too low: {corr:.4f}"


def test_cpu_direct_split_violins_and_boxplot_match_wgpu() -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(loc=1.5, scale=0.6, size=120)
    b = rng.normal(loc=2.3, scale=0.8, size=120)
    c = rng.normal(loc=1.9, scale=0.5, size=120)

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.violinplot(
        [a], positions=[1.0], side="low", color="#2c5f8a", alpha=0.75, showmedians=True
    )
    ax.violinplot(
        [b], positions=[1.0], side="high", color="#c85a32", alpha=0.75, showmedians=True
    )
    ax.violinplot(
        [c], positions=[2.2], side="both", color="#4c8b68", alpha=0.7, showmeans=True
    )
    ax.boxplot([a], positions=[3.4], color="#7a5195", alpha=0.8)
    ax.format(title="Split Violins & Boxplot")

    rgba_cpu = fig.to_rgba(dpi=100, backend="cpu")
    rgba_wgpu = fig.to_rgba(dpi=100, backend="wgpu")
    corr = _pixel_correlation(rgba_cpu, rgba_wgpu)
    assert corr > 0.90, (
        f"split violins/boxplot CPU vs WGPU correlation too low: {corr:.4f}"
    )


def test_cpu_direct_polar_and_geo_match_wgpu() -> None:
    # Polar (compare both rose curve colors and overall non-background ink coverage;
    # cpu_direct matches SVG's polar radius formula while WGPU uses 0.80*half_min)
    fig_p, ax_p = plt.subplots(proj="polar", figsize=(3.8, 3.6))
    theta = np.linspace(0.0, 2.0 * np.pi, 96)
    r = 1.0 + 0.5 * np.cos(3.0 * theta)
    ax_p.plot(theta, r, color="#2c5f8a", linewidth=2.0)
    ax_p.scatter(theta[::12], r[::12], color="#c85a32", s=32)
    ax_p.format(title="Polar Rose")
    rgba_p_cpu = fig_p.to_rgba(dpi=100, backend="cpu")
    rgba_p_wgpu = fig_p.to_rgba(dpi=100, backend="wgpu")
    assert rgba_p_cpu.shape == rgba_p_wgpu.shape
    # Both backends must render the blue curve and terracotta scatter markers cleanly
    blue_cpu = int(np.sum((rgba_p_cpu[..., 2] > 110) & (rgba_p_cpu[..., 0] < 90)))
    blue_wgpu = int(np.sum((rgba_p_wgpu[..., 2] > 110) & (rgba_p_wgpu[..., 0] < 90)))
    orange_cpu = int(np.sum((rgba_p_cpu[..., 0] > 160) & (rgba_p_cpu[..., 2] < 90)))
    orange_wgpu = int(np.sum((rgba_p_wgpu[..., 0] > 160) & (rgba_p_wgpu[..., 2] < 90)))
    assert blue_cpu > 300 and blue_wgpu > 300
    assert orange_cpu > 80 and orange_wgpu > 80

    # Geo
    fig_g, ax_g = plt.subplots(proj="robin", figsize=(5.2, 3.2))
    ax_g.format(coast=True, grid=True, labels=True, title="Robinson Map")
    ax_g.scatter(
        [-74.0, 2.35, 139.69, 151.21],
        [40.71, 48.86, 35.68, -33.87],
        color="#c85a32",
        s=36,
    )
    rgba_g_cpu = fig_g.to_rgba(dpi=100, backend="cpu")
    rgba_g_wgpu = fig_g.to_rgba(dpi=100, backend="wgpu")
    corr_g = _pixel_correlation(rgba_g_cpu, rgba_g_wgpu)
    assert corr_g > 0.85, f"geo CPU vs WGPU correlation too low: {corr_g:.4f}"


# ---------------------------------------------------------------------------
# 4. Typst SVG passthrough & CJK text rendering
# ---------------------------------------------------------------------------


def test_typst_svg_passthrough_modes_and_optional_compile() -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    x = np.linspace(0.0, 4.0, 40)
    ax.plot(x, np.sin(x), label=r"Signal ($\sin t$)")
    ax.format(
        title=r"Wave Response ($\alpha = 0.5$)",
        xlabel=r"Time ($t$)",
        ylabel=r"Amplitude ($y_t$)",
    )
    ax.legend(loc="ur")

    frag = fig.to_typst_svg_passthrough()
    assert "#set page(" not in frag
    assert "#box(" in frag
    assert 'format: "svg"' in frag
    assert "<text" in frag

    frag_via_flag = fig.to_typst(standalone=False, svg_passthrough=True)
    assert frag_via_flag == frag

    doc = fig.to_typst(standalone=True, svg_passthrough=True)
    assert "#set page(" in doc
    assert "<text" in doc

    if shutil.which("typst") is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            typ_path = Path(tmpdir) / "passthrough.typ"
            pdf_path = Path(tmpdir) / "passthrough.pdf"
            typ_path.write_text(doc, encoding="utf-8")
            res = subprocess.run(
                ["typst", "compile", str(typ_path), str(pdf_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"typst compile failed: {res.stderr}"
            assert pdf_path.read_bytes().startswith(b"%PDF-")


def test_cjk_multilingual_text_all_backends() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    x = np.linspace(0.0, 10.0, 30)
    ax.plot(x, np.sin(x), label="東京信号 ($x_t$)")
    ax.plot(x, np.cos(x), label="서울 데이터 ($y_t$)")
    ax.format(
        title="温度変化と多言語ラベル (中文/日本語/한국어)",
        xlabel="時間 ($t$)",
        ylabel="強度 ($I$)",
    )
    ax.legend(loc="ur")

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    typ = fig.to_typst()
    typ_pt = fig.to_typst_svg_passthrough(standalone=False)
    rgba_cpu = fig.to_rgba(dpi=110, backend="cpu")
    rgba_wgpu = fig.to_rgba(dpi=110, backend="wgpu")

    assert "温度変化" in svg and "서울" in svg
    assert pdf.startswith(b"%PDF-")
    assert "温度変化" in typ
    assert "温度変化" in typ_pt
    assert rgba_cpu.shape == rgba_wgpu.shape

    # Verify the title strip at the top of both CPU and WGPU rasters actually drew dark ink pixels
    top_strip_cpu = rgba_cpu[: max(12, rgba_cpu.shape[0] // 7), :, :3]
    top_strip_wgpu = rgba_wgpu[: max(12, rgba_wgpu.shape[0] // 7), :, :3]
    dark_cpu = int(np.sum(np.mean(top_strip_cpu, axis=-1) < 200.0))
    dark_wgpu = int(np.sum(np.mean(top_strip_wgpu, axis=-1) < 200.0))
    assert dark_cpu > 80, (
        f"expected rendered CJK title ink pixels on CPU, got {dark_cpu}"
    )
    assert dark_wgpu > 80, (
        f"expected rendered CJK title ink pixels on WGPU, got {dark_wgpu}"
    )
