"""Comprehensive Python integration test suite for Plotato."""

from __future__ import annotations

import io
import json
import re
import shutil
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plotato as mp
from plotato import Axes, AxesGrid, Figure


def _assert_valid_svg(svg: str) -> ET.Element:
    assert isinstance(svg, str)
    assert svg.startswith("<svg ")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    return root


def _assert_valid_pdf(pdf: bytes, min_bytes: int = 1024) -> None:
    assert isinstance(pdf, bytes)
    assert len(pdf) > min_bytes, f"PDF too small: {len(pdf)} bytes"
    assert pdf.startswith(b"%PDF-"), "PDF missing %PDF- header"
    assert b"%%EOF" in pdf[-64:], "PDF missing %%EOF trailer"


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    """Validate PNG signature/chunks and decode to an (H, W, 4) uint8 array."""
    assert isinstance(png_bytes, bytes)
    assert len(png_bytes) > 100
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", (
        "PNG missing standard 8-byte signature"
    )
    # Verify IHDR chunk header
    ihdr_len = struct.unpack(">I", png_bytes[8:12])[0]
    assert ihdr_len == 13
    assert png_bytes[12:16] == b"IHDR"
    width, height, bit_depth, color_type = struct.unpack(">IIBB", png_bytes[16:26])
    assert width > 0 and height > 0
    assert bit_depth == 8

    try:
        from PIL import Image

        with Image.open(io.BytesIO(png_bytes)) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            assert rgba.shape == (height, width, 4)
            return rgba
    except ImportError:
        # Pure-stdlib PNG zlib validation fallback for RGBA (color_type == 6)
        assert color_type == 6
        idat_parts = []
        pos = 8
        while pos < len(png_bytes):
            chunk_len = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
            chunk_type = png_bytes[pos + 4 : pos + 8]
            chunk_data = png_bytes[pos + 8 : pos + 8 + chunk_len]
            pos += 12 + chunk_len
            if chunk_type == b"IDAT":
                idat_parts.append(chunk_data)
            elif chunk_type == b"IEND":
                break
        raw = zlib.decompress(b"".join(idat_parts))
        stride = 1 + width * 4
        assert len(raw) == height * stride
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)[:, 1:]
        return arr.reshape(height, width, 4)


def _assert_valid_html(html: str) -> dict:
    assert isinstance(html, str)
    assert html.startswith("<!doctype html>")
    assert "<svg " in html and "</svg>" in html

    lower = html.lower()
    assert "<script src=" not in lower
    assert "<link " not in lower
    without_svg_ns = lower.replace('xmlns="http://www.w3.org/2000/svg"', "").replace(
        'xmlns:xlink="http://www.w3.org/1999/xlink"', ""
    )
    assert "http://" not in without_svg_ns
    assert "https://" not in without_svg_ns

    m = re.search(
        r'<script\s+type="application/json"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert m is not None, "Missing embedded interaction JSON payload"
    return json.loads(m.group(1))


def test_module_metadata() -> None:
    assert isinstance(mp.__version__, str) and len(mp.__version__) > 0
    cmaps = mp.available_colormaps()
    assert "Fire" in cmaps
    assert "Viridis" in cmaps
    assert "BuRd" in cmaps
    cycles = mp.available_cycles()
    assert "nature_minimal" in cycles
    assert "colorblind10" in cycles
    themes = mp.available_themes()
    assert "ultraplot" in themes
    assert "dark" in themes


def test_subplots_1x1_and_2x2_grid_broadcast() -> None:
    fig1, ax1 = mp.subplots(1, 1)
    assert isinstance(fig1, Figure)
    assert isinstance(ax1, Axes)
    ax1.plot([0.0, 1.0, 2.0], [1.0, 3.0, 2.0], label="Line")
    ax1.format(title="Single", xlabel="X", ylabel="Y", grid=True)
    _assert_valid_svg(fig1.to_svg())
    _assert_valid_pdf(fig1.to_pdf())

    fig2, axs = mp.subplots(
        2,
        2,
        sharex="auto",
        sharey="auto",
        span=True,
        abc="(a)",
        suptitle="2x2 Shared Grid",
    )
    assert isinstance(axs, AxesGrid)
    assert axs.shape == (2, 2)
    assert len(axs) == 4

    x = np.linspace(0.0, 10.0, 25)
    for idx, ax in enumerate(axs):
        ax.plot(x, np.sin(x + idx * 0.5), label=f"Series {idx}")

    axs.format(xlabel="Time (s)", ylabel="Amplitude (V)", grid=True)
    axs[0, 0].set_title("Top-Left")
    axs[1, 1].set_title("Bottom-Right")

    svg = fig2.to_svg()
    _assert_valid_svg(svg)
    assert "(a)" in svg
    assert "(d)" in svg
    assert "2x2 Shared Grid" in svg
    assert "Time (s)" in svg
    assert "Amplitude (V)" in svg

    _assert_valid_pdf(fig2.to_pdf())


def test_numpy_zero_copy_dtypes_and_non_contiguous_slices() -> None:
    fig, ax = mp.subplots(1, 1)

    # float64 contiguous
    x64 = np.linspace(0.0, 5.0, 10, dtype=np.float64)
    y64 = np.sin(x64)
    ax.plot(x64, y64, label="f64")

    # float32
    x32 = np.linspace(0.0, 5.0, 10, dtype=np.float32)
    y32 = np.cos(x32)
    ax.plot(x32, y32, label="f32")

    # int64
    xi64 = np.arange(6, dtype=np.int64)
    yi64 = (xi64 * 2).astype(np.int64)
    ax.scatter(xi64, yi64, s=20.0, label="i64")

    # Non-contiguous strided & reversed slices
    x_stride = x64[::2]
    y_stride = y64[::-2]
    assert not x_stride.flags["C_CONTIGUOUS"]
    assert not y_stride.flags["C_CONTIGUOUS"]
    ax.plot(x_stride, y_stride, label="strided")

    # 2D non-contiguous (Fortran-ordered & sliced)
    grid = np.asfortranarray(np.arange(24, dtype=np.float32).reshape(4, 6))
    sub = grid[::2, ::2]
    assert not sub.flags["C_CONTIGUOUS"]
    fig2, ax2 = mp.subplots(1, 1)
    ax2.imshow(sub, cmap="Viridis")

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_svg(fig2.to_svg())
    _assert_valid_pdf(fig2.to_pdf())


def test_all_2d_plot_types() -> None:
    rng = np.random.default_rng(42)

    # 1. plot, scatter, fill_between, errorbar
    fig_a, axs_a = mp.subplots(2, 2, sharex="none", sharey="none", abc="a.")
    x = np.linspace(0.0, 6.0, 20)
    y = np.sin(x)

    axs_a[0, 0].plot(x, y, "b--o", label="sin(x)")
    axs_a[0, 0].fill_between(x, y - 0.2, y + 0.2, alpha=0.25, label="band")
    axs_a[0, 0].legend(loc="ur")

    m_sc = axs_a[0, 1].scatter(x, np.cos(x), s=25.0, c=x, cmap="Plasma", label="cos")
    axs_a[0, 1].colorbar(m_sc, label="x")

    axs_a[1, 0].errorbar(x[::3], y[::3], yerr=0.15, xerr=0.1, capsize=3.0, label="err")
    axs_a[1, 0].format(title="ErrorBar")

    axs_a[1, 1].bar(["A", "B", "C", "D"], [3.0, 5.5, 2.2, 4.1], label="Counts")
    axs_a[1, 1].format(title="Bar")

    _assert_valid_svg(fig_a.to_svg())
    _assert_valid_pdf(fig_a.to_pdf())

    # 2. barh, hist, boxplot, violinplot
    fig_b, axs_b = mp.subplots(2, 2, sharex="none", sharey="none")
    axs_b[0, 0].barh(["X", "Y", "Z"], [2.5, 4.0, 1.8], label="Horiz")
    axs_b[0, 1].hist(rng.normal(size=120), bins=12, density=True, label="Normal")
    g1 = rng.normal(0.0, 1.0, size=40)
    g2 = rng.normal(1.5, 0.8, size=40)
    axs_b[1, 0].boxplot([g1, g2], labels=["Ctrl", "Treat"], showmeans=True)
    axs_b[1, 1].violinplot(
        [g1, g2], labels=["Ctrl", "Treat"], show_box=True, showmedians=True
    )

    _assert_valid_svg(fig_b.to_svg())
    _assert_valid_pdf(fig_b.to_pdf())

    # 3. imshow, pcolormesh, contour, contourf, quiver
    fig_c, axs_c = mp.subplots(2, 2, sharex="none", sharey="none")
    gx = np.linspace(-2.0, 2.0, 12)
    gy = np.linspace(-2.0, 2.0, 10)
    X, Y = np.meshgrid(gx, gy)
    Z = np.exp(-(X**2 + Y**2))

    m_im = axs_c[0, 0].imshow(Z, extent=[-2, 2, -2, 2], origin="lower", cmap="Fire")
    axs_c[0, 0].colorbar(m_im, label="Z")
    axs_c[0, 1].pcolormesh(gx, gy, Z, cmap="Ice")
    axs_c[1, 0].contourf(gx, gy, Z, levels=6, cmap="Viridis")
    axs_c[1, 0].contour(gx, gy, Z, levels=6, cmap="Greys")

    qx = np.linspace(0.0, 2.0, 5)
    qy = np.linspace(0.0, 2.0, 5)
    QX, QY = np.meshgrid(qx, qy)
    axs_c[1, 1].quiver(QX, QY, -QY, QX, color="#2b5b84")

    _assert_valid_svg(fig_c.to_svg())
    _assert_valid_pdf(fig_c.to_pdf())


def test_data_aware_hue_dodged_pandas_and_dict() -> None:
    rng = np.random.default_rng(7)

    # Bar with pandas DataFrame + hue
    df_bar = pd.DataFrame(
        {
            "metric": [
                "Latency",
                "Latency",
                "Throughput",
                "Throughput",
                "Memory",
                "Memory",
            ],
            "score": [1.2, 0.8, 4.5, 5.8, 2.1, 1.7],
            "engine": [
                "Baseline",
                "Plotato",
                "Baseline",
                "Plotato",
                "Baseline",
                "Plotato",
            ],
        }
    )
    fig, axs = mp.subplots(2, 3, sharex="none", sharey="none")
    axs[0, 0].bar(data=df_bar, x="metric", y="score", hue="engine")
    axs[0, 0].legend(loc="ur")
    axs[0, 0].set_title("Dodged Bar (DF)")

    # BoxPlot & ViolinPlot with pandas DataFrame + hue
    rows = []
    for cat in ("Alpha", "Beta"):
        for grp, shift in (("Control", 0.0), ("Treatment", 1.2)):
            for v in rng.normal(loc=shift, scale=0.6, size=20):
                rows.append({"category": cat, "value": float(v), "group": grp})
    df_dist = pd.DataFrame(rows)

    axs[0, 1].boxplot(data=df_dist, x="category", y="value", hue="group")
    axs[0, 1].legend(loc="ul")
    axs[0, 1].set_title("Dodged BoxPlot (DF)")

    axs[0, 2].violinplot(data=df_dist, x="category", y="value", hue="group")
    axs[0, 2].set_title("Dodged ViolinPlot (DF)")

    # Hist, Plot, Scatter with dict + hue
    dict_data = {
        "x": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        "y": [1.0, 2.0, 3.0, 1.5, 1.2, 2.8],
        "hue": ["A", "A", "A", "B", "B", "B"],
    }
    axs[1, 0].hist(data=df_dist, x="value", hue="group", bins=10)
    axs[1, 1].plot(data=dict_data, x="x", y="y", hue="hue", marker="o")
    axs[1, 2].scatter(data=dict_data, x="x", y="y", hue="hue", s=30.0)

    # Verify dodging actually created 2 separate bar series and 2 separate boxplot series
    spec = json.loads(fig.to_json())
    bar_series = spec["axes"][0]["series"]
    assert len(bar_series) == 2
    assert bar_series[0]["Bar"]["positions"] != bar_series[1]["Bar"]["positions"]

    box_series = spec["axes"][1]["series"]
    assert len(box_series) == 2
    assert (
        box_series[0]["BoxPlot"]["positions"] != box_series[1]["BoxPlot"]["positions"]
    )

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())


def test_3d_plot_types_and_camera() -> None:
    fig, axs = mp.subplots(2, 2, projection="3d", suptitle="3D Suite")

    # 1. plot_surface
    xs = np.linspace(-1.5, 1.5, 10)
    ys = np.linspace(-1.5, 1.5, 10)
    X, Y = np.meshgrid(xs, ys)
    Z = np.cos(X * X + Y * Y)
    m = axs[0, 0].plot_surface(X, Y, Z, cmap="Viridis", wireframe=True)
    axs[0, 0].view_init(elev=30.0, azim=-45.0)
    axs[0, 0].format(title="Surface", xlabel="X", ylabel="Y", zlabel="Z")

    # 2. scatter3d
    t = np.linspace(0.0, 4.0 * np.pi, 30)
    axs[0, 1].scatter3d(
        np.cos(t), np.sin(t), t, s=24.0, c=t, cmap="Plasma", label="HelixPts"
    )
    axs[0, 1].set_title("Scatter3D")

    # 3. plot3d
    axs[1, 0].plot3d(
        np.cos(t), np.sin(t), t, color="#c85a32", linewidth=1.6, label="Helix"
    )
    axs[1, 0].set_title("Plot3D")

    # 4. mesh3d
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.5, 1.0],
        ],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    axs[1, 1].mesh3d(verts, tris, color="#2a7b76", alpha=0.85, label="Tetra")
    axs[1, 1].set_title("Mesh3D")

    fig.colorbar(m, loc="r", label="Height")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "3D Suite" in svg
    _assert_valid_pdf(fig.to_pdf())


def test_outer_spanning_colorbar_and_legend() -> None:
    fig, axs = mp.subplots(2, 2, sharex="auto", sharey="auto", span=True)
    x = np.linspace(0.0, 3.0, 12)
    z = np.outer(np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 6))

    axs[0, 0].plot(x, x**2, label="Quadratic")
    axs[0, 1].plot(x, np.sqrt(x), label="Sqrt")
    m1 = axs[1, 0].imshow(z, cmap="Fire", vmin=0.0, vmax=1.0)
    axs[1, 1].imshow(1.0 - z, cmap="Fire", vmin=0.0, vmax=1.0)

    fig.colorbar(m1, loc="r", row=2, label="Normalized Value")
    fig.legend(loc="b", title="Models", ncols=2)

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Normalized Value" in svg
    assert "Quadratic" in svg
    assert "Sqrt" in svg
    _assert_valid_pdf(fig.to_pdf())


def test_matplotlib_setters_and_ultraplot_format() -> None:
    fig, ax = mp.subplots(1, 1)
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    y = np.array([2.0, 20.0, 200.0, 2000.0])
    m = ax.scatter(x, y, c=np.log10(x), cmap="Viridis", label="Power Law")

    # Matplotlib-style setters
    ax.set_title("Matplotlib Setters")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Response")
    ax.set_xlim(0.5, 2000.0)
    ax.set_ylim(1.0, 4000.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True)
    ax.legend(loc="ul")
    ax.colorbar(m, label="log10(f)")

    spec = json.loads(fig.to_json())
    cfg = spec["axes"][0]["config"]
    assert cfg["title"] == "Matplotlib Setters"
    assert cfg["xlabel"] == "Frequency (Hz)"
    assert cfg["ylabel"] == "Response"
    assert cfg["xlim"] == [0.5, 2000.0]
    assert cfg["ylim"] == [1.0, 4000.0]
    assert cfg["xscale"] == {"Log": {"base": 10.0}}
    assert cfg["yscale"] == {"Log": {"base": 10.0}}
    assert cfg["grid_x"] is True
    assert cfg["grid_y"] is True

    # UltraPlot-style format() override
    ax.format(
        title="UltraPlot Format", xrotation=30.0, spines={"top": True, "right": True}
    )
    spec2 = json.loads(fig.to_json())
    assert spec2["axes"][0]["config"]["title"] == "UltraPlot Format"
    assert spec2["axes"][0]["config"]["tick_rotation_x"] == pytest.approx(30.0)

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())


def test_json_roundtrip_and_file_save(tmp_path: Path) -> None:
    fig, axs = mp.subplots(1, 2, suptitle="Roundtrip Test", abc="(a)")
    axs[0].plot([0.0, 1.0, 2.0], [1.0, 2.5, 1.5], label="A")
    axs[1].bar(["P", "Q"], [3.0, 4.0], label="B")
    fig.legend(loc="b")

    json_str = fig.to_json()
    restored = Figure.from_json(json_str)
    assert json.loads(restored.to_json()) == json.loads(json_str)

    svg_original = fig.to_svg()
    svg_restored = restored.to_svg()
    assert svg_original == svg_restored
    _assert_valid_svg(svg_restored)

    svg_path = fig.save(tmp_path / "plot.svg")
    pdf_path = fig.save(tmp_path / "plot.pdf")
    png_path = fig.save(tmp_path / "plot.png", dpi=100.0)
    html_path = fig.save(tmp_path / "plot.html")
    json_path = fig.save(tmp_path / "plot.json")

    assert svg_path.exists()
    _assert_valid_svg(svg_path.read_text(encoding="utf-8"))
    assert pdf_path.exists()
    _assert_valid_pdf(pdf_path.read_bytes())
    assert png_path.exists()
    rgba = _decode_png_rgba(png_path.read_bytes())
    assert float(np.std(rgba[:, :, :3])) > 5.0
    assert html_path.exists()
    _assert_valid_html(html_path.read_text(encoding="utf-8"))
    assert json_path.exists()
    assert json.loads(json_path.read_text(encoding="utf-8")) == json.loads(json_str)


def test_gpu_png_2d_multi_subplot_and_3d_intersecting_surface() -> None:
    # 1. 2D multi-subplot GPU render via wgpu
    fig2d, axs2d = mp.subplots(1, 2, suptitle="GPU 2D Suite", abc="(a)")
    x = np.linspace(0.0, 2.0 * np.pi, 60)
    axs2d[0].plot(x, np.sin(x), label="sin(x)")
    axs2d[0].fill_between(x, np.sin(x) - 0.25, np.sin(x) + 0.25, alpha=0.25)
    axs2d[0].legend(loc="ur")
    axs2d[0].format(title="Wave", xlabel="x", ylabel="y", grid=True)

    grid = np.outer(np.linspace(0.0, 1.0, 16), np.linspace(0.0, 1.0, 16))
    m_im = axs2d[1].imshow(grid, cmap="Fire")
    axs2d[1].colorbar(m_im, label="Intensity")
    axs2d[1].set_title("Heatmap")

    png2d = fig2d.to_png(dpi=120.0)
    rgba2d = _decode_png_rgba(png2d)
    assert rgba2d.shape[0] > 100 and rgba2d.shape[1] > 200
    assert float(np.std(rgba2d[:, :, :3])) > 12.0, "2D GPU PNG appears blank/flat"
    non_white_2d = int(np.sum(np.any(rgba2d[:, :, :3] < 245, axis=2)))
    assert non_white_2d > 2000

    # 2. 3D multi-subplot (intersecting meshes + surface) GPU render with hardware Z-buffer
    fig3d, axs3d = mp.subplots(1, 2, projection="3d", suptitle="GPU 3D Z-Buffer")
    # Subplot 0: intersecting red & blue planes
    red_verts = np.array(
        [[-0.9, -0.9, 0.0], [0.9, -0.9, 0.0], [0.9, 0.9, 0.0], [-0.9, 0.9, 0.0]],
        dtype=np.float64,
    )
    blue_verts = np.array(
        [[-0.9, -0.9, -0.9], [0.9, -0.9, 0.9], [0.9, 0.9, 0.9], [-0.9, 0.9, -0.9]],
        dtype=np.float64,
    )
    quad_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    axs3d[0].mesh3d(red_verts, quad_tris, color="#dc2828", alpha=1.0)
    axs3d[0].mesh3d(blue_verts, quad_tris, color="#235fdc", alpha=1.0)
    axs3d[0].view_init(elev=24.0, azim=-50.0)
    axs3d[0].format(
        title="Intersecting Planes", xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1)
    )

    # Subplot 1: 3D surface
    xs = np.linspace(-2.0, 2.0, 20)
    ys = np.linspace(-2.0, 2.0, 20)
    X, Y = np.meshgrid(xs, ys)
    Z = np.cos(X * X + Y * Y) * np.exp(-0.2 * (X * X + Y * Y))
    axs3d[1].plot_surface(X, Y, Z, cmap="Viridis", wireframe=True)
    axs3d[1].view_init(elev=32.0, azim=-40.0)
    axs3d[1].set_title("Wave Surface")

    png3d = fig3d.to_png(dpi=120.0)
    rgba3d = _decode_png_rgba(png3d)
    assert float(np.std(rgba3d[:, :, :3])) > 12.0, "3D GPU PNG appears blank/flat"
    r = rgba3d[:, :, 0].astype(np.int16)
    g = rgba3d[:, :, 1].astype(np.int16)
    b = rgba3d[:, :, 2].astype(np.int16)
    red_px = int(np.sum((r > b + 40) & (r > g + 40)))
    blue_px = int(np.sum((b > r + 40) & (b > g + 40)))
    assert red_px > 100 and blue_px > 100, (
        f"Expected intersecting red & blue pixels in 3D GPU PNG, got red={red_px}, blue={blue_px}"
    )


def test_interactive_html_2d_3d_and_xss_safety() -> None:
    fig, axs = mp.subplots(
        1,
        2,
        projection=["2d", "3d"],
        suptitle="Interactive </script><script>alert(1)</script> Figure",
    )
    axs[0].plot([0.0, 1.0, 2.0, 3.0], [1.0, 2.5, 1.8, 3.4], label="Trace </script> A")
    axs[0].bar(["Cat </script>", "Dog <img src=x>"], [2.0, 3.0], label="Groups")
    axs[0].legend(loc="ul")
    axs[0].set_title("2D Panel")

    xs = np.linspace(-1.0, 1.0, 6)
    ys = np.linspace(-1.0, 1.0, 6)
    X, Y = np.meshgrid(xs, ys)
    Z = np.sin(X) * np.cos(Y)
    axs[1].plot_surface(X, Y, Z, cmap="Plasma", wireframe=True)
    axs[1].view_init(elev=35.0, azim=-60.0)
    axs[1].set_title("3D Orbit Panel")

    html = fig.to_html()
    assert html.startswith("<!doctype html>")
    repr_html = fig._repr_html_()
    assert repr_html.lstrip().startswith('<div class="plotato-embed"')
    assert "<!doctype" not in repr_html.lower()
    payload = _assert_valid_html(html)

    # XSS check: only the 2 structural </script> closing tags may exist
    assert html.lower().count("</script>") == 2
    assert "<script>alert(1)</script>" not in html
    assert "\\u003c/script\\u003e" in html

    # Verify interaction metadata for both 2D and 3D subplots
    axes_meta = payload["axes"]
    assert len(axes_meta) == 2
    assert axes_meta[0]["is_3d"] is False
    assert len(axes_meta[0]["series_2d"]) == 2
    assert axes_meta[1]["is_3d"] is True
    assert axes_meta[1]["camera"]["elev_deg"] == pytest.approx(35.0)
    assert axes_meta[1]["camera"]["azim_deg"] == pytest.approx(-60.0)
    assert len(axes_meta[1]["series_3d"]) == 1
    assert axes_meta[1]["series_3d"][0]["kind"] == "surface"
    assert "data-mp-3d-canvas" in html
    assert "data-mp-legend-item=" in html


# ---------------------------------------------------------------------------
# v0.2.0 End-to-End Integration Suite
# ---------------------------------------------------------------------------


def test_v02_swappable_backends_and_to_rgba() -> None:
    backends = mp.available_backends()
    assert "wgpu-fast" in backends
    assert "wgpu-quality" in backends
    assert "cpu" in backends
    assert "svg" in backends
    assert "pdf" in backends
    assert "html" in backends

    fig, ax = mp.subplots(1, 1, suptitle="Swappable GPU Backends")
    x = np.linspace(0.0, 20.0, 5000)
    ax.plot(x, np.sin(x) + 0.1 * np.sin(37.0 * x), label="HighFreq")
    ax.scatter(
        x[::25], np.cos(x[::25]), s=24.0, c=x[::25], cmap="Viridis", label="Samples"
    )
    ax.format(xlabel="t", ylabel="y", grid=True)
    ax.legend(loc="ur")

    prev = mp.get_backend()
    try:
        assert mp.set_backend("wgpu-fast") == "wgpu-fast"
        assert mp.get_backend() == "wgpu-fast"
        rgba_fast = fig.to_rgba(dpi=100.0, fast=True)
        assert isinstance(rgba_fast, np.ndarray)
        assert rgba_fast.dtype == np.uint8
        assert rgba_fast.ndim == 3 and rgba_fast.shape[2] == 4
        assert rgba_fast.shape[0] > 100 and rgba_fast.shape[1] > 100
        non_white_fast = int(np.sum(np.any(rgba_fast[:, :, :3] < 245, axis=2)))
        assert non_white_fast > 1000, f"fast RGBA appears blank ({non_white_fast} px)"

        png_fast = fig.to_png(dpi=100.0)
        decoded_fast = _decode_png_rgba(png_fast)
        assert decoded_fast.shape == rgba_fast.shape

        assert mp.set_backend("wgpu-quality") == "wgpu-quality"
        assert mp.get_backend() == "wgpu-quality"
        rgba_qual = fig.to_rgba(dpi=100.0, fast=False)
        assert isinstance(rgba_qual, np.ndarray)
        assert rgba_qual.dtype == np.uint8
        assert rgba_qual.shape == rgba_fast.shape
        non_white_qual = int(np.sum(np.any(rgba_qual[:, :, :3] < 245, axis=2)))
        assert non_white_qual > 1000

        png_qual = fig.to_png(dpi=100.0)
        decoded_qual = _decode_png_rgba(png_qual)
        assert decoded_qual.shape == rgba_qual.shape

        for alias in ("cpu", "cpu-raster", "tiny-skia", "skia"):
            assert mp.set_backend(alias) == "cpu"
            assert mp.get_backend() == "cpu"
        rgba_cpu = fig.to_rgba(dpi=100.0, backend="cpu")
        assert isinstance(rgba_cpu, np.ndarray)
        assert rgba_cpu.dtype == np.uint8
        assert rgba_cpu.shape == rgba_qual.shape
        non_white_cpu = int(np.sum(np.any(rgba_cpu[:, :, :3] < 245, axis=2)))
        assert non_white_cpu > 1000, f"cpu RGBA appears blank ({non_white_cpu} px)"

        png_cpu = fig.to_png(dpi=100.0, backend="cpu")
        assert png_cpu[:8] == b"\x89PNG\r\n\x1a\n"
        decoded_cpu = _decode_png_rgba(png_cpu)
        assert decoded_cpu.shape == rgba_cpu.shape
    finally:
        mp.set_backend(prev)


def test_v02_polar_projection() -> None:
    fig, ax = mp.subplots(1, 1, projection="polar", suptitle="Polar Suite")
    theta = np.linspace(0.0, 2.0 * np.pi, 120)
    r_line = 1.0 + 0.5 * np.cos(3.0 * theta)
    ax.plot(theta, r_line, label="Rose")

    bar_theta = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    bar_r = np.array([0.4, 0.7, 0.9, 0.5, 0.8, 0.6, 1.1, 0.45])
    ax.bar(bar_theta, bar_r, width=0.45, alpha=0.55, label="Sectors")

    sc_theta = np.linspace(0.2, 5.8, 12)
    sc_r = 0.6 + 0.4 * np.sin(sc_theta)
    ax.scatter(sc_theta, sc_r, s=30.0, c=sc_r, cmap="Plasma", label="Points")
    ax.set_title("Polar Line + Bar + Scatter")
    ax.legend(loc="ur")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "0°" in svg and "90°" in svg
    _assert_valid_pdf(fig.to_pdf())

    rgba = fig.to_rgba(dpi=100.0, fast=True)
    assert rgba.dtype == np.uint8 and rgba.shape[2] == 4
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 1500

    payload = _assert_valid_html(fig.to_html())
    assert payload["axes"][0]["projection"] == "polar"


def test_v02_geo_robinson_orthographic_and_3d_globe() -> None:
    projs = mp.available_geo_projections()
    for expected in ("robinson", "orthographic", "globe"):
        assert expected in projs

    fig, axs = mp.subplots(
        1,
        3,
        projection=["robinson", "orthographic", "globe"],
        suptitle="Geo & 3D Globe Suite",
    )

    lons = np.array([-74.0, -0.1, 139.7, 151.2, -46.6])
    lats = np.array([40.7, 51.5, 35.7, -33.9, -23.5])
    temps = np.array([12.0, 11.0, 16.0, 21.0, 24.0])
    track_lon = np.linspace(-74.0, 139.7, 30)
    track_lat = np.linspace(40.7, 35.7, 30)

    # 1. Robinson
    axs[0].plot(track_lon, track_lat, color="#c85a32", linewidth=1.5, label="Flight")
    axs[0].scatter(lons, lats, s=36.0, c=temps, cmap="Fire", label="Cities")
    axs[0].set_title("Robinson")

    # 2. Orthographic
    axs[1].plot(track_lon, track_lat, color="#2b5b84", linewidth=1.4)
    axs[1].scatter(lons, lats, s=36.0, c=temps, cmap="Viridis")
    axs[1].set_title("Orthographic")

    # 3. 3D Globe
    axs[2].plot(track_lon, track_lat, color="#c85a32", linewidth=1.6, label="Arc")
    axs[2].scatter(lons, lats, s=40.0, c=temps, cmap="Plasma", label="Stations")
    axs[2].view_init(elev=22.0, azim=-40.0)
    axs[2].set_title("3D Globe")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Robinson" in svg and "Orthographic" in svg and "3D Globe" in svg

    _assert_valid_pdf(fig.to_pdf(), min_bytes=2000)

    png_bytes = fig.to_png(dpi=100.0, backend="wgpu-fast")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 10.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 4000

    html = fig.to_html()
    payload = _assert_valid_html(html)
    assert payload["axes"][0]["projection"] == "geo"
    assert payload["axes"][1]["projection"] == "geo"
    assert payload["axes"][2]["projection"] == "globe3d"
    assert payload["axes"][2]["is_3d"] is True
    assert payload["axes"][2]["is_globe"] is True
    assert "data-mp-3d-canvas" in html


def test_v02_twinx_twiny_and_marginal_panels() -> None:
    rng = np.random.default_rng(123)
    fig, ax = mp.subplots(1, 1, suptitle="Twins & Marginal Panels")

    x = np.linspace(0.0, 10.0, 60)
    y1 = np.sin(x) * 2.0 + 3.0
    y2 = np.exp(0.25 * x) * 10.0

    ax.plot(x, y1, color="#2b5b84", label="Left Y")
    ax.format(xlabel="Bottom X", ylabel="Left Signal", grid=True)

    ax_rx = ax.twinx()
    ax_rx.plot(x, y2, color="#c85a32", linestyle="--", label="Right Y")
    ax_rx.set_ylabel("Right Exponential")
    ax_rx.text(5.0, 40.0, "TwinNote")

    ax_ty = ax.twiny()
    ax_ty.plot(
        x * 10.0 + 100.0, y1 * 0.9, color="#2a7b76", linestyle=":", label="Top X"
    )
    ax_ty.set_xlabel("Top Frequency (Hz)")

    # Host legend auto-includes twin series, AND twin/panel legends validate cleanly!
    ax.legend(loc="ul")
    ax_rx.legend(loc="lr")

    # UltraPlot marginal panels on right & top
    px = ax.panel("r", width=0.55)
    px.hist(
        rng.normal(3.0, 1.0, size=120),
        bins=10,
        horizontal=True,
        color="#7e5a82",
        label="Y Hist",
    )
    px.set_xlabel("Count")

    pt = ax.panel("t", width=0.50)
    pt.hist(rng.uniform(0.0, 10.0, size=120), bins=12, color="#d4a03c", label="X Hist")
    pt.set_ylabel("N")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Right Exponential" in svg
    assert "Top Frequency (Hz)" in svg
    assert "TwinNote" in svg
    assert "Left Y" in svg and "Right Y" in svg

    _assert_valid_pdf(fig.to_pdf(), min_bytes=1500)
    rgba = fig.to_rgba(dpi=100.0, fast=True)
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 2500

    payload = _assert_valid_html(fig.to_html())
    ax_meta = payload["axes"][0]
    assert ax_meta["twin_x"] is not None
    assert ax_meta["twin_y"] is not None
    assert len(ax_meta["panels"]) == 2


def test_v02_hexbin_stem_pie_streamplot_and_stackplot() -> None:
    rng = np.random.default_rng(99)
    fig, axs = mp.subplots(
        2, 3, sharex="none", sharey="none", suptitle="v0.2.0 Plot Types"
    )

    # 1. hexbin
    hx = rng.normal(0.0, 1.0, size=600)
    hy = 0.6 * hx + rng.normal(0.0, 0.7, size=600)
    m_hb = axs[0, 0].hexbin(hx, hy, gridsize=12, cmap="Fire")
    axs[0, 0].colorbar(m_hb, label="Density")
    axs[0, 0].set_title("HexBin")

    # 2. stem
    sx = np.linspace(0.0, 2.0 * np.pi, 14)
    axs[0, 1].stem(
        sx,
        np.sin(sx),
        bottom=0.0,
        line_color="#2b5b84",
        marker_color="#c85a32",
        label="Impulse",
    )
    axs[0, 1].set_title("Stem")

    # 3. pie
    axs[0, 2].pie(
        [35.0, 25.0, 22.0, 18.0],
        labels=["Rust", "GPU", "SVG", "PDF"],
        explode=[0.08, 0.0, 0.0, 0.0],
        autopct=True,
        startangle=90.0,
    )
    axs[0, 2].set_title("Pie")

    # 4. streamplot
    gx = np.linspace(-2.0, 2.0, 12)
    gy = np.linspace(-2.0, 2.0, 12)
    X, Y = np.meshgrid(gx, gy)
    U = -Y - 0.2 * X
    V = X - 0.2 * Y
    m_sp = axs[1, 0].streamplot(
        gx, gy, U, V, density=0.8, cmap="Viridis", linewidth=1.2
    )
    axs[1, 0].colorbar(m_sp, label="Speed")
    axs[1, 0].set_title("StreamPlot")

    # 5. stackplot
    tx = np.linspace(0.0, 5.0, 20)
    y_a = 1.0 + 0.4 * np.sin(tx)
    y_b = 0.8 + 0.3 * np.cos(tx)
    y_c = 0.6 + 0.2 * np.sin(2.0 * tx)
    axs[1, 1].stackplot(
        tx, y_a, y_b, y_c, labels=["Layer A", "Layer B", "Layer C"], alpha=0.8
    )
    axs[1, 1].legend(loc="ul")
    axs[1, 1].set_title("StackPlot")

    # 6. stackplot with sym baseline
    axs[1, 2].stackplot(tx, y_a, y_b, baseline="sym", alpha=0.75)
    axs[1, 2].set_title("StackPlot Sym")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Rust" in svg and "35.0%" in svg
    assert "Layer A" in svg

    _assert_valid_pdf(fig.to_pdf(), min_bytes=2000)
    rgba = fig.to_rgba(dpi=100.0, fast=True)
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 5000
    _assert_valid_html(fig.to_html())


def test_v02_patches_reference_lines_and_arrow_annotations() -> None:
    fig, ax = mp.subplots(1, 1, suptitle="Patches & Annotations")
    x = np.linspace(0.0, 10.0, 50)
    y = np.sin(x) * 2.0 + 3.0
    ax.plot(x, y, label="Signal")

    ax.axhline(3.0, color="#7a8288", linestyle="--", label="Mean")
    ax.axvline(np.pi / 2.0, color="#c85a32", linestyle=":", label="Peak X")
    ax.axhspan(2.0, 4.0, color="#2a7b76", alpha=0.15, label="Target Band")
    ax.axvspan(6.0, 8.0, color="#d4a03c", alpha=0.18, label="Window")

    ax.add_rect(
        (1.0, 0.5), 1.5, 1.0, facecolor="#2b5b84", edgecolor="#22252A", alpha=0.5
    )
    ax.add_circle((4.5, 1.5), 0.6, facecolor="#c85a32", edgecolor="#22252A", alpha=0.6)
    ax.add_polygon(
        [[7.0, 0.5], [8.5, 0.8], [8.2, 2.0], [7.2, 1.6]],
        facecolor="#7e5a82",
        edgecolor="#22252A",
        alpha=0.55,
    )
    ax.annotate(
        "Local Max",
        xy=(np.pi / 2.0, 5.0),
        xytext=(3.2, 5.4),
        arrowprops={
            "color": "#22252A",
            "linewidth": 1.2,
            "head_length": 5.0,
            "head_width": 3.5,
        },
    )
    ax.legend(loc="lr")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Local Max" in svg
    assert "Mean" in svg and "Target Band" in svg

    _assert_valid_pdf(fig.to_pdf(), min_bytes=1500)
    rgba = fig.to_rgba(dpi=100.0, fast=True)
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 2000
    _assert_valid_html(fig.to_html())


def test_v02_color_norms_and_mathtext() -> None:
    fig, axs = mp.subplots(
        1,
        3,
        sharex="none",
        sharey="none",
        suptitle=r"Norms & MathText: $\alpha^2 + \beta_0 \le \infty$",
    )

    gx = np.linspace(-2.0, 2.0, 16)
    gy = np.linspace(-2.0, 2.0, 16)
    X, Y = np.meshgrid(gx, gy)

    # 1. LogNorm
    Z_log = 10.0 ** (1.0 + 2.0 * np.exp(-0.5 * (X**2 + Y**2)))
    m1 = axs[0].imshow(Z_log, cmap="Fire", norm=mp.LogNorm(vmin=10.0, vmax=1000.0))
    axs[0].colorbar(m1, label=r"$\Phi$ (W m$^{-2}$)")
    axs[0].format(
        title=r"LogNorm ($\log_{10}$)", xlabel=r"$x_0$ ($\mu$m)", ylabel=r"$\gamma$"
    )

    # 2. TwoSlopeNorm
    Z_div = 3.0 * np.exp(-((X - 0.6) ** 2 + Y**2)) - 1.0 * np.exp(
        -((X + 0.8) ** 2 + Y**2)
    )
    m2 = axs[1].pcolormesh(
        gx,
        gy,
        Z_div,
        cmap="BuRd",
        norm=mp.TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=3.0),
    )
    axs[1].colorbar(m2, label=r"$\Delta T$ ($\pm 1\degree$C)")
    axs[1].set_title(r"TwoSlope ($v_c = 0$)")

    # 3. BoundaryNorm
    Z_bnd = X + Y
    m3 = axs[2].contourf(
        gx,
        gy,
        Z_bnd,
        levels=[-3.0, -1.5, 0.0, 1.5, 3.0],
        cmap="Viridis",
        norm=mp.BoundaryNorm([-3.0, -1.5, 0.0, 1.5, 3.0]),
    )
    axs[2].colorbar(m3, label=r"Bins ($\sigma_i$)")
    axs[2].set_title(r"Boundary ($\sigma \approx 1$)")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    # Verify TeX mathtext was cleanly formatted to Unicode symbols with math variable italics
    assert '<tspan font-style="italic">α</tspan>²' in svg
    assert '<tspan font-style="italic">β</tspan>₀' in svg
    assert "≤" in svg
    assert "∞" in svg
    assert 'Δ<tspan font-style="italic">T</tspan>' in svg
    assert "±" in svg
    assert "°C" in svg
    assert (
        '<tspan font-style="italic">σ</tspan><tspan font-size="' in svg
        and ">i</tspan>" in svg
    )
    assert '<tspan font-style="italic">μ</tspan>m' in svg
    assert "\\alpha" not in svg
    assert "\\Delta" not in svg

    _assert_valid_pdf(fig.to_pdf(), min_bytes=2000)

    rgba_fast = fig.to_rgba(dpi=110.0, fast=True)
    rgba_qual = fig.to_rgba(dpi=110.0, fast=False)
    assert rgba_fast.shape == rgba_qual.shape
    assert int(np.sum(np.any(rgba_fast[:, :, :3] < 245, axis=2))) > 5000
    assert int(np.sum(np.any(rgba_qual[:, :, :3] < 245, axis=2))) > 5000
    _assert_valid_html(fig.to_html())


def test_v02_typst_latex_math_backend(tmp_path: Path) -> None:
    assert "typst" in mp.available_backends()

    fig, ax = mp.subplots(
        1,
        1,
        suptitle=r"Heat Equation: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$",
    )
    x = np.linspace(0.0, 3.0, 50)
    ax.plot(
        x,
        np.exp(-(x**2)),
        label=r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$",
    )
    ax.format(
        title=r"Gaussian Decay ($\alpha = 1.0$)",
        xlabel=r"$x$ (m)",
        ylabel=r"$u(x, t)$",
        grid=True,
    )
    ax.legend(loc="ur")

    typst_src = fig.to_typst()
    assert isinstance(typst_src, str)
    assert "#set page(" in typst_src
    assert "#mp_label(" in typst_src
    assert fig.render(backend="typst") == typst_src

    typ_path = fig.save(tmp_path / "latex_math.typ")
    assert typ_path.exists()
    assert typ_path.read_text(encoding="utf-8") == typst_src

    if shutil.which("typst") is None:
        return

    pdf_bytes = fig.to_pdf(backend="typst")
    _assert_valid_pdf(pdf_bytes, min_bytes=2000)

    svg_str = fig.to_svg(backend="typst")
    assert "<svg" in svg_str
    _assert_valid_svg(svg_str)

    png_bytes = fig.to_png(dpi=120.0, backend="typst")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 8.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 1500

    pdf_path = fig.save(tmp_path / "latex_math.pdf", backend="typst")
    _assert_valid_pdf(pdf_path.read_bytes(), min_bytes=2000)
    svg_path = fig.save(tmp_path / "latex_math.svg", backend="typst")
    assert "<svg" in svg_path.read_text(encoding="utf-8")
    png_path = fig.save(tmp_path / "latex_math.png", dpi=100.0, backend="typst")
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    prev = mp.get_backend()
    try:
        assert mp.set_backend("typst") == "typst"
        assert mp.get_backend() == "typst"
        assert fig.to_pdf().startswith(b"%PDF-")
        assert "<svg" in fig.to_svg()
        assert fig.to_png(dpi=100.0)[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        mp.set_backend(prev)


# ---------------------------------------------------------------------------
# v0.3.0 End-to-End Integration Suite
# ---------------------------------------------------------------------------


def test_v03_inset_axes_and_zoom_indicators() -> None:
    fig, ax = mp.subplots(1, 1, suptitle="v0.3.0 Inset Axes & Zoom Indicators")
    x = np.linspace(0.0, 10.0, 300)
    y = np.sin(x) + 0.15 * np.sin(18.0 * x) * np.exp(-0.5 * ((x - 4.2) / 0.6) ** 2)
    ax.plot(x, y, color="#2b5b84", linewidth=1.4, label="Full Signal")
    ax.format(title="Main Axes", xlabel="Time (s)", ylabel="Amplitude", grid=True)

    inset = ax.inset_axes(
        [0.54, 0.52, 0.41, 0.41],
        indicate_zoom=True,
        indicator_color="#c85a32",
    )
    inset.plot(x, y, color="#c85a32", linewidth=1.2)
    inset.format(xlim=(3.4, 5.0), ylim=(-1.3, 0.2), title="Zoom", grid=True)

    layout = json.loads(fig.layout_json())
    assert len(layout["axes"][0]["insets"]) == 1
    inset_layout = layout["axes"][0]["insets"][0]
    assert inset_layout["indicator_rect"] is not None
    assert len(inset_layout["connectors"]) >= 2
    assert inset_layout["axes"]["plot_box"]["width"] > 20.0

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "Zoom" in svg and "Main Axes" in svg

    _assert_valid_pdf(fig.to_pdf(), min_bytes=1500)

    png_bytes = fig.to_png(dpi=110.0, backend="wgpu-quality")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 10.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 2000

    typst_src = fig.to_typst()
    assert "#set page(" in typst_src
    assert "Zoom" in typst_src

    payload = _assert_valid_html(fig.to_html())
    assert len(payload["axes"]) == 1


def test_v03_hatching_patterns_series_and_patches() -> None:
    patterns = ["/", "\\", "x", "+", "-", "|", "."]
    fig, axs = mp.subplots(
        1, 2, sharex="none", sharey="none", suptitle="All 7 Hatching Patterns"
    )

    # Series hatching: Bar + FillBetween + Hist
    for idx, pat in enumerate(patterns):
        axs[0].bar(
            [float(idx)],
            [1.5 + 0.35 * idx],
            width=0.72,
            hatch=pat,
            edgecolor="#22252A",
            label=f"pat:{pat}",
        )
    axs[0].format(title="Hatched Bars", xlabel="Pattern Index", ylabel="Height")
    axs[0].legend(loc="ul", ncols=2)

    # Patch + FillBetween hatching
    x = np.linspace(0.0, 6.0, 30)
    axs[1].fill_between(
        x, 0.2, 0.8 + 0.25 * np.sin(x), alpha=0.5, hatch="/", label="Band /"
    )
    axs[1].add_rect(
        (0.5, 1.5),
        1.4,
        0.9,
        facecolor="#2b5b84",
        edgecolor="#22252A",
        alpha=0.65,
        hatch="\\",
    )
    axs[1].add_rect(
        (2.3, 1.5),
        1.4,
        0.9,
        facecolor="#c85a32",
        edgecolor="#22252A",
        alpha=0.65,
        hatch="x",
    )
    axs[1].add_circle(
        (4.8, 2.0),
        0.55,
        facecolor="#2a7b76",
        edgecolor="#22252A",
        alpha=0.65,
        hatch="+",
    )
    axs[1].add_polygon(
        [[0.6, 2.8], [2.2, 2.7], [1.9, 3.7], [0.8, 3.6]],
        facecolor="#7e5a82",
        edgecolor="#22252A",
        alpha=0.65,
        hatch="-",
    )
    axs[1].add_polygon(
        [[2.6, 2.8], [4.0, 2.7], [3.8, 3.7], [2.7, 3.6]],
        facecolor="#d4a03c",
        edgecolor="#22252A",
        alpha=0.65,
        hatch="|",
    )
    axs[1].add_circle(
        (5.0, 3.2), 0.5, facecolor="#4c72b0", edgecolor="#22252A", alpha=0.65, hatch="."
    )
    axs[1].format(title="Hatched Patches", xlim=(0.0, 6.0), ylim=(0.0, 4.1))

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "<pattern " in svg, "Expected SVG <pattern> definitions for hatches"

    _assert_valid_pdf(fig.to_pdf(), min_bytes=2000)

    png_bytes = fig.to_png(dpi=110.0, backend="wgpu-quality")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 12.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 3500


def test_v03_barbs_tripcolor_and_tricontour() -> None:
    rng = np.random.default_rng(2026)
    fig, axs = mp.subplots(
        1,
        3,
        sharex="none",
        sharey="none",
        suptitle="v0.3.0 Barbs, TriColor & TriContour",
    )

    # 1. Wind Barbs (covering calm, half-barb, full-barb, and 50-knot pennant speeds)
    bx = np.linspace(0.0, 4.0, 5)
    by = np.linspace(0.0, 4.0, 5)
    BX, BY = np.meshgrid(bx, by)
    U = 5.0 + 12.0 * BX
    V = -8.0 + 10.0 * BY
    axs[0].barbs(
        BX, BY, U, V, color="#22252A", length=14.0, linewidth=0.9, label="Wind"
    )
    axs[0].format(title="Wind Barbs", xlabel="Lon", ylabel="Lat", grid=True)

    # 2. Delaunay auto-triangulated tripcolor
    ux = rng.uniform(-2.0, 2.0, size=60)
    uy = rng.uniform(-2.0, 2.0, size=60)
    uz = np.exp(-0.5 * (ux**2 + uy**2)) * np.cos(ux - uy)
    m_tc = axs[1].tripcolor(
        ux, uy, uz, cmap="Viridis", edgecolor="#ffffff", edgewidth=0.35
    )
    axs[1].colorbar(m_tc, label="Field Z")
    axs[1].format(title="TriColor (Delaunay)", xlabel="X", ylabel="Y")

    # 3. Delaunay tricontourf + tricontour overlay
    m_cf = axs[2].tricontourf(ux, uy, uz, levels=6, cmap="Fire")
    axs[2].tricontour(ux, uy, uz, levels=6, cmap="Greys", linewidths=0.75)
    axs[2].colorbar(m_cf, label="Level")
    axs[2].format(title="TriContourf + Lines", xlabel="X", ylabel="Y")

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert (
        "Wind Barbs" in svg
        and "TriColor (Delaunay)" in svg
        and "TriContourf + Lines" in svg
    )

    _assert_valid_pdf(fig.to_pdf(), min_bytes=2000)

    png_bytes = fig.to_png(dpi=110.0, backend="wgpu-quality")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 12.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 4000

    typst_src = fig.to_typst()
    assert "#set page(" in typst_src
    assert "Wind Barbs" in typst_src


def test_v03_secondary_axes_outer_left_abc_and_align_row_titles() -> None:
    rng = np.random.default_rng(77)
    fig, axs = mp.subplots(
        1,
        2,
        sharex="none",
        sharey="none",
        abc="(a)",
        abcloc="outer_left",
        align_row_titles=True,
        suptitle="Secondary Axes, Outer-Left ABC & Aligned Row Titles",
    )

    # Panel 0: secondary_xaxis + secondary_yaxis with (fwd, inv)
    temp_c = np.linspace(0.0, 100.0, 40)
    pressure_bar = 1.0 + 0.04 * temp_c
    axs[0].plot(temp_c, pressure_bar, color="#2b5b84", label="Curve")
    axs[0].format(
        title="Thermodynamics", xlabel="Temp (°C)", ylabel="Pressure (bar)", grid=True
    )
    axs[0].secondary_xaxis(
        "top",
        functions=(lambda c: c + 273.15, lambda k: k - 273.15),
        label="Temp (K)",
    )
    axs[0].secondary_yaxis(
        "right",
        functions=(lambda b: b * 14.5038, lambda psi: psi / 14.5038),
        label="Pressure (psi)",
    )

    # Panel 1: stacked colorbars + top marginal panel (forces different top chrome height)
    z = np.outer(np.linspace(0.0, 1.0, 10), np.linspace(0.0, 1.0, 10))
    m1 = axs[1].imshow(z, cmap="Fire", vmin=0.0, vmax=1.0)
    axs[1].colorbar(m1, loc="r", label="Primary CB")
    axs[1].colorbar(m1, loc="r", cmap="Ice", vmin=0.0, vmax=10.0, label="Stacked CB")
    top_panel = axs[1].panel("t", width=0.45)
    top_panel.hist(rng.normal(5.0, 1.5, size=80), bins=8, color="#2a7b76")
    axs[1].set_title("Stacked CB + Panel")

    layout = json.loads(fig.layout_json())
    assert len(layout["axes"][0]["secondary_axes"]) == 2
    assert len(layout["colorbars"]) == 2
    assert len(layout["axes"][1]["panels"]) == 1

    # Verify outer_left abc shifts left of the plot box
    assert layout["axes"][0]["abc_label"]["x"] < layout["axes"][0]["plot_box"]["x"]

    # Verify align_row_titles aligns the title y baseline across the row
    ty0 = layout["axes"][0]["title"]["y"]
    ty1 = layout["axes"][1]["title"]["y"]
    assert ty0 == pytest.approx(ty1, abs=1e-4)

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "(a)" in svg and "(b)" in svg
    assert "Temp (K)" in svg
    assert "Pressure (psi)" in svg
    assert "Primary CB" in svg and "Stacked CB" in svg

    _assert_valid_pdf(fig.to_pdf(), min_bytes=2000)

    png_bytes = fig.to_png(dpi=110.0, backend="wgpu-quality")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 10.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 3500

    _assert_valid_html(fig.to_html())


def test_v03_natural_earth_110m_borders_rivers_and_globe() -> None:
    fig, axs = mp.subplots(
        1,
        2,
        projection=["orthographic", "globe"],
        proj_kw=[
            {"center_lon": -30.0, "center_lat": 25.0, "borders": True, "rivers": True},
            {"elev": 25.0, "azim": -35.0, "borders": True, "rivers": True},
        ],
        suptitle="Natural Earth 110m Borders & Rivers",
    )

    lons = np.array([-74.0, -0.1, 2.35, 13.4])
    lats = np.array([40.7, 51.5, 48.85, 52.5])
    axs[0].scatter(lons, lats, s=28.0, color="#c85a32", label="Cities")
    axs[0].set_title("Orthographic NE 110m")

    axs[1].scatter(lons, lats, s=28.0, color="#c85a32", label="Cities")
    axs[1].set_title("Globe3D NE 110m")

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["projection"]["Geo"]["show_borders"] is True
    assert spec["axes"][0]["projection"]["Geo"]["show_rivers"] is True
    assert spec["axes"][1]["projection"]["Globe3D"]["show_borders"] is True
    assert spec["axes"][1]["projection"]["Globe3D"]["show_rivers"] is True

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "#4A90D9" in svg or "#4a90d9" in svg  # river strokes
    assert "#64748B" in svg or "#64748b" in svg  # country borders

    _assert_valid_pdf(fig.to_pdf(), min_bytes=4000)

    png_bytes = fig.to_png(dpi=110.0, backend="wgpu-quality")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 12.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 5000

    html = fig.to_html()
    payload = _assert_valid_html(html)
    assert payload["axes"][0]["projection"] == "geo"
    assert payload["axes"][1]["projection"] == "globe3d"
    assert payload["axes"][1]["is_globe"] is True


def test_v03_animation_gif_and_html_player(tmp_path: Path) -> None:
    fig, ax = mp.subplots(1, 1, size_in=(3.2, 2.4), dpi=80.0)
    x = np.linspace(0.0, 2.0 * np.pi, 40)

    def update(phase: float) -> Figure:
        ax.cla()
        ax.plot(x, np.sin(x + phase), color="#2b5b84", linewidth=1.6)
        ax.format(
            title=f"Phase = {phase:.2f}",
            xlim=(0.0, 2.0 * np.pi),
            ylim=(-1.2, 1.2),
            grid=True,
        )
        return fig

    anim = mp.FuncAnimation(fig, update, frames=[0.0, 0.7, 1.4, 2.1], interval=80)
    gif_path = tmp_path / "wave.gif"
    out_path = anim.save_gif(gif_path, fps=12, dpi=80.0, fast=True)
    assert out_path == gif_path and gif_path.exists()

    gif_bytes = gif_path.read_bytes()
    assert gif_bytes.startswith(b"GIF89a"), "Expected GIF89a animated header"
    assert len(gif_bytes) > 1000

    from PIL import Image

    with Image.open(gif_path) as im:
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 1) == 4

    html_player = anim.to_html(fps=12, dpi=80.0, fast=True)
    assert html_player.startswith("<!doctype html>")
    assert "data:image/png;base64," in html_player
    assert 'type="range"' in html_player
    assert "Pause" in html_player
    assert "1 / 4" in html_player


def test_v03_external_matplotlib_axes_embedding() -> None:
    pytest.importorskip("matplotlib")

    fig, axs = mp.subplots(1, 2, suptitle="Hybrid Plotato + External Matplotlib")
    x = np.linspace(0.0, 2.0 * np.pi, 50)
    axs[0].plot(x, np.sin(x), color="#2b5b84", label="Native Rust")
    axs[0].format(title="Native Panel", xlabel="x", ylabel="sin(x)", grid=True)

    with axs[1].matplotlib_axes(dpi=120.0) as mpl_ax:
        mpl_ax.plot(x, np.cos(x), color="#c85a32", linewidth=2.0)
        mpl_ax.set_title("Embedded MPL")
        mpl_ax.grid(True, alpha=0.3)

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "ext_ax" in svg
    assert "Native Panel" in svg

    png_bytes = fig.to_png(dpi=120.0, backend="wgpu-quality")
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 10.0
    assert int(np.sum(np.any(rgba[:, :, :3] < 245, axis=2))) > 3000

    _assert_valid_pdf(fig.to_pdf(), min_bytes=1500)
    _assert_valid_html(fig.to_html())


def test_v03_zed_repl_and_jupyter_notebook_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fig, ax = mp.subplots(1, 1, size_in=(3.2, 2.4), suptitle="Zed REPL & Jupyter")
    x = np.linspace(0.0, 4.0, 30)
    ax.plot(x, np.sin(x), label="Wave")
    ax.format(xlabel="x", ylabel="y", grid=True)

    # 1. _repr_png_() renders crisp GPU PNG bytes
    png_bytes = fig._repr_png_()
    assert isinstance(png_bytes, bytes)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    rgba = _decode_png_rgba(png_bytes)
    assert float(np.std(rgba[:, :, :3])) > 8.0

    # 2. set_notebook_format / get_notebook_format + _repr_mimebundle_ across all 4 modes
    prev_fmt = mp.get_notebook_format()
    try:
        assert prev_fmt == "auto"

        # "png" mode
        assert mp.set_notebook_format("png") == "png"
        assert mp.get_notebook_format() == "png"
        b_png = fig._repr_mimebundle_()
        assert set(b_png.keys()) == {"image/png"}
        assert b_png["image/png"][:8] == b"\x89PNG\r\n\x1a\n"

        # "svg" mode
        assert mp.set_notebook_format("svg") == "svg"
        b_svg = fig._repr_mimebundle_()
        assert set(b_svg.keys()) == {"image/svg+xml", "image/png"}
        assert b_svg["image/svg+xml"].startswith("<svg ")
        assert b_svg["image/png"][:8] == b"\x89PNG\r\n\x1a\n"

        # "html" mode
        assert mp.set_notebook_format("html") == "html"
        b_html = fig._repr_mimebundle_()
        assert set(b_html.keys()) == {"text/html", "image/png"}
        assert b_html["text/html"].lstrip().startswith('<div class="plotato-embed"')
        assert "<!doctype" not in b_html["text/html"].lower()
        assert b_html["image/png"][:8] == b"\x89PNG\r\n\x1a\n"

        # "auto" mode (always includes image/png + image/svg+xml, honors include/exclude)
        assert mp.set_notebook_format("auto") == "auto"
        b_auto = fig._repr_mimebundle_()
        assert "image/png" in b_auto
        assert "image/svg+xml" in b_auto

        b_inc = fig._repr_mimebundle_(include={"image/png"})
        assert set(b_inc.keys()) == {"image/png"}
        b_exc = fig._repr_mimebundle_(exclude={"image/svg+xml"})
        assert "image/svg+xml" not in b_exc and "image/png" in b_exc

        # 3D figure in "auto" mode also offers interactive HTML
        fig3d, ax3d = mp.subplots(1, 1, projection="3d", size_in=(3.0, 2.4))
        t = np.linspace(0.0, 6.0, 20)
        ax3d.plot3d(np.cos(t), np.sin(t), t)
        b_3d = fig3d._repr_mimebundle_()
        assert {"image/png", "image/svg+xml", "text/html"}.issubset(b_3d.keys())

        with pytest.raises(ValueError):
            mp.set_notebook_format("invalid_fmt")
        with pytest.raises(TypeError):
            mp.set_notebook_format(123)  # type: ignore[arg-type]
    finally:
        mp.set_notebook_format(prev_fmt)

    # 3. Smart Figure.show() API & ZMQ kernel inline dispatch (without opening a native window)
    assert hasattr(fig, "show") and callable(fig.show)

    displayed: list[Figure] = []

    class _FakeZMQInteractiveShell:
        pass

    import types
    import sys

    fake_ipython = types.ModuleType("IPython")
    fake_ipython.get_ipython = lambda: _FakeZMQInteractiveShell()  # type: ignore[attr-defined]
    fake_display_mod = types.ModuleType("IPython.display")
    fake_display_mod.display = lambda obj: displayed.append(obj)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_display_mod)

    ret = fig.show()
    assert ret is None
    assert displayed == [fig]


def test_v03_ipython_magic_gpui_and_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from plotato.magic import handle_plotato_magic, load_ipython_extension

    prev_mode = mp.get_show_mode()
    prev_fmt = mp.get_notebook_format()
    prev_backend = mp.get_backend()
    try:
        registered: dict[str, object] = {}

        class _FakeZMQShell:
            def register_magic_function(self, fn, magic_kind="line", magic_name=""):
                registered[f"{magic_kind}:{magic_name}"] = fn

        shell = _FakeZMQShell()
        load_ipython_extension(shell)
        assert "line:plotato" in registered

        handle_plotato_magic("gpui wgpu-fast")
        assert mp.get_show_mode() == "gpui"
        assert mp.get_backend() == "wgpu-fast"

        # Inside a ZMQ kernel with %plotato gpui, fig.show() launches a non-blocking detached viewer
        launched: list[tuple[str, str | None]] = []
        import plotato.viewer as viewer_mod

        monkeypatch.setattr(
            viewer_mod,
            "launch_detached_window",
            lambda spec_json, title=None, **_kw: launched.append((spec_json, title)),
        )
        fake_ipython = types.ModuleType("IPython")
        fake_ipython.get_ipython = lambda: shell  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "IPython", fake_ipython)

        fig, ax = mp.subplots(1, 1, size_in=(3.0, 2.2))
        ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5])
        fig.show(title="GPUI Test")
        assert len(launched) == 1
        assert launched[0][1] == "GPUI Test"
        assert '"axes"' in launched[0][0]

        handle_plotato_magic("png")
        assert mp.get_show_mode() == "inline"
        assert mp.get_notebook_format() == "png"

        with pytest.raises(ValueError):
            handle_plotato_magic("nonexistent_magic_mode")
    finally:
        mp.set_show_mode(prev_mode)
        mp.set_notebook_format(prev_fmt)
        mp.set_backend(prev_backend)


def test_v03_native_rust_wcs_astronomy_matches_astropy() -> None:
    astropy_wcs = pytest.importorskip("astropy.wcs")
    wcs = astropy_wcs.WCS(naxis=2)
    wcs.wcs.crpix = [128.0, 128.0]
    wcs.wcs.cdelt = [-0.01, 0.01]
    wcs.wcs.crval = [180.0, 30.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    yy, xx = np.mgrid[:256, :256]
    sky = np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 28.0**2))

    fig, axs = mp.subplots(ncols=2, projection=[wcs, None], share=False)
    axs[0, 0].imshow(sky, origin="lower", cmap="viridis")
    axs[0, 0].set_title("Native Rust TAN WCS")
    axs[0, 1].plot(np.linspace(0, 10, 500), np.sin(np.linspace(0, 10, 500)))

    # Verify exact coordinate agreement (< 1e-6 deg) against Astropy wcslib across corners & center
    for px, py in [
        (0.0, 0.0),
        (127.0, 127.0),
        (255.0, 0.0),
        (0.0, 255.0),
        (255.0, 255.0),
    ]:
        mp_ra, mp_dec = axs[0, 0].pixel_to_world(px, py)
        ap_ra, ap_dec = wcs.all_pix2world(px, py, 0)
        assert abs(mp_ra - float(ap_ra)) < 1e-6, (
            f"RA mismatch at ({px},{py}): {mp_ra} vs {ap_ra}"
        )
        assert abs(mp_dec - float(ap_dec)) < 1e-6, (
            f"Dec mismatch at ({px},{py}): {mp_dec} vs {ap_dec}"
        )
        rx, ry = axs[0, 0].world_to_pixel(mp_ra, mp_dec)
        assert abs(rx - px) < 1e-5 and abs(ry - py) < 1e-5

    svg = fig.to_svg()
    _assert_valid_svg(svg)
    assert "12h00m" in svg or "12h" in svg
    assert "+30°" in svg or "30°" in svg
    _assert_valid_pdf(fig.to_pdf(), min_bytes=2000)
    png = fig.to_png(dpi=150)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    _assert_valid_html(fig.to_html())
