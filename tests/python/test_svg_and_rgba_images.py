"""Tests for native RGB/RGBA images, vector SVG placement, and scientific icons."""

from __future__ import annotations

import io
import zlib
from pathlib import Path

import numpy as np
import pytest

import plotato as plt


def _make_rgba_png_bytes(width: int = 16, height: int = 12) -> bytes:
    """Create a real RGBA PNG byte buffer with transparent corners and colored core."""
    from PIL import Image

    arr = np.zeros((height, width, 4), dtype=np.uint8)
    arr[2 : height - 2, 2 : width - 2] = [200, 62, 43, 210]
    arr[height // 2 :, width // 2 :] = [30, 78, 121, 140]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _decompress_pdf_streams(pdf_bytes: bytes) -> list[bytes]:
    """Extract and decompress all FlateDecode streams (plus raw streams) from a PDF."""
    streams: list[bytes] = []
    pos = 0
    while True:
        start = pdf_bytes.find(b"stream", pos)
        if start < 0:
            break
        data_start = start + 6
        if pdf_bytes[data_start : data_start + 2] == b"\r\n":
            data_start += 2
        elif pdf_bytes[data_start : data_start + 1] == b"\n":
            data_start += 1
        end = pdf_bytes.find(b"endstream", data_start)
        if end < 0:
            break
        raw = pdf_bytes[data_start:end].rstrip(b"\r\n")
        try:
            streams.append(zlib.decompress(raw))
        except zlib.error:
            streams.append(raw)
        pos = end + 9
    return streams


# ---------------------------------------------------------------------------
# 1. 3D RGB & 4D RGBA imshow() tests
# ---------------------------------------------------------------------------


def test_imshow_rgb_uint8_and_float_all_backends() -> None:
    """Verify (H, W, 3) uint8 and float [0, 1] RGB images render across SVG/PDF/PNG/HTML."""
    rgb_u8 = np.zeros((16, 20, 3), dtype=np.uint8)
    rgb_u8[:8, :, 0] = 220
    rgb_u8[8:, :, 2] = 210

    rgb_f = np.linspace(0.0, 1.0, 16 * 20 * 3, dtype=np.float64).reshape((16, 20, 3))

    fig, axes = plt.subplots(1, 2, share=False, refwidth=2.6)
    axes[0].imshow(rgb_u8, origin="upper", interpolation="nearest")
    axes[1].imshow(
        rgb_f,
        origin="lower",
        extent=(0.0, 4.0, -2.0, 2.0),
        interpolation="bilinear",
        alpha=0.9,
    )

    svg = fig.to_svg()
    assert svg.count("<image ") >= 2
    assert 'image-rendering="pixelated"' in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500

    png = fig.to_png(dpi=96)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")

    html = fig.to_embed_html()
    assert "<image " in html

    # Verify data limits on extent panel
    xlim = axes[1].get_xlim()
    ylim = axes[1].get_ylim()
    assert abs(xlim[0] - 0.0) < 1e-6 and abs(xlim[1] - 4.0) < 1e-6
    assert abs(ylim[0] - (-2.0)) < 1e-6 and abs(ylim[1] - 2.0) < 1e-6


def test_imshow_rgba_origin_and_alpha_compositing() -> None:
    """Verify RGBA (H, W, 4) per-pixel alpha and origin='upper'|'lower' orientation."""
    from PIL import Image

    # Top half pure red (opaque), bottom half transparent (alpha=0)
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[:10, :, :] = [230, 20, 20, 255]
    rgba[10:, :, :] = [20, 20, 230, 0]

    fig_up, ax_up = plt.subplots(refwidth=2.4)
    ax_up.imshow(rgba, origin="upper", extent=(0.0, 1.0, 0.0, 1.0))
    ax_up.set_axis_off()
    im_up = np.asarray(Image.open(io.BytesIO(fig_up.to_png(dpi=96))).convert("RGBA"))

    fig_lo, ax_lo = plt.subplots(refwidth=2.4)
    ax_lo.imshow(rgba, origin="lower", extent=(0.0, 1.0, 0.0, 1.0))
    ax_lo.set_axis_off()
    im_lo = np.asarray(Image.open(io.BytesIO(fig_lo.to_png(dpi=96))).convert("RGBA"))

    # Upper origin puts red in top half; lower origin puts red in bottom half.
    h = im_up.shape[0]
    top_red_up = float(im_up[h // 4, :, 0].mean() - im_up[h // 4, :, 1].mean())
    bot_red_up = float(
        im_up[(3 * h) // 4, :, 0].mean() - im_up[(3 * h) // 4, :, 1].mean()
    )
    assert top_red_up > 30.0
    assert bot_red_up < 5.0

    top_red_lo = float(im_lo[h // 4, :, 0].mean() - im_lo[h // 4, :, 1].mean())
    bot_red_lo = float(
        im_lo[(3 * h) // 4, :, 0].mean() - im_lo[(3 * h) // 4, :, 1].mean()
    )
    assert bot_red_lo > 30.0
    assert top_red_lo < 5.0


def test_imshow_rgb_validation_rejects_bad_shapes_and_nans() -> None:
    """Verify clear ValueError on invalid RGB/RGBA channel counts, dims, or NaNs."""
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="3 or 4 channels"):
        ax.imshow(np.zeros((8, 8, 2), dtype=np.uint8))

    with pytest.raises(ValueError, match="3 or 4 channels"):
        ax.imshow(np.zeros((8, 8, 5), dtype=np.uint8))

    nan_rgb = np.ones((8, 8, 3), dtype=np.float64)
    nan_rgb[2, 2, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ax.imshow(nan_rgb)

    with pytest.raises(ValueError, match="imshow"):
        ax.imshow(np.zeros((2, 8, 8, 3), dtype=np.uint8))

    # 4D stack with slices= reduces cleanly to (H, W, 3)
    stack = np.full((2, 8, 8, 3), 128, dtype=np.uint8)
    ax.imshow(stack, slices=(1,))
    assert "<image " in fig.to_svg()


def test_imshow_scalar_2d_backward_compatibility() -> None:
    """Verify 2D scalar imshow with colormaps, norms, and colorbars is unchanged."""
    grid = np.linspace(-2.0, 2.0, 64).reshape((8, 8))
    fig, ax = plt.subplots()
    m = ax.imshow(grid, cmap="viridis", vmin=-2.0, vmax=2.0, colorbar="r")
    assert m.colormap.lower() == "viridis"
    assert "<image " in fig.to_svg()


# ---------------------------------------------------------------------------
# 2. ax.add_image() and fig.add_image() tests
# ---------------------------------------------------------------------------


def test_add_image_bytes_path_array_and_all_backends(tmp_path: Path) -> None:
    """Verify ax.add_image and fig.add_image across bytes, PNG/JPEG/WebP files, and arrays."""
    from PIL import Image

    png_bytes = _make_rgba_png_bytes(24, 18)
    png_path = tmp_path / "overlay.png"
    png_path.write_bytes(png_bytes)

    jpg_path = tmp_path / "photo.jpg"
    Image.new("RGB", (20, 14), color=(30, 78, 121)).save(jpg_path, format="JPEG")

    webp_path = tmp_path / "badge.webp"
    Image.open(io.BytesIO(png_bytes)).save(webp_path, format="WEBP")

    rgba_arr = np.full((12, 16, 4), [143, 61, 94, 180], dtype=np.uint8)

    fig, ax = plt.subplots(refwidth=3.6)
    xs = np.linspace(0.0, 10.0, 40)
    ax.plot(xs, np.sin(xs), color="#1E4E79")

    ax.add_image(
        png_bytes, xy=(2.5, 0.4), width=32.0, anchor="center", alpha=0.9, rotation=15.0
    )
    ax.add_image(png_path, extent=(6.0, 9.0, -0.8, 0.2), alpha=0.75, zorder=5)
    ax.add_image(
        jpg_path,
        xy=(0.12, 0.88),
        height=22.0,
        anchor="upper left",
        transform=ax.transAxes,
    )
    ax.add_image(
        webp_path,
        xy=(0.88, 0.88),
        size=22.0,
        anchor="upper right",
        transform=ax.transAxes,
    )
    fig.add_image(rgba_arr, xy=(0.96, 0.04), size=18.0, anchor="lower right")

    svg = fig.to_svg()
    assert svg.count("<image ") >= 5
    assert "rotate(-15.00" in svg

    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")

    png_cpu = fig.to_png(dpi=96, backend="cpu")
    assert png_cpu.startswith(b"\x89PNG\r\n\x1a\n")

    html = fig.to_embed_html()
    assert "<image " in html


# ---------------------------------------------------------------------------
# 3. ax.add_svg(), fig.add_svg(), ax.add_icon(), and plotato.icons tests
# ---------------------------------------------------------------------------


def test_builtin_icons_and_user_icon_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify curated built-in icons, register_icon, and ~/.config/plotato/icons discovery."""
    builtins = plt.list_icons(include_user=False)
    assert len(builtins) >= 24
    for expected in (
        "sun",
        "moon",
        "lightning",
        "clock",
        "shield",
        "network",
        "wind_turbine",
        "factory",
        "leaf",
        "flask",
        "dna",
        "brain",
        "globe",
        "cpu",
        "warning",
        "compass",
    ):
        assert expected in builtins
        svg_xml = plt.get_icon_svg(expected)
        assert "<svg" in svg_xml and "</svg>" in svg_xml

    # Discovery from user icon directory (simulating ~/.config/plotato/icons)
    user_dir = tmp_path / "plotato" / "icons"
    user_dir.mkdir(parents=True)
    custom_file = user_dir / "my-sensor.svg"
    custom_file.write_text(
        '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" stroke-width="2"/></svg>',
        encoding="utf-8",
    )
    monkeypatch.delenv("PLOTATO_ICON_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    assert "my_sensor" in plt.list_icons()
    assert "<circle" in plt.get_icon_svg("my-sensor")

    # Runtime register_icon / unregister_icon
    reg_key = plt.register_icon(
        "runtime_star",
        '<svg viewBox="0 0 24 24"><polygon points="12 2 15 9 22 9 16.5 14 18.5 21 12 17 5.5 21 7.5 14 2 9 9 9"/></svg>',
    )
    try:
        assert reg_key == "runtime_star"
        assert "runtime_star" in plt.list_icons()
        fig, ax = plt.subplots()
        ax.add_icon(
            "my_sensor",
            xy=(0.3, 0.5),
            size=18.0,
            color="#1E4E79",
            transform=ax.transAxes,
        )
        ax.add_icon(
            "runtime_star",
            xy=(0.7, 0.5),
            size=18.0,
            color="#C83E2B",
            transform=ax.transAxes,
        )
        assert "<path " in fig.to_svg()
    finally:
        assert plt.unregister_icon("runtime_star") is True
        assert "runtime_star" not in plt.list_icons()


def test_svg_true_vector_output_in_pdf_and_svg(tmp_path: Path) -> None:
    """Verify ax.add_svg / fig.add_svg / ax.add_icon emit true PDF vector paths, NOT bitmaps."""
    svg_file = tmp_path / "badge.svg"
    svg_file.write_text(
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
        '<rect x="3" y="3" width="18" height="18" rx="4"/>'
        '<path d="M7 12L10.5 15.5L17 8.5"/>'
        "</svg>",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(refwidth=3.2)
    ax.set_axis_off()
    ax.add_icon(
        "dna", xy=(0.25, 0.5), size=28.0, color="#1E4E79", transform=ax.transAxes
    )
    ax.add_svg(
        svg_file,
        xy=(0.55, 0.5),
        size=24.0,
        color="#8F3D5E",
        rotation=12.0,
        transform=ax.transAxes,
    )
    ax.add_svg(
        '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9" fill="#C83E2B" fill-opacity="0.35" stroke="#C83E2B" stroke-width="2"/></svg>',
        extent=(0.7, 0.95, 0.35, 0.65),
        transform=ax.transAxes,
    )
    fig.add_svg("sun", xy=(0.92, 0.90), size=16.0, color="#C83E2B")

    svg_out = fig.to_svg()
    assert "<path " in svg_out
    assert "<image " not in svg_out
    assert "#1e4e79" in svg_out.lower()
    assert "#8f3d5e" in svg_out.lower()
    assert "#c83e2b" in svg_out.lower()

    pdf_bytes = fig.to_pdf()
    assert pdf_bytes.startswith(b"%PDF-")
    # Strictly NO raster Image XObjects in a pure-vector SVG-icon figure!
    assert b"/Subtype /Image" not in pdf_bytes
    streams = _decompress_pdf_streams(pdf_bytes)
    joined = b"\n".join(streams)
    # Must contain genuine PDF vector path drawing operators (moveto `m`, curveto `c`, stroke `S`).
    assert b" m\n" in joined or b" m " in joined
    assert b" c\n" in joined or b" c " in joined
    assert b"\nS\n" in joined or b" S\n" in joined

    # Also verify PNG (CPU) and HTML embed render cleanly
    png_bytes = fig.to_png(dpi=120, backend="cpu")
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    html_out = fig.to_embed_html()
    assert "<path " in html_out


def test_svg_security_sanitization_and_xxe_rejection() -> None:
    """Verify malicious <script>, external href, event handlers are sanitized and XXE rejected."""
    malicious_svg = (
        '<svg viewBox="0 0 24 24" onload="alert(1)">'
        "<script>window.pwned = true;</script>"
        '<image href="https://evil.example/pixel.png" width="24" height="24"/>'
        '<foreignObject width="24" height="24"><div>injected</div></foreignObject>'
        '<use xlink:href="https://evil.example/sheet.svg#x"/>'
        '<circle cx="12" cy="12" r="8" fill="#1E4E79" onclick="steal()"/>'
        "</svg>"
    )
    fig, ax = plt.subplots()
    ax.add_svg(malicious_svg, xy=(0.5, 0.5), size=20.0, transform=ax.transAxes)
    svg_out = fig.to_svg()
    assert "<script" not in svg_out.lower()
    assert "pwned" not in svg_out.lower()
    assert "evil.example" not in svg_out.lower()
    assert "onclick" not in svg_out.lower()
    assert "onload" not in svg_out.lower()
    assert "<image " not in svg_out.lower()
    assert "<path " in svg_out

    xxe_svg = (
        '<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><svg>&xxe;</svg>'
    )
    with pytest.raises(ValueError, match="DTD/DOCTYPE/ENTITY"):
        ax.add_svg(xxe_svg, xy=(0.5, 0.5), transform=ax.transAxes)


def test_clip_on_false_unclipped_svg_and_image_overlays() -> None:
    """Verify clip_on=False renders SVG and image overlays outside the axes clip path."""
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    ax.add_icon(
        "warning",
        xy=(1.04, 0.95),
        size=18.0,
        color="#C83E2B",
        transform=ax.transAxes,
        clip_on=False,
    )
    badge = np.full((8, 8, 4), [30, 78, 121, 255], dtype=np.uint8)
    ax.add_image(
        badge,
        xy=(1.04, 0.2),
        size=14.0,
        transform=ax.transAxes,
        clip_on=False,
    )
    svg = fig.to_svg()
    # Both unclipped SVG path and unclipped image should appear AFTER the axes clip group closes
    clip_close = svg.find("</g>\n")
    assert clip_close > 0
    assert svg.rfind("#c83e2b") > clip_close
    assert svg.rfind("<image ") > clip_close
    assert fig.to_pdf().startswith(b"%PDF-")
    assert fig.to_png(dpi=96, backend="cpu").startswith(b"\x89PNG\r\n\x1a\n")
