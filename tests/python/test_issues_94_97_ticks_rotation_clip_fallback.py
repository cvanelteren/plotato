"""Regression tests for GitHub issues #94, #95, #96, and #97."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import plotato as pplt


def _extract_pdf_text(pdf_path: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        pytest.skip("pdftotext binary not available")
    return subprocess.check_output([pdftotext, str(pdf_path), "-"], text=True)


def test_issue_94_default_log_axis_ticks_render_superscripts(tmp_path: Path) -> None:
    x = np.logspace(2, 6, 20)
    y = x**-0.5

    fig, ax = pplt.subplots(figwidth=4, figheight=3)
    ax.plot(x, y)
    ax.format(xscale="log", yscale="log", xlim=(1e2, 1e6), ylim=(1e-4, 1.0))

    svg = fig.to_svg()
    for expected in ("10⁴", "10⁵", "10⁶", "10⁻³", "10⁻⁴"):
        assert expected in svg, f"Expected {expected!r} in log-axis SVG"
    assert "10^" not in svg, "Bare ASCII caret must not appear in log-axis SVG"

    pdf_path = tmp_path / "repro_94.pdf"
    fig.save(pdf_path)
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")

    if shutil.which("pdftotext") is not None:
        extracted = _extract_pdf_text(pdf_path)
        for expected in ("10⁴", "10⁵", "10⁶", "10⁻³", "10⁻⁴"):
            assert expected in extracted, (
                f"Expected {expected!r} in extracted PDF text, got:\n{extracted}"
            )
        assert "^" not in extracted, (
            f"Bare ASCII caret must not appear in extracted PDF text:\n{extracted}"
        )

    png_path = tmp_path / "repro_94.png"
    fig.save(png_path, backend="cpu")
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    pplt.close(fig)


def test_issue_95_xrotation_and_yrotation_ccw_convention(tmp_path: Path) -> None:
    fig, ax = pplt.subplots(figwidth=4, figheight=2.5)
    ax.bar([0, 1, 2], [1, 2, 3])
    ax.format(
        xlocator=[0, 1, 2],
        xticklabels=["Alpha", "Beta", "Gamma"],
        xrotation=90,
    )
    svg = fig.to_svg()
    for lbl in ("Alpha", "Beta", "Gamma"):
        match = re.search(rf"<text[^>]*>{lbl}</text>", svg)
        assert match is not None, f"Missing tick label {lbl!r} in SVG"
        tag = match.group(0)
        assert 'transform="rotate(-90.00,' in tag, (
            f"xrotation=90 must emit rotate(-90.00, ...) for {lbl}: {tag}"
        )
        assert 'text-anchor="end"' in tag, (
            f"xrotation=90 bottom tick must use text-anchor='end' for {lbl}: {tag}"
        )

    # Verify PDF and CPU/default PNG also export cleanly
    pdf_path = tmp_path / "rot_95.pdf"
    png_path = tmp_path / "rot_95.png"
    fig.save(pdf_path)
    fig.save(png_path, backend="cpu")
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    pplt.close(fig)

    # Negative xrotation rotates clockwise (+angle in SVG) with start anchor
    fig_neg, ax_neg = pplt.subplots(figwidth=4, figheight=2.5)
    ax_neg.bar([0, 1, 2], [1, 2, 3])
    ax_neg.format(
        xlocator=[0, 1, 2],
        xticklabels=["Alpha", "Beta", "Gamma"],
        xrotation=-45,
        yrotation=90,
    )
    svg_neg = fig_neg.to_svg()
    alpha_tag = re.search(r"<text[^>]*>Alpha</text>", svg_neg)
    assert alpha_tag is not None
    assert 'transform="rotate(45.00,' in alpha_tag.group(0)
    assert 'text-anchor="start"' in alpha_tag.group(0)
    assert 'transform="rotate(-90.00,' in svg_neg
    pplt.close(fig_neg)


def test_issue_96_clip_on_false_outside_axes_text_not_clipped(tmp_path: Path) -> None:
    fig, ax = pplt.subplots(figwidth=4, figheight=2.5)
    ax.bar([0, 1, 2], [1, 2, 3])
    ax.text(
        1.05,
        0.5,
        "OUTSIDE_TEXT_MARKER",
        transform=ax.transAxes,
        clip_on=False,
    )

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["annotations"][0]["clip_on"] is False

    layout = json.loads(fig._handle.layout_json())
    pb = layout["axes"][0]["plot_box"]
    fig_w = float(layout["figure_width_pt"])
    ann_x = float(pb["x"]) + 1.05 * float(pb["width"])
    assert ann_x < fig_w - 60.0, (
        f"Expected right-side layout expansion for outside text: ann_x={ann_x}, fig_w={fig_w}"
    )

    svg = fig.to_svg()
    assert "OUTSIDE_TEXT_MARKER" in svg

    pdf_path = tmp_path / "outside_text_96.pdf"
    fig.save(pdf_path)
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    if shutil.which("pdftotext") is not None:
        extracted = _extract_pdf_text(pdf_path)
        assert "OUTSIDE_TEXT_MARKER" in extracted, (
            f"Expected OUTSIDE_TEXT_MARKER in PDF text, got:\n{extracted}"
        )

    # Verify PNG rasterization actually paints dark text pixels outside the right spine
    rgba = fig.to_rgba(dpi=120, backend="cpu")
    h, w, _ = rgba.shape
    sx = w / fig_w
    pb_right_px = int(round((float(pb["x"]) + float(pb["width"])) * sx))
    # Crop strip strictly to the right of the axes right spine
    right_strip = rgba[:, pb_right_px + 3 :, :3]
    dark_pixels = int(np.sum(np.all(right_strip < 120, axis=2)))
    assert dark_pixels > 40, (
        f"Expected rendered pixels for outside text to the right of plot box, found {dark_pixels}"
    )
    pplt.close(fig)

    # Explicit clip_on=True keeps annotation inside axes clip-path and does not expand margins
    fig_clip, ax_clip = pplt.subplots(figwidth=4, figheight=2.5)
    ax_clip.bar([0, 1, 2], [1, 2, 3])
    base_pb_w = float(
        json.loads(fig_clip._handle.layout_json())["axes"][0]["plot_box"]["width"]
    )
    ax_clip.text(
        1.05,
        0.5,
        "CLIPPED_MARKER",
        transform=ax_clip.transAxes,
        clip_on=True,
    )
    after_pb_w = float(
        json.loads(fig_clip._handle.layout_json())["axes"][0]["plot_box"]["width"]
    )
    assert after_pb_w == pytest.approx(base_pb_w, abs=1e-6)
    pplt.close(fig_clip)


def test_issue_97_png_export_auto_backend_and_vector_global_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prev_backend = pplt.get_backend()
    try:
        pplt.set_backend("auto")
        fig, ax = pplt.subplots(figwidth=3.5, figheight=2.5)
        ax.plot([0, 1, 2], [0, 1, 0.5])

        # Default savefig / to_png / to_rgba work via auto backend (falling back to CPU if headless)
        out_png = tmp_path / "auto_97.png"
        fig.savefig(out_png)
        assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        arr = fig.to_rgba(dpi=72)
        assert (
            arr.ndim == 3
            and arr.shape[2] == 4
            and arr.shape[0] > 0
            and arr.shape[1] > 0
        )

        # When global backend is a vector backend (e.g. svg/pdf), PNG export still uses "auto"
        # rather than forcing strict GPU-only "wgpu-quality".
        seen_backends: list[str | None] = []
        orig_handle = fig._handle

        class _HandleSpy:
            def __getattr__(self, name: str):
                return getattr(orig_handle, name)

            def to_png_with_backend(self, *, dpi=None, backend=None):
                seen_backends.append(backend)
                return orig_handle.to_png_with_backend(dpi=dpi, backend=backend)

        monkeypatch.setattr(fig, "_handle", _HandleSpy())
        pplt.set_backend("svg")
        fig.savefig(tmp_path / "from_svg_backend.png")
        assert seen_backends[-1] == "auto"

        # Explicit backend="wgpu" still requests strict GPU mode ("wgpu-quality")
        try:
            fig.savefig(tmp_path / "explicit_wgpu.png", backend="wgpu")
        except RuntimeError as exc:
            assert "GPU" in str(exc) or "adapter" in str(exc)
        assert seen_backends[-1] == "wgpu-quality"
        pplt.close(fig)
    finally:
        pplt.set_backend(prev_backend)
