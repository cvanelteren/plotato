"""Shared render, decode, and backend-assertion helpers for Plotato Python tests."""

from __future__ import annotations

import io
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def assert_valid_svg(
    svg: str,
    *expected_tokens_args: str,
    expected_text: str | None = None,
    expected_tokens: Sequence[str] = (),
    min_len: int = 0,
) -> ET.Element:
    """Assert ``svg`` is well-formed SVG XML and optionally contains expected tokens."""
    assert isinstance(svg, str)
    stripped = svg.lstrip()
    assert stripped.startswith("<svg"), "SVG missing <svg root element"
    assert "</svg>" in svg, "SVG missing closing </svg> tag"
    if min_len > 0:
        assert len(svg) > min_len, f"SVG too short: {len(svg)} <= {min_len}"
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    if expected_text is not None:
        assert expected_text in svg, f"Expected {expected_text!r} in SVG output"
    for tok in (*expected_tokens_args, *expected_tokens):
        assert tok in svg, f"Expected {tok!r} in SVG output"
    return root


def assert_valid_pdf(
    pdf_bytes: bytes,
    min_bytes: int = 200,
    *,
    min_len: int | None = None,
) -> None:
    """Assert ``pdf_bytes`` has valid PDF header, EOF trailer, and minimum size."""
    threshold = min_len if min_len is not None else min_bytes
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert len(pdf_bytes) > threshold, (
        f"PDF too small: {len(pdf_bytes)} <= {threshold} bytes"
    )
    assert pdf_bytes.startswith(b"%PDF-"), "PDF missing %PDF- header"
    assert b"%%EOF" in pdf_bytes[-128:], "PDF missing %%EOF trailer"


def assert_valid_png(png_bytes: bytes, min_bytes: int = 100) -> tuple[int, int]:
    """Assert ``png_bytes`` has valid PNG signature, IHDR chunk, and non-zero dimensions."""
    assert isinstance(png_bytes, (bytes, bytearray))
    assert len(png_bytes) > min_bytes, (
        f"PNG too small: {len(png_bytes)} <= {min_bytes} bytes"
    )
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", (
        "PNG missing standard 8-byte signature"
    )
    ihdr_len = struct.unpack(">I", png_bytes[8:12])[0]
    assert ihdr_len == 13
    assert png_bytes[12:16] == b"IHDR"
    width, height = struct.unpack(">II", png_bytes[16:24])
    assert width > 0 and height > 0
    return width, height


def decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    """Validate PNG signature/IHDR and decode to an ``(H, W, 4)`` uint8 NumPy array."""
    width, height = assert_valid_png(png_bytes)
    bit_depth, color_type = struct.unpack(">BB", png_bytes[24:26])
    assert bit_depth == 8

    try:
        from PIL import Image

        with Image.open(io.BytesIO(png_bytes)) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            assert rgba.shape == (height, width, 4)
            return rgba
    except ImportError:
        if color_type == 6:
            pos = 8
            idat = bytearray()
            while pos + 8 <= len(png_bytes):
                chunk_len = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
                chunk_type = png_bytes[pos + 4 : pos + 8]
                chunk_data = png_bytes[pos + 8 : pos + 8 + chunk_len]
                pos += 12 + chunk_len
                if chunk_type == b"IDAT":
                    idat.extend(chunk_data)
                elif chunk_type == b"IEND":
                    break
            raw = zlib.decompress(bytes(idat))
            stride = width * 4
            out = np.empty((height, stride), dtype=np.uint8)
            for row in range(height):
                base = row * (stride + 1)
                filt = raw[base]
                scan = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=base + 1)
                if filt == 0:
                    out[row] = scan
                else:
                    raise AssertionError(
                        f"Unsupported PNG filter {filt} without Pillow installed"
                    )
            return out.reshape((height, width, 4))
        import matplotlib.image as mpimg

        arr = mpimg.imread(io.BytesIO(png_bytes), format="png")
        if arr.dtype.kind == "f":
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
            arr = np.concatenate([arr, alpha], axis=2)
        return arr


def pdf_bytes_to_rgb(pdf_bytes: bytes, dpi: int = 144) -> np.ndarray:
    """Rasterize the first page of ``pdf_bytes`` to an ``(H, W, 3)`` RGB uint8 array."""
    from PIL import Image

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


def assert_all_backends(
    fig: Any,
    expected_svg_substrings: Sequence[str] = (),
    *,
    dpi: float = 96.0,
    check_wgpu_png: bool = False,
) -> tuple[str, bytes, bytes]:
    """Render ``fig`` across SVG, PDF, and CPU PNG backends and assert valid output."""
    svg = fig.to_svg()
    assert_valid_svg(svg, expected_tokens=expected_svg_substrings)

    pdf = fig.to_pdf()
    assert_valid_pdf(pdf)

    png_cpu = fig.to_png(dpi=dpi, backend="cpu")
    assert_valid_png(png_cpu)

    if check_wgpu_png:
        png_default = fig.to_png(dpi=dpi)
        assert_valid_png(png_default)

    return svg, pdf, png_cpu


# Underscore aliases matching legacy test module names for drop-in imports.
_assert_valid_svg = assert_valid_svg
_assert_valid_pdf = assert_valid_pdf
_assert_valid_png = assert_valid_png
_decode_png_rgba = decode_png_rgba
_pdf_bytes_to_rgb = pdf_bytes_to_rgb
_assert_all_backends = assert_all_backends
