#!/usr/bin/env python3
"""Visual regression baseline generator, comparator, and HTML/Markdown reporter for Plotato.

Supports three subcommands:
  - ``generate``: Runs ``cargo run --release -p plotato --example visual_snapshot``,
    rasterizes PDF outputs to PNG, aligns 1-2 px PDF rounding offsets, and enriches
    ``manifest.json`` with git SHA, backends, and per-file SHA-256 checksums.
  - ``compare``: Compares baseline vs candidate snapshots (and optionally cross-backend
    consistency within the candidate directory), writes side-by-side amplified diff strips,
    ``summary.json``, a self-contained ``index.html``, and an optional GitHub step summary.
  - ``compare-git``: Runs a local branch-vs-base comparison against either a prebuilt
    ``visual-baselines`` ref (via ``git archive``) or a source git ref (via a temporary
    detached ``git worktree`` with shared incremental target directory).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:  # pragma: no cover - optional acceleration
    _scipy_ndimage = None

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DPI = 96.0
DEFAULT_MAX_RMS = 1.5
DEFAULT_MIN_SSIM = 0.998
DEFAULT_MAX_CHANGED_PCT = 0.2
DEFAULT_CROSS_MIN_SSIM = 0.80

CHANGED_PIXEL_THRESHOLD = 2
PDF_SIZE_ALIGN_TOLERANCE = 2

# Wang et al. (2004) SSIM parameters
SSIM_WIN_SIZE = 11
SSIM_SIGMA = 1.5
SSIM_L = 255.0
SSIM_K1 = 0.01
SSIM_K2 = 0.03
SSIM_C1 = (SSIM_K1 * SSIM_L) ** 2
SSIM_C2 = (SSIM_K2 * SSIM_L) ** 2


@dataclass(frozen=True)
class ImageMetrics:
    """Pixel and perceptual difference metrics between two RGB images."""

    ssim: float
    rms: float
    mae: float
    max_diff: int
    pct_changed: float


@dataclass
class ComparisonEntry:
    """Result for a single ``(suite, backend)`` baseline-vs-candidate check."""

    suite: str
    backend: str
    status: str  # PASS | REGRESSION | MISSING | SIZE_MISMATCH | NEW
    baseline_size: list[int] | None = None
    candidate_size: list[int] | None = None
    ssim: float | None = None
    rms: float | None = None
    mae: float | None = None
    max_diff: int | None = None
    pct_changed: float | None = None
    image: str | None = None
    failure_files: dict[str, str] | None = None


@dataclass
class CrossBackendEntry:
    """Result for a single within-candidate cross-backend check."""

    suite: str
    reference_backend: str
    target_backend: str
    status: str  # PASS | REGRESSION | SIZE_MISMATCH
    reference_size: list[int] | None = None
    target_size: list[int] | None = None
    ssim: float | None = None
    rms: float | None = None
    mae: float | None = None
    max_diff: int | None = None
    pct_changed: float | None = None
    image: str | None = None
    failure_files: dict[str, str] | None = None


# ---------------------------------------------------------------------------
# Image loading & metrics (Wang et al. 2004 luminance SSIM + RGB errors)
# ---------------------------------------------------------------------------


def gaussian_kernel_1d(
    size: int = SSIM_WIN_SIZE, sigma: float = SSIM_SIGMA
) -> np.ndarray:
    """Return a normalized 1D Gaussian kernel of length ``size``."""
    half = (size - 1) / 2.0
    coords = np.arange(size, dtype=np.float64) - half
    kernel = np.exp(-0.5 * (coords / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    return kernel


def _convolve1d_numpy(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Pure-NumPy separable 1D convolution with edge-replicated boundaries."""
    radius = len(kernel) // 2
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(arr, pad_width, mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    length = arr.shape[axis]
    # Kernel is symmetric, so correlation and convolution are identical.
    for idx, weight in enumerate(kernel):
        sl: list[slice] = [slice(None)] * arr.ndim
        sl[axis] = slice(idx, idx + length)
        out += weight * padded[tuple(sl)]
    return out


def _gaussian_filter_numpy(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a separable 2D Gaussian filter using pure NumPy."""
    tmp = _convolve1d_numpy(arr, kernel, axis=0)
    return _convolve1d_numpy(tmp, kernel, axis=1)


def _gaussian_filter_scipy(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a separable 2D Gaussian filter using ``scipy.ndimage``."""
    assert _scipy_ndimage is not None
    tmp = _scipy_ndimage.convolve1d(arr, kernel, axis=0, mode="nearest")
    return _scipy_ndimage.convolve1d(tmp, kernel, axis=1, mode="nearest")


def gaussian_filter_2d(
    arr: np.ndarray, kernel: np.ndarray, *, force_numpy: bool = False
) -> np.ndarray:
    """Apply a separable 2D Gaussian filter (SciPy when available, else pure NumPy)."""
    if not force_numpy and _scipy_ndimage is not None:
        return _gaussian_filter_scipy(arr, kernel)
    return _gaussian_filter_numpy(arr, kernel)


def load_rgb_image(path: Path) -> Image.Image:
    """Load an image as opaque RGB, compositing any alpha channel over white."""
    with Image.open(path) as img:
        if img.mode == "RGB":
            return img.copy()
        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            rgba = img.convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(white, rgba).convert("RGB")
        return img.convert("RGB")


def image_to_rgb_array(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to an ``(H, W, 3)`` ``uint8`` RGB NumPy array."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def rgb_to_luminance(rgb: np.ndarray) -> np.ndarray:
    """Convert an ``(H, W, 3)`` RGB array to float64 BT.601 luminance in ``[0, 255]``."""
    rgb_f = rgb.astype(np.float64, copy=False)
    return 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]


def compute_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    force_numpy: bool = False,
) -> float:
    """Compute Wang et al. (2004) luminance SSIM (11x11 Gaussian, sigma=1.5, L=255)."""
    if img_a.shape != img_b.shape:
        raise ValueError(f"Image shape mismatch: {img_a.shape} vs {img_b.shape}")
    if np.array_equal(img_a, img_b):
        return 1.0

    lum_a = rgb_to_luminance(img_a) if img_a.ndim == 3 else img_a.astype(np.float64)
    lum_b = rgb_to_luminance(img_b) if img_b.ndim == 3 else img_b.astype(np.float64)
    if np.array_equal(lum_a, lum_b):
        return 1.0

    kernel = gaussian_kernel_1d(SSIM_WIN_SIZE, SSIM_SIGMA)
    mu_a = gaussian_filter_2d(lum_a, kernel, force_numpy=force_numpy)
    mu_b = gaussian_filter_2d(lum_b, kernel, force_numpy=force_numpy)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = np.maximum(
        0.0,
        gaussian_filter_2d(lum_a * lum_a, kernel, force_numpy=force_numpy) - mu_a_sq,
    )
    sigma_b_sq = np.maximum(
        0.0,
        gaussian_filter_2d(lum_b * lum_b, kernel, force_numpy=force_numpy) - mu_b_sq,
    )
    sigma_ab = (
        gaussian_filter_2d(lum_a * lum_b, kernel, force_numpy=force_numpy) - mu_ab
    )

    numerator = (2.0 * mu_ab + SSIM_C1) * (2.0 * sigma_ab + SSIM_C2)
    denominator = (mu_a_sq + mu_b_sq + SSIM_C1) * (sigma_a_sq + sigma_b_sq + SSIM_C2)
    ssim_map = numerator / denominator
    return float(np.clip(np.mean(ssim_map), -1.0, 1.0))


def compute_metrics(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    force_numpy: bool = False,
) -> ImageMetrics:
    """Compute SSIM, RGB RMS, RGB MAE, max channel diff, and % changed pixels."""
    if img_a.shape != img_b.shape:
        raise ValueError(f"Image shape mismatch: {img_a.shape} vs {img_b.shape}")

    a_f = img_a.astype(np.float64)
    b_f = img_b.astype(np.float64)
    diff = a_f - b_f
    abs_diff = np.abs(diff)

    rms = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(abs_diff))
    max_diff = int(np.max(abs_diff)) if abs_diff.size else 0
    if abs_diff.ndim == 3:
        pixel_max = np.max(abs_diff, axis=2)
    else:
        pixel_max = abs_diff
    pct_changed = float(np.mean(pixel_max > CHANGED_PIXEL_THRESHOLD) * 100.0)
    ssim = compute_ssim(img_a, img_b, force_numpy=force_numpy)

    return ImageMetrics(
        ssim=ssim,
        rms=rms,
        mae=mae,
        max_diff=max_diff,
        pct_changed=pct_changed,
    )


# ---------------------------------------------------------------------------
# PDF rasterization, alignment & snapshot discovery
# ---------------------------------------------------------------------------


def align_image_size(
    img: Image.Image,
    target_size: tuple[int, int],
    *,
    max_delta: int = PDF_SIZE_ALIGN_TOLERANCE,
) -> Image.Image:
    """Center-crop or edge-pad ``img`` to ``target_size`` if both deltas <= ``max_delta``."""
    src_w, src_h = img.size
    dst_w, dst_h = target_size
    if (src_w, src_h) == (dst_w, dst_h):
        return img
    if abs(src_w - dst_w) > max_delta or abs(src_h - dst_h) > max_delta:
        return img

    arr = image_to_rgb_array(img)
    # Horizontal adjustment
    if src_w > dst_w:
        left = (src_w - dst_w) // 2
        arr = arr[:, left : left + dst_w, :]
    elif src_w < dst_w:
        pad_left = (dst_w - src_w) // 2
        pad_right = dst_w - src_w - pad_left
        arr = np.pad(arr, ((0, 0), (pad_left, pad_right), (0, 0)), mode="edge")

    # Vertical adjustment
    if src_h > dst_h:
        top = (src_h - dst_h) // 2
        arr = arr[top : top + dst_h, :, :]
    elif src_h < dst_h:
        pad_top = (dst_h - src_h) // 2
        pad_bottom = dst_h - src_h - pad_top
        arr = np.pad(arr, ((pad_top, pad_bottom), (0, 0), (0, 0)), mode="edge")

    return Image.fromarray(arr, mode="RGB")


def _rasterize_pdf_pypdfium2(pdf_path: Path, dpi: float) -> Image.Image:
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[0]
        bitmap = page.render(scale=float(dpi) / 72.0)
        try:
            pil_img = bitmap.to_pil()
        finally:
            bitmap.close()
    finally:
        doc.close()

    if pil_img.mode in ("RGBA", "LA"):
        rgba = pil_img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return pil_img.convert("RGB")


def _rasterize_pdf_pdftoppm(pdf_path: Path, dpi: float) -> Image.Image:
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        raise RuntimeError(
            "PDF rasterization requires either `pypdfium2` or `pdftoppm` (poppler-utils)."
        )
    with tempfile.TemporaryDirectory(prefix="plotato-pdf-") as tmp:
        prefix = Path(tmp) / "page"
        cmd = [
            pdftoppm,
            "-png",
            "-r",
            f"{dpi:g}",
            "-f",
            "1",
            "-l",
            "1",
            "-singlefile",
            str(pdf_path),
            str(prefix),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        rendered = Path(f"{prefix}.png")
        return load_rgb_image(rendered)


def rasterize_pdf(
    pdf_path: Path,
    out_png: Path,
    dpi: float,
    ref_png: Path | None = None,
) -> Path:
    """Rasterize page 1 of ``pdf_path`` to ``out_png`` at ``dpi``, aligning <=2px rounding."""
    try:
        img = _rasterize_pdf_pypdfium2(pdf_path, dpi)
    except ImportError:
        img = _rasterize_pdf_pdftoppm(pdf_path, dpi)

    if ref_png is not None and ref_png.is_file():
        with Image.open(ref_png) as ref_img:
            ref_size = ref_img.size
        img = align_image_size(img, ref_size, max_delta=PDF_SIZE_ALIGN_TOLERANCE)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG")
    return out_png


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_snapshot_filename(path: Path) -> tuple[str, str] | None:
    """Parse ``<suite>__<backend>.png`` into ``(suite, backend)`` or ``None``."""
    if path.suffix.lower() != ".png":
        return None
    stem = path.stem
    if "__" not in stem:
        return None
    suite, backend = stem.rsplit("__", 1)
    if not suite or not backend:
        return None
    return suite, backend


def discover_snapshots(directory: Path) -> dict[tuple[str, str], Path]:
    """Return ``{(suite, backend): path}`` for all snapshot PNGs in ``directory``."""
    found: dict[tuple[str, str], Path] = {}
    if not directory.is_dir():
        return found
    for entry in sorted(directory.iterdir()):
        if not entry.is_file():
            continue
        parsed = parse_snapshot_filename(entry)
        if parsed is not None:
            found[parsed] = entry
    return found


def load_manifest(directory: Path) -> dict[str, Any] | None:
    """Load ``manifest.json`` from ``directory`` if present."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def git_rev_parse(repo_root: Path, ref: str = "HEAD") -> str:
    """Resolve a git ref to a full SHA, returning ``'unknown'`` if unavailable."""
    proc = subprocess.run(
        ["git", "rev-parse", ref],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return proc.stdout.strip()
    return "unknown"


# ---------------------------------------------------------------------------
# Visual diff strip rendering
# ---------------------------------------------------------------------------


def _load_label_font(size: int = 14) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10.1
        return ImageFont.load_default()


def make_amplified_diff_image(
    left: Image.Image,
    right: Image.Image,
    *,
    amplify: int = 5,
) -> Image.Image:
    """Compute a full-resolution ``amplify``x amplified absolute RGB diff image."""
    left_arr = image_to_rgb_array(left)
    right_arr = image_to_rgb_array(right)
    diff_arr = np.clip(
        np.abs(left_arr.astype(np.int16) - right_arr.astype(np.int16)) * amplify,
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(diff_arr, mode="RGB")


def make_placeholder_image(
    size: tuple[int, int],
    title: str,
    subtitle: str = "",
) -> Image.Image:
    """Render a clearly labeled unavailable placeholder image at ``size``."""
    w = max(240, int(size[0]))
    h = max(120, int(size[1]))
    canvas = Image.new("RGB", (w, h), (30, 34, 46))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([2, 2, w - 3, h - 3], outline=(239, 68, 68), width=2)
    font_title = _load_label_font(16)
    font_sub = _load_label_font(13)
    draw.text((16, max(16, h // 2 - 22)), title, fill=(254, 202, 202), font=font_title)
    if subtitle:
        draw.text(
            (16, max(40, h // 2 + 4)), subtitle, fill=(203, 213, 225), font=font_sub
        )
    return canvas


def make_size_mismatch_diff_image(
    left: Image.Image,
    right: Image.Image,
    amplify: int = 5,
) -> Image.Image:
    """Render a padded, clearly marked full-resolution diff image for mismatched sizes."""
    lw, lh = left.size
    rw, rh = right.size
    max_w = max(lw, rw)
    max_h = max(lh, rh)

    # Fill non-overlapping mismatch canvas with distinct magenta-red marker
    out = np.full((max_h, max_w, 3), (185, 28, 92), dtype=np.uint8)
    ov_w = min(lw, rw)
    ov_h = min(lh, rh)
    if ov_w > 0 and ov_h > 0:
        l_arr = image_to_rgb_array(left)[:ov_h, :ov_w, :].astype(np.int16)
        r_arr = image_to_rgb_array(right)[:ov_h, :ov_w, :].astype(np.int16)
        diff = np.abs(l_arr - r_arr)
        amp = np.clip(diff * amplify, 0, 255).astype(np.uint8)
        out[:ov_h, :ov_w, :] = amp

    img = Image.fromarray(out, mode="RGB")
    draw = ImageDraw.Draw(img)
    if ov_w > 0 and ov_h > 0:
        draw.rectangle([0, 0, ov_w - 1, ov_h - 1], outline=(250, 204, 21), width=2)
    draw.rectangle([0, 0, max_w - 1, min(26, max_h - 1)], fill=(24, 28, 36))
    font = _load_label_font(13)
    draw.text(
        (8, 5),
        f"SIZE MISMATCH: {lw}x{lh} vs {rw}x{rh} (overlap {ov_w}x{ov_h})",
        fill=(254, 202, 202),
        font=font,
    )
    return img


def _save_failure_files(
    report_dir: Path,
    rel_dir: str,
    *,
    original: Image.Image | None = None,
    branch: Image.Image | None = None,
    diff: Image.Image | None = None,
) -> dict[str, str]:
    """Save separate full-resolution failure PNGs and return relative paths."""
    out_dir = report_dir / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    if original is not None:
        rel_path = f"{rel_dir}/original.png"
        original.convert("RGB").save(report_dir / rel_path, format="PNG")
        saved["original"] = rel_path
    if branch is not None:
        rel_path = f"{rel_dir}/branch.png"
        branch.convert("RGB").save(report_dir / rel_path, format="PNG")
        saved["branch"] = rel_path
    if diff is not None:
        rel_path = f"{rel_dir}/diff.png"
        diff.convert("RGB").save(report_dir / rel_path, format="PNG")
        saved["diff"] = rel_path
    return saved


def make_diff_strip(
    left: Image.Image,
    right: Image.Image,
    left_label: str,
    right_label: str,
    diff_label: str = "5x Amplified Diff",
    amplify: int = 5,
) -> Image.Image:
    """Render a labeled 3-panel ``Left | Right | 5x Amplified Diff`` strip."""
    diff_img = make_amplified_diff_image(left, right, amplify=amplify)

    w, h = left.size
    header_h = 28
    gutter = 4
    border = 2
    total_w = border * 2 + w * 3 + gutter * 2
    total_h = border * 2 + header_h + h

    canvas = Image.new("RGB", (total_w, total_h), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(14)

    panels = [
        (left.convert("RGB"), left_label),
        (right.convert("RGB"), right_label),
        (diff_img, diff_label),
    ]
    for idx, (panel, label) in enumerate(panels):
        x0 = border + idx * (w + gutter)
        draw.text((x0 + 8, border + 6), label, fill=(241, 245, 249), font=font)
        canvas.paste(panel, (x0, border + header_h))

    return canvas


def make_size_mismatch_strip(
    left: Image.Image,
    right: Image.Image,
    left_label: str,
    right_label: str,
) -> Image.Image:
    """Render a 2-panel side-by-side preview for images with mismatched dimensions."""
    lw, lh = left.size
    rw, rh = right.size
    header_h = 28
    gutter = 6
    border = 2
    panel_h = max(lh, rh)
    total_w = border * 2 + lw + gutter + rw
    total_h = border * 2 + header_h + panel_h

    canvas = Image.new("RGB", (total_w, total_h), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(14)

    x_left = border
    x_right = border + lw + gutter
    draw.text(
        (x_left + 8, border + 6),
        f"{left_label} ({lw}x{lh})",
        fill=(254, 202, 202),
        font=font,
    )
    draw.text(
        (x_right + 8, border + 6),
        f"{right_label} ({rw}x{rh})",
        fill=(254, 202, 202),
        font=font,
    )
    canvas.paste(left.convert("RGB"), (x_left, border + header_h + (panel_h - lh) // 2))
    canvas.paste(
        right.convert("RGB"), (x_right, border + header_h + (panel_h - rh) // 2)
    )
    return canvas


def make_single_preview(
    img: Image.Image, label: str, max_width: int = 720
) -> Image.Image:
    """Render a single labeled preview thumbnail (used for ``NEW`` snapshots)."""
    rgb = img.convert("RGB")
    if rgb.width > max_width:
        scale = max_width / float(rgb.width)
        rgb = rgb.resize(
            (max_width, max(1, round(rgb.height * scale))),
            Image.Resampling.LANCZOS,
        )
    header_h = 28
    border = 2
    canvas = Image.new(
        "RGB",
        (rgb.width + border * 2, rgb.height + header_h + border * 2),
        (24, 28, 36),
    )
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(14)
    draw.text((border + 8, border + 6), label, fill=(147, 197, 253), font=font)
    canvas.paste(rgb, (border, border + header_h))
    return canvas


# ---------------------------------------------------------------------------
# HTML & GitHub Markdown report renderers
# ---------------------------------------------------------------------------


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def _fmt_size(size: list[int] | None) -> str:
    if not size or len(size) != 2:
        return "—"
    return f"{size[0]}×{size[1]}"


def _badge_class(status: str) -> str:
    return {
        "PASS": "badge-pass",
        "REGRESSION": "badge-fail",
        "MISSING": "badge-fail",
        "SIZE_MISMATCH": "badge-fail",
        "NEW": "badge-new",
    }.get(status, "badge-neutral")


def _render_failure_links(
    failure_files: dict[str, str] | None,
    *,
    original_label: str = "Original (main)",
    branch_label: str = "Branch (PR)",
) -> str:
    """Render clickable links to separate full-resolution failure PNGs."""
    if not failure_files:
        return ""
    links: list[str] = []
    if failure_files.get("original"):
        href = html.escape(failure_files["original"], quote=True)
        links.append(f'<a href="{href}">{html.escape(original_label)}</a>')
    if failure_files.get("branch"):
        href = html.escape(failure_files["branch"], quote=True)
        links.append(f'<a href="{href}">{html.escape(branch_label)}</a>')
    if failure_files.get("diff"):
        href = html.escape(failure_files["diff"], quote=True)
        links.append(f'<a href="{href}">5x Amplified Diff</a>')
    if not links:
        return ""
    return f'<div class="card-links">Full-resolution files: {" | ".join(links)}</div>'


def render_html_report(summary: dict[str, Any]) -> str:
    """Generate a self-contained HTML visual regression report."""
    counts = summary["counts"]
    thresholds = summary["thresholds"]
    overall_status = summary["status"]
    overall_cls = "badge-pass" if overall_status == "PASS" else "badge-fail"

    base_manifest = summary.get("baseline_manifest") or {}
    cand_manifest = summary.get("candidate_manifest") or {}
    base_sha = str(base_manifest.get("git_sha", "unknown"))[:12]
    cand_sha = str(cand_manifest.get("git_sha", "unknown"))[:12]
    dpi = cand_manifest.get("dpi") or base_manifest.get("dpi") or "—"

    comp_rows: list[str] = []
    visual_cards: list[str] = []

    status_order = {
        "REGRESSION": 0,
        "SIZE_MISMATCH": 1,
        "MISSING": 2,
        "NEW": 3,
        "PASS": 4,
    }
    ordered_comps = sorted(
        summary["comparisons"],
        key=lambda item: (
            status_order.get(item["status"], 9),
            -(item["rms"] if item["rms"] is not None else -1.0),
            item["suite"],
            item["backend"],
        ),
    )

    for idx, entry in enumerate(ordered_comps):
        suite_esc = html.escape(entry["suite"])
        backend_esc = html.escape(entry["backend"])
        status = entry["status"]
        status_esc = html.escape(status)
        changed_flag = (
            "true"
            if (entry["max_diff"] is not None and entry["max_diff"] > 0)
            else "false"
        )
        size_str = (
            _fmt_size(entry["candidate_size"])
            if entry["baseline_size"] == entry["candidate_size"]
            else f"{_fmt_size(entry['baseline_size'])} → {_fmt_size(entry['candidate_size'])}"
        )
        card_id = f"comp-{idx}"
        img_cell = (
            f'<a href="#{card_id}">View diff</a>' if entry.get("image") else "Identical"
        )
        comp_rows.append(
            f'<tr data-status="{status_esc}" data-changed="{changed_flag}">'
            f'<td><span class="badge {_badge_class(status)}">{status_esc}</span></td>'
            f"<td><code>{suite_esc}</code></td>"
            f"<td><code>{backend_esc}</code></td>"
            f"<td>{html.escape(size_str)}</td>"
            f'<td class="num">{_fmt_float(entry["ssim"], 6)}</td>'
            f'<td class="num">{_fmt_float(entry["rms"], 3)}</td>'
            f'<td class="num">{_fmt_float(entry["mae"], 3)}</td>'
            f'<td class="num">{entry["max_diff"] if entry["max_diff"] is not None else "—"}</td>'
            f'<td class="num">{_fmt_float(entry["pct_changed"], 3)}%</td>'
            f"<td>{img_cell}</td>"
            f"</tr>"
        )
        if entry.get("image"):
            img_src = html.escape(entry["image"])
            meta_bits = []
            if entry["ssim"] is not None:
                meta_bits.append(f"SSIM {entry['ssim']:.6f}")
            if entry["rms"] is not None:
                meta_bits.append(f"RMS {entry['rms']:.3f}")
            if entry["max_diff"] is not None:
                meta_bits.append(f"MaxΔ {entry['max_diff']}")
            if entry["pct_changed"] is not None:
                meta_bits.append(f"Changed {entry['pct_changed']:.3f}%")
            meta_str = " | ".join(meta_bits) if meta_bits else html.escape(size_str)
            links_html = _render_failure_links(
                entry.get("failure_files"),
                original_label="Original (main)",
                branch_label="Branch (PR)",
            )
            visual_cards.append(
                f'<article class="card" id="{card_id}" data-status="{status_esc}">'
                f'<div class="card-head">'
                f'<div><span class="badge {_badge_class(status)}">{status_esc}</span> '
                f"<strong><code>{suite_esc}</code></strong> "
                f'<span class="muted">({backend_esc})</span></div>'
                f'<div class="muted">{html.escape(meta_str)}</div>'
                f"</div>"
                f'<div class="card-body"><img src="{img_src}" alt="{suite_esc} {backend_esc}" loading="lazy" /></div>'
                f"{links_html}"
                f"</article>"
            )

    cross_rows: list[str] = []
    cross_cards: list[str] = []
    ordered_cross = sorted(
        summary.get("cross_backend", []),
        key=lambda item: (
            status_order.get(item["status"], 9),
            item["ssim"] if item["ssim"] is not None else -1.0,
            item["suite"],
            item["target_backend"],
        ),
    )
    for idx, entry in enumerate(ordered_cross):
        suite_esc = html.escape(entry["suite"])
        pair_label = f"{entry['target_backend']} vs {entry['reference_backend']}"
        pair_esc = html.escape(pair_label)
        status = entry["status"]
        status_esc = html.escape(status)
        size_str = (
            _fmt_size(entry["target_size"])
            if entry["reference_size"] == entry["target_size"]
            else f"{_fmt_size(entry['reference_size'])} vs {_fmt_size(entry['target_size'])}"
        )
        card_id = f"cross-{idx}"
        img_cell = f'<a href="#{card_id}">View diff</a>' if entry.get("image") else "—"
        cross_rows.append(
            f'<tr data-status="{status_esc}">'
            f'<td><span class="badge {_badge_class(status)}">{status_esc}</span></td>'
            f"<td><code>{suite_esc}</code></td>"
            f"<td><code>{pair_esc}</code></td>"
            f"<td>{html.escape(size_str)}</td>"
            f'<td class="num">{_fmt_float(entry["ssim"], 6)}</td>'
            f'<td class="num">{_fmt_float(entry["rms"], 3)}</td>'
            f'<td class="num">{_fmt_float(entry["mae"], 3)}</td>'
            f'<td class="num">{entry["max_diff"] if entry["max_diff"] is not None else "—"}</td>'
            f'<td class="num">{_fmt_float(entry["pct_changed"], 3)}%</td>'
            f"<td>{img_cell}</td>"
            f"</tr>"
        )
        if entry.get("image"):
            img_src = html.escape(entry["image"])
            meta_bits = []
            if entry["ssim"] is not None:
                meta_bits.append(f"SSIM {entry['ssim']:.6f}")
            if entry["rms"] is not None:
                meta_bits.append(f"RMS {entry['rms']:.3f}")
            if entry["pct_changed"] is not None:
                meta_bits.append(f"Changed {entry['pct_changed']:.3f}%")
            meta_str = " | ".join(meta_bits) if meta_bits else html.escape(size_str)
            links_html = _render_failure_links(
                entry.get("failure_files"),
                original_label=f"Original ({entry['reference_backend']})",
                branch_label=f"Branch ({entry['target_backend']})",
            )
            cross_cards.append(
                f'<article class="card" id="{card_id}">'
                f'<div class="card-head">'
                f'<div><span class="badge {_badge_class(status)}">{status_esc}</span> '
                f"<strong><code>{suite_esc}</code></strong> "
                f'<span class="muted">({pair_esc})</span></div>'
                f'<div class="muted">{html.escape(meta_str)}</div>'
                f"</div>"
                f'<div class="card-body"><img src="{img_src}" alt="{suite_esc} {pair_esc}" loading="lazy" /></div>'
                f"{links_html}"
                f"</article>"
            )

    cross_section = ""
    if ordered_cross:
        cross_section = f"""
    <section>
      <h2>Cross-Backend Consistency (min SSIM &ge; {thresholds["cross_min_ssim"]:.3f})</h2>
      <div class="table-wrap">
        <table class="sortable">
          <thead>
            <tr>
              <th>Status</th><th>Suite</th><th>Backends</th><th>Size</th>
              <th class="num">SSIM</th><th class="num">RMS</th><th class="num">MAE</th>
              <th class="num">Max &Delta;</th><th class="num">% Changed</th><th>Visual</th>
            </tr>
          </thead>
          <tbody>{"".join(cross_rows)}</tbody>
        </table>
      </div>
      <div class="cards">{"".join(cross_cards)}</div>
    </section>
"""

    errors = summary.get("errors") or []
    errors_section = ""
    if errors:
        error_items = "".join(
            f"<li><code>{html.escape(str(err.get('code', 'error')))}</code>: "
            f"{html.escape(str(err.get('message', '')))}</li>"
            for err in errors
        )
        errors_section = f"""
    <section class="error-banner">
      <h2>Validation Errors ({len(errors)})</h2>
      <ul>{error_items}</ul>
    </section>
"""

    gallery_section = (
        f'<div class="cards">{"".join(visual_cards)}</div>'
        if visual_cards
        else '<p class="empty">All compared snapshots are pixel-identical to the baseline.</p>'
    )

    fail_total = counts["regression"] + counts["missing"] + counts["size_mismatch"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Plotato Visual Regression Report — {html.escape(overall_status)}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --header-bg: #0f172a;
      --header-fg: #f8fafc;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --pass-bg: #dcfce7;
      --pass-fg: #166534;
      --fail-bg: #fee2e2;
      --fail-fg: #991b1b;
      --new-bg: #dbeafe;
      --new-fg: #1e40af;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      background: var(--header-bg);
      color: var(--header-fg);
      padding: 1.5rem 2rem;
      border-bottom: 1px solid #1e293b;
    }}
    header h1 {{
      margin: 0 0 0.5rem 0;
      font-size: 1.45rem;
      display: flex;
      align-items: center;
      gap: 0.75rem;
      flex-wrap: wrap;
    }}
    .meta {{
      font-size: 0.875rem;
      color: #cbd5e1;
      display: flex;
      gap: 1.25rem;
      flex-wrap: wrap;
    }}
    main {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 1.5rem 2rem 3rem;
    }}
    .badges {{
      display: flex;
      gap: 0.75rem;
      flex-wrap: wrap;
      margin-bottom: 1.5rem;
    }}
    .stat-pill {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      padding: 0.65rem 1rem;
      min-width: 120px;
    }}
    .stat-pill .label {{
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .stat-pill .value {{
      font-size: 1.35rem;
      font-weight: 700;
    }}
    .badge {{
      display: inline-block;
      padding: 0.15rem 0.55rem;
      border-radius: 9999px;
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}
    .badge-pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
    .badge-fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
    .badge-new {{ background: var(--new-bg); color: var(--new-fg); }}
    .badge-neutral {{ background: #e2e8f0; color: #334155; }}
    .controls {{
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-bottom: 0.75rem;
    }}
    .filter-btn {{
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      padding: 0.35rem 0.75rem;
      border-radius: 0.375rem;
      cursor: pointer;
      font-size: 0.85rem;
    }}
    .filter-btn.active {{
      background: var(--header-bg);
      color: var(--header-fg);
      border-color: var(--header-bg);
    }}
    section {{ margin-top: 2rem; }}
    h2 {{ font-size: 1.15rem; margin: 0 0 0.75rem 0; }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.875rem;
    }}
    th, td {{
      padding: 0.55rem 0.75rem;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 600;
      cursor: pointer;
      user-select: none;
    }}
    th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #f8fafc; }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.82rem;
    }}
    .muted {{ color: var(--muted); font-size: 0.85rem; }}
    .cards {{
      display: flex;
      flex-direction: column;
      gap: 1rem;
      margin-top: 1rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      overflow: hidden;
    }}
    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.5rem;
      padding: 0.65rem 1rem;
      background: #f8fafc;
      border-bottom: 1px solid var(--border);
    }}
    .card-body {{
      padding: 0.75rem;
      overflow-x: auto;
      background: #0f172a;
    }}
    .card-body img {{
      display: block;
      max-width: 100%;
      height: auto;
      border-radius: 0.25rem;
    }}
    .card-links {{
      padding: 0.55rem 1rem;
      background: #f8fafc;
      border-top: 1px solid var(--border);
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .card-links a {{
      color: #1d4ed8;
      text-decoration: none;
      font-weight: 600;
    }}
    .card-links a:hover {{
      text-decoration: underline;
    }}
    .error-banner {{
      background: var(--fail-bg);
      color: var(--fail-fg);
      border: 1px solid #fecaca;
      border-radius: 0.5rem;
      padding: 1rem 1.25rem;
    }}
    .error-banner h2 {{
      margin-top: 0;
    }}
    .error-banner ul {{
      margin: 0.5rem 0 0 1.25rem;
      padding: 0;
    }}
    .empty {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      padding: 1rem;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <header>
    <h1>
      Plotato Visual Regression Report
      <span class="badge {overall_cls}">{html.escape(overall_status)}</span>
    </h1>
    <div class="meta">
      <span>Baseline: <code>{html.escape(base_sha)}</code></span>
      <span>Candidate: <code>{html.escape(cand_sha)}</code></span>
      <span>DPI: <code>{html.escape(str(dpi))}</code></span>
      <span>Thresholds: SSIM &ge; {thresholds["min_ssim"]}, RMS &le; {thresholds["max_rms"]}, Changed &le; {thresholds["max_changed_pct"]}%</span>
    </div>
  </header>
  <main>
    <div class="badges">
      <div class="stat-pill"><div class="label">Passed</div><div class="value" style="color:var(--pass-fg)">{counts["pass"]}</div></div>
      <div class="stat-pill"><div class="label">Failed</div><div class="value" style="color:var(--fail-fg)">{fail_total}</div></div>
      <div class="stat-pill"><div class="label">Regressions</div><div class="value">{counts["regression"]}</div></div>
      <div class="stat-pill"><div class="label">Missing / Size</div><div class="value">{counts["missing"]} / {counts["size_mismatch"]}</div></div>
      <div class="stat-pill"><div class="label">New</div><div class="value" style="color:var(--new-fg)">{counts["new"]}</div></div>
      <div class="stat-pill"><div class="label">Cross-Backend</div><div class="value">{counts["cross_pass"]}/{counts["cross_total"]}</div></div>
    </div>

    {errors_section}

    <section>
      <h2>Branch vs Baseline Comparisons ({counts["total"]})</h2>
      <div class="controls" id="filter-bar">
        <button class="filter-btn active" data-filter="ALL">All ({counts["total"]})</button>
        <button class="filter-btn" data-filter="FAIL">Failed ({fail_total})</button>
        <button class="filter-btn" data-filter="CHANGED">Changed</button>
        <button class="filter-btn" data-filter="NEW">New ({counts["new"]})</button>
        <button class="filter-btn" data-filter="PASS">Pass ({counts["pass"]})</button>
      </div>
      <div class="table-wrap">
        <table class="sortable" id="comp-table">
          <thead>
            <tr>
              <th>Status</th><th>Suite</th><th>Backend</th><th>Size</th>
              <th class="num">SSIM</th><th class="num">RMS</th><th class="num">MAE</th>
              <th class="num">Max &Delta;</th><th class="num">% Changed</th><th>Visual</th>
            </tr>
          </thead>
          <tbody>{"".join(comp_rows)}</tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Visual Diffs &amp; Previews</h2>
      {gallery_section}
    </section>

    {cross_section}
  </main>
  <script>
    (function() {{
      const buttons = document.querySelectorAll('#filter-bar .filter-btn');
      const rows = document.querySelectorAll('#comp-table tbody tr');
      buttons.forEach(btn => {{
        btn.addEventListener('click', () => {{
          buttons.forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          const f = btn.dataset.filter;
          rows.forEach(row => {{
            const st = row.dataset.status;
            const ch = row.dataset.changed === 'true';
            let show = true;
            if (f === 'FAIL') show = (st === 'REGRESSION' || st === 'MISSING' || st === 'SIZE_MISMATCH');
            else if (f === 'CHANGED') show = ch || st !== 'PASS';
            else if (f === 'NEW') show = (st === 'NEW');
            else if (f === 'PASS') show = (st === 'PASS');
            row.style.display = show ? '' : 'none';
          }});
        }});
      }});

      document.querySelectorAll('table.sortable th').forEach((th, colIdx) => {{
        let asc = true;
        th.addEventListener('click', () => {{
          const tbody = th.closest('table').querySelector('tbody');
          const trs = Array.from(tbody.querySelectorAll('tr'));
          trs.sort((a, b) => {{
            const ta = a.children[colIdx].textContent.trim().replace(/%$/, '');
            const tb = b.children[colIdx].textContent.trim().replace(/%$/, '');
            const na = parseFloat(ta), nb = parseFloat(tb);
            if (!Number.isNaN(na) && !Number.isNaN(nb)) return asc ? na - nb : nb - na;
            return asc ? ta.localeCompare(tb) : tb.localeCompare(ta);
          }});
          asc = !asc;
          trs.forEach(tr => tbody.appendChild(tr));
        }});
      }});
    }})();
  </script>
</body>
</html>
"""


def render_github_summary(summary: dict[str, Any]) -> str:
    """Render a concise GitHub-Flavored Markdown summary for ``$GITHUB_STEP_SUMMARY``."""
    counts = summary["counts"]
    thresholds = summary["thresholds"]
    status = summary["status"]
    icon = "✅" if status == "PASS" else "❌"
    fail_total = counts["regression"] + counts["missing"] + counts["size_mismatch"]

    base_manifest = summary.get("baseline_manifest") or {}
    cand_manifest = summary.get("candidate_manifest") or {}
    base_sha = str(base_manifest.get("git_sha", "unknown"))[:12]
    cand_sha = str(cand_manifest.get("git_sha", "unknown"))[:12]

    lines: list[str] = [
        f"## {icon} Visual Regression Report ({status})",
        "",
        f"- **Baseline:** `{base_sha}` → **Candidate:** `{cand_sha}`",
        (
            f"- **Thresholds:** SSIM ≥ `{thresholds['min_ssim']}`, "
            f"RMS ≤ `{thresholds['max_rms']}`, "
            f"Changed ≤ `{thresholds['max_changed_pct']}%`, "
            f"Cross-backend SSIM ≥ `{thresholds['cross_min_ssim']}`"
        ),
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Pass | {counts['pass']} |",
        f"| Regression | {counts['regression']} |",
        f"| Missing | {counts['missing']} |",
        f"| Size Mismatch | {counts['size_mismatch']} |",
        f"| New | {counts['new']} |",
    ]
    if counts["cross_total"] > 0:
        lines.append(
            f"| Cross-Backend Pass / Total | {counts['cross_pass']} / {counts['cross_total']} |"
        )
    if counts.get("errors", 0) > 0:
        lines.append(f"| Validation Errors | {counts['errors']} |")
    lines.append("")

    errors = summary.get("errors") or []
    if errors:
        lines.extend(["### Validation Errors", ""])
        for err in errors:
            lines.append(
                f"- **`{err.get('code', 'error')}`**: {err.get('message', '')}"
            )
        lines.append("")

    notable = [
        c
        for c in summary["comparisons"]
        if c["status"] != "PASS" or (c["max_diff"] is not None and c["max_diff"] > 0)
    ]
    if notable:
        lines.extend(
            [
                "### Branch vs Baseline Findings",
                "",
                "| Status | Suite | Backend | SSIM | RMS | MAE | Max Δ | % Changed |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in notable[:50]:
            lines.append(
                f"| `{item['status']}` | `{item['suite']}` | `{item['backend']}` "
                f"| {_fmt_float(item['ssim'], 6)} | {_fmt_float(item['rms'], 3)} "
                f"| {_fmt_float(item['mae'], 3)} "
                f"| {item['max_diff'] if item['max_diff'] is not None else '—'} "
                f"| {_fmt_float(item['pct_changed'], 3)}% |"
            )
        if len(notable) > 50:
            lines.append(f"\n_… and {len(notable) - 50} more entries in `index.html`._")
        lines.append("")
    elif fail_total == 0:
        lines.append("All baseline snapshots matched with zero regressions.\n")

    cross = summary.get("cross_backend", [])
    if cross:
        lines.extend(
            [
                "### Cross-Backend Consistency",
                "",
                "| Status | Suite | Pair | SSIM | RMS | % Changed |",
                "| --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for item in cross[:50]:
            pair = f"{item['target_backend']} vs {item['reference_backend']}"
            lines.append(
                f"| `{item['status']}` | `{item['suite']}` | `{pair}` "
                f"| {_fmt_float(item['ssim'], 6)} | {_fmt_float(item['rms'], 3)} "
                f"| {_fmt_float(item['pct_changed'], 3)}% |"
            )
        lines.append("")

    lines.append(
        "Inspect side-by-side amplified diffs in the **`visual-diff-report`** workflow artifact (`index.html`).\n"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------


def enrich_manifest(
    out_dir: Path,
    *,
    dpi: float,
    repo_root: Path,
) -> dict[str, Any]:
    """Enrich ``<out_dir>/manifest.json`` with ``git_sha``, sorted ``backends``, and ``sha256``."""
    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    snapshots = discover_snapshots(out_dir)
    discovered_backends = {backend for _, backend in snapshots}
    discovered_suites = sorted({suite for suite, _ in snapshots})

    existing_backends = set(manifest.get("backends", []))
    all_backends = sorted(existing_backends | discovered_backends)

    sha_map = {
        path.name: sha256_file(path)
        for _, path in sorted(snapshots.items(), key=lambda kv: kv[1].name)
    }

    manifest["git_sha"] = git_rev_parse(repo_root, "HEAD")
    manifest.setdefault("dpi", dpi)
    manifest["backends"] = all_backends
    if not manifest.get("suites"):
        manifest["suites"] = discovered_suites
    manifest["sha256"] = sha_map

    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def rasterize_manifest_pdfs(
    work_dir: Path,
    manifest: dict[str, Any],
    *,
    dpi: float,
    keep_pdf: bool = False,
) -> dict[str, Any]:
    """Rasterize only PDF files listed in ``manifest['suites'][name]['files']['pdf']``.

    Updates ``manifest['suites'][name]['files']['pdf']`` to ``<suite>__pdf.png``
    and removes only manifest-owned ``.pdf`` files unless ``keep_pdf`` is True.
    """
    suites = manifest.get("suites")
    if not isinstance(suites, dict):
        return manifest

    for suite_name, suite_info in sorted(suites.items()):
        if not isinstance(suite_info, dict):
            continue
        files = suite_info.get("files")
        if not isinstance(files, dict):
            continue
        pdf_rel = files.get("pdf")
        if not isinstance(pdf_rel, str) or not pdf_rel.lower().endswith(".pdf"):
            continue

        pdf_path = work_dir / pdf_rel
        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"Manifest listed PDF {pdf_rel!r} for suite {suite_name!r}, "
                f"but {pdf_path} does not exist."
            )

        out_png_name = f"{suite_name}__pdf.png"
        out_png = work_dir / out_png_name
        ref_rel = files.get("svg_cpu")
        ref_png = (
            work_dir / ref_rel
            if isinstance(ref_rel, str)
            else work_dir / f"{suite_name}__svg_cpu.png"
        )
        rasterize_pdf(
            pdf_path,
            out_png,
            dpi=dpi,
            ref_png=ref_png if ref_png.is_file() else None,
        )
        files["pdf"] = out_png_name
        bytes_map = suite_info.get("bytes")
        if isinstance(bytes_map, dict):
            bytes_map["pdf"] = out_png.stat().st_size
        if not keep_pdf:
            pdf_path.unlink()

    return manifest


def filter_snapshot_dir(
    directory: Path,
    *,
    only: str | None = None,
    skip_wgpu: bool = False,
    skip_pdf: bool = False,
) -> None:
    """Filter snapshot PNGs and ``manifest.json`` in ``directory`` symmetrically.

    Removes PNGs and manifest entries outside ``only`` (comma-separated suite
    names) or matching skipped backends (``wgpu`` / ``pdf``).
    """
    only_suites: set[str] | None = None
    if only:
        parsed = {item.strip() for item in only.split(",") if item.strip()}
        if parsed:
            only_suites = parsed

    skipped_backends: set[str] = set()
    if skip_wgpu:
        skipped_backends.add("wgpu")
    if skip_pdf:
        skipped_backends.add("pdf")

    if only_suites is None and not skipped_backends:
        return

    removed_filenames: set[str] = set()
    for (suite, backend), path in list(discover_snapshots(directory).items()):
        keep_suite = only_suites is None or suite in only_suites
        keep_backend = backend not in skipped_backends
        if not (keep_suite and keep_backend):
            path.unlink(missing_ok=True)
            removed_filenames.add(path.name)

    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(manifest, dict):
        return

    if isinstance(manifest.get("backends"), list):
        manifest["backends"] = [
            b for b in manifest["backends"] if b not in skipped_backends
        ]

    suites = manifest.get("suites")
    if isinstance(suites, dict):
        filtered_suites: dict[str, Any] = {}
        for suite_name, suite_info in suites.items():
            if only_suites is not None and suite_name not in only_suites:
                continue
            if isinstance(suite_info, dict):
                updated_info = dict(suite_info)
                for map_key in ("files", "bytes", "render_ms"):
                    sub = updated_info.get(map_key)
                    if isinstance(sub, dict):
                        updated_info[map_key] = {
                            k: v for k, v in sub.items() if k not in skipped_backends
                        }
                filtered_suites[suite_name] = updated_info
            else:
                filtered_suites[suite_name] = suite_info
        manifest["suites"] = filtered_suites
    elif isinstance(suites, list) and only_suites is not None:
        manifest["suites"] = [s for s in suites if s in only_suites]

    if isinstance(manifest.get("sha256"), dict):
        remaining_names = {p.name for p in discover_snapshots(directory).values()}
        manifest["sha256"] = {
            fname: digest
            for fname, digest in manifest["sha256"].items()
            if fname in remaining_names and fname not in removed_filenames
        }

    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _validate_snapshot_manifest(
    snapshot_dir: Path,
    manifest: dict[str, Any] | None,
    snaps: dict[tuple[str, str], Path],
    *,
    role: str = "baseline",
) -> list[dict[str, str]]:
    """Verify that every suite/backend file listed in ``manifest.json`` exists on disk."""
    label = role.capitalize()
    manifest_path = snapshot_dir / "manifest.json"
    if manifest is None:
        if manifest_path.is_file():
            return [
                {
                    "code": f"invalid_{role}_manifest",
                    "message": f"{label} manifest {manifest_path} could not be parsed as JSON.",
                }
            ]
        return []

    errors: list[dict[str, str]] = []
    seen_missing: set[str] = set()

    suites = manifest.get("suites")
    backends = manifest.get("backends")

    if isinstance(suites, dict):
        for suite_name, suite_info in sorted(suites.items()):
            if isinstance(suite_info, dict) and isinstance(
                suite_info.get("files"), dict
            ):
                for backend, filename in sorted(suite_info["files"].items()):
                    if (
                        isinstance(filename, str)
                        and filename not in seen_missing
                        and not (snapshot_dir / filename).is_file()
                    ):
                        seen_missing.add(filename)
                        errors.append(
                            {
                                "code": f"missing_{role}_manifest_file",
                                "message": (
                                    f"{label} manifest lists {suite_name} ({backend}: {filename}), "
                                    f"but the file is missing in {snapshot_dir}."
                                ),
                            }
                        )
            if isinstance(backends, list):
                for backend in backends:
                    if isinstance(backend, str) and (suite_name, backend) not in snaps:
                        expected = f"{suite_name}__{backend}.png"
                        if expected not in seen_missing:
                            seen_missing.add(expected)
                            errors.append(
                                {
                                    "code": f"missing_{role}_manifest_file",
                                    "message": (
                                        f"{label} manifest lists {suite_name} ({backend}), "
                                        f"but {expected} is missing in {snapshot_dir}."
                                    ),
                                }
                            )
    elif isinstance(suites, list) and isinstance(backends, list):
        for suite_name in suites:
            if not isinstance(suite_name, str):
                continue
            for backend in backends:
                if isinstance(backend, str) and (suite_name, backend) not in snaps:
                    expected = f"{suite_name}__{backend}.png"
                    if expected not in seen_missing:
                        seen_missing.add(expected)
                        errors.append(
                            {
                                "code": f"missing_{role}_manifest_file",
                                "message": (
                                    f"{label} manifest lists {suite_name} ({backend}), "
                                    f"but {expected} is missing in {snapshot_dir}."
                                ),
                            }
                        )

    sha_map = manifest.get("sha256")
    if isinstance(sha_map, dict):
        for filename in sorted(sha_map):
            if (
                isinstance(filename, str)
                and filename not in seen_missing
                and not (snapshot_dir / filename).is_file()
            ):
                seen_missing.add(filename)
                errors.append(
                    {
                        "code": f"missing_{role}_manifest_file",
                        "message": (
                            f"{label} manifest sha256 lists {filename!r}, "
                            f"but the file is missing in {snapshot_dir}."
                        ),
                    }
                )

    return errors


def _validate_baseline_manifest(
    baseline_dir: Path,
    manifest: dict[str, Any] | None,
    base_snaps: dict[tuple[str, str], Path],
) -> list[dict[str, str]]:
    """Backwards-compatible wrapper validating baseline ``manifest.json``."""
    return _validate_snapshot_manifest(
        baseline_dir, manifest, base_snaps, role="baseline"
    )


def _clean_previous_owned_report_files(report_dir: Path) -> None:
    """Remove only files previously emitted by this tool (recorded in ``summary.json``)."""
    summary_path = report_dir / "summary.json"
    if not summary_path.is_file():
        return
    try:
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(prev, dict):
        return

    owned_rels: list[str] = []
    for section in ("comparisons", "cross_backend"):
        entries = prev.get(section)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            img_rel = entry.get("image")
            if isinstance(img_rel, str):
                owned_rels.append(img_rel)
            ff = entry.get("failure_files")
            if isinstance(ff, dict):
                for val in ff.values():
                    if isinstance(val, str):
                        owned_rels.append(val)

    resolved_root = report_dir.resolve()
    parent_dirs: set[Path] = set()
    for rel in owned_rels:
        candidate = (resolved_root / rel).resolve()
        if resolved_root in candidate.parents and candidate.is_file():
            candidate.unlink(missing_ok=True)
            parent_dirs.add(candidate.parent)

    failures_root = resolved_root / "failures"
    for d in sorted(parent_dirs, key=lambda p: len(p.parts), reverse=True):
        if failures_root in d.parents and d.is_dir():
            try:
                d.rmdir()
            except OSError:
                pass


def run_generate(
    *,
    out_dir: Path,
    dpi: float = DEFAULT_DPI,
    only: str | None = None,
    skip_wgpu: bool = False,
    skip_pdf: bool = False,
    keep_pdf: bool = False,
    repo_root: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``visual_snapshot`` in a clean staging dir, rasterize manifest PDFs, and publish to ``out_dir``."""
    out_dir = out_dir.resolve()
    repo_root = repo_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_env = dict(os.environ if env is None else env)
    run_env.setdefault("PLOTATO_NO_RC", "1")

    with tempfile.TemporaryDirectory(
        prefix=".plotato-stage-", dir=str(out_dir.parent)
    ) as stage_str:
        stage_dir = Path(stage_str)
        cmd = [
            "cargo",
            "run",
            "--release",
            "-p",
            "plotato",
            "--example",
            "visual_snapshot",
            "--",
            "--out-dir",
            str(stage_dir),
            "--dpi",
            f"{dpi:g}",
        ]
        if only:
            cmd.extend(["--only", only])
        if skip_wgpu:
            cmd.append("--skip-wgpu")
        if skip_pdf:
            cmd.append("--skip-pdf")

        subprocess.run(cmd, cwd=str(repo_root), env=run_env, check=True)

        manifest_path = stage_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"visual_snapshot did not produce manifest.json in {stage_dir}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if not skip_pdf:
            rasterize_manifest_pdfs(stage_dir, manifest, dpi=dpi, keep_pdf=keep_pdf)
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=False) + "\n",
                encoding="utf-8",
            )

        enriched = enrich_manifest(stage_dir, dpi=dpi, repo_root=repo_root)

        # Publish only staged files into out_dir so pre-existing unrelated files
        # in out_dir are never touched or deleted.
        for staged_item in sorted(stage_dir.iterdir()):
            if staged_item.is_file():
                shutil.move(str(staged_item), str(out_dir / staged_item.name))

        return enriched


def run_compare(
    *,
    baseline_dir: Path,
    candidate_dir: Path,
    report_dir: Path,
    max_rms: float = DEFAULT_MAX_RMS,
    min_ssim: float = DEFAULT_MIN_SSIM,
    max_changed_pct: float = DEFAULT_MAX_CHANGED_PCT,
    cross_backend: bool = False,
    cross_min_ssim: float = DEFAULT_CROSS_MIN_SSIM,
    allow_empty_baseline: bool = False,
    github_summary: Path | None = None,
) -> dict[str, Any]:
    """Compare baseline and candidate snapshot directories and emit full report artifacts."""
    baseline_dir = baseline_dir.resolve()
    candidate_dir = candidate_dir.resolve()
    report_dir = report_dir.resolve()

    base_snaps = discover_snapshots(baseline_dir)
    cand_snaps = discover_snapshots(candidate_dir)
    baseline_manifest = load_manifest(baseline_dir)
    candidate_manifest = load_manifest(candidate_dir)

    images_dir = report_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    _clean_previous_owned_report_files(report_dir)

    comparisons: list[ComparisonEntry] = []
    all_keys = sorted(set(base_snaps) | set(cand_snaps))

    for suite, backend in all_keys:
        base_path = base_snaps.get((suite, backend))
        cand_path = cand_snaps.get((suite, backend))

        if base_path is None:
            assert cand_path is not None
            cand_img = load_rgb_image(cand_path)
            preview = make_single_preview(cand_img, f"NEW: {suite} ({backend})")
            rel_img = f"images/{suite}__{backend}__new.png"
            preview.save(report_dir / rel_img, format="PNG")
            comparisons.append(
                ComparisonEntry(
                    suite=suite,
                    backend=backend,
                    status="NEW",
                    candidate_size=list(cand_img.size),
                    image=rel_img,
                )
            )
            continue

        if cand_path is None:
            base_img = load_rgb_image(base_path)
            preview = make_single_preview(base_img, f"MISSING: {suite} ({backend})")
            rel_img = f"images/{suite}__{backend}__missing.png"
            preview.save(report_dir / rel_img, format="PNG")
            missing_branch = make_placeholder_image(
                base_img.size,
                f"MISSING IN BRANCH: {suite} ({backend})",
                "Snapshot not generated in candidate directory",
            )
            missing_diff = make_placeholder_image(
                base_img.size,
                f"DIFF UNAVAILABLE: {suite} ({backend})",
                "Candidate snapshot is missing; cannot compute pixel diff",
            )
            failure_files = _save_failure_files(
                report_dir,
                f"failures/{suite}__{backend}",
                original=base_img,
                branch=missing_branch,
                diff=missing_diff,
            )
            comparisons.append(
                ComparisonEntry(
                    suite=suite,
                    backend=backend,
                    status="MISSING",
                    baseline_size=list(base_img.size),
                    image=rel_img,
                    failure_files=failure_files,
                )
            )
            continue

        base_img = load_rgb_image(base_path)
        cand_img = load_rgb_image(cand_path)
        if base_img.size != cand_img.size:
            strip = make_size_mismatch_strip(
                base_img, cand_img, "Baseline", "Candidate"
            )
            rel_img = f"images/{suite}__{backend}__size_mismatch.png"
            strip.save(report_dir / rel_img, format="PNG")
            size_diff = make_size_mismatch_diff_image(base_img, cand_img, amplify=5)
            failure_files = _save_failure_files(
                report_dir,
                f"failures/{suite}__{backend}",
                original=base_img,
                branch=cand_img,
                diff=size_diff,
            )
            comparisons.append(
                ComparisonEntry(
                    suite=suite,
                    backend=backend,
                    status="SIZE_MISMATCH",
                    baseline_size=list(base_img.size),
                    candidate_size=list(cand_img.size),
                    image=rel_img,
                    failure_files=failure_files,
                )
            )
            continue

        metrics = compute_metrics(
            image_to_rgb_array(base_img),
            image_to_rgb_array(cand_img),
        )
        passed = (
            metrics.rms <= max_rms
            and metrics.ssim >= min_ssim
            and metrics.pct_changed <= max_changed_pct
        )
        status = "PASS" if passed else "REGRESSION"

        rel_img: str | None = None
        failure_files_entry: dict[str, str] | None = None
        if status == "REGRESSION" or metrics.max_diff > 0:
            strip = make_diff_strip(base_img, cand_img, "Baseline", "Candidate")
            rel_img = f"images/{suite}__{backend}__diff.png"
            strip.save(report_dir / rel_img, format="PNG")
        if status == "REGRESSION":
            diff_img = make_amplified_diff_image(base_img, cand_img, amplify=5)
            failure_files_entry = _save_failure_files(
                report_dir,
                f"failures/{suite}__{backend}",
                original=base_img,
                branch=cand_img,
                diff=diff_img,
            )

        comparisons.append(
            ComparisonEntry(
                suite=suite,
                backend=backend,
                status=status,
                baseline_size=list(base_img.size),
                candidate_size=list(cand_img.size),
                ssim=metrics.ssim,
                rms=metrics.rms,
                mae=metrics.mae,
                max_diff=metrics.max_diff,
                pct_changed=metrics.pct_changed,
                image=rel_img,
                failure_files=failure_files_entry,
            )
        )

    cross_entries: list[CrossBackendEntry] = []
    if cross_backend:
        by_suite: dict[str, dict[str, Path]] = {}
        for (suite, backend), path in cand_snaps.items():
            by_suite.setdefault(suite, {})[backend] = path

        for suite in sorted(by_suite):
            backends = by_suite[suite]
            ref_path = backends.get("svg_cpu")
            if ref_path is None:
                continue
            ref_img = load_rgb_image(ref_path)
            ref_arr = image_to_rgb_array(ref_img)

            for target_backend in ("wgpu", "pdf"):
                target_path = backends.get(target_backend)
                if target_path is None:
                    continue
                target_img = load_rgb_image(target_path)
                if ref_img.size != target_img.size:
                    strip = make_size_mismatch_strip(
                        ref_img, target_img, "svg_cpu", target_backend
                    )
                    rel_img = f"images/cross__{suite}__{target_backend}_vs_svg_cpu.png"
                    strip.save(report_dir / rel_img, format="PNG")
                    cross_size_diff = make_size_mismatch_diff_image(
                        ref_img, target_img, amplify=5
                    )
                    cross_failure_files = _save_failure_files(
                        report_dir,
                        f"failures/cross__{suite}__{target_backend}_vs_svg_cpu",
                        original=ref_img,
                        branch=target_img,
                        diff=cross_size_diff,
                    )
                    cross_entries.append(
                        CrossBackendEntry(
                            suite=suite,
                            reference_backend="svg_cpu",
                            target_backend=target_backend,
                            status="SIZE_MISMATCH",
                            reference_size=list(ref_img.size),
                            target_size=list(target_img.size),
                            image=rel_img,
                            failure_files=cross_failure_files,
                        )
                    )
                    continue

                metrics = compute_metrics(ref_arr, image_to_rgb_array(target_img))
                status = "PASS" if metrics.ssim >= cross_min_ssim else "REGRESSION"
                strip = make_diff_strip(ref_img, target_img, "svg_cpu", target_backend)
                rel_img = f"images/cross__{suite}__{target_backend}_vs_svg_cpu.png"
                strip.save(report_dir / rel_img, format="PNG")
                cross_failure_files_entry: dict[str, str] | None = None
                if status == "REGRESSION":
                    diff_img = make_amplified_diff_image(ref_img, target_img, amplify=5)
                    cross_failure_files_entry = _save_failure_files(
                        report_dir,
                        f"failures/cross__{suite}__{target_backend}_vs_svg_cpu",
                        original=ref_img,
                        branch=target_img,
                        diff=diff_img,
                    )
                cross_entries.append(
                    CrossBackendEntry(
                        suite=suite,
                        reference_backend="svg_cpu",
                        target_backend=target_backend,
                        status=status,
                        reference_size=list(ref_img.size),
                        target_size=list(target_img.size),
                        ssim=metrics.ssim,
                        rms=metrics.rms,
                        mae=metrics.mae,
                        max_diff=metrics.max_diff,
                        pct_changed=metrics.pct_changed,
                        image=rel_img,
                        failure_files=cross_failure_files_entry,
                    )
                )

    errors: list[dict[str, str]] = []
    if not base_snaps and not allow_empty_baseline:
        errors.append(
            {
                "code": "empty_baseline",
                "message": (
                    f"Baseline directory {baseline_dir} contains zero snapshot PNGs "
                    "(pass --allow-empty-baseline only during explicit bootstrap)."
                ),
            }
        )
    if not cand_snaps:
        errors.append(
            {
                "code": "empty_candidate",
                "message": (
                    f"Candidate directory {candidate_dir} contains zero snapshot PNGs."
                ),
            }
        )
    if cross_backend and not cross_entries:
        errors.append(
            {
                "code": "empty_cross_backend",
                "message": (
                    "Cross-backend comparison was enabled, but zero cross-backend pairs "
                    "were compared (expected svg_cpu alongside wgpu and/or pdf snapshots)."
                ),
            }
        )
    errors.extend(
        _validate_snapshot_manifest(
            baseline_dir, baseline_manifest, base_snaps, role="baseline"
        )
    )
    errors.extend(
        _validate_snapshot_manifest(
            candidate_dir, candidate_manifest, cand_snaps, role="candidate"
        )
    )

    counts = {
        "total": len(comparisons),
        "pass": sum(1 for c in comparisons if c.status == "PASS"),
        "regression": sum(1 for c in comparisons if c.status == "REGRESSION"),
        "missing": sum(1 for c in comparisons if c.status == "MISSING"),
        "size_mismatch": sum(1 for c in comparisons if c.status == "SIZE_MISMATCH"),
        "new": sum(1 for c in comparisons if c.status == "NEW"),
        "cross_total": len(cross_entries),
        "cross_pass": sum(1 for c in cross_entries if c.status == "PASS"),
        "cross_fail": sum(1 for c in cross_entries if c.status != "PASS"),
        "cross_size_mismatch": sum(
            1 for c in cross_entries if c.status == "SIZE_MISMATCH"
        ),
        "errors": len(errors),
    }
    structural_failed = (
        counts["missing"] > 0
        or counts["size_mismatch"] > 0
        or counts["cross_size_mismatch"] > 0
        or counts["errors"] > 0
    )
    visual_failed = (
        counts["regression"] > 0
        or (counts["cross_fail"] - counts["cross_size_mismatch"]) > 0
    )
    failed = structural_failed or visual_failed

    summary: dict[str, Any] = {
        "status": "FAIL" if failed else "PASS",
        "failed": failed,
        "structural_failed": structural_failed,
        "visual_failed": visual_failed,
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "baseline_manifest": baseline_manifest,
        "candidate_manifest": candidate_manifest,
        "thresholds": {
            "max_rms": max_rms,
            "min_ssim": min_ssim,
            "max_changed_pct": max_changed_pct,
            "cross_min_ssim": cross_min_ssim,
        },
        "counts": counts,
        "errors": errors,
        "comparisons": [asdict(c) for c in comparisons],
        "cross_backend": [asdict(c) for c in cross_entries],
    }

    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    (report_dir / "index.html").write_text(
        render_html_report(summary),
        encoding="utf-8",
    )

    if github_summary is not None:
        github_summary.parent.mkdir(parents=True, exist_ok=True)
        md = render_github_summary(summary)
        with github_summary.open("a", encoding="utf-8") as fh:
            fh.write(md)

    return summary


def _extract_git_archive(repo_root: Path, git_ref: str, dest_dir: Path) -> None:
    """Extract a prebuilt visual-baselines ref into ``dest_dir`` via ``git archive``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "archive", "--format=tar", git_ref],
        cwd=str(repo_root),
        capture_output=True,
        check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        try:
            tf.extractall(path=dest_dir, filter="data")
        except TypeError:  # pragma: no cover - Python < 3.12
            tf.extractall(path=dest_dir)


def _is_prebuilt_baselines_ref(repo_root: Path, git_ref: str) -> bool:
    """Return True if ``<git_ref>:manifest.json`` exists in the git object database."""
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{git_ref}:manifest.json"],
        cwd=str(repo_root),
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def cmd_generate(args: argparse.Namespace) -> int:
    manifest = run_generate(
        out_dir=Path(args.out_dir),
        dpi=args.dpi,
        only=args.only,
        skip_wgpu=args.skip_wgpu,
        skip_pdf=args.skip_pdf,
        keep_pdf=args.keep_pdf,
        repo_root=Path(args.repo_root),
    )
    print(
        f"Generated {len(manifest.get('sha256', {}))} snapshots in {Path(args.out_dir).resolve()} "
        f"(backends={manifest.get('backends', [])}, sha={manifest.get('git_sha', 'unknown')[:12]})"
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    summary = run_compare(
        baseline_dir=Path(args.baseline),
        candidate_dir=Path(args.candidate),
        report_dir=Path(args.report),
        max_rms=args.max_rms,
        min_ssim=args.min_ssim,
        max_changed_pct=args.max_changed_pct,
        cross_backend=args.cross_backend,
        cross_min_ssim=args.cross_min_ssim,
        allow_empty_baseline=args.allow_empty_baseline,
        github_summary=Path(args.github_summary) if args.github_summary else None,
    )
    counts = summary["counts"]
    print(
        f"Visual comparison {summary['status']}: "
        f"pass={counts['pass']} regression={counts['regression']} "
        f"missing={counts['missing']} size_mismatch={counts['size_mismatch']} "
        f"new={counts['new']} errors={counts['errors']} "
        f"cross={counts['cross_pass']}/{counts['cross_total']} "
        f"(report: {Path(args.report).resolve() / 'index.html'})"
    )
    if args.fail_on_regression:
        if summary["structural_failed"]:
            return 1
        if summary["visual_failed"] and not args.allow_visual_diffs:
            return 1
    return 0


def cmd_compare_git(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    base_ref = args.base

    # Fail fast with a clear message if the base ref cannot be resolved.
    verify = subprocess.run(
        ["git", "rev-parse", "--verify", base_ref],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        print(
            f"error: git base ref {base_ref!r} could not be resolved: {verify.stderr.strip()}",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory(prefix="plotato-visual-") as tmp_str:
        tmp = Path(tmp_str)
        baseline_dir = tmp / "baseline"
        candidate_dir = tmp / "candidate"

        if _is_prebuilt_baselines_ref(repo_root, base_ref):
            print(f"Extracting prebuilt baselines from {base_ref} via git archive...")
            _extract_git_archive(repo_root, base_ref, baseline_dir)
            filter_snapshot_dir(
                baseline_dir,
                only=args.only,
                skip_wgpu=args.skip_wgpu,
                skip_pdf=args.skip_pdf,
            )
        else:
            worktree_dir = tmp / "base-worktree"
            print(f"Creating temporary detached worktree for {base_ref}...")
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(worktree_dir), base_ref],
                cwd=str(repo_root),
                check=True,
            )
            try:
                wt_env = dict(os.environ)
                wt_env["CARGO_TARGET_DIR"] = str(
                    repo_root / "target" / "visual-baseline-worktree"
                )
                run_generate(
                    out_dir=baseline_dir,
                    dpi=args.dpi,
                    only=args.only,
                    skip_wgpu=args.skip_wgpu,
                    skip_pdf=args.skip_pdf,
                    keep_pdf=False,
                    repo_root=worktree_dir,
                    env=wt_env,
                )
            finally:
                remove_proc = subprocess.run(
                    ["git", "worktree", "remove", "--force", str(worktree_dir)],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if remove_proc.returncode != 0:
                    shutil.rmtree(worktree_dir, ignore_errors=True)
                    subprocess.run(
                        ["git", "worktree", "prune"],
                        cwd=str(repo_root),
                        check=False,
                    )

        print("Generating candidate snapshots for current working tree...")
        run_generate(
            out_dir=candidate_dir,
            dpi=args.dpi,
            only=args.only,
            skip_wgpu=args.skip_wgpu,
            skip_pdf=args.skip_pdf,
            keep_pdf=False,
            repo_root=repo_root,
        )

        summary = run_compare(
            baseline_dir=baseline_dir,
            candidate_dir=candidate_dir,
            report_dir=Path(args.report),
            max_rms=args.max_rms,
            min_ssim=args.min_ssim,
            max_changed_pct=args.max_changed_pct,
            cross_backend=args.cross_backend,
            cross_min_ssim=args.cross_min_ssim,
            github_summary=Path(args.github_summary) if args.github_summary else None,
        )

    counts = summary["counts"]
    print(
        f"Git visual comparison vs {base_ref}: {summary['status']} "
        f"(pass={counts['pass']} regression={counts['regression']} "
        f"missing={counts['missing']} size_mismatch={counts['size_mismatch']} "
        f"new={counts['new']} errors={counts['errors']} "
        f"cross={counts['cross_pass']}/{counts['cross_total']}, "
        f"report: {Path(args.report).resolve() / 'index.html'})"
    )
    if args.fail_on_regression:
        if summary["structural_failed"]:
            return 1
        if summary["visual_failed"] and not args.allow_visual_diffs:
            return 1
    return 0


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------


def _add_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-rms",
        type=float,
        default=DEFAULT_MAX_RMS,
        help=f"Maximum allowed RGB RMS error in [0, 255] (default: {DEFAULT_MAX_RMS}).",
    )
    parser.add_argument(
        "--min-ssim",
        type=float,
        default=DEFAULT_MIN_SSIM,
        help=f"Minimum allowed Wang et al. 2004 luminance SSIM (default: {DEFAULT_MIN_SSIM}).",
    )
    parser.add_argument(
        "--max-changed-pct",
        type=float,
        default=DEFAULT_MAX_CHANGED_PCT,
        help=(
            f"Maximum allowed percentage of pixels with max channel diff > {CHANGED_PIXEL_THRESHOLD} "
            f"(default: {DEFAULT_MAX_CHANGED_PCT})."
        ),
    )
    parser.add_argument(
        "--cross-min-ssim",
        type=float,
        default=DEFAULT_CROSS_MIN_SSIM,
        help=f"Minimum SSIM for cross-backend checks (default: {DEFAULT_CROSS_MIN_SSIM}).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visual_regression.py",
        description="Plotato visual regression baseline generator & diff reporter.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: generate
    p_gen = subparsers.add_parser(
        "generate",
        help="Generate visual snapshot PNGs and enrich manifest.json.",
    )
    p_gen.add_argument("--out-dir", required=True, help="Output directory for PNGs.")
    p_gen.add_argument(
        "--dpi",
        type=float,
        default=DEFAULT_DPI,
        help=f"Render DPI (default: {DEFAULT_DPI}).",
    )
    p_gen.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated list of suite names to generate.",
    )
    p_gen.add_argument(
        "--skip-wgpu",
        action="store_true",
        help="Skip wgpu GPU/software backend rendering.",
    )
    p_gen.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Skip PDF export and rasterization.",
    )
    p_gen.add_argument(
        "--keep-pdf",
        action="store_true",
        help="Keep raw .pdf files after rasterizing them to __pdf.png.",
    )
    p_gen.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help="Repository root containing Cargo.toml.",
    )
    p_gen.set_defaults(func=cmd_generate)

    # Subcommand 2: compare
    p_cmp = subparsers.add_parser(
        "compare",
        help="Compare baseline vs candidate snapshot directories and build HTML report.",
    )
    p_cmp.add_argument("--baseline", required=True, help="Baseline snapshot directory.")
    p_cmp.add_argument(
        "--candidate", required=True, help="Candidate snapshot directory."
    )
    p_cmp.add_argument(
        "--report", required=True, help="Output directory for HTML/JSON diff report."
    )
    _add_threshold_args(p_cmp)
    p_cmp.add_argument(
        "--cross-backend",
        action="store_true",
        help="Also compare wgpu vs svg_cpu and pdf vs svg_cpu within --candidate.",
    )
    p_cmp.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any regression, missing image, size mismatch, or cross-backend failure occurs.",
    )
    p_cmp.add_argument(
        "--allow-empty-baseline",
        action="store_true",
        help="Explicitly allow an empty baseline directory (bootstrap PRs only).",
    )
    p_cmp.add_argument(
        "--allow-visual-diffs",
        action="store_true",
        help="Waive visual SSIM/RMS regressions while still failing on structural/manifest errors.",
    )
    p_cmp.add_argument(
        "--github-summary",
        default=None,
        help="Optional Markdown file path to append a GitHub Actions step summary.",
    )
    p_cmp.set_defaults(func=cmd_compare)

    # Subcommand 3: compare-git
    p_git = subparsers.add_parser(
        "compare-git",
        help="Compare current working tree against a git ref or prebuilt visual-baselines ref.",
    )
    p_git.add_argument(
        "--base",
        default="main",
        help="Base git ref (e.g. main, HEAD~1, or origin/visual-baselines).",
    )
    p_git.add_argument(
        "--report",
        default="target/visual-report",
        help="Output directory for HTML/JSON diff report (default: target/visual-report).",
    )
    p_git.add_argument(
        "--dpi",
        type=float,
        default=DEFAULT_DPI,
        help=f"Render DPI (default: {DEFAULT_DPI}).",
    )
    p_git.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated list of suite names to generate.",
    )
    p_git.add_argument(
        "--skip-wgpu",
        action="store_true",
        help="Skip wgpu backend rendering.",
    )
    p_git.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Skip PDF export and rasterization.",
    )
    p_git.add_argument(
        "--cross-backend",
        action="store_true",
        help="Also compare wgpu vs svg_cpu and pdf vs svg_cpu within candidate.",
    )
    p_git.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 on any regression or failure.",
    )
    p_git.add_argument(
        "--allow-visual-diffs",
        action="store_true",
        help="Waive visual SSIM/RMS regressions while still failing on structural/manifest errors.",
    )
    p_git.add_argument(
        "--github-summary",
        default=None,
        help="Optional Markdown file path to append a GitHub Actions step summary.",
    )
    p_git.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help="Repository root containing .git and Cargo.toml.",
    )
    _add_threshold_args(p_git)
    p_git.set_defaults(func=cmd_compare_git)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
