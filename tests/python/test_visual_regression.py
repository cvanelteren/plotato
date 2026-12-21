"""Unit tests for scripts/visual_regression.py using synthetic RGB PNGs."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "visual_regression.py"


def _load_visual_regression_module() -> Any:
    spec = importlib.util.spec_from_file_location("visual_regression", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["visual_regression"] = module
    spec.loader.exec_module(module)
    return module


vr = _load_visual_regression_module()


def _make_synthetic_plot(
    width: int = 160,
    height: int = 120,
    *,
    line_shift: int = 0,
    patch: tuple[int, int, int, int, tuple[int, int, int]] | None = None,
    bg: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Create a deterministic synthetic RGB plot-like image."""
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    # Axes frame
    draw.rectangle((16, 12, width - 16, height - 18), outline=(30, 41, 59), width=2)
    # Grid lines
    for y in range(30, height - 20, 20):
        draw.line((18, y, width - 18, y), fill=(226, 232, 240), width=1)
    # Data curve
    pts = [
        (
            20 + int((width - 40) * t / 20.0),
            int(height / 2 + 25 * np.sin(t * 0.45)) + line_shift,
        )
        for t in range(21)
    ]
    draw.line(pts, fill=(37, 99, 235), width=2)
    if patch is not None:
        x0, y0, x1, y1, color = patch
        draw.rectangle((x0, y0, x1, y1), fill=color)
    return img


def _save_png(img: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def test_identical_images_pass_and_exact_metrics(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    img = _make_synthetic_plot()
    _save_png(img, base_dir / "line_basic__svg_cpu.png")
    _save_png(img, cand_dir / "line_basic__svg_cpu.png")

    arr = vr.image_to_rgb_array(img)
    metrics_default = vr.compute_metrics(arr, arr)
    metrics_numpy = vr.compute_metrics(arr, arr, force_numpy=True)
    assert metrics_default.ssim == 1.0
    assert metrics_default.rms == 0.0
    assert metrics_default.mae == 0.0
    assert metrics_default.max_diff == 0
    assert metrics_default.pct_changed == 0.0
    assert metrics_numpy == metrics_default

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc == 0

    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["failed"] is False
    assert summary["counts"]["pass"] == 1
    assert summary["counts"]["regression"] == 0
    entry = summary["comparisons"][0]
    assert entry["status"] == "PASS"
    assert entry["ssim"] == 1.0
    assert entry["rms"] == 0.0
    assert entry["pct_changed"] == 0.0
    assert entry["image"] is None
    assert (report_dir / "index.html").is_file()


def test_scipy_and_numpy_gaussian_ssim_agree() -> None:
    img_a = vr.image_to_rgb_array(_make_synthetic_plot(line_shift=0))
    img_b = vr.image_to_rgb_array(
        _make_synthetic_plot(line_shift=4, patch=(40, 30, 64, 54, (220, 38, 38)))
    )
    ssim_default = vr.compute_ssim(img_a, img_b, force_numpy=False)
    ssim_numpy = vr.compute_ssim(img_a, img_b, force_numpy=True)
    assert abs(ssim_default - ssim_numpy) < 1e-12
    assert 0.0 < ssim_numpy < 0.99


def test_synthetic_regression_fails_and_generates_diff_report(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    base_img = _make_synthetic_plot(line_shift=0)
    cand_img = _make_synthetic_plot(
        line_shift=6,
        patch=(50, 40, 74, 64, (239, 68, 68)),
    )
    _save_png(base_img, base_dir / "scatter_grid__svg_cpu.png")
    _save_png(cand_img, cand_dir / "scatter_grid__svg_cpu.png")

    # Without --fail-on-regression, exit code is 0 while status is FAIL
    rc_nofail = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
        ]
    )
    assert rc_nofail == 0

    # With --fail-on-regression, exit code is 1
    rc_fail = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc_fail == 1

    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "FAIL"
    assert summary["failed"] is True
    assert summary["counts"]["regression"] == 1
    entry = summary["comparisons"][0]
    assert entry["status"] == "REGRESSION"
    assert entry["rms"] > 1.5
    assert entry["ssim"] < 0.998
    assert entry["pct_changed"] > 0.2
    assert entry["image"] is not None

    diff_png = report_dir / entry["image"]
    assert diff_png.is_file()
    with Image.open(diff_png) as strip:
        # 3-panel strip must be wider than 3 * single image width
        assert strip.width >= 3 * base_img.width
        assert strip.height > base_img.height

    html_text = (report_dir / "index.html").read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "scatter_grid" in html_text
    assert "REGRESSION" in html_text
    assert entry["image"] in html_text


def test_dimension_mismatch_fails(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    _save_png(_make_synthetic_plot(160, 120), base_dir / "heatmap__wgpu.png")
    _save_png(_make_synthetic_plot(180, 120), cand_dir / "heatmap__wgpu.png")

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc == 1

    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "FAIL"
    assert summary["counts"]["size_mismatch"] == 1
    entry = summary["comparisons"][0]
    assert entry["status"] == "SIZE_MISMATCH"
    assert entry["baseline_size"] == [160, 120]
    assert entry["candidate_size"] == [180, 120]
    assert entry["image"] is not None
    assert (report_dir / entry["image"]).is_file()


def test_missing_candidate_fails_and_new_suite_is_non_failing(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    img = _make_synthetic_plot()
    _save_png(img, base_dir / "kept_suite__svg_cpu.png")
    _save_png(img, cand_dir / "kept_suite__svg_cpu.png")
    _save_png(img, cand_dir / "brand_new_suite__svg_cpu.png")

    # Only NEW added -> non-failing even with --fail-on-regression
    rc_new_only = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc_new_only == 0
    summary_new = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_new["status"] == "PASS"
    assert summary_new["counts"]["pass"] == 1
    assert summary_new["counts"]["new"] == 1
    new_entry = next(
        c for c in summary_new["comparisons"] if c["suite"] == "brand_new_suite"
    )
    assert new_entry["status"] == "NEW"
    assert new_entry["image"] is not None
    assert (report_dir / new_entry["image"]).is_file()

    # Now add a baseline image that is missing in candidate -> FAIL
    _save_png(img, base_dir / "deleted_suite__svg_cpu.png")
    rc_missing = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc_missing == 1
    summary_missing = json.loads(
        (report_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary_missing["status"] == "FAIL"
    assert summary_missing["counts"]["missing"] == 1
    missing_entry = next(
        c for c in summary_missing["comparisons"] if c["suite"] == "deleted_suite"
    )
    assert missing_entry["status"] == "MISSING"


def test_cross_backend_pass_and_blank_or_inverted_fail(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_pass = tmp_path / "report_pass"
    report_fail = tmp_path / "report_fail"

    svg_img = _make_synthetic_plot()
    # Closely matching wgpu & pdf renders (tiny 1-level AA jitter)
    svg_arr = vr.image_to_rgb_array(svg_img)
    wgpu_arr = np.clip(svg_arr.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    pdf_arr = np.clip(svg_arr.astype(np.int16) - 1, 0, 255).astype(np.uint8)

    for directory in (base_dir, cand_dir):
        _save_png(svg_img, directory / "multi_backend__svg_cpu.png")
        _save_png(
            Image.fromarray(wgpu_arr, mode="RGB"),
            directory / "multi_backend__wgpu.png",
        )
        _save_png(
            Image.fromarray(pdf_arr, mode="RGB"),
            directory / "multi_backend__pdf.png",
        )

    rc_pass = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_pass),
            "--cross-backend",
            "--fail-on-regression",
        ]
    )
    assert rc_pass == 0
    summary_pass = json.loads(
        (report_pass / "summary.json").read_text(encoding="utf-8")
    )
    assert summary_pass["counts"]["cross_total"] == 2
    assert summary_pass["counts"]["cross_pass"] == 2
    assert summary_pass["counts"]["cross_fail"] == 0
    for item in summary_pass["cross_backend"]:
        assert item["status"] == "PASS"
        assert item["ssim"] > 0.99
        assert (report_pass / item["image"]).is_file()

    # Now make wgpu render inverted and pdf render blank in candidate (and baseline so only cross-backend fails)
    inverted_img = Image.fromarray(255 - svg_arr, mode="RGB")
    blank_img = Image.new("RGB", svg_img.size, (0, 0, 0))
    for directory in (base_dir, cand_dir):
        _save_png(inverted_img, directory / "multi_backend__wgpu.png")
        _save_png(blank_img, directory / "multi_backend__pdf.png")

    rc_fail = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_fail),
            "--cross-backend",
            "--fail-on-regression",
        ]
    )
    assert rc_fail == 1
    summary_fail = json.loads(
        (report_fail / "summary.json").read_text(encoding="utf-8")
    )
    assert summary_fail["status"] == "FAIL"
    assert summary_fail["counts"]["pass"] == 3  # branch-vs-baseline matched
    assert summary_fail["counts"]["cross_fail"] == 2  # both wgpu & pdf failed cross
    for item in summary_fail["cross_backend"]:
        assert item["status"] == "REGRESSION"
        assert item["ssim"] < 0.80


def test_github_summary_markdown_generation(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"
    gh_summary = tmp_path / "step_summary.md"

    base_dir.mkdir()
    cand_dir.mkdir()
    (base_dir / "manifest.json").write_text(
        json.dumps({"git_sha": "abcdef1234567890", "dpi": 96.0}), encoding="utf-8"
    )
    (cand_dir / "manifest.json").write_text(
        json.dumps({"git_sha": "fedcba0987654321", "dpi": 96.0}), encoding="utf-8"
    )

    base_img = _make_synthetic_plot()
    reg_img = _make_synthetic_plot(patch=(30, 30, 60, 60, (220, 38, 38)))
    _save_png(base_img, base_dir / "bars__svg_cpu.png")
    _save_png(reg_img, cand_dir / "bars__svg_cpu.png")
    _save_png(base_img, cand_dir / "bars__wgpu.png")

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--cross-backend",
            "--github-summary",
            str(gh_summary),
        ]
    )
    assert rc == 0
    md = gh_summary.read_text(encoding="utf-8")
    assert "## ❌ Visual Regression Report (FAIL)" in md
    assert "`abcdef123456`" in md
    assert "`fedcba098765`" in md
    assert "### Branch vs Baseline Findings" in md
    assert "`REGRESSION`" in md
    assert "`bars`" in md
    assert "### Cross-Backend Consistency" in md
    assert "`wgpu vs svg_cpu`" in md
    assert "visual-diff-report" in md


@pytest.mark.parametrize(
    ("src_size", "target_size", "expected_size"),
    [
        ((100, 80), (100, 80), (100, 80)),
        ((102, 81), (100, 80), (100, 80)),  # center-crop within <= 2px
        ((99, 78), (100, 80), (100, 80)),  # edge-pad within <= 2px
        ((105, 80), (100, 80), (105, 80)),  # delta > 2px left untouched
    ],
)
def test_align_image_size_for_pdf_rounding(
    src_size: tuple[int, int],
    target_size: tuple[int, int],
    expected_size: tuple[int, int],
) -> None:
    img = Image.new("RGB", src_size, (255, 255, 255))
    aligned = vr.align_image_size(img, target_size, max_delta=2)
    assert aligned.size == expected_size


def test_empty_candidate_dir_fails_with_fail_on_regression(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"
    base_dir.mkdir()
    cand_dir.mkdir()

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc == 1
    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "FAIL"
    assert summary["failed"] is True
    assert summary["counts"]["errors"] >= 1
    codes = {err["code"] for err in summary["errors"]}
    assert "empty_candidate" in codes
    html_text = (report_dir / "index.html").read_text(encoding="utf-8")
    assert "empty_candidate" in html_text


def test_cross_backend_single_backend_zero_pairs_fails(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    img = _make_synthetic_plot()
    _save_png(img, base_dir / "only_cpu__svg_cpu.png")
    _save_png(img, cand_dir / "only_cpu__svg_cpu.png")

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--cross-backend",
            "--fail-on-regression",
        ]
    )
    assert rc == 1
    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "FAIL"
    assert summary["failed"] is True
    assert summary["counts"]["cross_total"] == 0
    codes = {err["code"] for err in summary["errors"]}
    assert "empty_cross_backend" in codes


def test_baseline_manifest_missing_files_on_disk_fails(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    img = _make_synthetic_plot()
    _save_png(img, base_dir / "suite_a__svg_cpu.png")
    _save_png(img, cand_dir / "suite_a__svg_cpu.png")
    (base_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dpi": 96.0,
                "backends": ["svg_cpu", "wgpu"],
                "suites": {
                    "suite_a": {
                        "files": {
                            "svg_cpu": "suite_a__svg_cpu.png",
                            "wgpu": "suite_a__wgpu.png",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc == 1
    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "FAIL"
    codes = {err["code"] for err in summary["errors"]}
    assert "missing_baseline_manifest_file" in codes


def test_separate_failure_pngs_and_html_links_for_regression_size_mismatch_missing(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    # 1. REGRESSION
    base_reg = _make_synthetic_plot(160, 120, line_shift=0)
    cand_reg = _make_synthetic_plot(
        160, 120, line_shift=6, patch=(50, 40, 74, 64, (239, 68, 68))
    )
    _save_png(base_reg, base_dir / "reg_suite__svg_cpu.png")
    _save_png(cand_reg, cand_dir / "reg_suite__svg_cpu.png")

    # 2. SIZE_MISMATCH
    base_sz = _make_synthetic_plot(160, 120)
    cand_sz = _make_synthetic_plot(180, 120)
    _save_png(base_sz, base_dir / "size_suite__wgpu.png")
    _save_png(cand_sz, cand_dir / "size_suite__wgpu.png")

    # 3. MISSING
    base_miss = _make_synthetic_plot(160, 120)
    _save_png(base_miss, base_dir / "missing_suite__pdf.png")

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc == 1

    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    by_key = {(c["suite"], c["backend"]): c for c in summary["comparisons"]}

    # REGRESSION -> original.png, branch.png, diff.png at full resolution
    reg_entry = by_key[("reg_suite", "svg_cpu")]
    assert reg_entry["failure_files"] == {
        "original": "failures/reg_suite__svg_cpu/original.png",
        "branch": "failures/reg_suite__svg_cpu/branch.png",
        "diff": "failures/reg_suite__svg_cpu/diff.png",
    }
    for rel in reg_entry["failure_files"].values():
        fpath = report_dir / rel
        assert fpath.is_file()
        with Image.open(fpath) as im:
            assert im.size == base_reg.size

    # SIZE_MISMATCH -> original.png + branch.png + padded diff.png
    sz_entry = by_key[("size_suite", "wgpu")]
    assert sz_entry["failure_files"] == {
        "original": "failures/size_suite__wgpu/original.png",
        "branch": "failures/size_suite__wgpu/branch.png",
        "diff": "failures/size_suite__wgpu/diff.png",
    }
    assert (report_dir / sz_entry["failure_files"]["original"]).is_file()
    assert (report_dir / sz_entry["failure_files"]["branch"]).is_file()
    with Image.open(report_dir / sz_entry["failure_files"]["diff"]) as im:
        assert im.size == (180, 120)

    # MISSING -> original.png + labeled placeholder branch.png & diff.png
    miss_entry = by_key[("missing_suite", "pdf")]
    assert miss_entry["failure_files"] == {
        "original": "failures/missing_suite__pdf/original.png",
        "branch": "failures/missing_suite__pdf/branch.png",
        "diff": "failures/missing_suite__pdf/diff.png",
    }
    for rel in miss_entry["failure_files"].values():
        assert (report_dir / rel).is_file()

    html_text = (report_dir / "index.html").read_text(encoding="utf-8")
    assert "failures/reg_suite__svg_cpu/original.png" in html_text
    assert "failures/reg_suite__svg_cpu/branch.png" in html_text
    assert "failures/reg_suite__svg_cpu/diff.png" in html_text
    assert (
        '<a href="failures/reg_suite__svg_cpu/original.png">Original (main)</a> | '
        '<a href="failures/reg_suite__svg_cpu/branch.png">Branch (PR)</a> | '
        '<a href="failures/reg_suite__svg_cpu/diff.png">5x Amplified Diff</a>'
        in html_text
    )
    assert "failures/size_suite__wgpu/original.png" in html_text
    assert "failures/size_suite__wgpu/branch.png" in html_text
    assert "failures/missing_suite__pdf/original.png" in html_text


def test_cross_backend_failure_saves_separate_failure_pngs(tmp_path: Path) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"

    svg_img = _make_synthetic_plot(160, 120)
    svg_arr = vr.image_to_rgb_array(svg_img)
    inverted_img = Image.fromarray(255 - svg_arr, mode="RGB")
    mismatched_pdf = _make_synthetic_plot(180, 120)

    for directory in (base_dir, cand_dir):
        _save_png(svg_img, directory / "cross_suite__svg_cpu.png")
        _save_png(inverted_img, directory / "cross_suite__wgpu.png")
        _save_png(mismatched_pdf, directory / "cross_suite__pdf.png")

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--cross-backend",
            "--fail-on-regression",
        ]
    )
    assert rc == 1

    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    by_target = {c["target_backend"]: c for c in summary["cross_backend"]}

    wgpu_entry = by_target["wgpu"]
    assert wgpu_entry["status"] == "REGRESSION"
    assert wgpu_entry["failure_files"] == {
        "original": "failures/cross__cross_suite__wgpu_vs_svg_cpu/original.png",
        "branch": "failures/cross__cross_suite__wgpu_vs_svg_cpu/branch.png",
        "diff": "failures/cross__cross_suite__wgpu_vs_svg_cpu/diff.png",
    }
    for rel in wgpu_entry["failure_files"].values():
        assert (report_dir / rel).is_file()

    pdf_entry = by_target["pdf"]
    assert pdf_entry["status"] == "SIZE_MISMATCH"
    assert pdf_entry["failure_files"] == {
        "original": "failures/cross__cross_suite__pdf_vs_svg_cpu/original.png",
        "branch": "failures/cross__cross_suite__pdf_vs_svg_cpu/branch.png",
        "diff": "failures/cross__cross_suite__pdf_vs_svg_cpu/diff.png",
    }
    for rel in pdf_entry["failure_files"].values():
        assert (report_dir / rel).is_file()
    with Image.open(report_dir / pdf_entry["failure_files"]["diff"]) as im:
        assert im.size == (180, 120)

    html_text = (report_dir / "index.html").read_text(encoding="utf-8")
    assert "failures/cross__cross_suite__wgpu_vs_svg_cpu/original.png" in html_text
    assert "failures/cross__cross_suite__wgpu_vs_svg_cpu/branch.png" in html_text
    assert "failures/cross__cross_suite__wgpu_vs_svg_cpu/diff.png" in html_text


def test_generate_and_pdf_helper_preserve_unrelated_pdf_and_update_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Direct helper test: rasterize_manifest_pdfs ignores unrelated keep_me.pdf
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    unrelated_pdf = work_dir / "keep_me.pdf"
    unrelated_pdf.write_bytes(b"%PDF-1.4 unrelated")
    owned_pdf = work_dir / "demo_suite.pdf"
    owned_pdf.write_bytes(b"%PDF-1.4 owned")
    _save_png(_make_synthetic_plot(), work_dir / "demo_suite__svg_cpu.png")

    def fake_rasterize_pdf(
        pdf_path: Path,
        out_png: Path,
        dpi: float,
        ref_png: Path | None = None,
    ) -> Path:
        assert pdf_path.name == "demo_suite.pdf"
        _save_png(_make_synthetic_plot(), out_png)
        return out_png

    monkeypatch.setattr(vr, "rasterize_pdf", fake_rasterize_pdf)

    manifest = {
        "dpi": 96.0,
        "backends": ["svg_cpu", "pdf"],
        "suites": {
            "demo_suite": {
                "files": {
                    "svg_cpu": "demo_suite__svg_cpu.png",
                    "pdf": "demo_suite.pdf",
                },
                "bytes": {"svg_cpu": 100, "pdf": 50},
            }
        },
    }
    vr.rasterize_manifest_pdfs(work_dir, manifest, dpi=96.0, keep_pdf=False)
    assert unrelated_pdf.is_file()
    assert not owned_pdf.exists()
    assert (work_dir / "demo_suite__pdf.png").is_file()
    assert manifest["suites"]["demo_suite"]["files"]["pdf"] == "demo_suite__pdf.png"

    # 2. Full run_generate staging test with mocked cargo subprocess
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    preexisting_pdf = out_dir / "keep_me.pdf"
    preexisting_pdf.write_bytes(b"%PDF-1.4 do-not-delete")

    def fake_subprocess_run(
        cmd: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        check: bool = False,
        **kwargs: Any,
    ) -> Any:
        out_idx = cmd.index("--out-dir") + 1
        stage_dir = Path(cmd[out_idx])
        assert stage_dir != out_dir
        _save_png(_make_synthetic_plot(), stage_dir / "demo_suite__svg_cpu.png")
        (stage_dir / "demo_suite.pdf").write_bytes(b"%PDF-1.4 staged")
        (stage_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "dpi": 96.0,
                    "backends": ["svg_cpu", "pdf"],
                    "suites": {
                        "demo_suite": {
                            "files": {
                                "svg_cpu": "demo_suite__svg_cpu.png",
                                "pdf": "demo_suite.pdf",
                            },
                            "bytes": {"svg_cpu": 100, "pdf": 50},
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return None

    monkeypatch.setattr(vr.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(vr, "git_rev_parse", lambda repo_root, ref="HEAD": "1234567890")

    enriched = vr.run_generate(out_dir=out_dir, dpi=96.0, keep_pdf=False)
    assert preexisting_pdf.is_file()
    assert not (out_dir / "demo_suite.pdf").exists()
    assert (out_dir / "demo_suite__svg_cpu.png").is_file()
    assert (out_dir / "demo_suite__pdf.png").is_file()
    assert enriched["suites"]["demo_suite"]["files"]["pdf"] == "demo_suite__pdf.png"
    disk_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert (
        disk_manifest["suites"]["demo_suite"]["files"]["pdf"] == "demo_suite__pdf.png"
    )


def test_filter_snapshot_dir_symmetric_for_only_and_skip_backends(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"
    img = _make_synthetic_plot()

    # Populate full baseline archive with 2 suites x 3 backends + manifest
    suites = ("suite_a", "suite_b")
    backends = ("svg_cpu", "wgpu", "pdf")
    manifest_suites: dict[str, Any] = {}
    sha_map: dict[str, str] = {}
    for suite in suites:
        files: dict[str, str] = {}
        for backend in backends:
            fname = f"{suite}__{backend}.png"
            path = _save_png(img, base_dir / fname)
            files[backend] = fname
            sha_map[fname] = vr.sha256_file(path)
        manifest_suites[suite] = {
            "files": files,
            "bytes": {b: 100 for b in backends},
            "render_ms": {b: 1.0 for b in backends},
        }
    (base_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dpi": 96.0,
                "backends": list(backends),
                "suites": manifest_suites,
                "sha256": sha_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Filter baseline symmetrically: --only suite_a --skip-wgpu --skip-pdf
    vr.filter_snapshot_dir(
        base_dir,
        only="suite_a",
        skip_wgpu=True,
        skip_pdf=True,
    )

    remaining_pngs = sorted(p.name for p in base_dir.glob("*.png"))
    assert remaining_pngs == ["suite_a__svg_cpu.png"]

    filtered_manifest = json.loads(
        (base_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert filtered_manifest["backends"] == ["svg_cpu"]
    assert list(filtered_manifest["suites"].keys()) == ["suite_a"]
    assert filtered_manifest["suites"]["suite_a"]["files"] == {
        "svg_cpu": "suite_a__svg_cpu.png"
    }
    assert list(filtered_manifest["sha256"].keys()) == ["suite_a__svg_cpu.png"]

    # Comparing against a candidate with only suite_a__svg_cpu.png passes cleanly (no MISSING)
    _save_png(img, cand_dir / "suite_a__svg_cpu.png")
    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc == 0
    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["counts"]["pass"] == 1
    assert summary["counts"]["missing"] == 0
    assert summary["counts"]["errors"] == 0


def test_report_cleanup_preserves_unowned_files_and_validates_empty_baseline_and_candidate_manifest(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    report_dir = tmp_path / "report"
    base_dir.mkdir()
    cand_dir.mkdir()

    # Pre-existing unrelated file inside report/failures must NEVER be deleted
    unowned = report_dir / "failures" / "user_notes.txt"
    unowned.parent.mkdir(parents=True, exist_ok=True)
    unowned.write_text("do not delete", encoding="utf-8")

    img = _make_synthetic_plot()
    _save_png(img, cand_dir / "suite_a__svg_cpu.png")

    # 1. Empty baseline without --allow-empty-baseline fails structurally
    rc_empty_base = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc_empty_base == 1
    assert unowned.is_file() and unowned.read_text(encoding="utf-8") == "do not delete"
    s_empty = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert "empty_baseline" in {e["code"] for e in s_empty["errors"]}
    assert s_empty["structural_failed"] is True

    # 2. Missing declared candidate manifest file fails even with --allow-empty-baseline & --allow-visual-diffs
    (cand_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dpi": 96.0,
                "backends": ["svg_cpu", "pdf"],
                "suites": {
                    "suite_a": {
                        "files": {
                            "svg_cpu": "suite_a__svg_cpu.png",
                            "pdf": "suite_a__pdf.png",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    rc_cand_manifest = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--allow-empty-baseline",
            "--allow-visual-diffs",
            "--fail-on-regression",
        ]
    )
    assert rc_cand_manifest == 1
    assert unowned.is_file()
    s_cand = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert "missing_candidate_manifest_file" in {e["code"] for e in s_cand["errors"]}
    assert s_cand["structural_failed"] is True

    # 3. --allow-visual-diffs waives REGRESSION (exit 0) while structural MISSING still exits 1
    (cand_dir / "manifest.json").unlink()
    _save_png(img, base_dir / "suite_a__svg_cpu.png")
    reg_img = _make_synthetic_plot(patch=(40, 30, 80, 70, (239, 68, 68)))
    _save_png(reg_img, cand_dir / "suite_a__svg_cpu.png")

    rc_waived = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--allow-visual-diffs",
            "--fail-on-regression",
        ]
    )
    assert rc_waived == 0
    assert unowned.is_file()

    # Adding a missing baseline image triggers structural failure even with --allow-visual-diffs
    _save_png(img, base_dir / "suite_missing__svg_cpu.png")
    rc_struct = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--allow-visual-diffs",
            "--fail-on-regression",
        ]
    )
    assert rc_struct == 1
    assert unowned.is_file()


def test_size_mismatch_diff_handles_uint8_underflow_and_manifest_backend_coverage(
    tmp_path: Path,
) -> None:
    # 1. Reversed uint8 values (0 vs 1 -> amplified 5; 0 vs 255 -> amplified 255)
    left = Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8), mode="RGB")
    right_arr = np.zeros((40, 50, 3), dtype=np.uint8)
    right_arr[30:35, 5:10, :] = 1
    right_arr[30:35, 15:20, :] = 255
    right = Image.fromarray(right_arr, mode="RGB")

    diff_img = vr.make_size_mismatch_diff_image(left, right, amplify=5)
    assert diff_img.size == (50, 40)
    diff_arr = vr.image_to_rgb_array(diff_img)
    assert np.all(diff_arr[32, 7, :] == 5)
    assert np.all(diff_arr[32, 17, :] == 255)

    # 2. Manifest declares 3 backends (svg_cpu, wgpu, pdf) while pdf is omitted from both files map and disk
    base_dir = tmp_path / "base_empty"
    cand_dir = tmp_path / "cand_partial"
    report_dir = tmp_path / "report_partial"
    base_dir.mkdir()
    cand_dir.mkdir()
    img = _make_synthetic_plot()
    _save_png(img, cand_dir / "suite_a__svg_cpu.png")
    _save_png(img, cand_dir / "suite_a__wgpu.png")
    (cand_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dpi": 96.0,
                "backends": ["svg_cpu", "wgpu", "pdf"],
                "suites": {
                    "suite_a": {
                        "files": {
                            "svg_cpu": "suite_a__svg_cpu.png",
                            "wgpu": "suite_a__wgpu.png",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    rc = vr.main(
        [
            "compare",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--report",
            str(report_dir),
            "--cross-backend",
            "--allow-empty-baseline",
            "--fail-on-regression",
        ]
    )
    assert rc == 1
    summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert "missing_candidate_manifest_file" in {e["code"] for e in summary["errors"]}
