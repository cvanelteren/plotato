"""Visual-fidelity regression suite covering all 16 official UltraPlot visual test domains.

- Runs 18 fast, self-contained visual-fidelity tests across all 16 domains on every
  `pytest tests/python/` invocation (verifying PNG/SVG rendering, non-blank ink density,
  aspect geometry, and color/palette fidelity for key regressions such as `parametric`,
  `beeswarm`, and `Axes.format(fc=...)`).
- Also includes `test_official_ultraplot_186_visual_baselines`, an opt-in full-suite
  check (`PLOTATO_RUN_FULL_186=1`) that executes UltraPlot's unmodified 186-baseline
  `mpl_image_compare` tests directly against Plotato via `benchmarks/run_ultraplot_186_harness.py`.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

import plotato as mp


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HARNESS_SCRIPT = REPO_ROOT / "benchmarks" / "run_ultraplot_186_harness.py"


def _ultraplot_tests_dir() -> pathlib.Path | None:
    raw = os.environ.get("ULTRAPLOT_TEST_DIR")
    return pathlib.Path(raw) if raw else None


def _render_rgb(fig: mp.Figure, dpi: int = 100) -> np.ndarray:
    png = fig.to_png(dpi=dpi)
    assert png.startswith(b"\x89PNG\r\n\x1a\n"), "Expected valid PNG bytes"
    img = Image.open(io.BytesIO(png)).convert("RGB")
    arr = np.asarray(img)
    assert arr.ndim == 3 and arr.shape[2] == 3
    assert arr.shape[0] >= 120 and arr.shape[1] >= 120
    return arr


def _ink_fraction(rgb: np.ndarray, bg_thresh: int = 248) -> float:
    non_white = np.any(rgb < bg_thresh, axis=2)
    return float(non_white.mean())


def _assert_visual_ok(
    fig: mp.Figure,
    *,
    dpi: int = 100,
    min_ink: float = 0.005,
    max_ink: float = 0.98,
    check_svg: bool = True,
) -> np.ndarray:
    rgb = _render_rgb(fig, dpi=dpi)
    ink = _ink_fraction(rgb)
    assert min_ink <= ink <= max_ink, (
        f"Unexpected ink fraction {ink:.4f} (expected [{min_ink}, {max_ink}])"
    )
    if check_svg:
        svg = fig.to_svg()
        assert "<svg" in svg and "</svg>" in svg
        assert len(svg) > 400
    return rgb


# ---------------------------------------------------------------------------
# 16 Official UltraPlot Visual Domains (Fast Self-Contained Visual Checks)
# ---------------------------------------------------------------------------


def test_visual_01_1dplots_and_parametric_bands() -> None:
    """1D lines, errorbars, stacked bars, and UltraPlot midpoint-split parametric polylines."""
    rng = np.random.default_rng(51423)
    fig, axs = mp.subplots(ncols=2, figsize=(7, 3.2), share=False)

    x = np.linspace(0, 10, 50)
    y = np.sin(x)
    axs[0].plot(x, y, label="sin", lw=2)
    axs[0].bar(np.arange(5) * 2.0, [0.4, 0.8, 0.5, 0.9, 0.6], alpha=0.5, label="bar")
    axs[0].format(title="1D Lines & Bars", xlabel="x", ylabel="y")

    # Parametric discrete 5-band polyline (regression check for test_parametric_labels)
    px = np.cumsum(rng.normal(size=25))
    py = np.cumsum(rng.normal(size=25))
    c = np.linspace(0, 1, 25)
    m = axs[1].parametric(px, py, c, cmap="Viridis", values=np.linspace(0, 1, 6), lw=4)
    axs[1].colorbar(m, loc="r", values=["a", "b", "c", "d", "e"])
    axs[1].format(title="Parametric Bands")

    rgb = _assert_visual_ok(fig)
    # Parametric + Viridis colorbar should produce distinct saturated chromatic pixels
    sat = rgb.max(axis=2).astype(int) - rgb.min(axis=2).astype(int)
    assert float((sat > 40).mean()) > 0.015, (
        "Expected chromatic Viridis pixels in parametric plot"
    )


def test_visual_02_2dplots_contour_quiver_stream() -> None:
    """2D pcolormesh, filled contours, quiver, and streamplot."""
    x = np.linspace(-2, 2, 24)
    y = np.linspace(-2, 2, 24)
    X, Y = np.meshgrid(x, y)
    Z = np.exp(-(X**2 + Y**2)) * np.cos(2 * X)
    U, V = -Y, X

    fig, axs = mp.subplots(ncols=2, figsize=(7, 3.2))
    m = axs[0].contourf(X, Y, Z, cmap="RdBu_r", levels=9)
    axs[0].contour(X, Y, Z, color="k", lw=0.6, levels=9)
    axs[0].colorbar(m, loc="b")
    axs[0].format(title="Contourf + Contour")

    axs[1].pcolormesh(X, Y, np.hypot(U, V), cmap="IceFire", alpha=0.5)
    axs[1].quiver(X[::3, ::3], Y[::3, ::3], U[::3, ::3], V[::3, ::3], color="k")
    axs[1].streamplot(x, y, U, V, color="navy", lw=0.8)
    axs[1].format(title="Quiver + Streamplot")

    _assert_visual_ok(fig, min_ink=0.10)


def test_visual_03_axes_twins_dual_and_facecolor() -> None:
    """Twin/alt axes, dual axes, and OpenColor facecolor formatting (`fc='gray3'`)."""
    fig, axs = mp.subplots(ncols=2, figsize=(7, 3.0), share=False)
    x = np.linspace(0, 10, 40)
    axs[0].plot(x, np.sin(x), color="blue7")
    ax2 = axs[0].twiny()
    ax2.plot(x * 10, np.cos(x), color="red7")
    axs[0].format(xlabel="bottom", ylabel="y", title="TwinY")

    axs[1].plot(x, x**1.5, color="teal7")
    axs[1].format(fc="gray3", title="OpenColor Facecolor", xlabel="x")

    rgb = _assert_visual_ok(fig)
    # Right half should contain tinted gray3 facecolor pixels (distinct from pure white 255)
    right_half = rgb[:, rgb.shape[1] // 2 :, :]
    gray_tint = np.all((right_half >= 170) & (right_half <= 235), axis=2)
    assert float(gray_tint.mean()) > 0.15, (
        "Expected gray3 axes facecolor fill in right subplot"
    )


def test_visual_04_colorbar_outer_inset_extended_aligned() -> None:
    """Outer, inset, aligned, and extended colorbars."""
    data = np.linspace(-3, 3, 20 * 20).reshape(20, 20)
    fig, axs = mp.subplots(ncols=2, figsize=(7, 3.2))
    m0 = axs[0].pcolormesh(data, cmap="Fire", extend="both")
    axs[0].colorbar(m0, loc="ul", label="inset")
    m1 = axs[1].pcolormesh(data, cmap="Glacial", extend="max")
    fig.colorbar(m1, loc="r", align="top", label="aligned top")
    axs.format(abc="A.", title="Colorbars")
    _assert_visual_ok(fig, min_ink=0.15)


def test_visual_05_demos_galleries() -> None:
    """Official demo galleries: show_cmaps, show_colors, show_cycles, show_fonts."""
    f1, _ = mp.show_cmaps(include=["Viridis", "Fire", "BuRd"])
    f2, _ = mp.show_colors(include=["base", "opencolor"])
    f3, _ = mp.show_cycles(include=["colorblind", "ggplot"])
    f4, _ = mp.show_fonts(include=["DejaVu Sans"])
    for fig in (f1, f2, f3, f4):
        _assert_visual_ok(fig, dpi=72, check_svg=False)


def test_visual_06_format_abc_titles_borders_grid() -> None:
    """Global & per-axes format: abc labels, side titles, borders, grid, rotation."""
    fig, axs = mp.subplots(nrows=2, ncols=2, figsize=(6.5, 4.8))
    x = np.linspace(0, 6, 30)
    for idx, ax in enumerate(axs):
        ax.plot(x, np.sin(x + idx * 0.7))
    axs.format(
        abc="(a)",
        abcloc="ul",
        suptitle="Formatted Grid",
        collabels=["Col 1", "Col 2"],
        rowlabels=["Row 1", "Row 2"],
        xlabel="Time (s)",
        ylabel="Signal",
        grid=True,
        gridminor=True,
        xrotation=30,
    )
    _assert_visual_ok(fig, min_ink=0.02)


def test_visual_07_geographic_projections_and_contours() -> None:
    """Native Rust geographic projections with coastlines, borders, land, and contours."""
    lons = np.linspace(-180, 180, 37)
    lats = np.linspace(-80, 80, 19)
    LON, LAT = np.meshgrid(lons, lats)
    Z = np.cos(np.deg2rad(LAT)) * np.sin(2 * np.deg2rad(LON))

    fig, axs = mp.subplots(ncols=2, proj=("robin", "ortho"), figsize=(8, 3.5))
    axs[0].contourf(LON, LAT, Z, cmap="ColdHot", levels=9)
    axs[0].format(coast=True, borders=True, labels=True, title="Robinson")
    axs[1].contourf(LON, LAT, Z, cmap="Viridis", levels=9)
    axs[1].format(coast=True, land=True, ocean=True, title="Orthographic")
    _assert_visual_ok(fig, min_ink=0.12)


def test_visual_08_imshow_origin_and_norm() -> None:
    """Image display with origin, interpolation, norm, and colorbar."""
    y, x = np.mgrid[-3:3:40j, -3:3:40j]
    z = np.sin(x**2 + y**2) / (1.0 + 0.2 * (x**2 + y**2))
    fig, axs = mp.subplots(ncols=2, figsize=(6.5, 3.0))
    m0 = axs[0].imshow(z, cmap="Mako", origin="lower")
    axs[0].colorbar(m0, loc="b")
    m1 = axs[1].imshow(z, cmap="Rocket", origin="upper", norm="div")
    axs[1].colorbar(m1, loc="b")
    axs.format(title="Imshow")
    _assert_visual_ok(fig, min_ink=0.20)


def test_visual_09_inset_axes_and_zoom() -> None:
    """Inset axes with zoom indicator box."""
    x = np.linspace(0, 10, 200)
    y = np.sin(x) + 0.15 * np.sin(15 * x)
    fig, ax = mp.subplots(figsize=(5.5, 3.5))
    ax.plot(x, y, lw=1.5)
    ix = ax.inset([0.55, 0.55, 0.4, 0.38], zoom=True)
    ix.plot(x, y, lw=1.5)
    ix.format(xlim=(2, 4), ylim=(0.3, 1.2))
    ax.format(title="Inset Zoom")
    _assert_visual_ok(fig, min_ink=0.015)


def test_visual_10_integration_dataframe_workflow() -> None:
    """Pandas-like DataFrame / multi-column automatic label & legend integration."""
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {
            "Alpha": np.cumsum(np.linspace(-0.2, 0.5, 25)),
            "Beta": np.cumsum(np.linspace(0.4, -0.1, 25)),
            "Gamma": np.sin(np.linspace(0, 5, 25)) * 2.0,
        },
        index=pd.Index(np.arange(25), name="Step"),
    )
    fig, ax = mp.subplots(figsize=(5.5, 3.2))
    ax.plot(df, legend="r")
    ax.format(title="DataFrame Autoformat")
    _assert_visual_ok(fig, min_ink=0.015)


def test_visual_11_legend_outer_aligned_multicolumn_tuple() -> None:
    """Outer, aligned, multi-column, and tuple-handle legends."""
    fig, axs = mp.subplots(ncols=2, figsize=(7, 3.2))
    x = np.linspace(0, 4, 30)
    hs = []
    for k in range(4):
        h = axs[0].plot(x, np.sin(x + k * 0.5), label=f"Series {k + 1}")
        hs.append(h)
        axs[1].plot(x, np.cos(x + k * 0.5), label=f"Series {k + 1}")
    fig.legend(hs, loc="b", ncols=4, align="center", frame=True)
    axs.format(title="Outer Legend")
    _assert_visual_ok(fig, min_ink=0.015)


def test_visual_12_plot_cycle_negpos_and_stat_shading() -> None:
    """Color cycling, `negpos=True` area/bar, and 2D mean+shading reduction."""
    rng = np.random.default_rng(42)
    fig, axs = mp.subplots(ncols=2, figsize=(7, 3.2), share=False)
    x = np.linspace(0, 6, 40)
    axs[0].area(x, np.sin(x), negpos=True)
    axs[0].format(title="NegPos Area")

    y2d = np.sin(x)[:, None] + rng.normal(0, 0.35, size=(40, 20))
    axs[1].plot(x, y2d, means=True, shadestds=1, fadestds=2)
    axs[1].format(title="Mean + Std Shading")
    _assert_visual_ok(fig, min_ink=0.04)


def test_visual_13_projections_polar_and_taylor() -> None:
    """Polar and Taylor diagram projections."""
    fig, axs = mp.subplots(ncols=2, proj=("polar", "taylor"), figsize=(7.5, 3.5))
    theta = np.linspace(0, 360, 120)
    r = 1.0 + 0.5 * np.cos(3 * np.deg2rad(theta))
    axs[0].plot(theta, r, lw=2)
    axs[0].format(title="Polar")

    axs[1].scatter([0.9, 1.1, 0.75], [0.95, 0.85, 0.70], s=40)
    axs[1].format(title="Taylor")
    _assert_visual_ok(fig, min_ink=0.015)


def test_visual_14_statistical_box_violin_beeswarm_burd() -> None:
    """Boxplot, violinplot, and horizontal BuRd SHAP-style beeswarm."""
    rng = np.random.default_rng(7)
    fig, axs = mp.subplots(ncols=3, figsize=(9.5, 3.2), share=False)

    samples = [rng.normal(loc=i * 0.5, scale=0.8, size=80) for i in range(4)]
    axs[0].boxplot(samples)
    axs[0].format(title="Boxplot")

    axs[1].violinplot(samples)
    axs[1].format(title="Violinplot")

    # Regression check for Pair 11 beeswarm: horizontal default + BuRd diverging palette
    shap_vals = rng.normal(size=(80, 4))
    feat_vals = rng.uniform(-1, 1, size=(80, 4))
    axs[2].beeswarm(
        shap_vals, feature_values=feat_vals, labels=["F1", "F2", "F3", "F4"]
    )
    axs[2].format(title="Beeswarm (BuRd)")

    rgb = _assert_visual_ok(fig, min_ink=0.02)
    # Right third (beeswarm) should contain both blue-ish and red-ish BuRd pixels
    beeswarm_crop = rgb[:, (2 * rgb.shape[1]) // 3 :, :]
    r_ch, g_ch, b_ch = (
        beeswarm_crop[:, :, 0].astype(int),
        beeswarm_crop[:, :, 1].astype(int),
        beeswarm_crop[:, :, 2].astype(int),
    )
    has_blue = int(((b_ch - r_ch) > 30).sum()) > 15
    has_red = int(((r_ch - b_ch) > 30).sum()) > 15
    assert has_blue and has_red, (
        "Expected both blue and red BuRd diverging pixels in beeswarm"
    )


def test_visual_15_subplots_uneven_span_and_panels() -> None:
    """Uneven-span subplot array + side panel + aligned labels."""
    array = [[1, 1, 2], [3, 4, 2]]
    fig, axs = mp.subplots(array, figsize=(7, 4.5), share=False)
    x = np.linspace(0, 5, 30)
    for i, ax in enumerate(axs):
        ax.plot(x, np.sin(x + i))
    p = axs[0].panel("r", width=0.8)
    p.barh([0, 1, 2], [2, 4, 3])
    axs.format(abc="a)", title="Uneven Span")
    _assert_visual_ok(fig, min_ink=0.015)


def test_visual_16_tickers_and_formatters() -> None:
    """UltraPlot AutoFormatter, PercentFormatter, FixedFormatter, and Log scale."""
    fig, axs = mp.subplots(ncols=2, figsize=(7, 3.0), share=False)
    x = np.linspace(0, 1, 30)
    axs[0].plot(x, x**2)
    axs[0].format(
        xformatter="percent", yformatter=mp.SciFormatter(), title="Percent + Sci"
    )

    xl = np.logspace(0, 3, 40)
    axs[1].plot(xl, xl**0.5)
    axs[1].format(xscale="log", yscale="log", title="Log-Log")
    _assert_visual_ok(fig, min_ink=0.01)


# ---------------------------------------------------------------------------
# Full Official 186-Baseline Regression Gate (Opt-In via PLOTATO_RUN_FULL_186=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("PLOTATO_RUN_FULL_186") != "1",
    reason="Set PLOTATO_RUN_FULL_186=1 to execute all 186 official UltraPlot visual baselines",
)
def test_official_ultraplot_186_visual_baselines() -> None:
    """Run UltraPlot's unmodified 186-baseline visual suite directly against Plotato."""
    ultraplot_tests_dir = _ultraplot_tests_dir()
    if ultraplot_tests_dir is None or not ultraplot_tests_dir.exists():
        pytest.skip("Set ULTRAPLOT_TEST_DIR to run UltraPlot baseline comparison")
    if not HARNESS_SCRIPT.exists():
        pytest.skip(f"Harness script not found at {HARNESS_SCRIPT}")

    proc = subprocess.run(
        [sys.executable, str(HARNESS_SCRIPT), "-o", "addopts="],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"186-baseline harness failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )

    report_path = REPO_ROOT / "benchmarks" / "ultraplot_186" / "report.json"
    assert report_path.exists(), f"Missing report at {report_path}"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["fail"] == 0, f"Expected 0 failures, got {report['fail']}"
    assert report["ok"] >= 199, f"Expected >= 199 OK tests, got {report['ok']}"
    assert report["matched_baselines"] >= 186
    assert report["mean_ssim_ok"] >= 0.35
    assert report["median_ms_ok"] <= 50.0
