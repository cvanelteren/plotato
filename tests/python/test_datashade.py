"""Comprehensive tests for Plotato's pure-Rust Datashader raster aggregation engine."""

from __future__ import annotations

import io
import json
import math
import time

import numpy as np
import plotato as plt
import pytest


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    """Decode RGBA8 PNG bytes into an (H, W, 4) uint8 NumPy array."""
    try:
        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
    except ImportError:
        import matplotlib.image as mpimg

        arr = mpimg.imread(io.BytesIO(png_bytes), format="png")
        if arr.dtype.kind == "f":
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        if arr.shape[2] == 3:
            alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
            arr = np.concatenate([arr, alpha], axis=2)
        return arr


def _count_colored_pixels(
    img: np.ndarray,
    *,
    r_range: tuple[int, int] = (0, 255),
    g_range: tuple[int, int] = (0, 255),
    b_range: tuple[int, int] = (0, 255),
) -> int:
    mask = (
        (img[:, :, 0] >= r_range[0])
        & (img[:, :, 0] <= r_range[1])
        & (img[:, :, 1] >= g_range[0])
        & (img[:, :, 1] <= g_range[1])
        & (img[:, :, 2] >= b_range[0])
        & (img[:, :, 2] <= b_range[1])
    )
    return int(np.count_nonzero(mask))


def test_orientation_no_vertical_flip_across_backends():
    """Point at (x_min, y_max) lands in TOP-LEFT; (x_max, y_min) in BOTTOM-RIGHT."""
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    ax.format(xlim=(0.0, 10.0), ylim=(0.0, 10.0), grid=False)

    # Distinctly colored clusters in top-left (red) and bottom-right (blue)
    rng = np.random.default_rng(7)
    x_tl = rng.uniform(0.5, 2.0, size=200)
    y_tl = rng.uniform(8.0, 9.5, size=200)
    x_br = rng.uniform(8.0, 9.5, size=200)
    y_br = rng.uniform(0.5, 2.0, size=200)
    x = np.concatenate([x_tl, x_br])
    y = np.concatenate([y_tl, y_br])
    cats = np.concatenate(
        [np.zeros(200, dtype=np.uint32), np.ones(200, dtype=np.uint32)]
    )

    ax.datashade(
        x,
        y,
        categories=cats,
        color_key={0: "#ff0000", 1: "#0000ff"},
        nx=120,
        ny=120,
        spread=1,
    )

    # CPU backend pixel verification
    png_cpu = fig.to_png(dpi=100, backend="cpu")
    img_cpu = _decode_png_rgba(png_cpu)
    h, w, _ = img_cpu.shape
    tl = img_cpu[: h // 2, : w // 2]
    tr = img_cpu[: h // 2, w // 2 :]
    bl = img_cpu[h // 2 :, : w // 2]
    br = img_cpu[h // 2 :, w // 2 :]

    red_tl = _count_colored_pixels(
        tl, r_range=(180, 255), g_range=(0, 80), b_range=(0, 80)
    )
    red_bl = _count_colored_pixels(
        bl, r_range=(180, 255), g_range=(0, 80), b_range=(0, 80)
    )
    blue_br = _count_colored_pixels(
        br, r_range=(0, 80), g_range=(0, 80), b_range=(180, 255)
    )
    blue_tr = _count_colored_pixels(
        tr, r_range=(0, 80), g_range=(0, 80), b_range=(180, 255)
    )

    assert red_tl > 40, f"expected red cluster in top-left, got {red_tl}"
    assert red_bl == 0, f"vertical flip detected: red leaked to bottom-left ({red_bl})"
    assert blue_br > 40, f"expected blue cluster in bottom-right, got {blue_br}"
    assert blue_tr == 0, f"vertical flip detected: blue leaked to top-right ({blue_tr})"

    # SVG & PDF emit valid output with embedded raster
    svg = fig.to_svg()
    assert "<svg" in svg and "data:image/png;base64," in svg
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")

    # WGPU backend parity (if GPU adapter is available in this environment)
    try:
        png_wgpu = fig.to_png(dpi=100, backend="wgpu")
    except RuntimeError:
        png_wgpu = None
    if png_wgpu is not None:
        img_wgpu = _decode_png_rgba(png_wgpu)
        hw, ww, _ = img_wgpu.shape
        tl_g = img_wgpu[: hw // 2, : ww // 2]
        bl_g = img_wgpu[hw // 2 :, : ww // 2]
        br_g = img_wgpu[hw // 2 :, ww // 2 :]
        assert (
            _count_colored_pixels(
                tl_g, r_range=(180, 255), g_range=(0, 80), b_range=(0, 80)
            )
            > 40
        )
        assert (
            _count_colored_pixels(
                bl_g, r_range=(180, 255), g_range=(0, 80), b_range=(0, 80)
            )
            == 0
        )
        assert (
            _count_colored_pixels(
                br_g, r_range=(0, 80), g_range=(0, 80), b_range=(180, 255)
            )
            > 40
        )


def test_conservation_nan_exclusion_and_welford_std():
    """Verify exact total_binned conservation, NaN/Inf skipping, and Welford std precision."""
    _fig, ax = plt.subplots()
    x = np.array(
        [0.0, 5.0, 10.0, np.nan, np.inf, -np.inf, -2.0, 12.0], dtype=np.float64
    )
    y = np.array([0.0, 5.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    m = ax.datashade(x, y, xlim=(0.0, 10.0), ylim=(0.0, 10.0), nx=32, ny=32)
    assert m.total_binned == 3
    assert m.vmin == 1.0
    assert m.vmax == 1.0

    # Welford std accuracy on 1e8 + [0, 1, 2]
    _fig2, ax2 = plt.subplots()
    xs = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    ys = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    vs = np.array([1e8, 1e8 + 1.0, 1e8 + 2.0], dtype=np.float64)
    m_std = ax2.datashade(
        xs, ys, values=vs, agg="std", xlim=(0.0, 1.0), ylim=(0.0, 1.0), nx=8, ny=8
    )
    expected_std = math.sqrt(2.0 / 3.0)
    assert abs(m_std.vmin - expected_std) < 1e-10
    assert abs(m_std.vmax - expected_std) < 1e-10

    # min <= mean <= max invariant
    rng = np.random.default_rng(42)
    px = rng.uniform(0.0, 1.0, size=5000)
    py = rng.uniform(0.0, 1.0, size=5000)
    pv = rng.normal(10.0, 3.0, size=5000)
    _f_min, a_min = plt.subplots()
    _f_mean, a_mean = plt.subplots()
    _f_max, a_max = plt.subplots()
    m_min = a_min.datashade(px, py, values=pv, agg="min", nx=20, ny=20)
    m_mean = a_mean.datashade(px, py, values=pv, agg="mean", nx=20, ny=20)
    m_max = a_max.datashade(px, py, values=pv, agg="max", nx=20, ny=20)
    assert m_min.vmin <= m_mean.vmin <= m_mean.vmax <= m_max.vmax


def test_all_aggs_and_how_transfer_functions():
    """Exercise every agg mode and every transfer function including float32/strided inputs."""
    rng = np.random.default_rng(123)
    x_f32 = rng.normal(0.0, 1.0, size=4000).astype(np.float32)
    y_strided = rng.normal(0.0, 1.0, size=8000)[::2]
    vals = rng.normal(0.0, 5.0, size=4000)

    for agg in ("count", "sum", "mean", "min", "max", "std", "any"):
        fig, ax = plt.subplots()
        v = vals if agg not in ("count", "any") else None
        m = ax.datashade(x_f32, y_strided, values=v, agg=agg, nx=64, ny=48)
        assert m.total_binned == 4000
        assert fig.to_png(dpi=72, backend="cpu").startswith(b"\x89PNG\r\n\x1a\n")

    for how in ("eq_hist", "log", "cbrt", "linear", "sqrt", "power", "power(0.35)"):
        fig, ax = plt.subplots()
        m = ax.datashade(
            x_f32, y_strided, values=vals, agg="mean", how=how, nx=64, ny=48
        )
        assert m.total_binned == 4000
        assert fig.to_png(dpi=72, backend="cpu").startswith(b"\x89PNG\r\n\x1a\n")

    # Validation errors
    _fig_err, ax_err = plt.subplots()
    with pytest.raises(ValueError):
        ax_err.datashade(x_f32, y_strided, agg="mean")  # missing values
    with pytest.raises(ValueError):
        ax_err.datashade(x_f32[:10], y_strided[:5])  # mismatched lengths
    with pytest.raises(ValueError):
        ax_err.datashade(x_f32, y_strided, agg="bogus")
    with pytest.raises(ValueError):
        ax_err.datashade(x_f32, y_strided, how="bogus")


def test_line_rasterization_nan_breaks_clipping_and_dedup():
    """Lines break cleanly on NaN (zero gap pixels), clip offscreen, and avoid double-counting."""
    fig, ax = plt.subplots(figsize=(5, 3), dpi=100)
    ax.format(xlim=(0.0, 100.0), ylim=(0.0, 10.0), grid=False)

    # Two horizontal segments separated by a wide NaN gap in [20, 80]
    x = np.array([0.0, 10.0, 20.0, np.nan, 80.0, 90.0, 100.0], dtype=np.float64)
    y = np.array([5.0, 5.0, 5.0, np.nan, 5.0, 5.0, 5.0], dtype=np.float64)
    m = ax.datashade(x, y, kind="lines", cmap="fire", nx=200, ny=60, spread=1)
    # Vertex deduplication guarantees no pixel on this non-self-intersecting line has count > 1
    assert m.vmax == 1.0

    img = _decode_png_rgba(fig.to_png(dpi=100, backend="cpu"))
    h, w, _ = img.shape
    # Check interior middle strip (horizontally 35%..65%, vertically 30%..70% inside plot box)
    mid_strip = img[int(h * 0.30) : int(h * 0.70), int(w * 0.35) : int(w * 0.65)]
    non_white = int(
        np.count_nonzero(
            (mid_strip[:, :, 0] < 245)
            | (mid_strip[:, :, 1] < 245)
            | (mid_strip[:, :, 2] < 245)
        )
    )
    assert non_white == 0, (
        f"NaN break was bridged across gap ({non_white} non-white pixels)"
    )

    # Offscreen clipping of enormous segment must finish rapidly
    _fig2, ax2 = plt.subplots()
    t0 = time.perf_counter()
    m_clip = ax2.datashade(
        np.array([-1e12, 1e12]),
        np.array([5.0, 5.0]),
        kind="lines",
        xlim=(0.0, 10.0),
        ylim=(0.0, 10.0),
        nx=100,
        ny=50,
    )
    assert time.perf_counter() - t0 < 1.0
    assert m_clip.total_binned == 100


def test_categorical_string_and_dict_color_key():
    """String categories with dict color_key composite cleanly with distinct quadrant colors."""
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    ax.format(xlim=(0.0, 10.0), ylim=(0.0, 10.0), grid=False)
    x = np.array([2.0, 2.1, 8.0, 8.1, 2.0, 2.1])
    y = np.array([8.0, 8.1, 2.0, 2.1, 2.0, 2.1])
    cats = np.array(["alpha", "alpha", "beta", "beta", "gamma", "gamma"])
    m = ax.datashade(
        x,
        y,
        categories=cats,
        color_key={"alpha": "#e6194b", "beta": "#0082c8", "gamma": "#3cb44b"},
        nx=100,
        ny=100,
        spread=3,
    )
    assert m.total_binned == 6
    img = _decode_png_rgba(fig.to_png(dpi=100, backend="cpu"))
    h, w, _ = img.shape
    assert (
        _count_colored_pixels(
            img[: h // 2, : w // 2], r_range=(180, 255), g_range=(0, 80)
        )
        > 10
    )
    assert (
        _count_colored_pixels(
            img[h // 2 :, w // 2 :], r_range=(0, 60), b_range=(150, 255)
        )
        > 10
    )
    assert (
        _count_colored_pixels(
            img[h // 2 :, : w // 2], r_range=(0, 100), g_range=(130, 255)
        )
        > 10
    )


def test_spread_and_dynspread_dilate_sparse_points():
    """Fixed spread and automatic dynspread both visibly enlarge isolated points."""
    x = np.array([2.5, 7.5], dtype=np.float64)
    y = np.array([2.5, 7.5], dtype=np.float64)

    def render_non_white(spread: int, dynspread: bool) -> int:
        fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
        ax.format(xlim=(0.0, 10.0), ylim=(0.0, 10.0), grid=False)
        ax.datashade(
            x, y, nx=120, ny=120, cmap="inferno", spread=spread, dynspread=dynspread
        )
        img = _decode_png_rgba(fig.to_png(dpi=100, backend="cpu"))
        # Crop strictly inside plot interior to avoid spines/ticks
        h, w, _ = img.shape
        inner = img[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
        return int(
            np.count_nonzero(
                (inner[:, :, 0] < 245) | (inner[:, :, 1] < 245) | (inner[:, :, 2] < 245)
            )
        )

    px_none = render_non_white(0, False)
    px_spread = render_non_white(3, False)
    px_dyn = render_non_white(0, True)

    assert px_none > 0
    assert px_spread > px_none * 4, (
        f"expected spread=3 to dilate ({px_spread} vs {px_none})"
    )
    assert px_dyn > px_none * 4, (
        f"expected dynspread=True to dilate ({px_dyn} vs {px_none})"
    )


def test_scatter_and_plot_rasterize_drop_in_and_all_backends():
    """Verify scatter(rasterize=True), plot(rasterize=True), colorbar, log axes, and all exports."""
    rng = np.random.default_rng(99)
    x = rng.lognormal(mean=1.0, sigma=0.7, size=5000)
    y = rng.lognormal(mean=1.0, sigma=0.7, size=5000)
    z = np.log10(x * y)

    fig, axs = plt.subplots(1, 2, figsize=(8, 3.5), dpi=100)
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    m0 = axs[0].scatter(
        x,
        y,
        c=z,
        cmap="plasma",
        rasterize=True,
        how="linear",
        colorbar="r",
        label="cloud",
    )
    assert m0.total_binned == 5000

    t = np.linspace(0.0, 20.0, 4000)
    w = np.sin(t) + 0.1 * np.sin(50.0 * t)
    m1 = axs[1].plot(t, w, rasterize=True, cmap="fire", how="eq_hist", colorbar="r")
    assert m1.total_binned > 100

    # All 5 backends + HTML embed
    assert "<svg" in fig.to_svg()
    assert fig.to_png(dpi=96, backend="cpu").startswith(b"\x89PNG\r\n\x1a\n")
    assert fig.to_pdf().startswith(b"%PDF-")
    typst_out = fig.to_typst()
    assert isinstance(typst_out, str) and len(typst_out) > 20
    embed_html = fig.to_embed_html()
    assert "<svg" in embed_html
    try:
        wgpu_png = fig.to_png(dpi=96, backend="wgpu")
    except RuntimeError:
        wgpu_png = None
    if wgpu_png is not None:
        assert wgpu_png.startswith(b"\x89PNG\r\n\x1a\n")

    # Verify default rasterize=False behavior is unchanged
    fig_vec, ax_vec = plt.subplots()
    h_line = ax_vec.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5])
    h_sc = ax_vec.scatter([0.5, 1.5], [0.5, 0.7])
    assert h_line is not None and h_sc is not None
    assert "<svg" in fig_vec.to_svg()


def test_million_point_smoke_performance():
    """1,000,000 points rasterized in Python via zero-copy Rust completes well under 500 ms."""
    rng = np.random.default_rng(2026)
    x = rng.standard_normal(1_000_000)
    y = rng.standard_normal(1_000_000)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    t0 = time.perf_counter()
    m = ax.datashade(x, y, nx=600, ny=400, cmap="viridis", how="eq_hist")
    png = fig.to_png(dpi=100, backend="cpu")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert m.total_binned == 1_000_000
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert elapsed_ms < 500.0, (
        f"1M point datashade + CPU PNG took {elapsed_ms:.1f} ms (>= 500 ms)"
    )


def _raster_from_fig(fig: plt.Figure) -> dict:
    return json.loads(fig.to_json())["axes"][0]["series"][0]["GeoRaster"]


def _raster_pixels(fig: plt.Figure) -> np.ndarray:
    s = _raster_from_fig(fig)
    return np.array(s["rgba"], dtype=np.uint8).reshape((s["nrows"], s["ncols"], 4))


def _crop_plot_box(fig: plt.Figure, img: np.ndarray) -> np.ndarray:
    lay = json.loads(fig.layout_json())
    pb = lay["axes"][0]["plot_box"]
    sx = img.shape[1] / lay["figure_width_pt"]
    sy = img.shape[0] / lay["figure_height_pt"]
    return img[
        int(sy * pb["y"]) : int(sy * (pb["y"] + pb["height"])),
        int(sx * pb["x"]) : int(sx * (pb["x"] + pb["width"])),
    ]


def test_scatter_and_plot_rasterize_regressions():
    """Verify scatter values/c/bounds/norm, plot multi-series/hue, legends, and aliases."""
    # scatter values= forwarded cleanly
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    m = ax.scatter(
        [0.0, 1.0],
        [0.0, 1.0],
        values=[2.0, 9.0],
        agg="mean",
        rasterize=True,
        nx=2,
        ny=2,
    )
    assert (m.vmin, m.vmax) == (2.0, 9.0)

    # scatter c + vmin/vmax + norm="log"
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    m = ax.scatter(
        [0.0, 1.0],
        [0.0, 1.0],
        c=[2.0, 9.0],
        vmin=1.0,
        vmax=20.0,
        norm="log",
        rasterize=True,
        nx=2,
        ny=2,
    )
    assert (m.vmin, m.vmax) == (1.0, 20.0)
    assert m.norm is not None

    # scatter mismatched c raises ValueError
    _f, ax = plt.subplots()
    with pytest.raises(ValueError):
        ax.scatter([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], c=[1.0, 2.0], rasterize=True)

    # scatter per-point color strings
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.scatter([0.0, 1.0], [0.5, 0.5], c=["red", "blue"], rasterize=True, nx=2, ny=1)
    assert _raster_pixels(fig)[0, :, :3].tolist() == [[255, 0, 0], [0, 0, 255]]

    # plot keeps all multi-series pairs
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.plot([0.0, 1.0], [0.1, 0.1], [0.0, 1.0], [0.9, 0.9], rasterize=True, nx=5, ny=5)
    px = _raster_pixels(fig)
    occupied_rows = set(np.where(px[:, :, 3].any(axis=1))[0].tolist())
    assert occupied_rows == {0, 4}

    # plot hue= breaks polylines between groups (no phantom diagonal)
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.plot(
        x="x",
        y="y",
        data={
            "x": [0.0, 1.0, 0.0, 1.0],
            "y": [0.1, 0.1, 0.9, 0.9],
            "k": ["a", "a", "b", "b"],
        },
        hue="k",
        rasterize=True,
        nx=5,
        ny=5,
    )
    assert not _raster_pixels(fig)[2, :, 3].any()

    # legend=True + bins/resolution aliases + unknown kwarg rejection
    for method in ("scatter", "plot"):
        fig, ax = plt.subplots()
        getattr(ax, method)(
            [0.0, 1.0],
            [0.0, 1.0],
            rasterize=True,
            label="Signal",
            legend=True,
            nx=4,
            ny=4,
        )
        assert len(json.loads(fig.layout_json())["legends"]) == 1

    for alias in ("bins", "resolution"):
        fig, ax = plt.subplots()
        ax.scatter([0.0, 1.0], [0.0, 1.0], rasterize=True, **{alias: (7, 5)})
        s = _raster_from_fig(fig)
        assert (s["ncols"], s["nrows"]) == (7, 5)

    _f, ax = plt.subplots()
    with pytest.raises(TypeError):
        ax.scatter([0.0, 1.0], [0.0, 1.0], rasterize=True, nonexistent_opt=123)


def test_post_plot_scale_refresh_logit_domain_and_colorbars():
    """Verify post-plot scale/limit updates, logit domain, and accurate colorbars."""
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=120)
    ax.datashade(
        [-1.0, 1.0, 10.0, 100.0],
        [0.1, 0.3, 0.5, 0.7],
        nx=100,
        ny=100,
        spread=2,
        categories=[0, 0, 1, 2],
        color_key=["red", "blue", "green"],
    )
    ax.format(xscale="log", xlim=(1.0, 100.0), ylim=(0.0, 1.0), grid=False)
    area = _crop_plot_box(
        fig, _decode_png_rgba(fig.to_png(dpi=120, backend="cpu")).astype(np.int32)
    )
    jj, ii = np.where(area[:, :, 2] - np.maximum(area[:, :, 0], area[:, :, 1]) > 75)
    assert len(jj) > 0
    assert (ii + 0.5).mean() / area.shape[1] == pytest.approx(0.5, abs=0.025)

    # Auto logit domain excludes <=0 and >=1
    _f, ax = plt.subplots()
    ax.format(xscale="logit")
    m = ax.datashade([-1.0, 0.0, 0.1, 0.5, 0.9, 1.0, 2.0], [0.5] * 7, nx=17, ny=1)
    assert m.total_binned == 3

    # EqHist colorbar tracks transfer curve (uses custom warped LUT, not raw linear Viridis)
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x = np.repeat([0.15, 0.5, 0.85], [1, 2, 100])
    m = ax.datashade(x, np.full_like(x, 0.5), nx=3, ny=1)
    fig.colorbar(m)
    bar = json.loads(fig.layout_json())["colorbars"][0]
    assert bar["colormap"].startswith("__datashade_cbar_")

    # Categorical colorbar uses discrete palette LUT, not Viridis
    fig, ax = plt.subplots()
    m_cat = ax.datashade(
        [0.0, 1.0],
        [0.0, 1.0],
        categories=["a", "b"],
        color_key={"a": "red", "b": "blue"},
        nx=2,
        ny=2,
    )
    fig.colorbar(m_cat)
    bar_cat = json.loads(fig.layout_json())["colorbars"][0]
    assert bar_cat["colormap"].startswith("__datashade_cat_")

    # Uniform count colorbar emits a single clean tick label
    fig, ax = plt.subplots()
    m_uni = ax.datashade([0.2, 0.8], [0.5, 0.5], nx=4, ny=4)
    fig.colorbar(m_uni)
    bar_uni = json.loads(fig.layout_json())["colorbars"][0]
    assert len(bar_uni["ticks"]["major"]) == 1
    assert bar_uni["ticks"]["major"][0]["value"] == pytest.approx(1.0)


def test_category_validation_transparent_tint_and_tiny_span():
    """Verify category bounds checks, alpha-weighted blending, and tiny nonzero spans."""
    _f, ax = plt.subplots()
    with pytest.raises((ValueError, OverflowError)):
        ax.datashade([0.0], [0.0], categories=[2**32], color_key=["red"], nx=1, ny=1)
    with pytest.raises((TypeError, ValueError)):
        ax.datashade([0.0], [0.0], categories=[0], kind="typo", agg="typo", nx=1, ny=1)

    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.datashade(
        [0.5, 0.5],
        [0.5, 0.5],
        categories=[0, 1],
        color_key=["#ff0000ff", "#0000ff00"],
        nx=1,
        ny=1,
    )
    assert _raster_pixels(fig)[0, 0, :3].tolist() == [255, 0, 0]

    def _shade_linear(hi: float) -> list:
        f_lin, a_lin = plt.subplots()
        a_lin.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        a_lin.datashade(
            [0.0, 1.0],
            [0.0, 0.0],
            values=[0.0, hi],
            agg="mean",
            how="linear",
            nx=2,
            ny=1,
        )
        return _raster_pixels(f_lin).tolist()

    assert _shade_linear(1e-18) == _shade_linear(1.0)


@pytest.mark.parametrize("backend", ["cpu", "wgpu-fast", "wgpu-quality"])
def test_straight_alpha_and_coverage_preserving_downsampling(backend: str):
    """Verify transparent straight-alpha PNG and coverage-preserving downsampling across backends."""
    # Straight alpha on transparent background
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=120)
    ax.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0), facecolor="none")
    ax.datashade([0.5], [0.5], categories=[0], color_key=["red"], alpha=0.5, nx=5, ny=5)
    buf = io.BytesIO()
    try:
        fig.save(buf, format="png", backend=backend, dpi=120, transparent=True)
    except RuntimeError:
        pytest.skip(f"backend {backend} unavailable")
    area = _crop_plot_box(fig, _decode_png_rgba(buf.getvalue()).astype(np.int32))
    assert area[area.shape[0] // 2, area.shape[1] // 2].tolist() == [255, 0, 0, 128]

    # 8192 odd-column stripes survive downsampling
    fig2, ax2 = plt.subplots(figsize=(3.2, 3.2), dpi=120)
    ax2.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    xs = (np.arange(1, 8192, 2) + 0.5) / 8192.0
    m2 = ax2.datashade(
        xs,
        np.full_like(xs, 0.5),
        categories=np.zeros(len(xs), dtype=np.uint32),
        color_key=["red"],
        nx=8192,
        ny=5,
    )
    assert m2.total_binned == 4096
    area2 = _crop_plot_box(
        fig2, _decode_png_rgba(fig2.to_png(dpi=120, backend=backend)).astype(np.int32)
    )
    assert (area2[:, :, 0] - area2[:, :, 1] > 32).any()

    # Single-bin 10k-point hot spot remains visible without dynspread
    fig_blank, ax_blank = plt.subplots(figsize=(3.2, 3.2), dpi=120)
    ax_blank.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax_blank.datashade([], [])
    blank = _decode_png_rgba(fig_blank.to_png(dpi=120, backend=backend))

    fig3, ax3 = plt.subplots(figsize=(3.2, 3.2), dpi=120)
    ax3.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x3 = np.full(10_000, 0.15)
    m3 = ax3.datashade(x3, x3)
    assert m3.total_binned == 10_000
    assert (_decode_png_rgba(fig3.to_png(dpi=120, backend=backend)) != blank).any()


def test_round2_grouped_lines_inputs_live_colorbar_sync_and_skew():
    """Permanent regressions for Round 2 QA: positional hue/by, 2D lists, RGB c/color,
    multiplicative log norm, live colorbar sync, bounded LUT reuse, 257-cat & skewed eq_hist."""
    data = {
        "x": [0.0, 1.0, 0.0, 1.0],
        "y": [0.1, 0.1, 0.9, 0.9],
        "k": ["a", "a", "b", "b"],
        "z": [0.0, 1.0, 2.0, 3.0],
    }

    # Positional hue and by
    for key in ("hue", "by"):
        fig, ax = plt.subplots()
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        ax.plot("x", "y", data=data, rasterize=True, nx=5, ny=5, **{key: "k"})
        px = _raster_pixels(fig)
        assert set(np.where(px[:, :, 3].any(axis=1))[0].tolist()) == {0, 4}

    # Nested 2D list y, multi-line values, hue-grouped values
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.plot([0.0, 1.0], [[0.1, 0.9], [0.1, 0.9]], rasterize=True, nx=5, ny=5)
    assert set(np.where(_raster_pixels(fig)[:, :, 3].any(axis=1))[0].tolist()) == {0, 4}

    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.plot(
        [0.0, 1.0],
        [0.1, 0.1],
        [0.0, 1.0],
        [0.9, 0.9],
        values=[1.0, 1.0, 2.0, 2.0],
        rasterize=True,
        nx=5,
        ny=5,
    )
    assert set(np.where(_raster_pixels(fig)[:, :, 3].any(axis=1))[0].tolist()) == {0, 4}

    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.plot(
        x="x", y="y", data=data, hue="k", values=data["z"], rasterize=True, nx=5, ny=5
    )
    assert set(np.where(_raster_pixels(fig)[:, :, 3].any(axis=1))[0].tolist()) == {0, 4}

    # Scatter color tuple, color list, per-point RGB c, and data column values="z"
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.scatter(
        [0.0, 1.0], [0.5, 0.5], color=(1.0, 0.0, 0.0), rasterize=True, nx=2, ny=1
    )
    assert _raster_pixels(fig)[0, :, :3].tolist() == [[255, 0, 0], [255, 0, 0]]

    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.scatter(
        [0.0, 1.0],
        [0.5, 0.5],
        c=[(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
        rasterize=True,
        nx=2,
        ny=1,
    )
    assert _raster_pixels(fig)[0, :, :3].tolist() == [[255, 0, 0], [0, 0, 255]]

    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax.scatter(
        [0.0, 1.0], [0.5, 0.5], color=["red", "blue"], rasterize=True, nx=2, ny=1
    )
    assert _raster_pixels(fig)[0, :, :3].tolist() == [[255, 0, 0], [0, 0, 255]]

    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    m_z = ax.scatter(x="x", y="y", data=data, values="z", rasterize=True, nx=5, ny=5)
    assert (m_z.vmin, m_z.vmax) == (0.0, 3.0)

    # True multiplicative log normalization: [100, 1000, 10000] == [1, 10, 100] midpoints
    mids = []
    for base in (1.0, 100.0):
        fig, ax = plt.subplots()
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        ax.scatter(
            [0.0, 0.5, 1.0],
            [0.5, 0.5, 0.5],
            c=[base, base * 10.0, base * 100.0],
            norm="log",
            rasterize=True,
            colorbar=True,
            nx=3,
            ny=1,
            min_alpha=1.0,
        )
        mids.append(_raster_pixels(fig)[0, 1, :3].tolist())
    assert mids[0] == mids[1] == [32, 144, 140]

    # Live colorbar sync across fig, ax, auto, queued, lognorm + bounded LUT reuse + cla cleanup
    for mode in ("fig", "ax", "auto", "queued", "lognorm"):
        fig, ax = plt.subplots()
        x_r = np.repeat([1.0, 10.0, 100.0], [1, 2, 100])
        kw: dict = {"nx": 3, "ny": 1}
        if mode == "lognorm":
            kw.update(agg="mean", values=x_r, norm="log")
        if mode == "auto":
            kw["colorbar"] = "r"
        m = ax.datashade(x_r, np.full_like(x_r, 0.5), **kw)
        if mode == "fig":
            fig.colorbar(m)
        elif mode != "auto":
            ax.colorbar(m, queue=(mode == "queued"))
        ax.format(xscale="log", xlim=(1.0, 100.0))
        ax.set_xlim(1.0, 10.0)
        bar = json.loads(fig.layout_json())["colorbars"][0]
        if mode == "lognorm":
            assert (bar["vmin"], bar["vmax"]) == (1.0, 10.0)
            assert bar["norm"] == "Log"
            assert not bar["colormap"].startswith("__datashade_")
            fig.colorbar(m, loc="bottom")
            bars = json.loads(fig.layout_json())["colorbars"]
            assert not bars[-1]["colormap"].startswith("__datashade_")
            assert bars[-1]["norm"] == "Log"
        else:
            assert (bar["vmin"], bar["vmax"]) == (1.0, 2.0)

    # 100 set_xlim calls do not grow custom_colormaps; cla() prunes orphaned LUT
    fig, ax = plt.subplots()
    ax.datashade([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], nx=3, ny=3)
    for i in range(100):
        ax.set_xlim(0.0, 1.0 + (i % 2))
    assert len(json.loads(fig.to_json())["custom_colormaps"]) == 1
    ax.cla()
    assert len(json.loads(fig.to_json())["custom_colormaps"]) == 0

    # 257-category palette preserves final blue stop in colorbar LUT
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    xs = np.linspace(0.0, 1.0, 257)
    ax.datashade(
        xs,
        np.full_like(xs, 0.5),
        nx=257,
        ny=1,
        categories=np.arange(257),
        color_key=["red"] * 256 + ["blue"],
        colorbar=True,
    )
    bar = json.loads(fig.layout_json())["colorbars"][0]
    lut = np.array(json.loads(fig.to_json())["custom_colormaps"][bar["colormap"]])
    assert [0, 0, 255, 255] in lut.tolist()

    # Extreme skew EqHist [1, 2, 10000] uses log-scaled colorbar LUT resolving count 2 cleanly
    fig, ax = plt.subplots()
    ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x_sk = np.repeat([0.15, 0.5, 0.85], [1, 2, 10000])
    ax.datashade(
        x_sk, np.full_like(x_sk, 0.5), nx=3, ny=1, colorbar=True, min_alpha=1.0
    )
    bar = json.loads(fig.layout_json())["colorbars"][0]
    lut = np.array(json.loads(fig.to_json())["custom_colormaps"][bar["colormap"]])
    assert bar["norm"] == "Log"
    idx_2 = round(255.0 * math.log(2.0) / math.log(10000.0))
    assert idx_2 >= 15
    assert np.all(
        np.abs(lut[idx_2, :3].astype(int) - _raster_pixels(fig)[0, 1, :3].astype(int))
        <= 3
    )


def test_round3_grouped_values_discrete_palette_boundary_sync_and_pruning():
    """Permanent regressions for Round 3 QA: array/NaN grouped values, exact discrete
    categorical colorbar colors, BoundaryNorm preservation on refresh, recursive/queued
    colormap protection on cla(), and bounded LUT count on alternating empty/nonempty zooms."""
    import re

    # 1. Weighted grouped lines with interleaved array hue/by and NaN keys
    for key in ("hue", "by"):
        for case in ("name", "array", "nan"):
            groups = np.array(
                [np.nan, 20, np.nan, 20] if case == "nan" else [10, 20, 10, 20]
            )
            d = {
                "x": [0, 0, 1, 1],
                "y": [0.1, 0.9, 0.1, 0.9],
                "k": groups,
                "z": [1, 10, 1, 10],
            }
            fig, ax = plt.subplots()
            ax.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
            ax.plot(
                "x",
                "y",
                data=d,
                values="z",
                rasterize=True,
                how="linear",
                nx=5,
                ny=5,
                min_alpha=1.0,
                **{key: "k" if case != "array" else groups},
            )
            px = _raster_pixels(fig)
            assert len(np.unique(px[0], axis=0)) == 1
            assert len(np.unique(px[-1], axis=0)) == 1
            assert not np.array_equal(px[0], px[-1])

    # 2. Exact discrete categorical colorbar stops match every category color 1:1
    for n in (2, 129, 256, 257, 300):
        fig, ax = plt.subplots()
        colors = [f"#{(i * 0x9E3779) % (1 << 24):06x}" for i in range(n)]
        ax.datashade(
            np.linspace(0.0, 1.0, n),
            np.full(n, 0.5),
            categories=np.arange(n),
            nx=n,
            ny=1,
            color_key=colors,
            colorbar=True,
            min_alpha=1.0,
        )
        stops = [
            s.lower() for s in re.findall('stop-color="([^"]+)"', fig.to_svg())[::2]
        ]
        assert stops == colors

    # 3. Categorical BoundaryNorm survives set_xlim refresh across all colorbar modes
    for mode in ("auto", "ax", "fig", "queued"):
        fig, ax = plt.subplots()
        xs = np.linspace(0.0, 1.0, 3)
        m = ax.datashade(
            xs,
            np.full(3, 0.5),
            nx=3,
            ny=1,
            categories=np.arange(3),
            color_key=["red", "green", "blue"],
            colorbar=(mode == "auto"),
            min_alpha=1.0,
        )
        if mode == "fig":
            fig.colorbar(m)
        elif mode in ("ax", "queued"):
            ax.colorbar(m, queue=(mode == "queued"))
        before = json.loads(fig.layout_json())["colorbars"][0]["norm"]
        assert before == {"Boundary": [0.0, 1.0, 2.0, 3.0]}
        ax.set_xlim(0.0, 1.0)
        assert json.loads(fig.layout_json())["colorbars"][0]["norm"] == before

    # 4. Clearing an unrelated subplot preserves main/panel/inset/twinx & queued LUTs
    for host in ("main", "panel", "inset", "twinx"):
        for queued in (False, True):
            fig, axs = plt.subplots(1, 2)
            a = axs[0]
            if host == "panel":
                a = a.panel("r", width=1.0)
            elif host == "inset":
                a = a.inset_axes([0.1, 0.1, 0.8, 0.8])
            elif host == "twinx":
                a = a.twinx()
            m = a.datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1)
            if queued:
                a.colorbar(m, queue=True)
            axs[1].cla()
            if not queued:
                a.colorbar(m)
            assert m.colormap in json.loads(fig.to_json())["custom_colormaps"]
            assert "<svg" in fig.to_svg()

    # Queued figure colorbar survives source axes cla()
    fig, ax = plt.subplots()
    m = ax.datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1)
    fig.colorbar(m, queue=True)
    ax.cla()
    assert "<svg" in fig.to_svg()

    # 5. Alternating empty/nonempty zooms with colorbar keep custom_colormaps bounded (<= 1)
    for how in ("eq_hist", "linear", "log"):
        for with_bar in (False, True):
            fig, ax = plt.subplots()
            ax.datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1, how=how, colorbar=with_bar)
            alt = (5.0, 6.0) if how == "eq_hist" else (1.0, 1.5)
            for i in range(100):
                ax.set_xlim(*(alt if i % 2 == 0 else (1.0, 2.0)))
            assert len(json.loads(fig.to_json())["custom_colormaps"]) <= 1


def test_round4_xarray_weights_pinned_queued_cmap_inset_cla_and_empty_values():
    """Permanent regressions for Round 4 QA: weighted xarray lines in both dim orders,
    explicitly pinned queued colormaps on empty zoom, inset descendant guide cleanup on
    parent cla(), and empty grouped lines rejecting dangling values."""
    # 1. Weighted xarray Dataset & DataArray in both (time, k) and (k, time) orders
    xr = pytest.importorskip("xarray")
    for by in ("hue", "by"):
        for order in (("time", "k"), ("k", "time")):
            for obj in ("dataset", "dataarray"):
                ds = xr.Dataset(
                    {
                        "y": (("time", "k"), [[0.1, 0.9], [0.1, 0.9]]),
                        "z": (("time", "k"), [[1.0, 10.0], [1.0, 10.0]]),
                    },
                    coords={"time": [0.0, 1.0], "k": ["a", "b"]},
                ).transpose(*order)
                fig, ax = plt.subplots()
                ax.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
                extra = (
                    {"data": ds, "y": "y", "values": "z"}
                    if obj == "dataset"
                    else {"data": ds.y, "values": ds.z}
                )
                ax.plot(
                    x="time",
                    rasterize=True,
                    how="linear",
                    nx=5,
                    ny=5,
                    min_alpha=1.0,
                    **extra,
                    **{by: "k"},
                )
                assert _raster_pixels(fig)[[0, -1], :, 0].tolist() == [
                    [253] * 5,
                    [68] * 5,
                ]

    # 2. Explicitly selected queued/live colormap survives empty zoom refresh
    for host in ("axes", "figure"):
        for kind in ("points", "lines"):
            for queue in (True, False):
                for explicit in (True, False):
                    fig, ax = plt.subplots()
                    m = ax.datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1, kind=kind)
                    original = m.colormap
                    target = fig if host == "figure" else ax
                    target.colorbar(
                        m, queue=queue, **({"cmap": original} if explicit else {})
                    )
                    ax.set_xlim(5.0, 6.0)
                    expected = original if explicit else m.colormap
                    assert "<svg" in fig.to_svg()
                    bars = json.loads(fig.layout_json())["colorbars"]
                    assert [b["colormap"] for b in bars] == [expected]

    # 3. Parent cla() removes inset guides (queued & materialized) and prunes LUTs
    for queue in (True, False):
        for cycles in (1, 5):
            fig, ax = plt.subplots()
            for i in range(cycles):
                old = ax.inset_axes([0.1, 0.1, 0.8, 0.8])
                m = old.datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1)
                old.colorbar(m, queue=queue, label=f"Removed {i}")
                ax.cla()
                if cycles > 1:
                    fig.to_svg()
            new = ax.inset_axes([0.1, 0.1, 0.8, 0.8])
            new.plot([1.0, 2.0], [1.0, 2.0])
            assert json.loads(fig.layout_json())["colorbars"] == []
            assert not json.loads(fig.to_json())["custom_colormaps"]

    # 4. Empty grouped lines reject mismatched dangling values
    for by in ("hue", "by", None):
        _, ax = plt.subplots()
        with pytest.raises(ValueError, match="(mismatched data lengths|values length)"):
            ax.plot(
                [],
                [],
                values=[42],
                rasterize=True,
                nx=2,
                ny=1,
                **({by: []} if by else {}),
            )


def test_round5_xarray_coord_numpy_label_align_and_pinned_zoom():
    """Permanent regressions for Round 5 QA: xarray coordinate weights, same-shaped NumPy
    weights, coordinate-label alignment/rejection, and pinned queued colorbar over 101 zooms."""
    xr = pytest.importorskip("xarray")

    for by in ("hue", "by"):
        for dataarray in (False, True):
            for time_first in (True, False):
                ds = xr.Dataset(
                    {
                        "y": (("time", "k"), [[0.1, 0.9]] * 3),
                        "z": (("time", "k"), [[1.0, 10.0]] * 3),
                    },
                    coords={"time": [0.0, 0.5, 1.0], "k": ["a", "b"]},
                )
                if not time_first:
                    ds = ds.transpose("k", "time")
                ds = ds.set_coords("z")
                extra = {"data": ds.y} if dataarray else {"data": ds, "y": "y"}
                for val in (
                    "z",
                    ds.z,
                    ds.z.transpose(),
                    ds.z.to_numpy(),
                    ds.z.sel(k=["b", "a"]),
                ):
                    fig, ax = plt.subplots()
                    ax.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
                    ax.plot(
                        x="time",
                        values=val,
                        how="linear",
                        rasterize=True,
                        nx=5,
                        ny=5,
                        min_alpha=1.0,
                        **extra,
                        **{by: "k"},
                    )
                    assert _raster_pixels(fig)[[0, -1], :, 0].tolist() == [
                        [253] * 5,
                        [68] * 5,
                    ]

                # Missing coordinate label raises ValueError
                _, ax_bad = plt.subplots()
                with pytest.raises(ValueError, match="missing coordinate label"):
                    ax_bad.plot(
                        x="time",
                        values=ds.z.sel(k=["a"]),
                        how="linear",
                        rasterize=True,
                        nx=5,
                        ny=5,
                        **extra,
                        **{by: "k"},
                    )

    # Pinned queued/materialized colorbar survives 101 alternating empty/nonempty zooms
    for kind in ("points", "lines"):
        for queue in (False, True):
            fig, ax = plt.subplots()
            m = ax.datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1, kind=kind)
            original = m.colormap
            fig.colorbar(m, cmap=original, queue=queue)
            for i in range(101):
                ax.set_xlim(*((5.0, 6.0) if i % 2 == 0 else (1.0, 2.0)))
            bars = json.loads(fig.layout_json())["colorbars"]
            assert [b["colormap"] for b in bars] == [original]
            assert list(json.loads(fig.to_json())["custom_colormaps"]) == [original]
            assert "<svg" in fig.to_svg()


def test_round6_xarray_temporal_labels_and_duplicate_coord_validation():
    """Permanent regressions for Round 6 QA: datetime64[ns]/timedelta64[ns]/datetime64[us]
    group labels, duplicate weight coordinate ValueError, and 2D permuted shared dims."""
    pd = pytest.importorskip("pandas")
    xr = pytest.importorskip("xarray")

    def _make_ds(groups):
        return xr.Dataset(
            {
                "y": (("time", "k"), [[0.1, 0.9]] * 3),
                "z": (("time", "k"), [[1.0, 10.0]] * 3),
            },
            coords={"time": [0.0, 0.5, 1.0], "k": groups},
        )

    def _run(ds, weights, by="hue"):
        fig, ax = plt.subplots()
        ax.format(grid=False, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        ax.plot(
            x="time",
            y="y",
            data=ds,
            values=weights,
            rasterize=True,
            how="linear",
            nx=5,
            ny=5,
            min_alpha=1.0,
            **{by: "k"},
        )
        return _raster_pixels(fig)[[0, -1], :, 0].tolist()

    for labels in (
        pd.date_range("2024-01-01", periods=2, freq="D"),
        np.array([10, 20], dtype="timedelta64[ns]"),
        np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[us]"),
        [1, 2],
    ):
        ds = _make_ds(labels)
        for by in ("hue", "by"):
            for w in ("z", ds.z, ds.z.isel(k=[1, 0]), ds.z.to_numpy()):
                assert _run(ds, w, by) == [[253] * 5, [68] * 5]

    ds_str = _make_ds(["a", "b"])
    for bad_w in (
        ds_str.z.assign_coords(time=[0.0, 0.0, 1.0]),
        ds_str.z.assign_coords(k=["a", "a"]),
        ds_str.z.isel(time=[0, 1]),
        ds_str.z.isel(k=[0]),
    ):
        with pytest.raises(ValueError):
            _run(ds_str, bad_w)

    ds_perm = _make_ds(["a", "b"])
    ds_perm["z"] = (("time", "k"), [[1.0, 10.0], [3.0, 8.0], [4.0, 6.0]])
    for by in ("hue", "by"):
        assert _run(ds_perm, ds_perm.z.isel(k=[1, 0], time=[2, 0, 1]), by) == _run(
            ds_perm, "z", by
        )


def test_round7_aliased_cmap_references_survive_zoom_and_clear():
    """Permanent regressions for Round 7 QA: `_r`, `_s`, `_r_s`, and uppercase aliases
    of `__datashade_*` colormaps survive empty zooms and sibling axes clears."""
    for kind in ("points", "lines"):
        for host in ("figure", "axes"):
            for queue in (True, False):
                for alias_fn in (
                    lambda k: k,
                    lambda k: k + "_r",
                    lambda k: k + "_s",
                    lambda k: k + "_r_s",
                    lambda k: k.upper(),
                ):
                    fig, ax = plt.subplots()
                    m = ax.datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1, kind=kind)
                    original = m.colormap
                    chosen = alias_fn(original)
                    (fig if host == "figure" else ax).colorbar(
                        m, cmap=chosen, queue=queue
                    )
                    ax.set_xlim(5.0, 6.0)
                    assert fig.to_svg().startswith("<svg")
                    assert original in json.loads(fig.to_json())["custom_colormaps"]
                    assert (
                        json.loads(fig.layout_json())["colorbars"][0]["colormap"]
                        == chosen
                    )

    for op in ("clear", "zoom"):
        for suffix in ("", "_r", "_s", "_r_s"):
            fig, axs = plt.subplots(ncols=2, share=False)
            m = axs[0].datashade([1, 2, 2], [0.5] * 3, nx=3, ny=1)
            original = m.colormap
            axs[1].imshow([[0.0, 1.0], [2.0, 3.0]], cmap=original + suffix)
            assert fig.to_svg().startswith("<svg")
            if op == "clear":
                axs[0].cla()
            else:
                axs[0].set_xlim(5.0, 6.0)
            assert fig.to_svg().startswith("<svg")
            assert original in json.loads(fig.to_json())["custom_colormaps"]


def test_round8_shared_lut_ownership_and_discrete_cat_aliases():
    """Permanent regressions for Round 8 QA: borrowed datashade colormap on panel 2 never
    mutates panel 1's colorbar LUT on repeat zooms, and uppercase / `_R` / `_s` / `_R_s`
    categorical aliases preserve exact discrete RGB stops."""
    import re

    # 1. Categorical aliases preserve exact discrete colors
    for alias in ("", "_R", "upper", "upper_R", "_s", "_R_s"):
        fig, ax = plt.subplots()
        m = ax.datashade(
            [0.0, 1.0],
            [0.5, 0.5],
            categories=[0, 1],
            color_key=["#ff0000", "#0000ff"],
            nx=2,
            ny=1,
            min_alpha=1.0,
        )
        name = m.colormap
        chosen = name.upper() + alias[5:] if alias.startswith("upper") else name + alias
        fig.colorbar(m, cmap=chosen, queue=True)
        ax.set_xlim(5.0, 6.0)
        stops = [
            s.lower() for s in re.findall('stop-color="([^"]+)"', fig.to_svg())[::2]
        ]
        if alias in ("_s", "_R_s"):
            assert sorted(stops) == ["#0000ff", "#ff0000"]
        else:
            expected = (
                ["#0000ff", "#ff0000"]
                if alias.endswith("_R")
                else ["#ff0000", "#0000ff"]
            )
            assert stops == expected

    # 2. Panel 2 borrowing panel 1's datashade cmap never mutates panel 1's LUT or raster
    for how in ("power(2)", "cbrt", "linear"):
        for empty in (True, False):
            fig, axs = plt.subplots(ncols=2, share=False)
            m = axs[0].datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1)
            axs[0].colorbar(m, loc="b", queue=False)
            if empty:
                axs[1].set_xlim(5.0, 6.0)
            else:
                axs[1].set_xlim(0.0, 1.0)
            axs[1].datashade(
                [0, 0.5, 0.5, 1, 1, 1],
                [0.5] * 6,
                nx=3,
                ny=1,
                cmap=m.colormap,
                how=how,
            )
            snaps = []
            for step in range(5):
                if step:
                    axs[1].set_xlim(0.0, 1.0)
                doc = json.loads(fig.to_json())
                snaps.append(
                    (
                        doc["axes"][0],
                        doc["custom_colormaps"][m.colormap][128],
                        doc["axes"][1]["series"][0]["GeoRaster"]["rgba"][4:8],
                    )
                )
            assert snaps[0][0] == snaps[-1][0]
            assert snaps[0][1] == snaps[-1][1]
            assert snaps[1][2] == snaps[-1][2]


def test_round9_borrower_live_input_cmap_survives_source_refresh_and_clear():
    """Permanent regressions for Round 9 QA: a sibling panel's live datashade input
    colormap survives source refreshes, offscreen zooms, clears, and clear-and-redraws,
    and is released cleanly once all consumers are cleared."""
    for how in ("eq_hist", "power(2)", "linear"):
        for alias in (False, True):
            for action in (
                "refresh",
                "offscreen",
                "recompute",
                "clear",
                "clear-redraw",
            ):
                fig, axs = plt.subplots(ncols=2, share=False)
                m = axs[0].datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1)
                if action == "refresh":
                    axs[0].colorbar(m, loc="b", queue=False)
                cmap_in = m.colormap.upper() + "_R" if alias else m.colormap
                axs[1].set_xlim(0.0, 1.0)
                axs[1].datashade(
                    [0, 0.5, 0.5, 1, 1, 1],
                    [0.5] * 6,
                    nx=3,
                    ny=1,
                    cmap=cmap_in,
                    how=how,
                )
                before = json.loads(fig.to_json())["axes"][1]["series"][0]["GeoRaster"][
                    "rgba"
                ]
                if action == "refresh":
                    axs[0].set_xlim(0.0, 1.0)
                elif action == "offscreen":
                    axs[0].set_xlim(5.0, 6.0)
                elif action == "recompute":
                    axs[0].set_xlim(0.5, 1.0)
                else:
                    axs[0].cla()
                    if action == "clear-redraw":
                        axs[0].datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1, cmap="magma")
                axs[1].set_xlim(0.0, 1.0)
                after = json.loads(fig.to_json())["axes"][1]["series"][0]["GeoRaster"][
                    "rgba"
                ]
                assert after == before
                axs[1].cla()
                axs[0].cla()
                assert not json.loads(fig.to_json()).get("custom_colormaps")

    # Single-panel colorbar stays bounded at 1 LUT across 100 refreshes
    for guide in ("axes", "figure", "queued"):
        fig, ax = plt.subplots()
        m = ax.datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1)
        host = ax if guide == "axes" else fig
        host.colorbar(m, loc="b", queue=(guide == "queued"))
        for step in range(100):
            ax.set_xlim(0.0 if step % 2 else 0.5, 1.0)
            doc = json.loads(fig.to_json())
            assert list(doc["custom_colormaps"]) == [m.colormap]
            assert doc["guides"][0]["Colorbar"]["colormap"] == m.colormap


def test_round10_delaxes_and_figure_clear_nested_subtree_lifecycle():
    """Permanent regressions for Round 10 QA: delaxes releases all deleted descendant
    subtrees (panels/twins/extra/insets), purges their queued guides & LUTs, releases
    numpy input arrays for GC, and fig.clear() erases nested twin/panel datashade layers."""
    import gc
    import weakref

    def _make_child(parent, kind):
        if kind == "main":
            return parent
        if kind == "extra":
            parent.twinx()
            return parent.twinx()
        cur = parent
        for part in kind.split("_"):
            if part == "inset":
                cur = cur.inset_axes([0.1, 0.1, 0.4, 0.4])
            elif part == "panel":
                cur = cur.panel("r")
            else:
                cur = getattr(cur, part)()
        return cur

    kinds = (
        "main",
        "inset",
        "panel",
        "twinx",
        "twiny",
        "extra",
        "panel_inset",
        "inset_panel",
    )
    for kind in kinds:
        # 1. delaxes releases deleted descendant input arrays and queued guides
        fig, axs = plt.subplots(ncols=2, share=False)
        m = axs[0].datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1)
        sub = _make_child(axs[1], kind)
        x = np.array([0.0, 0.5, 0.5, 1.0, 1.0, 1.0])
        ref = weakref.ref(x)
        sub.set_xlim(0.0, 1.0)
        other = sub.datashade(x, [0.5] * 6, nx=3, ny=1, cmap=m.colormap)
        sub.colorbar(other, queue=True)
        fig.delaxes(axs[1])
        assert not json.loads(fig.to_json()).get("guides")
        axs[0].cla()
        del sub, axs, x, other, m
        gc.collect()
        assert ref() is None
        assert not json.loads(fig.to_json()).get("custom_colormaps")

        # 2. fig.clear() erases nested twin/panel/inset datashade layers cleanly
        fig2, axs2 = plt.subplots(ncols=2, share=False)
        m2 = axs2[0].datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1)
        sub2 = _make_child(axs2[1], kind)
        sub2.datashade([0, 0.5, 1], [0.5] * 3, nx=3, ny=1, cmap=m2.colormap)
        fig2.clear()
        assert fig2.to_json().count('"GeoRaster"') == 0
        assert "<image" not in fig2.to_svg()
        assert not json.loads(fig2.to_json()).get("custom_colormaps")

    # 3. Repeated child create/delete cycles stay at 0 leaked tables
    fig3, parent = plt.subplots()
    for _ in range(10):
        tw = parent.twinx()
        tw.datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1)
        fig3.delaxes(tw)
    assert not json.loads(fig3.to_json()).get("custom_colormaps")


def test_round11_deleted_inset_id_reuse_does_not_corrupt_unrelated_panel():
    """Permanent regressions for Round 11 QA: deleting an inset detaches Python wrapper
    references for GC and cla() trusts only Rust's authoritative descendant set so a
    reused axes ID on an unrelated sibling panel keeps its zoom and queued colorbar."""
    import gc
    import weakref

    for kind in ("twiny", "twinx", "panel", "inset"):
        for queue in (True, False):
            fig, axs = plt.subplots(ncols=2, share=False)
            old = axs[0].inset_axes([0.1, 0.1, 0.4, 0.4], transform="data")
            old_ref = weakref.ref(old)
            fig.delaxes(old)
            del old
            gc.collect()
            assert old_ref() is None
            assert not axs[0]._insets
            assert not axs[0]._data_insets

            if kind == "inset":
                right = axs[1].inset_axes([0.1, 0.1, 0.4, 0.4])
            elif kind == "panel":
                right = axs[1].panel("r")
            else:
                right = getattr(axs[1], kind)()
            right.set_xlim(0.0, 1.0)
            x = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.7, 0.7, 0.9, 0.9, 0.9]
            m = right.datashade(x, [0.5] * len(x), nx=3, ny=1, min_alpha=1.0)
            right.colorbar(m, loc="b", queue=queue)

            # Clearing axs[0] must NOT touch right even though right reused old's axes ID
            axs[0].cla()
            right.set_xlim(0.5, 1.0)
            assert m.total_binned == 7
            assert len(json.loads(fig.to_json()).get("guides", [])) == 1


def test_round12_twin_child_gc_and_foreign_delaxes_guard():
    """Permanent regressions for Round 12 QA: surviving twins without datashade layers
    detach deleted inset/panel children for GC, axes-fraction replacements keep fixed
    bounds, and foreign delaxes raises ValueError without mutating either figure."""
    import gc
    import weakref

    # 1. Surviving twins without datashade layers detach deleted children cleanly
    for host_kind in ("twinx", "twiny", "extra"):
        for child_kind in ("inset", "data", "panel"):
            fig, main = plt.subplots()
            if host_kind == "extra":
                main.twinx()
                parent = main.twinx()
            else:
                parent = getattr(main, host_kind)()
            parent.set_xlim(0.0, 1.0)
            parent.set_ylim(0.0, 1.0)
            refs = []
            for _ in range(5):
                if child_kind == "panel":
                    sub = parent.panel("r")
                else:
                    sub = parent.inset_axes(
                        [0.1, 0.1, 0.4, 0.4],
                        transform="data" if child_kind == "data" else "axes",
                    )
                refs.append(weakref.ref(sub))
                sub.datashade([0, 1, 1], [0.5] * 3, nx=3, ny=1)
                fig.delaxes(sub)
                del sub
            gc.collect()
            assert sum(r() is not None for r in refs) == 0
            assert not parent._insets
            assert not parent._data_insets
            assert sum(map(len, parent._panel_dict.values())) == 0
            assert not json.loads(fig.to_json()).get("custom_colormaps")

    # 2. Foreign delaxes raises ValueError without mutating either figure
    for kind in ("main", "inset", "panel", "twinx"):
        source, a = plt.subplots()
        other, _ = plt.subplots()
        if kind == "main":
            host = a
        elif kind == "panel":
            host = a.panel("r")
        elif kind == "twinx":
            host = a.twinx()
        else:
            host = a.inset_axes([0.1, 0.1, 0.4, 0.4])
        m = host.datashade([0, 0.5, 1], [0.5] * 3, nx=3, ny=1)
        before_source = json.loads(source.to_json())
        before_other = json.loads(other.to_json())
        with pytest.raises(ValueError, match="does not belong"):
            other.delaxes(host)
        assert json.loads(source.to_json()) == before_source
        assert json.loads(other.to_json()) == before_other
        host.set_xlim(0.5, 1.0)
        assert m.total_binned == 2
