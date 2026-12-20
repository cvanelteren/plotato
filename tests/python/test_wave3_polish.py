"""Regression tests for Wave 3 core and Python polish fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import plotato as pl
from PIL import Image
from plotato.animation import ArtistAnimation, FuncAnimation, save_gif
from plotato.axes import Mappable
from plotato.card import _get_axes_geometry, _is_dark_axes, draw_card
from plotato.extra_plots import (
    _find_axes_bounds_from_layout,
    _find_axes_display_scale,
    _find_axes_layout_entry,
)


# ---------------------------------------------------------------------------
# 1. Twinned axes layout walker (twin_x, twin_y, extra_twins)
# ---------------------------------------------------------------------------


def test_twin_axes_layout_bounds_and_display_scale() -> None:
    fig, ax = pl.subplots(figsize=(4.0, 3.0))
    ax.plot([0.0, 10.0], [0.0, 100.0])

    tx = ax.twinx()
    tx.plot([0.0, 10.0], [200.0, 400.0])

    ty = ax.twiny()
    ty.plot([50.0, 70.0], [0.0, 100.0])

    tx2 = ax.twinx()
    tx2.plot([0.0, 10.0], [-20.0, 20.0])

    host_bounds = _find_axes_bounds_from_layout(ax)
    tx_bounds = _find_axes_bounds_from_layout(tx)
    ty_bounds = _find_axes_bounds_from_layout(ty)
    tx2_bounds = _find_axes_bounds_from_layout(tx2)

    assert host_bounds is not None
    assert tx_bounds is not None
    assert ty_bounds is not None
    assert tx2_bounds is not None

    # twin_x shares host x_bounds and uses its own y_bounds
    assert tx_bounds[0] == host_bounds[0]
    assert tx_bounds[1][0] <= 200.0 and tx_bounds[1][1] >= 400.0

    # twin_y shares host y_bounds and uses its own x_bounds
    assert ty_bounds[1] == host_bounds[1]
    assert ty_bounds[0][0] <= 50.0 and ty_bounds[0][1] >= 70.0

    # extra_twins entry resolves cleanly with host x_bounds and its own y_bounds
    assert tx2_bounds[0] == host_bounds[0]
    assert tx2_bounds[1][0] <= -20.0 and tx2_bounds[1][1] >= 20.0

    # Display scale must resolve real canvas points/data-unit instead of (1.0, -1.0)
    xs = np.array([0.0, 10.0])
    ys = np.array([200.0, 400.0])
    sx_tx, sy_tx = _find_axes_display_scale(tx, xs, ys)
    assert sx_tx > 0.0 and sy_tx < 0.0
    assert not (
        math.isclose(sx_tx, 1.0, abs_tol=1e-9)
        and math.isclose(sy_tx, -1.0, abs_tol=1e-9)
    )

    sx_ty, sy_ty = _find_axes_display_scale(
        ty, np.array([50.0, 70.0]), np.array([0.0, 100.0])
    )
    assert sx_ty > 0.0 and sy_ty < 0.0
    assert not (
        math.isclose(sx_ty, 1.0, abs_tol=1e-9)
        and math.isclose(sy_ty, -1.0, abs_tol=1e-9)
    )

    tx2_entry = _find_axes_layout_entry(tx2)
    assert tx2_entry is not None
    assert tx2_entry.get("plot_box") is not None

    # High-level helpers (`axline`, `curvedtext`) work cleanly on twinx()
    tx.axline((1.0, 220.0), slope=15.0, color="#d62728")
    tx.curvedtext(
        np.linspace(1.0, 9.0, 12),
        np.linspace(240.0, 360.0, 12),
        "Twin Curve",
        fontsize=8.0,
    )
    svg = fig.to_svg()
    assert "<svg" in svg
    assert "T" in svg


# ---------------------------------------------------------------------------
# 2. Single layout_json() decode in card.py
# ---------------------------------------------------------------------------


def test_draw_card_decodes_layout_json_at_most_once() -> None:
    fig, ax = pl.subplots(figsize=(4.0, 2.6))
    ax.plot([0.0, 10.0], [0.0, 20.0])

    # Wrap the native handle to count layout_json() calls precisely
    real_handle = ax._handle
    calls = {"layout_json": 0}

    class _CountingHandle:
        def __getattr__(self, name: str):
            return getattr(real_handle, name)

        def layout_json(self) -> str:
            calls["layout_json"] += 1
            return real_handle.layout_json()

    ax._handle = _CountingHandle()
    try:
        # Python rendering path (coords="axes" + wrap_chars forces full Python layout + theme check)
        handle = draw_card(
            ax,
            0.45,
            0.45,
            0.48,
            0.44,
            subtitle="SINGLE DECODE",
            title="Perf check",
            body="Decodes layout_json at most once even on autoscaled axes.",
            coords="axes",
            wrap_chars=24,
            shadow=True,
            accent="#2b5b84",
        )
        assert handle.coords == "axes"
        assert calls["layout_json"] <= 1, (
            f"Expected at most 1 layout_json() call, got {calls['layout_json']}"
        )

        # Direct helper calls with default layout=None still work
        calls["layout_json"] = 0
        assert _is_dark_axes(ax) is False
        assert calls["layout_json"] == 1

        calls["layout_json"] = 0
        xlim, ylim, pb_w, pb_h, has_bounds = _get_axes_geometry(ax)
        assert calls["layout_json"] == 1
        assert xlim[1] > xlim[0] and ylim[1] > ylim[0]
        assert pb_w > 1.0 and pb_h > 1.0 and has_bounds is True
    finally:
        ax._handle = real_handle

    svg = fig.to_svg()
    assert "Perf check" in svg


# ---------------------------------------------------------------------------
# 3. 3D bar3d & voxels vmin/vmax parity
# ---------------------------------------------------------------------------


def test_bar3d_and_voxels_preserve_explicit_vmin_vmax() -> None:
    # bar3d with explicit cmap + vmin/vmax
    fig1, ax1 = pl.subplots(projection="3d")
    m1 = ax1.bar3d(
        [0.0, 1.0, 2.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        0.6,
        0.6,
        [2.0, 5.0, 8.0],
        cmap="viridis",
        vmin=-10.0,
        vmax=20.0,
    )
    assert isinstance(m1, Mappable)
    assert math.isclose(m1.vmin, -10.0, abs_tol=1e-12)
    assert math.isclose(m1.vmax, 20.0, abs_tol=1e-12)
    assert "<svg" in fig1.to_svg()

    # bar3d with numeric color array (5 bars, not an RGB/RGBA tuple) + explicit vmin/vmax
    fig2, ax2 = pl.subplots(projection="3d")
    m2 = ax2.bar3d(
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, 1.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        0.5,
        0.5,
        [1.0, 2.0, 3.0, 4.0, 5.0],
        color=[10.0, 20.0, 30.0, 40.0, 50.0],
        vmin=0.0,
        vmax=100.0,
    )
    assert isinstance(m2, Mappable)
    assert math.isclose(m2.vmin, 0.0, abs_tol=1e-12)
    assert math.isclose(m2.vmax, 100.0, abs_tol=1e-12)
    assert "<svg" in fig2.to_svg()

    # voxels with cmap + explicit vmin/vmax
    filled = np.zeros((3, 3, 3), dtype=bool)
    filled[0, 0, 0] = True
    filled[1, 1, 1] = True
    filled[2, 2, 2] = True

    fig3, ax3 = pl.subplots(projection="3d")
    m3 = ax3.voxels(filled, cmap="plasma", vmin=-2.0, vmax=5.0)
    assert isinstance(m3, Mappable)
    assert math.isclose(m3.vmin, -2.0, abs_tol=1e-12)
    assert math.isclose(m3.vmax, 5.0, abs_tol=1e-12)
    assert "<svg" in fig3.to_svg()

    # voxels with 3D numeric facecolors + explicit vmin/vmax
    vals = np.arange(27, dtype=np.float64).reshape((3, 3, 3))
    fig4, ax4 = pl.subplots(projection="3d")
    m4 = ax4.voxels(filled, facecolors=vals, cmap="coolwarm", vmin=-5.0, vmax=50.0)
    assert isinstance(m4, Mappable)
    assert math.isclose(m4.vmin, -5.0, abs_tol=1e-12)
    assert math.isclose(m4.vmax, 50.0, abs_tol=1e-12)
    assert "<svg" in fig4.to_svg()


# ---------------------------------------------------------------------------
# 4. Streaming memory-safe animation export (save_gif & to_html)
# ---------------------------------------------------------------------------


def test_animation_streaming_save_gif_and_to_html(tmp_path: Path) -> None:
    frames = [
        np.full((24, 32, 4), [int(i * 50) % 256, 80, 160, 255], dtype=np.uint8)
        for i in range(4)
    ]

    # Verify ArtistAnimation streams via _iter_rgba_frames without buffering all via _render_rgba_frames
    class _SpyArtistAnimation(ArtistAnimation):
        def _render_rgba_frames(self, *args, **kwargs):
            raise AssertionError(
                "save_gif/to_html should stream via _iter_rgba_frames, not _render_rgba_frames"
            )

    anim = _SpyArtistAnimation(None, frames, interval=100, repeat=True, dpi=72)

    gif_path = tmp_path / "stream.gif"
    out_gif = anim.save_gif(gif_path, fps=10, dpi=72)
    assert out_gif == gif_path
    assert gif_path.exists() and gif_path.stat().st_size > 0
    with Image.open(gif_path) as img:
        assert img.format == "GIF"
        assert getattr(img, "n_frames", 1) == 4
        assert img.size == (32, 24)

    html = anim.to_html(fps=10, dpi=72)
    assert "data:image/png;base64," in html
    assert html.count("data:image/png;base64,") >= 4
    assert 'width="32" height="24"' in html
    assert "1 / 4" in html

    # Verify save() with progress_callback also streams and reports all frames
    seen: list[tuple[int, int]] = []
    html_path = tmp_path / "stream.html"
    anim.save(html_path, progress_callback=lambda i, n: seen.append((i, n)))
    assert html_path.exists() and "data:image/png;base64," in html_path.read_text(
        encoding="utf-8"
    )
    assert seen == [(0, 4), (1, 4), (2, 4), (3, 4)]

    # Verify _render_rgba_frames remains intact on base class and FuncAnimation works end-to-end
    fig, ax = pl.subplots(figsize=(2.0, 1.5))

    def _update(step: int):
        ax.clear()
        ax.plot([0.0, 1.0, 2.0], [0.0, float(step + 1), 0.5])

    func_anim = FuncAnimation(fig, _update, frames=3, interval=100, dpi=60)
    direct_frames = func_anim._render_rgba_frames(dpi=60, fast=True)
    assert len(direct_frames) == 3
    assert all(f.ndim == 3 and f.shape[2] == 4 for f in direct_frames)

    func_gif = tmp_path / "func_stream.gif"
    save_gif(func_anim, func_gif, fps=10, dpi=60)
    with Image.open(func_gif) as img:
        assert getattr(img, "n_frames", 1) == 3

    func_html = func_anim.to_html(fps=10, dpi=60)
    assert "1 / 3" in func_html
    assert func_html.count("data:image/png;base64,") >= 3
