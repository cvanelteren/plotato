"""Tests for Plotato's 60-120 FPS ring-buffer streaming telemetry engine."""

from __future__ import annotations

import importlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import plotato as plt
from plotato import StreamLoopStats, StreamPlot, StreamSyncInfo
from plotato import viewer as viewer_mod

figure_mod = importlib.import_module("plotato.figure")


def test_single_channel_append_extend_wraparound_and_clear() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=96)
    stream = ax.stream_plot(
        capacity=8,
        window=None,
        label="Sensor A",
        color="#2b5b84",
        downsample="none",
    )
    assert isinstance(stream, StreamPlot)
    assert stream.capacity == 8
    assert stream.channel_count == 1
    assert len(stream) == 0
    assert stream.total_pushed == 0
    assert stream.window_bounds is None

    stream.append(0.0, 1.0).append(1.0, 2.0)
    assert len(stream) == 2
    assert stream.total_pushed == 2

    xs = np.arange(2.0, 12.0, dtype=np.float64)
    ys = xs * 2.0
    stream.extend(xs, ys)
    assert len(stream) == 8
    assert stream.total_pushed == 12

    snap_x, snap_y = stream.snapshot_data()
    np.testing.assert_allclose(snap_x, np.arange(4.0, 12.0))
    np.testing.assert_allclose(snap_y, np.arange(4.0, 12.0) * 2.0)

    bounds = stream.window_bounds
    assert bounds is not None
    assert bounds[0] == pytest.approx((4.0, 11.0))

    stream.clear()
    assert len(stream) == 0
    assert stream.capacity == 8
    assert stream.window_bounds is None


def test_multi_channel_numpy_batching_and_shapes() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.5), dpi=96)
    stream = ax.stream_plot(
        capacity=64,
        window=20.0,
        labels=["Ch0", "Ch1", "Ch2"],
        colors=["#1f77b4", "#ff7f0e", "#2ca02c"],
        downsample="none",
    )
    assert stream.channel_count == 3

    # Scalar append with 3-element vector
    stream.append(0.0, [1.0, 2.0, 3.0])
    assert len(stream) == 1

    # C-contiguous (n_channels, n_samples) float64 zero-copy path
    xs1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    ys1 = np.ascontiguousarray(
        np.vstack([xs1, xs1 + 10.0, xs1 + 20.0]), dtype=np.float64
    )
    stream.extend(xs1, ys1)
    assert len(stream) == 5

    # (n_samples, n_channels) layout
    xs2 = np.array([5.0, 6.0], dtype=np.float64)
    ys2 = np.column_stack([xs2, xs2 + 10.0, xs2 + 20.0])
    stream.extend(xs2, ys2)
    assert len(stream) == 7

    # Sequence of 1D arrays (including float32 conversion)
    xs3 = np.array([7.0, 8.0], dtype=np.float32)
    stream.extend(
        xs3,
        [
            np.array([7.0, 8.0], dtype=np.float32),
            np.array([17.0, 18.0], dtype=np.float32),
            np.array([27.0, 28.0], dtype=np.float32),
        ],
    )
    assert len(stream) == 9

    sx, sy = stream.snapshot_data()
    assert sx.shape == (9,)
    assert sy.shape == (3, 9)
    np.testing.assert_allclose(sx, np.arange(9.0))
    np.testing.assert_allclose(sy[0, 1:], np.arange(1.0, 9.0))
    np.testing.assert_allclose(sy[1, 1:], np.arange(11.0, 19.0))
    np.testing.assert_allclose(sy[2, 1:], np.arange(21.0, 29.0))

    svg = stream.render_svg()
    assert svg.startswith("<svg")
    png = stream.render_png(dpi=96)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_downsampling_minmax_lttb_and_nan_breaks() -> None:
    n = 8000
    xs = np.linspace(0.0, 8.0, n, dtype=np.float64)
    ys = np.sin(2.0 * np.pi * 5.0 * xs)
    ys[1234] = 42.0  # Extreme spike
    ys[4000:4010] = np.nan  # Telemetry dropout

    fig_mm, ax_mm = plt.subplots()
    s_mm = ax_mm.stream_plot(capacity=n, downsample="minmax", max_points=300)
    s_mm.extend(xs, ys)
    mx, my = s_mm.snapshot_data()
    assert len(mx) <= 305
    assert np.nanmax(my) == pytest.approx(42.0)
    assert np.isnan(my).any()

    fig_lttb, ax_lttb = plt.subplots()
    s_lttb = ax_lttb.stream_plot(capacity=n, downsample="lttb", max_points=300)
    s_lttb.extend(xs, ys)
    lx, ly = s_lttb.snapshot_data()
    assert len(lx) <= 305
    assert np.isnan(ly).any()


def test_sliding_window_cached_layout_and_snapshots(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=96)
    ax.format(
        title="Streaming Telemetry",
        xlabel="Time ($t$)",
        ylabel="Amplitude ($y_t$)",
        grid=True,
    )
    stream = ax.stream_plot(
        capacity=8192,
        window=20.0,
        ylim=(-1.5, 1.5),
        label="Signal",
        downsample="minmax",
        max_points=1024,
    )

    # First batch inside initial 20s window
    t0 = np.linspace(0.0, 5.0, 500, dtype=np.float64)
    stream.extend(t0, np.sin(t0))
    rgba0 = stream.render_rgba(dpi=96)
    assert rgba0.ndim == 3 and rgba0.shape[2] == 4
    assert rgba0.dtype == np.uint8
    assert stream.layout_solve_count == 1

    # Subsequent batches within stationary initial window + fixed ylim reuse cached layout!
    for k in range(1, 6):
        tk = np.linspace(5.0 + (k - 1) * 1.0, 5.0 + k * 1.0, 100, dtype=np.float64)
        stream.extend(tk, np.sin(tk))
        rgba_k = stream.render_rgba(dpi=96)
        assert rgba_k.shape == rgba0.shape
    assert stream.layout_solve_count == 1

    # Regular Figure exports auto-sync dirty streams cleanly
    t_slide = np.linspace(20.0, 25.0, 200, dtype=np.float64)
    stream.extend(t_slide, np.cos(t_slide))
    svg_path = tmp_path / "telemetry.svg"
    png_path = tmp_path / "telemetry.png"
    fig.save(svg_path)
    fig.save(png_path)
    assert svg_path.read_text(encoding="utf-8").startswith("<svg")
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_frame_delta_protocol_and_embed_html_hook() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=96)
    stream = ax.stream_plot(capacity=256, window=10.0, label="Telemetry")
    xs = np.linspace(0.0, 4.0, 40, dtype=np.float64)
    stream.extend(xs, np.sin(xs))

    delta = stream.frame_delta()
    assert delta["protocol_version"] == 1
    assert len(delta["streams"]) == 1
    sd = delta["streams"][0]
    assert sd["axes_id"] == ax._id
    assert sd["len"] == 40
    assert len(sd["channels"]) == 1
    assert len(sd["channels"][0]["x"]) == 40

    # No new pushes -> empty delta streams
    delta_empty = stream.frame_delta()
    assert delta_empty["streams"] == []

    # Interactive embed HTML includes the streaming delta JS protocol hook
    html = fig.to_embed_html(include_js=True)
    assert "__plotatoApplyStreamDelta" in html


def test_headless_run_loop_and_live_viewer_integration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakePopen:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            self.cmd = list(cmd)
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = 0
            return 0

    monkeypatch.setattr(figure_mod, "_is_zmq_notebook_kernel", lambda: False)
    monkeypatch.setattr(
        viewer_mod, "_find_native_viewer_binary", lambda: "/usr/local/bin/plotato-view"
    )
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: _FakePopen(cmd, **kw))

    prev_mode = plt.get_show_mode()
    plt.set_show_mode("auto")
    try:
        fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=96)
        stream = ax.stream_plot(
            capacity=1024,
            window=10.0,
            ylim=(-1.5, 1.5),
            label="Live",
            auto_refresh=True,
            refresh_hz=1000.0,
        )
        fig.show(block=False)
        assert fig._live_viewer is not None
        spec_path = fig._live_viewer.spec_path

        stream.append(0.0, 0.25)
        sync_info = stream.flush()
        assert isinstance(sync_info, StreamSyncInfo)
        doc = json.loads(spec_path.read_text(encoding="utf-8"))
        line_x = doc["axes"][0]["series"][0]["Line"]["x"]
        assert line_x == [0.0]

        # Run headless frame loop over a callable chunk source
        captured_shapes: list[tuple[int, ...]] = []

        def _chunk_source(i: int) -> tuple[np.ndarray, np.ndarray]:
            base = 0.1 + i * 0.1
            xs = np.linspace(base, base + 0.09, 10, dtype=np.float64)
            return xs, np.sin(xs * 3.0)

        stats = stream.run_loop(
            _chunk_source,
            max_frames=10,
            render_mode="rgba",
            dpi=96,
            on_frame=lambda _i, img: captured_shapes.append(img.shape),
        )
        assert isinstance(stats, StreamLoopStats)
        assert stats.frames == 10
        assert stats.samples_pushed == 100
        assert len(captured_shapes) == 10
        assert stats.fps > 0.0

        fig.close()
    finally:
        plt.set_show_mode(prev_mode)


def test_python_steady_state_throughput_within_120fps_budget() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.5), dpi=96)
    stream = ax.stream_plot(
        capacity=16384,
        window=100.0,
        ylim=(-2.0, 2.0),
        label="Bench",
        downsample="minmax",
        max_points=1024,
    )
    # Warm up past initial layout
    warm_x = np.linspace(0.0, 5.0, 1000, dtype=np.float64)
    stream.extend(warm_x, np.sin(warm_x))
    _ = stream.render_rgba(dpi=96)
    assert stream.layout_solve_count == 1

    # Measure steady-state push_batch + sync + delta prep (strictly inside 8.3ms budget)
    bx = np.empty(128, dtype=np.float64)
    by = np.empty(128, dtype=np.float64)
    t = 5.0
    t0 = time.perf_counter()
    ticks = 120
    for _ in range(ticks):
        bx[:] = np.linspace(t, t + 0.1, 128)
        by[:] = np.sin(bx * 2.0)
        t += 0.1
        stream.extend(bx, by)
        info = stream.flush()
        assert info.updated
        assert not info.layout_dirty
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_tick_ms = elapsed_ms / ticks
    assert per_tick_ms < 8.3, (
        f"steady-state extend+flush took {per_tick_ms:.3f} ms/tick"
    )
