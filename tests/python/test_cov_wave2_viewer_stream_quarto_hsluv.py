"""Wave 2 behavioral coverage tests for viewer, streaming, quarto, hsluv, and 2D axes plots."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import plotato as plt
from plotato.hsluv import (
    hex_to_hpluv,
    hex_to_hsluv,
    hpluv_to_hex,
    hpluv_to_rgb,
    hsluv_to_hex,
    hsluv_to_rgb,
    lch_to_rgb,
    max_chroma_for_lh,
    max_safe_chroma_for_l,
    rgb_to_hpluv,
    rgb_to_hsluv,
    rgb_to_lch,
)
from plotato.quarto import (
    _format_css_dim,
    _quarto_allows_mime,
    _quarto_figure_size,
    _should_use_quarto_html_once,
    disable_quarto,
    enable_quarto,
    is_quarto_enabled,
    quarto_embed,
    quarto_figure_options,
    reset_quarto_runtime,
)
from plotato.viewer import LiveViewerSession, _invoke_control_callback


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_hsluv_and_hpluv_conversions_and_edge_cases() -> None:
    assert max_safe_chroma_for_l(0.0) == 0.0
    assert max_safe_chroma_for_l(100.0) == 0.0
    assert max_safe_chroma_for_l(50.0) > 10.0
    assert max_chroma_for_lh(0.0, 120.0) == 0.0
    assert max_chroma_for_lh(100.0, 120.0) == 0.0
    assert max_chroma_for_lh(60.0, 240.0) > 10.0

    # Roundtrips: scalar triplet, 3 positional args, batched 2D array, black/white endpoints
    for rgb in (
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.15, 0.39, 0.92),
        (0.85, 0.25, 0.18),
    ):
        lch = rgb_to_lch(rgb)
        assert lch_to_rgb(lch) == pytest.approx(rgb, abs=1e-4)
        hsl = rgb_to_hsluv(*rgb)
        assert hsluv_to_rgb(*hsl) == pytest.approx(rgb, abs=1e-4)
        hpl = rgb_to_hpluv(rgb)
        assert hpluv_to_rgb(hpl) == pytest.approx(rgb, abs=1e-4)

    batch = np.array([[0.2, 0.4, 0.8], [0.9, 0.5, 0.1]], dtype=np.float64)
    hsl_b = rgb_to_hsluv(batch)
    assert hsl_b.shape == (2, 3)
    assert hsluv_to_rgb(hsl_b) == pytest.approx(batch, abs=1e-4)

    # Hex conversions (3-digit, 6-digit, invalid)
    hx = hsluv_to_hex((240.0, 80.0, 50.0))
    assert hx.startswith("#") and len(hx) == 7
    assert hex_to_hsluv(hx)[2] == pytest.approx(50.0, abs=1.0)
    assert hex_to_hsluv("#39c")[2] > 0.0
    hp = hpluv_to_hex((120.0, 70.0, 65.0))
    assert hp.startswith("#") and len(hp) == 7
    assert hex_to_hpluv("#39c")[2] > 0.0

    with pytest.raises(ValueError, match="Invalid hex"):
        hex_to_hsluv("#12")
    with pytest.raises(ValueError, match="Invalid hex"):
        hex_to_hpluv("zz")
    with pytest.raises(ValueError, match="3-element"):
        rgb_to_lch([0.1, 0.2])
    with pytest.raises(ValueError, match="Expected shape"):
        rgb_to_lch(np.zeros((2, 2)))


def test_streaming_single_and_multi_channel_loops() -> None:
    fig, axs = plt.subplots(ncols=2, refwidth=2.8)
    s1 = axs[0].stream_plot(capacity=256, window=4.0, label="ch0", refresh_hz=30.0)
    assert s1.id >= 0 and s1.axes is axs[0] and s1.figure is fig
    assert s1.capacity == 256 and s1.channel_count == 1
    assert "StreamPlot(" in repr(s1)

    with pytest.raises(ValueError, match="refresh_hz"):
        axs[0].stream_plot(capacity=64, window=2.0, refresh_hz=0.0)

    s1.append(0.0, 0.5).append(0.1, 0.8)
    assert len(s1) == 2 and s1.total_pushed == 2 and s1.generation >= 2
    assert s1.window_bounds is not None

    # Exercise all render_mode branches in run_loop (callable & iterable sources)
    seen: list[int] = []
    batches = [
        (np.linspace(k, k + 0.5, 10), np.sin(np.linspace(k, k + 0.5, 10)))
        for k in range(2)
    ]
    for mode in ("rgba", "png", "svg", "delta", "none"):
        stats = s1.run_loop(
            batches,
            render_mode=mode,
            dpi=72.0,
            on_frame=lambda idx, _o: seen.append(idx),
        )  # type: ignore[arg-type]
        assert stats.frames == 2 and stats.samples_pushed == 20 and stats.fps > 0.0

    # Callable source terminating via None + invalid fps / render_mode errors
    stats_cb = s1.run_loop(
        lambda i: (float(i) * 0.1, float(i)) if i < 2 else None,
        render_mode="none",
        max_frames=5,
    )
    assert stats_cb.frames == 2
    with pytest.raises(ValueError, match="fps"):
        s1.run_loop(batches, fps=0.0)
    with pytest.raises(ValueError, match="unknown render_mode"):
        s1.run_loop(batches, render_mode="gif")  # type: ignore[arg-type]

    xs, ys = s1.snapshot_data()
    assert xs.size > 0 and ys.shape == xs.shape
    s1.clear()
    assert len(s1) == 0

    # Multi-channel stream push, batch push, snapshot_data
    s2 = axs[1].stream_plot(capacity=128, channels=2, window=5.0, labels=["A", "B"])
    assert s2.channel_count == 2
    s2.append(0.0, [1.0, 2.0])
    t_b = np.linspace(0.1, 1.0, 10)
    s2.extend(t_b, np.vstack([np.sin(t_b), np.cos(t_b)]))
    xs2, ys2 = s2.snapshot_data()
    assert xs2.size == 11 and ys2.shape == (2, 11)
    assert s2.render_png(dpi=72.0)[:8] == b"\x89PNG\r\n\x1a\n"
    stream_svg = s2.render_svg()
    channel_paths = re.findall(r'<path\b[^>]*d="([^"]+)"', stream_svg)
    assert len(channel_paths) == 2
    for d_attr in channel_paths:
        coords = re.findall(r"[ML]\s*[0-9.+-]+\s+[0-9.+-]+", d_attr)
        assert len(coords) >= 5


def test_quarto_env_enable_disable_and_mimebundle() -> None:
    try:
        opts = quarto_figure_options(
            env={
                "QUARTO_FIG_WIDTH": "6.5",
                "QUARTO_FIG_HEIGHT": "4.0",
                "QUARTO_FIG_DPI": "144",
                "QUARTO_FIG_FORMAT": "retina",
            }
        )
        assert (
            opts["figsize"] == (6.5, 4.0)
            and opts["dpi"] == 144.0
            and opts["format"] == "retina"
        )
        with pytest.raises(ValueError, match="QUARTO_FIG_WIDTH"):
            quarto_figure_options(env={"QUARTO_FIG_WIDTH": "-3"})
        with pytest.raises(ValueError, match="QUARTO_FIG_FORMAT"):
            quarto_figure_options(env={"QUARTO_FIG_FORMAT": "bmp"})

        assert _format_css_dim("width", 640) == "640px"
        assert _format_css_dim("width", 640.5) == "640.5px"
        assert _format_css_dim("width", "100%") == "100%"
        assert _format_css_dim("width", "400") == "400px"
        with pytest.raises(TypeError):
            _format_css_dim("width", True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _format_css_dim("width", "badlen")

        fig, ax = plt.subplots(refwidth=3.0)
        ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], color="#2563eb")

        # Enable interactive HTML Quarto mode with journal preset
        cfg = enable_quarto(
            interactive=True, journal="nature", dpi=96.0, width=4.0, height=3.0
        )
        assert cfg["enabled"] is True and is_quarto_enabled() is True
        assert _should_use_quarto_html_once() is True
        assert _quarto_figure_size() == (4.0, 3.0)
        assert _quarto_allows_mime("text/html") is True

        emb = quarto_embed(fig, width="100%", height=300, dpi=96.0)
        assert "QuartoEmbed(" in repr(emb)
        b1 = emb._repr_mimebundle_(
            include=["text/html", "image/svg+xml", "application/pdf"]
        )
        assert (
            isinstance(b1, dict)
            and "text/html" in b1
            and "image/svg+xml" in b1
            and "application/pdf" in b1
        )
        # Second embed omits duplicate runtime JS
        b2 = emb._repr_mimebundle_(include=["text/html"])
        assert isinstance(b2, dict) and len(b2["text/html"]) < len(b1["text/html"])
        reset_quarto_runtime()

        # Retina, PDF, SVG, PNG, and auto modes
        for fmt_mode in ("retina", "pdf", "svg", "png", "auto"):
            enable_quarto(format=fmt_mode, dpi=72.0)
            res = emb._repr_mimebundle_()
            if fmt_mode == "retina":
                assert (
                    isinstance(res, tuple)
                    and "image/png" in res[0]
                    and "image/png" in res[1]
                )
            else:
                assert isinstance(res, dict) and len(res) >= 1
        assert (
            emb._repr_html_() is not None
            or emb._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
        )
    finally:
        disable_quarto()
    assert is_quarto_enabled() is False


def test_viewer_live_session_ipc_dispatch_and_update(tmp_path: Path) -> None:
    # Fake subprocess with in-memory stdin/stdout pipes so no GUI window is ever opened
    class _FakeProc:
        def __init__(self, stdout_lines: list[bytes]) -> None:
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"".join(stdout_lines))
            self._alive = True

        def poll(self) -> int | None:
            return None if self._alive else 0

        def terminate(self) -> None:
            self._alive = False

        def wait(self, timeout: float | None = None) -> int:
            self._alive = False
            return 0

        def kill(self) -> None:
            self._alive = False

    received_all: list[dict[str, Any]] = []
    received_ctrl: list[tuple[object, dict[str, Any] | None]] = []
    received_sel: list[dict[str, Any]] = []

    events = [
        (json.dumps({"type": "ready"}) + "\n").encode("utf-8"),
        (
            json.dumps({"type": "control_change", "id": "gain", "value": 2.5}) + "\n"
        ).encode("utf-8"),
        (
            json.dumps({"type": "selection", "brush_id": "brush_0", "indices": [1, 2]})
            + "\n"
        ).encode("utf-8"),
        b"not-valid-json\n",
    ]
    proc = _FakeProc(events)
    spec_path = tmp_path / "live_spec.json"
    spec_path.write_text("{}", encoding="utf-8")

    # _invoke_control_callback 1-arg and 2-arg signatures
    assert _invoke_control_callback(lambda v: v * 2, 3, {}) == 6
    assert _invoke_control_callback(lambda v, e: (v, e["k"]), 4, {"k": "ok"}) == (
        4,
        "ok",
    )

    sess = LiveViewerSession(
        proc,  # type: ignore[arg-type]
        spec_path,
        title="Test",
        ipc=True,
        control_callbacks={"gain": [lambda v, e: received_ctrl.append((v, e))]},
        selection_callbacks={"brush_0": [lambda e: received_sel.append(e)]},
        on_event=lambda e: received_all.append(e),
    )
    sess.on_control_change("*", lambda v: received_ctrl.append((v, None)))
    sess.on_selection(lambda e: received_sel.append(e), brush_id="*")
    sess.on_event(lambda e: None)
    with pytest.raises(TypeError):
        sess.on_control_change("x", "not_callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sess.on_selection("not_callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sess.on_event("not_callable")  # type: ignore[arg-type]

    assert (
        sess.send_patch(
            [{"op": "replace", "path": "/dpi", "value": 120}], layout_invariant=True
        )
        is True
    )
    assert sess.send_stream_delta({"generation": 1, "streams": []}) is True
    assert sess.set_control("gain", 3.0) is True
    assert sess.update('{"dpi": 120}') is True
    # Trigger file-replace path when ipc_enabled=False
    sess.ipc_enabled = False
    assert sess.update('{"dpi": 144}') is True
    assert json.loads(spec_path.read_text(encoding="utf-8"))["dpi"] == 144

    # Wait briefly for reader thread to drain the 4 fake lines and close cleanly
    if sess._reader_thread is not None:
        sess._reader_thread.join(timeout=2.0)
    assert len(received_all) == 3
    assert any(v == 2.5 for v, _ in received_ctrl)
    assert len(received_sel) >= 1

    sess.ipc_enabled = True
    sess.close()
    assert sess.is_alive() is False
    assert sess.send_command({"type": "noop"}) is False


def test_axes_2d_pcolormesh_contour_datashade_and_fields() -> None:
    rng = np.random.default_rng(77)
    x = np.linspace(-2.0, 2.0, 12)
    y = np.linspace(-2.0, 2.0, 10)
    X, Y = np.meshgrid(x, y)
    Z = np.exp(-0.5 * (X**2 + Y**2)) * np.cos(X)
    U = -Y
    V = X

    fig, axs = plt.subplots(nrows=2, ncols=2, refwidth=2.8)
    m_pc = axs[0, 0].pcolormesh(
        X, Y, Z, cmap="viridis", shading="nearest", labels=True, colorbar="r"
    )
    assert m_pc is not None
    m_ct = axs[0, 1].contour(
        X, Y, Z, levels=6, labels=True, colors=["#1d4ed8", "#dc2626"]
    )
    assert m_ct is not None
    axs[1, 0].quiver(
        X[::2, ::2], Y[::2, ::2], U[::2, ::2], V[::2, ::2], color="#0f766e"
    )
    axs[1, 0].streamplot(x, y, U, V, color="#2563eb", density=0.8)
    m_ds = axs[1, 1].datashade(
        rng.normal(size=400),
        rng.normal(size=400),
        values=rng.uniform(0.0, 1.0, size=400),
        agg="mean",
        nx=32,
        ny=32,
        spread=1,
        cmap="plasma",
        colorbar="r",
    )
    assert m_ds is not None
    svg = fig.to_svg()
    assert "<image" in svg and "#0f766e" in svg.lower()
