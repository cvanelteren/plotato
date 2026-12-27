"""Regression and zero-JSON call-count tests for Phase 2 PR-B1 bindings optimizations."""

from __future__ import annotations

import json
import threading
from typing import Any

import numpy as np
import pytest

import plotato as plt
from plotato import _plotato as _native
from plotato.figure import Figure, _LiveSyncHandle
from plotato.patches import FancyArrowPatch


class _CountingHandleProxy:
    """Transparent proxy around `FigureHandle` that counts `to_json` and `spec_meta_json` calls."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.to_json_calls = 0
        self.spec_meta_json_calls = 0

    def to_json(self) -> str:
        self.to_json_calls += 1
        return self._raw.to_json()

    def spec_meta_json(self) -> str:
        self.spec_meta_json_calls += 1
        return self._raw.spec_meta_json()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


class _DummyLiveViewer:
    """Minimal stand-in for a live window viewer to verify `_LiveSyncHandle` refresh triggers."""

    def __init__(self) -> None:
        self.updates: list[str] = []

    def is_alive(self) -> bool:
        return True

    def update(self, spec_json: str) -> bool:
        self.updates.append(spec_json)
        return True

    def close(self) -> None:
        pass


def test_spec_meta_json_strips_series_data_and_is_rejected_by_from_json_and_restore() -> (
    None
):
    fig, ax = plt.subplots()
    x = np.linspace(0.0, 10.0, 200)
    y = np.sin(x)
    ax.plot(x, y, label="signal", color="#1f77b4", linewidth=2.0)
    ax.scatter(x[:50], y[:50], label="pts", color="#d62728")
    ax.format(title="Meta Test", xlabel="Time ($t$)", ylabel="Signal ($y$)")

    full_doc = json.loads(fig._handle.to_json())
    meta_str = fig._handle.spec_meta_json()
    meta_doc = json.loads(meta_str)

    assert meta_doc.get("__plotato_meta_only__") is True
    assert len(meta_doc["axes"]) == len(full_doc["axes"])
    assert len(meta_doc["axes"][0]["series"]) == 2

    line_ser = meta_doc["axes"][0]["series"][0]["Line"]
    assert line_ser["x"] == []
    assert line_ser["y"] == []
    assert line_ser["label"] == "signal"
    assert line_ser["linewidth"] == pytest.approx(2.0)

    scatter_ser = meta_doc["axes"][0]["series"][1]["Scatter"]
    assert scatter_ser["x"] == []
    assert scatter_ser["y"] == []
    assert scatter_ser["sizes"] == []
    assert scatter_ser["label"] == "pts"

    # Stripped metadata payloads must NEVER deserialize or overwrite live data.
    with pytest.raises(ValueError, match="spec_meta_json"):
        _native.FigureHandle.from_json(meta_str)
    with pytest.raises(ValueError, match="spec_meta_json"):
        Figure.from_json(meta_str)
    with pytest.raises(ValueError, match="spec_meta_json"):
        fig._handle.restore_from_json(meta_str)

    # Confirm the rejected restore left all original series points intact.
    after_doc = json.loads(fig._handle.to_json())
    assert len(after_doc["axes"][0]["series"][0]["Line"]["x"]) == 200
    assert len(after_doc["axes"][0]["series"][1]["Scatter"]["x"]) == 50


def test_zero_to_json_calls_on_getters_format_and_fancy_arrows() -> None:
    fig, ax = plt.subplots()
    x = np.linspace(0.0, 10.0, 500)
    ax.plot(x, np.sin(x), label="wave")
    ax.format(
        suptitle="Zero JSON Title",
        xticklabelloc="top",
        yticklabelloc="right",
    )

    proxy = _CountingHandleProxy(fig._handle)
    fig._bind_handle_all_axes(proxy)

    # Read-only metadata accessors must not invoke `to_json()`.
    fc = fig.get_facecolor()
    assert isinstance(fc, str) and fc.startswith("#")
    gs = fig.gridspec
    assert gs.nrows == 1 and gs.ncols == 1
    sx, sy = fig.get_axis_sharing()
    assert isinstance(sx, int) and isinstance(sy, int)
    texts = ax.get_texts()
    assert len(texts) >= 1

    # Render sync with suptitle + tick label loc must not invoke `to_json()`.
    svg_base = fig.to_svg()
    assert svg_base.startswith("<svg")
    assert "Zero JSON Title" in svg_base
    assert proxy.to_json_calls == 0

    # Custom styled annotation arrow (`arrowstyle='fancy'`) must not invoke `to_json()`.
    ax.annotate(
        "peak",
        xy=(1.57, 1.0),
        xytext=(3.5, 0.5),
        arrowprops={"arrowstyle": "fancy", "color": "#d62728"},
    )
    svg_custom = fig.to_svg()
    assert svg_custom.startswith("<svg")
    assert "peak" in svg_custom
    assert proxy.to_json_calls == 0

    # `FancyArrowPatch` (both curved and straight) must not invoke `to_json()`.
    ax.add_patch(
        FancyArrowPatch(
            (2.0, -0.5),
            (6.0, 0.6),
            arrowstyle="->",
            connectionstyle="arc3,rad=0.25",
            color="#2ca02c",
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (6.5, 0.2),
            (8.5, -0.4),
            arrowstyle="<->",
            color="#9467bd",
        )
    )
    svg_fancy = fig.to_svg()
    assert svg_fancy.startswith("<svg")
    assert proxy.to_json_calls == 0
    assert proxy.spec_meta_json_calls > 0


def test_grammar_render_uses_from_handle_with_zero_to_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"from_json": 0}

    def _forbid_from_json(*args: Any, **kwargs: Any) -> Any:
        calls["from_json"] += 1
        raise AssertionError("Grammar.render() must not call Figure.from_json()")

    monkeypatch.setattr(Figure, "from_json", classmethod(_forbid_from_json))

    n = 2000
    data = {"x": np.linspace(0.0, 10.0, n), "y": np.cos(np.linspace(0.0, 10.0, n))}
    fig = plt.grammar(data, x="x", y="y").geom_line().render()

    assert calls["from_json"] == 0
    assert len(fig.axes) == 1
    svg = fig.to_svg()
    assert svg.startswith("<svg")


def test_arrow_c_stream_unsupported_dtype_reports_arrow_error() -> None:
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table(
        {
            "x": pa.array([1.0, 2.0, 3.0]),
            "bad_list": pa.array([[1, 2], [3], [4, 5]], type=pa.list_(pa.int64())),
        }
    )
    spec_json = json.dumps({"aes": {"x": "x", "y": "x"}, "layers": [{"geom": "line"}]})
    with pytest.raises(ValueError) as excinfo:
        _native.compile_grammar_py(spec_json, tbl)
    msg = str(excinfo.value)
    assert "must implement __arrow_c_stream__" not in msg


def test_live_sync_handle_refreshes_on_update_series_and_patch_geometry() -> None:
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], label="live")
    ax.add_patch(plt.Polygon([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]))

    viewer = _DummyLiveViewer()
    fig._live_viewer = viewer
    fig._attach_live_sync()
    assert isinstance(fig._handle, _LiveSyncHandle)

    fig.update_series(0, 0, y=[0.0, 2.5, 0.0])
    assert len(viewer.updates) == 1
    updated_doc = json.loads(viewer.updates[-1])
    assert updated_doc["axes"][0]["series"][0]["Line"]["y"] == [0.0, 2.5, 0.0]

    fig._handle.patch_patch_geometry(
        ax._id, 0, points=[[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]]
    )
    assert len(viewer.updates) == 2

    fig._detach_live_sync()


def test_gil_detached_compute_functions_succeed_with_concurrent_thread() -> None:
    ticks = 0
    stop = threading.Event()

    def _ticker() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            threading.Event().wait(0.001)

    t = threading.Thread(target=_ticker, daemon=True)
    t.start()
    try:
        vals = np.linspace(0.0, 1.0, 120)
        off1 = _native.compute_beeswarm_offsets(vals, 0.7, 0.03)
        off2 = _native.compute_beeswarm_offsets_elliptical(vals, 0.4, 0.02, 0.02, 7)
        assert off1.shape == (120,)
        assert off2.shape == (120,)

        mat = np.array(
            [[0.0, 0.1], [0.2, 0.0], [5.0, 5.1], [5.2, 4.9]], dtype=np.float64
        )
        hc = _native.hierarchical_cluster_py(mat, metric="euclidean", method="ward")
        assert len(hc["leaf_order"]) == 4

        sankey = _native.compute_sankey_layout(
            ["A", "A", "B"], ["B", "C", "C"], [10.0, 5.0, 8.0]
        )
        assert len(sankey["nodes"]) == 3

        xg = np.linspace(-1.0, 1.0, 10)
        yg = np.linspace(-1.0, 1.0, 10)
        X, Y = np.meshgrid(xg, yg)
        cq = _native.compute_curved_quiver(xg, yg, -Y, X, density=0.8)
        assert "trajectories" in cq

        fig, ax = plt.subplots()
        xs = np.linspace(0.0, 1.0, 20)
        ys = np.sin(xs * 4.0)
        ax.scatter(xs, ys)
        placed = ax.adjust_text(xs, ys, [f"P{i}" for i in range(20)])
        assert len(placed) == 20
    finally:
        stop.set()
        t.join(timeout=2.0)


def test_stereonet_facecolor_draws_behind_grid_and_inner_series() -> None:
    from plotato.sci_proj.stereonet import stereonet_grid

    fig, ax = plt.subplots()
    stereonet_grid(ax, kind="schmidt", facecolor="#eef2ff", zorder=2)
    ax.stereonet_planes([30.0, 120.0], [45.0, 60.0], color="#c0392b")
    ax.stereonet_poles([45.0, 210.0], [30.0, 55.0], color="#1f77b4")

    spec = json.loads(fig._handle.spec_meta_json())
    circles = [
        p["Circle"]
        for p in spec["axes"][0]["patches"]
        if isinstance(p, dict) and "Circle" in p
    ]
    assert len(circles) == 1
    assert circles[0]["zorder"] == 1

    svg = fig.to_svg()
    bg_pos = svg.find('fill="#eef2ff"')
    plane_pos = svg.find('stroke="#c0392b"')
    assert bg_pos != -1 and plane_pos != -1
    assert bg_pos < plane_pos


def test_hillshade_2d_extent_auto_applies_ylim_when_sharey_false() -> None:
    yy, xx = np.mgrid[0:24, 0:32]
    dem = 500.0 * np.sin(xx / 5.0) * np.cos(yy / 4.0)

    fig, axs = plt.subplots(1, 2, sharey=False)
    axs[0].hillshade(dem, extent=(0.0, 10.0, 2.0, 8.0))
    axs[1].plot([0.0, 1.0], [0.0, 100.0])

    spec = json.loads(fig._handle.spec_meta_json())
    assert spec["axes"][0]["config"]["ylim"] == [2.0, 8.0]
    assert axs[0].get_ylim() == pytest.approx((2.0, 8.0))

    # Inverted y extent sets ylim and invert_y automatically.
    fig2, ax2 = plt.subplots()
    ax2.hillshade(dem, extent=(0.0, 10.0, 8.0, 2.0))
    spec2 = json.loads(fig2._handle.spec_meta_json())
    assert spec2["axes"][0]["config"]["ylim"] == [2.0, 8.0]
    assert spec2["axes"][0]["config"]["invert_y"] is True


def test_3d_ylabel_preserved_in_multi_subplot_figure() -> None:
    fig, axs = plt.subplots(1, 2, proj=(None, "3d"))
    axs[0].plot([0.0, 1.0], [0.0, 1.0])
    axs[0].format(xlabel="X2D", ylabel="Y2D")
    axs[1].scatter3d([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    axs[1].format(xlabel="X3D", ylabel="Y3D", zlabel="Z3D")

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    spec = json.loads(fig._handle.spec_meta_json())
    assert spec["axes"][1]["config"]["ylabel"] == "Y3D"
    assert spec["axes"][1]["config"]["xlabel"] == "X3D"


def test_ternary_grid_renders_without_tolist() -> None:
    fig, ax = plt.subplots(proj="ternary")
    ax.plot([0.2, 0.5, 0.3], [0.5, 0.2, 0.3], [0.3, 0.3, 0.4])
    svg = fig.to_svg()
    assert svg.startswith("<svg")
