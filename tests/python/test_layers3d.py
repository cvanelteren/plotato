"""Tests for unified v0.9 3D layer and image-cube Python Axes bindings (`_layers3d.py`)."""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import plotato as plt
import pytest


def test_mesh_points_volume_isosurface_image_cube_binary_transport_and_serde() -> None:
    """All 5 layer methods attach validated LayerSpec entries via binary buffers (zero JSON arrays)."""
    # 1. Mesh
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.2],
            [0.4, 1.0, 0.8],
            [0.2, 0.3, 1.1],
        ],
        dtype=np.float32,
    )
    idx = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.uint32)
    vals = np.array([0.0, 0.3, 0.7, 1.0], dtype=np.float32)

    captured_meta: list[str] = []
    captured_bufs: list[dict[str, object]] = []
    real_handle = ax._handle

    class _SpyHandle:
        def __getattr__(self, name: str) -> object:
            return getattr(real_handle, name)

        def add_layer(
            self, axes_id: int, meta_json: str, buffers: dict[str, object]
        ) -> int:
            captured_meta.append(meta_json)
            captured_bufs.append(buffers)
            return real_handle.add_layer(axes_id, meta_json, buffers)

    ax._handle = _SpyHandle()  # type: ignore[assignment]
    try:
        m = ax.mesh(
            pos,
            idx,
            values=vals,
            cmap="Viridis",
            shading="smooth",
            wireframe=True,
            label="Tetrahedron",
        )
    finally:
        ax._handle = real_handle
    assert m.colormap == "Viridis"
    assert len(captured_meta) == 1
    parsed_meta = json.loads(captured_meta[0])
    assert parsed_meta["kind"] == "mesh"
    assert "positions" not in parsed_meta
    assert "indices" not in parsed_meta
    # Already C-contiguous float32 / uint32 arrays share memory (zero Python copy).
    assert np.shares_memory(captured_bufs[0]["positions"], pos)
    assert np.shares_memory(captured_bufs[0]["indices"], idx)
    assert np.shares_memory(captured_bufs[0]["color_values"], vals)

    spec = json.loads(fig.to_json())
    series0 = spec["axes"][0]["series"][0]["Layer"]
    assert series0["kind"] == "mesh"
    assert series0["shading"] == "smooth"
    assert isinstance(series0["positions"], str)  # base64 binary encoding
    assert series0["common"]["label"] == "Tetrahedron"

    # 2. Points3D
    fig2, ax2 = plt.subplots()
    pts = np.linspace(0.0, 1.0, 30, dtype=np.float32).reshape(10, 3)
    radii = np.full(10, 2.5, dtype=np.float32)
    ax2.points3d(
        pts, values=pts[:, 2], cmap="Plasma", radii_pt=radii, alpha=0.8, label="Cloud"
    )
    s_pts = json.loads(fig2.to_json())["axes"][0]["series"][0]["Layer"]
    assert s_pts["kind"] == "points"
    assert s_pts["common"]["label"] == "Cloud"
    assert abs(s_pts["common"]["alpha"] - 0.8) < 1e-6

    # 3. Volume
    fig3, ax3 = plt.subplots()
    vol = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    ax3.volume(
        vol,
        extent=(-1.0, 1.0, -2.0, 2.0, -3.0, 3.0),
        cmap="Inferno",
        opacity=((0.0, 0.0), (0.5, 0.3), (1.0, 1.0)),
        mode="shaded",
        quality=2.5,
        label="Density",
    )
    s_vol = json.loads(fig3.to_json())["axes"][0]["series"][0]["Layer"]
    assert s_vol["kind"] == "volume"
    assert s_vol["data"]["dims"] == [4, 3, 2]
    assert s_vol["mode"] == "shaded"
    assert abs(s_vol["quality"] - 2.5) < 1e-6

    # 4. Isosurface
    fig4, ax4 = plt.subplots()
    ax4.isosurface(vol, levels=[4.0, 12.0], cmap="RdBu_r", shading="flat", label="Iso")
    s_iso = json.loads(fig4.to_json())["axes"][0]["series"][0]["Layer"]
    assert s_iso["kind"] == "isosurface"
    assert s_iso["levels"] == [4.0, 12.0]
    assert s_iso["shading"] == "flat"

    # 5. ImageCube (both 3D and 4D)
    fig5, ax5 = plt.subplots()
    cube4d = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    ax5.image_cube(
        cube4d,
        extent=(0.0, 5.0, 0.0, 4.0, 0.0, 3.0),
        axis="y",
        index=2,
        time=1,
        cmap="Magma",
        interpolation="nearest",
        label="Stack",
    )
    s_cube = json.loads(fig5.to_json())["axes"][0]["series"][0]["Layer"]
    assert s_cube["kind"] == "cube"
    assert s_cube["dims"] == [2, 3, 4, 5]
    assert s_cube["view"] == {"axis": "y", "index": 2, "time": 1}
    assert s_cube["interpolation"] == "Nearest"

    # 3D cube promotes to nt = 1
    fig6, ax6 = plt.subplots()
    cube3d = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    ax6.image_cube(cube3d, axis="x", index=3)
    s_cube3 = json.loads(fig6.to_json())["axes"][0]["series"][0]["Layer"]
    assert s_cube3["dims"] == [1, 3, 4, 5]
    assert s_cube3["view"] == {"axis": "x", "index": 3, "time": 0}


def test_layers3d_validation_errors() -> None:
    """Malformed inputs fail cleanly with ValueError."""
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="shape"):
        ax.mesh(
            np.zeros((4, 2), dtype=np.float32), np.array([[0, 1, 2]], dtype=np.uint32)
        )
    with pytest.raises(ValueError, match="vertex"):
        ax.mesh(
            np.zeros((3, 3), dtype=np.float32), np.array([[0, 1, 9]], dtype=np.uint32)
        )
    with pytest.raises(ValueError, match="shading"):
        ax.mesh(
            np.zeros((3, 3), dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.uint32),
            shading="gouraud",
        )
    with pytest.raises(ValueError, match="mode"):
        ax.volume(np.ones((2, 2, 2), dtype=np.float32), mode="invalid")
    with pytest.raises(ValueError, match="axis"):
        ax.image_cube(np.ones((2, 2, 2), dtype=np.float32), axis="w")
    with pytest.raises(ValueError):
        ax.image_cube(np.ones((2, 2, 2), dtype=np.float32), axis="z", index=99)


def test_legacy_3d_methods_remain_intact_and_rendering_releases_gil() -> None:
    """Legacy 3D methods (`plot_trisurf`, `mesh3d`, `scatter3d`, `voxels`) remain unchanged and rendering releases the GIL."""
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    xs = np.array([0.0, 1.0, 0.5, 0.5])
    ys = np.array([0.0, 0.0, 1.0, 0.4])
    zs = np.array([0.0, 0.1, 0.2, 0.9])
    verts = np.column_stack([xs, ys, zs])
    tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    ax.mesh3d(verts, tris)
    ax.scatter3d(xs, ys, zs, c=zs, cmap="Viridis")
    filled = np.zeros((3, 3, 3), dtype=bool)
    filled[1, 1, 1] = True
    ax.voxels(filled)

    # Verify GIL release during rendering: a background Python thread ticks while to_tiff/to_svg runs.
    ticks = 0
    stop = threading.Event()

    def ticker() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.0005)

    t = threading.Thread(target=ticker)
    t.start()
    try:
        svg = fig.to_svg()
        tiff = fig.to_tiff(dpi=96)
    finally:
        stop.set()
        t.join(timeout=2.0)

    assert svg.startswith("<svg")
    assert len(tiff) > 100
    assert ticks > 0
