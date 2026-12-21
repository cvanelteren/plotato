"""Tests for 4-component quaternary tetrahedral diagrams (frame, scatter, lines, camera angles)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import plotato as plt
from plotato.sci_proj import (
    quaternary_frame,
    quaternary_line,
    quaternary_scatter,
)
from plotato.sci_proj.quaternary import (
    barycentric4_to_3d,
    project_quaternary,
)


def _assert_valid_svg(svg: str) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 500


def _assert_valid_pdf(pdf_bytes: bytes) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def _assert_valid_png(png_bytes: bytes) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500


def test_barycentric4_to_3d_geometry_normalization_and_nonfinite() -> None:
    """Vertices form a centered unit-edge regular tetrahedron; weights auto-normalize."""
    a = [1.0, 0.0, 0.0, 0.0]
    b = [0.0, 1.0, 0.0, 0.0]
    c = [0.0, 0.0, 1.0, 0.0]
    d = [0.0, 0.0, 0.0, 1.0]
    x, y, z = barycentric4_to_3d(a, b, c, d)

    verts = np.column_stack([x, y, z])
    # Centroid sits at the origin.
    np.testing.assert_allclose(verts.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-12)
    # All 6 pairwise vertex distances equal 1.0.
    for i in range(4):
        for j in range(i + 1, 4):
            dist = float(np.linalg.norm(verts[i] - verts[j]))
            assert dist == pytest.approx(1.0, abs=1e-12)

    # Percentages and unnormalized positive weights map identically to unit fractions.
    x1, y1, z1 = barycentric4_to_3d(0.4, 0.3, 0.2, 0.1)
    x2, y2, z2 = barycentric4_to_3d(40.0, 30.0, 20.0, 10.0)
    x3, y3, z3 = barycentric4_to_3d(8.0, 6.0, 4.0, 2.0)
    for p, q in ((x1, x2), (y1, y2), (z1, z2), (x1, x3), (y1, y3), (z1, z3)):
        assert float(p) == pytest.approx(float(q), abs=1e-12)

    # All-zero degenerate composition maps safely to the origin; NaN/Inf propagate NaN.
    xz, yz, zz = barycentric4_to_3d(0.0, 0.0, 0.0, 0.0)
    assert (float(xz), float(yz), float(zz)) == pytest.approx(
        (0.0, 0.0, 0.0), abs=1e-12
    )

    xn, yn, zn = barycentric4_to_3d(
        [math.nan, math.inf, 0.25],
        [0.25, 0.25, 0.25],
        [0.25, 0.25, 0.25],
        [0.5, 0.5, 0.25],
    )
    assert (
        math.isnan(float(xn[0]))
        and math.isnan(float(yn[0]))
        and math.isnan(float(zn[0]))
    )
    assert (
        math.isnan(float(xn[1]))
        and math.isnan(float(yn[1]))
        and math.isnan(float(zn[1]))
    )
    assert (float(xn[2]), float(yn[2]), float(zn[2])) == pytest.approx(
        (0.0, 0.0, 0.0), abs=1e-12
    )


def test_project_quaternary_orthonormal_pole_safe_and_sanitized() -> None:
    """Orthographic projection preserves Euclidean norm at all angles including poles."""
    x3, y3, z3 = barycentric4_to_3d(0.55, 0.15, 0.10, 0.20)
    norm_sq = float(x3**2 + y3**2 + z3**2)

    for azim, elev in [
        (-45.0, 20.0),
        (35.0, 22.0),
        (0.0, 0.0),
        (135.0, -35.0),
        (35.0, 90.0),
        (-120.0, -90.0),
        (float("nan"), float("inf")),
    ]:
        u, v, depth = project_quaternary(0.55, 0.15, 0.10, 0.20, azim=azim, elev=elev)
        assert math.isfinite(float(u))
        assert math.isfinite(float(v))
        assert math.isfinite(float(depth))
        assert float(u**2 + v**2 + depth**2) == pytest.approx(norm_sq, abs=1e-12)


def test_quaternary_frame_config_labels_grid_and_validation() -> None:
    """Frame configures hidden-spine equal-aspect axes, edges, grid, labels, and errors."""
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.8))

    ret = axs[0].quaternary(
        ["Fe", "Cr", "Ni", "Mo"], azim=-45.0, elev=20.0, grid_steps=4
    )
    assert ret is axs[0]
    assert axs[0]._is_quaternary is True
    assert axs[0]._quaternary_cfg == {
        "azim": -45.0,
        "elev": 20.0,
        "labels": ("Fe", "Cr", "Ni", "Mo"),
    }

    # No grid and omitted labels.
    quaternary_frame(axs[1], labels=None, show_grid=False, azim=25.0, elev=30.0)
    # Dark facecolor axes adapts ink color without failing.
    axs[2].format(facecolor="#18181b")
    quaternary_frame(axs[2], labels=["A", "B", "", "D"], grid_steps=6)

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    assert ax0["config"]["aspect"] == pytest.approx(1.0)
    assert ax0["config"]["grid_x"] is False
    assert ax0["config"]["grid_y"] is False
    assert ax0["config"]["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }
    assert ax0["config"]["xticks"] == []
    assert ax0["config"]["yticks"] == []
    assert [a["text"] for a in ax0["annotations"]] == ["Fe", "Cr", "Ni", "Mo"]

    dashed = [
        s["Line"]
        for s in ax0["series"]
        if s["Line"]["linestyle"] == "Dashed" and s["Line"]["zorder"] == 4
    ]
    solid = [
        s["Line"]
        for s in ax0["series"]
        if s["Line"]["linestyle"] == "Solid" and s["Line"]["zorder"] == 6
    ]
    grid = [s["Line"] for s in ax0["series"] if s["Line"]["zorder"] == 2]
    assert len(dashed) == 1
    assert len(solid) == 5
    assert len(grid) > 0

    # Frame with show_grid=False and labels=None emits only the 6 tetrahedron edges.
    ax1 = spec["axes"][1]
    assert ax1["annotations"] == []
    assert len(ax1["series"]) == 6

    # Partial empty label is omitted cleanly.
    ax2 = spec["axes"][2]
    assert [a["text"] for a in ax2["annotations"]] == ["A", "B", "D"]

    # Label validation rejects single string or wrong sequence length.
    with pytest.raises(TypeError):
        axs[0].quaternary("ABCD")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        axs[0].quaternary(["A", "B", "C"])


@pytest.mark.parametrize(
    ("azim", "elev", "expected_dashed", "expected_solid"),
    [
        (-45.0, 20.0, 1, 5),
        (90.0, 20.0, 1, 5),
        (-45.0, -80.0, 3, 3),
        (135.0, 25.0, 3, 3),
        (0.0, 88.0, 0, 6),
    ],
)
def test_quaternary_camera_angles_edge_classification_and_projection_parity(
    azim: float,
    elev: float,
    expected_dashed: int,
    expected_solid: int,
) -> None:
    """Different camera angles alter edge occlusion and match Python projection parity."""
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.quaternary(["A", "B", "C", "D"], azim=azim, elev=elev, show_grid=False)

    # Inherit camera angles from frame without passing azim/elev explicitly.
    a = [0.7, 0.1, 0.1, 0.25]
    b = [0.1, 0.7, 0.1, 0.25]
    c = [0.1, 0.1, 0.7, 0.25]
    d = [0.1, 0.1, 0.1, 0.25]
    c_vals = [1.0, 2.0, 3.0, 4.0]
    ax.quaternary_scatter(a, b, c, d, c_values=c_vals, cmap="viridis")

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    lines = [s["Line"] for s in ax0["series"] if "Line" in s]
    dashed = [ln for ln in lines if ln["linestyle"] == "Dashed"]
    solid = [ln for ln in lines if ln["linestyle"] == "Solid"]
    assert len(dashed) == expected_dashed
    assert len(solid) == expected_solid

    scatter = next(s["Scatter"] for s in ax0["series"] if "Scatter" in s)
    u, v, depth = project_quaternary(a, b, c, d, azim=azim, elev=elev)
    order = np.argsort(depth, kind="mergesort")
    np.testing.assert_allclose(scatter["x"], u[order], atol=1e-12)
    np.testing.assert_allclose(scatter["y"], v[order], atol=1e-12)
    np.testing.assert_allclose(
        scatter["c_values"], np.asarray(c_vals)[order], atol=1e-12
    )


def test_quaternary_scatter_depth_sort_droplines_mappable_and_edge_cases() -> None:
    """Scatter sorts back-to-front, draws drop-lines above base, and handles edge cases."""
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.2))
    axs[0].quaternary(["A", "B", "C", "D"], azim=-45.0, elev=20.0)

    # Vertices B (closest), D (middle-front), A (middle-back), C (farthest), plus NaN row.
    data = {
        "a": [0.0, 0.0, 1.0, 0.0, math.nan],
        "b": [1.0, 0.0, 0.0, 0.0, 0.5],
        "c": [0.0, 0.0, 0.0, 1.0, 0.25],
        "d": [0.0, 1.0, 0.0, 0.0, 0.25],
        "temp": [10.0, 20.0, 30.0, 40.0, 50.0],
        "sz": [16.0, 25.0, 36.0, 49.0, 64.0],
    }

    mappable = axs[0].quaternary_scatter(
        "a",
        "b",
        "c",
        "d",
        data=data,
        c_values="temp",
        cmap="viridis",
        vmin=5.0,
        vmax=45.0,
        s="sz",
        drop_lines=True,
        drop_line_style="--",
        depth_size_scale=0.25,
        colorbar=True,
        colorbar_kw={"label": "Temperature ($T$, K)"},
        label="Samples",
        legend="ul",
    )
    assert isinstance(mappable, plt.Mappable)
    assert mappable.vmin == pytest.approx(5.0)
    assert mappable.vmax == pytest.approx(45.0)

    # Solid-color scatter returns an artist handle and skips empty inputs cleanly.
    handle = quaternary_scatter(
        axs[1].quaternary(["W", "X", "Y", "Z"]),
        [0.4, 0.2],
        [0.3, 0.4],
        [0.2, 0.2],
        [0.1, 0.2],
        color="#2563eb",
        s=42.0,
        label="Alloy",
    )
    assert handle.label == "Alloy"
    quaternary_scatter(axs[1], [], [], [], [])

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    drop_lines = [
        s["Line"] for s in ax0["series"] if "Line" in s and s["Line"]["zorder"] == 11
    ]
    # Only vertex D is strictly above the base (A, B, C) face.
    assert len(drop_lines) == 1
    assert drop_lines[0]["linestyle"] == "Dashed"

    scatter = next(s["Scatter"] for s in ax0["series"] if "Scatter" in s)
    assert len(scatter["x"]) == 4
    assert scatter["c_values"] == pytest.approx([40.0, 30.0, 20.0, 10.0])
    # Depth perspective scaling keeps farthest point < base size and closest point >= base size.
    assert scatter["sizes"][0] < 49.0
    assert scatter["sizes"][-1] > 16.0

    # Validation errors on mismatched lengths or conflicting size args.
    with pytest.raises(TypeError):
        axs[1].quaternary_scatter([0.5], [0.5], [0.0], [0.0], s=10.0, sizes=20.0)
    with pytest.raises(ValueError):
        axs[1].quaternary_scatter([0.5, 0.5], [0.5], [0.0, 0.0], [0.0, 0.0])


def test_quaternary_line_nan_splitting_styling_and_validation() -> None:
    """Line trajectories split on NaN/Inf, deduplicate legend labels, and validate lengths."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.quaternary(["Fe", "Cr", "Ni", "Mo"], azim=35.0, elev=22.0)

    handle = quaternary_line(
        ax,
        [1.0, 0.5, math.nan, 0.25, 0.10],
        [0.0, 0.5, 0.2, 0.25, 0.30],
        [0.0, 0.0, 0.3, 0.25, 0.30],
        [0.0, 0.0, 0.5, 0.25, 0.30],
        color="#dc2626",
        lw=2.0,
        ls="-.",
        marker="o",
        ms=5.0,
        alpha=0.85,
        label="Liquidus path",
        legend="ur",
    )
    assert handle.label == "Liquidus path"

    # Empty path is a clean no-op.
    ax.quaternary_line([], [], [], [])

    spec = json.loads(fig.to_json())
    path_lines = [
        s["Line"]
        for s in spec["axes"][0]["series"]
        if "Line" in s and s["Line"]["zorder"] == 10
    ]
    assert len(path_lines) == 2
    assert path_lines[0]["linestyle"] == "DashDot"
    assert path_lines[0]["marker"] == "Circle"
    assert path_lines[0]["linewidth"] == pytest.approx(2.0)
    # Legend label appears only on the first contiguous segment.
    assert [ln["label"] for ln in path_lines] == ["Liquidus path", None]

    with pytest.raises(ValueError):
        ax.quaternary_line([1.0], [0.0, 0.0], [0.0], [0.0])


def test_quaternary_multi_angle_and_backends_svg_pdf_png() -> None:
    """Render quaternary frame, scatter, lines, and camera angles across SVG, PDF, and PNG."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))

    t = np.linspace(0.0, 1.0, 30)
    a_line = 0.75 * (1.0 - t) + 0.05
    b_line = 0.65 * t + 0.05
    c_line = 0.15 * np.sin(math.pi * t) + 0.05
    d_line = 0.20 * (1.0 - (t - 0.5) ** 2) + 0.05

    rng = np.random.default_rng(42)
    pts = rng.dirichlet([1.6, 1.4, 1.2, 1.8], size=28)
    pa, pb, pc, pd = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    scalar = 0.6 * pd + 0.4 * pb

    cameras = [(-45.0, 20.0), (130.0, 32.0)]
    svgs_per_cam: list[str] = []

    for idx, (ax, (azim, elev)) in enumerate(zip(axs, cameras)):
        ax.quaternary(
            ["Fe", "Cr", "Ni", "Mo"],
            azim=azim,
            elev=elev,
            grid_steps=5,
        )
        ax.quaternary_line(
            a_line,
            b_line,
            c_line,
            d_line,
            color="#0f766e",
            lw=1.8,
            label="Phase path",
        )
        ax.quaternary_scatter(
            pa,
            pb,
            pc,
            pd,
            c_values=scalar,
            cmap="viridis",
            s=40.0,
            edgecolor="#ffffff",
            edgewidth=0.6,
            drop_lines=(idx == 0),
            colorbar=(idx == 1),
            colorbar_kw={"label": "Activity ($a_i$)"},
            legend="ul" if idx == 0 else None,
        )
        ax.format(title=f"Camera ({azim:.0f} deg, {elev:.0f} deg)")

        # Single-axes camera view renders distinctively.
        single_fig, single_ax = plt.subplots(figsize=(4.0, 4.0))
        single_ax.quaternary(["Fe", "Cr", "Ni", "Mo"], azim=azim, elev=elev)
        single_ax.quaternary_scatter(pa, pb, pc, pd, c_values=scalar, cmap="viridis")
        svgs_per_cam.append(single_fig.to_svg())

    assert svgs_per_cam[0] != svgs_per_cam[1]

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png_default = fig.to_png()
    png_cpu = fig.to_png(backend="cpu")

    _assert_valid_svg(svg)
    for token in (
        "Fe",
        "Cr",
        "Ni",
        "Mo",
        "Phase path",
        "Camera (-45 deg, 20 deg)",
        "Camera (130 deg, 32 deg)",
    ):
        assert token in svg

    _assert_valid_pdf(pdf)
    _assert_valid_png(png_default)
    _assert_valid_png(png_cpu)
