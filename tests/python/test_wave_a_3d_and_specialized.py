"""Tests for Wave A 3D plot types (`plot3d`) and upgraded specialized plots (`extra_plots`)."""

from __future__ import annotations

import json

import numpy as np

import plotato as mp
from plotato import extra_plots, plot3d
from plotato.axes import Mappable
from plotato.scales import TwoSlopeNorm


def _assert_svg_and_png(fig: mp.Figure) -> tuple[str, bytes]:
    svg = fig.to_svg()
    assert svg.lstrip().startswith("<svg")
    assert "</svg>" in svg
    png = fig.to_png(dpi=72)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 500
    return svg, png


def _series_of(fig: mp.Figure, axes_index: int = 0) -> list[dict]:
    spec = json.loads(fig.to_json())
    return spec["axes"][axes_index]["series"]


# ---------------------------------------------------------------------------
# 1. plot3d: bar3d, quiver3d, contour3d, voxels
# ---------------------------------------------------------------------------


def test_plot3d_bar3d_watertight_and_colormap() -> None:
    fig, axs = mp.subplots(1, 2, proj="3d", figsize=(9.0, 4.2))

    # Left: 4 bars with uniform color and directional shading (4 * 12 = 48 triangles)
    x = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    z = np.zeros(4)
    dz = np.array([1.2, 2.6, 1.9, 3.4])
    ret = plot3d.bar3d(
        axs[0], x, y, z, 0.6, 0.6, dz, color="#2b5b84", shade=True, label="Bars"
    )
    assert ret is axs[0]
    axs[0].format(title="Bar3D Shaded", xlabel="X", ylabel="Y", zlabel="Z")

    series0 = _series_of(fig, 0)
    mesh0 = [s["Mesh3D"] for s in series0 if "Mesh3D" in s]
    assert len(mesh0) == 1
    assert len(mesh0[0]["indices"]) == 4 * 12
    assert len(mesh0[0]["vertices"]) == 4 * 24

    # Right: colormapped heights returning a Mappable
    m = plot3d.bar3d(
        axs[1], x, y, z, 0.6, 0.6, dz, cmap="Viridis", alpha=0.92, shade=False
    )
    assert isinstance(m, Mappable)
    fig.colorbar(m, loc="r", label="Height")
    axs[1].format(title="Bar3D Colormapped")

    svg, _ = _assert_svg_and_png(fig)
    assert "Bar3D Shaded" in svg
    assert "Height" in svg


def test_plot3d_quiver3d_and_normalize() -> None:
    fig, axs = mp.subplots(1, 2, proj="3d", figsize=(9.0, 4.2))

    xs = np.linspace(-1.0, 1.0, 3)
    X, Y, Z = np.meshgrid(xs, xs, xs)
    U, V, W = -Y, X, 0.4 * np.ones_like(Z)

    ret0 = plot3d.quiver3d(
        axs[0],
        X,
        Y,
        Z,
        U,
        V,
        W,
        length=0.35,
        normalize=False,
        color="#c85a32",
        label="Swirl",
    )
    assert ret0 is axs[0]
    axs[0].format(title="Quiver3D Raw")

    ret1 = plot3d.quiver3d(
        axs[1],
        [0.0, 0.5],
        [0.0, 0.5],
        [0.0, 0.5],
        [1.0, 0.0],
        [0.0, 2.0],
        [0.5, 1.0],
        length=0.8,
        normalize=True,
        arrow_length_ratio=0.3,
        color=["#1f77b4", "#2ca02c"],
    )
    assert ret1 is axs[1]
    axs[1].format(title="Quiver3D Normalized")

    series0 = _series_of(fig, 0)
    lines0 = [s["Line3D"] for s in series0 if "Line3D" in s]
    assert len(lines0) == 1
    # 27 vectors, each has shaft (2 pts + nan) + 2 barbs (3 pts + nan) = 7 entries (minus trailing nan)
    assert len(lines0[0]["x"]) >= 27 * 6

    svg, _ = _assert_svg_and_png(fig)
    assert "Quiver3D Raw" in svg


def test_plot3d_contour3d_and_wall_projections() -> None:
    fig, ax = mp.subplots(1, 1, proj="3d", figsize=(6.0, 5.0))

    g = np.linspace(-2.0, 2.0, 25)
    X, Y = np.meshgrid(g, g)
    Z = np.exp(-(X * X + Y * Y)) - 0.6 * np.exp(-((X - 0.8) ** 2 + (Y + 0.6) ** 2))

    m = plot3d.contour3d(ax, X, Y, Z, levels=8, cmap="Viridis", linewidth=1.3)
    assert isinstance(m, Mappable)
    # Wall projection onto z=-0.6 plane, x=-2.2 wall, and y=2.2 wall
    plot3d.contour3d(
        ax, X, Y, Z, levels=6, cmap="Plasma", zdir="z", offset=-0.6, alpha=0.8
    )
    plot3d.contour3d(
        ax, X, Y, Z, levels=5, cmap="Ice", zdir="x", offset=-2.2, alpha=0.75
    )
    plot3d.contour3d(
        ax, X, Y, Z, levels=5, cmap="Fire", zdir="y", offset=2.2, alpha=0.75
    )

    fig.colorbar(m, loc="r", label="Elevation")
    ax.format(title="Contour3D", xlabel="X", ylabel="Y", zlabel="Z")

    series = _series_of(fig, 0)
    lines = [s["Line3D"] for s in series if "Line3D" in s]
    assert len(lines) >= 6

    svg, _ = _assert_svg_and_png(fig)
    assert "Contour3D" in svg


def test_plot3d_voxels_exterior_face_culling() -> None:
    fig, axs = mp.subplots(1, 2, proj="3d", figsize=(9.0, 4.2))

    # Solid 2x2x2 cube -> 6 * 4 = 24 exposed faces = 48 triangles (interior faces culled!)
    solid = np.ones((2, 2, 2), dtype=bool)
    ret = plot3d.voxels(axs[0], solid, color="#2a7b76", alpha=0.95)
    assert ret is axs[0]
    axs[0].format(title="Voxels Culled 2x2x2")

    series0 = _series_of(fig, 0)
    mesh0 = [s["Mesh3D"] for s in series0 if "Mesh3D" in s]
    assert len(mesh0) == 1
    assert len(mesh0[0]["indices"]) == 24 * 2

    # Checkerboard / L-shaped 3x3x3 with per-voxel string facecolors
    axes_idx = np.indices((3, 3, 3))
    filled = (axes_idx[0] + axes_idx[1] + axes_idx[2]) % 2 == 0
    colors = np.empty(filled.shape, dtype=object)
    colors[filled] = "#d62728"
    colors[(axes_idx[2] == 2) & filled] = "#1f77b4"
    plot3d.voxels(axs[1], filled, facecolors=colors, alpha=0.88)
    axs[1].format(title="Voxels Checkerboard")

    svg, _ = _assert_svg_and_png(fig)
    assert "Voxels Culled" in svg

    # Colormapped voxels returning a Mappable
    fig2, ax2 = mp.subplots(1, 1, proj="3d")
    mv = plot3d.voxels(ax2, filled, cmap="Viridis")
    assert isinstance(mv, Mappable)
    _assert_svg_and_png(fig2)


# ---------------------------------------------------------------------------
# 2. extra_plots upgrades: beeswarm, curved_quiver, treemap, ribbon, phylogeny
# ---------------------------------------------------------------------------


def test_beeswarm_shap_and_orientations() -> None:
    rng = np.random.default_rng(42)
    shap_vals = rng.normal(0.0, 1.0, size=(36, 3))
    feat_vals = np.column_stack(
        [
            shap_vals[:, 0] * 1.8 + rng.normal(0.0, 0.3, size=36),
            -shap_vals[:, 1] * 1.2 + rng.normal(0.0, 0.3, size=36),
            rng.uniform(-2.0, 2.0, size=36),
        ]
    )

    fig, axs = mp.subplots(1, 2, figsize=(9.5, 4.2), share=False)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-3.0, vmax=3.0)
    m = extra_plots.beeswarm(
        axs[0],
        shap_vals,
        labels=["Age", "BMI", "Dose"],
        feature_values=feat_vals,
        cmap="CoolWarm",
        norm=norm,
        orient="h",
        colorbar="r",
    )
    assert isinstance(m, Mappable)
    assert m.norm is norm
    axs[0].format(title="SHAP Beeswarm")

    # Classic categorical vertical beeswarm with vertical=True
    groups = [rng.normal(loc=i * 0.8, scale=0.4, size=24) for i in range(3)]
    ret = extra_plots.beeswarm(
        axs[1], groups, labels=["Ctrl", "Low", "High"], vertical=True
    )
    assert ret is axs[1]
    axs[1].format(title="Categorical Beeswarm")

    # Verify non-overlapping packing in categorical beeswarm
    sc_series = [s["Scatter"] for s in _series_of(fig, 1) if "Scatter" in s]
    assert len(sc_series) == 3
    for sc in sc_series:
        pts = np.column_stack([sc["x"], sc["y"]])
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        assert float(np.min(dists)) > 1e-3

    svg, _ = _assert_svg_and_png(fig)
    assert "SHAP Beeswarm" in svg
    assert "Age" in svg and "Ctrl" in svg


def test_curved_quiver_rk4_and_scalar_field() -> None:
    gx = np.linspace(-2.0, 2.0, 18)
    X, Y = np.meshgrid(gx, gx)
    U, V = -Y, X
    C_field = np.hypot(U, V)

    fig, axs = mp.subplots(1, 2, figsize=(9.5, 4.2), share=False)
    m = extra_plots.curved_quiver(
        axs[0],
        X,
        Y,
        U,
        V,
        C=C_field,
        cmap="Viridis",
        grains=8,
        scale=1.1,
        colorbar="r",
    )
    assert isinstance(m, Mappable)
    axs[0].format(title="RK4 Speed-Scaled")

    ret = extra_plots.curved_quiver(
        axs[1],
        X,
        Y,
        U,
        V,
        grains=7,
        uniform_length=True,
        color="#2b5b84",
        arrow_size=5.0,
    )
    assert ret is axs[1]
    axs[1].format(title="RK4 Uniform Length")

    # Verify RK4 lines curve smoothly (interior trajectories have >= 4 points)
    series0 = _series_of(fig, 0)
    line_lens = [len(s["Line"]["x"]) for s in series0 if "Line" in s]
    assert max(line_lens) >= 10

    svg, _ = _assert_svg_and_png(fig)
    assert "RK4 Speed-Scaled" in svg


def test_treemap_squarified_flat_and_nested() -> None:
    # Verify _squarify directly: exact area preservation and reasonable aspect ratios
    rects = extra_plots._squarify([(0, 60.0), (1, 30.0), (2, 10.0)], 0.0, 0.0, 1.0, 1.0)
    assert len(rects) == 3
    total_area = sum(rw * rh for _, _, _, rw, rh in rects)
    assert np.isclose(total_area, 1.0, atol=1e-9)
    for _, _, _, rw, rh in rects:
        assert max(rw / rh, rh / rw) < 4.0

    fig, axs = mp.subplots(1, 2, figsize=(9.5, 4.2), share=False)
    # Flat with one tiny tile whose label must auto-hide
    extra_plots.treemap(
        axs[0],
        [60.0, 28.0, 11.5, 0.5],
        labels=["Core", "Cache", "IO", "TinyHiddenLabel"],
        show_values=True,
    )
    axs[0].format(title="Flat Treemap")

    # Hierarchical nested dict
    extra_plots.treemap(
        axs[1],
        {
            "Compute": {"CPU": 42, "GPU": 38, "TPU": 20},
            "Storage": {"NVMe": 30, "Object": 18},
            "Network": {"Ingress": 12, "Egress": 8},
        },
        show_values=True,
    )
    axs[1].format(title="Nested Treemap")

    svg, _ = _assert_svg_and_png(fig)
    assert "Core" in svg
    assert "TinyHiddenLabel" not in svg
    assert "Compute" in svg and "NVMe" in svg


def test_ribbon_transition_matrix_and_long_form() -> None:
    fig, axs = mp.subplots(1, 3, figsize=(12.5, 4.0), share=False)

    # 1. Long-form (source, target, value) sequence of tuples
    edges = [
        ("Wind", "Grid", 35.0),
        ("Wind", "Storage", 15.0),
        ("Solar", "Grid", 40.0),
        ("Solar", "Storage", 20.0),
        ("Hydro", "Grid", 25.0),
    ]
    extra_plots.ribbon(axs[0], edges)
    axs[0].format(title="Ribbon Long-Form")

    # 2. 2D transition matrix
    tmat = np.array([[30.0, 12.0, 8.0], [10.0, 28.0, 12.0], [5.0, 15.0, 25.0]])
    extra_plots.ribbon(
        axs[1],
        tmat,
        transition=True,
        source_labels=["Train", "Val", "Test"],
        target_labels=["Pass", "Warn", "Fail"],
    )
    axs[1].format(title="Ribbon 2D Transition")

    # 3. Ranked category dict across x with node bars
    extra_plots.ribbon(
        axs[2],
        {
            "Alpha": [10, 25, 18, 30],
            "Beta": [22, 14, 32, 12],
            "Gamma": [15, 20, 12, 24],
        },
        x=[2021, 2022, 2023, 2024],
    )
    axs[2].format(title="Ribbon Ranked")

    svg, _ = _assert_svg_and_png(fig)
    assert "Wind" in svg and "Grid" in svg
    assert "Train" in svg and "Pass" in svg
    assert "Alpha" in svg

    # Long-form dict of columns (and duck-typed DataFrame)
    class _MiniDF:
        def __init__(self, cols: dict) -> None:
            self._d = cols
            self.columns = list(cols.keys())

        def __getitem__(self, key: str):
            return self._d[key]

    fig2, ax2 = mp.subplots(1, 1)
    extra_plots.ribbon(
        ax2,
        _MiniDF(
            {
                "source": ["S1", "S1", "S2"],
                "target": ["T1", "T2", "T2"],
                "value": [12.0, 8.0, 15.0],
            }
        ),
    )
    svg2, _ = _assert_svg_and_png(fig2)
    assert "S1" in svg2 and "T2" in svg2


def test_phylogeny_rectangular_and_polar() -> None:
    newick = "((Human:0.2,Chimp:0.2):0.3,(Mouse:0.4,Rat:0.4):0.1);"
    fig, axs = mp.subplots(1, 2, figsize=(9.5, 4.4), share=False)

    extra_plots.phylogeny(axs[0], newick, orientation="right", node_size=18.0)
    axs[0].format(title="Phylogeny Cartesian")

    extra_plots.phylogeny(axs[1], newick, polar=True, node_size=18.0)
    axs[1].format(title="Phylogeny Polar")

    svg, _ = _assert_svg_and_png(fig)
    assert "Human" in svg and "Mouse" in svg
    assert "Phylogeny Polar" in svg
