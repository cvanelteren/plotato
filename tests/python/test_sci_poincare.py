"""Tests for Poincare disk hyperbolic grid, orthogonal geodesics, nodes, and Mobius translation."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

try:
    import pyarrow as pa
except ImportError:
    pa = None

import plotato as plt
from plotato.colors import Colormap
from plotato.sci_proj import poincare_geodesics, poincare_grid, poincare_nodes


def _assert_valid_svg(svg: str, *expected_tokens: str) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 500
    for token in expected_tokens:
        assert token in svg


def _assert_valid_pdf(pdf_bytes: bytes) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def _assert_valid_png(png_bytes: bytes) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500


def _hyperbolic_distance(u: tuple[float, float], v: tuple[float, float]) -> float:
    ru2 = u[0] * u[0] + u[1] * u[1]
    rv2 = v[0] * v[0] + v[1] * v[1]
    diff = math.hypot(u[0] - v[0], u[1] - v[1])
    denom = math.sqrt((1.0 - ru2) * (1.0 - rv2))
    return 2.0 * math.asinh(diff / denom)


def _mobius_translate(
    z: tuple[float, float], origin: tuple[float, float]
) -> tuple[float, float]:
    zc = complex(z[0], z[1])
    ac = complex(origin[0], origin[1])
    w = (zc - ac) / (1.0 - ac.conjugate() * zc)
    return (w.real, w.imag)


def _orthogonal_geodesic_circle(
    u: tuple[float, float], v: tuple[float, float]
) -> tuple[tuple[float, float], float]:
    cross = u[0] * v[1] - u[1] * v[0]
    assert abs(cross) > 1e-11, "points are collinear with the origin"
    a = 0.5 * (1.0 + u[0] * u[0] + u[1] * u[1])
    b = 0.5 * (1.0 + v[0] * v[0] + v[1] * v[1])
    cx = (a * v[1] - b * u[1]) / cross
    cy = (u[0] * b - v[0] * a) / cross
    r = math.sqrt(cx * cx + cy * cy - 1.0)
    return ((cx, cy), r)


def test_poincare_grid_rings_rays_horocycles_tiling_and_dark_theme() -> None:
    """Grid configures disk bounds, hidden spines, exact ring radii, horocycles, and tilings."""
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4))

    ret = axs[0].poincare(
        distance_rings=[1.0, 2.0, 3.0],
        n_radial_rays=8,
        show_ring_labels=True,
        ring_label_angle_deg=30.0,
        fc="#eef2ff",
        disk_face_alpha=0.22,
        boundary_color="#0f172a",
        boundary_linewidth=1.8,
        grid_color="#64748b",
        grid_linestyle=":",
        horocycles=[(0.0, 0.5)],
        horocycle_color="#0d9488",
        tiling=(7, 3, 1),
        pad=0.12,
        n_circle_pts=120,
    )
    assert ret is axs[0]
    assert axs[0]._poincare_cfg == {"origin": None, "pad": 0.12}

    # Functional wrapper and tiling dict configuration on second panel, with invalid
    # horocycle and non-hyperbolic tiling gracefully ignored elsewhere.
    ret1 = poincare_grid(
        axs[1],
        distance_rings=[],
        n_radial_rays=0,
        show_ring_labels=False,
        tiling={
            "p": 5,
            "q": 4,
            "depth": 0,
            "rotation_rad": 0.25,
            "color": "#2563eb",
            "linewidth": 1.1,
            "alpha": 0.6,
        },
        horocycles=[(0.0, 1.2), (0.5, -0.1)],  # outside (0, 1) -> skipped cleanly
    )
    assert ret1 is axs[1]

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    cfg0 = ax0["config"]
    assert cfg0["aspect"] == pytest.approx(1.0)
    assert cfg0["xlim"] == pytest.approx([-1.12, 1.12])
    assert cfg0["ylim"] == pytest.approx([-1.12, 1.12])
    assert cfg0["grid_x"] is False
    assert cfg0["grid_y"] is False
    assert cfg0["xticks"] == []
    assert cfg0["yticks"] == []
    assert cfg0["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }

    # Interior disk fill patch
    assert len(ax0["patches"]) == 1
    circle_patch = ax0["patches"][0]["Circle"]
    assert circle_patch["cx"] == pytest.approx(0.0)
    assert circle_patch["cy"] == pytest.approx(0.0)
    assert circle_patch["radius"] == pytest.approx(1.0)
    assert circle_patch["alpha"] == pytest.approx(0.22)

    lines0 = [s["Line"] for s in ax0["series"] if "Line" in s]
    tiling_lines = [ln for ln in lines0 if ln["zorder"] == 2]
    ray_lines = [ln for ln in lines0 if ln["zorder"] == 3]
    ring_lines = [ln for ln in lines0 if ln["zorder"] == 4]
    horo_lines = [ln for ln in lines0 if ln["zorder"] == 5]
    boundary_lines = [ln for ln in lines0 if ln["zorder"] == 8]

    # {7, 3} depth 1 has 42 unique geodesic edges
    assert len(tiling_lines) == 42
    assert len(ray_lines) == 8
    assert len(ring_lines) == 3
    assert len(horo_lines) == 1
    assert len(boundary_lines) == 1

    # Concentric hyperbolic distance rings have exact Euclidean radius r = tanh(d / 2)
    for d, ring in zip((1.0, 2.0, 3.0), ring_lines):
        expected_r = math.tanh(0.5 * d)
        radii = np.hypot(ring["x"], ring["y"])
        np.testing.assert_allclose(radii, expected_r, atol=1e-12)
        assert ring["linestyle"] == "Dotted"

    # Radial rays connect (0, 0) to |z| = 1
    for ray in ray_lines:
        assert math.hypot(ray["x"][0], ray["y"][0]) == pytest.approx(0.0, abs=1e-12)
        assert math.hypot(ray["x"][-1], ray["y"][-1]) == pytest.approx(1.0, abs=1e-12)

    # Horocycle at angle 0, radius 0.5 touches (1, 0) and passes through (0, 0)
    horo_x = np.asarray(horo_lines[0]["x"])
    horo_y = np.asarray(horo_lines[0]["y"])
    assert horo_x[0] == pytest.approx(1.0, abs=1e-12)
    assert horo_y[0] == pytest.approx(0.0, abs=1e-12)
    assert np.min(np.hypot(horo_x, horo_y)) < 1e-12

    # Outer boundary sits on |z| = 1
    b_radii = np.hypot(boundary_lines[0]["x"], boundary_lines[0]["y"])
    np.testing.assert_allclose(b_radii, 1.0, atol=1e-12)

    # Ring annotations
    assert [a["text"] for a in ax0["annotations"]] == ["d = 1", "d = 2", "d = 3"]

    # Second panel: {5, 4} depth 0 -> 5 edges, 0 rings/rays/horocycles, 1 boundary
    ax1 = spec["axes"][1]
    lines1 = [s["Line"] for s in ax1["series"] if "Line" in s]
    assert len([ln for ln in lines1 if ln["zorder"] == 2]) == 5
    assert len([ln for ln in lines1 if ln["zorder"] in (3, 4, 5)]) == 0
    assert len([ln for ln in lines1 if ln["zorder"] == 8]) == 1
    assert ax1["annotations"] == []

    # Dark theme + non-hyperbolic {4, 4} tiling + 1x1 AxesGrid unwrapping
    dark_fig, dark_ax = plt.subplots(figsize=(4.2, 4.2), theme="dark")
    poincare_grid(
        dark_ax,
        distance_rings=[1.5, float("nan"), -2.0],
        tiling=(4, 4, 2),
        n_radial_rays=4,
    )
    dark_spec = json.loads(dark_fig.to_json())["axes"][0]
    dark_rings = [
        s["Line"]
        for s in dark_spec["series"]
        if "Line" in s and s["Line"]["zorder"] == 4
    ]
    assert len(dark_rings) == 1
    assert [a["text"] for a in dark_spec["annotations"]] == ["d = 1.5"]
    _assert_valid_svg(dark_fig.to_svg(), "d = 1.5")


def test_poincare_geodesics_orthogonality_diameter_and_inputs() -> None:
    """Geodesics follow exact orthogonal circular arcs or straight diameters and accept tables."""
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4))
    axs[0].poincare(distance_rings=[], n_radial_rays=0)
    axs[1].poincare(distance_rings=[], n_radial_rays=0)

    non_collinear = [
        ((0.4, 0.2), (-0.3, 0.6)),
        ((0.8, 0.1), (0.2, -0.75)),
        ((1.0, 0.0), (0.0, 1.0)),  # ideal boundary endpoints
    ]
    diameter_edge = ((0.6, 0.3), (-0.4, -0.2))
    invalid_edges = [
        ((1.4, 0.0), (0.1, 0.2)),  # strictly outside unit disk -> skipped
        ((float("nan"), 0.0), (0.1, 0.2)),
        ((0.1, float("inf")), (0.2, 0.3)),
    ]

    ret = axs[0].poincare_geodesics(
        non_collinear + [diameter_edge] + invalid_edges,
        colors=["#2563eb", "#dc2626"],
        lw=1.7,
        ls="-.",
        alpha=0.9,
        n_pts=41,
        label="Hyperbolic arcs",
        legend="ur",
    )
    assert ret is axs[0]

    # Empty edges are a clean no-op
    assert axs[0].poincare_geodesics([]) is axs[0]

    spec0 = json.loads(fig.to_json())["axes"][0]
    geo_lines = [
        s["Line"] for s in spec0["series"] if "Line" in s and s["Line"]["zorder"] == 10
    ]
    # 3 non-collinear + 1 diameter = 4 valid edges (3 invalid skipped)
    assert len(geo_lines) == 4
    assert [ln["label"] for ln in geo_lines] == ["Hyperbolic arcs", None, None, None]
    assert geo_lines[0]["linestyle"] == "DashDot"
    assert geo_lines[0]["linewidth"] == pytest.approx(1.7)
    # Colors cycle over palette of length 2
    assert geo_lines[0]["color"] == geo_lines[2]["color"]
    assert geo_lines[1]["color"] == geo_lines[3]["color"]
    assert geo_lines[0]["color"] != geo_lines[1]["color"]

    # Verify orthogonality to unit circle for every non-collinear geodesic arc
    for (u, v), ln in zip(non_collinear, geo_lines[:3]):
        (cx, cy), r = _orthogonal_geodesic_circle(u, v)
        assert (cx * cx + cy * cy - r * r) == pytest.approx(1.0, abs=1e-11)

        xs = np.asarray(ln["x"])
        ys = np.asarray(ln["y"])
        assert xs.size == 41
        assert (xs[0], ys[0]) == pytest.approx(u, abs=1e-12)
        assert (xs[-1], ys[-1]) == pytest.approx(v, abs=1e-12)
        assert np.all(np.hypot(xs, ys) <= 1.0 + 1e-9)
        radial_err = np.abs(np.hypot(xs - cx, ys - cy) - r)
        np.testing.assert_allclose(radial_err, 0.0, atol=1e-10)

    # Verify straight diameter for collinear pair
    diam_ln = geo_lines[3]
    dx = np.asarray(diam_ln["x"])
    dy = np.asarray(diam_ln["y"])
    cross_with_u = dx * diameter_edge[0][1] - dy * diameter_edge[0][0]
    np.testing.assert_allclose(cross_with_u, 0.0, atol=1e-12)

    # Exercise NumPy (M, 4), (M, 2, 2), dict, Pandas DataFrame, PyArrow, and Colormap
    df_edges = pd.DataFrame(
        {
            "u0": [0.1, -0.2],
            "u1": [0.2, 0.3],
            "v0": [0.5, -0.5],
            "v1": [-0.3, -0.4],
        }
    )
    arr_3d = np.array([[[0.0, 0.0], [0.4, 0.4]]])
    cmap = Colormap(["#0284c7", "#059669", "#d97706"])

    poincare_geodesics(axs[1], df_edges, colors=cmap)
    axs[1].poincare_geodesics(arr_3d, color="#7c3aed")
    expected_geo = 3
    if pa is not None:
        pa_edges = {
            "x0": pa.array([-0.6]),
            "y0": pa.array([0.1]),
            "x1": pa.array([0.3]),
            "y1": pa.array([0.5]),
        }
        axs[1].poincare_geodesics(pa_edges, color="#be123c")
        expected_geo = 4

    spec1 = json.loads(fig.to_json())["axes"][1]
    geo_lines1 = [
        s["Line"] for s in spec1["series"] if "Line" in s and s["Line"]["zorder"] == 10
    ]
    assert len(geo_lines1) == expected_geo


def test_poincare_nodes_conformal_scaling_labels_and_inputs() -> None:
    """Nodes support conformal-factor sizing, quadrant labels, DataFrames, and invalid skips."""
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4))
    axs[0].poincare(distance_rings=[1.0, 2.0], show_ring_labels=False)
    axs[1].poincare(distance_rings=[], n_radial_rays=0)

    pts = [
        [0.0, 0.0],
        [0.5, 0.0],
        [0.95, 0.0],
        [float("nan"), 0.2],
        [1.3, 0.0],
        [-0.6, 0.3],
    ]
    labels = ["Origin", "Mid", "Rim", "BadNaN", "BadOut", ""]

    ret = axs[0].poincare_nodes(
        pts,
        labels=labels,
        color="#1d4ed8",
        marker="s",
        s=60.0,
        scale_by_conformal_factor=True,
        min_marker_size=8.0,
        ec="#ffffff",
        ew=1.0,
        label="Nodes",
        label_offset=0.05,
        legend="ul",
    )
    assert ret is axs[0]
    assert axs[0].poincare_nodes([]) is axs[0]

    spec0 = json.loads(fig.to_json())["axes"][0]
    scatters0 = [
        s["Scatter"]
        for s in spec0["series"]
        if "Scatter" in s and s["Scatter"]["zorder"] == 15
    ]
    assert len(scatters0) == 1
    sc = scatters0[0]
    assert sc["marker"] == "Square"
    assert sc["label"] == "Nodes"
    assert sc["x"] == pytest.approx([0.0, 0.5, 0.95, -0.6])
    assert sc["y"] == pytest.approx([0.0, 0.0, 0.0, 0.3])

    expected_sizes = [
        60.0,
        60.0 * (1.0 - 0.25) ** 2,
        8.0,  # 60 * (1 - 0.95^2)^2 ~= 0.57 < min_marker_size=8.0
        60.0 * (1.0 - 0.45) ** 2,
    ]
    assert sc["sizes"] == pytest.approx(expected_sizes, rel=1e-6)

    ann_by_text = {a["text"]: a for a in spec0["annotations"]}
    assert set(ann_by_text.keys()) == {"Origin", "Mid", "Rim"}
    assert ann_by_text["Origin"]["align"] == "Center"
    assert ann_by_text["Origin"]["y"] == pytest.approx(0.05)
    assert ann_by_text["Mid"]["align"] == "Left"
    assert ann_by_text["Rim"]["align"] == "Left"

    # DataFrame + column-name labels/colors + show_labels=False + PyArrow mapping
    df_nodes = pd.DataFrame(
        {
            "x": [0.1, -0.4, 0.25],
            "y": [0.2, 0.3, -0.5],
            "name": ["N1", "N2", None],
            "hue": ["#ef4444", "#10b981", "#3b82f6"],
        }
    )
    poincare_nodes(
        axs[1],
        df_nodes[["x", "y"]],
        labels=df_nodes["name"],
        colors=df_nodes["hue"],
        label="Cluster",
    )
    expected_scatters = 3
    if pa is not None:
        axs[1].poincare_nodes(
            {"x": pa.array([-0.1, 0.3]), "y": pa.array([-0.2, -0.1])},
            labels=["Hidden1", "Hidden2"],
            show_labels=False,
        )
        expected_scatters = 4

    spec1 = json.loads(fig.to_json())["axes"][1]
    scatters1 = [
        s["Scatter"]
        for s in spec1["series"]
        if "Scatter" in s and s["Scatter"]["zorder"] == 15
    ]
    # 3 per-color scatters from df_nodes + 1 uniform scatter from PyArrow dict (when installed)
    assert len(scatters1) == expected_scatters
    assert [a["text"] for a in spec1["annotations"]] == ["N1", "N2"]


def test_mobius_translation_isometry_recentering_and_geodesic_equivariance() -> None:
    """Mobius translation re-centers origin to (0, 0) and preserves hyperbolic distances and geodesics."""
    origin = (0.42, -0.31)
    nodes = [
        origin,
        (-0.35, 0.45),
        (0.68, 0.22),
        (-0.52, -0.58),
    ]
    edges = [
        (nodes[0], nodes[1]),
        (nodes[1], nodes[2]),
        (nodes[2], nodes[3]),
    ]

    fig_orig, ax_orig = plt.subplots(figsize=(4.4, 4.4))
    ax_orig.poincare(
        distance_rings=[],
        n_radial_rays=0,
        horocycles=[(0.4, 0.5)],
        tiling=(7, 3, 1),
    )
    ax_orig.poincare_geodesics(edges, n_pts=33)
    ax_orig.poincare_nodes(nodes, labels=["A", "B", "C", "D"])

    fig_mob, ax_mob = plt.subplots(figsize=(4.4, 4.4))
    ax_mob.poincare(
        distance_rings=[],
        n_radial_rays=0,
        horocycles=[(0.4, 0.5)],
        tiling=(7, 3, 1),
        origin=origin,
    )
    assert ax_mob._poincare_cfg["origin"] == pytest.approx(origin)
    ax_mob.poincare_geodesics(edges, n_pts=33, origin=origin)
    ax_mob.poincare_nodes(nodes, labels=["A", "B", "C", "D"], origin=origin)

    spec_orig = json.loads(fig_orig.to_json())["axes"][0]
    spec_mob = json.loads(fig_mob.to_json())["axes"][0]

    sc_orig = [
        s["Scatter"]
        for s in spec_orig["series"]
        if "Scatter" in s and s["Scatter"]["zorder"] == 15
    ][0]
    sc_mob = [
        s["Scatter"]
        for s in spec_mob["series"]
        if "Scatter" in s and s["Scatter"]["zorder"] == 15
    ][0]

    pts_orig = list(zip(sc_orig["x"], sc_orig["y"]))
    pts_mob = list(zip(sc_mob["x"], sc_mob["y"]))
    assert len(pts_mob) == len(nodes)

    # Chosen origin moves exactly to (0, 0), and all points match T_a(z)
    assert math.hypot(pts_mob[0][0], pts_mob[0][1]) < 1e-12
    for z, tz_got in zip(nodes, pts_mob):
        tz_exp = _mobius_translate(z, origin)
        assert tz_got[0] == pytest.approx(tz_exp[0], abs=1e-12)
        assert tz_got[1] == pytest.approx(tz_exp[1], abs=1e-12)

    # Hyperbolic distances are strictly invariant under Mobius translation
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d_before = _hyperbolic_distance(pts_orig[i], pts_orig[j])
            d_after = _hyperbolic_distance(pts_mob[i], pts_mob[j])
            assert d_after == pytest.approx(d_before, abs=1e-11)

    # Geodesics remain orthogonal circular arcs (or diameters) and match T_a images
    geo_orig = [
        s["Line"]
        for s in spec_orig["series"]
        if "Line" in s and s["Line"]["zorder"] == 10
    ]
    geo_mob = [
        s["Line"]
        for s in spec_mob["series"]
        if "Line" in s and s["Line"]["zorder"] == 10
    ]
    assert len(geo_mob) == 3

    for ln_orig, ln_mob, (u, v) in zip(geo_orig, geo_mob, edges):
        tu = _mobius_translate(u, origin)
        tv = _mobius_translate(v, origin)
        mob_x = np.asarray(ln_mob["x"])
        mob_y = np.asarray(ln_mob["y"])
        assert np.all(np.hypot(mob_x, mob_y) <= 1.0 + 1e-9)

        if abs(tu[0] * tv[1] - tu[1] * tv[0]) > 1e-11:
            (cx, cy), r = _orthogonal_geodesic_circle(tu, tv)
            assert (cx * cx + cy * cy - r * r) == pytest.approx(1.0, abs=1e-11)
            for xo, yo in zip(ln_orig["x"], ln_orig["y"]):
                tx, ty = _mobius_translate((xo, yo), origin)
                assert math.hypot(tx - cx, ty - cy) == pytest.approx(r, abs=1e-10)

    # Horocycle and tiling edges stay within unit disk and shift away from un-centered geometry
    horo_orig = [
        s["Line"]
        for s in spec_orig["series"]
        if "Line" in s and s["Line"]["zorder"] == 5
    ][0]
    horo_mob = [
        s["Line"]
        for s in spec_mob["series"]
        if "Line" in s and s["Line"]["zorder"] == 5
    ][0]
    assert np.all(np.hypot(horo_mob["x"], horo_mob["y"]) <= 1.0 + 1e-9)
    assert not np.allclose(horo_orig["x"], horo_mob["x"])

    svg_orig = fig_orig.to_svg()
    svg_mob = fig_mob.to_svg()
    assert svg_orig != svg_mob

    # Out-of-disk and non-finite origins are handled gracefully without panicking
    safe_fig, safe_ax = plt.subplots()
    safe_ax.poincare(distance_rings=[], n_radial_rays=0)
    safe_ax.poincare_nodes([[0.2, 0.3]], origin=[2.0, 0.0])
    safe_ax.poincare_nodes([[0.2, 0.3]], origin=[float("nan"), 0.0])
    safe_ax.poincare_geodesics([([0.1, 0.1], [0.4, -0.2])], origin=[2.0, 0.0])
    _assert_valid_svg(safe_fig.to_svg())


def test_poincare_validation_errors() -> None:
    """Invalid axes, shapes, tiling counts, or mismatched mappings raise clean errors."""
    _fig, ax = plt.subplots()
    _, axs = plt.subplots(1, 2)

    with pytest.raises(TypeError):
        poincare_grid(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        poincare_grid(axs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ax.poincare(origin=[0.1])
    with pytest.raises(ValueError):
        ax.poincare(tiling=(-1, 3, 1))
    with pytest.raises(ValueError):
        ax.poincare(tiling={"p": 7, "q": 3, "depth": -1})
    with pytest.raises(ValueError):
        ax.poincare(horocycles={"angle_rad": [0.0, 1.0], "radius": [0.5]})
    with pytest.raises(ValueError):
        ax.poincare_nodes([0.1, 0.2])
    with pytest.raises(ValueError):
        ax.poincare_geodesics(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        ax.poincare_geodesics([[1.0, 2.0, 3.0]])
    with pytest.raises(TypeError):
        ax.poincare_geodesics([1.0, 2.0, 3.0])


def test_poincare_composite_figure_across_svg_pdf_png() -> None:
    """End-to-end Poincare disk figure with grid, geodesics, nodes, and Mobius view renders to SVG/PDF/PNG."""
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.8))

    nodes = np.array(
        [
            [0.0, 0.0],
            [0.45, -0.25],
            [-0.42, 0.38],
            [0.25, 0.62],
            [-0.65, -0.32],
        ]
    )
    node_labels = ["Root", "Focus", "Relay", "Leaf A", "Leaf B"]
    edges = [
        (nodes[0], nodes[1]),
        (nodes[0], nodes[2]),
        (nodes[1], nodes[3]),
        (nodes[2], nodes[4]),
        (nodes[1], nodes[4]),
    ]

    # Left panel: canonical origin view
    axs[0].poincare(
        distance_rings=[1.0, 2.0, 3.0],
        n_radial_rays=12,
        fc="#f8fafc",
        horocycles=[(0.35, 0.5)],
        tiling=(7, 3, 2),
    )
    axs[0].poincare_geodesics(
        edges,
        color="#0284c7",
        lw=1.5,
        label="Geodesic links",
    )
    axs[0].poincare_nodes(
        nodes,
        labels=node_labels,
        color="#e11d48",
        s=54.0,
        scale_by_conformal_factor=True,
        min_marker_size=10.0,
        label="Vertices",
        legend="ul",
    )
    axs[0].format(title="Poincare Disk (Origin)")

    # Right panel: Mobius re-centered on Focus node
    focus = (0.45, -0.25)
    axs[1].poincare(
        distance_rings=[1.0, 2.0, 3.0],
        n_radial_rays=12,
        fc="#f8fafc",
        horocycles=[(0.35, 0.5)],
        tiling=(7, 3, 2),
        origin=focus,
    )
    axs[1].poincare_geodesics(
        edges,
        color="#0f766e",
        lw=1.5,
        origin=focus,
        label="Re-centered links",
    )
    axs[1].poincare_nodes(
        nodes,
        labels=node_labels,
        color="#7c3aed",
        s=54.0,
        scale_by_conformal_factor=True,
        min_marker_size=10.0,
        origin=focus,
        label="Re-centered vertices",
        legend="ul",
    )
    axs[1].format(title="Mobius Re-centered")

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png_default = fig.to_png(dpi=96.0)
    png_cpu = fig.to_png(dpi=96.0, backend="cpu")

    _assert_valid_svg(
        svg,
        "Poincare Disk (Origin)",
        "Mobius Re-centered",
        "Geodesic links",
        "Re-centered links",
        "Root",
        "Focus",
        "d = 1",
    )
    _assert_valid_pdf(pdf)
    _assert_valid_png(png_default)
    _assert_valid_png(png_cpu)
