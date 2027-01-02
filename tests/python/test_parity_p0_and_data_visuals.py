"""Regression tests for P0 crash fixes and core data/scale/color/geometry parity."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

import plotato as plt


def test_3d_plot_scatter_dispatch_and_scatter3d_marker() -> None:
    """3D axes dispatch plot(x,y,z[,fmt]), scatter(x,y,z), scatter(xs=,ys=,zs=), and scatter3d(marker=)."""
    t = np.linspace(0.0, 2.0 * np.pi, 32)
    x, y, z = np.cos(t), np.sin(t), np.linspace(-1.0, 1.0, 32)

    fig, ax = plt.subplots(projection="3d")
    ax.plot(x, y, z, lw=1.2, color="#1f77b4", label="helix")
    ax.plot(x * 0.5, y * 0.5, z, "r--")
    ax.scatter([0.1, 0.5, 0.9], [0.2, 0.4, 0.8], [0.3, 0.6, 0.7], s=30, color="#1f77b4")
    ax.scatter3d([0.1, 0.5], [0.2, 0.6], [0.3, 0.7], marker="^", s=25)

    spec = json.loads(fig.to_json())
    kinds = [next(iter(s.keys())) for s in spec["axes"][0]["series"]]
    assert kinds.count("Line3D") == 2
    assert kinds.count("Scatter3D") == 2
    assert len(fig.to_svg()) > 500
    assert len(fig.to_png(dpi=90)) > 500
    plt.close(fig)

    fig2, ax2 = plt.subplots(subplot_kw={"projection": "3d"})
    ax2.scatter(xs=[0.1, 0.5, 0.9], ys=[0.2, 0.4, 0.8], zs=[0.3, 0.6, 0.7], s=40)
    spec2 = json.loads(fig2.to_json())
    assert [next(iter(s.keys())) for s in spec2["axes"][0]["series"]] == ["Scatter3D"]
    plt.close(fig2)


def test_repeated_character_hatch_density_across_backends() -> None:
    """Repeated and combined Matplotlib hatch strings scale density across SVG, PDF, and PNG."""
    y = np.linspace(0.0, 1.0, 12)
    x1 = 0.2 + 0.3 * y
    x2 = 0.5 + 0.3 * y

    fig, axs = plt.subplots(ncols=2, figsize=(6.5, 3.0))
    axs[0].fill_betweenx(
        y, x1, x2, facecolor="none", hatch="////", edgecolor="#333333", linewidth=0
    )
    axs[1].bar(
        [0, 1, 2, 3, 4],
        [1.0, 1.2, 0.9, 1.1, 1.0],
        hatch=["/", "//", "////", "xx", "//xx"],
        facecolor="none",
        edgecolor="#222222",
    )
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=100)

    assert "hatch-slash-" in svg
    assert "hatch-c2-0-0-0-0-" in svg
    assert "hatch-c4-0-0-0-0-" in svg
    assert "hatch-c2-2-0-0-0-" in svg
    assert "hatch-c4-2-0-0-0-" in svg
    assert len(pdf) > 1000
    assert len(png) > 1000
    plt.close(fig)


def test_brace_percent_formatter() -> None:
    """Brace format strings containing '%' route to str.format instead of printf '%'."""
    assert plt.Formatter("{x:.0%}")(0.25) == "25%"
    assert plt.Formatter("{x:.1%}")(0.125) == "12.5%"
    assert plt.Formatter("{:.0%}")(0.5) == "50%"

    x = np.linspace(0.0, 10.0, 20)
    y = 1.0 - np.exp(-0.2 * x)
    fig, ax = plt.subplots()
    ax.plot(x, y)
    ax.format(ylim=(0.0, 1.0), yformatter="{x:.0%}")
    svg = fig.to_svg()
    assert "0%" in svg and "100%" in svg
    plt.close(fig)


def test_axvline_axhline_and_gridlinestyle_tuple_dashes() -> None:
    """Matplotlib dash-pattern tuples work in axvline, axhline, grid, and Axes.format."""
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0.0, 1.0], [0.0, 1.0], ls=(0, (3, 2)))
    ax.axvline(0.5, ls=(0, (3, 2)), color="#c83e2b")
    ax.axhline(0.5, ls=(0, (1, 1)), color="#1e4e79")
    ax.format(grid=True, gridlinestyle=(0, (1.5, 3)))
    svg = fig.to_svg()
    assert "stroke-dasharray=" in svg
    spec = json.loads(fig.to_json())
    patch_dp = [
        next(iter(p.values())).get("dash_pattern") for p in spec["axes"][0]["patches"]
    ]
    assert patch_dp == [[3.0, 2.0], [1.0, 1.0]]
    assert spec["axes"][0]["config"]["grid_dash_pattern"] == [1.5, 3.0]
    plt.close(fig)


def test_clabel_dict_fmt_and_manual_placement() -> None:
    """clabel() supports dict level-to-label mappings (with float tolerance) and manual=[(x, y)]."""
    grid = np.linspace(-2.0, 2.0, 30)
    X, Y = np.meshgrid(grid, grid)
    Z = X**2 + Y**2

    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    cs0 = axs[0].contour(X, Y, Z, levels=[1.0, 2.0])
    axs[0].clabel(cs0, fmt={1.0 + 1e-11: "inner", 2.0: "outer"}, inline=True)

    cs1 = axs[1].contour(X, Y, Z, levels=[1.0, 2.0])
    axs[1].clabel(cs1, fmt="%.1f", manual=[(1.0, 0.0)])

    svg = fig.to_svg()
    assert "inner" in svg and "outer" in svg
    spec = json.loads(fig.to_json())
    ann1 = spec["axes"][1]["annotations"]
    assert len(ann1) == 1
    assert ann1[0]["text"] == "1.0"
    assert abs(ann1[0]["x"] - 1.0) < 0.25 and abs(ann1[0]["y"]) < 0.25
    plt.close(fig)


def test_boxplot_sequence_widths() -> None:
    """boxplot() accepts both uniform and varying per-box widths sequences."""
    rng = np.random.default_rng(0)
    data = [rng.normal(i, 0.5, size=30) for i in range(4)]
    positions = np.array([5.0, 10.0, 15.0, 20.0])

    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.0))
    axs[0].boxplot(
        data,
        positions=positions,
        widths=np.full(len(positions), 2.5),
        showfliers=False,
    )
    varying = [1.0, 2.0, 3.0, 1.5]
    axs[1].boxplot(data, positions=positions, widths=varying, showfliers=False)

    spec = json.loads(fig.to_json())
    b0 = [s["BoxPlot"]["width"] for s in spec["axes"][0]["series"] if "BoxPlot" in s]
    b1 = [s["BoxPlot"]["width"] for s in spec["axes"][1]["series"] if "BoxPlot" in s]
    assert b0 == pytest.approx([2.5])
    assert b1 == pytest.approx(varying)
    assert len(fig.to_png(dpi=90)) > 500
    plt.close(fig)


def test_add_subplot_sharex_and_sharey() -> None:
    """Figure.add_subplot(gs[...], sharex=ax / sharey=ax) handles sharing cleanly."""
    fig = plt.figure(figsize=(6.0, 3.0))
    gs = plt.GridSpec(1, 2, width_ratios=(3, 1))
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_ylim(-2.0, 4.0)
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    ax0.plot([0.0, 1.0], [0.0, 1.0])
    ax1.barh([0.0, 1.0], [2.0, 3.0])

    assert getattr(ax1, "_sharey", None) is ax0
    assert ax1.get_ylim() == pytest.approx((-2.0, 4.0))
    assert len(fig.to_svg()) > 500
    plt.close(fig)


def test_streamplot_density_sequence_2d_linewidth_and_arrowhead_parity() -> None:
    """streamplot() supports density=[dx, dy], 2D linewidth arrays, and PNG/PDF arrowhead parity."""
    Y, X = np.mgrid[-2.0:2.0:20j, -2.0:2.0:20j]
    U = -1.0 - X**2 + Y
    V = 1.0 + X - Y**2
    speed = np.hypot(U, V)
    lw_2d = 5.0 * speed / speed.max()

    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.streamplot(X, Y, U, V, density=[0.5, 1.1], color="k", linewidth=lw_2d)

    spec = json.loads(fig.to_json())
    sp = spec["axes"][0]["series"][0]["StreamPlot"]
    assert sp["density"] == pytest.approx(0.5)
    assert sp["density_y"] == pytest.approx(1.1)
    assert sp["linewidth_field"] is not None and len(sp["linewidth_field"]) == 400

    svg = fig.to_svg()
    sws = sorted({float(m) for m in re.findall(r'stroke-width="([0-9.]+)"', svg)})
    assert len(sws) > 5

    # Arrowhead polygons in SVG should be ~5.5 pt long for default arrow_size=4.0
    polys = re.findall(r'<polygon points="([^"]+)"', svg)
    assert len(polys) >= 4
    pts0 = [tuple(map(float, pair.split(","))) for pair in polys[0].split()]
    base_mid = (0.5 * (pts0[1][0] + pts0[2][0]), 0.5 * (pts0[1][1] + pts0[2][1]))
    head_len = (
        (pts0[0][0] - base_mid[0]) ** 2 + (pts0[0][1] - base_mid[1]) ** 2
    ) ** 0.5
    assert 4.5 <= head_len <= 6.6

    assert len(fig.to_pdf()) > 1000
    assert len(fig.to_png(dpi=100)) > 1000

    with pytest.raises(ValueError, match="density"):
        ax.streamplot(X, Y, U, V, density=[0.5, 1.0, 1.5])
    plt.close(fig)


def test_poincare_nodes_sequence_s_linewidth_and_color_list() -> None:
    """poincare_nodes() supports sequence s=, linewidth= alias, and per-node color= list."""
    pts = np.array([[0.2, 0.1], [-0.3, 0.2], [0.1, -0.4], [-0.2, -0.3]])
    per_node_colors = ["#1E4E79", "#1E4E79", "#C83E2B", "#C83E2B"]
    sizes = [30.0, 60.0, 90.0, 120.0]

    fig, ax = plt.subplots()
    ax.poincare(distance_rings=[1.0, 2.0])
    ax.poincare_nodes(pts, color=per_node_colors, s=sizes, linewidth=1.1)

    spec = json.loads(fig.to_json())
    scs = [s["Scatter"] for s in spec["axes"][0]["series"] if "Scatter" in s]
    assert len(scs) == 4
    assert [s["sizes"][0] for s in scs] == pytest.approx(sizes)
    assert all(s["edgewidth"] == pytest.approx(1.1) for s in scs)
    # Distinct colors between node 0 (#1E4E79) and node 2 (#C83E2B)
    assert scs[0]["color"] != scs[2]["color"]
    assert len(fig.to_svg()) > 500
    plt.close(fig)


def test_pcolormesh_honors_continuous_norms_and_log_colorbar_ticks() -> None:
    """pcolormesh() honors LogNorm/SymLogNorm/PowerNorm/TwoSlopeNorm and emits log colorbar ticks."""
    z = np.geomspace(0.02, 10.0, 25).reshape(5, 5)
    edges = np.arange(6, dtype=float)

    fig, ax = plt.subplots()
    pm = ax.pcolormesh(
        edges, edges, z, cmap="magma", norm=plt.LogNorm(vmin=0.02, vmax=10.0)
    )
    fig.colorbar(pm, ax=ax)
    svg = fig.to_svg()
    texts = re.findall(r"<text[^>]*>([^<]+)</text>", svg)
    assert "0.1" in texts or "10^-1" in "".join(texts)

    spec = json.loads(fig.to_json())
    assert "Log" in str(spec["axes"][0]["config"].get("color_norm"))
    plt.close(fig)

    for norm_obj in (
        plt.SymLogNorm(linthresh=0.5, vmin=-10.0, vmax=10.0),
        plt.PowerNorm(gamma=0.5, vmin=0.0, vmax=10.0),
        plt.TwoSlopeNorm(vcenter=0.0, vmin=-2.0, vmax=10.0),
    ):
        f2, a2 = plt.subplots()
        m2 = a2.pcolormesh(edges, edges, z - 1.0, cmap="viridis", norm=norm_obj)
        assert getattr(m2.norm, "kind", None) == norm_obj.kind
        plt.close(f2)


def test_annotate_offset_points_on_logscale() -> None:
    """annotate(..., textcoords='offset points') applies point offsets in display space on log axes."""
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.set_xscale("log")
    ax.set_xlim(1.0, 400.0)
    ax.set_ylim(-0.5, 1.5)
    ax.barh([0, 1], [0.65, 284.0], left=1.0, height=0.5)
    ax.annotate(
        "LOW", (1.65, 0), xytext=(8, 0), textcoords="offset points", va="center"
    )
    ax.annotate(
        "HIGH", (285.0, 1), xytext=(8, 0), textcoords="offset points", va="center"
    )
    svg = fig.to_svg()
    m_low = re.search(r'<text x="([0-9.]+)"[^>]*>LOW</text>', svg)
    m_high = re.search(r'<text x="([0-9.]+)"[^>]*>HIGH</text>', svg)
    assert m_low is not None and m_high is not None
    x_low, x_high = float(m_low.group(1)), float(m_high.group(1))
    assert x_low < 95.0
    assert x_high > x_low + 180.0
    plt.close(fig)


def test_pathpatch_curve4_smooth_open_and_collinear() -> None:
    """PathPatch with Path.CURVE4 tessellates smoothly, preserves open paths, and keeps collinear strokes."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    axs[0].set_xlim(0.0, 10.0)
    axs[0].set_ylim(0.0, 6.0)
    p_h = Path(
        [(1, 4), (4, 4), (6, 4), (9, 4)],
        [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4],
    )
    p_d = Path(
        [(9, 4), (5, 4), (5, 1), (1, 1)],
        [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4],
    )
    axs[0].add_patch(PathPatch(p_h, facecolor="none", edgecolor="#0000ff", lw=2.0))
    axs[0].add_patch(PathPatch(p_d, facecolor="none", edgecolor="#ff0000", lw=2.0))

    verts = [
        (0.0, 0.1),
        (0.5, 0.1),
        (0.5, 0.7),
        (1.0, 0.7),
        (1.0, 0.9),
        (0.5, 0.9),
        (0.5, 0.3),
        (0.0, 0.3),
        (0.0, 0.1),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.LINETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    axs[1].add_patch(
        PathPatch(Path(verts, codes), fc="#2878a5", ec="#111111", lw=1.0, alpha=0.65)
    )

    svg = fig.to_svg()
    assert "#0000ff" in svg.lower()
    red_paths = [
        line
        for line in svg.splitlines()
        if "#ff0000" in line.lower() and "<path" in line
    ]
    assert len(red_paths) == 1
    assert " Z" not in red_paths[0]
    assert red_paths[0].count(" L ") >= 40

    spec = json.loads(fig.to_json())
    ribbon_pts = spec["axes"][1]["patches"][0]["Polygon"]["points"]
    assert len(ribbon_pts) >= 100
    plt.close(fig)


def test_hist_multiseries_color_list() -> None:
    """Multi-series ax.hist([d1, d2, d3], color=[c1, c2, c3]) applies distinct per-series colors."""
    rng = np.random.default_rng(1)
    d1 = rng.normal(0.2, 0.08, 80)
    d2 = rng.normal(0.5, 0.08, 80)
    d3 = rng.normal(0.8, 0.08, 80)
    palette = ["#1E4E79", "#8F3D5E", "#C83E2B"]

    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.0))
    axs[0].hist(
        [d1, d2, d3],
        bins=np.linspace(0.0, 1.0, 9),
        density=True,
        color=palette,
        label=["A", "B", "C"],
    )
    axs[1].hist(
        [d1, d2, d3],
        bins=np.linspace(0.0, 1.0, 9),
        stacked=True,
        color=palette,
    )

    spec = json.loads(fig.to_json())
    for ax_idx in (0, 1):
        cols = [s["Bar"]["color"] for s in spec["axes"][ax_idx]["series"]]
        assert len(cols) == 3
        assert cols[0] != cols[1] and cols[1] != cols[2] and cols[0] != cols[2]
    plt.close(fig)


def test_scatter_per_point_edgecolors_across_backends() -> None:
    """ax.scatter() supports per-point edgecolors lists and RGBA arrays across SVG, PDF, and PNG."""
    ecs = ["#1E4E79", "#8F3D5E", "#C83E2B"]
    fig, axs = plt.subplots(ncols=2, figsize=(6.5, 3.0))
    axs[0].scatter(
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
        s=100.0,
        facecolors="white",
        edgecolors=ecs,
        linewidths=2.0,
    )
    axs[1].scatter(
        [1.0, 2.0, 3.0],
        [3.0, 2.0, 1.0],
        s=[60.0, 90.0, 120.0],
        c=[0.1, 0.5, 0.9],
        cmap="viridis",
        edgecolors=np.array(
            [[0.1, 0.2, 0.8, 1.0], [0.8, 0.2, 0.1, 1.0], [0.1, 0.6, 0.2, 1.0]]
        ),
        lw=1.5,
    )
    svg = fig.to_svg().lower()
    for hx in ("#1e4e79", "#8f3d5e", "#c83e2b"):
        assert hx in svg
    assert len(fig.to_pdf()) > 1000
    assert len(fig.to_png(dpi=100)) > 1000
    plt.close(fig)


def test_arrow_data_unit_head_width_and_lw_alias() -> None:
    """ax.arrow() scales head_width/head_length in data units and accepts lw= alias."""
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.arrow(0.2, 0.2, 0.3, 0.3, color="#c62828", head_width=0.1)
    ax.arrow(0.1, 0.7, 0.3, 0.0, color="#1e4e79", head_width=0.05, lw=0)

    svg = fig.to_svg()
    m = re.search(r'<polygon points="([^"]+)" fill="#c62828"', svg)
    assert m is not None
    pts = [tuple(map(float, pair.split(","))) for pair in m.group(1).split()]
    w_pt = ((pts[1][0] - pts[2][0]) ** 2 + (pts[1][1] - pts[2][1]) ** 2) ** 0.5
    assert w_pt > 12.0
    plt.close(fig)


def test_plot_markevery_modes() -> None:
    """ax.plot(..., markevery=...) marks only selected indices across int, slice, list, and float."""
    x = np.arange(6, dtype=float)
    fig, axs = plt.subplots(ncols=3, figsize=(8.0, 2.8))
    axs[0].plot(x, x, marker="s", color="#0072b2", markevery=[0, 2, 4])
    axs[1].plot(x, x, marker="s", color="#d55e00", markevery=2)
    axs[2].plot(x, x, marker="s", color="#009e73", markevery=0.45)

    svg = fig.to_svg().lower()
    n_blue = sum(
        1 for ln in svg.splitlines() if "<rect" in ln and 'fill="#0072b2"' in ln
    )
    n_orange = sum(
        1 for ln in svg.splitlines() if "<rect" in ln and 'fill="#d55e00"' in ln
    )
    n_green = sum(
        1 for ln in svg.splitlines() if "<rect" in ln and 'fill="#009e73"' in ln
    )
    assert n_blue == 3
    assert n_orange == 3
    assert 2 <= n_green <= 4
    plt.close(fig)


def test_bar_label_padding_points_and_graph_explicit_pos() -> None:
    """bar_label(padding=...) uses points (not span multiples) and graph(pos=...) defaults rescale=False."""
    xs = [0.0, 1.0, 2.0]
    heights = [0.82, 0.46, 0.22]
    fig, ax = plt.subplots()
    ax.bar(xs, heights, width=0.5)
    ax.set_ylim(0.0, 1.0)
    ax.bar_label(xs, heights, fmt="%.2f", padding=2)

    spec = json.loads(fig.to_json())
    ys = [a["y"] for a in spec["axes"][0]["annotations"]]
    assert len(ys) == 3
    assert all(h < y < 0.95 for h, y in zip(heights, ys))
    plt.close(fig)

    pos = {0: (-2.0, 0.0), 1: (2.0, 0.0)}
    fig_g, ax_g = plt.subplots()
    ax_g.graph([(0, 1)], pos=pos)
    spec_g = json.loads(fig_g.to_json())
    edge_x = spec_g["axes"][0]["series"][0]["Line"]["x"]
    assert edge_x == pytest.approx([-2.0, 2.0])
    plt.close(fig_g)


def test_connectionpatch_inset_transaxes_to_parent_transdata() -> None:
    """ConnectionPatch resolves mixed inset.transAxes -> ax.transData coordinates accurately."""
    from matplotlib.patches import ConnectionPatch

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.scatter([0.6], [0.5], s=80, color="#c83e2b", zorder=5)
    ax.format(xlim=(-1.0, 1.0), ylim=(-1.0, 1.0))
    inset = ax.inset_axes([0.05, 0.05, 0.35, 0.35], zoom=False)
    inset.plot([0.0, 1.0], [0.0, 1.0], color="#2878a5")
    inset.format(xticks=[], yticks=[])
    ax.add_artist(
        ConnectionPatch(
            xyA=(1.0, 0.5),
            coordsA=inset.transAxes,
            xyB=(0.6, 0.5),
            coordsB=ax.transData,
            arrowstyle="-",
            color="#222222",
            lw=1.2,
            clip_on=False,
            zorder=6,
        )
    )

    spec = json.loads(fig.to_json())
    lines = [s["Line"] for s in spec["axes"][0]["series"] if "Line" in s]
    assert len(lines) == 1
    assert lines[0]["x"][0] == pytest.approx(-0.2, abs=0.05)
    assert lines[0]["y"][0] == pytest.approx(-0.55, abs=0.05)
    assert lines[0]["x"][-1] == pytest.approx(0.6, abs=1e-6)
    assert lines[0]["y"][-1] == pytest.approx(0.5, abs=1e-6)
    assert len(fig.to_png(dpi=100)) > 500
    plt.close(fig)


def test_scoped_sharex_sharey_isolates_unrelated_panel_and_syncs_both_directions() -> (
    None
):
    """add_subplot(sharex/sharey) links only the named group without mutating figure-wide sharing."""
    fig = plt.figure(figsize=(8.0, 3.0), share=False)
    gs = plt.GridSpec(1, 3)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0.0, 4.0)
    ax_a.set_ylim(0.0, 4.0)
    ax_b = fig.add_subplot(gs[0, 1], sharex=ax_a, sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 2])
    x = np.arange(6.0)
    ax_a.plot(x, x)
    ax_b.plot(x, x)
    ax_c.plot(x + 100.0, x + 100.0)
    ax_a.set_xlim(1.0, 9.0)
    ax_a.set_ylim(2.0, 8.0)
    ax_a.format(xticks=[1.0, 4.0, 9.0], yticks=[2.0, 5.0, 8.0])

    assert fig.get_axis_sharing() == (0, 0)
    assert ax_b.get_xlim() == pytest.approx((1.0, 9.0))
    assert ax_b.get_ylim() == pytest.approx((2.0, 8.0))
    assert ax_b.get_xticks().tolist() == pytest.approx([1.0, 4.0, 9.0])
    assert ax_b.get_yticks().tolist() == pytest.approx([2.0, 5.0, 8.0])
    c_ylo, c_yhi = ax_c.get_ylim()
    assert c_ylo > 99.0 and c_yhi > 105.0

    # Reverse direction mutation (child -> parent) leaves unrelated panel c untouched
    ax_b.set_xlim(0.5, 5.5)
    assert ax_a.get_xlim() == pytest.approx((0.5, 5.5))
    assert ax_c.get_xlim()[0] > 99.0
    svg = fig.to_svg()
    assert "100" in svg and "105" in svg
    plt.close(fig)


def test_streamplot_zero_linewidth_suppressed() -> None:
    """streamplot() with 2D linewidth=0.0 suppresses strokes instead of falling back to base width."""
    Y, X = np.mgrid[-1.0:1.0:20j, -1.0:1.0:20j]
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.streamplot(
        X,
        Y,
        np.ones_like(X),
        np.zeros_like(X),
        density=[0.25, 0.4],
        linewidth=np.where(Y < 0.0, 0.0, 0.5),
        color="red",
    )
    svg = fig.to_svg()
    red_lines = [ln for ln in svg.splitlines() if 'stroke="#ff0000"' in ln.lower()]
    assert red_lines
    widths = set(re.findall(r'stroke-width="([0-9.]+)"', "\n".join(red_lines)))
    assert widths == {"0.50"}
    pb = json.loads(fig._handle.layout_json())["axes"][0]["plot_box"]
    ymid = pb["y"] + 0.5 * pb["height"]
    lower_strokes = [
        ln
        for ln in red_lines
        if float(re.search(r'y1="([0-9.]+)"', ln).group(1)) > ymid + 2.0  # type: ignore[union-attr]
    ]
    assert len(lower_strokes) == 0
    plt.close(fig)


def test_scatter_edgecolors_preserves_input_order_and_set_offsets_sync() -> None:
    """Per-point scatter edgecolors preserves input z-order and syncs set_offsets()."""
    fig, ax = plt.subplots()
    ax.scatter(
        [2.0, 2.0, 2.0],
        [1.0, 1.0, 1.0],
        s=200.0,
        facecolors="white",
        edgecolors=["red", "green", "red"],
        lw=3.0,
    )
    svg = fig.to_svg()
    strokes = re.findall(r'<circle[^>]*stroke="([^"]+)"', svg)
    assert strokes == ["#ff0000", "#008000", "#ff0000"]
    plt.close(fig)

    fig2, ax2 = plt.subplots()
    h = ax2.scatter(
        [1.0, 2.0, 3.0],
        [1.0, 1.0, 1.0],
        s=150.0,
        facecolors="white",
        edgecolors=["red", "green", "blue"],
        lw=2.0,
    )
    h.set_offsets([[1.0, 0.5], [2.0, 0.5], [3.0, 0.5]])
    spec = json.loads(fig2.to_json())
    ys = [s["Scatter"]["y"] for s in spec["axes"][0]["series"] if "Scatter" in s]
    assert ys == [[0.5], [0.5], [0.5]]
    plt.close(fig2)


def test_tuple_dash_lengths_and_phase_offset_on_reflines_and_grid() -> None:
    """axvline, axhline, and gridlinestyle preserve custom dash arrays and phase offsets."""
    svgs: list[str] = []
    pdfs: list[bytes] = []
    pngs: list[bytes] = []
    for ls in [(0, (3, 2)), (2, (9, 5))]:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=True, gridlinestyle=ls)
        ax.axvline(0.4, color="red", lw=1.0, ls=ls)
        ax.axhline(0.3, color="blue", lw=1.0, ls=ls)
        svgs.append(fig.to_svg())
        pdfs.append(fig.to_pdf())
        pngs.append(fig.to_png(dpi=100))
        plt.close(fig)

    assert 'stroke-dasharray="3.00,2.00"' in svgs[0]
    assert 'stroke-dasharray="9.00,5.00"' in svgs[1]
    assert 'stroke-dashoffset="2.00"' in svgs[1]
    assert svgs[0] != svgs[1]
    assert pdfs[0] != pdfs[1]
    assert pngs[0] != pngs[1]


def test_3d_plot_format_string_preserves_linestyle() -> None:
    """3D ax.plot(x, y, z, 'r--') preserves linestyle across SVG, PDF, and PNG."""
    x = np.arange(6.0)
    fig_d, ax_d = plt.subplots(projection="3d")
    ax_d.plot(x, x[::-1] + 1.0, x * x, "r--")
    svg_d = fig_d.to_svg()
    red_lines = [ln for ln in svg_d.splitlines() if 'stroke="#ff0000"' in ln.lower()]
    assert red_lines
    assert all("stroke-dasharray=" in ln for ln in red_lines)

    fig_s, ax_s = plt.subplots(projection="3d")
    ax_s.plot(x, x[::-1] + 1.0, x * x, "r-")
    assert svg_d != fig_s.to_svg()
    assert fig_d.to_pdf() != fig_s.to_pdf()
    assert fig_d.to_png(dpi=100) != fig_s.to_png(dpi=100)
    plt.close(fig_d)
    plt.close(fig_s)


def test_diagonal_arrow_head_width_aspect_invariant() -> None:
    """ax.arrow(..., head_width=...) preserves exact data-space head width on wide/inverted axes."""
    for xlim, ylim in [((0.0, 1.0), (0.0, 1.0)), ((1.0, 0.0), (1.0, 0.0))]:
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        ax.format(xlim=xlim, ylim=ylim, grid=False)
        ax.arrow(0.1, 0.4, 0.4, 0.4, head_width=0.1, lw=1.0, color="blue")
        svg = fig.to_svg()
        pb = json.loads(fig._handle.layout_json())["axes"][0]["plot_box"]
        m = re.search(r'<polygon points="([^"]+)"', svg)
        assert m is not None
        pts = [tuple(map(float, pair.split(","))) for pair in m.group(1).split()]
        hw = (
            ((pts[2][0] - pts[1][0]) / pb["width"]) ** 2
            + ((pts[2][1] - pts[1][1]) / pb["height"]) ** 2
        ) ** 0.5
        assert hw == pytest.approx(0.1, abs=1e-3)
        plt.close(fig)


def test_bar_rejects_invalid_hatch_strings() -> None:
    """Public bar() rejects invalid scalar and list hatch patterns with ValueError."""
    fig, ax = plt.subplots()
    for bad in (["bad", "x?"], "bad", "/@", "x?"):
        with pytest.raises(ValueError, match="Invalid hatch"):
            ax.bar([1.0, 2.0], [1.0, 1.0], hatch=bad)
    plt.close(fig)


def test_deferred_annotate_offset_points_and_bar_label_padding() -> None:
    """annotate(offset points) after format() and bar_label(padding=6) match exact pt offsets."""
    for xscale, yscale, xlim, ylim in [
        ("log", "log", (1.0, 100.0), (1.0, 100.0)),
        ("linear", "linear", (0.0, 20.0), (0.0, 20.0)),
        ("linear", "linear", (20.0, 0.0), (20.0, 0.0)),
    ]:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xscale=xscale, yscale=yscale, xlim=xlim, ylim=ylim)
        for text, offset in [("A", (0, 0)), ("B", (12, 9))]:
            ax.annotate(
                text,
                (10.0, 10.0),
                xytext=offset,
                textcoords="offset points",
                va="center",
            )
        ax.format(ylabel="Response", xlabel="Time")
        svg = fig.to_svg()
        m_a = re.search(r'x="([0-9.]+)" y="([0-9.]+)"[^>]*>A<', svg)
        m_b = re.search(r'x="([0-9.]+)" y="([0-9.]+)"[^>]*>B<', svg)
        assert m_a is not None and m_b is not None
        assert float(m_b.group(1)) - float(m_a.group(1)) == pytest.approx(
            12.0, abs=0.05
        )
        assert float(m_a.group(2)) - float(m_b.group(2)) == pytest.approx(9.0, abs=0.05)
        plt.close(fig)

    def _bar_label_coords(
        pad: float, *, horiz: bool = False, logy: bool = False
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        fig_b, ax_b = plt.subplots(figsize=(4.0, 3.0))
        if logy:
            ax_b.format(yscale="log", ylim=(1.0, 100.0))
        if horiz:
            ax_b.barh([2.0, 4.0], [5.0, 7.0], height=0.5)
        else:
            ax_b.bar([2.0, 4.0], [5.0, 7.0], width=0.5)
        ax_b.bar_label(
            [2.0, 4.0], [5.0, 7.0], padding=pad, fmt="%.0f", horizontal=horiz
        )
        svg_b = fig_b.to_svg()
        m5 = re.findall(r'x="([0-9.]+)" y="([0-9.]+)"[^>]*>5<', svg_b)[-1]
        m7 = re.findall(r'x="([0-9.]+)" y="([0-9.]+)"[^>]*>7<', svg_b)[-1]
        plt.close(fig_b)
        return (float(m5[0]), float(m5[1])), (float(m7[0]), float(m7[1]))

    p0_5, p0_7 = _bar_label_coords(0.0)
    p6_5, p6_7 = _bar_label_coords(6.0)
    assert (p0_5[1] - p6_5[1]) == pytest.approx(6.0, abs=0.05)
    assert (p0_7[1] - p6_7[1]) == pytest.approx(6.0, abs=0.05)

    h0_5, h0_7 = _bar_label_coords(0.0, horiz=True)
    h6_5, h6_7 = _bar_label_coords(6.0, horiz=True)
    assert (h6_5[0] - h0_5[0]) == pytest.approx(6.0, abs=0.05)
    assert (h6_7[0] - h0_7[0]) == pytest.approx(6.0, abs=0.05)

    l0_5, l0_7 = _bar_label_coords(0.0, logy=True)
    l6_5, l6_7 = _bar_label_coords(6.0, logy=True)
    assert (l0_5[1] - l6_5[1]) == pytest.approx(6.0, abs=0.05)
    assert (l0_7[1] - l6_7[1]) == pytest.approx(6.0, abs=0.05)


def test_scoped_share_intermediate_render_does_not_freeze_autoscale() -> None:
    """Rendering a shared axes group once must not freeze subsequent autoscale bounds."""
    x = np.linspace(0.0, 5.0, 10)

    def _run(*, mid_render: bool) -> tuple[list[list[float]], str]:
        fig = plt.figure(figsize=(7.0, 2.5), share=False)
        gs = plt.GridSpec(1, 3)
        a = fig.add_subplot(gs[0, 0])
        b = fig.add_subplot(gs[0, 1], sharex=a, sharey=a)
        c = fig.add_subplot(gs[0, 2])
        a.plot(x, x)
        b.plot(x + 10.0, x + 10.0)
        c.plot(x + 100.0, x + 100.0)
        if mid_render:
            _ = fig.to_svg()
        b.plot(x + 25.0, x + 25.0, color="#ff00ff")
        svg = fig.to_svg()
        lims = [list(a.get_xlim()), list(b.get_xlim()), list(c.get_xlim())]
        plt.close(fig)
        return lims, svg

    lims_direct, svg_direct = _run(mid_render=False)
    lims_mid, svg_mid = _run(mid_render=True)
    for got, exp in zip(lims_mid, lims_direct, strict=True):
        assert got == pytest.approx(exp, abs=1e-6)
    assert lims_mid[0][1] > 30.0
    assert lims_mid[1][1] > 30.0
    assert lims_mid[2][0] > 99.0 and lims_mid[2][1] < 106.0
    assert "#ff00ff" in svg_direct.lower()
    assert "#ff00ff" in svg_mid.lower()

    # Explicit user limits after an intermediate render must still stick.
    fig2 = plt.figure(figsize=(7.0, 2.5), share=False)
    gs2 = plt.GridSpec(1, 3)
    a2 = fig2.add_subplot(gs2[0, 0])
    b2 = fig2.add_subplot(gs2[0, 1], sharex=a2, sharey=a2)
    c2 = fig2.add_subplot(gs2[0, 2])
    a2.plot(x, x)
    b2.plot(x + 10.0, x + 10.0)
    c2.plot(x + 100.0, x + 100.0)
    _ = fig2.to_svg()
    a2.set_xlim(0.0, 50.0)
    _ = fig2.to_svg()
    assert a2.get_xlim() == pytest.approx((0.0, 50.0), abs=1e-6)
    assert b2.get_xlim() == pytest.approx((0.0, 50.0), abs=1e-6)
    assert c2.get_xlim()[0] > 99.0
    plt.close(fig2)


def test_bar_label_autoscaled_log_bars_and_barh() -> None:
    """Autoscaled log bar() and barh() keep positive limits and exact 6 pt bar_label padding."""

    def _run(
        pad: float, *, horiz: bool
    ) -> tuple[tuple[float, float], list[tuple[float, float]], str]:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        if horiz:
            ax.format(xscale="log")
            ax.barh([2.0, 4.0], [5.0, 7.0], height=0.5)
        else:
            ax.format(yscale="log")
            ax.bar([2.0, 4.0], [5.0, 7.0], width=0.5)
        ax.bar_label([2.0, 4.0], [5.0, 7.0], padding=pad, fmt="%.0f", horizontal=horiz)
        svg = fig.to_svg()
        lim = ax.get_xlim() if horiz else ax.get_ylim()
        pts = []
        for lbl in ("5", "7"):
            m = re.findall(rf'x="([0-9.]+)" y="([0-9.]+)"[^>]*>{lbl}<', svg)[-1]
            pts.append((float(m[0]), float(m[1])))
        plt.close(fig)
        return lim, pts, svg

    for horiz in (False, True):
        lim0, pts0, svg0 = _run(0.0, horiz=horiz)
        lim6, pts6, svg6 = _run(6.0, horiz=horiz)
        assert lim0[0] > 0.0 and lim0[1] > 7.0
        assert lim6[0] > 0.0 and lim6[1] > 7.0
        # Bars must be drawn with positive height/width inside SVG.
        assert "<rect " in svg0 and "<rect " in svg6
        if horiz:
            assert (pts6[0][0] - pts0[0][0]) == pytest.approx(6.0, abs=0.05)
            assert (pts6[1][0] - pts0[1][0]) == pytest.approx(6.0, abs=0.05)
        else:
            assert (pts0[0][1] - pts6[0][1]) == pytest.approx(6.0, abs=0.05)
            assert (pts0[1][1] - pts6[1][1]) == pytest.approx(6.0, abs=0.05)


def test_scoped_share_direct_set_xticks_and_set_yticks_bidirectional() -> None:
    """Direct set_xticks()/set_yticks() and None resets propagate bidirectionally across scoped shared axes only."""
    import io

    from PIL import Image

    x = np.arange(6.0)

    def _build_panels():
        fig = plt.figure(figsize=(8.0, 3.0), share=False)
        gs = plt.GridSpec(1, 3)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1], sharex=ax_a, sharey=ax_a)
        ax_c = fig.add_subplot(gs[0, 2])
        ax_a.plot(x, x)
        ax_b.plot(x + 10.0, x + 10.0)
        ax_c.plot(x + 100.0, x + 100.0)
        ax_a.set_xlim(0.0, 16.0)
        ax_a.set_ylim(0.0, 16.0)
        return fig, ax_a, ax_b, ax_c

    fig_ctrl, a_ctrl, b_ctrl, _ = _build_panels()
    fig, a, b, c = _build_panels()

    a.set_xticks([1.0, 4.0, 9.0])
    a.set_yticks([2.0, 5.0, 8.0])
    assert b.get_xticks() == pytest.approx([1.0, 4.0, 9.0])
    assert b.get_yticks() == pytest.approx([2.0, 5.0, 8.0])
    assert min(c.get_xticks()) > 99.0
    assert min(c.get_yticks()) > 99.0

    b.set_xticks([1.0, 3.0, 5.0], labels=["Px", "Qx", "Rx"])
    b.set_yticks([2.0, 3.0, 6.0], labels=["Py", "Qy", "Ry"])
    assert a.get_xticks() == pytest.approx([1.0, 3.0, 5.0])
    assert a.get_yticks() == pytest.approx([2.0, 3.0, 6.0])
    assert min(c.get_xticks()) > 99.0
    assert min(c.get_yticks()) > 99.0
    # Render before reset to ensure post-export resets also clear native state cleanly.
    assert fig.to_svg().count(">Px<") == 2

    a.set_xticks(None)
    b.set_yticks(None)
    assert "xticks" not in b._format_meta
    assert "xticklabels" not in b._format_meta
    assert "yticks" not in a._format_meta
    assert "yticklabels" not in a._format_meta

    spec_rst = json.loads(fig.to_json())
    for idx in (0, 1):
        cfg = spec_rst["axes"][idx]["config"]
        assert cfg.get("xticks") is None
        assert cfg.get("yticks") is None
        assert cfg.get("xticklabels") is None
        assert cfg.get("yticklabels") is None

    assert a.get_xticks() == pytest.approx(a_ctrl.get_xticks())
    assert b.get_xticks() == pytest.approx(b_ctrl.get_xticks())
    assert a.get_yticks() == pytest.approx(a_ctrl.get_yticks())
    assert b.get_yticks() == pytest.approx(b_ctrl.get_yticks())

    svg_rst = fig.to_svg()
    svg_ctrl = fig_ctrl.to_svg()
    assert svg_rst.count(">Px<") == 0
    assert svg_rst.count(">Py<") == 0
    assert svg_rst == svg_ctrl
    assert fig.to_pdf() == fig_ctrl.to_pdf()
    img_rst = np.asarray(
        Image.open(io.BytesIO(fig.to_png(dpi=144, backend="cpu"))).convert("RGBA")
    )
    img_ctrl = np.asarray(
        Image.open(io.BytesIO(fig_ctrl.to_png(dpi=144, backend="cpu"))).convert("RGBA")
    )
    assert int(np.any(img_rst != img_ctrl, axis=-1).sum()) == 0
    plt.close(fig)
    plt.close(fig_ctrl)


def test_scatter_grouped_hue_and_nan_filtered_set_offsets() -> None:
    """Grouped, NaN-filtered, and plain scatter support full and compacted set_offsets() atomically."""
    import io

    from PIL import Image

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    h = ax.scatter(
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 1.0, 1.0, 1.0],
        hue=["A", "B", "A", "B"],
        edgecolors=["red", "green", "blue", "purple"],
    )
    h.set_offsets([[1.0, 0.5], [2.0, 0.6], [3.0, 0.7], [4.0, 0.8]])
    spec = json.loads(fig.to_json())
    pts = sorted(
        (pt[0], pt[1])
        for s in spec["axes"][0]["series"]
        for pt in zip(s["Scatter"]["x"], s["Scatter"]["y"], strict=True)
    )
    assert pts == [(1.0, 0.5), (2.0, 0.6), (3.0, 0.7), (4.0, 0.8)]
    plt.close(fig)

    # NaN-filtered scatter: getter write-back (compacted len), translated write-back,
    # full original-length update, NaN introduction/restoration, and atomic bad-shape rejection.
    for extra_kw in (
        {},
        {"facecolors": "white", "edgecolors": ["red", "green", "blue", "purple"]},
        {
            "hue": ["A", "B", "A", "B"],
            "facecolors": "white",
            "edgecolors": ["red", "green", "blue", "purple"],
        },
    ):
        fig2, ax2 = plt.subplots(figsize=(4.0, 3.0))
        ax2.format(xlim=(0.0, 5.0), ylim=(0.0, 2.0), grid=False)
        h2 = ax2.scatter(
            [1.0, 2.0, 3.0, 4.0],
            [1.0, np.nan, 1.0, 1.0],
            s=150,
            lw=2,
            **extra_kw,
        )
        png_before = fig2.to_png(dpi=144, backend="cpu")
        svg_before = fig2.to_svg()
        pdf_before = fig2.to_pdf()
        offs0 = h2.get_offsets()
        assert offs0.shape == (3, 2)

        # Idempotent write-back of getter output preserves native series and rendered pixels.
        h2.set_offsets(offs0)
        assert np.array_equal(h2.get_offsets(), offs0)
        spec_wb = json.loads(fig2.to_json())
        pts_wb = sorted(
            (pt[0], pt[1])
            for s in spec_wb["axes"][0]["series"]
            for pt in zip(s["Scatter"]["x"], s["Scatter"]["y"], strict=True)
        )
        assert pts_wb == [(1.0, 1.0), (3.0, 1.0), (4.0, 1.0)]
        img0 = np.asarray(Image.open(io.BytesIO(png_before)).convert("RGBA"))
        img1 = np.asarray(
            Image.open(io.BytesIO(fig2.to_png(dpi=144, backend="cpu"))).convert("RGBA")
        )
        assert int(np.any(img0 != img1, axis=-1).sum()) == 0
        assert fig2.to_svg() == svg_before
        assert fig2.to_pdf() == pdf_before

        # Translated getter output shifts all finite markers without loss.
        h2.set_offsets(offs0 + np.array([0.0, 0.3]))
        spec_tr = json.loads(fig2.to_json())
        pts_tr = sorted(
            (pt[0], pt[1])
            for s in spec_tr["axes"][0]["series"]
            for pt in zip(s["Scatter"]["x"], s["Scatter"]["y"], strict=True)
        )
        assert pts_tr == [(1.0, 1.3), (3.0, 1.3), (4.0, 1.3)]

        # Incompatible shapes raise ValueError atomically before mutating state.
        json_guard = fig2.to_json()
        offs_guard = h2.get_offsets()
        for bad in ([[1.0, 1.0], [2.0, 2.0]], [[1.0, 1.0]] * 5, [1.0, 2.0]):
            with pytest.raises(ValueError):
                h2.set_offsets(bad)
        assert fig2.to_json() == json_guard
        assert np.array_equal(h2.get_offsets(), offs_guard)

        # Introducing and clearing a NaN in compacted offsets renders cleanly.
        h2.set_offsets([[1.0, 0.5], [np.nan, 0.7], [4.0, 0.8]])
        assert np.isnan(h2.get_offsets()[1, 0])
        assert len(fig2.to_png(dpi=144, backend="cpu")) > 0
        h2.set_offsets([[1.0, 0.5], [3.0, 0.7], [4.0, 0.8]])

        # Full original-length (4-row) update continues to map original rows 0, 2, 3.
        h2.set_offsets([[1.0, 0.5], [2.0, 0.6], [3.0, 0.7], [4.0, 0.8]])
        spec2 = json.loads(fig2.to_json())
        pts2 = sorted(
            (pt[0], pt[1])
            for s in spec2["axes"][0]["series"]
            for pt in zip(s["Scatter"]["x"], s["Scatter"]["y"], strict=True)
        )
        assert pts2 == [(1.0, 0.5), (3.0, 0.7), (4.0, 0.8)]
        assert np.allclose(h2.get_offsets(), [[1.0, 0.5], [3.0, 0.7], [4.0, 0.8]])
        plt.close(fig2)


def test_scatter_set_facecolors_preserves_series_and_row_masks_for_set_offsets() -> (
    None
):
    """Recoloring scatter via uniform, repeated-list, or distinct set_facecolors preserves set_offsets mapping."""
    import io

    from PIL import Image

    def _ser_pts(fig_obj: object) -> list[tuple[float, float]]:
        spec_d = json.loads(fig_obj.to_json())  # type: ignore[attr-defined]
        return sorted(
            (pt[0], pt[1])
            for s in spec_d["axes"][0]["series"]
            for pt in zip(s["Scatter"]["x"], s["Scatter"]["y"], strict=True)
        )

    cases: list[tuple[dict[str, object], object, bool]] = [
        (
            {"facecolors": "white", "edgecolors": ["red", "green", "blue", "purple"]},
            ["white"] * 3,
            False,
        ),
        (
            {
                "hue": ["A", "B", "A", "B"],
                "facecolors": "white",
                "edgecolors": ["red", "green", "blue", "purple"],
            },
            ["white"] * 3,
            False,
        ),
        (
            {"facecolors": "white", "edgecolors": ["red", "green", "blue", "purple"]},
            ["#ffaa00", "#00aa88", "#2266cc"],
            True,
        ),
        (
            {"hue": ["A", "B", "A", "B"]},
            ["#ffaa00", "#00aa88", "#2266cc"],
            True,
        ),
        (
            {
                "hue": ["A", "B", "A", "B"],
                "facecolors": "white",
                "edgecolors": ["red", "green", "blue", "purple"],
            },
            ["#ffaa00", "#00aa88", "#2266cc"],
            True,
        ),
        ({"color": "red"}, "red", False),
        ({"color": "red"}, ["#ffaa00", "#00aa88", "#2266cc"], True),
    ]

    for extra_kw, fc_arg, expect_distinct in cases:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.format(xlim=(0.0, 5.0), ylim=(0.0, 2.0), grid=False)
        h = ax.scatter(
            [1.0, 2.0, 3.0, 4.0],
            [1.0, np.nan, 1.0, 1.0],
            s=150,
            lw=2,
            **extra_kw,
        )
        h.set_facecolors(fc_arg)

        png0 = fig.to_png(dpi=144, backend="cpu")
        svg0 = fig.to_svg()
        pdf0 = fig.to_pdf()
        pts0 = h.get_offsets()
        assert pts0.shape == (3, 2)

        # Identity write-back preserves serialized series and rendered pixels.
        h.set_offsets(pts0)
        assert _ser_pts(fig) == [(1.0, 1.0), (3.0, 1.0), (4.0, 1.0)]
        img0 = np.asarray(Image.open(io.BytesIO(png0)).convert("RGBA"))
        img1 = np.asarray(
            Image.open(io.BytesIO(fig.to_png(dpi=144, backend="cpu"))).convert("RGBA")
        )
        assert int(np.any(img0 != img1, axis=-1).sum()) == 0
        assert fig.to_svg() == svg0
        assert fig.to_pdf() == pdf0

        # Translation shifts all finite markers cleanly.
        h.set_offsets(pts0 + np.array([0.0, 0.3]))
        assert _ser_pts(fig) == [(1.0, 1.3), (3.0, 1.3), (4.0, 1.3)]
        assert np.allclose(h.get_offsets(), [[1.0, 1.3], [3.0, 1.3], [4.0, 1.3]])

        # Original-length (4-row) update maps original rows 0, 2, 3.
        h.set_offsets([[1.0, 0.5], [2.0, 0.6], [3.0, 0.7], [4.0, 0.8]])
        assert _ser_pts(fig) == [(1.0, 0.5), (3.0, 0.7), (4.0, 0.8)]
        assert np.allclose(h.get_offsets(), [[1.0, 0.5], [3.0, 0.7], [4.0, 0.8]])

        if expect_distinct:
            cols = {
                (
                    round(s["Scatter"]["color"]["r"], 2),
                    round(s["Scatter"]["color"]["g"], 2),
                    round(s["Scatter"]["color"]["b"], 2),
                )
                for s in json.loads(fig.to_json())["axes"][0]["series"]
            }
            assert len(cols) == 3

        # 2-row and 5-row updates raise ValueError atomically without mutating state.
        json_guard = fig.to_json()
        offs_guard = h.get_offsets()
        for bad in ([[1.0, 1.0], [2.0, 2.0]], [[1.0, 1.0]] * 5):
            with pytest.raises(ValueError):
                h.set_offsets(bad)
        assert fig.to_json() == json_guard
        assert np.array_equal(h.get_offsets(), offs_guard)
        plt.close(fig)


def test_3d_dashed_line_crisp_on_cpu_png_at_multiple_dpis_and_dense_curve() -> None:
    """3D dashed lines render crisp dashes in screen-point space on CPU PNG, SVG, and PDF."""
    import io

    from PIL import Image

    def _red_components(png_bytes: bytes) -> int:
        img = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
        mask = (img[:, :, 0] > 170) & (img[:, :, 1] < 80) & (img[:, :, 2] < 80)
        h, w = mask.shape
        vis = np.zeros_like(mask, dtype=bool)
        comps = 0
        for row in range(h):
            for col in range(w):
                if mask[row, col] and not vis[row, col]:
                    comps += 1
                    stack = [(row, col)]
                    vis[row, col] = True
                    while stack:
                        cr, cc = stack.pop()
                        for dr in (-1, 0, 1):
                            for dc in (-1, 0, 1):
                                nr, nc = cr + dr, cc + dc
                                if (
                                    0 <= nr < h
                                    and 0 <= nc < w
                                    and mask[nr, nc]
                                    and not vis[nr, nc]
                                ):
                                    vis[nr, nc] = True
                                    stack.append((nr, nc))
        return comps

    for n in (6, 200):
        x = np.linspace(0.0, 5.0, n)
        y = x[::-1] + 1.0
        z = x * x
        fig_d, ax_d = plt.subplots(figsize=(4.0, 3.0), proj="3d")
        ax_d.plot(x, y, z, "r--", lw=2.0)
        fig_s, ax_s = plt.subplots(figsize=(4.0, 3.0), proj="3d")
        ax_s.plot(x, y, z, "r-", lw=2.0)

        for dpi in (144, 288):
            comps_d = _red_components(fig_d.to_png(dpi=dpi, backend="cpu"))
            comps_s = _red_components(fig_s.to_png(dpi=dpi, backend="cpu"))
            assert comps_s == 1
            assert comps_d >= 5

        svg_d = fig_d.to_svg()
        assert "stroke-dasharray" in svg_d
        assert len(fig_d.to_pdf()) > 500
        plt.close(fig_d)
        plt.close(fig_s)


def test_bar_partial_invalid_hatch_leaves_zero_series() -> None:
    """Invalid hatch element in a sequence raises ValueError before adding any bar series."""
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    with pytest.raises(ValueError, match="x\\?"):
        ax.bar([1.0, 2.0], [1.0, 1.0], hatch=["//", "x?"])
    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["series"] == []

    with pytest.raises(ValueError, match="bad"):
        ax.barh([1.0, 2.0], [1.0, 1.0], hatch=["//", "bad"])
    spec2 = json.loads(fig.to_json())
    assert spec2["axes"][0]["series"] == []
    plt.close(fig)
