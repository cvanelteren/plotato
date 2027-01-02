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
    patch_ls = [
        next(iter(p.values())).get("linestyle") for p in spec["axes"][0]["patches"]
    ]
    assert "Dashed" in patch_ls
    assert "Dotted" in patch_ls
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
