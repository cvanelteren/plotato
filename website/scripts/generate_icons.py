#!/usr/bin/env python3
"""Generate dark-stage SVG plot icons rendered natively by Plotato.

Outputs:
  - website/public/generated/plot_types/<name>.svg
  - website/src/data/plot_types.json (when not run with --svg-only / --only)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Prefer an already-installed plotato (e.g. compiled extension in active env),
# falling back to workspace python/ if not importable.
REPO_ROOT = Path(__file__).resolve().parents[2]
try:
    import plotato as pt  # noqa: E402
except ImportError:
    if str(REPO_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python"))
    import plotato as pt  # noqa: E402

WEBSITE_DIR = REPO_ROOT / "website"
OUT_SVG_DIR = WEBSITE_DIR / "public" / "generated" / "plot_types"
OUT_JSON = WEBSITE_DIR / "src" / "data" / "plot_types.json"

# Sister Rust-native palette accents for luminous dark-stage plots
COPPER = "#e87d4b"
COPPER_HI = "#f4a278"
AMBER = "#ebb35a"
TEAL = "#5ec2b0"
BLUE = "#8ab4f8"
ROSE = "#e0829d"
SLATE = "#9e8c84"
INK = "#f6f2ef"

PALETTE = [COPPER, TEAL, AMBER, BLUE, ROSE]


def clean_dark_stage_svg(svg: str) -> str:
    """Make outer figure & axes background transparent and soften frame strokes for dark stage."""
    # Remove the outer figure background rect (#121418 or #ffffff)
    svg = re.sub(
        r'<rect\s+x="0\.00"\s+y="0\.00"\s+width="[^"]+"\s+height="[^"]+"\s+fill="(?:#121418|#ffffff|#100d0e)"\s*/>',
        "",
        svg,
        count=1,
    )
    # Make axes panel background rect transparent as well
    svg = re.sub(
        r'(<rect\s+x="[0-9.]+"\s+y="[0-9.]+"\s+width="[^"]+"\s+height="[^"]+"\s+)fill="(?:#181b20|#ffffff)"',
        r'\1fill="none"',
        svg,
        count=1,
    )
    # Soften dark-theme spines/strokes without duplicating stroke-opacity
    def _soften_tag(m: re.Match[str]) -> str:
        tag = m.group(0)
        has_so = "stroke-opacity=" in tag
        repl = 'stroke="#7a6860"' if has_so else 'stroke="#7a6860" stroke-opacity="0.52"'
        tag = tag.replace('stroke="#d0d5dd"', repl)
        tag = tag.replace('stroke="#000000"', repl)
        tag = tag.replace('stroke="#22252a"', 'stroke="#d8c8b8"')
        tag = tag.replace('fill="#d0d5dd"', 'fill="#cfc0b8"')
        tag = tag.replace('fill="#000000"', 'fill="#cfc0b8"')
        tag = tag.replace('fill="#22252a"', 'fill="#faf4ec"')
        return tag

    svg = re.sub(r"<[^>]+>", _soften_tag, svg)
    return svg


def new_fig(proj=None, figsize=(2.4, 1.8)):
    kw = {"figsize": figsize, "theme": "dark"}
    if proj is not None:
        kw["proj"] = proj
    fig, ax = pt.subplots(**kw)
    try:
        ax.format(facecolor="none", xticks=[], yticks=[], grid=False)
    except Exception:
        pass
    return fig, ax


# ---------------------------------------------------------------------------
# 1D / Relational (8)
# ---------------------------------------------------------------------------
def make_plot():
    fig, ax = new_fig()
    x = np.linspace(0, 2 * np.pi, 80)
    y1 = np.sin(x) + 0.15 * np.cos(3 * x)
    y2 = 0.65 * np.cos(x - 0.5)
    ax.plot(x, y1, color=COPPER, lw=2.3)
    ax.plot(x, y2, color=TEAL, lw=2.0)
    ax.format(xlim=(0, 2 * np.pi), ylim=(-1.35, 1.35), xticks=[], yticks=[], grid=False)
    return fig


def make_scatter():
    rng = np.random.default_rng(7)
    fig, ax = new_fig()
    n = 70
    x = rng.normal(0, 1, n)
    y = 0.72 * x + rng.normal(0, 0.55, n)
    c = x + y
    ax.scatter(x, y, c=c, s=26, cmap="Fire", alpha=0.92)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_step():
    fig, ax = new_fig()
    x = np.arange(10, dtype=float)
    y1 = np.array([1.2, 2.5, 2.1, 3.8, 3.2, 4.5, 4.0, 5.1, 4.4, 5.6])
    y2 = np.array([0.8, 1.4, 1.9, 1.7, 2.6, 2.9, 2.4, 3.3, 3.8, 3.5])
    ax.step(x, y1, color=COPPER, lw=2.2)
    ax.step(x, y2, color=AMBER, lw=1.9)
    ax.format(xlim=(0, 9), ylim=(0, 6.3), xticks=[], yticks=[], grid=False)
    return fig


def make_bar():
    fig, ax = new_fig()
    x = np.arange(6, dtype=float)
    h1 = np.array([2.4, 3.8, 3.1, 4.9, 4.2, 3.5])
    h2 = np.array([1.2, 1.5, 2.0, 1.3, 1.8, 2.2])
    ax.bar(x, h1, color=COPPER, width=0.62)
    ax.bar(x, h2, bottom=h1, color=TEAL, width=0.62)
    ax.format(xlim=(-0.7, 5.7), ylim=(0, 7.2), xticks=[], yticks=[], grid=False)
    return fig


def make_area():
    fig, ax = new_fig()
    x = np.linspace(0, 10, 70)
    y = np.sin(x * 0.85) * np.exp(-0.08 * x) + 0.3 * np.cos(x * 1.7)
    ax.area(x, y, negpos=True, poscolor=COPPER, negcolor=TEAL, alpha=0.82)
    ax.format(xlim=(0, 10), ylim=(-1.35, 1.35), xticks=[], yticks=[], grid=False)
    return fig


def make_parametric():
    fig, ax = new_fig()
    t = np.linspace(0, 4 * np.pi, 180)
    r = 0.25 + 0.08 * t
    x = r * np.cos(t)
    y = r * np.sin(t)
    ax.parametric(x, y, c=t, cmap="Fire", lw=2.6)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_lollipop():
    fig, ax = new_fig()
    x = np.arange(7, dtype=float)
    y = np.array([1.8, 3.4, 2.6, 4.8, 3.9, 5.2, 3.1])
    ax.lollipop(x, y, color=AMBER)
    ax.format(xlim=(-0.6, 6.6), ylim=(0, 6.0), xticks=[], yticks=[], grid=False)
    return fig


def make_errorbar():
    fig, ax = new_fig()
    x = np.linspace(1, 7, 7)
    y = np.array([1.8, 2.9, 2.5, 4.1, 3.7, 4.9, 4.5])
    yerr = np.array([0.4, 0.55, 0.35, 0.65, 0.45, 0.5, 0.6])
    ax.errorbar(x, y, yerr=yerr, color=COPPER_HI, lw=2.0, capsize=3.5)
    ax.format(xlim=(0.4, 7.6), ylim=(0.8, 6.0), xticks=[], yticks=[], grid=False)
    return fig


# ---------------------------------------------------------------------------
# Distributions (7)
# ---------------------------------------------------------------------------
def make_raincloud():
    rng = np.random.default_rng(11)
    fig, ax = new_fig()
    data = [
        rng.normal(2.0, 0.65, 55),
        rng.normal(3.6, 0.85, 55),
        rng.normal(2.9, 0.55, 55),
    ]
    ax.raincloud(data, colors=[COPPER, TEAL, AMBER])
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_ridgeline():
    rng = np.random.default_rng(13)
    fig, ax = new_fig()
    data = [
        rng.normal(0.0, 0.8, 120),
        rng.normal(0.9, 0.7, 120),
        rng.normal(1.8, 0.9, 120),
        rng.normal(2.5, 0.65, 120),
    ]
    ax.ridgeline(data, overlap=1.65, colors=[COPPER, AMBER, TEAL, BLUE])
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_violin():
    rng = np.random.default_rng(17)
    fig, ax = new_fig()
    data = [
        rng.normal(1.5, 0.7, 80),
        np.concatenate([rng.normal(2.2, 0.4, 40), rng.normal(3.8, 0.45, 40)]),
        rng.normal(2.8, 0.9, 80),
        rng.normal(3.4, 0.55, 80),
    ]
    ax.violin(data, colors=[COPPER, TEAL, AMBER, BLUE])
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_box():
    rng = np.random.default_rng(19)
    fig, ax = new_fig()
    data = [
        rng.normal(2.0, 0.6, 60),
        rng.normal(3.1, 0.8, 60),
        rng.normal(2.6, 0.5, 60),
        rng.normal(3.9, 0.75, 60),
    ]
    ax.box(data, fillcolor=[COPPER, AMBER, TEAL, BLUE], edgecolor=INK, lw=0.9)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_beeswarm():
    rng = np.random.default_rng(23)
    fig, ax = new_fig()
    data = [
        rng.normal(1.8, 0.55, 36),
        rng.normal(3.1, 0.65, 36),
        rng.normal(2.5, 0.5, 36),
    ]
    ax.beeswarm(data, colors=[COPPER, TEAL, AMBER], orientation="v")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_hist():
    rng = np.random.default_rng(29)
    fig, ax = new_fig()
    s1 = rng.normal(-0.7, 0.9, 300)
    s2 = rng.normal(1.1, 0.75, 300)
    ax.hist(s1, bins=16, color=COPPER, alpha=0.8)
    ax.hist(s2, bins=16, color=TEAL, alpha=0.72)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_ecdf():
    rng = np.random.default_rng(31)
    fig, ax = new_fig()
    s1 = rng.normal(0.0, 1.0, 120)
    s2 = rng.normal(1.2, 0.75, 120)
    ax.ecdf(s1, color=COPPER, lw=2.2)
    ax.ecdf(s2, color=TEAL, lw=2.2)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


# ---------------------------------------------------------------------------
# 2D / Fields (6)
# ---------------------------------------------------------------------------
def make_contourf():
    fig, ax = new_fig()
    x = np.linspace(-2.5, 2.5, 28)
    y = np.linspace(-2.0, 2.0, 22)
    X, Y = np.meshgrid(x, y)
    Z = np.exp(-((X - 0.8) ** 2 + (Y - 0.4) ** 2)) - 0.85 * np.exp(
        -((X + 0.9) ** 2 + (Y + 0.5) ** 2)
    )
    ax.contourf(X, Y, Z, levels=9, cmap="IceFire")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_pcolormesh():
    fig, ax = new_fig()
    x = np.linspace(0, 4, 22)
    y = np.linspace(0, 3, 16)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(X * 1.4) * np.cos(Y * 1.6) + 0.35 * X
    ax.pcolormesh(X, Y, Z, cmap="Fire")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_heatmap():
    rng = np.random.default_rng(37)
    fig, ax = new_fig()
    A = rng.normal(0, 1, (7, 7))
    M = np.corrcoef(A)
    ax.heatmap(M, cmap="IceFire", vmin=-1, vmax=1)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_imshow():
    fig, ax = new_fig()
    x = np.linspace(-3, 3, 40)
    y = np.linspace(-2.4, 2.4, 32)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    Z = np.cos(R * 2.4) * np.exp(-0.22 * R)
    ax.imshow(Z, cmap="Magma")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_hexbin():
    rng = np.random.default_rng(41)
    fig, ax = new_fig()
    x = np.concatenate([rng.normal(-0.8, 0.7, 350), rng.normal(1.0, 0.8, 350)])
    y = np.concatenate([rng.normal(-0.5, 0.7, 350), rng.normal(0.8, 0.7, 350)])
    ax.hexbin(x, y, gridsize=11, cmap="Fire")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_tricontourf():
    rng = np.random.default_rng(43)
    fig, ax = new_fig()
    x = rng.uniform(-2, 2, 90)
    y = rng.uniform(-1.5, 1.5, 90)
    z = np.sin(x * 1.3) * np.cos(y * 1.4) + 0.3 * np.exp(-(x**2 + y**2))
    ax.tricontourf(x, y, z, levels=9, cmap="Viridis")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


# ---------------------------------------------------------------------------
# Vectors & Networks (7)
# ---------------------------------------------------------------------------
def make_curved_quiver():
    fig, ax = new_fig()
    x = np.linspace(-2, 2, 11)
    y = np.linspace(-1.5, 1.5, 9)
    X, Y = np.meshgrid(x, y)
    U = -Y - 0.25 * X
    V = X - 0.25 * Y
    ax.curved_quiver(X, Y, U, V, color=COPPER_HI)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_streamplot():
    fig, ax = new_fig()
    x = np.linspace(-2.2, 2.2, 18)
    y = np.linspace(-1.7, 1.7, 14)
    X, Y = np.meshgrid(x, y)
    U = -1.0 - X**2 + Y
    V = 1.0 + X - Y**2
    ax.streamplot(X, Y, U, V, color=TEAL, lw=1.4)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_quiver():
    fig, ax = new_fig()
    x = np.linspace(-2, 2, 8)
    y = np.linspace(-1.5, 1.5, 6)
    X, Y = np.meshgrid(x, y)
    U = np.cos(X * 0.9) - 0.3 * Y
    V = np.sin(Y * 1.1) + 0.3 * X
    ax.quiver(X, Y, U, V, color=AMBER)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_chord_diagram():
    fig, ax = new_fig()
    mat = np.array(
        [
            [0, 5, 2, 3, 1],
            [4, 0, 6, 1, 2],
            [2, 3, 0, 5, 4],
            [3, 1, 4, 0, 3],
            [1, 2, 3, 4, 0],
        ],
        dtype=float,
    )
    ax.chord_diagram(mat, colors=PALETTE, show_labels=False)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_sankey():
    fig, ax = new_fig()
    flows = [
        ("A", "X", 4.5),
        ("A", "Y", 2.0),
        ("B", "X", 2.5),
        ("B", "Z", 3.5),
        ("C", "Y", 3.0),
        ("C", "Z", 1.8),
    ]
    ax.sankey(
        flows,
        flow_cycle=[COPPER, TEAL, AMBER, BLUE, ROSE],
        node_facecolor="#b5a8a0",
        node_labels=False,
        flow_alpha=0.76,
    )
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_treemap():
    fig, ax = new_fig()
    vals = [34, 24, 18, 12, 8, 5]
    ax.treemap(vals, colors=[COPPER, TEAL, AMBER, BLUE, ROSE, COPPER_HI])
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


# ---------------------------------------------------------------------------
# Statistical & Multivariate (6)
# ---------------------------------------------------------------------------
def make_volcano():
    rng = np.random.default_rng(42)
    fig, ax = new_fig()
    n = 160
    fc = np.concatenate([
        rng.normal(0.0, 0.95, 110),
        rng.normal(2.1, 0.65, 26),
        rng.normal(-2.05, 0.65, 24),
    ])
    neg_log10_p = np.clip(
        0.52 * fc**2 + rng.exponential(0.55, size=n) + rng.uniform(0.05, 0.55, size=n),
        0.05,
        5.8,
    )
    pvalues = 10.0 ** (-neg_log10_p)
    ax.volcano(
        fc,
        pvalues,
        fc_thresh=1.0,
        p_thresh=0.05,
        top_n_labels=0,
        up_color=COPPER,
        down_color=TEAL,
        ns_color="#7a6d66",
        marker_size=20.0,
        ns_marker_size=11.0,
        alpha=0.92,
        ns_alpha=0.56,
        show_thresholds=True,
    )
    ax.format(xlabel="", ylabel="", title="", xticks=[], yticks=[], grid=False)
    return fig


def make_forest():
    fig, ax = new_fig()
    labels = ["S1", "S2", "S3", "S4", "S5"]
    est = np.array([0.42, 0.18, 0.65, -0.08, 0.51])
    lo = est - np.array([0.24, 0.28, 0.22, 0.26, 0.19])
    hi = est + np.array([0.24, 0.28, 0.22, 0.26, 0.19])
    weights = np.array([1.2, 0.8, 1.8, 0.9, 1.5])
    ax.forest(
        labels,
        est,
        lo,
        hi,
        weights=weights,
        null_value=0.0,
        show_null_line=True,
        show_ci_text=False,
        show_pooled=True,
        pooled_label="All",
        color=TEAL,
        summary_color=COPPER,
        min_marker_size=28.0,
        max_marker_size=75.0,
        whisker_linewidth=1.5,
        capsize=3.0,
        fontsize=6.5,
        xlabel="",
    )
    ax.format(xlabel="", ylabel="", title="", xticks=[], yticks=[], grid=False)
    return fig


def make_qqplot():
    rng = np.random.default_rng(77)
    fig, ax = new_fig()
    samples = np.concatenate([rng.normal(0.0, 1.0, 50), np.array([-2.7, 2.8, 3.1])])
    ax.qqplot(
        samples,
        quartile_line=True,
        show_ci=True,
        point_color=COPPER,
        line_color=AMBER,
        band_color=TEAL,
        marker_size=20.0,
        linewidth=1.8,
        alpha=0.9,
        band_alpha=0.22,
    )
    ax.format(xlabel="", ylabel="", title="", xticks=[], yticks=[], grid=False)
    return fig


def make_bland_altman():
    rng = np.random.default_rng(55)
    fig, ax = new_fig()
    true = rng.uniform(10.0, 40.0, 52)
    m1 = true + rng.normal(0.0, 1.2, 52)
    m2 = true + rng.normal(-0.6, 1.4, 52)
    ax.bland_altman(
        m1,
        m2,
        loa_sd=1.96,
        show_band=True,
        show_annotations=False,
        point_color=TEAL,
        mean_color=COPPER,
        loa_color=AMBER,
        band_color=AMBER,
        marker_size=22.0,
        alpha=0.88,
        band_alpha=0.14,
    )
    ax.format(xlabel="", ylabel="", title="", xticks=[], yticks=[], grid=False)
    return fig


def make_parallel_coords():
    rng = np.random.default_rng(91)
    fig, ax = new_fig()
    g0 = np.column_stack([
        rng.normal(0.2, 0.12, 9),
        rng.normal(0.8, 0.12, 9),
        rng.normal(0.3, 0.12, 9),
        rng.normal(0.85, 0.10, 9),
    ])
    g1 = np.column_stack([
        rng.normal(0.55, 0.12, 9),
        rng.normal(0.35, 0.12, 9),
        rng.normal(0.75, 0.12, 9),
        rng.normal(0.45, 0.12, 9),
    ])
    g2 = np.column_stack([
        rng.normal(0.85, 0.10, 9),
        rng.normal(0.65, 0.12, 9),
        rng.normal(0.25, 0.12, 9),
        rng.normal(0.2, 0.10, 9),
    ])
    data = np.vstack([g0, g1, g2])
    groups = [0] * 9 + [1] * 9 + [2] * 9
    ax.parallel_coords(
        data,
        columns=["", "", "", ""],
        groups=groups,
        curved=True,
        linewidth=1.5,
        alpha=0.78,
        show_bounds=False,
        colors=[COPPER, TEAL, AMBER],
    )
    ax.format(xlabel="", ylabel="", title="", xticks=[], yticks=[], grid=False)
    return fig


def make_radar():
    fig, ax = new_fig()
    vals = [
        [0.92, 0.80, 0.94, 0.72, 0.86, 0.90],
        [0.54, 0.88, 0.62, 0.90, 0.66, 0.58],
    ]
    ax.radar(
        vals,
        labels=["", "", "", "", "", ""],
        colors=[COPPER, TEAL],
        fill=True,
        fill_alpha=0.28,
        linewidth=2.0,
        markersize=3.6,
        vmax=1.08,
        circular=True,
        show_labels=False,
        show_ring_labels=False,
    )
    ax.format(xlabel="", ylabel="", title="", xticks=[], yticks=[], grid=False)
    return fig


def make_phylogeny():
    fig, ax = new_fig()
    newick = "(((A:1.2,B:1.0):0.8,(C:0.9,D:1.1):0.7):0.9,((E:1.3,F:0.8):0.6,G:1.5):0.8);"
    try:
        ax.phylogeny(newick, color=TEAL)
    except Exception:
        ax.phylogeny(newick)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


# ---------------------------------------------------------------------------
# Dynamical Systems (3)
# ---------------------------------------------------------------------------
def make_bifurcation():
    fig, ax = new_fig()
    mu = np.linspace(-1.2, 1.4, 140)
    mu_pos = np.linspace(0.0, 1.4, 100)
    ax.bifurcation(
        mu,
        np.zeros_like(mu),
        mu < 0.0,
        color=TEAL,
        unstable_color=SLATE,
        lw=2.1,
        mark_bifurcations=True,
        bifurcation_color=COPPER,
        bifurcation_size=44.0,
        stable_label=None,
        unstable_label=None,
    )
    ax.bifurcation(
        mu_pos,
        np.sqrt(mu_pos),
        np.ones_like(mu_pos, dtype=bool),
        color=TEAL,
        lw=2.1,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
    )
    ax.bifurcation(
        mu_pos,
        -np.sqrt(mu_pos),
        np.ones_like(mu_pos, dtype=bool),
        color=TEAL,
        lw=2.1,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
    )
    ax.format(xlim=(-1.25, 1.45), ylim=(-1.4, 1.4), xticks=[], yticks=[], grid=False)
    return fig


def make_fixed_points():
    fig, ax = new_fig()
    x = np.linspace(-1.6, 1.75, 160)
    y = -0.45 * (x + 1.35) * (x + 0.05) * (x - 1.15) ** 2
    ax.axhline(0.0, color=SLATE, lw=1.0, ls="--", alpha=0.55)
    ax.plot(x, y, color=TEAL, lw=2.0)
    ax.fixed_points(
        [-1.35, -0.05, 1.15],
        [0.0, 0.0, 0.0],
        ["unstable", "stable", "saddle"],
        color=INK,
        bifurcation_color=COPPER,
        s=60.0,
        edgewidth=1.7,
    )
    ax.format(xlim=(-1.65, 1.75), ylim=(-1.15, 0.95), xticks=[], yticks=[], grid=False)
    return fig


def make_trajectory():
    fig, ax = new_fig()
    t = np.linspace(0.0, 3.6 * np.pi, 220)
    r_in = 1.0 - 0.78 * np.exp(-0.26 * t)
    r_out = 1.0 + 0.55 * np.exp(-0.30 * t)
    ax.trajectory(
        r_in * np.cos(t),
        r_in * np.sin(t),
        color=TEAL,
        lw=1.9,
        arrows=4,
        arrow_size=6.5,
        start_marker=True,
    )
    ax.trajectory(
        r_out * np.cos(t + 1.2),
        r_out * np.sin(t + 1.2),
        color=COPPER,
        lw=2.0,
        arrows=4,
        arrow_size=6.5,
        start_marker=True,
    )
    ax.format(xlim=(-1.65, 1.65), ylim=(-1.45, 1.45), xticks=[], yticks=[], grid=False)
    return fig


# ---------------------------------------------------------------------------
# Maps & Projections (4)
# ---------------------------------------------------------------------------
def make_proj_robin():
    fig, ax = new_fig(proj="robin")
    lon = np.linspace(-180, 180, 24)
    lat = np.linspace(-80, 80, 12)
    LON, LAT = np.meshgrid(lon, lat)
    Z = np.cos(np.deg2rad(LAT) * 2.2) * np.sin(np.deg2rad(LON) * 1.5)
    try:
        ax.contourf(LON, LAT, Z, levels=6, cmap="IceFire")
    except Exception:
        pass
    ax.format(coast=True, land=False, grid=True, labels=False)
    return fig


def make_proj_ortho():
    fig, ax = new_fig(proj="ortho")
    try:
        ax.format(coast=True, land=True, ocean=True, grid=True, labels=False)
    except Exception:
        ax.format(coast=True)
    return fig


def make_polar():
    fig, ax = new_fig(proj="polar")
    theta = np.linspace(0, 2 * np.pi, 120)
    r1 = 1.0 + 0.45 * np.cos(3 * theta)
    r2 = 0.75 + 0.35 * np.sin(2 * theta + 0.7)
    ax.plot(theta, r1, color=COPPER, lw=2.2)
    ax.plot(theta, r2, color=TEAL, lw=2.0)
    return fig


def make_taylor():
    fig, ax = new_fig(proj="taylor")
    stds = np.array([0.85, 1.08, 1.25, 0.94, 1.15])
    corrs = np.array([0.92, 0.84, 0.71, 0.62, 0.95])
    try:
        ax.scatter(stds, corrs, c=np.arange(len(stds)), cmap="Fire", s=40)
    except Exception:
        ax.plot(stds, corrs, color=COPPER)
    return fig


GROUPS = [
    {
        "id": "relational",
        "title": "1D & Relational",
        "description": "High-speed lines, scatters, stacked bars, areas, parametric spirals, and error bars.",
        "items": [
            ("plot", "ax.plot()", 'ax.plot(x, y, color="#e87d4b", lw=2.2)', make_plot),
            ("scatter", "ax.scatter()", 'ax.scatter(x, y, c=z, cmap="Fire")', make_scatter),
            ("step", "ax.step()", 'ax.step(x, y, where="mid")', make_step),
            ("bar", "ax.bar()", "ax.bar(x, heights, bottom=base)", make_bar),
            ("area", "ax.area()", "ax.area(x, y, negpos=True)", make_area),
            ("parametric", "ax.parametric()", 'ax.parametric(x, y, c=t, cmap="Fire")', make_parametric),
            ("lollipop", "ax.lollipop()", "ax.lollipop(categories, values)", make_lollipop),
            ("errorbar", "ax.errorbar()", "ax.errorbar(x, y, yerr=sigma)", make_errorbar),
        ],
    },
    {
        "id": "distribution",
        "title": "Distributions",
        "description": "Statistical summaries computed natively in Rust with deterministic KDE and jitter.",
        "items": [
            ("raincloud", "ax.raincloud()", "ax.raincloud(groups)", make_raincloud),
            ("ridgeline", "ax.ridgeline()", "ax.ridgeline(samples, overlap=0.65)", make_ridgeline),
            ("violin", "ax.violin()", "ax.violin(groups)", make_violin),
            ("box", "ax.box()", "ax.box(groups)", make_box),
            ("beeswarm", "ax.beeswarm()", "ax.beeswarm(groups)", make_beeswarm),
            ("hist", "ax.hist()", "ax.hist(sample, bins=24)", make_hist),
            ("ecdf", "ax.ecdf()", "ax.ecdf(sample)", make_ecdf),
        ],
    },
    {
        "id": "statistical",
        "title": "Statistical and multivariate",
        "description": "Volcano, forest, Q-Q, Bland-Altman, parallel coordinates, and radar charts rendered natively in Rust.",
        "items": [
            ("volcano", "ax.volcano()", "ax.volcano(log2fc, pvalues, labels=genes)", make_volcano),
            ("forest", "ax.forest()", "ax.forest(studies, est, ci_low, ci_high, show_pooled=True)", make_forest),
            ("qqplot", "ax.qqplot()", "ax.qqplot(samples, show_ci=True)", make_qqplot),
            ("bland_altman", "ax.bland_altman()", "ax.bland_altman(m1, m2)", make_bland_altman),
            ("parallel_coords", "ax.parallel_coords()", "ax.parallel_coords(data, columns=cols, groups=g)", make_parallel_coords),
            ("radar", "ax.radar()", "ax.radar(values, labels=axes_labels)", make_radar),
        ],
    },
    {
        "id": "field",
        "title": "2D & Fields",
        "description": "Filled contours, meshes, correlation matrices, hexbinning, and unstructured grids.",
        "items": [
            ("contourf", "ax.contourf()", 'ax.contourf(X, Y, Z, levels=10, cmap="IceFire")', make_contourf),
            ("pcolormesh", "ax.pcolormesh()", 'ax.pcolormesh(X, Y, Z, cmap="Fire")', make_pcolormesh),
            ("heatmap", "ax.heatmap()", 'ax.heatmap(corr, cmap="IceFire", vmin=-1, vmax=1)', make_heatmap),
            ("imshow", "ax.imshow()", 'ax.imshow(grid, cmap="Magma")', make_imshow),
            ("hexbin", "ax.hexbin()", 'ax.hexbin(x, y, gridsize=14, cmap="Fire")', make_hexbin),
            ("tricontourf", "ax.tricontourf()", 'ax.tricontourf(x, y, z, levels=9, cmap="Viridis")', make_tricontourf),
        ],
    },
    {
        "id": "vector",
        "title": "Vectors & Networks",
        "description": "Flow fields, curved streamlines, relational chords, Sankey flows, treemaps, and trees.",
        "items": [
            ("curved_quiver", "ax.curved_quiver()", "ax.curved_quiver(X, Y, U, V)", make_curved_quiver),
            ("streamplot", "ax.streamplot()", "ax.streamplot(X, Y, U, V)", make_streamplot),
            ("quiver", "ax.quiver()", "ax.quiver(X, Y, U, V)", make_quiver),
            ("chord_diagram", "ax.chord_diagram()", "ax.chord_diagram(matrix)", make_chord_diagram),
            ("sankey", "ax.sankey()", "ax.sankey(flows)", make_sankey),
            ("treemap", "ax.treemap()", "ax.treemap(values)", make_treemap),
            ("phylogeny", "ax.phylogeny()", "ax.phylogeny(newick_tree)", make_phylogeny),
        ],
    },
    {
        "id": "dynamical",
        "title": "Dynamical systems",
        "description": "Strogatz-style bifurcation branches, fixed-point stability markers, and arc-length arrowed phase trajectories rendered natively in Rust.",
        "items": [
            ("bifurcation", "ax.bifurcation()", "ax.bifurcation(mu, x_star, stable)", make_bifurcation),
            ("fixed_points", "ax.fixed_points()", "ax.fixed_points(x, y, stability)", make_fixed_points),
            ("trajectory", "ax.trajectory()", "ax.trajectory(x, y, arrows=4)", make_trajectory),
        ],
    },
    {
        "id": "maps",
        "title": "Maps & Projections",
        "description": "Pure-Rust map projections, bundled Natural Earth coastlines, polar, and Taylor diagrams.",
        "items": [
            ("proj_robin", 'proj="robin"', 'fig, ax = uplt.subplots(proj="robin")', make_proj_robin),
            ("proj_ortho", 'proj="ortho"', 'fig, ax = uplt.subplots(proj="ortho")', make_proj_ortho),
            ("polar", 'proj="polar"', 'fig, ax = uplt.subplots(proj="polar")', make_polar),
            ("taylor", 'proj="taylor"', 'fig, ax = uplt.subplots(proj="taylor")', make_taylor),
        ],
    },
]


_API_SLUG_OVERRIDES: dict[str, str] = {
    "violin": "ax-violinplot",
    "box": "ax-boxplot",
    "chord_diagram": "ax-chord",
    "proj_robin": "proj-robin",
    "proj_ortho": "proj-ortho",
    "polar": "proj-polar",
    "taylor": "proj-taylor",
}


def validate_svg(name: str, svg: str) -> None:
    ET.fromstring(svg)
    if "<image" in svg and name not in {"heatmap", "imshow"}:
        raise ValueError(f"{name}.svg contains an <image> tag")
    for m in re.finditer(r"<[^>]+>", svg):
        if m.group(0).count("stroke-opacity=") > 1:
            raise ValueError(f"{name}.svg has duplicate stroke-opacity")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate dark-stage Plotato SVG icons.")
    parser.add_argument(
        "--only",
        nargs="+",
        help="Regenerate only the named plot SVGs (do not overwrite plot_types.json).",
    )
    parser.add_argument(
        "--svg-only",
        action="store_true",
        help="Write SVG files only without overwriting plot_types.json.",
    )
    args = parser.parse_args()
    only_set = set(args.only) if args.only else None

    OUT_SVG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    catalog_groups = []
    total = 0
    failures = []

    for group in GROUPS:
        out_items = []
        for name, display, snippet, fn in group["items"]:
            if only_set is not None and name not in only_set:
                continue
            try:
                fig = fn()
                svg = clean_dark_stage_svg(fig.to_svg())
                validate_svg(name, svg)
                out_path = OUT_SVG_DIR / f"{name}.svg"
                out_path.write_text(svg, encoding="utf-8")
                total += 1
                out_items.append(
                    {
                        "name": name,
                        "display": display,
                        "api_slug": _API_SLUG_OVERRIDES.get(name, f"ax-{name}"),
                        "snippet": snippet,
                        "icon": f"/generated/plot_types/{name}.svg",
                    }
                )
                print(f"  [ok] {name}.svg ({len(svg):,} bytes)")
            except Exception as exc:
                failures.append((name, repr(exc)))
                print(f"  [FAIL] {name}: {exc!r}", file=sys.stderr)

        catalog_groups.append(
            {
                "id": group["id"],
                "title": group["title"],
                "description": group["description"],
                "items": out_items,
            }
        )

    if only_set is None and not args.svg_only:
        payload = {"total": total, "groups": catalog_groups}
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nGenerated {total} Plotato SVG icons -> {OUT_SVG_DIR}")
    if failures:
        print(f"Failures ({len(failures)}):", failures, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
