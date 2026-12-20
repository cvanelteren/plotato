#!/usr/bin/env python3
"""Generate additional dark-stage Plotato SVG previews for /api/[slug] pages.

Outputs crisp, pure-vector SVGs (no <image> tags, valid XML, no duplicate
stroke-opacity attributes) into website/public/generated/plot_types/.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import plotato as pt  # noqa: E402

OUT_SVG_DIR = REPO_ROOT / "website" / "public" / "generated" / "plot_types"

COPPER = "#e87d4b"
COPPER_HI = "#f4a278"
AMBER = "#ebb35a"
TEAL = "#5ec2b0"
BLUE = "#8ab4f8"
ROSE = "#e0829d"
INK = "#f6f2ef"
PALETTE = [COPPER, TEAL, AMBER, BLUE, ROSE]


def clean_dark_stage_svg(svg: str) -> str:
    """Make outer figure & axes backgrounds transparent and soften frame strokes."""
    svg = re.sub(
        r'<rect\s+x="0\.00"\s+y="0\.00"\s+width="[^"]+"\s+height="[^"]+"\s+fill="(?:#121418|#ffffff|#100d0e)"\s*/>',
        "",
        svg,
        count=1,
    )
    svg = re.sub(
        r'(<rect\s+x="[0-9.]+"\s+y="[0-9.]+"\s+width="[^"]+"\s+height="[^"]+"\s+)fill="(?:#181b20|#ffffff)"',
        r'\1fill="none"',
        svg,
    )

    def _soften_tag(m: re.Match[str]) -> str:
        tag = m.group(0)
        has_so = "stroke-opacity=" in tag
        repl = 'stroke="#7a6860"' if has_so else 'stroke="#7a6860" stroke-opacity="0.52"'
        tag = tag.replace('stroke="#d0d5dd"', repl)
        tag = tag.replace('stroke="#000000"', repl)
        tag = tag.replace('fill="#d0d5dd"', 'fill="#cfc0b8"')
        tag = tag.replace('fill="#000000"', 'fill="#cfc0b8"')
        return tag

    return re.sub(r"<[^>]+>", _soften_tag, svg)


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


def make_barh():
    fig, ax = new_fig()
    y = np.arange(5, dtype=float)
    w1 = np.array([2.2, 3.6, 2.9, 4.7, 3.4])
    w2 = np.array([1.1, 1.4, 1.8, 1.2, 1.6])
    ax.barh(y, w1, color=COPPER, height=0.62)
    ax.barh(y, w2, left=w1, color=TEAL, height=0.62)
    ax.format(xlim=(0, 6.8), ylim=(-0.6, 4.6), xticks=[], yticks=[], grid=False)
    return fig


def make_histh():
    rng = np.random.default_rng(101)
    fig, ax = new_fig()
    ax.histh(rng.normal(-0.6, 0.8, 280), bins=14, color=COPPER, alpha=0.8)
    ax.histh(rng.normal(1.1, 0.7, 280), bins=14, color=TEAL, alpha=0.72)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_boxh():
    rng = np.random.default_rng(102)
    fig, ax = new_fig()
    data = [rng.normal(mu, 0.6, 60) for mu in (1.5, 2.8, 2.1, 3.5)]
    ax.boxh(data, fillcolor=[COPPER, AMBER, TEAL, BLUE], edgecolor=INK, lw=0.9)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_violinh():
    rng = np.random.default_rng(103)
    fig, ax = new_fig()
    data = [
        rng.normal(1.4, 0.6, 80),
        np.concatenate([rng.normal(2.0, 0.35, 40), rng.normal(3.4, 0.4, 40)]),
        rng.normal(2.6, 0.75, 80),
    ]
    ax.violinh(data, colors=[COPPER, TEAL, AMBER])
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_ridgelineh():
    rng = np.random.default_rng(104)
    fig, ax = new_fig()
    data = [rng.normal(i * 0.8, 0.7, 100) for i in range(4)]
    ax.ridgelineh(data, overlap=0.6, colors=[COPPER, AMBER, TEAL, BLUE])
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_lollipoph():
    fig, ax = new_fig()
    y = np.arange(6, dtype=float)
    x = np.array([1.9, 3.4, 2.7, 4.9, 3.8, 4.3])
    ax.lollipoph(y, x, color=AMBER)
    ax.format(xlim=(0, 5.6), ylim=(-0.6, 5.6), xticks=[], yticks=[], grid=False)
    return fig


def make_stepx():
    fig, ax = new_fig()
    y = np.arange(9, dtype=float)
    x1 = np.array([1.2, 2.5, 2.1, 3.8, 3.2, 4.5, 4.0, 5.1, 4.4])
    x2 = np.array([0.8, 1.4, 1.9, 1.7, 2.6, 2.9, 2.4, 3.3, 3.8])
    ax.stepx(y, x1, color=COPPER, lw=2.1)
    ax.stepx(y, x2, color=TEAL, lw=1.8)
    ax.format(xlim=(0, 5.8), ylim=(0, 8), xticks=[], yticks=[], grid=False)
    return fig


def make_areax():
    fig, ax = new_fig()
    y = np.linspace(0, 8, 65)
    x = np.sin(y * 0.9) * np.exp(-0.07 * y) + 0.25 * np.cos(y * 1.8)
    ax.areax(y, x, negpos=True, poscolor=COPPER, negcolor=TEAL, alpha=0.82)
    ax.format(xlim=(-1.3, 1.3), ylim=(0, 8), xticks=[], yticks=[], grid=False)
    return fig


def make_scatterx():
    rng = np.random.default_rng(105)
    fig, ax = new_fig()
    y = rng.normal(0, 1, 65)
    x = 0.7 * y + rng.normal(0, 0.55, 65)
    ax.scatterx(y, x, c=x + y, s=26, cmap="Fire", alpha=0.92)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_plotx():
    fig, ax = new_fig()
    y = np.linspace(0, 2 * np.pi, 80)
    ax.plotx(y, np.sin(y) + 0.2 * np.cos(3 * y), color=COPPER, lw=2.2)
    ax.plotx(y, 0.65 * np.cos(y - 0.4), color=TEAL, lw=1.9)
    ax.format(xlim=(-1.35, 1.35), ylim=(0, 2 * np.pi), xticks=[], yticks=[], grid=False)
    return fig


def make_contour():
    fig, ax = new_fig()
    x = np.linspace(-2.4, 2.4, 30)
    y = np.linspace(-2.0, 2.0, 24)
    X, Y = np.meshgrid(x, y)
    Z = np.exp(-((X - 0.75) ** 2 + (Y - 0.35) ** 2)) - 0.85 * np.exp(
        -((X + 0.85) ** 2 + (Y + 0.45) ** 2)
    )
    ax.contour(X, Y, Z, levels=10, cmap="IceFire", lw=1.6)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_pcolor():
    fig, ax = new_fig()
    x = np.linspace(0, 4, 16)
    y = np.linspace(0, 3, 12)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(X * 1.4) * np.cos(Y * 1.6) + 0.3 * X
    ax.pcolor(X, Y, Z, cmap="Fire")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_matshow():
    rng = np.random.default_rng(106)
    fig, ax = new_fig()
    A = rng.normal(0, 1, (8, 8))
    M = np.abs(np.corrcoef(A))
    ax.pcolormesh(M[::-1], cmap="Magma")
    ax.format(aspect=1, xticks=[], yticks=[], grid=False)
    return fig


def make_tripcolor():
    rng = np.random.default_rng(107)
    fig, ax = new_fig()
    x = rng.uniform(-2, 2, 48)
    y = rng.uniform(-1.5, 1.5, 48)
    z = np.sin(x * 1.3) * np.cos(y * 1.4) + 0.25 * x
    ax.tripcolor(x, y, z, cmap="Fire")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_triplot():
    rng = np.random.default_rng(108)
    fig, ax = new_fig()
    x = rng.uniform(-2, 2, 26)
    y = rng.uniform(-1.5, 1.5, 26)
    ax.triplot(x, y, color=TEAL, lw=1.2)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_tricontour():
    rng = np.random.default_rng(109)
    fig, ax = new_fig()
    x = rng.uniform(-2, 2, 60)
    y = rng.uniform(-1.5, 1.5, 60)
    z = np.exp(-(x**2 + y**2)) - 0.6 * np.exp(-((x - 1) ** 2 + (y + 0.7) ** 2))
    ax.tricontour(x, y, z, levels=9, cmap="Viridis", lw=1.5)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_fill_between():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 70)
    y = np.sin(x) + 0.15 * x
    band = 0.35 + 0.15 * np.cos(x)
    ax.fill_between(x, y - band, y + band, color=COPPER, alpha=0.35)
    ax.plot(x, y, color=COPPER_HI, lw=2.1)
    ax.format(xlim=(0, 6), ylim=(-1.5, 2.3), xticks=[], yticks=[], grid=False)
    return fig


def make_fill_betweenx():
    fig, ax = new_fig()
    y = np.linspace(0, 6, 70)
    x = np.sin(y) + 0.15 * y
    band = 0.35 + 0.15 * np.cos(y)
    ax.fill_betweenx(y, x - band, x + band, color=TEAL, alpha=0.35)
    ax.plot(x, y, color=TEAL, lw=2.1)
    ax.format(xlim=(-1.5, 2.3), ylim=(0, 6), xticks=[], yticks=[], grid=False)
    return fig


def make_fill():
    fig, ax = new_fig()
    ax.fill([0.2, 1.4, 2.1, 0.8], [0.4, 0.2, 1.6, 1.8], color=COPPER, alpha=0.75)
    ax.fill([1.3, 2.6, 2.9, 1.8], [0.8, 0.5, 1.9, 2.1], color=TEAL, alpha=0.72)
    ax.format(xlim=(0, 3.2), ylim=(0, 2.4), xticks=[], yticks=[], grid=False)
    return fig


def make_stem():
    fig, ax = new_fig()
    x = np.linspace(0.5, 6.5, 9)
    y = np.sin(x) * 1.4 + 0.4
    ax.stem(x, y, color=AMBER)
    ax.format(xlim=(0, 7), ylim=(-1.3, 2.1), xticks=[], yticks=[], grid=False)
    return fig


def make_stemx():
    fig, ax = new_fig()
    y = np.linspace(0.5, 6.5, 9)
    x = np.sin(y) * 1.4 + 0.4
    ax.stemx(y, x, color=TEAL)
    ax.format(xlim=(-1.3, 2.1), ylim=(0, 7), xticks=[], yticks=[], grid=False)
    return fig


def make_barbs():
    fig, ax = new_fig()
    x = np.linspace(0, 4, 5)
    y = np.linspace(0, 3, 4)
    X, Y = np.meshgrid(x, y)
    U = 12.0 + 6.0 * np.cos(X * 0.7)
    V = 8.0 * np.sin(Y * 0.9)
    ax.barbs(X, Y, U, V, color=BLUE, length=5.5)
    ax.format(xlim=(-0.6, 4.6), ylim=(-0.6, 3.6), xticks=[], yticks=[], grid=False)
    return fig


def make_kde():
    rng = np.random.default_rng(110)
    fig, ax = new_fig()
    s1 = rng.normal(-0.8, 0.7, 250)
    s2 = np.concatenate([rng.normal(0.7, 0.5, 140), rng.normal(2.1, 0.45, 110)])
    ax.kde(s1, color=COPPER, fill=True, alpha=0.45, linewidth=2.0)
    ax.kde(s2, color=TEAL, fill=True, alpha=0.40, linewidth=2.0)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_stairs():
    fig, ax = new_fig()
    vals = np.array([1.4, 2.8, 2.1, 4.2, 3.3, 4.9, 2.9])
    edges = np.arange(len(vals) + 1, dtype=float)
    ax.stairs(vals, edges, color=AMBER, fill=True, alpha=0.35, lw=2.0)
    ax.format(xlim=(0, 7), ylim=(0, 5.5), xticks=[], yticks=[], grid=False)
    return fig


def make_stackplot():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 40)
    y1 = 1.0 + 0.4 * np.sin(x)
    y2 = 0.8 + 0.35 * np.cos(x * 1.2)
    y3 = 0.7 + 0.25 * np.sin(x * 1.6 + 0.8)
    ax.stackplot(x, y1, y2, y3, colors=[COPPER, AMBER, TEAL], alpha=0.82)
    ax.format(xlim=(0, 6), ylim=(0, 3.6), xticks=[], yticks=[], grid=False)
    return fig


def make_spy():
    rng = np.random.default_rng(111)
    fig, ax = new_fig()
    M = np.eye(10)
    for _ in range(18):
        M[rng.integers(0, 10), rng.integers(0, 10)] = 1.0
    ax.spy(M, color=COPPER_HI, markersize=14)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_eventplot():
    rng = np.random.default_rng(112)
    fig, ax = new_fig()
    spikes = [np.sort(rng.uniform(0, 10, 14)) for _ in range(4)]
    ax.eventplot(spikes, colors=[COPPER, TEAL, AMBER, BLUE], linewidths=1.6)
    ax.format(xlim=(0, 10), xticks=[], yticks=[], grid=False)
    return fig


def make_broken_barh():
    fig, ax = new_fig()
    ax.broken_barh([(0.5, 2.2), (3.6, 1.8), (6.1, 2.1)], (0.6, 0.7), facecolors=COPPER)
    ax.broken_barh([(1.4, 2.8), (5.0, 3.0)], (1.6, 0.7), facecolors=TEAL)
    ax.broken_barh([(0.8, 1.6), (3.0, 2.6), (6.5, 1.5)], (2.6, 0.7), facecolors=AMBER)
    ax.format(xlim=(0, 8.8), ylim=(0.2, 3.7), xticks=[], yticks=[], grid=False)
    return fig


def make_hlines():
    fig, ax = new_fig()
    y = np.array([1.0, 2.0, 3.0, 4.0])
    xmin = np.array([0.4, 1.1, 0.8, 1.6])
    xmax = np.array([3.6, 4.2, 3.2, 4.8])
    ax.hlines(y, xmin, xmax, colors=[COPPER, TEAL, AMBER, BLUE], lw=2.4)
    ax.format(xlim=(0, 5.2), ylim=(0.4, 4.6), xticks=[], yticks=[], grid=False)
    return fig


def make_vlines():
    fig, ax = new_fig()
    x = np.array([1.0, 2.0, 3.0, 4.0])
    ymin = np.array([0.4, 1.1, 0.7, 1.4])
    ymax = np.array([3.6, 4.2, 3.1, 4.7])
    ax.vlines(x, ymin, ymax, colors=[COPPER, TEAL, AMBER, BLUE], lw=2.4)
    ax.format(xlim=(0.4, 4.6), ylim=(0, 5.2), xticks=[], yticks=[], grid=False)
    return fig


def make_axhline():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 70)
    ax.plot(x, np.sin(x) + 1.2, color=TEAL, lw=2.0)
    ax.axhline(1.2, color=COPPER, ls="--", lw=1.8)
    ax.format(xlim=(0, 6), ylim=(0, 2.5), xticks=[], yticks=[], grid=False)
    return fig


def make_axvline():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 70)
    ax.plot(x, np.exp(-0.5 * (x - 3.0) ** 2), color=TEAL, lw=2.0)
    ax.axvline(3.0, color=COPPER, ls="--", lw=1.8)
    ax.format(xlim=(0, 6), ylim=(0, 1.2), xticks=[], yticks=[], grid=False)
    return fig


def make_axhspan():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 70)
    ax.axhspan(0.8, 1.6, color=AMBER, alpha=0.28)
    ax.plot(x, np.sin(x) + 1.2, color=COPPER_HI, lw=2.0)
    ax.format(xlim=(0, 6), ylim=(0, 2.5), xticks=[], yticks=[], grid=False)
    return fig


def make_axvspan():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 70)
    ax.axvspan(2.1, 3.9, color=TEAL, alpha=0.28)
    ax.plot(x, np.exp(-0.6 * (x - 3.0) ** 2), color=COPPER_HI, lw=2.0)
    ax.format(xlim=(0, 6), ylim=(0, 1.2), xticks=[], yticks=[], grid=False)
    return fig


def make_plot3d():
    fig, ax = new_fig(proj="3d")
    t = np.linspace(0, 6 * np.pi, 140)
    ax.plot3d(np.cos(t), np.sin(t), t / (6 * np.pi), color=COPPER, lw=2.2)
    return fig


def make_scatter3d():
    rng = np.random.default_rng(113)
    fig, ax = new_fig(proj="3d")
    x = rng.normal(0, 1, 55)
    y = rng.normal(0, 1, 55)
    z = 0.6 * x - 0.5 * y + rng.normal(0, 0.3, 55)
    ax.scatter3d(x, y, z, c=z, s=22, cmap="Fire")
    return fig


def make_plot_surface():
    fig, ax = new_fig(proj="3d")
    x = np.linspace(-2.2, 2.2, 18)
    y = np.linspace(-2.2, 2.2, 18)
    X, Y = np.meshgrid(x, y)
    Z = np.cos(np.hypot(X, Y) * 1.8) * np.exp(-0.18 * (X**2 + Y**2))
    ax.plot_surface(X, Y, Z, cmap="Fire")
    return fig


def make_bar3d():
    fig, ax = new_fig(proj="3d")
    xs = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    ys = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    zs = [0] * 9
    dz = [1.0, 2.1, 1.5, 1.8, 3.0, 2.2, 1.2, 2.4, 1.9]
    ax.bar3d(xs, ys, zs, 0.6, 0.6, dz, color=COPPER)
    return fig


def make_quiver3d():
    fig, ax = new_fig(proj="3d")
    xs = [-1, 0, 1, -1, 0, 1]
    ys = [-1, -1, -1, 1, 1, 1]
    zs = [0, 0.5, 0, 0.5, 1.0, 0.5]
    u = [-y * 0.6 for y in ys]
    v = [x * 0.6 for x in xs]
    w = [0.5] * 6
    ax.quiver3d(xs, ys, zs, u, v, w, color=TEAL)
    return fig


def make_contour3d():
    fig, ax = new_fig(proj="3d")
    x = np.linspace(-2, 2, 18)
    y = np.linspace(-2, 2, 18)
    X, Y = np.meshgrid(x, y)
    Z = np.exp(-(X**2 + Y**2)) - 0.6 * np.exp(-((X - 1) ** 2 + (Y + 0.8) ** 2))
    ax.contour3d(X, Y, Z, levels=10, cmap="IceFire")
    return fig


def make_voxels():
    fig, ax = new_fig(proj="3d")
    v = np.zeros((4, 4, 4), dtype=bool)
    v[0:3, 0:3, 0] = True
    v[0:2, 0:2, 1] = True
    v[1:3, 1:3, 2] = True
    v[2, 2, 3] = True
    ax.voxels(v, facecolors=COPPER)
    return fig


def make_colorbar():
    fig, ax = new_fig()
    x = np.linspace(-2, 2, 22)
    y = np.linspace(-2, 2, 18)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(X) * np.cos(Y)
    m = ax.contourf(X, Y, Z, levels=8, cmap="IceFire")
    ax.colorbar(m, loc="r")
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_legend():
    fig, ax = new_fig()
    x = np.linspace(0, 2 * np.pi, 60)
    ax.plot(x, np.sin(x), color=COPPER, lw=2.0, label="sin")
    ax.plot(x, np.cos(x), color=TEAL, lw=2.0, label="cos")
    ax.legend(loc="ur", frameon=True)
    ax.format(xlim=(0, 2 * np.pi), ylim=(-1.3, 1.7), xticks=[], yticks=[], grid=False)
    return fig


def make_twinx():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 60)
    ax.plot(x, np.sin(x), color=COPPER, lw=2.1)
    ax2 = ax.twinx()
    ax2.plot(x, np.exp(0.35 * x), color=TEAL, lw=2.1, ls="--")
    ax.format(xticks=[], yticks=[], grid=False)
    ax2.format(facecolor="none", xticks=[], yticks=[], grid=False)
    return fig


def make_twiny():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 60)
    ax.plot(x, np.sin(x), color=COPPER, lw=2.1)
    ax2 = ax.twiny()
    ax2.plot(x * 10, np.cos(x), color=AMBER, lw=2.1, ls="--")
    ax.format(xticks=[], yticks=[], grid=False)
    ax2.format(facecolor="none", xticks=[], yticks=[], grid=False)
    return fig


def make_inset_axes():
    fig, ax = new_fig()
    x = np.linspace(0, 10, 80)
    ax.plot(x, np.sin(x) * np.exp(-0.12 * x), color=COPPER, lw=2.0)
    sub = ax.inset_axes([0.52, 0.52, 0.42, 0.40])
    sub.plot(x[:24], np.sin(x[:24]), color=TEAL, lw=1.8)
    ax.format(xticks=[], yticks=[], grid=False)
    sub.format(facecolor="none", xticks=[], yticks=[], grid=False)
    return fig


def make_panel():
    fig, ax = new_fig()
    rng = np.random.default_rng(114)
    x = rng.normal(0, 1, 80)
    y = 0.6 * x + rng.normal(0, 0.6, 80)
    ax.scatter(x, y, color=COPPER, s=20, alpha=0.85)
    p = ax.panel("r", width="0.5in", pad="0.08in")
    p.histh(y, bins=10, color=TEAL, alpha=0.8)
    ax.format(xticks=[], yticks=[], grid=False)
    p.format(facecolor="none", xticks=[], yticks=[], grid=False)
    return fig


def make_acorr():
    fig, ax = new_fig()
    t = np.linspace(0, 6 * np.pi, 64)
    ax.acorr(np.sin(t) + 0.4 * np.cos(2.3 * t), maxlags=12, color=COPPER)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_psd():
    rng = np.random.default_rng(115)
    fig, ax = new_fig()
    t = np.linspace(0, 8, 256)
    sig = np.sin(2 * np.pi * 6 * t) + 0.5 * np.sin(2 * np.pi * 14 * t) + 0.25 * rng.normal(size=256)
    ax.psd(sig, Fs=32.0, color=TEAL, linewidth=1.8)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_specgram():
    fig, ax = new_fig()
    t = np.linspace(0, 4, 320)
    chirp = np.sin(2 * np.pi * (3 + 8 * t) * t)
    ax.specgram(chirp, NFFT=64, Fs=80.0, noverlap=48, cmap="Magma", colorbar=False)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_semilogx():
    fig, ax = new_fig()
    x = np.logspace(0, 3, 60)
    y = 1.0 / np.sqrt(1.0 + (x / 25.0) ** 2)
    ax.semilogx(x, y, color=COPPER, lw=2.2)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_annotate():
    fig, ax = new_fig()
    x = np.linspace(0, 6, 60)
    y = np.exp(-0.7 * (x - 2.5) ** 2)
    ax.plot(x, y, color=TEAL, lw=2.1)
    ax.annotate("peak", xy=(2.5, 1.0), xytext=(3.8, 0.85), color=INK)
    ax.format(xlim=(0, 6), ylim=(0, 1.25), xticks=[], yticks=[], grid=False)
    return fig


def make_quiverkey():
    fig, ax = new_fig()
    x = np.linspace(-2, 2, 7)
    y = np.linspace(-1.5, 1.5, 5)
    X, Y = np.meshgrid(x, y)
    q = ax.quiver(X, Y, -Y, X, color=AMBER)
    ax.quiverkey(q, 0.78, 0.90, 1.5, "1.5 m/s", color=INK)
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_circos():
    fig, ax = new_fig()
    ax.circos([("Chr1", 12), ("Chr2", 18), ("Chr3", 10), ("Chr4", 15)], colors=PALETTE[:4])
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_choropleth():
    fig, ax = new_fig()
    polys = [
        [(0.0, 0.0), (1.1, 0.1), (1.0, 1.2), (0.1, 1.1)],
        [(1.1, 0.1), (2.2, 0.0), (2.1, 1.1), (1.0, 1.2)],
        [(0.1, 1.1), (1.0, 1.2), (1.2, 2.2), (0.0, 2.0)],
        [(1.0, 1.2), (2.1, 1.1), (2.3, 2.1), (1.2, 2.2)],
        [(2.2, 0.0), (3.1, 0.2), (3.0, 1.5), (2.1, 1.1)],
        [(2.1, 1.1), (3.0, 1.5), (3.1, 2.2), (2.3, 2.1)],
    ]
    ax.choropleth(polys, [1.0, 2.4, 3.8, 1.7, 4.5, 2.9], cmap="Fire", colorbar=False, edgecolor="#181b20")
    ax.format(xlim=(-0.2, 3.3), ylim=(-0.2, 2.4), xticks=[], yticks=[], grid=False)
    return fig


def make_table():
    fig, ax = new_fig()
    ax.table(
        [["0.94", "1.12"], ["0.88", "0.97"], ["0.91", "1.05"]],
        colLabels=["r", "std"],
        rowLabels=["M1", "M2", "M3"],
    )
    ax.format(xticks=[], yticks=[], grid=False)
    return fig


def make_add_patch():
    fig, ax = new_fig()
    ax.add_rect(0.25, 0.35, 1.1, 0.9, facecolor=COPPER, edgecolor=INK, alpha=0.8)
    ax.add_circle((2.1, 1.2), 0.55, facecolor=TEAL, edgecolor=INK, alpha=0.8)
    ax.add_polygon([(1.0, 1.3), (1.7, 2.1), (0.6, 2.0)], facecolor=AMBER, edgecolor=INK, alpha=0.8)
    ax.format(xlim=(0, 3.0), ylim=(0, 2.4), xticks=[], yticks=[], grid=False)
    return fig


EXTRA_MAKERS = {
    "barh": make_barh,
    "histh": make_histh,
    "boxh": make_boxh,
    "violinh": make_violinh,
    "ridgelineh": make_ridgelineh,
    "lollipoph": make_lollipoph,
    "stepx": make_stepx,
    "areax": make_areax,
    "scatterx": make_scatterx,
    "plotx": make_plotx,
    "contour": make_contour,
    "pcolor": make_pcolor,
    "matshow": make_matshow,
    "tripcolor": make_tripcolor,
    "triplot": make_triplot,
    "tricontour": make_tricontour,
    "fill_between": make_fill_between,
    "fill_betweenx": make_fill_betweenx,
    "fill": make_fill,
    "stem": make_stem,
    "stemx": make_stemx,
    "barbs": make_barbs,
    "kde": make_kde,
    "stairs": make_stairs,
    "stackplot": make_stackplot,
    "spy": make_spy,
    "eventplot": make_eventplot,
    "broken_barh": make_broken_barh,
    "hlines": make_hlines,
    "vlines": make_vlines,
    "axhline": make_axhline,
    "axvline": make_axvline,
    "axhspan": make_axhspan,
    "axvspan": make_axvspan,
    "plot3d": make_plot3d,
    "scatter3d": make_scatter3d,
    "plot_surface": make_plot_surface,
    "bar3d": make_bar3d,
    "quiver3d": make_quiver3d,
    "contour3d": make_contour3d,
    "voxels": make_voxels,
    "colorbar": make_colorbar,
    "legend": make_legend,
    "twinx": make_twinx,
    "twiny": make_twiny,
    "inset_axes": make_inset_axes,
    "panel": make_panel,
    "acorr": make_acorr,
    "psd": make_psd,
    "specgram": make_specgram,
    "semilogx": make_semilogx,
    "annotate": make_annotate,
    "quiverkey": make_quiverkey,
    "circos": make_circos,
    "choropleth": make_choropleth,
    "table": make_table,
    "add_patch": make_add_patch,
}


def validate_svg(name: str, svg: str) -> None:
    ET.fromstring(svg)
    if "<image" in svg:
        raise ValueError(f"{name}.svg contains <image> base64 tag")
    for m in re.finditer(r"<[^>]+>", svg):
        if m.group(0).count("stroke-opacity=") > 1:
            raise ValueError(f"{name}.svg has duplicate stroke-opacity")


def main() -> int:
    OUT_SVG_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name, fn in EXTRA_MAKERS.items():
        fig = fn()
        svg = clean_dark_stage_svg(fig.to_svg())
        validate_svg(name, svg)
        (OUT_SVG_DIR / f"{name}.svg").write_text(svg, encoding="utf-8")
        ok += 1
        print(f"  [ok] {name}.svg ({len(svg):,} bytes)")
    print(f"Generated and validated {ok} extra Plotato SVGs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
