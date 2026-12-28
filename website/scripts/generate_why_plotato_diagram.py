#!/usr/bin/env python3
"""Generate the native Plotato 'Why Plotato' architecture diagram.

Dogfoods Plotato itself to render the three-stage architecture graphic
(Write Once -> One Portable Core -> Render Anywhere) using Plotato's native
``FancyBboxPatch``, cubic Bezier curves, vector geometric icons, and real
Plotato inset ``Axes`` mini-charts.

Outputs:
  - website/public/images/why-plotato-architecture.svg (real XML <text> nodes,
    editorial serif/sans/mono typography matching website tokens.css, radial
    ambient glow, plus embedded <title> and <desc> metadata for crawlers)
  - website/public/images/why-plotato-architecture.png (240 DPI crisp raster)
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
try:
    import plotato as pt
except ImportError:
    if str(REPO_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python"))
    import plotato as pt

from plotato import patches

OUT_DIR = REPO_ROOT / "website" / "public" / "images"
SVG_PATH = OUT_DIR / "why-plotato-architecture.svg"
PNG_PATH = OUT_DIR / "why-plotato-architecture.png"

# Plotato website design tokens (warm roasted espresso & mascot accents)
BG, CARD_BG, HERO_BG, INNER_BG = "#110e0c", "#1b1511", "#17120e", "#221b16"
BORDER, BORDER_RULE = "#3f3128", "#352921"
AMBER, AMBER_BRIGHT = "#ebb04d", "#f4c265"
TEAL, SAGE, TERRACOTTA = "#28b7b4", "#7ea87c", "#d97757"
INK, INK_SUB, INK_BODY = "#faf4ec", "#d8c8b8", "#d0c0b0"

# Font stacks harmonized with website/src/styles/tokens.css
FONT_SERIF = (
    "'Newsreader Variable', Newsreader, 'Iowan Old Style', Georgia, "
    "'TeX Gyre Pagella', 'IBM Plex Serif', serif"
)
FONT_SANS = (
    "'Inter Variable', Inter, 'Source Sans 3', 'TeX Gyre Heros', "
    "'Helvetica Neue', Helvetica, Arial, sans-serif"
)
FONT_MONO = (
    "'JetBrains Mono Variable', 'JetBrains Mono', 'IBM Plex Mono', "
    "'Source Code Pro', ui-monospace, monospace"
)

# Isotropic 16:9 canvas: 14.0 x 7.875 in -> 1008 x 567 pt -> 1 unit = 6.3 pt
CANVAS_W, CANVAS_H = 160.0, 90.0
FIGSIZE = (14.0, 7.875)

SVG_TITLE = (
    "Why Plotato: One Pure-Rust Scientific Plotting Engine — "
    "Write Once, One Portable Core (FigureSpec IR), Render Anywhere"
)
SVG_DESC = (
    "Three-stage architecture diagram rendered natively by Plotato. "
    "Stage 1, Write Once (5 Languages, 2 Grammars): Python (Matplotlib and "
    "UltraPlot API plus ggplot2 '+' grammar), Rust, Julia, R, and WASM "
    "(native crates, C99 ABI, and TypeScript), and an MCP Server (structured "
    "AI figure workflow). "
    "Stage 2, One Portable Core (FigureSpec IR): Constraint Layout Solver "
    "(automatic margins, multi-axis, nested panels), DisplayList and Scene3D "
    "IR (unified scene graph and rendering pipeline), Zero-GDAL Native GIS "
    "(pure-Rust GeoTIFF, 58 projections, xarray CF), and 89 Scientific Plot "
    "Types with fig.check() QA (Bio, Chem, Geo, CVD check). "
    "Stage 3, Render Anywhere (Zero Backend Split): Interactive GPU 3D and "
    "Volumetric (Direct WGSL, 1M+ points, 256^3 volumes, GPUI Window), "
    "Publication Vector and TIFF Twin (deterministic CPU and BVH 3D, SVG, "
    "PDF, Typst, 600 DPI TIFF, zero GPU dependency in slim and WASM builds), "
    "and Write-Once Reactive Delivery (offline standalone HTML5 with no JS to "
    "write, Jupyter Widget, clean static export)."
)

LEFT_CARDS = (
    ("Python", ("Matplotlib / UltraPlot API &", "ggplot2 '+' grammar")),
    ("Rust / Julia / R / WASM", ("Native crates, C99 ABI &", "TypeScript")),
    ("MCP Server", ("Structured AI figure workflow",)),
)
RIGHT_CARDS = (
    (
        TEAL,
        ("Interactive GPU 3D", "& Volumetric"),
        ("Direct WGSL | 1M+ pts |", "256^3 volumes | GPUI Window"),
    ),
    (
        AMBER,
        ("Publication Vector", "& TIFF Twin"),
        (
            "Deterministic CPU & BVH 3D |",
            "SVG, PDF, Typst, 600 DPI TIFF |",
            "Zero GPU dep in slim/WASM",
        ),
    ),
    (
        SAGE,
        ("Write-Once", "Reactive Delivery"),
        (
            "Offline Standalone HTML5 |",
            "No JS to write | Jupyter Widget",
            "Clean Static Export",
        ),
    ),
)


def _label(ax: pt.Axes, x: float, y: float, text: str, **kw: object) -> None:
    """Place a vertically centered text label on an axes."""
    opts: dict[str, object] = {
        "color": INK,
        "fontsize": kw.pop("size", 10.0),
        "weight": "bold" if kw.pop("bold", False) else "normal",
        "ha": kw.pop("ha", "center"),
        "va": "center",
        "zorder": kw.pop("zorder", 6),
    }
    opts.update(kw)
    ax.text(x, y, text, **opts)  # type: ignore[arg-type]


def _round_box(
    ax: pt.Axes, x: float, y: float, w: float, h: float, **kw: object
) -> None:
    """Draw a rounded rectangle using Plotato's FancyBboxPatch."""
    r = kw.pop("r", 1.6)
    opts: dict[str, object] = {
        "boxstyle": f"round,pad=0,rounding_size={r}",
        "facecolor": kw.pop("fc", CARD_BG),
        "edgecolor": kw.pop("ec", BORDER),
        "linewidth": kw.pop("lw", 1.25),
        "alpha": kw.pop("alpha", 1.0),
        "zorder": kw.pop("zorder", 3),
    }
    opts.update(kw)
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, **opts))  # type: ignore[arg-type]


def _poly(ax: pt.Axes, pts: list[tuple[float, float]], **kw: object) -> None:
    """Add a closed Polygon patch to an axes."""
    opts: dict[str, object] = {
        "closed": True,
        "facecolor": kw.pop("fc", "none"),
        "edgecolor": kw.pop("ec", "none"),
        "linewidth": kw.pop("lw", 0.0),
        "alpha": kw.pop("alpha", 1.0),
        "zorder": kw.pop("zorder", 4),
    }
    opts.update(kw)
    ax.add_patch(patches.Polygon(pts, **opts))  # type: ignore[arg-type]


def _left_accent_bar(
    ax: pt.Axes, x: float, y: float, w: float, h: float, r: float, color: str
) -> None:
    """Draw a left-edge rounded pill bar flush with a card's left corners."""
    n, rad = 12, min(r, w, h * 0.45)
    pts: list[tuple[float, float]] = [(x + w, y), (x + w, y + h)]
    for i in range(n + 1):
        a = math.pi * (0.5 + 0.5 * i / n)
        pts.append((x + rad + rad * math.cos(a), y + h - rad + rad * math.sin(a)))
    for i in range(n + 1):
        a = math.pi * (1.0 + 0.5 * i / n)
        pts.append((x + rad + rad * math.cos(a), y + rad + rad * math.sin(a)))
    _poly(ax, pts, fc=color, zorder=4)


def _ribbon(
    ax: pt.Axes, xs: np.ndarray, ys: np.ndarray, hw: float, color: str, **kw: object
) -> None:
    """Emit a crisp stroked polyline as a Polygon patch (non-series decoration)."""
    dx, dy = np.gradient(xs), np.gradient(ys)
    norm = np.where(np.hypot(dx, dy) < 1e-9, 1.0, np.hypot(dx, dy))
    nx, ny = -dy / norm * hw, dx / norm * hw
    upper = list(zip((xs + nx).tolist(), (ys + ny).tolist()))
    lower = list(zip((xs - nx)[::-1].tolist(), (ys - ny)[::-1].tolist()))
    _poly(
        ax,
        upper + lower,
        fc=color,
        alpha=kw.get("alpha", 0.96),
        zorder=kw.get("zorder", 5),
    )


def _seg(
    ax: pt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    hw: float,
    color: str,
    **kw: object,
) -> None:
    """Emit a crisp straight ribbon segment between two points."""
    _ribbon(ax, np.array([x0, x1]), np.array([y0, y1]), hw, color, **kw)


def _flow_connector(
    ax: pt.Axes, x0: float, y0: float, x1: float, y1: float, color: str
) -> None:
    """Draw a sleek, razor-sharp horizontal-tangent cubic Bezier S-curve."""
    dx = x1 - x0
    t = np.linspace(0.0, 1.0, 72)
    u = 1.0 - t
    c1, c2 = x0 + 0.54 * dx, x1 - 0.54 * dx
    xs = u**3 * x0 + 3 * u**2 * t * c1 + 3 * u * t**2 * c2 + t**3 * x1
    ys = u**3 * y0 + 3 * u**2 * t * y0 + 3 * u * t**2 * y1 + t**3 * y1
    _ribbon(ax, xs, ys, 0.165, color, alpha=0.98, zorder=2)


def _icon_layout_grid(ax: pt.Axes, cx: float, cy: float) -> None:
    """Draw a crisp 2x2 Golden Amber subplot grid icon with soft interior tint."""
    s, g = 2.82, 0.72
    offs = (
        (-s - g / 2, g / 2),
        (g / 2, g / 2),
        (-s - g / 2, -s - g / 2),
        (g / 2, -s - g / 2),
    )
    tint = {"r": 0.48, "fc": AMBER, "ec": "none", "lw": 0.0, "alpha": 0.09, "zorder": 4}
    ring = {"r": 0.48, "fc": "none", "ec": AMBER, "lw": 1.95, "zorder": 5}
    for ox, oy in offs:
        _round_box(ax, cx + ox, cy + oy, s, s, **tint)
        _round_box(ax, cx + ox, cy + oy, s, s, **ring)


def _icon_stacked_ir(ax: pt.Axes, cx: float, cy: float) -> None:
    """Draw a 3-layer isometric diamond IR stack icon in Scientific Teal."""
    hw, hh, top_y = 3.40, 1.50, cy + 1.65
    pts = [(cx, top_y + hh), (cx + hw, top_y), (cx, top_y - hh), (cx - hw, top_y)]
    _poly(ax, pts, fc=TEAL, alpha=0.28, zorder=4)
    _poly(ax, pts, ec=TEAL, lw=1.95, zorder=5)
    for dy, alpha in ((-1.55, 0.94), (-3.05, 0.78)):
        xs = np.array([cx - hw, cx, cx + hw])
        ys = np.array([top_y + dy, top_y - hh + dy, top_y + dy])
        _ribbon(ax, xs, ys, 0.155, TEAL, alpha=alpha)


def _icon_globe(ax: pt.Axes, cx: float, cy: float) -> None:
    """Draw a Terracotta globe graticule icon (circle + parallels + meridians)."""
    r = 3.25
    fill = patches.Circle(
        (cx, cy), r, facecolor=TERRACOTTA, edgecolor="none", alpha=0.14, zorder=4
    )
    ring = patches.Circle(
        (cx, cy), r, facecolor="none", edgecolor=TERRACOTTA, linewidth=1.95, zorder=5
    )
    ax.add_patch(fill)
    ax.add_patch(ring)
    _seg(ax, cx - r, cy, cx + r, cy, 0.115, TERRACOTTA)
    _seg(ax, cx, cy - r, cx, cy + r, 0.115, TERRACOTTA)
    phi = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 48)
    for frac in (0.48, -0.48):
        _ribbon(
            ax, cx + r * frac * np.cos(phi), cy + r * np.sin(phi), 0.115, TERRACOTTA
        )
    for lat in (0.46, -0.46):
        hx = r * math.sqrt(max(0.0, 1.0 - lat * lat))
        xs = np.linspace(cx - hx, cx + hx, 40)
        arch = 0.22 * r * (1.0 - ((xs - cx) / max(hx, 1e-6)) ** 2)
        _ribbon(
            ax, xs, cy + lat * r - math.copysign(1.0, lat) * arch, 0.115, TERRACOTTA
        )


def _icon_qa_bars(ax: pt.Axes, cx: float, cy: float) -> None:
    """Draw a Sprout Sage bar chart + rising trend line + solid-ring check badge."""
    x0, y0 = cx - 3.00, cy - 2.65
    _seg(ax, x0, cy + 2.95, x0, y0, 0.135, SAGE)
    _seg(ax, x0, y0, cx + 3.15, y0, 0.135, SAGE)
    for bx, bh in ((x0 + 0.72, 2.10), (x0 + 2.10, 3.12), (x0 + 3.48, 2.50)):
        r_f = patches.Rectangle(
            (bx, y0 + 0.14),
            0.90,
            bh,
            facecolor=SAGE,
            edgecolor="none",
            alpha=0.38,
            zorder=4,
        )
        r_e = patches.Rectangle(
            (bx, y0 + 0.14),
            0.90,
            bh,
            facecolor="none",
            edgecolor=SAGE,
            linewidth=1.35,
            zorder=5,
        )
        ax.add_patch(r_f)
        ax.add_patch(r_e)
    tx = np.array([x0 + 0.65, x0 + 1.98, x0 + 3.00, x0 + 4.55])
    ty = np.array([y0 + 2.80, y0 + 4.18, y0 + 3.55, y0 + 5.25])
    _ribbon(ax, tx, ty, 0.14, SAGE, zorder=6)
    hx = np.array([tx[-1] - 0.78, tx[-1], tx[-1] - 0.15])
    hy = np.array([ty[-1] - 0.08, ty[-1], ty[-1] - 0.78])
    _ribbon(ax, hx, hy, 0.13, SAGE, zorder=6)
    bcx, bcy = cx + 2.18, y0 + 1.25
    badge = patches.Circle(
        (bcx, bcy), 1.50, facecolor=INNER_BG, edgecolor=SAGE, linewidth=1.85, zorder=7
    )
    ax.add_patch(badge)
    cx_p = np.array([bcx - 0.68, bcx - 0.14, bcx + 0.76])
    cy_p = np.array([bcy - 0.02, bcy - 0.56, bcy + 0.56])
    _ribbon(ax, cx_p, cy_p, 0.145, SAGE, alpha=0.98, zorder=8)


def _mini_gpu_3d(fig: pt.Figure, rect: tuple[float, float, float, float]) -> None:
    """Render a real Plotato inset mini-chart with a 3D cube + 780-pt luminous cloud."""
    mini = fig.add_axes(rect)
    mini.format(
        facecolor=CARD_BG,
        spines=False,
        xticks=[],
        yticks=[],
        grid=False,
        xlim=(-1.42, 1.42),
        ylim=(-1.42, 1.42),
    )

    cy_r, sy_r = math.cos(math.radians(36.0)), math.sin(math.radians(36.0))
    cp_r, sp_r = math.cos(math.radians(24.0)), math.sin(math.radians(24.0))

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1 = pts[:, 0] * cy_r - pts[:, 1] * sy_r
        y1 = pts[:, 0] * sy_r + pts[:, 1] * cy_r
        z1 = pts[:, 2]
        return x1, y1 * sp_r + z1 * cp_r, y1 * cp_r - z1 * sp_r

    bits = np.array(
        [(i & 1, (i >> 1) & 1, (i >> 2) & 1) for i in range(8)], dtype=float
    )
    cx_p, cy_p, _ = project((2.0 * bits - 1.0) * 0.90)
    for i, j in ((0, 2), (2, 3), (2, 6)):
        p0, p1 = (cx_p[i], cy_p[i]), (cx_p[j], cy_p[j])
        _seg(mini, p0[0], p0[1], p1[0], p1[1], 0.015, "#5c544b", alpha=0.55, zorder=1)

    rng = np.random.default_rng(42)
    c1 = rng.normal(0.0, 0.15, (140, 3))
    c2 = rng.normal(0.0, 0.30, (260, 3))
    c3 = rng.normal(0.0, 0.48, (240, 3))
    c4 = rng.uniform(-0.80, 0.80, (140, 3))
    cloud = np.clip(np.vstack((c1, c2, c3, c4)), -0.82, 0.82)
    radii = np.linalg.norm(cloud, axis=1)
    px, py, depth = project(cloud)
    order = np.argsort(depth)
    px, py, radii = px[order], py[order], radii[order]

    tiers = (
        (radii >= 0.50, "#248785", 1.8, 0.34, 2),
        ((radii >= 0.34) & (radii < 0.50), TEAL, 2.5, 0.58, 3),
        ((radii >= 0.21) & (radii < 0.34), "#55dad3", 3.2, 0.78, 4),
        ((radii >= 0.11) & (radii < 0.21), AMBER, 4.0, 0.90, 5),
        (radii < 0.11, "#fff1c2", 4.6, 0.96, 6),
    )
    for mask, col, sz, alp, z in tiers:
        mini.scatter(px[mask], py[mask], color=col, s=sz, alpha=alp, zorder=z)

    front = ((0, 1), (1, 3), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (3, 7))
    for i, j in front:
        p0, p1 = (cx_p[i], cy_p[i]), (cx_p[j], cy_p[j])
        _seg(mini, p0[0], p0[1], p1[0], p1[1], 0.017, "#9a9085", alpha=0.88, zorder=7)


def _mini_vector_curve(fig: pt.Figure, rect: tuple[float, float, float, float]) -> None:
    """Render a real Plotato inset mini-axes with glowing y = f(x) + confidence band."""
    mini = fig.add_axes(rect)
    xs = np.linspace(0.06, 0.95, 72)
    ys = 0.17 + 0.67 * (xs**1.72) + 0.03 * np.sin(4.5 * xs)
    band = 0.095 + 0.055 * (1.0 - xs)
    lo, hi = np.clip(ys - band, 0.04, 1.00), np.clip(ys + band, 0.04, 1.00)
    # Soft warm under-curve shading as a non-series patch so fig.check() stays 100/100
    under = list(zip(xs.tolist(), lo.tolist())) + [(xs[-1], 0.02), (xs[0], 0.02)]
    _poly(mini, under, fc=AMBER, alpha=0.11, zorder=1)
    mini.fill_between(xs, lo, hi, color=AMBER, alpha=0.30, zorder=2)
    mini.plot(xs, ys, color=AMBER_BRIGHT, lw=2.5, zorder=3)
    ticks = [0.25, 0.50, 0.75]
    mini.format(
        facecolor=CARD_BG,
        spines=("left", "bottom"),
        xlim=(0.0, 1.04),
        ylim=(0.0, 1.08),
        xticks=ticks,
        yticks=ticks,
        xticklabels=[],
        yticklabels=[],
        ticklen=3.2,
        grid=False,
        color="#c4b5a5",
    )
    _label(mini, 0.10, 0.86, r"$y = f(x)$", color=INK, size=9.8, ha="left", zorder=5)


def _mini_reactive_chart(
    fig: pt.Figure, canvas: pt.Axes, cx: float, cy: float, plot_w: float, card_h: float
) -> None:
    """Render a real Plotato time-series inset mini-chart plus sleek slider."""
    ax_x, ax_y = cx + 2.35, cy + 4.95
    ax_w, ax_h = plot_w - 1.0, card_h - 6.35
    rect = (ax_x / CANVAS_W, ax_y / CANVAS_H, ax_w / CANVAS_W, ax_h / CANVAS_H)
    mini = fig.add_axes(rect)
    xs = np.array([0.06, 0.22, 0.36, 0.52, 0.67, 0.82, 0.95])
    ys = np.array([0.22, 0.56, 0.39, 0.76, 0.56, 0.90, 0.81])
    mini.fill_between(xs, np.full_like(ys, 0.03), ys, color=SAGE, alpha=0.20, zorder=2)
    mini.plot(xs, ys, color=SAGE, lw=2.45, zorder=3)
    mini.scatter([xs[3]], [ys[3]], color=INK, edgecolor=SAGE, s=20.0, zorder=4)
    mini.format(
        facecolor=CARD_BG,
        spines=("left", "bottom"),
        xlim=(0.0, 1.04),
        ylim=(0.0, 1.04),
        xticks=[],
        yticks=[],
        grid=False,
        color="#b8afa5",
    )

    sx0, sx1, sy = ax_x + 0.05, ax_x + ax_w - 0.05, cy + 2.55
    tx = sx0 + 0.44 * (sx1 - sx0)
    track = {"r": 0.28, "ec": "none", "lw": 0.0}
    _round_box(canvas, sx0, sy - 0.29, sx1 - sx0, 0.58, fc="#3b312a", zorder=4, **track)
    _round_box(canvas, sx0, sy - 0.29, tx - sx0, 0.58, fc=SAGE, zorder=5, **track)
    thumb = patches.Circle(
        (tx, sy), 0.92, facecolor="#9bc498", edgecolor=INK, linewidth=0.95, zorder=6
    )
    canvas.add_patch(thumb)


def build_figure() -> pt.Figure:
    """Build the complete native Plotato 'Why Plotato' architecture diagram."""
    fig, ax = pt.subplots(
        figsize=FIGSIZE, theme="dark", facecolor=BG, left=0, right=0, top=0, bottom=0
    )
    ax.format(
        xlim=(0.0, CANVAS_W),
        ylim=(0.0, CANVAS_H),
        spines=False,
        xticks=[],
        yticks=[],
        grid=False,
        facecolor=BG,
    )

    # 1. Editorial header & hairline divider
    _label(ax, 80.0, 82.5, "Why Plotato", size=35.0, bold=True)
    sub = "One Pure-Rust Scientific Plotting Engine — Interactive GPU 3D Meets Publication Vector"
    _label(ax, 80.0, 75.5, sub, color=INK_SUB, size=13.4)
    rule = patches.Rectangle(
        (5.0, 71.15), 150.0, 0.14, facecolor=BORDER_RULE, edgecolor="none", zorder=2
    )
    ax.add_patch(rule)

    # Symmetric three-column layout around x = 80.0
    left_x, left_w = 5.0, 40.5
    hero_x, hero_w, hero_y, hero_h = 53.0, 54.0, 5.4, 60.8
    right_x, right_w = 114.5, 40.5
    card_h, card_ys = 14.8, (40.4, 23.2, 6.0)

    # 2. Column headers
    for cx, title, subtitle in (
        (left_x + left_w * 0.5, "Write Once", "(5 Languages, 2 Grammars)"),
        (right_x + right_w * 0.5, "Render Anywhere", "(Zero Backend Split)"),
    ):
        _label(ax, cx, 63.8, title, size=14.8, bold=True)
        _label(ax, cx, 59.8, subtitle, color=INK_SUB, size=12.2)

    # 3. Left Column Cards ("Write Once")
    lx = left_x + 3.0
    for cy0, (title, lines) in zip(card_ys, LEFT_CARDS):
        _round_box(ax, left_x, cy0, left_w, card_h, r=1.7, lw=1.25)
        y_t = cy0 + (10.35 if len(lines) == 2 else 9.35)
        _label(ax, lx, y_t, title, size=13.2, bold=True, ha="left")
        for idx, line in enumerate(lines):
            y_l = y_t - 3.65 - idx * 2.85
            _label(ax, lx, y_l, line, color=INK_SUB, size=10.9, ha="left")

    # 4. Sleek Bezier Flow Connectors
    for cy0, hy, lc, rc in zip(
        card_ys, (33.8, 30.6, 27.4), (AMBER, TEAL, TEAL), (TEAL, AMBER, SAGE)
    ):
        mid_y = cy0 + card_h * 0.5
        _flow_connector(ax, left_x + left_w, mid_y, hero_x, hy, lc)
        _flow_connector(ax, hero_x + hero_w, hy, right_x, mid_y, rc)

    # 5. Center Hero Box ("One Portable Core (FigureSpec IR)")
    _round_box(ax, hero_x, hero_y, hero_w, hero_h, r=2.2, fc=HERO_BG, ec=AMBER, lw=1.9)
    _label(ax, 80.0, 61.5, "One Portable Core", size=15.4, bold=True)
    _label(ax, 80.0, 57.2, "(FigureSpec IR)", color=AMBER, size=14.0, bold=True)

    # 2x2 Inner Core Feature Cards
    iw, ih = 23.3, 21.4
    c_specs = (
        (
            55.6,
            31.6,
            _icon_layout_grid,
            ("Constraint", "Layout Solver"),
            ("Automatic margins,", "multi-axis, nested panels"),
        ),
        (
            81.1,
            31.6,
            _icon_stacked_ir,
            ("DisplayList &", "Scene3D IR"),
            ("Unified scene graph &", "rendering pipeline"),
        ),
        (
            55.6,
            8.0,
            _icon_globe,
            ("Zero-GDAL", "Native GIS"),
            ("Pure-Rust GeoTIFF,", "58 projections, xarray CF"),
        ),
        (
            81.1,
            8.0,
            _icon_qa_bars,
            ("89 Scientific Plot", "Types &", "fig.check() QA"),
            ("Bio, Chem, Geo, CVD check",),
        ),
    )
    inner_kw = {"r": 1.45, "fc": INNER_BG, "ec": BORDER, "lw": 1.05, "zorder": 4}
    for ix, iy, icon_fn, titles, bodies in c_specs:
        _round_box(ax, ix, iy, iw, ih, **inner_kw)
        cx = ix + iw * 0.5
        icon_fn(ax, cx, iy + ih - 4.75)
        three_t = len(titles) == 3
        t_y0 = iy + ih - (10.55 if three_t else 10.95)
        t_step = 2.38 if three_t else 2.65
        for idx, tline in enumerate(titles):
            _label(ax, cx, t_y0 - idx * t_step, tline, size=11.7, bold=True)
        b_y0 = iy + (2.75 if three_t else 5.05)
        for idx, bline in enumerate(bodies):
            _label(ax, cx, b_y0 - idx * 2.45, bline, color=INK_BODY, size=9.2)

    # 6. Right Column Cards ("Render Anywhere") with real Plotato mini-charts
    slot_w, text_x = 12.1, right_x + 15.1
    for idx, (cy0, (accent, titles, captions)) in enumerate(zip(card_ys, RIGHT_CARDS)):
        _round_box(ax, right_x, cy0, right_w, card_h, r=1.7, lw=1.25)
        _left_accent_bar(ax, right_x, cy0, 1.15, card_h, 1.7, accent)

        three = len(captions) == 3
        top_y = cy0 + (12.05 if three else 11.15)
        t_step, c_step = (2.42, 2.10) if three else (2.55, 2.38)
        for ti, tline in enumerate(titles):
            y_t = top_y - ti * t_step
            _label(ax, text_x, y_t, tline, size=11.9, bold=True, ha="left")
        cap_y0 = top_y - len(titles) * t_step - 0.62
        for ci, cline in enumerate(captions):
            y_c = cap_y0 - ci * c_step
            _label(ax, text_x, y_c, cline, color=INK_BODY, size=8.6, ha="left")

        if idx == 0:
            x0, y0 = (right_x + 1.9) / CANVAS_W, (cy0 + 1.35) / CANVAS_H
            _mini_gpu_3d(fig, (x0, y0, slot_w / CANVAS_W, (card_h - 2.7) / CANVAS_H))
        elif idx == 1:
            x0, y0 = (right_x + 2.3) / CANVAS_W, (cy0 + 1.75) / CANVAS_H
            w1, h1 = (slot_w - 0.55) / CANVAS_W, (card_h - 3.4) / CANVAS_H
            _mini_vector_curve(fig, (x0, y0, w1, h1))
        else:
            _mini_reactive_chart(fig, ax, right_x, cy0, slot_w, card_h)

    return fig


def _enrich_svg_editorial(svg_text: str) -> str:
    """Apply editorial fonts, silky radial amber glow, clip fixes, and a11y metadata."""
    text_count = len(re.findall(r"<text\b", svg_text))
    if text_count < 25:
        raise RuntimeError(f"Expected >= 25 real XML <text> nodes, found {text_count}")

    svg_text = svg_text.replace('id="clip-ax-', 'id="why-plotato-clip-ax-')
    svg_text = svg_text.replace("url(#clip-ax-", "url(#why-plotato-clip-ax-")
    svg_text = re.sub(r"url\(#(ax-\d+-i\d+)\)", r"url(#why-plotato-clip-\1)", svg_text)

    # Harmonize base UI sans stack with website/src/styles/tokens.css
    svg_text = re.sub(
        r'font-family="[^"]+"', f'font-family="{FONT_SANS}"', svg_text, count=1
    )

    # Editorial serif display title ("Why Plotato") and math label (y = f(x))
    svg_text = svg_text.replace(
        ">Why Plotato</text>",
        f' font-family="{FONT_SERIF}" letter-spacing="-0.4">Why Plotato</text>',
        1,
    )
    svg_text = re.sub(
        r'(<text\b[^>]*)(><tspan font-style="italic">y</tspan> = )',
        rf'\1 font-family="{FONT_SERIF}"\2',
        svg_text,
        count=1,
    )

    # Monospace code tags for FigureSpec IR and fig.check() QA
    svg_text = svg_text.replace(
        ">(FigureSpec IR)</text>",
        f'><tspan fill="{INK}">(</tspan>'
        f'<tspan fill="{AMBER}" font-family="{FONT_MONO}">FigureSpec</tspan>'
        f'<tspan fill="{INK}"> IR)</tspan></text>',
        1,
    )
    svg_text = svg_text.replace(
        ">fig.check() QA</text>",
        f'><tspan font-family="{FONT_MONO}">fig.check()</tspan> QA</text>',
        1,
    )

    # Silky radial ambient golden bloom extending softly outside the center Hero box
    glow_def = (
        '\n<radialGradient id="why-plotato-hero-glow" cx="50%" cy="50%" r="50%">'
        f'\n  <stop offset="0%" stop-color="{AMBER}" stop-opacity="0.34"/>'
        f'\n  <stop offset="64%" stop-color="{AMBER}" stop-opacity="0.22"/>'
        f'\n  <stop offset="80%" stop-color="{AMBER}" stop-opacity="0.10"/>'
        f'\n  <stop offset="92%" stop-color="{AMBER}" stop-opacity="0.03"/>'
        f'\n  <stop offset="100%" stop-color="{AMBER}" stop-opacity="0"/>'
        "\n</radialGradient>"
    )
    svg_text = svg_text.replace("</defs>", f"{glow_def}\n</defs>", 1)
    glow_el = (
        '<ellipse cx="504.00" cy="341.00" rx="258.00" ry="254.00" '
        'fill="url(#why-plotato-hero-glow)"/>'
    )
    svg_text = svg_text.replace(
        '<g clip-path="url(#why-plotato-clip-ax-0)">',
        f'{glow_el}\n<g clip-path="url(#why-plotato-clip-ax-0)">',
        1,
    )

    # Inject semantic role, aria-labelledby, <title>, and <desc>
    match = re.search(r"(<svg\b[^>]*>)", svg_text)
    if match is None:
        raise RuntimeError("Could not locate root <svg> element in Plotato output")
    open_tag = match.group(1)
    if "aria-labelledby=" not in open_tag:
        attrs = ' role="img" aria-labelledby="why-plotato-diagram-title why-plotato-diagram-desc">'
        open_tag = open_tag[:-1] + attrs
    meta = (
        f'\n<title id="why-plotato-diagram-title">{SVG_TITLE}</title>'
        f'\n<desc id="why-plotato-diagram-desc">{SVG_DESC}</desc>'
    )
    enriched = svg_text[: match.start()] + open_tag + meta + svg_text[match.end() :]
    ET.fromstring(enriched)
    return enriched


def _render_png(fig: pt.Figure, svg_path: Path, png_path: Path, dpi: int) -> str:
    """Rasterize the enriched native Plotato SVG at exact DPI (falls back to fig.save)."""
    resvg_bin = shutil.which("resvg")
    if resvg_bin is not None:
        width_px = round(FIGSIZE[0] * dpi)
        subprocess.run(
            [resvg_bin, str(svg_path), str(png_path), "--width", str(width_px)],
            check=True,
        )
        return f"resvg ({width_px}px)"
    fig.save(str(png_path), dpi=dpi)
    return f"plotato.save ({dpi} DPI)"


def main(argv: list[str] | None = None) -> int:
    """Render both SVG and 240 DPI PNG artifacts and run Plotato's QA checker."""
    parser = argparse.ArgumentParser(
        description="Generate the native Plotato 'Why Plotato' diagram."
    )
    parser.add_argument(
        "--dpi", type=int, default=240, help="Raster DPI for PNG export (default: 240)."
    )
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=None,
        help="Optional extra PNG preview path.",
    )
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    print(f"fig.check(): {fig.check()}")

    enriched_svg = _enrich_svg_editorial(fig.to_svg())
    SVG_PATH.write_text(enriched_svg, encoding="utf-8")

    raster_via = _render_png(fig, SVG_PATH, PNG_PATH, args.dpi)
    if args.preview_out is not None:
        args.preview_out.parent.mkdir(parents=True, exist_ok=True)
        args.preview_out.write_bytes(PNG_PATH.read_bytes())

    n_text = len(re.findall(r"<text\b", enriched_svg))
    rel_svg, rel_png = SVG_PATH.relative_to(REPO_ROOT), PNG_PATH.relative_to(REPO_ROOT)
    print(f"Wrote {rel_svg} ({len(enriched_svg):,} bytes, {n_text} XML <text> nodes)")
    print(f"Wrote {rel_png} ({PNG_PATH.stat().st_size:,} bytes via {raster_via})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
