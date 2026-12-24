#!/usr/bin/env python3
"""Generate dark-stage hero carousel & homepage card SVGs for v0.6.0 showcase features.

Outputs:
  - website/public/generated/plot_types/{datashade,compose,cvd_preview,adaptive_embed}.svg
    (transparent dark-stage hero carousel icons, matching generate_icons.py)
  - website/public/images/v060_card_{datashade,compose,cvd_preview,adaptive_embed}.svg
    (rounded #181310 highlight cards, matching v050_card_*.svg)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
try:
    import plotato as pt  # noqa: E402
except ImportError:
    if str(REPO_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python"))
    import plotato as pt  # noqa: E402

WEBSITE_DIR = REPO_ROOT / "website"
OUT_ICON_DIR = WEBSITE_DIR / "public" / "generated" / "plot_types"
OUT_CARD_DIR = WEBSITE_DIR / "public" / "images"

# Exact Plotato dark-stage editorial palette (matching generate_icons.py & v050_card_*.svg)
COPPER = "#e87d4b"
AMBER = "#ebb35a"
TEAL = "#5ec2b0"
BLUE = "#8ab4f8"
ROSE = "#e0829d"
CARD_BG = "#181310"
CARD_STROKE = "#3a3028"
LIGHT_FACE = "#faf4ec"
DARK_FACE = "#12100e"


def clean_dark_stage_svg(svg: str, *, keep_axes_fill: bool = False) -> str:
    """Strip outer figure background rect and soften dark-theme strokes for the dark stage."""
    svg = re.sub(
        r'<rect\s+x="0\.00"\s+y="0\.00"\s+width="[^"]+"\s+height="[^"]+"\s+fill="[^"]+"\s*/>',
        "",
        svg,
        count=1,
    )
    if not keep_axes_fill:
        svg = re.sub(
            r'(<rect\s+x="[0-9.]+"\s+y="[0-9.]+"\s+width="[^"]+"\s+height="[^"]+"\s+)fill="(?:#181b20|#121418|#ffffff)"',
            r'\1fill="none"',
            svg,
        )

    def _soften_tag(m: re.Match[str]) -> str:
        tag = m.group(0)
        has_so = "stroke-opacity=" in tag
        repl = 'stroke="#7a6860"' if has_so else 'stroke="#7a6860" stroke-opacity="0.52"'
        tag = tag.replace('stroke="#d0d5dd"', repl)
        tag = tag.replace('stroke="#000000"', repl)
        return tag

    return re.sub(r"<[^>]+>", _soften_tag, svg)


def wrap_highlight_card(svg: str) -> str:
    """Add the exact rounded #181310 / #3a3028 card backdrop matching v050_card_*.svg."""
    card_rect = (
        '<rect x="1.0" y="1.0" width="170.80" height="127.60" '
        f'rx="12" fill="{CARD_BG}" stroke="{CARD_STROKE}" stroke-width="1.3"/>\n'
    )
    return re.sub(r"(<svg[^>]*>\s*)", r"\1" + card_rect, svg, count=1)


def _format_clean_ax(ax, *, facecolor: str = "none", edgecolor: str | None = None, spines: bool = True) -> None:
    kw = {"facecolor": facecolor, "xticks": [], "yticks": [], "grid": False}
    if not spines:
        kw["spines"] = False
    if edgecolor is not None:
        kw["edgecolor"] = edgecolor
    ax.format(**kw)


def _clifford_points(n: int = 450_000) -> tuple[np.ndarray, np.ndarray]:
    a, b, c, d = -1.7, 1.8, -0.9, -0.4
    xs = np.empty(n, dtype=np.float64)
    ys = np.empty(n, dtype=np.float64)
    x, y = 0.1, 0.1
    # Vectorized-chunked burn + generation
    for i in range(n):
        nx = np.sin(a * y) + c * np.cos(a * x)
        ny = np.sin(b * x) + d * np.cos(b * y)
        x, y = nx, ny
        xs[i] = x
        ys[i] = y
    return xs, ys


def make_datashade() -> str:
    """Glowing Clifford attractor density plot in Plotato's copper-amber palette."""
    # Fast vectorized chaotic attractor cloud (~300k points from 300 seeds x 1000 steps)
    rng = np.random.default_rng(42)
    n_seeds, n_steps = 400, 900
    a, b, c, d = -1.7, 1.8, -0.9, -0.4
    x = rng.uniform(-1.0, 1.0, size=n_seeds)
    y = rng.uniform(-1.0, 1.0, size=n_seeds)
    xs = np.empty((n_steps, n_seeds), dtype=np.float64)
    ys = np.empty((n_steps, n_seeds), dtype=np.float64)
    for step in range(n_steps):
        nx = np.sin(a * y) + c * np.cos(a * x)
        ny = np.sin(b * x) + d * np.cos(b * y)
        x, y = nx, ny
        xs[step] = x
        ys[step] = y

    cmap = pt.Colormap(
        [
            (0.094, 0.075, 0.063, 0.0),
            (0.38, 0.16, 0.10, 0.55),
            (0.91, 0.49, 0.29, 0.92),
            (0.92, 0.70, 0.35, 1.0),
            (0.98, 0.95, 0.92, 1.0),
        ],
        name="plotato_stage_copper",
    )
    fig, ax = pt.subplots(figsize=(2.4, 1.8), theme="dark")
    ax.datashade(
        xs[50:].ravel(),
        ys[50:].ravel(),
        cmap=cmap,
        how="eq_hist",
        bins=(260, 195),
    )
    _format_clean_ax(ax, facecolor="none", spines=False)
    ax.format(xlim=(-1.95, 1.95), ylim=(-1.55, 1.55))
    return clean_dark_stage_svg(fig.to_svg())


def make_compose() -> str:
    """Iconic 3-panel patchwork composition (fig_a | fig_b) / fig_c."""
    # Top-left: smooth twin waves
    fig_a, ax_a = pt.subplots(figsize=(1.2, 0.9), theme="dark")
    t = np.linspace(0.0, 2.0 * np.pi, 140)
    ax_a.plot(t, np.sin(t) * np.exp(-0.18 * t), color=COPPER, lw=2.3)
    ax_a.plot(t, 0.78 * np.cos(t * 1.15) * np.exp(-0.14 * t), color=TEAL, lw=2.0, ls="--")
    _format_clean_ax(ax_a, facecolor="none")

    # Top-right: luminous 2D field
    fig_b, ax_b = pt.subplots(figsize=(1.2, 0.9), theme="dark")
    gx = np.linspace(-2.2, 2.2, 26)
    gy = np.linspace(-1.8, 1.8, 22)
    X, Y = np.meshgrid(gx, gy)
    Z = np.exp(-((X - 0.65) ** 2 + (Y - 0.35) ** 2) / 1.1) - 0.85 * np.exp(
        -((X + 0.75) ** 2 + (Y + 0.3) ** 2) / 1.2
    )
    field_cmap = pt.Colormap(
        ["#1a2b34", TEAL, "#26211e", COPPER, AMBER],
        name="plotato_stage_compose_field",
    )
    ax_b.contourf(gx, gy, Z, levels=7, cmap=field_cmap)
    _format_clean_ax(ax_b, facecolor="none")

    # Bottom: rhythmic editorial bars
    fig_c, ax_c = pt.subplots(figsize=(2.4, 0.9), theme="dark")
    bx = np.arange(12)
    by = np.array([0.48, 0.72, 0.92, 0.65, 0.84, 1.0, 0.58, 0.42, 0.76, 0.95, 0.68, 0.54])
    bar_colors = [TEAL if i % 3 == 0 else (COPPER if i % 3 == 1 else AMBER) for i in range(len(bx))]
    ax_c.bar(bx, by, width=0.68, color=bar_colors)
    _format_clean_ax(ax_c, facecolor="none")
    ax_c.format(ylim=(0.0, 1.15))

    comp = (fig_a | fig_b) / fig_c
    comp.format(figsize=(2.4, 1.8), wspace="6pt", hspace="6pt", outerpad="6pt")
    return clean_dark_stage_svg(comp.to_svg())


def make_cvd_preview() -> str:
    """Bold 2x2 Machado 2009 color-vision deficiency simulation grid."""
    base_colors = [COPPER, TEAL, AMBER, ROSE]
    modes = [None, "protanopia", "deuteranopia", "tritanopia"]

    fig, axs = pt.subplots(nrows=2, ncols=2, figsize=(2.4, 1.8), theme="dark", share=False, wspace="6pt", hspace="6pt")
    fig.format(outerpad="6pt")
    x = np.linspace(0.0, 2.0 * np.pi, 140)
    shifts = [0.0, 0.65, 1.3, 1.95]

    for ax, mode in zip(axs, modes):
        for col, sh in zip(base_colors, shifts):
            eff_col = col if mode is None else pt.simulate_cvd(col, mode)
            ax.plot(x, np.sin(x + sh), color=eff_col, lw=2.3)
        _format_clean_ax(ax, facecolor="none")
        ax.format(ylim=(-1.25, 1.25))

    return clean_dark_stage_svg(fig.to_svg())


def make_adaptive_embed() -> str:
    """Bold split light-vs-dark adaptive embed icon (same curves, opposite host surfaces)."""
    fig, axs = pt.subplots(
        nrows=1,
        ncols=2,
        figsize=(2.4, 1.8),
        theme="dark",
        share=False,
        wspace="8pt",
    )
    fig.format(outerpad="7pt")
    x = np.linspace(0.0, 2.0 * np.pi, 150)
    y1 = np.sin(x)
    y2 = 0.72 * np.cos(x * 1.15)

    # Left: warm light host surface
    axs[0].plot(x, y1, color="#25548a", lw=2.5)
    axs[0].plot(x, y2, color=COPPER, lw=2.3, ls="--")
    _format_clean_ax(axs[0], facecolor=LIGHT_FACE, edgecolor="#b8a89d")
    axs[0].format(ylim=(-1.3, 1.3))

    # Right: deep dark host surface with identical curves
    axs[1].plot(x, y1, color=TEAL, lw=2.5)
    axs[1].plot(x, y2, color=COPPER, lw=2.3, ls="--")
    _format_clean_ax(axs[1], facecolor="#121418", edgecolor="#5a4f48")
    axs[1].format(ylim=(-1.3, 1.3))

    return clean_dark_stage_svg(fig.to_svg(), keep_axes_fill=True)


def main() -> None:
    OUT_ICON_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CARD_DIR.mkdir(parents=True, exist_ok=True)

    generators = {
        "datashade": make_datashade,
        "compose": make_compose,
        "cvd_preview": make_cvd_preview,
        "adaptive_embed": make_adaptive_embed,
    }
    for name, fn in generators.items():
        icon_svg = fn()
        icon_path = OUT_ICON_DIR / f"{name}.svg"
        icon_path.write_text(icon_svg, encoding="utf-8")

        card_svg = wrap_highlight_card(icon_svg)
        card_path = OUT_CARD_DIR / f"v060_card_{name}.svg"
        card_path.write_text(card_svg, encoding="utf-8")
        print(f"wrote {icon_path.relative_to(REPO_ROOT)} ({len(icon_svg)} B) and {card_path.relative_to(REPO_ROOT)} ({len(card_svg)} B)")


if __name__ == "__main__":
    main()
