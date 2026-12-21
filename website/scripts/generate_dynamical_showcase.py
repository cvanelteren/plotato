#!/usr/bin/env python3
"""Generate publication-grade dynamical systems SVGs and an interactive HTML embed.

Outputs:
  - website/public/generated/dynamical_pitchfork.svg
      1x2 figure: Supercritical pitchfork (dx/dt = r x - x^3) and
      Subcritical pitchfork with stabilizing quintic (dx/dt = r x + x^3 - x^5).
  - website/public/generated/dynamical_fold_phase.svg
      1x2 figure: Saddle-node (fold) bifurcation (dx/dt = r - x^2) and
      2D damped double-well phase portrait (x'' + 0.35 x' - x + x^3 = 0).
  - website/src/data/embeds/pitchfork_embed.html
      Compact dark-theme offline interactive HTML embed of the supercritical pitchfork.
"""

from __future__ import annotations

import re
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

SVG_OUT_DIR = REPO_ROOT / "website" / "public" / "generated"
EMBED_OUT_DIR = REPO_ROOT / "website" / "src" / "data" / "embeds"

# Light publication palette
SURFACE = "#fbfaf7"
INK = "#1f2428"
TEAL = "#2b8c7e"
COPPER = "#d95f2b"
FLOW = "#6d7680"

# Dark interactive embed palette (matches website/scripts/generate_embeds.py)
DARK_TEAL = "#5ec2b0"
DARK_COPPER = "#e87d4b"
DARK_FLOW = "#9aa4b0"
DARK_INK = "#e6ebf0"


def _add_vertical_flow(
    ax: pt.Axes,
    r_val: float,
    y_start: float,
    y_end: float,
    *,
    color: str = FLOW,
    alpha: float = 0.72,
    lw: float = 1.05,
    ls: str = "-",
    arrow_size: float = 5.6,
    zorder: int = 3,
) -> None:
    """Draw a 1D vertical phase-flow segment with a single midpoint arrowhead."""
    ax.trajectory(
        [r_val, r_val],
        [y_start, y_end],
        color=color,
        lw=lw,
        ls=ls,
        alpha=alpha,
        n_arrows=1,
        arrow_size=arrow_size,
        zorder=zorder,
    )


def _integrate_double_well(
    x0: float,
    y0: float,
    *,
    gamma: float = 0.35,
    dt: float = 0.02,
    max_steps: int = 1100,
    stop_radius: float = 0.055,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the damped double-well oscillator (x' = y, y' = x - x^3 - gamma*y) via RK4."""
    xs = [float(x0)]
    ys = [float(y0)]
    x = float(x0)
    y = float(y0)

    def rhs(px: float, py: float) -> tuple[float, float]:
        return py, px - px**3 - gamma * py

    for _ in range(max_steps):
        k1x, k1y = rhs(x, y)
        k2x, k2y = rhs(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y)
        k3x, k3y = rhs(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y)
        k4x, k4y = rhs(x + dt * k3x, y + dt * k3y)
        x += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y += (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        xs.append(x)
        ys.append(y)
        if min(np.hypot(x + 1.0, y), np.hypot(x - 1.0, y)) < stop_radius:
            break

    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def build_pitchfork_svg() -> str:
    """Build 1x2 supercritical & subcritical pitchfork bifurcation diagram SVG."""
    fig, axs = pt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12.2, 4.7),
        share=False,
        wspace=0.28,
    )
    fig.format(
        suptitle="Pitchfork Bifurcations — Supercritical & Subcritical Normal Forms"
    )

    # ------------------------------------------------------------------
    # Panel (a): Supercritical Pitchfork (dx/dt = r x - x^3)
    # ------------------------------------------------------------------
    ax = axs[0]
    ax.format(
        facecolor=SURFACE,
        title="Supercritical pitchfork: dx/dt = r x - x^3",
        xlabel="Control parameter r",
        ylabel="Equilibrium x*",
        xlim=(-1.05, 1.55),
        ylim=(-1.52, 1.52),
        grid=True,
    )

    # Trivial branch x = 0 sampled symmetrically around r = 0 so the midpoint lands at (0, 0).
    r_zero_sup = np.concatenate(
        [np.linspace(-1.0, -1e-6, 120), np.linspace(1e-6, 1.5, 150)]
    )
    ax.bifurcation(
        r_zero_sup,
        np.zeros_like(r_zero_sup),
        r_zero_sup <= 0.0,
        color=TEAL,
        lw=2.2,
        unstable_ls="--",
        mark_bifurcations=True,
        bifurcation_color=COPPER,
        bifurcation_size=58.0,
        stable_label="Stable branch",
        unstable_label="Unstable branch",
        zorder=5,
    )

    # Non-trivial stable branches x = +/-sqrt(r), parameterized by s = sqrt(r) for smoothness near 0.
    s_sup = np.linspace(0.0, np.sqrt(1.5), 200)
    r_pos_sup = s_sup**2
    ax.bifurcation(
        r_pos_sup,
        s_sup,
        np.ones_like(r_pos_sup, dtype=bool),
        color=TEAL,
        lw=2.2,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )
    ax.bifurcation(
        r_pos_sup,
        -s_sup,
        np.ones_like(r_pos_sup, dtype=bool),
        color=TEAL,
        lw=2.2,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )

    # Vertical 1D phase-flow arrows at r = -0.6 (globally attracting to x = 0)
    _add_vertical_flow(ax, -0.6, 0.82, 0.14)
    _add_vertical_flow(ax, -0.6, -0.82, -0.14)

    # Vertical 1D phase-flow arrows at r = 1.0 (repelled from 0, attracted to +/-1)
    _add_vertical_flow(ax, 1.0, 1.44, 1.10)
    _add_vertical_flow(ax, 1.0, 0.12, 0.88)
    _add_vertical_flow(ax, 1.0, -0.12, -0.88)
    _add_vertical_flow(ax, 1.0, -1.44, -1.10)

    ax.text(-0.07, 0.16, "PF (0, 0)", fontsize=8.2, color=COPPER, ha="right")
    ax.legend(loc="ul", frameon=True, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (b): Subcritical Pitchfork with Stabilizing Quintic (dx/dt = r x + x^3 - x^5)
    # ------------------------------------------------------------------
    ax = axs[1]
    ax.format(
        facecolor=SURFACE,
        title="Subcritical pitchfork: dx/dt = r x + x^3 - x^5",
        xlabel="Control parameter r",
        ylabel="Equilibrium x*",
        xlim=(-0.58, 0.58),
        ylim=(-1.48, 1.52),
        grid=True,
    )

    # Bistable / hysteresis band r in [-0.25, 0.0]
    ax.axvspan(-0.25, 0.0, color=COPPER, alpha=0.08)

    # Trivial branch x = 0 over r in [-0.55, 0.55]
    r_zero_sub = np.concatenate(
        [np.linspace(-0.55, -1e-6, 100), np.linspace(1e-6, 0.55, 100)]
    )
    ax.bifurcation(
        r_zero_sub,
        np.zeros_like(r_zero_sub),
        r_zero_sub <= 0.0,
        color=TEAL,
        lw=2.2,
        unstable_ls="--",
        mark_bifurcations=False,
        stable_label="Stable branch",
        unstable_label="Unstable branch",
        zorder=5,
    )

    # Inner unstable branches: x = +/-sqrt((1 - sqrt(1 + 4r)) / 2) on r in [-0.25, 0.0],
    # parameterized smoothly by x in [0, 1/sqrt(2)] via r = x^4 - x^2.
    sn_y = 1.0 / np.sqrt(2.0)
    x_inner = np.linspace(0.0, sn_y, 180)
    r_inner = x_inner**4 - x_inner**2
    ax.bifurcation(
        r_inner,
        x_inner,
        np.zeros_like(r_inner, dtype=bool),
        color=TEAL,
        lw=2.1,
        unstable_ls="--",
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )
    ax.bifurcation(
        r_inner,
        -x_inner,
        np.zeros_like(r_inner, dtype=bool),
        color=TEAL,
        lw=2.1,
        unstable_ls="--",
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )

    # Outer stable branches: x = +/-sqrt((1 + sqrt(1 + 4r)) / 2) on r in [-0.25, 0.55],
    # parameterized smoothly by x in [1/sqrt(2), x_max] via r = x^4 - x^2.
    x_outer_max = float(np.sqrt(0.5 * (1.0 + np.sqrt(1.0 + 4.0 * 0.55))))
    x_outer = np.linspace(sn_y, x_outer_max, 220)
    r_outer = x_outer**4 - x_outer**2
    ax.bifurcation(
        r_outer,
        x_outer,
        np.ones_like(r_outer, dtype=bool),
        color=TEAL,
        lw=2.2,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )
    ax.bifurcation(
        r_outer,
        -x_outer,
        np.ones_like(r_outer, dtype=bool),
        color=TEAL,
        lw=2.2,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )

    # Vertical dashed hysteresis jump hints at r = 0 (jump up) and r = -0.25 (drop down)
    _add_vertical_flow(
        ax, 0.014, 0.09, 0.93, color=COPPER, alpha=0.62, lw=1.0, ls=":", arrow_size=5.4
    )
    _add_vertical_flow(
        ax,
        -0.264,
        0.64,
        0.09,
        color=COPPER,
        alpha=0.62,
        lw=1.0,
        ls=":",
        arrow_size=5.4,
    )

    # Explicit bifurcation markers; place SN callouts to the clear left margin so no curve collides.
    ax.fixed_points(
        [-0.25, -0.25, 0.0],
        [sn_y, -sn_y, 0.0],
        ["bifurcation", "bifurcation", "bifurcation"],
        labels=[None, None, "PF (0, 0)"],
        bifurcation_color=COPPER,
        s=58.0,
        fontsize=8.0,
        zorder=12,
    )
    ax.text(-0.285, sn_y + 0.04, "SN (-1/4)", fontsize=8.0, color=COPPER, ha="right")
    ax.text(-0.285, -sn_y - 0.04, "SN (-1/4)", fontsize=8.0, color=COPPER, ha="right")
    ax.text(
        -0.125,
        -1.32,
        "Hysteresis / bistable zone",
        fontsize=7.6,
        color=COPPER,
        ha="center",
    )
    ax.legend(loc="ul", frameon=True, fontsize=8.0)

    svg = fig.to_svg()
    ET.fromstring(svg)
    return svg


def build_fold_phase_svg() -> str:
    """Build 1x2 saddle-node bifurcation & damped double-well 2D phase portrait SVG."""
    fig, axs = pt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12.2, 4.7),
        share=False,
        wspace=0.28,
    )
    fig.format(
        suptitle="Saddle-Node (Fold) Bifurcation & Damped Double-Well Phase Portrait"
    )

    # ------------------------------------------------------------------
    # Panel (a): Saddle-Node (Fold) Bifurcation (dx/dt = r - x^2)
    # ------------------------------------------------------------------
    ax = axs[0]
    ax.format(
        facecolor=SURFACE,
        title="Saddle-node (fold) bifurcation: dx/dt = r - x^2",
        xlabel="Control parameter r",
        ylabel="Equilibrium x*",
        xlim=(-0.92, 2.22),
        ylim=(-1.62, 1.62),
        grid=True,
    )

    ax.axvspan(-0.92, 0.0, color=COPPER, alpha=0.07)

    # Continuous parabola r = x^2 split automatically at x = 0 into stable (+sqrt(r)) & unstable (-sqrt(r)).
    x_fold = np.concatenate(
        [np.linspace(-1.45, -1e-4, 150), np.linspace(1e-4, 1.45, 150)]
    )
    r_fold = x_fold**2
    ax.bifurcation(
        r_fold,
        x_fold,
        x_fold >= 0.0,
        color=TEAL,
        lw=2.3,
        unstable_ls="--",
        mark_bifurcations=True,
        bifurcation_color=COPPER,
        bifurcation_size=60.0,
        stable_label="Stable (+sqrt(r))",
        unstable_label="Unstable (-sqrt(r))",
        zorder=5,
    )

    # 1D vertical phase-flow arrows: dx/dt = r - x^2
    # At r = -0.5: dx/dt < 0 everywhere (flows downward)
    _add_vertical_flow(ax, -0.5, 0.80, -0.72)

    # At r = 0.6 (equilibria at +/-0.775)
    _add_vertical_flow(ax, 0.6, 1.48, 0.90)
    _add_vertical_flow(ax, 0.6, -0.64, 0.64)
    _add_vertical_flow(ax, 0.6, -0.90, -1.48)

    # At r = 1.4 (equilibria at +/-1.183)
    _add_vertical_flow(ax, 1.4, 1.54, 1.27)
    _add_vertical_flow(ax, 1.4, -1.02, 1.02)
    _add_vertical_flow(ax, 1.4, -1.27, -1.54)

    ax.text(-0.46, 1.28, "No equilibria", fontsize=8.0, color=COPPER, ha="center")
    ax.text(-0.07, 0.14, "SN (0, 0)", fontsize=8.2, color=COPPER, ha="right")
    ax.legend(loc="ll", frameon=True, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (b): 2D Phase Portrait — Damped Double-Well Oscillator
    #   x' = y,  y' = x - x^3 - 0.35 y
    # ------------------------------------------------------------------
    ax = axs[1]
    ax.format(
        facecolor=SURFACE,
        title="2D phase portrait: damped double-well (x'' + 0.35x' - x + x^3 = 0)",
        xlabel="Position x",
        ylabel="Velocity dx/dt",
        xlim=(-2.25, 2.25),
        ylim=(-1.95, 1.95),
        grid=True,
    )

    # 10 Z2-symmetric initial conditions spanning both basins and closely flanking the saddle at (0, 0)
    initial_conditions = [
        (-1.45, -0.45),
        (1.45, 0.45),
        (-1.95, 0.05),
        (1.95, -0.05),
        (-1.75, -1.05),
        (1.75, 1.05),
        (-0.85, 0.82),
        (0.85, -0.82),
        (-0.85, 0.92),
        (0.85, -0.92),
    ]

    labeled_left = False
    labeled_right = False
    for x0, y0 in initial_conditions:
        xs, ys = _integrate_double_well(x0, y0, gamma=0.35)
        goes_left = float(xs[-1]) < 0.0
        if goes_left:
            color = TEAL
            lbl = "Left sink basin" if not labeled_left else None
            labeled_left = True
        else:
            color = COPPER
            lbl = "Right sink basin" if not labeled_right else None
            labeled_right = True
        ax.trajectory(
            xs,
            ys,
            n_arrows=2,
            color=color,
            lw=1.35,
            alpha=0.84,
            arrow_size=5.8,
            label=lbl,
            zorder=4,
        )

    ax.fixed_points(
        [-1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        ["stable", "saddle", "stable"],
        labels=None,
        color=INK,
        s=62.0,
        edgewidth=1.7,
        show_legend=True,
        stable_label="Stable sink",
        saddle_label="Saddle",
        legend="ur",
        zorder=12,
    )

    # Surface-backed equilibrium callouts keep labels crisp and non-overlapping above/below trajectories.
    ax.text(
        -1.0,
        -0.34,
        "Sink (-1, 0)",
        fontsize=7.6,
        color=INK,
        ha="center",
        bbox=True,
        bboxcolor=SURFACE,
        bboxalpha=0.88,
        bboxpad=1.8,
    )
    ax.text(
        0.0,
        0.30,
        "Saddle (0, 0)",
        fontsize=7.6,
        color=INK,
        ha="center",
        bbox=True,
        bboxcolor=SURFACE,
        bboxalpha=0.88,
        bboxpad=1.8,
    )
    ax.text(
        1.0,
        -0.34,
        "Sink (+1, 0)",
        fontsize=7.6,
        color=INK,
        ha="center",
        bbox=True,
        bboxcolor=SURFACE,
        bboxalpha=0.88,
        bboxpad=1.8,
    )

    svg = fig.to_svg()
    ET.fromstring(svg)
    return svg


def build_pitchfork_embed_html() -> str:
    """Build compact dark-theme offline interactive HTML embed of the supercritical pitchfork."""
    fig, ax = pt.subplots(figsize=(6.4, 3.8), theme="dark")
    ax.format(
        title="Supercritical pitchfork: dx/dt = r x - x^3",
        xlabel="Control parameter r",
        ylabel="Equilibrium x*",
        xlim=(-1.05, 1.55),
        ylim=(-1.50, 1.50),
        grid=True,
    )

    r_zero = np.concatenate(
        [np.linspace(-1.0, -1e-6, 120), np.linspace(1e-6, 1.5, 150)]
    )
    ax.bifurcation(
        r_zero,
        np.zeros_like(r_zero),
        r_zero <= 0.0,
        color=DARK_TEAL,
        lw=2.2,
        unstable_ls="--",
        mark_bifurcations=False,
        stable_label="Stable branch",
        unstable_label="Unstable branch",
        zorder=5,
    )

    s = np.linspace(0.0, np.sqrt(1.5), 180)
    r_pos = s**2
    ax.bifurcation(
        r_pos,
        s,
        np.ones_like(r_pos, dtype=bool),
        color=DARK_TEAL,
        lw=2.2,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )
    ax.bifurcation(
        r_pos,
        -s,
        np.ones_like(r_pos, dtype=bool),
        color=DARK_TEAL,
        lw=2.2,
        mark_bifurcations=False,
        stable_label=None,
        unstable_label=None,
        zorder=5,
    )

    # Vertical 1D phase-flow arrows illustrating attraction/repulsion in the dark theme
    _add_vertical_flow(ax, -0.6, 0.80, 0.14, color=DARK_FLOW, alpha=0.72)
    _add_vertical_flow(ax, -0.6, -0.80, -0.14, color=DARK_FLOW, alpha=0.72)
    _add_vertical_flow(ax, 1.0, 1.42, 1.10, color=DARK_FLOW, alpha=0.72)
    _add_vertical_flow(ax, 1.0, 0.12, 0.88, color=DARK_FLOW, alpha=0.72)
    _add_vertical_flow(ax, 1.0, -0.12, -0.88, color=DARK_FLOW, alpha=0.72)
    _add_vertical_flow(ax, 1.0, -1.42, -1.10, color=DARK_FLOW, alpha=0.72)

    # Showcase Strogatz markers (stable filled, unstable hollow, bifurcation diamond)
    ax.fixed_points(
        [-0.6, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, -1.0],
        ["stable", "bifurcation", "stable", "unstable", "stable"],
        labels=[None, None, None, None, None],
        color=DARK_INK,
        bifurcation_color=DARK_COPPER,
        s=54.0,
        edgewidth=1.6,
        show_legend=False,
        zorder=12,
    )
    ax.text(-0.07, 0.16, "PF (0, 0)", fontsize=8.0, color=DARK_COPPER, ha="right")
    ax.legend(loc="ul", frameon=True, fontsize=8.0)

    html = fig.to_embed_html()
    _verify_embed_html("pitchfork_embed.html", html)
    return html


def _verify_svg(name: str, svg: str) -> None:
    if not svg or "<svg" not in svg:
        raise ValueError(f"{name} is empty or missing <svg> root")
    ET.fromstring(svg)


def _verify_embed_html(name: str, html: str) -> None:
    if not html or not html.strip():
        raise ValueError(f"{name} is empty")
    ext_re = re.compile(
        r'(?:src|href)\s*=\s*["\']https?://|@import\s+url\(\s*["\']?https?://',
        re.IGNORECASE,
    )
    if ext_re.search(html):
        raise ValueError(f"{name} contains an external URL reference")
    id_re = re.compile(r'\bid="([^"]+)"')
    found_ids = id_re.findall(html)
    if len(found_ids) != len(set(found_ids)):
        dups = sorted({x for x in found_ids if found_ids.count(x) > 1})
        raise ValueError(f"{name} has duplicate internal IDs: {dups[:10]}")


def main() -> int:
    SVG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    EMBED_OUT_DIR.mkdir(parents=True, exist_ok=True)

    svgs = {
        "dynamical_pitchfork.svg": build_pitchfork_svg(),
        "dynamical_fold_phase.svg": build_fold_phase_svg(),
    }
    for fname, svg in svgs.items():
        _verify_svg(fname, svg)
        out_path = SVG_OUT_DIR / fname
        out_path.write_text(svg, encoding="utf-8")
        print(f"  [ok] {fname}: {len(svg):,} bytes")

    embed_name = "pitchfork_embed.html"
    embed_html = build_pitchfork_embed_html()
    embed_path = EMBED_OUT_DIR / embed_name
    embed_path.write_text(embed_html, encoding="utf-8")
    print(f"  [ok] {embed_name}: {len(embed_html):,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
