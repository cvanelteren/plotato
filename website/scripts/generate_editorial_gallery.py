#!/usr/bin/env python3
"""Generate editorial showcase SVGs for the Plotato website gallery (/plot-types).

Outputs pure-vector SVGs into website/public/generated/:
  - tufte_minard_1812.svg      (C. J. Minard's 1869 Carte Figurative)
  - tufte_classics_trio.svg    (Range-Frame Scatter + Rug, Slopegraph, Sparklines)
  - half_split_violin.svg      (Native side="low"|"high" and paired split=True violins)
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
try:
    import plotato as pt  # noqa: E402
except ImportError:
    if str(REPO_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python"))
    import plotato as pt  # noqa: E402

OUT_DIR = REPO_ROOT / "website" / "public" / "generated"

PARCHMENT = "#f7f3ea"
INK = "#24211e"
MUTED = "#766d63"
ADVANCE = "#d5b074"
ADVANCE_EDGE = "#8e6f3d"
RETREAT = "#262321"
RIVER = "#6e8fa3"
COPPER = "#e87d4b"
TEAL = "#5ec2b0"
AMBER = "#ebb35a"


def _ribbon_poly(pts: np.ndarray, scale_lat: float = 0.58 / 422000.0, x_aspect: float = 0.38) -> np.ndarray:
    n = len(pts)
    normals = []
    for i in range(n):
        if i == 0:
            dx, dy = (pts[1, 0] - pts[0, 0]) * x_aspect, pts[1, 1] - pts[0, 1]
        elif i == n - 1:
            dx, dy = (pts[i, 0] - pts[i - 1, 0]) * x_aspect, pts[i, 1] - pts[i - 1, 1]
        else:
            dx1, dy1 = (pts[i, 0] - pts[i - 1, 0]) * x_aspect, pts[i, 1] - pts[i - 1, 1]
            l1 = np.hypot(dx1, dy1) or 1.0
            dx2, dy2 = (pts[i + 1, 0] - pts[i, 0]) * x_aspect, pts[i + 1, 1] - pts[i, 1]
            l2 = np.hypot(dx2, dy2) or 1.0
            dx, dy = dx1 / l1 + dx2 / l2, dy1 / l1 + dy2 / l2
        ln = np.hypot(dx, dy) or 1.0
        normals.append(((-dy / ln) * x_aspect, dx / ln))
    upper, lower = [], []
    for i in range(n):
        hw = max(pts[i, 2] * scale_lat * 0.5, 0.012)
        nx, ny = normals[i]
        upper.append([pts[i, 0] + nx * hw, pts[i, 1] + ny * hw])
        lower.append([pts[i, 0] - nx * hw, pts[i, 1] - ny * hw])
    return np.array(upper + lower[::-1], dtype=float)


def build_minard_svg() -> str:
    adv_main = np.array(
        [
            [24.0, 54.9, 422000], [24.5, 55.0, 400000], [25.5, 54.5, 400000],
            [26.0, 54.7, 340000], [27.0, 54.8, 340000], [28.0, 54.9, 340000],
            [28.5, 55.0, 340000], [29.0, 55.1, 340000], [30.0, 55.2, 300000],
            [30.3, 55.3, 280000], [32.0, 54.8, 210000], [33.2, 54.9, 175000],
            [34.4, 55.5, 145000], [35.5, 55.4, 140000], [36.0, 55.5, 127100],
            [37.6, 55.8, 100000],
        ],
        dtype=float,
    )
    adv_north = np.array(
        [
            [24.0, 55.1, 60000], [24.5, 55.2, 60000], [25.5, 54.7, 60000],
            [26.6, 55.7, 40000], [27.4, 55.6, 33000], [28.7, 55.5, 33000],
        ],
        dtype=float,
    )
    adv_south = np.array([[24.0, 54.8, 22000], [24.5, 54.4, 22000], [24.6, 54.3, 6000]], dtype=float)
    ret_main = np.array(
        [
            [37.6, 55.8, 100000], [37.5, 55.7, 98000], [37.0, 55.0, 97000],
            [36.8, 55.0, 96000], [35.4, 55.3, 87000], [34.3, 55.2, 55000],
            [33.3, 54.8, 37000], [32.0, 54.6, 24000], [30.4, 54.4, 20000],
            [29.2, 54.3, 20000], [28.5, 54.2, 20000], [28.3, 54.3, 50000],
            [27.5, 54.5, 20000], [26.8, 54.3, 12000], [26.4, 54.4, 14000],
            [25.0, 54.4, 8000], [24.4, 54.4, 4000], [24.2, 54.4, 4000],
            [24.1, 54.4, 10000],
        ],
        dtype=float,
    )
    ret_north = np.array(
        [[28.7, 55.5, 30000], [29.2, 55.4, 30000], [28.5, 54.3, 30000], [28.3, 54.4, 28000]],
        dtype=float,
    )
    temps = np.array(
        [
            [37.6, 0.0], [36.0, 0.0], [33.2, -9.0], [32.0, -21.0],
            [29.2, -11.0], [28.5, -20.0], [27.2, -24.0], [26.7, -30.0], [25.3, -26.0],
        ],
        dtype=float,
    )
    temp_labels = [
        (37.6,   0.0, "0°  Oct 18",   -2.9, "right"),
        (36.0,   0.0, "0°  Oct 24",    2.2, "center"),
        (33.2,  -9.0, "-9°  Nov 9",   -3.4, "left"),
        (32.0, -21.0, "-21°  Nov 14", -3.0, "center"),
        (29.2, -11.0, "-11°  Nov 24",  2.2, "center"),
        (28.5, -20.0, "-20°  Nov 28", -3.0, "center"),
        (27.2, -24.0, "-24°  Dec 1",  -3.1, "left"),
        (26.7, -30.0, "-30°  Dec 6",  -3.2, "left"),
        (25.3, -26.0, "-26°  Dec 7",  -3.0, "center"),
    ]

    fig, axs = pt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12.6, 6.6),
        height_ratios=[2.3, 1.05],
        sharex=True,
        hspace=0.14,
    )
    fig.format(
        suptitle="CARTE FIGURATIVE — Losses of the French Army in the Russian Campaign, 1812–1813 (after C. J. Minard, 1869)"
    )
    ax_map, ax_tmp = axs[0], axs[1]
    ax_map.format(
        facecolor=PARCHMENT,
        xlim=(23.3, 38.6),
        ylim=(53.45, 56.35),
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    ax_tmp.format(
        facecolor=PARCHMENT,
        xlim=(23.3, 38.6),
        ylim=(-36.5, 5.5),
        ylabel="Temp. (°Réaumur)",
        xlabel="Longitude (°E)",
        ybounds=(-30.0, 0.0),
        xbounds=(24.0, 37.6),
        spines=("right", "bottom"),
        grid=True,
    )

    for rx, ry, rname, (tx, ty) in [
        ([23.6, 23.9, 24.0, 24.3], [55.3, 55.0, 54.6, 54.1], "Niemen", (23.75, 54.12)),
        ([27.5, 28.4, 29.4, 30.6], [56.1, 55.65, 55.55, 55.65], "Dwina", (29.8, 55.78)),
        ([28.1, 28.45, 28.7, 29.1], [55.1, 54.5, 54.1, 53.6], "Bérézina", (28.95, 53.68)),
        ([30.2, 30.8, 32.0, 33.4], [54.1, 54.5, 54.85, 55.15], "Dnieper", (30.7, 54.08)),
    ]:
        ax_map.plot(rx, ry, color=RIVER, lw=1.1, alpha=0.65)
        ax_map.text(tx, ty, rname, fontsize=7.0, color=RIVER, ha="center")

    for lx, lt, _, _, _ in temp_labels:
        ry = ret_main[int(np.argmin(np.abs(ret_main[:, 0] - lx))), 1]
        ax_map.plot([lx, lx], [53.45, ry], color=MUTED, ls=":", lw=0.75, alpha=0.55)
        ax_tmp.plot([lx, lx], [lt, 5.5], color=MUTED, ls=":", lw=0.75, alpha=0.55)

    for pts in (adv_south, adv_north, adv_main):
        ax_map.add_polygon(_ribbon_poly(pts), facecolor=ADVANCE, edgecolor=ADVANCE_EDGE, edgewidth=0.6, alpha=0.92)
    for pts in (ret_north, ret_main):
        ax_map.add_polygon(_ribbon_poly(pts), facecolor=RETREAT, edgecolor="#111010", edgewidth=0.5, alpha=0.90)

    for cx, cy, cname, (dx, dy), ha in [
        (24.0, 54.9, "Kowno", (-0.1, -0.34), "center"),
        (25.3, 54.7, "Wilna", (0.0, 0.36), "center"),
        (28.7, 55.5, "Polotzk", (0.15, 0.22), "left"),
        (30.2, 55.2, "Witebsk", (0.0, 0.34), "center"),
        (32.0, 54.8, "Smolensk", (0.0, 0.30), "center"),
        (33.2, 54.9, "Dorogobouge", (0.1, 0.24), "center"),
        (34.4, 55.5, "Wixma", (0.0, 0.24), "center"),
        (36.0, 55.5, "Mojaisk", (0.0, 0.24), "center"),
        (37.6, 55.8, "MOSCOU", (0.12, 0.16), "left"),
        (36.6, 55.0, "Malo-Jaroslawetz", (0.1, -0.22), "left"),
        (28.4, 54.3, "Studienska", (0.08, -0.24), "left"),
        (26.6, 54.3, "Molodezno", (0.0, -0.25), "center"),
    ]:
        ax_map.scatter([cx], [cy], color=INK, s=14, zorder=8)
        ax_map.text(cx + dx, cy + dy, cname, fontsize=7.6 if cname != "MOSCOU" else 8.8, color=INK, ha=ha)

    for x, y, lbl, col in [
        (24.6, 55.40, "422,000", ADVANCE_EDGE),
        (26.8, 55.22, "340,000", ADVANCE_EDGE),
        (30.8, 55.44, "280,000", ADVANCE_EDGE),
        (33.7, 55.40, "175,000", ADVANCE_EDGE),
        (36.8, 55.98, "100,000", ADVANCE_EDGE),
        (27.5, 55.88, "33,000", ADVANCE_EDGE),
        (35.8, 54.88, "96,000", RETREAT),
        (33.4, 54.44, "37,000", RETREAT),
        (31.7, 54.22, "24,000", RETREAT),
        (28.3, 53.95, "50,000", RETREAT),
        (25.2, 54.12, "12,000", RETREAT),
        (23.85, 54.38, "10,000", RETREAT),
    ]:
        ax_map.text(x, y, lbl, fontsize=7.2, color=col, ha="center")

    ax_map.add_rect(23.5, 55.85, 0.65, 0.16, facecolor=ADVANCE, edgecolor=ADVANCE_EDGE, edgewidth=0.6)
    ax_map.text(24.28, 55.93, "Advance (422,000 → 100,000 men)", fontsize=7.8, color=INK, ha="left")
    ax_map.add_rect(23.5, 55.60, 0.65, 0.11, facecolor=RETREAT, edgecolor="#111010", edgewidth=0.5)
    ax_map.text(24.28, 55.66, "Winter Retreat (100,000 → 10,000 men)", fontsize=7.8, color=INK, ha="left")

    ax_tmp.plot(temps[:, 0], temps[:, 1], color=RETREAT, lw=1.9)
    ax_tmp.scatter(temps[:, 0], temps[:, 1], color=RETREAT, s=22, zorder=6)
    ax_tmp.axhline(0.0, color=MUTED, lw=0.7, ls="-", alpha=0.5)
    for lx, lt, lbl, dy, ha in temp_labels:
        ax_tmp.text(lx, lt + dy, lbl, fontsize=7.0, color=INK, ha=ha)
    ax_tmp.text(
        30.5,
        -34.5,
        "Note: -30° Réaumur = -37.5°C (-35.5°F) — December 6, 1812",
        fontsize=7.3,
        color=MUTED,
        ha="left",
    )

    svg = fig.to_svg()
    ET.fromstring(svg)
    return svg


def build_tufte_trio_svg() -> str:
    rng = np.random.default_rng(1983)
    fig, axs = pt.subplots(
        nrows=1,
        ncols=3,
        figsize=(13.2, 4.9),
        width_ratios=[1.15, 1.08, 1.15],
        share=False,
        wspace=0.36,
    )
    fig.format(
        suptitle="Edward Tufte Classics in Plotato — Maximum Data-Ink Ratio (Range Frame · Slopegraph · Sparklines)"
    )

    # (a) Range-Frame Scatter + Marginal Rug
    ax = axs[0]
    wt = rng.uniform(1.8, 5.2, 32)
    mpg = 39.0 - 5.1 * wt + rng.normal(0, 2.2, 32)
    xlo, xhi, ylo, yhi = float(wt.min()), float(wt.max()), float(mpg.min()), float(mpg.max())
    ax.scatter(wt, mpg, color=INK, s=22, alpha=0.88)
    for xv in wt:
        ax.plot([xv, xv], [ylo - 2.6, ylo - 1.9], color=MUTED, lw=0.75, alpha=0.75)
    for yv in mpg:
        ax.plot([xlo - 0.34, xlo - 0.25], [yv, yv], color=MUTED, lw=0.75, alpha=0.75)
    ax.format(
        facecolor=PARCHMENT,
        title="Range-Frame Scatter & Rug",
        xlabel="Vehicle weight (1,000 lb)",
        ylabel="Fuel economy (mpg)",
        xlim=(xlo - 0.55, xhi + 0.35),
        ylim=(ylo - 3.6, yhi + 2.5),
        xbounds=(xlo, xhi),
        ybounds=(ylo, yhi),
        xticks=[round(xlo, 1), 3.0, 4.0, round(xhi, 1)],
        yticks=[round(ylo, 0), 20.0, 25.0, round(yhi, 0)],
        spines=("bottom", "left"),
        grid=False,
    )

    # (b) Tufte Cancer Survival Slopegraph (5-yr vs 20-yr %)
    ax = axs[1]
    sites = [
        ("Thyroid",  95, 92, "#2f6f68",  0.0,  0.0),
        ("Breast",   79, 65, "#2f6f68",  2.2, -1.0),
        ("Bladder",  77, 68, "#46423d", -0.6,  1.2),
        ("Prostate", 73, 52, "#46423d", -1.4,  0.6),
        ("Colon",    55, 48, "#46423d",  1.0,  0.0),
        ("Kidney",   52, 42, "#46423d", -1.2,  0.0),
        ("Ovary",    39, 32, "#8f4a2e",  0.0,  0.0),
        ("Stomach",  18, 14, "#b8432b",  0.6,  0.6),
        ("Lung",     13,  9, "#b8432b", -0.6, -0.6),
        ("Pancreas",  4,  2, "#b8432b",  0.0,  0.0),
    ]
    ax.text(0.0, 103.5, "5-Year", fontsize=8.4, color=INK, ha="right")
    ax.text(1.0, 103.5, "20-Year", fontsize=8.4, color=INK, ha="left")
    for name, v5, v20, col, dy5, dy20 in sites:
        ax.plot([0.04, 0.96], [v5, v20], color=col, lw=1.25, alpha=0.88)
        ax.scatter([0.04, 0.96], [v5, v20], color=col, s=14)
        ax.text(-0.03, v5 + dy5, f"{name}  {v5}%", fontsize=7.4, color=INK, ha="right")
        ax.text(1.03, v20 + dy20, f"{v20}%  {name}", fontsize=7.4, color=INK, ha="left")
    ax.format(
        facecolor=PARCHMENT,
        title="Tufte Slopegraph (Survival %)",
        xlim=(-0.78, 1.78),
        ylim=(-4, 111),
        spines=False,
        grid=False,
        xticks=[],
        yticks=[],
    )

    # (c) Tufte Sparklines (IQR shading under crisp ink curve + min/max/end dots)
    ax = axs[2]
    metrics = [
        ("Glucose (mg/dL)",  96,  14.0, (75, 110), 104, INK),
        ("Respiration (/m)", 16,   2.2, (12,  18),  19, "#b8432b"),
        ("Heart Rate (bpm)", 72,   8.5, (60,  88),  68, INK),
        ("Systolic (mmHg)", 122,  11.0, (105, 130), 126, INK),
    ]
    tt = np.linspace(0.0, 1.0, 55)
    for row_i, (label, mean, sd, (nlo, nhi), end_v, end_col) in enumerate(metrics):
        base_y = (3 - row_i) * 1.35
        series = mean + np.cumsum(rng.normal(0, sd * 0.25, tt.size))
        series = mean + (series - series.mean()) * (sd / (series.std() + 1e-6))
        series[-1] = end_v
        s_min, s_max = min(series.min(), nlo) - sd * 0.3, max(series.max(), nhi) + sd * 0.3
        norm = lambda v: base_y + 0.82 * (v - s_min) / (s_max - s_min)
        ax.fill_between([0.0, 1.0], [norm(nlo), norm(nlo)], [norm(nhi), norm(nhi)], color="#cfc6b5", alpha=0.55, zorder=1)
        ys_n = norm(series)
        ax.plot(tt, ys_n, color=INK, lw=1.25, zorder=4)
        ax.scatter(
            [tt[int(np.argmax(series))], tt[int(np.argmin(series))]],
            [ys_n[int(np.argmax(series))], ys_n[int(np.argmin(series))]],
            color="#2e6f95",
            s=16,
            zorder=5,
        )
        ax.scatter([tt[-1]], [ys_n[-1]], color="#b8432b", s=22, zorder=6)
        ax.text(-0.04, base_y + 0.40, label, fontsize=7.5, color=INK, ha="right")
        ax.text(1.04, ys_n[-1], f"{end_v}", fontsize=8.0, color=end_col, ha="left")
        ax.text(1.22, base_y + 0.40, f"[{series.min():.0f}..{series.max():.0f}]", fontsize=6.9, color=MUTED, ha="left")
    ax.format(
        facecolor=PARCHMENT,
        title="Tufte Sparklines (IQR Band + Extrema)",
        xlim=(-0.64, 1.58),
        ylim=(-0.25, 5.15),
        spines=False,
        grid=False,
        xticks=[],
        yticks=[],
    )

    svg = fig.to_svg()
    ET.fromstring(svg)
    return svg


def build_half_split_violin_svg() -> str:
    rng = np.random.default_rng(2026)
    fig, axs = pt.subplots(nrows=1, ncols=2, figsize=(11.2, 4.2), theme="dark", share=False, wspace=0.34)
    fig.format(suptitle="Native Rust Half & Paired Split Violins (side='low'|'high' · split=True)")

    # (a) Standalone half violins paired with jittered observations
    ax = axs[0]
    g_a = rng.normal(2.2, 0.52, 80)
    g_b = np.concatenate([rng.normal(2.6, 0.35, 45), rng.normal(4.1, 0.42, 45)])
    g_c = rng.normal(3.4, 0.62, 80)
    ax.violinplot([g_a, g_b, g_c], positions=[1, 2, 3], side="high", color=TEAL, alpha=0.82, width=0.78)
    for pos, arr in zip([1, 2, 3], [g_a, g_b, g_c]):
        jx = pos - 0.14 + rng.uniform(-0.08, 0.08, len(arr))
        ax.scatter(jx, arr, color=COPPER, s=11, alpha=0.68)
    ax.format(
        title='Single-sided half violins (side="high")',
        xticks=[1, 2, 3],
        xticklabels=["Control", "Bimodal", "Treatment"],
        ylim=(0.8, 5.8),
        ylabel="Response score",
        grid=True,
    )

    # (b) Paired back-to-back split violins (split=True with 2 hues)
    ax = axs[1]
    cats = ["Baseline"] * 120 + ["Week 4"] * 120 + ["Week 12"] * 120
    hues = (["Placebo"] * 60 + ["Active"] * 60) * 3
    vals = np.concatenate(
        [
            rng.normal(2.0, 0.45, 60), rng.normal(2.1, 0.45, 60),
            rng.normal(2.2, 0.48, 60), rng.normal(3.1, 0.50, 60),
            rng.normal(2.3, 0.46, 60), rng.normal(4.0, 0.52, 60),
        ]
    )
    ax.violinplot(
        x=cats,
        y=vals,
        hue=hues,
        split=True,
        color=[COPPER, TEAL],
        alpha=0.84,
        legend="ul",
    )
    ax.format(
        title="Paired split violins (hue=..., split=True)",
        ylim=(0.3, 5.6),
        ylabel="Biomarker level",
        grid=True,
    )
    ax.legend(loc="ul")

    svg = fig.to_svg()
    ET.fromstring(svg)
    return svg


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "tufte_minard_1812.svg": build_minard_svg(),
        "tufte_classics_trio.svg": build_tufte_trio_svg(),
        "half_split_violin.svg": build_half_split_violin_svg(),
    }
    for fname, svg in outputs.items():
        p = OUT_DIR / fname
        p.write_text(svg, encoding="utf-8")
        print(f"  [ok] {fname}: {len(svg):,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
