#!/usr/bin/env python3
"""Generate publication-grade benchmark visualizations for /benchmarks natively using Plotato.

Outputs crisp dark-stage vector SVGs to:
  website/public/generated/benchmarks/
    - bench_png.svg
    - bench_svg.svg
    - bench_pdf.svg
    - bench_backends.svg
    - bench_speedup.svg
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

import plotato as plt  # noqa: E402

OUT_DIR = REPO_ROOT / "website" / "public" / "generated" / "benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Seamless roasted-espresso editorial canvas (matches website --bg-elevated)
BG_CANVAS = "#191411"
GRID_COL = "#2f2620"
SPINE_COL = "#4b3d34"
INK = "#faf4ec"
INK_SOFT = "#cbbba9"
INK_DIM = "#9c8b7c"

# Visual hierarchy: luminous golden Plotato hero vs calm recessive baselines
COL_PLOTATO = "#f0b44c"
COL_PLOTATO_TEAL = "#28b7b4"
COL_PLOTATO_EMBER = "#e56c4e"
COL_MPL = "#7b6f67"
COL_UPLT = "#4e443e"

BACKEND_COLS = {
    "wgpu PNG": "#f0b44c",
    "SVG": "#28b7b4",
    "krilla PDF": "#e56c4e",
    "Typst": "#9ec165",
    "HTML/WASM": "#7da7eb",
}

WORKLOADS = [
    {
        "name": "3D Surface 60×60",
        "short": "3D Surface",
        "pt_png": 6.4, "pt_svg": 6.9, "pt_pdf": 29.1, "pt_typst": 8.2, "pt_html": 11.0,
        "uplt_png": 159.9, "uplt_svg": 198.7, "uplt_pdf": 224.3,
        "mpl_png": 150.1, "mpl_svg": 176.5, "mpl_pdf": 203.9,
    },
    {
        "name": "Contourf + Colorbar",
        "short": "Contourf",
        "pt_png": 13.9, "pt_svg": 23.7, "pt_pdf": 62.1, "pt_typst": 26.9, "pt_html": 32.5,
        "uplt_png": 259.1, "uplt_svg": 249.0, "uplt_pdf": 267.3,
        "mpl_png": 159.7, "mpl_svg": 129.0, "mpl_pdf": 179.6,
    },
    {
        "name": "Multi-Subplot 2×2",
        "short": "Subplots 2×2",
        "pt_png": 8.8, "pt_svg": 2.3, "pt_pdf": 9.4, "pt_typst": 2.8, "pt_html": 5.9,
        "uplt_png": 492.8, "uplt_svg": 667.4, "uplt_pdf": 468.7,
        "mpl_png": 317.8, "mpl_svg": 303.5, "mpl_pdf": 297.0,
    },
    {
        "name": "Global Geo Map",
        "short": "Global Geo",
        "pt_png": 24.7, "pt_svg": 34.4, "pt_pdf": 99.2, "pt_typst": 38.2, "pt_html": 43.3,
        "uplt_png": 751.0, "uplt_svg": 784.9, "uplt_pdf": 749.7,
        "mpl_png": 1225.0, "mpl_svg": 1271.2, "mpl_pdf": 1212.1,
    },
    {
        "name": "Dense Scatter 50k",
        "short": "Scatter 50k",
        "pt_png": 18.8, "pt_svg": 32.1, "pt_pdf": 62.1, "pt_typst": 46.1, "pt_html": 54.6,
        "uplt_png": 1026.6, "uplt_svg": 3183.6, "uplt_pdf": 4204.3,
        "mpl_png": 548.9, "mpl_svg": 2580.9, "mpl_pdf": 3720.8,
    },
]


def fmt_ms(v: float) -> str:
    if v >= 1000:
        return f"{v:,.0f} ms"
    return f"{v:.1f} ms"


def polish_svg(svg: str) -> str:
    """Harmonize SVG canvas with the warm roasted-espresso card and guarantee valid XML."""
    svg = re.sub(
        r'<rect\s+x="0\.00"\s+y="0\.00"\s+width="[^"]+"\s+height="[^"]+"\s+fill="[^"]+"\s*/>',
        f'<rect x="0.00" y="0.00" width="100%" height="100%" fill="{BG_CANVAS}"/>',
        svg,
        count=1,
    )
    svg = svg.replace('fill="#181b20"', f'fill="{BG_CANVAS}"')
    svg = svg.replace('fill="#121418"', f'fill="{BG_CANVAS}"')
    svg = svg.replace('stroke="#d0d5dd"', f'stroke="{SPINE_COL}"')
    svg = svg.replace('fill="#d0d5dd"', f'fill="{INK}"')
    ET.fromstring(svg)
    return svg


def make_format_comparison(
    fmt: str,
    title: str,
    pt_label: str,
    hero_col: str,
    hero_text: str,
) -> str:
    """Tufte-clean horizontal grouped bar chart on human-labeled log scale with <100 ms band."""
    fig, ax = plt.subplots(figsize=(9.2, 4.65), theme="dark")

    y = np.arange(len(WORKLOADS), dtype=float)
    bar_h = 0.255

    pt_vals = np.array([w[f"pt_{fmt}"] for w in WORKLOADS])
    mpl_vals = np.array([w[f"mpl_{fmt}"] for w in WORKLOADS])
    uplt_vals = np.array([w[f"uplt_{fmt}"] for w in WORKLOADS])

    # Subtle shaded <100 ms "faster than a blink" perceptual instant zone
    ax.axvspan(1.0, 100.0, color="#28b7b4", alpha=0.055)
    ax.axvline(100.0, color="#28b7b4", linestyle=":", linewidth=1.0, alpha=0.45)
    ax.text(
        92.0, len(WORKLOADS) - 0.50, "< 100 ms - faster than a blink",
        color="#6fd2cf", fontsize=7.0, ha="right", va="top",
    )

    ax.barh(y + bar_h, pt_vals, height=bar_h * 0.84, color=hero_col, label=pt_label)
    ax.barh(y, mpl_vals, height=bar_h * 0.84, color=COL_MPL, label="Matplotlib 3.11")
    ax.barh(y - bar_h, uplt_vals, height=bar_h * 0.84, color=COL_UPLT, label="UltraPlot 2.7")

    for i in range(len(WORKLOADS)):
        pv, mv, uv = pt_vals[i], mpl_vals[i], uplt_vals[i]
        sp_u = uv / pv
        ax.text(
            pv * 1.15, y[i] + bar_h,
            f"{fmt_ms(pv)}   -   {sp_u:.0f}× faster",
            color=hero_text, fontsize=8.0, fontweight="bold", va="center", ha="left",
        )
        ax.text(
            mv * 1.13, y[i],
            fmt_ms(mv),
            color=INK_SOFT, fontsize=7.3, va="center", ha="left",
        )
        ax.text(
            uv * 1.13, y[i] - bar_h,
            fmt_ms(uv),
            color=INK_DIM, fontsize=7.3, va="center", ha="left",
        )

    max_v = float(max(uplt_vals.max(), mpl_vals.max()))
    if max_v > 2000:
        xticks = [1, 10, 100, 1000, 10000]
        xticklabels = ["1 ms", "10 ms", "100 ms", "1 s", "10 s"]
        x_hi = 14000.0
    else:
        xticks = [1, 10, 100, 1000]
        xticklabels = ["1 ms", "10 ms", "100 ms", "1 s"]
        x_hi = 4200.0

    ax.format(
        title=title,
        xlabel="End-to-end render time (log scale — shorter is faster)",
        xscale="log",
        xlim=(1.0, x_hi),
        ylim=(-0.55, len(WORKLOADS) - 0.36),
        xticks=xticks,
        xticklabels=xticklabels,
        yticks=y,
        yticklabels=[w["name"] for w in WORKLOADS],
        xgrid=True,
        ygrid=False,
        gridcolor=GRID_COL,
        gridlinestyle="--",
        gridalpha=0.85,
        top=False,
        right=False,
        facecolor=BG_CANVAS,
    )
    ax.legend(loc="t", ncols=3, frameon=False)
    return polish_svg(fig.to_svg())


def make_all_backends_potato() -> str:
    """Compare all 5 Plotato backends with direct ms labels under the 100 ms ceiling."""
    fig, ax = plt.subplots(figsize=(9.2, 4.4), theme="dark")

    x = np.arange(len(WORKLOADS), dtype=float)
    keys = [
        ("wgpu PNG", "pt_png"),
        ("SVG", "pt_svg"),
        ("krilla PDF", "pt_pdf"),
        ("Typst", "pt_typst"),
        ("HTML/WASM", "pt_html"),
    ]
    n_k = len(keys)
    w_bar = 0.155
    offsets = (np.arange(n_k) - (n_k - 1) / 2.0) * w_bar

    # Subtle warm cap band above 100 ms (Nielsen's perceptual instant boundary)
    ax.axhspan(100.0, 118.0, color="#d95840", alpha=0.065)
    ax.axhline(100.0, color="#e56c4e", linestyle="--", linewidth=1.25, alpha=0.85)
    ax.text(
        -0.46, 103.5, "100 ms — faster than a human blink (feels instant)",
        color="#f3a695", fontsize=7.6, fontweight="bold", ha="left", va="bottom",
    )

    for (label, key), off in zip(keys, offsets):
        vals = np.array([row[key] for row in WORKLOADS])
        ax.bar(x + off, vals, width=w_bar * 0.86, color=BACKEND_COLS[label], label=label)
        for i, v in enumerate(vals):
            if v > 90.0:
                ax.text(
                    x[i] + off, v - 3.5, f"{v:.1f}",
                    color=BG_CANVAS, fontsize=6.6, fontweight="bold", ha="center", va="top",
                )
            else:
                ax.text(
                    x[i] + off, v + 2.0, f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                    color=INK_SOFT, fontsize=6.5, ha="center", va="bottom",
                )

    ax.format(
        title="All 5 Plotato backends finish under 100 ms (linear scale)",
        ylabel="Render time (ms)",
        xlim=(-0.55, len(WORKLOADS) - 0.45),
        ylim=(0, 118),
        xticks=x,
        xticklabels=[w["short"] for w in WORKLOADS],
        yticks=[0, 25, 50, 75, 100],
        yticklabels=["0 ms", "25 ms", "50 ms", "75 ms", "100 ms"],
        xgrid=False,
        ygrid=True,
        gridcolor=GRID_COL,
        gridlinestyle="--",
        gridalpha=0.85,
        top=False,
        right=False,
        facecolor=BG_CANVAS,
    )
    ax.legend(loc="t", ncols=5, frameon=False)
    return polish_svg(fig.to_svg())


def make_speedup_summary() -> str:
    """Grouped bar chart of Plotato speedup (× faster vs UltraPlot) across PNG, SVG, PDF."""
    fig, ax = plt.subplots(figsize=(9.2, 4.3), theme="dark")

    x = np.arange(len(WORKLOADS), dtype=float)
    series = [
        ("PNG (wgpu)", "png", "#f0b44c"),
        ("SVG (vector)", "svg", "#28b7b4"),
        ("PDF (krilla)", "pdf", "#e56c4e"),
    ]
    w_bar = 0.24
    offsets = [-w_bar, 0.0, w_bar]

    ax.axhline(10.0, color=SPINE_COL, linestyle=":", linewidth=0.95, alpha=0.65)
    ax.axhline(100.0, color=SPINE_COL, linestyle=":", linewidth=0.95, alpha=0.65)
    ax.text(
        -0.48, 108.0, "100× faster",
        color=INK_DIM, fontsize=7.0, ha="left", va="bottom",
    )

    for (label, fmt, col), off in zip(series, offsets):
        sp = np.array([w[f"uplt_{fmt}"] / w[f"pt_{fmt}"] for w in WORKLOADS])
        ax.bar(x + off, sp, width=w_bar * 0.84, color=col, label=label)
        for i, v in enumerate(sp):
            ax.text(
                x[i] + off, v * 1.13, f"{v:.0f}×",
                color=INK, fontsize=7.5, fontweight="bold", ha="center", va="bottom",
            )

    ax.format(
        title="Plotato speedup over UltraPlot (log scale — taller is faster)",
        ylabel="Speedup factor",
        yscale="log",
        xlim=(-0.55, len(WORKLOADS) - 0.45),
        ylim=(1.0, 620),
        xticks=x,
        xticklabels=[w["short"] for w in WORKLOADS],
        yticks=[1, 10, 100, 300],
        yticklabels=["1×", "10×", "100×", "300×"],
        xgrid=False,
        ygrid=True,
        gridcolor=GRID_COL,
        gridlinestyle="--",
        gridalpha=0.7,
        top=False,
        right=False,
        facecolor=BG_CANVAS,
    )
    ax.legend(loc="t", ncols=3, frameon=False)
    return polish_svg(fig.to_svg())


def main() -> None:
    outputs = {
        "bench_png.svg": make_format_comparison(
            "png",
            "PNG (wgpu GPU) — Plotato vs Matplotlib & UltraPlot",
            "Plotato (wgpu PNG)",
            COL_PLOTATO,
            "#f8d182",
        ),
        "bench_svg.svg": make_format_comparison(
            "svg",
            "SVG (pure vector) — Plotato vs Matplotlib & UltraPlot",
            "Plotato (SVG)",
            COL_PLOTATO_TEAL,
            "#6fdad6",
        ),
        "bench_pdf.svg": make_format_comparison(
            "pdf",
            "PDF (krilla vector) — Plotato vs Matplotlib & UltraPlot",
            "Plotato (krilla PDF)",
            COL_PLOTATO_EMBER,
            "#f5a591",
        ),
        "bench_backends.svg": make_all_backends_potato(),
        "bench_speedup.svg": make_speedup_summary(),
    }
    for fname, svg in outputs.items():
        out_path = OUT_DIR / fname
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path.relative_to(REPO_ROOT)} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()
