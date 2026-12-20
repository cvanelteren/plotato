#!/usr/bin/env python3
"""Generate all benchmark visualizations for /benchmarks natively using Plotato.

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

# Brand-aligned dark espresso palette
BG_FIG = "#191411"
BG_AX = "#14100d"
GRID_COL = "#3a2e27"
SPINE_COL = "#57463c"
INK = "#faf4ec"
INK_MUTED = "#c8b8aa"

COL_PLOTATO = "#ebb04d"  # Golden potato amber
COL_MPL = "#8ab4f8"      # Cool blue
COL_UPLT = "#7f8c9a"     # Muted slate

BACKEND_COLS = {
    "wgpu PNG": "#ebb04d",
    "SVG": "#28b7b4",
    "krilla PDF": "#d95840",
    "Typst": "#9ec165",
    "HTML/WASM": "#8ab4f8",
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
        "name": "Contourf + Cbar",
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
    """Ensure dark-stage transparent outer frame and valid XML."""
    svg = re.sub(
        r'<rect\s+x="0\.00"\s+y="0\.00"\s+width="[^"]+"\s+height="[^"]+"\s+fill="[^"]+"\s*/>',
        f'<rect x="0.00" y="0.00" width="100%" height="100%" fill="{BG_FIG}" rx="12"/>',
        svg,
        count=1,
    )
    # Harmonize dark-theme default canvas bg to warm espresso
    svg = svg.replace('fill="#181b20"', f'fill="{BG_AX}"')
    svg = svg.replace('fill="#121418"', f'fill="{BG_FIG}"')
    svg = svg.replace('stroke="#d0d5dd"', f'stroke="{SPINE_COL}"')
    svg = svg.replace('fill="#d0d5dd"', f'fill="{INK}"')
    ET.fromstring(svg)
    return svg


def make_format_comparison(fmt: str, title: str, pt_label: str) -> str:
    """Horizontal grouped bar chart on log-ms scale comparing Plotato vs Matplotlib vs UltraPlot."""
    fig, ax = plt.subplots(figsize=(8.6, 4.35), theme="dark")

    y = np.arange(len(WORKLOADS), dtype=float)
    bar_h = 0.24

    pt_vals = np.array([w[f"pt_{fmt}"] for w in WORKLOADS])
    mpl_vals = np.array([w[f"mpl_{fmt}"] for w in WORKLOADS])
    uplt_vals = np.array([w[f"uplt_{fmt}"] for w in WORKLOADS])

    ax.barh(y + bar_h, pt_vals, height=bar_h * 0.9, color=COL_PLOTATO, label=pt_label)
    ax.barh(y, mpl_vals, height=bar_h * 0.9, color=COL_MPL, label="Matplotlib 3.11")
    ax.barh(y - bar_h, uplt_vals, height=bar_h * 0.9, color=COL_UPLT, label="UltraPlot 2.7")

    # Direct value labels + speedup callout on Plotato bar
    for i, w in enumerate(WORKLOADS):
        pv, mv, uv = pt_vals[i], mpl_vals[i], uplt_vals[i]
        sp_u = uv / pv
        ax.text(
            pv * 1.14, y[i] + bar_h,
            f"{fmt_ms(pv)}  ({sp_u:.0f}× faster)",
            color="#f7d083", fontsize=7.8, fontweight="bold", va="center", ha="left",
        )
        ax.text(
            mv * 1.12, y[i],
            fmt_ms(mv),
            color="#b7d2fc", fontsize=7.2, va="center", ha="left",
        )
        ax.text(
            uv * 1.12, y[i] - bar_h,
            fmt_ms(uv),
            color="#b9c3ce", fontsize=7.2, va="center", ha="left",
        )

    max_v = float(max(uplt_vals.max(), mpl_vals.max()))
    ax.format(
        title=title,
        xlabel="End-to-end render time (ms, log scale — lower is better)",
        xscale="log",
        xlim=(1.0, max_v * 3.6),
        ylim=(-0.55, len(WORKLOADS) - 0.45),
        yticks=y,
        yticklabels=[w["name"] for w in WORKLOADS],
        xgrid=True,
        ygrid=False,
        gridcolor=GRID_COL,
        gridalpha=0.65,
        facecolor=BG_AX,
    )
    ax.legend(loc="t", ncols=3, frameon=False)
    return polish_svg(fig.to_svg())


def make_all_backends_potato() -> str:
    """Compare all 5 Plotato backends under the 100 ms 'Runs on a potato' ceiling."""
    fig, ax = plt.subplots(figsize=(8.6, 4.15), theme="dark")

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

    for (label, key), off in zip(keys, offsets):
        vals = np.array([row[key] for row in WORKLOADS])
        ax.bar(x + off, vals, width=w_bar * 0.9, color=BACKEND_COLS[label], label=label)

    # 100 ms "Runs on a potato" threshold line
    ax.axhline(100.0, color="#d95840", linestyle="--", linewidth=1.35, alpha=0.9)
    ax.text(
        0.04, 104.0, "100 ms ceiling — every Plotato backend finishes under 100 ms",
        color="#f09a89", fontsize=7.8, fontweight="bold", ha="left", va="bottom",
    )

    ax.format(
        title="All 5 Plotato backends finish under 100 ms (linear scale)",
        ylabel="Render time (ms — lower is better)",
        xlim=(-0.55, len(WORKLOADS) - 0.45),
        ylim=(0, 118),
        xticks=x,
        xticklabels=[w["short"] for w in WORKLOADS],
        xgrid=False,
        ygrid=True,
        gridcolor=GRID_COL,
        gridalpha=0.65,
        facecolor=BG_AX,
    )
    ax.legend(loc="t", ncols=5, frameon=False)
    return polish_svg(fig.to_svg())


def make_speedup_summary() -> str:
    """Grouped bar chart of Plotato speedup (x faster vs UltraPlot) across PNG, SVG, PDF."""
    fig, ax = plt.subplots(figsize=(8.6, 4.05), theme="dark")

    x = np.arange(len(WORKLOADS), dtype=float)
    series = [
        ("PNG (wgpu)", "png", "#ebb04d"),
        ("SVG (vector)", "svg", "#28b7b4"),
        ("PDF (krilla)", "pdf", "#d95840"),
    ]
    w_bar = 0.24
    offsets = [-w_bar, 0.0, w_bar]

    for (label, fmt, col), off in zip(series, offsets):
        sp = np.array([w[f"uplt_{fmt}"] / w[f"pt_{fmt}"] for w in WORKLOADS])
        ax.bar(x + off, sp, width=w_bar * 0.9, color=col, label=label)
        for i, v in enumerate(sp):
            ax.text(
                x[i] + off, v * 1.12, f"{v:.0f}×",
                color=INK, fontsize=7.3, fontweight="bold", ha="center", va="bottom",
            )

    ax.format(
        title="Plotato speedup vs UltraPlot (× faster, log scale — higher is better)",
        ylabel="Speedup factor (×)",
        yscale="log",
        xlim=(-0.55, len(WORKLOADS) - 0.45),
        ylim=(1.0, 650),
        xticks=x,
        xticklabels=[w["short"] for w in WORKLOADS],
        xgrid=False,
        ygrid=True,
        gridcolor=GRID_COL,
        gridalpha=0.65,
        facecolor=BG_AX,
    )
    ax.legend(loc="t", ncols=3, frameon=False)
    return polish_svg(fig.to_svg())


def main() -> None:
    outputs = {
        "bench_png.svg": make_format_comparison("png", "PNG (wgpu GPU) — Plotato vs Matplotlib vs UltraPlot", "Plotato (wgpu PNG)"),
        "bench_svg.svg": make_format_comparison("svg", "SVG (pure vector) — Plotato vs Matplotlib vs UltraPlot", "Plotato (SVG)"),
        "bench_pdf.svg": make_format_comparison("pdf", "PDF (krilla vector) — Plotato vs Matplotlib vs UltraPlot", "Plotato (krilla PDF)"),
        "bench_backends.svg": make_all_backends_potato(),
        "bench_speedup.svg": make_speedup_summary(),
    }
    for fname, svg in outputs.items():
        out_path = OUT_DIR / fname
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path.relative_to(REPO_ROOT)} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()
