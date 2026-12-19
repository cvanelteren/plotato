#!/usr/bin/env python3
"""Render MegaPlot's version-tracked benchmark charts using MegaPlot itself.

Outputs:
    benchmarks/benchmark_latest.png   (200 DPI GPU PNG)
    benchmarks/benchmark_latest.svg   (publication vector SVG)
    benchmarks/benchmark_latest.html  (standalone interactive HTML)
    benchmarks/BENCHMARKS.md          (version-tracked Markdown table)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import megaplot as mp

ROOT = Path(__file__).resolve().parent
DEFAULT_HISTORY = ROOT / "history.json"


def _write_markdown(history: dict, out_path: Path) -> None:
    runs = history["runs"]
    latest = runs[-1]
    env = latest["environment"]
    lines = [
        "# MegaPlot Benchmarks",
        "",
        f"Latest snapshot: **`{latest['label']}`** (`megaplot {latest['megaplot_version']}`, "
        f"commit `{latest['git']['commit']}`, {latest['timestamp_utc']})",
        "",
        f"Environment: Python {env['python']} · NumPy {env['numpy']} · "
        f"Matplotlib {env['matplotlib']} · UltraPlot {env.get('ultraplot', 'N/A')} · "
        f"{env['cpu_count']} CPUs (`{env['platform']}`)",
        "",
        "![MegaPlot Benchmarks](./benchmark_latest.svg)",
        "",
        "## Latest Results (median ms, lower is better)",
        "",
        "| Workload | MegaPlot | Matplotlib | Speedup vs MPL | UltraPlot | Speedup vs UltraPlot |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for w in latest["workloads"].values():
        mp_ms = w["megaplot"]["median_ms"]
        mpl_ms = w["matplotlib"]["median_ms"]
        sp_mpl = w["speedup_vs_matplotlib"]
        if w["ultraplot"] is not None:
            u_ms = f"{w['ultraplot']['median_ms']:.2f} ms"
            sp_u = f"**{w['speedup_vs_ultraplot']:.1f}×**"
        else:
            u_ms = "N/A"
            sp_u = "N/A"
        lines.append(
            f"| {w['label']} | **{mp_ms:.2f} ms** | {mpl_ms:.2f} ms | **{sp_mpl:.1f}×** | {u_ms} | {sp_u} |"
        )

    if len(runs) >= 2:
        workload_ids = list(latest["workloads"].keys())
        lines.extend(["", "## Version History (MegaPlot median ms)", ""])
        header = "| Version | Date | " + " | ".join(
            latest["workloads"][wid]["label"] for wid in workload_ids
        ) + " |"
        sep = "|---|---|" + "|".join("---:" for _ in workload_ids) + "|"
        lines.extend([header, sep])
        for run in runs:
            vals = [
                f"{run['workloads'][wid]['megaplot']['median_ms']:.2f} ms"
                if wid in run["workloads"]
                else "—"
                for wid in workload_ids
            ]
            lines.append(f"| `{run['label']}` | {run['timestamp_utc'][:10]} | " + " | ".join(vals) + " |")

    lines.extend(
        [
            "",
            "Re-run and record a new version snapshot:",
            "```bash",
            "micromamba run -n ultraplot-dev python benchmarks/run_benchmarks.py --label v0.2.0",
            "```",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_all(history_path: Path = DEFAULT_HISTORY) -> None:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    runs = history["runs"]
    if not runs:
        raise ValueError("history.json contains no benchmark runs")

    latest = runs[-1]
    workload_ids = list(latest["workloads"].keys())
    workloads = [latest["workloads"][wid] for wid in workload_ids]
    n = len(workloads)
    labels = [w["label"] for w in workloads]
    y_pos = np.arange(n, dtype=float)

    mp_ms = np.array([w["megaplot"]["median_ms"] for w in workloads], dtype=float)
    mpl_ms = np.array([w["matplotlib"]["median_ms"] for w in workloads], dtype=float)
    uplt_ms = np.array(
        [w["ultraplot"]["median_ms"] if w["ultraplot"] is not None else np.nan for w in workloads],
        dtype=float,
    )
    speedup_mpl = np.array([w["speedup_vs_matplotlib"] for w in workloads], dtype=float)
    speedup_uplt = np.array(
        [w["speedup_vs_ultraplot"] if w["speedup_vs_ultraplot"] is not None else np.nan for w in workloads],
        dtype=float,
    )

    has_history = len(runs) >= 2
    ncols = 3 if has_history else 2
    figsize = (11.6, 4.35) if has_history else (8.4, 4.25)

    fig, axs = mp.subplots(
        1,
        ncols,
        figsize=figsize,
        sharex=False,
        sharey=not has_history,
        abc="(a)",
        dpi=200.0,
    )

    # Colors from UltraPlot's nature_minimal palette
    c_mp = "#2b5b84"
    c_mpl = "#c85a32"
    c_uplt = "#d4a03c"

    # ------------------------------------------------------------------
    # Panel (a): Render latency (ms, log scale) — lower is better
    # ------------------------------------------------------------------
    ax0 = axs[0]
    bar_h = 0.25
    x_min_ms = 0.5
    # MegaPlot bars (bottom visually after invert_yaxis -> top visually when y_pos - bar_h)
    ax0.barh(
        y_pos - bar_h,
        mp_ms - x_min_ms,
        height=bar_h * 0.90,
        left=np.full(n, x_min_ms),
        color=c_mp,
        edgecolor="#22252A",
        edgewidth=0.45,
        label=f"MegaPlot ({latest['label']})",
    )
    # Matplotlib bars (middle)
    ax0.barh(
        y_pos,
        mpl_ms - x_min_ms,
        height=bar_h * 0.90,
        left=np.full(n, x_min_ms),
        color=c_mpl,
        edgecolor="#22252A",
        edgewidth=0.45,
        label="Matplotlib",
    )
    # UltraPlot bars (bottom, only where applicable)
    valid_u = ~np.isnan(uplt_ms)
    if np.any(valid_u):
        ax0.barh(
            y_pos[valid_u] + bar_h,
            uplt_ms[valid_u] - x_min_ms,
            height=bar_h * 0.90,
            left=np.full(int(np.sum(valid_u)), x_min_ms),
            color=c_uplt,
            edgecolor="#22252A",
            edgewidth=0.45,
            label="UltraPlot",
        )

    max_ms = float(np.nanmax(np.concatenate([mp_ms, mpl_ms, uplt_ms])))
    ax0.format(
        title="End-to-End Render Time (lower is better)",
        xlabel="Median Latency (ms, log scale)",
        xscale="log",
        xlim=(x_min_ms, 10.0 ** math.ceil(math.log10(max_ms * 2.2))),
        ylim=(-0.55, n - 0.45),
        yticks=list(y_pos),
        yticklabels=labels,
        xgrid=True,
        ygrid=False,
    )
    ax0.invert_yaxis()
    for i in range(n):
        ax0.text(
            mp_ms[i] * 1.18,
            y_pos[i] - bar_h,
            f"{mp_ms[i]:.1f} ms",
            color="#2b5b84",
            fontsize=7.0,
            align="left",
        )
    ax0.legend(loc="b", ncols=3, frameon=False, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel (b): Speedup factor (higher is better) with exact Nx callouts
    # ------------------------------------------------------------------
    ax1 = axs[1]
    sp_h = 0.34
    ax1.barh(
        y_pos - sp_h * 0.52,
        speedup_mpl - 1.0,
        height=sp_h * 0.88,
        left=np.ones(n),
        color=c_mpl,
        edgecolor="#22252A",
        edgewidth=0.45,
        label="vs Matplotlib",
    )
    valid_su = ~np.isnan(speedup_uplt)
    if np.any(valid_su):
        ax1.barh(
            y_pos[valid_su] + sp_h * 0.52,
            speedup_uplt[valid_su] - 1.0,
            height=sp_h * 0.88,
            left=np.ones(int(np.sum(valid_su))),
            color=c_uplt,
            edgecolor="#22252A",
            edgewidth=0.45,
            label="vs UltraPlot",
        )

    max_sp = float(np.nanmax(np.concatenate([speedup_mpl, speedup_uplt])))
    sp_xlim_hi = 10.0 ** math.ceil(math.log10(max_sp * 4.5))
    ax1.format(
        title="Speedup Factor (higher is better)",
        xlabel="Speedup (x faster, log scale)",
        xscale="log",
        xlim=(1.0, sp_xlim_hi),
        ylim=(-0.55, n - 0.45),
        yticks=list(y_pos),
        yticklabels=[""] * n if has_history else labels,
        xgrid=True,
        ygrid=False,
    )
    ax1.invert_yaxis()

    # Exact speedup labels right next to each bar tip
    for i in range(n):
        ax1.text(
            speedup_mpl[i] * 1.15,
            y_pos[i] - sp_h * 0.52,
            f"{speedup_mpl[i]:.1f}x",
            color="#22252A",
            fontsize=7.2,
            align="left",
        )
        if not np.isnan(speedup_uplt[i]):
            ax1.text(
                speedup_uplt[i] * 1.15,
                y_pos[i] + sp_h * 0.52,
                f"{speedup_uplt[i]:.1f}x",
                color="#22252A",
                fontsize=7.2,
                align="left",
            )
    ax1.legend(loc="b", ncols=2, frameon=False, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel (c): Version-over-version MegaPlot latency tracker (when >=2 versions)
    # ------------------------------------------------------------------
    if has_history:
        ax2 = axs[2]
        ver_labels = [r["label"] for r in runs]
        vx = np.arange(len(runs), dtype=float)
        for wid in workload_ids:
            ys = np.array(
                [
                    r["workloads"][wid]["megaplot"]["median_ms"]
                    if wid in r["workloads"]
                    else np.nan
                    for r in runs
                ],
                dtype=float,
            )
            ax2.plot(vx, ys, marker="o", markersize=4.5, label=latest["workloads"][wid]["label"])
        ax2.format(
            title="MegaPlot Latency Across Versions",
            xlabel="Version",
            ylabel="Median Latency (ms)",
            yscale="log",
            xticks=list(vx),
            xticklabels=ver_labels,
            grid=True,
        )
        ax2.legend(loc="b", ncols=2, frameon=False, fontsize=7.0)

    fig.suptitle(
        f"MegaPlot Performance Benchmark — {latest['label']} "
        f"(Python {latest['environment']['python']} · wgpu + Rust Core)"
    )

    out_png = ROOT / "benchmark_latest.png"
    out_svg = ROOT / "benchmark_latest.svg"
    out_html = ROOT / "benchmark_latest.html"
    out_md = ROOT / "BENCHMARKS.md"

    fig.save(out_png, dpi=200.0)
    fig.save(out_svg)
    fig.save(out_html)
    _write_markdown(history, out_md)
    print(f"Rendered benchmark artifacts: {out_png.name}, {out_svg.name}, {out_html.name}, {out_md.name}")


if __name__ == "__main__":
    render_all()
