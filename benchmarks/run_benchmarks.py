#!/usr/bin/env python3
"""Reproducible, version-tracked benchmark suite for MegaPlot vs Matplotlib & UltraPlot.

Usage:
    micromamba run -n ultraplot-dev python benchmarks/run_benchmarks.py
    micromamba run -n ultraplot-dev python benchmarks/run_benchmarks.py --label v0.1.0 --reps 5
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import ultraplot as uplt
except ImportError:
    uplt = None

import megaplot as mp

ROOT = Path(__file__).resolve().parent
HISTORY_PATH = ROOT / "history.json"


def _git_info() -> dict[str, str]:
    def _run(args: list[str]) -> str:
        try:
            return (
                subprocess.check_output(args, cwd=ROOT.parent, stderr=subprocess.DEVNULL)
                .decode()
                .strip()
            )
        except Exception:
            return "unknown"

    return {
        "commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    }


def _bench_ms(fn, warmup: int = 1, reps: int = 5) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
    }


def build_workloads() -> list[dict]:
    """Define canonical scientific plotting workloads with shared NumPy buffers."""
    x100k = np.linspace(0.0, 100.0, 100_000)
    y100k = np.sin(x100k) * np.exp(-x100k / 60.0)

    rng = np.random.default_rng(42)
    sx = rng.normal(size=10_000)
    sy = rng.normal(size=10_000)
    sc = sx**2 + sy**2

    x500 = np.linspace(0.0, 10.0, 500)
    y500 = np.sin(x500)

    g60 = np.linspace(-2.5, 2.5, 60)
    X60, Y60 = np.meshgrid(g60, g60)
    Z60 = np.cos(np.hypot(X60, Y60)) * np.exp(-0.2 * (X60**2 + Y60**2))

    g180 = np.linspace(-2.5, 2.5, 180)
    X180, Y180 = np.meshgrid(g180, g180)
    Z180 = np.cos(np.hypot(X180, Y180)) * np.exp(-0.2 * (X180**2 + Y180**2))

    # 1. 2x2 Multi-subplot -> SVG
    def mp_grid_svg():
        fig, axs = mp.subplots(2, 2, abc="(a)")
        axs[0, 0].plot(x500, y500, label="Signal")
        axs[0, 0].legend()
        axs[0, 1].bar([0, 1, 2, 3], [2.1, 3.4, 2.8, 4.2])
        im = axs[1, 0].imshow(Z60, cmap="BuRd")
        axs[1, 1].contour(X60, Y60, Z60, levels=8, cmap="Fire")
        fig.colorbar(im, loc="r", label="Z")
        return fig.to_svg()

    def mpl_grid_svg():
        fig, axs = plt.subplots(2, 2, figsize=(6.0, 4.5), constrained_layout=True)
        axs[0, 0].plot(x500, y500, label="Signal")
        axs[0, 0].legend()
        axs[0, 1].bar([0, 1, 2, 3], [2.1, 3.4, 2.8, 4.2])
        im = axs[1, 0].imshow(Z60, cmap="RdBu_r")
        axs[1, 1].contour(X60, Y60, Z60, levels=8, cmap="inferno")
        fig.colorbar(im, ax=axs, location="right", label="Z")
        buf = io.BytesIO()
        fig.savefig(buf, format="svg")
        plt.close(fig)
        return buf.getvalue()

    def uplt_grid_svg():
        fig, axs = uplt.subplots(ncols=2, nrows=2, abc="(a)")
        axs[0].plot(x500, y500, label="Signal")
        axs[0].legend()
        axs[1].bar([0, 1, 2, 3], [2.1, 3.4, 2.8, 4.2])
        im = axs[2].imshow(Z60, cmap="BuRd")
        axs[3].contour(X60, Y60, Z60, levels=8, cmap="Fire")
        fig.colorbar(im, loc="r", label="Z")
        buf = io.BytesIO()
        fig.savefig(buf, format="svg")
        plt.close(fig)
        return buf.getvalue()

    # 2. 2x2 Multi-subplot -> PDF
    def mp_grid_pdf():
        fig, axs = mp.subplots(2, 2, abc="(a)")
        axs[0, 0].plot(x500, y500, label="Signal")
        axs[0, 0].legend()
        axs[0, 1].bar([0, 1, 2, 3], [2.1, 3.4, 2.8, 4.2])
        im = axs[1, 0].imshow(Z60, cmap="BuRd")
        axs[1, 1].contour(X60, Y60, Z60, levels=8, cmap="Fire")
        fig.colorbar(im, loc="r", label="Z")
        return fig.to_pdf()

    def mpl_grid_pdf():
        fig, axs = plt.subplots(2, 2, figsize=(6.0, 4.5), constrained_layout=True)
        axs[0, 0].plot(x500, y500, label="Signal")
        axs[0, 0].legend()
        axs[0, 1].bar([0, 1, 2, 3], [2.1, 3.4, 2.8, 4.2])
        im = axs[1, 0].imshow(Z60, cmap="RdBu_r")
        axs[1, 1].contour(X60, Y60, Z60, levels=8, cmap="inferno")
        fig.colorbar(im, ax=axs, location="right", label="Z")
        buf = io.BytesIO()
        fig.savefig(buf, format="pdf")
        plt.close(fig)
        return buf.getvalue()

    def uplt_grid_pdf():
        fig, axs = uplt.subplots(ncols=2, nrows=2, abc="(a)")
        axs[0].plot(x500, y500, label="Signal")
        axs[0].legend()
        axs[1].bar([0, 1, 2, 3], [2.1, 3.4, 2.8, 4.2])
        im = axs[2].imshow(Z60, cmap="BuRd")
        axs[3].contour(X60, Y60, Z60, levels=8, cmap="Fire")
        fig.colorbar(im, loc="r", label="Z")
        buf = io.BytesIO()
        fig.savefig(buf, format="pdf")
        plt.close(fig)
        return buf.getvalue()

    # 3. 10k Scatter -> PNG
    def mp_scat_png():
        fig, ax = mp.subplots()
        ax.scatter(sx, sy, c=sc, cmap="Viridis", s=6.0)
        ax.format(title="10k Scatter")
        return fig.to_png(dpi=150)

    def mpl_scat_png():
        fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=150)
        ax.scatter(sx, sy, c=sc, cmap="viridis", s=6.0)
        ax.set_title("10k Scatter")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    def uplt_scat_png():
        fig, ax = uplt.subplots()
        ax.scatter(sx, sy, c=sc, cmap="viridis", s=6.0)
        ax.format(title="10k Scatter")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    # 4. 100k Line -> PNG
    def mp_line_png():
        fig, ax = mp.subplots()
        ax.plot(x100k, y100k)
        ax.format(title="100k Line", xlabel="x", ylabel="y")
        return fig.to_png(dpi=150)

    def mpl_line_png():
        fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=150)
        ax.plot(x100k, y100k)
        ax.set_title("100k Line")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    def uplt_line_png():
        fig, ax = uplt.subplots()
        ax.plot(x100k, y100k)
        ax.format(title="100k Line", xlabel="x", ylabel="y")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    # 5. 60x60 3D Surface -> PNG
    def mp_3d60_png():
        fig, ax = mp.subplots(projection="3d")
        ax.plot_surface(X60, Y60, Z60, cmap="BuRd")
        ax.format(title="60x60 3D Surface")
        return fig.to_png(dpi=150)

    def mpl_3d60_png():
        fig = plt.figure(figsize=(3.5, 2.7), dpi=150)
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X60, Y60, Z60, cmap="RdBu_r", rstride=1, cstride=1)
        ax.set_title("60x60 3D Surface")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    # 6. 180x180 3D Surface -> PNG
    def mp_3d180_png():
        fig, ax = mp.subplots(projection="3d")
        ax.plot_surface(X180, Y180, Z180, cmap="BuRd")
        ax.format(title="180x180 3D Surface")
        return fig.to_png(dpi=150)

    def mpl_3d180_png():
        fig = plt.figure(figsize=(3.5, 2.7), dpi=150)
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X180, Y180, Z180, cmap="RdBu_r", rstride=1, cstride=1)
        ax.set_title("180x180 3D Surface")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    return [
        {
            "id": "grid_2x2_svg",
            "label": "2x2 Grid (SVG)",
            "megaplot": mp_grid_svg,
            "matplotlib": mpl_grid_svg,
            "ultraplot": uplt_grid_svg if uplt else None,
        },
        {
            "id": "grid_2x2_pdf",
            "label": "2x2 Grid (PDF)",
            "megaplot": mp_grid_pdf,
            "matplotlib": mpl_grid_pdf,
            "ultraplot": uplt_grid_pdf if uplt else None,
        },
        {
            "id": "scatter_10k_png",
            "label": "10k Scatter (PNG)",
            "megaplot": mp_scat_png,
            "matplotlib": mpl_scat_png,
            "ultraplot": uplt_scat_png if uplt else None,
        },
        {
            "id": "line_100k_png",
            "label": "100k Line (PNG)",
            "megaplot": mp_line_png,
            "matplotlib": mpl_line_png,
            "ultraplot": uplt_line_png if uplt else None,
        },
        {
            "id": "surface_60x60_png",
            "label": "3D 60x60 (PNG)",
            "megaplot": mp_3d60_png,
            "matplotlib": mpl_3d60_png,
            "ultraplot": None,
        },
        {
            "id": "surface_180x180_png",
            "label": "3D 180x180 (PNG)",
            "megaplot": mp_3d180_png,
            "matplotlib": mpl_3d180_png,
            "ultraplot": None,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MegaPlot version-tracked benchmarks.")
    parser.add_argument(
        "--label",
        default=None,
        help="Version label for history.json (defaults to v<megaplot.__version__>)",
    )
    parser.add_argument("--reps", type=int, default=5, help="Timed repetitions per benchmark")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per benchmark")
    parser.add_argument("--no-plot", action="store_true", help="Skip regenerating plots")
    args = parser.parse_args()

    git = _git_info()
    version_label = args.label or f"v{mp.__version__}"
    workloads = build_workloads()

    results = {}
    print(f"Running MegaPlot benchmark suite [{version_label}] (reps={args.reps}, warmup={args.warmup})")
    print("-" * 92)
    print(f"{'Workload':22s} | {'MegaPlot':>10s} | {'Matplotlib':>18s} | {'UltraPlot':>18s}")
    print("-" * 92)

    for w in workloads:
        mp_stats = _bench_ms(w["megaplot"], warmup=args.warmup, reps=args.reps)
        mpl_stats = _bench_ms(w["matplotlib"], warmup=args.warmup, reps=args.reps)
        uplt_stats = (
            _bench_ms(w["ultraplot"], warmup=args.warmup, reps=args.reps)
            if w["ultraplot"] is not None
            else None
        )
        speedup_mpl = round(mpl_stats["median_ms"] / max(mp_stats["median_ms"], 1e-6), 2)
        speedup_uplt = (
            round(uplt_stats["median_ms"] / max(mp_stats["median_ms"], 1e-6), 2)
            if uplt_stats is not None
            else None
        )
        results[w["id"]] = {
            "label": w["label"],
            "megaplot": mp_stats,
            "matplotlib": mpl_stats,
            "ultraplot": uplt_stats,
            "speedup_vs_matplotlib": speedup_mpl,
            "speedup_vs_ultraplot": speedup_uplt,
        }
        u_str = (
            f"{uplt_stats['median_ms']:7.2f} ms ({speedup_uplt:5.1f}x)"
            if uplt_stats is not None
            else "               N/A"
        )
        print(
            f"{w['label']:22s} | {mp_stats['median_ms']:7.2f} ms | "
            f"{mpl_stats['median_ms']:7.2f} ms ({speedup_mpl:5.1f}x) | {u_str}"
        )

    entry = {
        "label": version_label,
        "megaplot_version": mp.__version__,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "ultraplot": getattr(uplt, "__version__", None),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "reps": args.reps,
        "workloads": results,
    }

    if HISTORY_PATH.exists():
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    else:
        history = {"schema_version": 1, "runs": []}

    # Upsert by label so re-running the same version updates it cleanly, while new versions append.
    runs = [r for r in history.get("runs", []) if r.get("label") != version_label]
    runs.append(entry)
    history["runs"] = runs
    HISTORY_PATH.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print("-" * 92)
    print(f"Saved benchmark snapshot '{version_label}' -> {HISTORY_PATH}")

    if not args.no_plot:
        sys.path.insert(0, str(ROOT))
        import plot_benchmarks

        plot_benchmarks.render_all(HISTORY_PATH)


if __name__ == "__main__":
    main()
