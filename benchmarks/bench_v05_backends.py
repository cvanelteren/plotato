#!/usr/bin/env python3
"""Plotato v0.5 Multi-Backend Benchmark Suite vs UltraPlot 2.7 & Matplotlib.

Benchmarks warm median end-to-end render latency (ms) over 5 timed iterations
after 1 warmup iteration (figure creation + plotting + layout + render to
bytes/str) across 5 canonical scientific workloads and all 5 native Plotato
backends (PNG wgpu, SVG, PDF, Typst, HTML/WASM) alongside UltraPlot and
Matplotlib (PNG, SVG, PDF).

Outputs:
    - Markdown comparison table printed to stdout
    - ``benchmarks/v05_backend_bench.json``
    - ``benchmarks/v05_backend_benchmark.png`` (rendered using Plotato itself)
    - Optional copy of PNG in ``PLOTATO_BENCH_SCRATCH_DIR`` (when set)

Usage:
    python3 benchmarks/bench_v05_backends.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import cartopy
    import cartopy.crs as ccrs
except ImportError:
    cartopy = None
    ccrs = None

try:
    import ultraplot as uplt
except ImportError:
    uplt = None

import plotato as mp

ROOT = Path(__file__).resolve().parent
JSON_PATH = ROOT / "v05_backend_bench.json"
PNG_PATH = ROOT / "v05_backend_benchmark.png"
_SCRATCH_ENV = os.environ.get("PLOTATO_BENCH_SCRATCH_DIR")
SCRATCH_PNG_PATH = (
    Path(_SCRATCH_ENV) / "v05_backend_benchmark.png" if _SCRATCH_ENV else None
)

DPI = 150

WORKLOAD_ORDER = [
    "Multi-Subplot 2×2",
    "Dense Scatter 50k",
    "Contourf + Colorbar",
    "Global Geo Map",
    "3D Surface 60×60",
]

WORKLOAD_SHORT_LABELS = [
    "2×2\nSubplots",
    "Scatter\n50k pts",
    "Contourf\n100²+CB",
    "Global Geo\nRobinson",
    "3D Surf\n60×60",
]

MP_BACKENDS = [
    ("png", "PNG (wgpu)"),
    ("svg", "SVG (native)"),
    ("pdf", "PDF (krilla)"),
    ("typst", "Typst (native)"),
    ("html", "HTML (WASM)"),
]

PY_BACKENDS = [
    ("png", "PNG"),
    ("svg", "SVG"),
    ("pdf", "PDF"),
]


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


def _bench_ms(fn: Callable[[], bytes | str], warmup: int = 1, reps: int = 5) -> dict[str, Any]:
    last_out: bytes | str = b""
    for _ in range(warmup):
        last_out = fn()
    samples: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        last_out = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    output_bytes = len(last_out.encode("utf-8")) if isinstance(last_out, str) else len(last_out)
    return {
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "samples_ms": [round(s, 3) for s in samples],
        "output_bytes": int(output_bytes),
    }


def _mp_render(fig: Any, fmt: str) -> bytes | str:
    if fmt == "png":
        return fig.to_png(dpi=DPI)
    if fmt == "svg":
        return fig.to_svg()
    if fmt == "pdf":
        return fig.to_pdf()
    if fmt == "typst":
        return fig.to_typst()
    if fmt == "html":
        return fig.to_html()
    raise ValueError(f"Unsupported Plotato format: {fmt}")


def _mpl_savefig(fig: Any, fmt: str) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=DPI)
    plt.close(fig)
    return buf.getvalue()


def _prepare_datasets() -> dict[str, Any]:
    rng = np.random.default_rng(42)

    # 1. Multi-Subplot 2x2 (3 lines x 500 pts)
    x500 = np.linspace(0.0, 10.0, 500)
    y500_a = np.sin(x500)
    y500_b = np.cos(x500)
    y500_c = 0.5 * np.sin(2.0 * x500 + 0.4)

    # 2. Dense Scatter 50k
    sx = rng.normal(size=50_000)
    sy = rng.normal(size=50_000)
    sc = sx**2 + sy**2

    # 3. Contourf + Colorbar (100x100)
    g100 = np.linspace(-3.0, 3.0, 100)
    X100, Y100 = np.meshgrid(g100, g100)
    Z100 = np.cos(np.hypot(X100, Y100)) * np.exp(-0.15 * (X100**2 + Y100**2))

    # 4. Global Geo Map (60x120)
    lon = np.linspace(-180.0, 180.0, 120)
    lat = np.linspace(-90.0, 90.0, 60)
    LON, LAT = np.meshgrid(lon, lat)
    FIELD = (
        np.cos(np.deg2rad(LAT) * 2.0) * np.sin(np.deg2rad(LON) * 2.0)
        + 0.5 * np.cos(np.deg2rad(LAT))
    )

    # 5. 3D Surface 60x60
    g60 = np.linspace(-3.0, 3.0, 60)
    X60, Y60 = np.meshgrid(g60, g60)
    Z60 = np.sin(np.hypot(X60, Y60)) / (1.0 + 0.2 * (X60**2 + Y60**2))

    return {
        "x500": x500,
        "y500": (y500_a, y500_b, y500_c),
        "sx": sx,
        "sy": sy,
        "sc": sc,
        "X100": X100,
        "Y100": Y100,
        "Z100": Z100,
        "lon": lon,
        "lat": lat,
        "LON": LON,
        "LAT": LAT,
        "FIELD": FIELD,
        "X60": X60,
        "Y60": Y60,
        "Z60": Z60,
    }


def _build_runners(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    x500 = data["x500"]
    y500_a, y500_b, y500_c = data["y500"]
    sx, sy, sc = data["sx"], data["sy"], data["sc"]
    X100, Y100, Z100 = data["X100"], data["Y100"], data["Z100"]
    lon, lat, LON, LAT, FIELD = (
        data["lon"],
        data["lat"],
        data["LON"],
        data["LAT"],
        data["FIELD"],
    )
    X60, Y60, Z60 = data["X60"], data["Y60"], data["Z60"]

    runners: dict[str, dict[str, Any]] = {}

    # 1. Multi-Subplot 2x2
    def mp_multi(fmt: str) -> bytes | str:
        fig, axs = mp.subplots(2, 2, refwidth=2.4, share=False, dpi=DPI)
        for ax in axs:
            ax.plot(x500, y500_a, label="sin(x)")
            ax.plot(x500, y500_b, label="cos(x)")
            ax.plot(x500, y500_c, label="0.5 sin(2x)")
            ax.legend(loc="ur")
        fig.format(suptitle="Multi-Subplot 2×2")
        return _mp_render(fig, fmt)

    def uplt_multi(fmt: str) -> bytes:
        fig, axs = uplt.subplots(nrows=2, ncols=2, refwidth=2.4, share=False)
        for ax in axs:
            ax.plot(x500, y500_a, label="sin(x)")
            ax.plot(x500, y500_b, label="cos(x)")
            ax.plot(x500, y500_c, label="0.5 sin(2x)")
            ax.legend(loc="ur")
        fig.format(suptitle="Multi-Subplot 2×2")
        return _mpl_savefig(fig, fmt)

    def mpl_multi(fmt: str) -> bytes:
        fig, axs = plt.subplots(2, 2, figsize=(5.8, 4.6), constrained_layout=True)
        for ax in axs.flat:
            ax.plot(x500, y500_a, label="sin(x)")
            ax.plot(x500, y500_b, label="cos(x)")
            ax.plot(x500, y500_c, label="0.5 sin(2x)")
            ax.legend(loc="upper right", fontsize=8)
        fig.suptitle("Multi-Subplot 2×2")
        return _mpl_savefig(fig, fmt)

    runners["Multi-Subplot 2×2"] = {
        "note": "4 subplots, 3 lines × 500 pts, legend, suptitle",
        "plotato": mp_multi,
        "ultraplot": uplt_multi if uplt is not None else None,
        "matplotlib": mpl_multi,
    }

    # 2. Dense Scatter 50k
    def mp_scatter(fmt: str) -> bytes | str:
        fig, ax = mp.subplots(refwidth=3.5, dpi=DPI)
        ax.scatter(sx, sy, c=sc, cmap="Viridis", s=4.0)
        ax.format(title="Dense Scatter 50k")
        return _mp_render(fig, fmt)

    def uplt_scatter(fmt: str) -> bytes:
        fig, ax = uplt.subplots(refwidth=3.5)
        ax.scatter(sx, sy, c=sc, cmap="viridis", s=4.0)
        ax.format(title="Dense Scatter 50k")
        return _mpl_savefig(fig, fmt)

    def mpl_scatter(fmt: str) -> bytes:
        fig, ax = plt.subplots(figsize=(4.2, 3.2), constrained_layout=True)
        ax.scatter(sx, sy, c=sc, cmap="viridis", s=4.0)
        ax.set_title("Dense Scatter 50k")
        return _mpl_savefig(fig, fmt)

    runners["Dense Scatter 50k"] = {
        "note": "50,000 points with colormap",
        "plotato": mp_scatter,
        "ultraplot": uplt_scatter if uplt is not None else None,
        "matplotlib": mpl_scatter,
    }

    # 3. Contourf + Colorbar
    def mp_contourf(fmt: str) -> bytes | str:
        fig, ax = mp.subplots(refwidth=3.5, dpi=DPI)
        m = ax.contourf(X100, Y100, Z100, levels=12, cmap="Viridis")
        fig.colorbar(m, loc="r", discrete=True, label="Z")
        ax.format(title="Contourf + Colorbar (100×100)")
        return _mp_render(fig, fmt)

    def uplt_contourf(fmt: str) -> bytes:
        fig, ax = uplt.subplots(refwidth=3.5)
        m = ax.contourf(X100, Y100, Z100, levels=12, cmap="viridis")
        fig.colorbar(m, loc="r", label="Z")
        ax.format(title="Contourf + Colorbar (100×100)")
        return _mpl_savefig(fig, fmt)

    def mpl_contourf(fmt: str) -> bytes:
        fig, ax = plt.subplots(figsize=(4.5, 3.3), constrained_layout=True)
        m = ax.contourf(X100, Y100, Z100, levels=12, cmap="viridis")
        fig.colorbar(m, ax=ax, location="right", label="Z")
        ax.set_title("Contourf + Colorbar (100×100)")
        return _mpl_savefig(fig, fmt)

    runners["Contourf + Colorbar"] = {
        "note": "100×100 grid, 12 levels, discrete outer colorbar",
        "plotato": mp_contourf,
        "ultraplot": uplt_contourf if uplt is not None else None,
        "matplotlib": mpl_contourf,
    }

    # 4. Global Geo Map (Robinson)
    def mp_geo(fmt: str) -> bytes | str:
        fig, ax = mp.subplots(proj="robin", refwidth=4.0, dpi=DPI)
        m = ax.contourf(lon, lat, FIELD, levels=10, cmap="Viridis", globe=True)
        ax.format(coast=True, lonlines=60.0, latlines=30.0, title="Global Geo Map (Robinson)")
        fig.colorbar(m, loc="b", label="Field")
        return _mp_render(fig, fmt)

    if ccrs is not None:
        def uplt_geo(fmt: str) -> bytes:
            fig, ax = uplt.subplots(proj="robin", refwidth=4.0)
            m = ax.contourf(lon, lat, FIELD, levels=10, cmap="viridis", globe=True)
            ax.format(coast=True, lonlines=60, latlines=30, title="Global Geo Map (Robinson)")
            fig.colorbar(m, loc="b", label="Field")
            return _mpl_savefig(fig, fmt)

        def mpl_geo(fmt: str) -> bytes:
            fig, ax = plt.subplots(
                figsize=(5.0, 3.2),
                subplot_kw={"projection": ccrs.Robinson()},
                constrained_layout=True,
            )
            m = ax.contourf(LON, LAT, FIELD, levels=10, cmap="viridis", transform=ccrs.PlateCarree())
            ax.coastlines(linewidth=0.6)
            ax.gridlines(
                xlocs=np.arange(-180, 181, 60),
                ylocs=np.arange(-90, 91, 30),
                linewidth=0.4,
                alpha=0.5,
            )
            ax.set_title("Global Geo Map (Robinson)")
            fig.colorbar(m, ax=ax, orientation="horizontal", label="Field", shrink=0.8)
            return _mpl_savefig(fig, fmt)

        geo_note = "Robinson projection, coastlines, graticule, 60×120 field (Cartopy)"
    else:
        def uplt_geo(fmt: str) -> bytes:
            fig, ax = uplt.subplots(refwidth=4.0)
            m = ax.contourf(lon, lat, FIELD, levels=10, cmap="viridis")
            ax.format(title="Global Geo Map (Cartesian fallback — no Cartopy)")
            fig.colorbar(m, loc="b", label="Field")
            return _mpl_savefig(fig, fmt)

        def mpl_geo(fmt: str) -> bytes:
            fig, ax = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)
            m = ax.contourf(LON, LAT, FIELD, levels=10, cmap="viridis")
            ax.grid(True, alpha=0.4)
            ax.set_title("Global Geo Map (Cartesian fallback — no Cartopy)")
            fig.colorbar(m, ax=ax, orientation="horizontal", label="Field", shrink=0.8)
            return _mpl_savefig(fig, fmt)

        geo_note = "Plotato native Robinson vs Cartesian fallback (Cartopy unavailable)"

    runners["Global Geo Map"] = {
        "note": geo_note,
        "plotato": mp_geo,
        "ultraplot": uplt_geo if uplt is not None else None,
        "matplotlib": mpl_geo,
    }

    # 5. 3D Surface 60x60
    def mp_surface3d(fmt: str) -> bytes | str:
        fig, ax = mp.subplots(proj="3d", refwidth=3.5, dpi=DPI)
        ax.plot_surface(X60, Y60, Z60, cmap="Viridis")
        ax.format(title="3D Surface 60×60")
        return _mp_render(fig, fmt)

    def uplt_surface3d(fmt: str) -> bytes:
        fig, ax = uplt.subplots(proj="3d", refwidth=3.5)
        ax.plot_surface(X60, Y60, Z60, cmap="viridis")
        ax.format(title="3D Surface 60×60")
        return _mpl_savefig(fig, fmt)

    def mpl_surface3d(fmt: str) -> bytes:
        fig, ax = plt.subplots(
            figsize=(4.4, 3.4),
            subplot_kw={"projection": "3d"},
            constrained_layout=True,
        )
        ax.plot_surface(X60, Y60, Z60, cmap="viridis")
        ax.set_title("3D Surface 60×60")
        return _mpl_savefig(fig, fmt)

    runners["3D Surface 60×60"] = {
        "note": "60×60 Z surface mesh",
        "plotato": mp_surface3d,
        "ultraplot": uplt_surface3d if uplt is not None else None,
        "matplotlib": mpl_surface3d,
    }

    return runners


def run_suite(warmup: int = 1, reps: int = 5) -> dict[str, Any]:
    data = _prepare_datasets()
    runners = _build_runners(data)

    results: dict[str, Any] = {}
    for wname in WORKLOAD_ORDER:
        spec = runners[wname]
        entry: dict[str, Any] = {
            "note": spec["note"],
            "plotato": {},
            "ultraplot": {},
            "matplotlib": {},
            "speedup_png": {},
        }

        for fmt, _label in MP_BACKENDS:
            entry["plotato"][fmt] = _bench_ms(
                lambda f=spec["plotato"], m=fmt: f(m),
                warmup=warmup,
                reps=reps,
            )

        if spec["ultraplot"] is not None:
            for fmt, _label in PY_BACKENDS:
                entry["ultraplot"][fmt] = _bench_ms(
                    lambda f=spec["ultraplot"], m=fmt: f(m),
                    warmup=warmup,
                    reps=reps,
                )

        for fmt, _label in PY_BACKENDS:
            entry["matplotlib"][fmt] = _bench_ms(
                lambda f=spec["matplotlib"], m=fmt: f(m),
                warmup=warmup,
                reps=reps,
            )

        mp_png = entry["plotato"]["png"]["median_ms"]
        mpl_png = entry["matplotlib"]["png"]["median_ms"]
        entry["speedup_png"]["vs_matplotlib"] = round(mpl_png / mp_png, 2) if mp_png > 0 else None
        if "png" in entry["ultraplot"]:
            uplt_png = entry["ultraplot"]["png"]["median_ms"]
            entry["speedup_png"]["vs_ultraplot"] = (
                round(uplt_png / mp_png, 2) if mp_png > 0 else None
            )
        else:
            entry["speedup_png"]["vs_ultraplot"] = None

        results[wname] = entry

    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "plotato_version": getattr(mp, "__version__", "unknown"),
        "ultraplot_version": getattr(uplt, "__version__", "unavailable") if uplt is not None else "unavailable",
        "matplotlib_version": matplotlib.__version__,
        "cartopy_version": getattr(cartopy, "__version__", None)
        if cartopy is not None
        else None,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "dpi": DPI,
        "warmup": warmup,
        "reps": reps,
        "git": _git_info(),
        "workloads": results,
    }


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 100.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _fmt_x(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.1f}×"


def print_markdown_tables(payload: dict[str, Any]) -> None:
    workloads = payload["workloads"]
    print()
    print("### Plotato v0.5 vs UltraPlot 2.7 vs Matplotlib (Median Render Time, ms @ 150 DPI)")
    print()
    print(
        "| Workload | Plotato PNG (wgpu) | UltraPlot PNG | Matplotlib PNG | Plotato vs UltraPlot | Plotato vs Matplotlib |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for wname in WORKLOAD_ORDER:
        w = workloads[wname]
        mp_png = w["plotato"]["png"]["median_ms"]
        up_png = w["ultraplot"].get("png", {}).get("median_ms")
        mpl_png = w["matplotlib"]["png"]["median_ms"]
        sp_up = w["speedup_png"]["vs_ultraplot"]
        sp_mpl = w["speedup_png"]["vs_matplotlib"]
        print(
            f"| {wname} | {_fmt_ms(mp_png)} ms | {_fmt_ms(up_png)} ms | {_fmt_ms(mpl_png)} ms | **{_fmt_x(sp_up)}** | **{_fmt_x(sp_mpl)}** |"
        )

    print()
    print("### All Backends Breakdown (Median Render Time, ms)")
    print()
    print(
        "| Workload | MP PNG (wgpu) | MP SVG | MP PDF | MP Typst | MP HTML (WASM) | UPLT SVG | UPLT PDF | MPL SVG | MPL PDF |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for wname in WORKLOAD_ORDER:
        w = workloads[wname]
        mp_b = w["plotato"]
        up_b = w["ultraplot"]
        mpl_b = w["matplotlib"]
        print(
            "| {name} | {png} | {svg} | {pdf} | {typst} | {html} | {usvg} | {updf} | {msvg} | {mpdf} |".format(
                name=wname,
                png=_fmt_ms(mp_b["png"]["median_ms"]),
                svg=_fmt_ms(mp_b["svg"]["median_ms"]),
                pdf=_fmt_ms(mp_b["pdf"]["median_ms"]),
                typst=_fmt_ms(mp_b["typst"]["median_ms"]),
                html=_fmt_ms(mp_b["html"]["median_ms"]),
                usvg=_fmt_ms(up_b.get("svg", {}).get("median_ms")),
                updf=_fmt_ms(up_b.get("pdf", {}).get("median_ms")),
                msvg=_fmt_ms(mpl_b["svg"]["median_ms"]),
                mpdf=_fmt_ms(mpl_b["pdf"]["median_ms"]),
            )
        )
    print()


def render_summary_figure(payload: dict[str, Any], png_path: Path) -> None:
    """Render a 2-panel publication-quality summary figure using Plotato itself."""
    workloads = payload["workloads"]
    x = np.arange(len(WORKLOAD_ORDER), dtype=float)

    mp_png = [workloads[w]["plotato"]["png"]["median_ms"] for w in WORKLOAD_ORDER]
    mpl_png = [workloads[w]["matplotlib"]["png"]["median_ms"] for w in WORKLOAD_ORDER]
    uplt_png = [
        workloads[w]["ultraplot"].get("png", {}).get("median_ms", np.nan)
        for w in WORKLOAD_ORDER
    ]

    fig, axs = mp.subplots(
        ncols=2,
        share=False,
        size_in=(13.8, 5.4),
        dpi=200,
    )
    fig.format(
        suptitle=(
            "Plotato v0.5.1 Multi-Backend Benchmark — "
            "End-to-End Median Render Time (150 DPI, lower is better)"
        ),
        abc="(a)",
        abcloc="ul",
    )

    # Panel A: Raster PNG Comparison (Plotato wgpu vs Matplotlib vs UltraPlot)
    ax0 = axs[0, 0]
    w_a = 0.24
    c_mp = "#1D7874"
    c_mpl = "#E07A5F"
    c_uplt = "#3D5A80"

    ax0.bar(x - w_a, mp_png, width=w_a, color=c_mp, label="Plotato (wgpu)")
    ax0.bar(x, mpl_png, width=w_a, color=c_mpl, label="Matplotlib (Agg)")
    ax0.bar(x + w_a, uplt_png, width=w_a, color=c_uplt, label="UltraPlot 2.7")

    for i in range(len(WORKLOAD_ORDER)):
        sp_up = workloads[WORKLOAD_ORDER[i]]["speedup_png"]["vs_ultraplot"]
        sp_mpl = workloads[WORKLOAD_ORDER[i]]["speedup_png"]["vs_matplotlib"]
        tag = f"{sp_up:.0f}×" if sp_up is not None else f"{sp_mpl:.0f}×"
        ax0.annotate(
            f"{mp_png[i]:.1f}\n({tag})",
            xy=(x[i] - w_a, mp_png[i] * 1.42),
            ha="center",
            fontsize=6.5,
            color=c_mp,
        )
        ax0.annotate(
            f"{mpl_png[i]:.0f}",
            xy=(x[i], mpl_png[i] * 1.20),
            ha="center",
            fontsize=6.5,
            color=c_mpl,
        )
        if not np.isnan(uplt_png[i]):
            ax0.annotate(
                f"{uplt_png[i]:.0f}",
                xy=(x[i] + w_a, uplt_png[i] * 1.20),
                ha="center",
                fontsize=6.5,
                color=c_uplt,
            )

    # Panel B: Vector & Interactive Backends — Plotato vs Matplotlib & UltraPlot
    ax1 = axs[0, 1]
    mp_vec_styles = [
        ("plotato", "svg", "MP SVG", "#2A9D8F"),
        ("plotato", "pdf", "MP PDF (krilla)", "#457B9D"),
        ("plotato", "typst", "MP Typst", "#E9C46A"),
        ("plotato", "html", "MP HTML/WASM", "#F4A261"),
    ]
    py_vec_styles = [
        ("matplotlib", "svg", "MPL SVG", "#F2A68D"),
        ("matplotlib", "pdf", "MPL PDF", "#D65A31"),
        ("ultraplot", "svg", "UPLT SVG", "#7B9ACC"),
        ("ultraplot", "pdf", "UPLT PDF", "#2B4162"),
    ]
    all_styles = mp_vec_styles + py_vec_styles
    w_b = 0.092
    group_gap = 0.045
    # 4 Plotato bars on the left, small visual gap, 4 Matplotlib/UltraPlot bars on the right
    offsets = np.array([
        -3.5 * w_b - 0.5 * group_gap,
        -2.5 * w_b - 0.5 * group_gap,
        -1.5 * w_b - 0.5 * group_gap,
        -0.5 * w_b - 0.5 * group_gap,
        0.5 * w_b + 0.5 * group_gap,
        1.5 * w_b + 0.5 * group_gap,
        2.5 * w_b + 0.5 * group_gap,
        3.5 * w_b + 0.5 * group_gap,
    ])

    all_vals: list[float] = list(mp_png) + list(mpl_png) + [v for v in uplt_png if not np.isnan(v)]
    for idx, (lib, bkey, blabel, bcol) in enumerate(all_styles):
        vals = [
            workloads[w].get(lib, {}).get(bkey, {}).get("median_ms", np.nan)
            for w in WORKLOAD_ORDER
        ]
        all_vals.extend(v for v in vals if not np.isnan(v))
        ax1.bar(x + offsets[idx], vals, width=w_b, color=bcol, label=blabel)

    # Annotate Plotato SVG (fastest vector) and UltraPlot PDF (slowest vector) per workload
    for j, wname in enumerate(WORKLOAD_ORDER):
        mp_svg = workloads[wname]["plotato"]["svg"]["median_ms"]
        mp_pdf = workloads[wname]["plotato"]["pdf"]["median_ms"]
        up_pdf = workloads[wname].get("ultraplot", {}).get("pdf", {}).get("median_ms")
        mpl_pdf = workloads[wname]["matplotlib"]["pdf"]["median_ms"]
        ax1.annotate(
            f"{mp_svg:.1f}" if mp_svg < 10 else f"{mp_svg:.0f}",
            xy=(x[j] + offsets[0], mp_svg * 1.24),
            ha="center",
            fontsize=5.5,
            color="#1F7A6E",
        )
        ax1.annotate(
            f"{mp_pdf:.1f}" if mp_pdf < 10 else f"{mp_pdf:.0f}",
            xy=(x[j] + offsets[1], mp_pdf * 1.24),
            ha="center",
            fontsize=5.5,
            color="#2E5A78",
        )
        up_svg = workloads[wname].get("ultraplot", {}).get("svg", {}).get("median_ms")
        if up_pdf is not None and not np.isnan(up_pdf):
            sp = up_pdf / mp_pdf if mp_pdf > 0 else 0.0
            y_anchor = max(up_pdf, up_svg if (up_svg is not None and not np.isnan(up_svg)) else up_pdf)
            ax1.annotate(
                f"{up_pdf:.0f}\n({sp:.0f}×)",
                xy=(x[j] + 0.5 * (offsets[6] + offsets[7]), y_anchor * 1.46),
                ha="center",
                fontsize=5.5,
                color="#2B4162",
            )
        elif not np.isnan(mpl_pdf):
            ax1.annotate(
                f"{mpl_pdf:.0f}",
                xy=(x[j] + offsets[5], mpl_pdf * 1.24),
                ha="center",
                fontsize=5.5,
                color="#D65A31",
            )

    y_lo = max(1.0, min(all_vals) * 0.45)
    y_hi = max(all_vals) * 8.0

    ax0.legend(loc="ur", ncols=1)
    ax0.format(
        title="Raster PNG (wgpu vs Matplotlib & UltraPlot)",
        ylabel="Median render time (ms, log scale)",
        yscale="log",
        ylim=(y_lo, y_hi),
        xticks=x.tolist(),
        xticklabels=WORKLOAD_SHORT_LABELS,
        grid=True,
    )

    ax1.legend(loc="ur", ncols=2, fontsize=6.5)
    ax1.format(
        title="Vector & Web Backends (Plotato vs Matplotlib & UltraPlot)",
        ylabel="Median render time (ms, log scale)",
        yscale="log",
        ylim=(y_lo, y_hi),
        xticks=x.tolist(),
        xticklabels=WORKLOAD_SHORT_LABELS,
        grid=True,
    )

    fig.save(png_path, dpi=200)
    if SCRATCH_PNG_PATH is not None and SCRATCH_PNG_PATH.parent.exists():
        shutil.copy2(png_path, SCRATCH_PNG_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plotato v0.5 multi-backend benchmark suite")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations (default: 1)")
    parser.add_argument("--reps", type=int, default=5, help="Timed iterations (default: 5)")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-render figure and tables from existing v05_backend_bench.json",
    )
    args = parser.parse_args()

    if args.plot_only and JSON_PATH.exists():
        payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    else:
        payload = run_suite(warmup=args.warmup, reps=args.reps)
        JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    render_summary_figure(payload, PNG_PATH)
    print_markdown_tables(payload)
    print(f"Saved JSON: {JSON_PATH}")
    print(f"Saved PNG:  {PNG_PATH}")
    if SCRATCH_PNG_PATH is not None and SCRATCH_PNG_PATH.exists():
        print(f"Copied PNG: {SCRATCH_PNG_PATH}")


if __name__ == "__main__":
    main()
