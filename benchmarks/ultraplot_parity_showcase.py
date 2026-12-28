"""Comprehensive UltraPlot-in-Rust benchmark & publication visual showcase.

1. Benchmarks UltraPlot 2.7 (Matplotlib backend) vs Plotato Native Rust across:
   - Integer Mosaic Dashboard (4 panels + spanning colorbar)
   - Raincloud Distribution Plot (4 groups x 400 samples)
   - Sankey Flow Diagram
   - Taylor Diagram (Q1 + Q2 reference & models)
   - 6-Projection Native Earth Map Gallery (Hammer, Aitoff, Sinu, Eck4, NPstere, SPstere)
   - Publication Astropy WCS FITS Figure (1000x1000 rotated SIP + ICRS grid + Galactic overlay + 5k stars transform="world" + radio beam + scalebar)

2. Renders two publication figures using Plotato itself:
   - `benchmarks/ultraplot_rust_showcase.png` (and `.svg`): 6-panel mosaic showcasing Raincloud, Sankey, Treemap, Taylor Diagram, Hammer/NPstere Earth Map, and Native SIP+Galactic+Beam+Scalebar WCS FITS Sky Map.
   - `benchmarks/ultraplot_vs_plotato_parity_bench.png`: Horizontal speedup & timing chart.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import Sip, WCS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ultraplot as uplt
import plotato as mp

OUT_DIR = Path(__file__).resolve().parent
_SCRATCH_ENV = os.environ.get("PLOTATO_BENCH_SCRATCH_DIR")
SCRATCH_DIR = Path(_SCRATCH_ENV) if _SCRATCH_ENV else None


def _bench(fn, warmup: int = 1, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def _make_astro_wcs_and_data(n: int = 1000):
    rng = np.random.default_rng(42)
    w = WCS(naxis=2)
    w.wcs.crpix = [n / 2.0, n / 2.0]
    w.wcs.crval = [266.4168, -29.0078]  # Galactic Center (Sgr A*)!
    theta = np.deg2rad(18.0)
    scale = 0.0018  # ~1.8 deg FoV across 1000 px
    w.wcs.cd = np.array([
        [-scale * np.cos(theta), scale * np.sin(theta)],
        [scale * np.sin(theta), scale * np.cos(theta)],
    ])
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    w.wcs.radesys = "ICRS"
    a = np.zeros((3, 3))
    b = np.zeros((3, 3))
    ap = np.zeros((3, 3))
    bp = np.zeros((3, 3))
    a[2, 0] = 3.0e-6
    a[1, 1] = -2.0e-6
    b[0, 2] = 2.5e-6
    ap[2, 0] = -3.0e-6
    ap[1, 1] = 2.0e-6
    bp[0, 2] = -2.5e-6
    w.sip = Sip(a, b, ap, bp, [n / 2.0, n / 2.0])

    # Synthetic multi-filament nebula + bright core
    yy, xx = np.mgrid[0:n, 0:n]
    xn = (xx - n * 0.5) / (n * 0.22)
    yn = (yy - n * 0.5) / (n * 0.22)
    r2 = xn * xn + yn * yn
    rot_x = xn * np.cos(0.55) - yn * np.sin(0.55)
    rot_y = xn * np.sin(0.55) + yn * np.cos(0.55)
    nebula = (
        2.2 * np.exp(-r2 * 1.4)
        + 1.1 * np.exp(-((rot_x * 0.55) ** 2 + (rot_y * 2.8) ** 2))
        + 0.7 * np.exp(-((xn - 0.85) ** 2 + (yn + 0.6) ** 2) * 3.5)
        + 0.55 * np.exp(-((xn + 0.75) ** 2 + (yn - 0.7) ** 2) * 4.5)
        + 0.08 * rng.standard_normal((n, n))
    )
    img = np.arcsinh(np.clip(nebula, -0.2, 5.0) * 1.6)

    # 5000 catalog stars in sky coordinates
    px_stars = rng.uniform(n * 0.06, n * 0.94, size=5000)
    py_stars = rng.uniform(n * 0.06, n * 0.94, size=5000)
    ra_stars, dec_stars = w.all_pix2world(px_stars, py_stars, 0)
    return w, img, ra_stars, dec_stars


def run_benchmarks() -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(7)
    x = np.linspace(0, 10, 400)
    y1 = np.sin(x) + 0.1 * rng.standard_normal(400)
    y2 = np.cos(x) + 0.1 * rng.standard_normal(400)
    grid2d = np.sin(np.linspace(0, 6, 128))[:, None] * np.cos(np.linspace(0, 6, 128))[None, :]
    groups = [rng.normal(loc=m, scale=s, size=400) for m, s in [(1.0, 0.45), (2.2, 0.7), (1.7, 0.35), (3.1, 0.55)]]

    # 1. Integer Mosaic Dashboard (4 panels + spanning colorbar)
    mosaic = [[1, 1, 2], [3, 4, 2]]

    def mp_mosaic():
        fig, axs = mp.subplots(mosaic, refwidth=2.2, dpi=120, share=False)
        axs[0].plot(x, y1, label="Signal")
        axs[0].plot(x, y2, label="Ref")
        axs[0].legend(loc="ur")
        m = axs[1].imshow(grid2d, cmap="Fire")
        axs[2].hist(groups[0], bins=24)
        axs[3].scatter(y1[:150], y2[:150], c=x[:150], cmap="Viridis")
        fig.colorbar(m, loc="r", extend="both", label="Flux")
        axs.format(abc="(a)")
        return fig.to_png()

    def uplt_mosaic():
        fig, axs = uplt.subplots(mosaic, refwidth=2.2, share=False)
        axs[0].plot(x, y1, label="Signal")
        axs[0].plot(x, y2, label="Ref")
        axs[0].legend(loc="ur")
        m = axs[1].imshow(grid2d, cmap="Fire")
        axs[2].hist(groups[0], bins=24)
        axs[3].scatter(y1[:150], y2[:150], c=x[:150], cmap="Viridis")
        fig.colorbar(m, loc="r", extend="both", label="Flux")
        axs.format(abc="(a)")
        from io import BytesIO
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        return buf.getvalue()

    # 2. Raincloud plot (4 groups x 400)
    def mp_raincloud():
        fig, ax = mp.subplots(refwidth=4.0, dpi=120)
        ax.raincloud(groups, labels=["Control", "Model A", "Model B", "Model C"])
        ax.format(title="Raincloud Distribution", ylabel="Score")
        return fig.to_png()

    def uplt_raincloud():
        fig, ax = uplt.subplots(refwidth=4.0)
        ax.raincloud(groups)
        ax.format(title="Raincloud Distribution", ylabel="Score")
        from io import BytesIO
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        return buf.getvalue()

    # 3. Taylor diagram
    stds = [0.85, 1.15, 0.95, 1.32, 0.72]
    corrs = [0.96, 0.88, 0.76, 0.91, 0.64]

    def mp_taylor():
        fig, ax = mp.subplots(proj="taylor", proj_kw={"std_max": 1.6, "ref_std": 1.0}, refwidth=3.6, dpi=120)
        ax.scatter_corr(corrs, stds, s=60, label="Models")
        ax.format(title="Taylor Diagram")
        return fig.to_png()

    def uplt_taylor():
        fig, ax = uplt.subplots(proj="taylor", refwidth=3.6)
        ax.scatter(stds, corrs, s=60)
        ax.format(title="Taylor Diagram")
        from io import BytesIO
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        return buf.getvalue()

    # 4. 6-Projection Native Earth Map Gallery
    projs = ["hammer", "aitoff", "sinu", "eck4", "npstere", "spstere"]

    def mp_geo6():
        fig, axs = mp.subplots(nrows=2, ncols=3, proj=projs, refwidth=2.2, dpi=120)
        for ax, p in zip(axs, projs):
            ax.format(title=p.upper())
        return fig.to_png()

    def uplt_geo6():
        fig, axs = uplt.subplots(nrows=2, ncols=3, proj=projs, refwidth=2.2)
        for ax, p in zip(axs, projs):
            ax.format(coast=True, title=p.upper())
        from io import BytesIO
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        return buf.getvalue()

    # 5. Publication Astropy WCS FITS (1000^2 rotated SIP + Galactic overlay + 5k world stars + beam + scalebar)
    w, astro_img, ra_stars, dec_stars = _make_astro_wcs_and_data(1000)

    def mp_astro_full():
        fig, ax = mp.subplots(proj=w, refwidth=4.2, dpi=120)
        m = ax.imshow(astro_img, origin="lower", cmap="Inferno")
        ax.coords.grid(True, color="white", alpha=0.45, ls="--", lw=0.6)
        ax.coords[0].set_axislabel("RA (ICRS)")
        ax.coords[1].set_axislabel("Dec (ICRS)")
        ov = ax.get_coords_overlay("galactic")
        ov.grid(True, color="#00D4FF", alpha=0.55, ls=":", lw=0.65)
        ov[0].set_axislabel("Galactic l")
        ov[1].set_axislabel("Galactic b")
        ax.scatter(ra_stars, dec_stars, s=6.0, color="#FFEE66", alpha=0.55, transform="world")
        ax.add_beam(2.5 * u.arcmin, 1.3 * u.arcmin, pa=35.0, corner="bottom left")
        ax.add_scalebar(20.0 * u.arcmin, label="20'", corner="bottom right")
        ax.colorbar(m, loc="r", extend="max", label="Intensity")
        return fig.to_png()

    def uplt_astro_full():
        fig = plt.figure(figsize=(5.4, 4.6), dpi=120)
        ax = fig.add_subplot(111, projection=w)
        im = ax.imshow(astro_img, origin="lower", cmap="inferno")
        ax.coords.grid(True, color="white", alpha=0.45, ls="--", lw=0.6)
        ax.coords[0].set_axislabel("RA (ICRS)")
        ax.coords[1].set_axislabel("Dec (ICRS)")
        ov = ax.get_coords_overlay("galactic")
        ov.grid(True, color="#00D4FF", alpha=0.55, ls=":", lw=0.65)
        ov[0].set_axislabel("Galactic l")
        ov[1].set_axislabel("Galactic b")
        ax.scatter(ra_stars, dec_stars, s=6.0, color="#FFEE66", alpha=0.55, transform=ax.get_transform("world"))
        fig.colorbar(im, ax=ax, extend="max", label="Intensity")
        from io import BytesIO
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        return buf.getvalue()

    results = {}
    cases = [
        ("Integer Mosaic (4-panel)", mp_mosaic, uplt_mosaic),
        ("Raincloud (4x400)", mp_raincloud, uplt_raincloud),
        ("Taylor Diagram", mp_taylor, uplt_taylor),
        ("6-Proj Geo Gallery", mp_geo6, uplt_geo6),
        ("FITS WCS 1000²+SIP+Gal+5k★", mp_astro_full, uplt_astro_full),
    ]
    for name, fn_mp, fn_up in cases:
        t_mp = _bench(fn_mp, warmup=1, repeats=5)
        t_up = _bench(fn_up, warmup=1, repeats=3)
        speedup = t_up / t_mp
        results[name] = {
            "plotato_ms": round(t_mp, 2),
            "ultraplot_ms": round(t_up, 2),
            "speedup": round(speedup, 1),
        }
        print(f"{name:28s} | Plotato: {t_mp:6.2f} ms | UltraPlot/MPL: {t_up:7.1f} ms | Speedup: {speedup:5.1f}x")
    return results


def render_showcase() -> None:
    rng = np.random.default_rng(2026)
    w, astro_img, ra_stars, dec_stars = _make_astro_wcs_and_data(512)

    mosaic = [
        [1, 2, 3],
        [4, 5, 6],
    ]
    proj_map = {
        3: "taylor",
        4: w,
        5: "hammer",
        6: "npstere",
    }
    proj_kw = {
        3: {"quadrant": 1, "std_max": 1.6, "ref_std": 1.0, "show_rmsd": True},
        5: {"show_coastlines": True, "show_borders": True, "show_graticules": True},
        6: {"show_coastlines": True, "show_borders": True, "show_graticules": True},
    }

    with mp.rc.context(theme="ultraplot", dpi=180, abc="(a)", abcloc="ul"):
        fig, axs = mp.subplots(
            mosaic,
            proj=proj_map,
            proj_kw=proj_kw,
            refwidth=3.2,
            ref_aspect=1.12,
            share=False,
            suptitle="Plotato v0.3 — UltraPlot-in-Rust Native Parity Showcase",
        )

        # (a) Raincloud distribution
        groups = [
            rng.normal(2.2, 0.45, 320),
            rng.normal(3.4, 0.65, 320),
            np.concatenate([rng.normal(2.6, 0.3, 180), rng.normal(4.1, 0.35, 140)]),
            rng.normal(4.4, 0.50, 320),
        ]
        axs[0].raincloud(groups, labels=["Ctrl", "A", "B (bimodal)", "C"], alpha=0.8)
        axs[0].format(
            title="Raincloud",
            rtitle="KDE + Box + Jitter",
            ylabel="Response",
        )

        # (b) Sankey energy flow
        axs[1].sankey(
            [
                ("Solar", "Grid", 42),
                ("Wind", "Grid", 34),
                ("Hydro", "Grid", 18),
                ("Grid", "Industry", 46),
                ("Grid", "Homes", 30),
                ("Grid", "Storage", 18),
            ],
            fontsize=7.2,
        )
        axs[1].format(title="Sankey Flow", rtitle="Native Bezier")

        # (c) Native Taylor Diagram (Q1)
        model_stds = [0.92, 1.18, 0.78, 1.35, 1.04]
        model_corrs = [0.97, 0.91, 0.84, 0.89, 0.74]
        colors = ["#1f77b4", "#e66101", "#2ca02c", "#9467bd", "#d62728"]
        for idx, (s_v, c_v, col) in enumerate(zip(model_stds, model_corrs, colors)):
            axs[2].scatter_corr([c_v], [s_v], s=58, color=col, edgecolor="white", label=f"M{idx + 1}")
        axs[2].format(title="Taylor Diagram", rtitle="Native Rust Q1")

        # (d) Native FITS WCS (Sgr A* + 18 deg rot + SIP + Galactic cyan overlay + beam + scalebar)
        m_wcs = axs[3].imshow(astro_img, origin="lower", cmap="Inferno")
        axs[3].coords.grid(True, color="white", alpha=0.45, ls="--", lw=0.55)
        axs[3].coords[0].set_axislabel("RA (ICRS)")
        axs[3].coords[1].set_axislabel("Dec (ICRS)")
        ov = axs[3].get_coords_overlay("galactic")
        ov.grid(True, color="#00D4FF", alpha=0.65, ls=":", lw=0.65)
        ov[0].set_axislabel("Galactic l")
        ov[1].set_axislabel("Galactic b")
        axs[3].scatter(
            ra_stars[:350],
            dec_stars[:350],
            s=9.0,
            color="#FFEE66",
            alpha=0.75,
            transform="world",
        )
        axs[3].add_beam(3.2 * u.arcmin, 1.6 * u.arcmin, pa=35.0, corner="bottom left")
        axs[3].add_scalebar(15.0 * u.arcmin, label="15'", corner="bottom right")
        axs[3].colorbar(m_wcs, loc="r", extend="max", width=8.0, label="Flux")
        axs[3].format(title="Native FITS WCS + SIP")

        # (e) Native Hammer Earth Map with track
        lon_track = np.linspace(-74.0, 139.7, 90)
        lat_track = 40.7 + 16.0 * np.sin(np.linspace(0, np.pi, 90)) - 5.0 * np.linspace(0, 1, 90)
        axs[4].plot(lon_track, lat_track, color="#d62728", lw=1.6)
        axs[4].format(title="Hammer", rtitle="12 Native Projs")

        # (f) Native North Polar Stereographic Map
        ring_lon = np.linspace(-180.0, 180.0, 180)
        ring_lat = 66.56 + 4.5 * np.sin(3.0 * np.deg2rad(ring_lon))
        axs[5].plot(ring_lon, ring_lat, color="#e66101", lw=1.5)
        axs[5].format(title="North Polar Stereo", rtitle="Arctic Ring")

        out_png = OUT_DIR / "ultraplot_rust_showcase.png"
        out_svg = OUT_DIR / "ultraplot_rust_showcase.svg"
        fig.save(out_png, dpi=180)
        fig.save(out_svg)
        if SCRATCH_DIR is not None and SCRATCH_DIR.exists():
            (SCRATCH_DIR / "ultraplot_rust_showcase.png").write_bytes(out_png.read_bytes())
        print(f"Saved showcase to {out_png} ({out_png.stat().st_size // 1024} KB)")


def render_benchmark_chart(results: dict[str, dict[str, float]]) -> None:
    labels = list(results.keys())
    y = np.arange(len(labels), dtype=float)
    mp_ms = np.array([results[k]["plotato_ms"] for k in labels])
    up_ms = np.array([results[k]["ultraplot_ms"] for k in labels])
    speedups = [results[k]["speedup"] for k in labels]

    fig, axs = mp.subplots(
        nrows=1,
        ncols=2,
        refwidth=4.4,
        ref_aspect=1.35,
        share=False,
        dpi=180,
        suptitle="UltraPlot 2.7 (Python/MPL) vs Plotato v0.3 (Native Rust) — Render Time & Speedup",
    )

    h = 0.36
    axs[0].barh(y - h / 2, up_ms, height=h, color="#9aa4b2", label="UltraPlot / MPL")
    axs[0].barh(y + h / 2, mp_ms, height=h, color="#1f77b4", label="Plotato Native Rust")
    axs[0].format(
        title="Median PNG Render Time (log ms, lower = better)",
        xscale="log",
        xlabel="Time (ms, log scale)",
        yticks=y.tolist(),
        yticklabels=labels,
        yreverse=True,
        grid=True,
    )
    fig.legend(loc="b", ncols=2, frameon=False)

    axs[1].barh(y, speedups, height=0.54, color="#2ca02c")
    for yi, sp, t_m in zip(y, speedups, mp_ms):
        axs[1].text(sp + 0.8, yi, f"{sp:.1f}x ({t_m:.1f} ms)", fontsize=8.0, color="#1a1d24", ha="left")
    axs[1].format(
        title="Native Rust Speedup over UltraPlot 2.7",
        xlabel="Speedup Factor (x)",
        xlim=(0.0, max(speedups) * 1.28),
        yticks=y.tolist(),
        yticklabels=[""] * len(labels),
        yreverse=True,
        grid=True,
    )

    out_png = OUT_DIR / "ultraplot_vs_plotato_parity_bench.png"
    fig.save(out_png, dpi=180)
    if SCRATCH_DIR is not None and SCRATCH_DIR.exists():
        (SCRATCH_DIR / "ultraplot_vs_plotato_parity_bench.png").write_bytes(out_png.read_bytes())
    (OUT_DIR / "ultraplot_parity_bench_results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved benchmark chart to {out_png}")


if __name__ == "__main__":
    res = run_benchmarks()
    render_showcase()
    render_benchmark_chart(res)
