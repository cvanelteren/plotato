"""Generate a 14-pair side-by-side HTML visual parity gallery: UltraPlot 2.7 vs Plotato v0.3."""

from __future__ import annotations

import html
import io
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.wcs import Sip, WCS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ultraplot as uplt
import plotato as mp

# Reset UltraPlot to its TRUE shipped stock defaults (independent of any user ~/.ultraplot/ultraplotrc)
uplt.rc.update({
    "cycle": "colorblind",
    "cmap.sequential": "Fire",
    "cmap.diverging": "BuRd",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.6,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "grid": True,
    "grid.alpha": 0.10,
    "grid.linewidth": 0.6,
    "tick.len": 4.0,
    "tick.minor": True,
    "font.sans-serif": ["TeX Gyre Heros", "DejaVu Sans"],
    "font.size": 9.0,
    "title.size": 10.0,
    "label.size": 9.0,
    "tick.labelsize": 8.6,
    "legend.frameon": True,
    "legend.framealpha": 0.8,
    "legend.fontsize": 8.6,
})

DPI = 150
OUT_DIR = Path(__file__).resolve().parent / "parity_gallery"
_SCRATCH_ENV = os.environ.get("PLOTATO_BENCH_SCRATCH_DIR")
SCRATCH_DIR = Path(_SCRATCH_ENV) if _SCRATCH_ENV else None
SCRATCH_IMG_DIR = SCRATCH_DIR / "parity_gallery" if SCRATCH_DIR is not None else None


def _save_uplt(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    plt.close(fig)
    return buf.getvalue()


def _bench_and_render(fn: Callable[[], bytes], repeats: int = 3) -> tuple[bytes, float]:
    # Warmup + capture first output, then time `repeats` runs
    data = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        data = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return data, statistics.median(times)


# Shared deterministic datasets
RNG = np.random.default_rng(2026)
X = np.linspace(0.0, 2.0 * np.pi, 220)
Y_SIN = np.sin(X)
Y_COS = np.cos(X)
Y_DAMP = np.exp(-0.22 * X) * np.sin(2.5 * X)
GX = np.linspace(-3.0, 3.0, 64)
GY = np.linspace(-3.0, 3.0, 64)
XX, YY = np.meshgrid(GX, GY)
ZZ = np.exp(-0.35 * (XX**2 + YY**2)) * np.cos(1.6 * XX) * np.sin(1.4 * YY)
RAIN_GROUPS = [
    RNG.normal(2.2, 0.45, 260),
    RNG.normal(3.4, 0.65, 260),
    np.concatenate([RNG.normal(2.6, 0.28, 140), RNG.normal(4.1, 0.32, 120)]),
    RNG.normal(4.5, 0.48, 260),
]
STAT_GROUPS = [RNG.normal(m, s, 140) for m, s in [(1.2, 0.35), (2.1, 0.55), (1.7, 0.4), (2.8, 0.5)]]
SCAT_X = RNG.normal(0.0, 1.0, 320)
SCAT_Y = 0.65 * SCAT_X + RNG.normal(0.0, 0.65, 320)
CORR_MAT = np.array([
    [1.00, 0.72, -0.41, 0.28, -0.64],
    [0.72, 1.00, -0.22, 0.55, -0.38],
    [-0.41, -0.22, 1.00, -0.15, 0.61],
    [0.28, 0.55, -0.15, 1.00, -0.09],
    [-0.64, -0.38, 0.61, -0.09, 1.00],
])
CORR_LABELS = ["Temp", "Wind", "Press", "Humid", "Cloud"]

# Shared FITS WCS (Galactic Center Sgr A*, 18° rotated + SIP)
def _make_wcs(n: int = 320):
    rng = np.random.default_rng(42)
    w = WCS(naxis=2)
    w.wcs.crpix = [n / 2.0, n / 2.0]
    w.wcs.crval = [266.4168, -29.0078]
    theta = np.deg2rad(18.0)
    scale = 0.0055
    w.wcs.cd = np.array([
        [-scale * np.cos(theta), scale * np.sin(theta)],
        [scale * np.sin(theta), scale * np.cos(theta)],
    ])
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    w.wcs.radesys = "ICRS"
    a = np.zeros((3, 3)); b = np.zeros((3, 3))
    ap = np.zeros((3, 3)); bp = np.zeros((3, 3))
    a[2, 0] = 6.0e-6; a[1, 1] = -4.0e-6; b[0, 2] = 5.0e-6
    ap[2, 0] = -6.0e-6; ap[1, 1] = 4.0e-6; bp[0, 2] = -5.0e-6
    w.sip = Sip(a, b, ap, bp, [n / 2.0, n / 2.0])

    yy, xx = np.mgrid[0:n, 0:n]
    xn = (xx - n * 0.5) / (n * 0.22)
    yn = (yy - n * 0.5) / (n * 0.22)
    rx = xn * np.cos(0.55) - yn * np.sin(0.55)
    ry = xn * np.sin(0.55) + yn * np.cos(0.55)
    neb = (
        2.1 * np.exp(-(xn**2 + yn**2) * 1.4)
        + 1.0 * np.exp(-((rx * 0.55) ** 2 + (ry * 2.8) ** 2))
        + 0.65 * np.exp(-((xn - 0.85) ** 2 + (yn + 0.6) ** 2) * 3.5)
        + 0.08 * rng.standard_normal((n, n))
    )
    img = np.arcsinh(np.clip(neb, -0.2, 5.0) * 1.6)
    px_s = rng.uniform(n * 0.08, n * 0.92, size=240)
    py_s = rng.uniform(n * 0.08, n * 0.92, size=240)
    ra_s, dec_s = w.all_pix2world(px_s, py_s, 0)
    return w, img, ra_s, dec_s


WCS_OBJ, WCS_IMG, WCS_RA, WCS_DEC = _make_wcs(320)


# =============================================================================
# 14 Test Figure Pairs: (slug, title, category, description, uplt_fn, mp_fn)
# =============================================================================

def _pair_01_uplt() -> bytes:
    fig, axs = uplt.subplots(nrows=2, ncols=2, refwidth=2.3, share=False)
    axs[0, 0].plot(X, Y_SIN, label="sin(x)")
    axs[0, 0].plot(X, Y_COS, label="cos(x)")
    axs[0, 0].format(title="Harmonics", rtitle="2π", ylabel="Amp")
    axs[0, 1].plot(X, Y_DAMP, color="C2", label="damped")
    axs[0, 1].fill_between(X, Y_DAMP - 0.18, Y_DAMP + 0.18, alpha=0.25, color="C2")
    axs[0, 1].format(title="Envelope", rtitle="±0.18")
    m = axs[1, 0].imshow(ZZ, cmap="Fire", origin="lower")
    axs[1, 0].format(title="2D Field", xlabel="x", ylabel="y")
    axs[1, 1].contourf(GX, GY, ZZ, levels=12, cmap="Fire")
    axs[1, 1].format(title="Filled Contours", xlabel="x")
    fig.colorbar(m, loc="r", extend="both", label="Intensity")
    fig.legend(axs[0, 0].get_legend_handles_labels()[0] + axs[0, 1].get_legend_handles_labels()[0],
               loc="b", ncols=3)
    axs.format(abc="(a)", abcloc="ul", suptitle="2×2 Grid + Outer Guides + ABC")
    return _save_uplt(fig)


def _pair_01_mp() -> bytes:
    fig, axs = mp.subplots(nrows=2, ncols=2, refwidth=2.3, share=False, dpi=DPI)
    axs[0, 0].plot(X, Y_SIN, label="sin(x)")
    axs[0, 0].plot(X, Y_COS, label="cos(x)")
    axs[0, 0].format(title="Harmonics", rtitle="2π", ylabel="Amp")
    axs[0, 1].plot(X, Y_DAMP, color="C2", label="damped")
    axs[0, 1].fill_between(X, Y_DAMP - 0.18, Y_DAMP + 0.18, alpha=0.25, color="C2")
    axs[0, 1].format(title="Envelope", rtitle="±0.18")
    m = axs[1, 0].imshow(ZZ, cmap="Fire", origin="lower")
    axs[1, 0].format(title="2D Field", xlabel="x", ylabel="y")
    axs[1, 1].contourf(GX, GY, ZZ, levels=12, cmap="Fire")
    axs[1, 1].format(title="Filled Contours", xlabel="x")
    fig.colorbar(m, loc="r", extend="both", label="Intensity")
    fig.legend(loc="b", ncols=3)
    axs.format(abc="(a)", abcloc="ul", suptitle="2×2 Grid + Outer Guides + ABC")
    return fig.to_png()


def _pair_02_uplt() -> bytes:
    mosaic = [[1, 1, 2], [3, 4, 2]]
    fig, axs = uplt.subplots(mosaic, refwidth=2.0, share=False)
    axs[0].plot(X, Y_SIN, label="A")
    axs[0].plot(X, Y_DAMP, label="B")
    axs[0].legend(loc="ur")
    axs[0].format(title="Spanning Top Row", ltitle="colspan=2")
    m = axs[1].imshow(ZZ, cmap="Viridis", origin="lower")
    axs[1].format(title="Spanning Right", rtitle="rowspan=2")
    axs[2].hist(SCAT_X, bins=22)
    axs[2].format(title="Histogram", xlabel="Value")
    axs[3].scatter(SCAT_X[:160], SCAT_Y[:160], c=SCAT_X[:160], cmap="Viridis", s=18)
    axs[3].format(title="Scatter", xlabel="x")
    fig.colorbar(m, loc="r", extend="max", label="Z")
    axs.format(abc="A.", abcloc="ul")
    return _save_uplt(fig)


def _pair_02_mp() -> bytes:
    mosaic = [[1, 1, 2], [3, 4, 2]]
    fig, axs = mp.subplots(mosaic, refwidth=2.0, share=False, dpi=DPI)
    axs[0].plot(X, Y_SIN, label="A")
    axs[0].plot(X, Y_DAMP, label="B")
    axs[0].legend(loc="ur")
    axs[0].format(title="Spanning Top Row", ltitle="colspan=2")
    m = axs[1].imshow(ZZ, cmap="Viridis", origin="lower")
    axs[1].format(title="Spanning Right", rtitle="rowspan=2")
    axs[2].hist(SCAT_X, bins=22)
    axs[2].format(title="Histogram", xlabel="Value")
    axs[3].scatter(SCAT_X[:160], SCAT_Y[:160], c=SCAT_X[:160], cmap="Viridis", s=18)
    axs[3].format(title="Scatter", xlabel="x")
    fig.colorbar(m, loc="r", extend="max", label="Z")
    axs.format(abc="A.", abcloc="ul")
    return fig.to_png()


def _pair_03_uplt() -> bytes:
    fig, axs = uplt.subplots(ncols=2, refwidth=2.5, share=False)
    axs[0].scatter(SCAT_X, SCAT_Y, s=16, alpha=0.65)
    axs[0].format(title="Marginal Panels", xlabel="X", ylabel="Y")
    px = axs[0].panel("t", width=0.55)
    px.hist(SCAT_X, bins=20, color="C0", alpha=0.7)
    py = axs[0].panel("r", width=0.55)
    py.hist(SCAT_Y, bins=20, orientation="horizontal", color="C1", alpha=0.7)

    axs[1].plot(X, Y_SIN, color="C0", label="sin")
    axs[1].format(title="Twin Y (alty)", xlabel="x", ylabel="sin(x)")
    ay = axs[1].alty(ylabel="exp(0.25x)", color="C3")
    ay.plot(X, np.exp(0.25 * X), color="C3", ls="--")
    return _save_uplt(fig)


def _pair_03_mp() -> bytes:
    fig, axs = mp.subplots(ncols=2, refwidth=2.5, share=False, dpi=DPI)
    axs[0].scatter(SCAT_X, SCAT_Y, s=16, alpha=0.65)
    axs[0].format(title="Marginal Panels", xlabel="X", ylabel="Y")
    px = axs[0].panel("t", width=0.55)
    px.hist(SCAT_X, bins=20, color="C0", alpha=0.7)
    py = axs[0].panel("r", width=0.55)
    py.hist(SCAT_Y, bins=20, orientation="horizontal", color="C1", alpha=0.7)

    axs[1].plot(X, Y_SIN, color="C0", label="sin")
    axs[1].format(title="Twin Y (alty)", xlabel="x", ylabel="sin(x)")
    ay = axs[1].alty(ylabel="exp(0.25x)", color="C3")
    ay.plot(X, np.exp(0.25 * X), color="C3", ls="--")
    return fig.to_png()


def _pair_04_uplt() -> bytes:
    t = np.linspace(0, 10, 600)
    sig = np.sin(t) + 0.14 * np.sin(18 * t) * np.exp(-((t - 4.2) ** 2) / 0.5)
    fig, ax = uplt.subplots(refwidth=4.2)
    ax.plot(t, sig, lw=1.2)
    ax.format(title="Inset Zoom with Indicators", xlabel="Time (s)", ylabel="Signal")
    ix = ax.inset([0.55, 0.52, 0.40, 0.40], zoom=True)
    ix.plot(t, sig, lw=1.2, color="C1")
    ix.format(xlim=(3.4, 5.0), ylim=(-1.15, -0.35), grid=True)
    return _save_uplt(fig)


def _pair_04_mp() -> bytes:
    t = np.linspace(0, 10, 600)
    sig = np.sin(t) + 0.14 * np.sin(18 * t) * np.exp(-((t - 4.2) ** 2) / 0.5)
    fig, ax = mp.subplots(refwidth=4.2, dpi=DPI)
    ax.plot(t, sig, lw=1.2)
    ax.format(title="Inset Zoom with Indicators", xlabel="Time (s)", ylabel="Signal")
    ix = ax.inset([0.55, 0.52, 0.40, 0.40], zoom=True)
    ix.plot(t, sig, lw=1.2, color="C1")
    ix.format(xlim=(3.4, 5.0), ylim=(-1.15, -0.35), grid=True)
    return fig.to_png()


def _pair_05_uplt() -> bytes:
    fig, axs = uplt.subplots(nrows=1, ncols=3, refwidth=2.1, share=False)
    cats = ["Q1", "Q2", "Q3", "Q4"]
    xpos = np.arange(4)
    axs[0].bar(xpos - 0.18, [2.1, 3.0, 2.6, 3.8], width=0.34, yerr=[0.2, 0.3, 0.25, 0.28], label="2025")
    axs[0].bar(xpos + 0.18, [2.5, 3.4, 3.1, 4.3], width=0.34, yerr=[0.22, 0.25, 0.2, 0.3], label="2026")
    axs[0].format(title="Grouped Bar + Err", xticks=xpos, xticklabels=cats, ylabel="Score")
    axs[0].legend(loc="ul")

    stat_mat = np.column_stack(STAT_GROUPS)
    axs[1].boxplot(stat_mat)
    axs[1].format(title="Boxplot", xticks=[0, 1, 2, 3], xticklabels=["A", "B", "C", "D"])

    axs[2].violinplot(stat_mat)
    axs[2].format(title="Violinplot", xticks=[0, 1, 2, 3], xticklabels=["A", "B", "C", "D"])
    return _save_uplt(fig)


def _pair_05_mp() -> bytes:
    fig, axs = mp.subplots(nrows=1, ncols=3, refwidth=2.1, share=False, dpi=DPI)
    cats = ["Q1", "Q2", "Q3", "Q4"]
    xpos = np.arange(4, dtype=float)
    axs[0].bar(xpos - 0.18, [2.1, 3.0, 2.6, 3.8], width=0.34, yerr=[0.2, 0.3, 0.25, 0.28], label="2025")
    axs[0].bar(xpos + 0.18, [2.5, 3.4, 3.1, 4.3], width=0.34, yerr=[0.22, 0.25, 0.2, 0.3], label="2026")
    axs[0].format(title="Grouped Bar + Err", xticks=xpos.tolist(), xticklabels=cats, ylabel="Score")
    axs[0].legend(loc="ul")

    axs[1].boxplot(STAT_GROUPS, labels=["A", "B", "C", "D"])
    axs[1].format(title="Boxplot")

    axs[2].violinplot(STAT_GROUPS, labels=["A", "B", "C", "D"])
    axs[2].format(title="Violinplot")
    return fig.to_png()


def _pair_06_uplt() -> bytes:
    fig, ax = uplt.subplots(refwidth=4.4)
    ax.raincloud(RAIN_GROUPS, labels=["Ctrl", "Model A", "B (bimodal)", "Model C"], seed=42)
    ax.format(title="Raincloud Plot (KDE + Box + Jitter)", ylabel="Response")
    return _save_uplt(fig)


def _pair_06_mp() -> bytes:
    fig, ax = mp.subplots(refwidth=4.4, dpi=DPI)
    ax.raincloud(RAIN_GROUPS, labels=["Ctrl", "Model A", "B (bimodal)", "Model C"], seed=42)
    ax.format(title="Raincloud Plot (KDE + Box + Jitter)", ylabel="Response")
    return fig.to_png()


def _pair_07_uplt() -> bytes:
    flows = [
        ("Solar", "Grid", 42),
        ("Wind", "Grid", 34),
        ("Hydro", "Grid", 18),
        ("Grid", "Industry", 46),
        ("Grid", "Homes", 30),
        ("Grid", "Storage", 18),
    ]
    fig, ax = uplt.subplots(refwidth=4.4)
    ax.sankey(flows=flows)
    ax.format(title="Sankey Flow Diagram")
    return _save_uplt(fig)


def _pair_07_mp() -> bytes:
    flows = [
        ("Solar", "Grid", 42),
        ("Wind", "Grid", 34),
        ("Hydro", "Grid", 18),
        ("Grid", "Industry", 46),
        ("Grid", "Homes", 30),
        ("Grid", "Storage", 18),
    ]
    fig, ax = mp.subplots(refwidth=4.4, dpi=DPI)
    ax.sankey(flows, fontsize=8.0)
    ax.format(title="Sankey Flow Diagram")
    return fig.to_png()


def _pair_08_uplt() -> bytes:
    vals = [36, 24, 18, 12, 8, 5, 3]
    lbls = ["Core", "Render", "Geo", "Layout", "Export", "PyO3", "WASM"]
    fig, ax = uplt.subplots(refwidth=4.2)
    ax.treemap(vals, labels=lbls, show_values=True, pad=0.015)
    ax.format(title="Squarified Treemap")
    return _save_uplt(fig)


def _pair_08_mp() -> bytes:
    vals = [36, 24, 18, 12, 8, 5, 3]
    lbls = ["Core", "Render", "Geo", "Layout", "Export", "PyO3", "WASM"]
    fig, ax = mp.subplots(refwidth=4.2, dpi=DPI)
    ax.treemap(vals, labels=lbls, show_values=True, pad=0.015)
    ax.format(title="Squarified Treemap")
    return fig.to_png()


def _pair_09_uplt() -> bytes:
    fig, axs = uplt.subplots(ncols=2, refwidth=2.6, share=False)
    df = pd.DataFrame(CORR_MAT, index=CORR_LABELS, columns=CORR_LABELS)
    m = axs[0].heatmap(df, cmap="RdBu_r", vmin=-1, vmax=1, labels=True, precision=2)
    axs[0].colorbar(m, loc="r", extend="both")
    axs[0].format(title="Annotated Heatmap")

    th = np.linspace(0, 6 * np.pi, 320)
    r = 0.2 + 0.08 * th
    px, py = r * np.cos(th), r * np.sin(th)
    pm = axs[1].parametric(px, py, th, cmap="Plasma", lw=2.4)
    axs[1].colorbar(pm, loc="r", label="θ (rad)")
    axs[1].format(title="Parametric Curve", xlabel="x", ylabel="y")
    return _save_uplt(fig)


def _pair_09_mp() -> bytes:
    fig, axs = mp.subplots(ncols=2, refwidth=2.6, share=False, dpi=DPI)
    df = pd.DataFrame(CORR_MAT, index=CORR_LABELS, columns=CORR_LABELS)
    m = axs[0].heatmap(
        df,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        colorbar=True,
        extend="both",
    )
    axs[0].format(title="Annotated Heatmap")

    th = np.linspace(0, 6 * np.pi, 320)
    r = 0.2 + 0.08 * th
    px, py = r * np.cos(th), r * np.sin(th)
    pm = axs[1].parametric(px, py, th, cmap="Plasma", linewidth=2.4)
    axs[1].colorbar(pm, loc="r", label="θ (rad)")
    axs[1].format(title="Parametric Curve", xlabel="x", ylabel="y")
    return fig.to_png()


def _pair_10_uplt() -> bytes:
    g = np.linspace(-2.5, 2.5, 32)
    xg, yg = np.meshgrid(g, g)
    u_fld = -yg - 0.15 * xg
    v_fld = xg - 0.15 * yg
    speed = np.hypot(u_fld, v_fld)

    fig, axs = uplt.subplots(ncols=2, refwidth=2.5, share=False)
    m = axs[0].contourf(xg, yg, speed, levels=12, cmap="Viridis")
    axs[0].contour(xg, yg, speed, levels=6, color="white", lw=0.6, alpha=0.65)
    axs[0].quiver(xg[::3, ::3], yg[::3, ::3], u_fld[::3, ::3], v_fld[::3, ::3], color="white")
    axs[0].format(title="Contourf + Quiver", xlabel="x", ylabel="y")

    axs[1].contourf(xg, yg, speed, levels=12, cmap="Magma")
    axs[1].streamplot(g, g, u_fld, v_fld, color="white", linewidth=0.9)
    axs[1].format(title="Streamplot Vortex", xlabel="x")
    fig.colorbar(m, loc="r", label="|v|")
    return _save_uplt(fig)


def _pair_10_mp() -> bytes:
    g = np.linspace(-2.5, 2.5, 32)
    xg, yg = np.meshgrid(g, g)
    u_fld = -yg - 0.15 * xg
    v_fld = xg - 0.15 * yg
    speed = np.hypot(u_fld, v_fld)

    fig, axs = mp.subplots(ncols=2, refwidth=2.5, share=False, dpi=DPI)
    m = axs[0].contourf(xg, yg, speed, levels=12, cmap="Viridis")
    axs[0].contour(xg, yg, speed, levels=6, color="white", linewidth=0.6, alpha=0.65)
    axs[0].quiver(xg[::3, ::3], yg[::3, ::3], u_fld[::3, ::3], v_fld[::3, ::3], color="white")
    axs[0].format(title="Contourf + Quiver", xlabel="x", ylabel="y")

    axs[1].contourf(xg, yg, speed, levels=12, cmap="Magma")
    axs[1].streamplot(g, g, u_fld, v_fld, color="white", linewidth=0.9)
    axs[1].format(title="Streamplot Vortex", xlabel="x")
    fig.colorbar(m, loc="r", label="|v|")
    return fig.to_png()


def _pair_11_uplt() -> bytes:
    th = np.linspace(0, 2 * np.pi, 360)
    r1 = 1.0 + 0.45 * np.cos(4 * th)
    r2 = 0.8 + 0.35 * np.sin(3 * th)
    fig, ax = uplt.subplots(proj="polar", refwidth=3.2)
    ax.plot(th, r1, lw=1.8, label="cos(4θ)")
    ax.plot(th, r2, lw=1.8, label="sin(3θ)")
    ax.format(title="Polar Projection")
    ax.legend(loc="ur")
    return _save_uplt(fig)


def _pair_11_mp() -> bytes:
    th = np.linspace(0, 2 * np.pi, 360)
    r1 = 1.0 + 0.45 * np.cos(4 * th)
    r2 = 0.8 + 0.35 * np.sin(3 * th)
    fig, ax = mp.subplots(proj="polar", refwidth=3.2, dpi=DPI)
    ax.plot(th, r1, lw=1.8, label="cos(4θ)")
    ax.plot(th, r2, lw=1.8, label="sin(3θ)")
    ax.format(title="Polar Projection")
    ax.legend(loc="ur")
    return fig.to_png()


def _pair_12_uplt() -> bytes:
    corrs = [0.97, 0.91, 0.84, 0.89, 0.74]
    stds = [0.92, 1.18, 0.78, 1.35, 1.04]
    colors = ["#1f77b4", "#e66101", "#2ca02c", "#9467bd", "#d62728"]
    fig, ax = uplt.subplots(proj="taylor", refwidth=3.5)
    for idx, (c_v, s_v, col) in enumerate(zip(corrs, stds, colors)):
        ax.scatter_corr([c_v], [s_v], s=64, color=col, edgecolor="white", zorder=5, label=f"M{idx + 1}")
    ax.format(title="Taylor Diagram (Q1)", rlim=(0, 1.6))
    return _save_uplt(fig)


def _pair_12_mp() -> bytes:
    corrs = [0.97, 0.91, 0.84, 0.89, 0.74]
    stds = [0.92, 1.18, 0.78, 1.35, 1.04]
    colors = ["#1f77b4", "#e66101", "#2ca02c", "#9467bd", "#d62728"]
    fig, ax = mp.subplots(
        proj="taylor",
        proj_kw={"quadrant": 1, "std_max": 1.6, "ref_std": 1.0, "show_rmsd": True},
        refwidth=3.5,
        dpi=DPI,
    )
    for idx, (c_v, s_v, col) in enumerate(zip(corrs, stds, colors)):
        ax.scatter_corr([c_v], [s_v], s=64, color=col, edgecolor="white", label=f"M{idx + 1}")
    ax.format(title="Taylor Diagram (Q1)")
    return fig.to_png()


def _pair_13_uplt() -> bytes:
    projs = ["robin", "hammer", "ortho", "npstere"]
    lon_t = np.linspace(-74.0, 139.7, 80)
    lat_t = 40.7 + 16.0 * np.sin(np.linspace(0, np.pi, 80)) - 5.0 * np.linspace(0, 1, 80)
    fig, axs = uplt.subplots(nrows=2, ncols=2, proj=projs, refwidth=2.4)
    for ax, p in zip(axs, projs):
        ax.format(coast=True, borders=True, grid=True, land=True, ocean=True, title=p.upper())
        if p in ("robin", "hammer"):
            ax.plot(lon_t, lat_t, color="#d62728", lw=1.5)
    return _save_uplt(fig)


def _pair_13_mp() -> bytes:
    projs = ["robin", "hammer", "ortho", "npstere"]
    lon_t = np.linspace(-74.0, 139.7, 80)
    lat_t = 40.7 + 16.0 * np.sin(np.linspace(0, np.pi, 80)) - 5.0 * np.linspace(0, 1, 80)
    pkw = {"show_coastlines": True, "show_borders": True, "show_graticules": True}
    fig, axs = mp.subplots(nrows=2, ncols=2, proj=projs, proj_kw=pkw, refwidth=2.4, dpi=DPI)
    for ax, p in zip(axs, projs):
        ax.format(title=p.upper())
        if p in ("robin", "hammer"):
            ax.plot(lon_t, lat_t, color="#d62728", lw=1.5)
    return fig.to_png()


def _pair_14_uplt() -> bytes:
    fig, axs = uplt.subplots(proj=WCS_OBJ, refwidth=3.6)
    ax = axs[0]
    im = ax.imshow(WCS_IMG, origin="lower", cmap="inferno")
    ax.coords.grid(True, color="white", alpha=0.45, ls="--", lw=0.6)
    ax.coords[0].set_axislabel("RA (ICRS)")
    ax.coords[1].set_axislabel("Dec (ICRS)")
    ov = ax.get_coords_overlay("galactic")
    ov.grid(True, color="#00D4FF", alpha=0.6, ls=":", lw=0.65)
    ov[0].set_axislabel("Galactic l")
    ov[1].set_axislabel("Galactic b")
    ax.scatter(WCS_RA, WCS_DEC, s=10, color="#FFEE66", alpha=0.75, transform=ax.get_transform("world"))
    fig.colorbar(im, loc="r", extend="max", label="Flux")
    ax.set_title("FITS WCS (Sgr A* + SIP + Galactic)")
    return _save_uplt(fig)


def _pair_14_mp() -> bytes:
    fig, ax = mp.subplots(proj=WCS_OBJ, refwidth=3.6, dpi=DPI)
    im = ax.imshow(WCS_IMG, origin="lower", cmap="Inferno")
    ax.coords.grid(True, color="white", alpha=0.45, ls="--", lw=0.6)
    ax.coords[0].set_axislabel("RA (ICRS)")
    ax.coords[1].set_axislabel("Dec (ICRS)")
    ov = ax.get_coords_overlay("galactic")
    ov.grid(True, color="#00D4FF", alpha=0.6, ls=":", lw=0.65)
    ov[0].set_axislabel("Galactic l")
    ov[1].set_axislabel("Galactic b")
    ax.scatter(WCS_RA, WCS_DEC, s=10, color="#FFEE66", alpha=0.75, transform="world")
    ax.add_beam(5.0 * u.arcmin, 2.5 * u.arcmin, pa=35.0, corner="bottom left")
    ax.add_scalebar(25.0 * u.arcmin, label="25'", corner="bottom right")
    ax.colorbar(im, loc="r", extend="max", label="Flux")
    ax.format(title="FITS WCS (Sgr A* + SIP + Galactic)")
    return fig.to_png()


def _pair_15_uplt() -> bytes:
    fig, axs = uplt.subplots(ncols=2, refwidth=2.8, share=False)
    m0 = axs[0].imshow(ZZ, cmap="Fire", origin="lower")
    axs[0].colorbar(m0, loc="ul", length="8em", extend="both", label="Flux")
    axs[0].format(title="Inset Colorbar (loc='ul')")

    m1 = axs[1].contourf(GX, GY, ZZ, levels=12, cmap="Viridis")
    axs[1].colorbar(m1, loc="lr", length="8em", frame=True, label="Field")
    axs[1].format(title="Inset Colorbar (loc='lr')")
    return _save_uplt(fig)


def _pair_15_mp() -> bytes:
    fig, axs = mp.subplots(ncols=2, refwidth=2.8, share=False, dpi=DPI)
    m0 = axs[0].imshow(ZZ, cmap="Fire", origin="lower")
    axs[0].colorbar(m0, loc="ul", length=0.45, extend="both", label="Flux")
    axs[0].format(title="Inset Colorbar (loc='ul')")

    m1 = axs[1].contourf(GX, GY, ZZ, levels=12, cmap="Viridis")
    axs[1].colorbar(m1, loc="lr", length=0.45, frame=True, label="Field")
    axs[1].format(title="Inset Colorbar (loc='lr')")
    return fig.to_png()


def _pair_16_uplt() -> bytes:
    fig, axs = uplt.subplots(ncols=3, refwidth=2.2, share=False)
    cats = np.arange(6)
    vals = [1.4, 2.8, 2.1, 3.6, 3.1, 4.2]
    axs[0].lollipop(cats, vals)
    axs[0].format(title="Lollipop", xticks=cats, xticklabels=list("ABCDEF"), ylabel="Value")

    bs_arr = np.column_stack([RNG.normal(m, 0.35, 45) for m in (1.2, 2.3, 1.8)])
    axs[1].beeswarm(bs_arr, orientation="vertical")
    axs[1].format(title="Beeswarm", xticks=[0, 1, 2], xticklabels=["G1", "G2", "G3"])

    rl_list = [RNG.normal(m, s, 200) for m, s in [(0.0, 0.7), (1.0, 0.9), (2.2, 0.65), (3.0, 0.8)]]
    axs[2].ridgeline(rl_list, labels=["Q1", "Q2", "Q3", "Q4"])
    axs[2].format(title="Ridgeline (Joyplot)")
    return _save_uplt(fig)


def _pair_16_mp() -> bytes:
    fig, axs = mp.subplots(ncols=3, refwidth=2.2, share=False, dpi=DPI)
    cats = np.arange(6, dtype=float)
    vals = [1.4, 2.8, 2.1, 3.6, 3.1, 4.2]
    axs[0].lollipop(cats, vals)
    axs[0].format(title="Lollipop", xticks=cats.tolist(), xticklabels=list("ABCDEF"), ylabel="Value")

    bs_data = [RNG.normal(m, 0.35, 45) for m in (1.2, 2.3, 1.8)]
    axs[1].beeswarm(bs_data, labels=["G1", "G2", "G3"])
    axs[1].format(title="Beeswarm")

    rl_data = [RNG.normal(m, s, 200) for m, s in [(0.0, 0.7), (1.0, 0.9), (2.2, 0.65), (3.0, 0.8)]]
    axs[2].ridgeline(rl_data, labels=["Q1", "Q2", "Q3", "Q4"])
    axs[2].format(title="Ridgeline (Joyplot)")
    return fig.to_png()


def _pair_17_uplt() -> bytes:
    fig, axs = uplt.subplots(ncols=3, proj={1: "polar"}, refwidth=2.4, share=False)
    lbls = ["EU", "US", "APAC", "LATAM", "MEA"]
    mat = pd.DataFrame([
        [0, 14, 8, 5, 3],
        [14, 0, 11, 4, 7],
        [8, 11, 0, 12, 6],
        [5, 4, 12, 0, 9],
        [3, 7, 6, 9, 0],
    ], index=lbls, columns=lbls, dtype=float)
    try:
        axs[0].chord_diagram(mat)
    except Exception:
        # Fallback if optional pycirclize is absent in env
        th = np.linspace(0, 2 * np.pi, 60)
        axs[0].plot(th, np.ones_like(th))
    axs[0].format(title="Chord Diagram")

    axs[1].scatter(SCAT_X[:80], SCAT_Y[:80], s=40, color="#1f77b4")
    axs[1].catlegend({"Alpha": "#1f77b4", "Beta": "#e66101", "Gamma": "#2ca02c"}, loc="ul", title="Groups")
    axs[1].format(title="Semantic CatLegend", xlabel="x", ylabel="y")

    xp = np.linspace(0.02, 0.98, 120)
    yp = xp ** 2.2
    axs[2].plot(xp, yp, lw=1.8, color="#9467bd")
    axs[2].format(title="Logit + Power Scales", xscale="logit", yscale=("power", 0.5), ylim=(0.0, 1.02), xlabel="p", ylabel="y")
    return _save_uplt(fig)


def _pair_17_mp() -> bytes:
    fig, axs = mp.subplots(ncols=3, refwidth=2.4, share=False, dpi=DPI)
    mat = np.array([
        [0, 14, 8, 5, 3],
        [14, 0, 11, 4, 7],
        [8, 11, 0, 12, 6],
        [5, 4, 12, 0, 9],
        [3, 7, 6, 9, 0],
    ], dtype=float)
    axs[0].chord_diagram(mat, labels=["EU", "US", "APAC", "LATAM", "MEA"])
    axs[0].format(title="Chord Diagram")

    axs[1].scatter(SCAT_X[:80], SCAT_Y[:80], s=40, color="#1f77b4")
    axs[1].catlegend(["Alpha", "Beta", "Gamma"], ["#1f77b4", "#e66101", "#2ca02c"], loc="ul", title="Groups")
    axs[1].format(title="Semantic CatLegend", xlabel="x", ylabel="y")

    xp = np.linspace(0.02, 0.98, 120)
    yp = xp ** 2.2
    axs[2].plot(xp, yp, lw=1.8, color="#9467bd")
    axs[2].format(title="Logit + Power Scales", xscale="logit", yscale=mp.PowerScale(0.5), xlabel="p", ylabel="y")
    return fig.to_png()


def _pair_18_uplt() -> bytes:
    projs = ["kav7", "wintri", "nplaea", "npaeqd"]
    fig, axs = uplt.subplots(nrows=2, ncols=2, proj=projs, refwidth=2.4)
    for ax, p in zip(axs, projs):
        ax.format(coast=True, borders=True, grid=True, land=True, ocean=True, title=p.upper())
    return _save_uplt(fig)


def _pair_18_mp() -> bytes:
    projs = ["kav7", "wintri", "nplaea", "npaeqd"]
    pkw = {"show_coastlines": True, "show_borders": True, "show_graticules": True}
    fig, axs = mp.subplots(nrows=2, ncols=2, proj=projs, proj_kw=pkw, refwidth=2.4, dpi=DPI)
    for ax, p in zip(axs, projs):
        ax.format(title=p.upper())
    return fig.to_png()


def _pair_19_uplt() -> bytes:
    with uplt.rc.context({
        "cycle": "nature_minimal",
        "axes.edgecolor": "#22252A",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid": False,
        "tick.len": 3.0,
        "tick.minor": False,
        "legend.frameon": False,
        "font.size": 8.8,
        "title.size": 9.2,
        "label.size": 9.2,
        "tick.labelsize": 8.0,
    }):
        fig, axs = uplt.subplots(ncols=2, refwidth=2.6, share=False)
        for k, (lbl, phase) in enumerate([("Ctrl", 0.0), ("Model A", 0.7), ("Model B", 1.4)]):
            axs[0].plot(X, np.sin(X + phase), label=lbl)
        axs[0].legend(loc="ur")
        axs[0].format(title="nature_minimal Lines", xlabel="x", ylabel="y")
        m = axs[1].contourf(GX, GY, ZZ, levels=10, cmap="Fire")
        axs[1].colorbar(m, loc="r", extend="both", label="Discrete Z")
        axs[1].format(title="Discrete Contourf + Minimal")
        return _save_uplt(fig)


def _pair_19_mp() -> bytes:
    fig, axs = mp.subplots(ncols=2, refwidth=2.6, share=False, theme="nature_minimal", dpi=DPI)
    for k, (lbl, phase) in enumerate([("Ctrl", 0.0), ("Model A", 0.7), ("Model B", 1.4)]):
        axs[0].plot(X, np.sin(X + phase), label=lbl)
    axs[0].legend(loc="ur")
    axs[0].format(title="nature_minimal Lines", xlabel="x", ylabel="y")
    m = axs[1].contourf(GX, GY, ZZ, levels=10, cmap="Fire")
    axs[1].colorbar(m, loc="r", extend="both", label="Discrete Z")
    axs[1].format(title="Discrete Contourf + Minimal")
    return fig.to_png()


# ---------------------------------------------------------------------------
# Pair 20: Ensemble Means + 1σ/2σ Shading, NegPos Bars & Custom Cut Colormap
# ---------------------------------------------------------------------------
_ENS_RNG = np.random.default_rng(42)
_ENS_X = np.linspace(0.0, 2.0 * np.pi, 40)
_ENS_Y = np.sin(_ENS_X)[None, :] + _ENS_RNG.normal(0.0, 0.25, size=(20, 40))
_NP_VALS = np.array([1.4, -0.9, 1.8, -0.5, 1.1, -1.2])
_CUT_Z = ZZ * 2.0
_CUT_Z_OUT = _CUT_Z.copy()
_CUT_Z_OUT[0, 0] = 15.0


def _pair_20_uplt() -> bytes:
    fig, axs = uplt.subplots(ncols=3, refwidth=2.3, share=False)
    axs[0].plot(_ENS_X, _ENS_Y, means=True, shadestds=1, fadestds=2, label="Ensemble")
    axs[0].legend(loc="ur")
    axs[0].format(title="Ensemble 1σ/2σ", gridminor=True, xlabel="Phase", ylabel="Signal")

    axs[1].bar(np.arange(6), _NP_VALS, negpos=True)
    axs[1].format(title="NegPos Bars", xlabel="Index", ylabel="Delta", gridminor=True)

    cut_cm = uplt.Colormap("RdBu_r").cut(0.15)
    m = axs[2].contourf(GX, GY, _CUT_Z_OUT, levels=10, cmap=cut_cm, robust=True, symmetric=True)
    axs[2].colorbar(m, loc="r", length=0.75, drawedges=True, label="Cut RdBu_r")
    axs[2].format(title="Cut Cmap + DrawEdges")
    return _save_uplt(fig)


def _pair_20_mp() -> bytes:
    fig, axs = mp.subplots(ncols=3, refwidth=2.3, share=False, dpi=DPI)
    axs[0].plot(_ENS_X, _ENS_Y, means=True, shadestds=1, fadestds=2, label="Ensemble", legend="ur")
    axs[0].format(title="Ensemble 1σ/2σ", gridminor=True, xlabel="Phase", ylabel="Signal")

    axs[1].bar(np.arange(6), _NP_VALS, negpos=True)
    axs[1].format(title="NegPos Bars", xlabel="Index", ylabel="Delta", gridminor=True)

    cut_cm = mp.Colormap("RdBu_r").cut(0.15)
    m = axs[2].contourf(GX, GY, _CUT_Z_OUT, levels=10, cmap=cut_cm, robust=True, symmetric=True)
    axs[2].colorbar(m, loc="r", length=0.75, drawedges=True, label="Cut RdBu_r")
    axs[2].format(title="Cut Cmap + DrawEdges")
    return fig.to_png()


# ---------------------------------------------------------------------------
# Pair 21: Regional LCC + Lakes + Labels, Pacific Robinson, Polar Sector & Taylor Q2
# ---------------------------------------------------------------------------
_GEO_LON = np.linspace(-180.0, 180.0, 48)
_GEO_LAT = np.linspace(-80.0, 80.0, 24)
_GLON, _GLAT = np.meshgrid(_GEO_LON, _GEO_LAT)
_GFIELD = np.cos(np.deg2rad(_GLAT)) * np.cos(np.deg2rad(_GLON - 180.0))
_PTH = np.linspace(0.0, np.pi, 60)
_PR = 1.0 + 0.6 * np.sin(2.0 * _PTH)


def _pair_21_uplt() -> bytes:
    fig, axs = uplt.subplots(
        nrows=2,
        ncols=2,
        refwidth=2.5,
        share=False,
        proj={1: "lcc", 2: "robin", 3: "polar", 4: "taylor"},
        proj_kw={1: {"lon_0": -95.0, "lat_0": 40.0}, 2: {"lon_0": 180.0}, 4: {"quadrant": 2}},
    )
    axs[0, 0].format(
        lonlim=(-130.0, -60.0), latlim=(20.0, 60.0),
        labels=True, lakes=True, coast=True, borders=True, rivers=True,
        title="Regional LCC + Lakes + Labels",
    )
    m = axs[0, 1].contourf(_GEO_LON, _GEO_LAT, _GFIELD, levels=10, cmap="thermal")
    axs[0, 1].colorbar(m, loc="r", label="SST")
    axs[0, 1].format(coast=True, borders=True, labels=True, lonlines=60, latlines=30, title="Pacific Robinson (lon0=180)")
    axs[1, 0].plot(_PTH, _PR, lw=2.0)
    axs[1, 0].format(theta0="N", thetadir=-1, thetalim=(0, 180), rlabelpos=45, title="Polar Compass Sector")
    axs[1, 1].scatter_corr([0.92, 0.7, 0.3, -0.45, -0.82], [1.05, 0.85, 1.25, 0.9, 1.15])
    axs[1, 1].format(quadrant=2, corrlabel="Correlation", title="Taylor Q2")
    return _save_uplt(fig)


def _pair_21_mp() -> bytes:
    fig, axs = mp.subplots(
        nrows=2,
        ncols=2,
        refwidth=2.5,
        share=False,
        proj={1: "lcc", 2: "robin", 3: "polar", 4: "taylor"},
        proj_kw={1: {"center_lon": -95.0, "center_lat": 40.0}, 2: {"center_lon": 180.0}, 4: {"quadrant": 2}},
        dpi=DPI,
    )
    axs[0, 0].format(
        lonlim=(-130.0, -60.0), latlim=(20.0, 60.0),
        labels=True, lakes=True, coast=True, borders=True, rivers=True,
        title="Regional LCC + Lakes + Labels",
    )
    axs[0, 1].contourf(_GEO_LON, _GEO_LAT, _GFIELD, levels=10, cmap="thermal", colorbar="r", colorbar_kw={"label": "SST"})
    axs[0, 1].format(coast=True, borders=True, labels=True, lonlines=60.0, latlines=30.0, title="Pacific Robinson (lon0=180)")
    axs[1, 0].plot(_PTH, _PR, lw=2.0)
    axs[1, 0].format(theta0="N", thetadir=-1, thetalim=(0.0, 180.0), rlabelpos=45.0, title="Polar Compass Sector")
    axs[1, 1].scatter_corr([0.92, 0.7, 0.3, -0.45, -0.82], [1.05, 0.85, 1.25, 0.9, 1.15])
    axs[1, 1].format(quadrant=2, corrlabel="Correlation", title="Taylor Q2")
    return fig.to_png()


# ---------------------------------------------------------------------------
# Pair 22: Deep Plot Types — RK12 Curved Quiver, Nested Treemap & SHAP Beeswarm
# ---------------------------------------------------------------------------
_CQ_G = np.linspace(-2.5, 2.5, 25)
_CQ_X, _CQ_Y = np.meshgrid(_CQ_G, _CQ_G)
_CQ_U = -_CQ_Y - 0.18 * _CQ_X
_CQ_V = _CQ_X - 0.18 * _CQ_Y
_CQ_SPD = np.hypot(_CQ_U, _CQ_V)
_SHAP_RNG = np.random.default_rng(7)
_SHAP_V = np.column_stack([
    _SHAP_RNG.normal(0.4, 0.6, 80),
    _SHAP_RNG.normal(-0.3, 0.5, 80),
    _SHAP_RNG.normal(0.1, 0.4, 80),
    _SHAP_RNG.normal(-0.1, 0.3, 80),
])
_SHAP_F = np.clip(_SHAP_V * 0.8 + _SHAP_RNG.normal(0.0, 0.5, _SHAP_V.shape), -2.0, 2.0)


def _pair_22_uplt() -> bytes:
    fig, axs = uplt.subplots(ncols=3, refwidth=2.3, share=False)
    m = axs[0].curved_quiver(_CQ_G, _CQ_G, _CQ_U, _CQ_V, grains=11, scale=0.85, color=_CQ_SPD, cmap="thermal")
    axs[0].colorbar(m.lines, loc="r", label="|v|")
    axs[0].format(title="Curved Quiver (thermal)", xlabel="x", ylabel="y")

    tree = {"Rust Core": {"Layout": 28, "WGPU": 34, "Geo": 22}, "Exports": {"SVG": 18, "PDF": 16, "WASM": 14}}
    axs[1].treemap(tree)
    axs[1].format(title="Hierarchical Treemap")

    axs[2].beeswarm(_SHAP_V, feature_values=_SHAP_F, cmap="roma_r", colorbar="r")
    axs[2].format(yticks=np.arange(4), yticklabels=["Temp", "Press", "Humid", "Wind"], title="SHAP Beeswarm (roma_r)", xlabel="Impact")
    return _save_uplt(fig)


def _pair_22_mp() -> bytes:
    fig, axs = mp.subplots(ncols=3, refwidth=2.3, share=False, dpi=DPI)
    axs[0].curved_quiver(_CQ_G, _CQ_G, _CQ_U, _CQ_V, grains=11, scale=0.85, color=_CQ_SPD, cmap="thermal", colorbar="r", colorbar_kw={"label": "|v|"})
    axs[0].format(title="Curved Quiver (thermal)", xlabel="x", ylabel="y")

    tree = {"Rust Core": {"Layout": 28, "WGPU": 34, "Geo": 22}, "Exports": {"SVG": 18, "PDF": 16, "WASM": 14}}
    axs[1].treemap(tree, group_pad=0.025, group_labels=True)
    axs[1].format(title="Hierarchical Treemap")

    axs[2].beeswarm(_SHAP_V, labels=["Temp", "Press", "Humid", "Wind"], feature_values=_SHAP_F, cmap="roma_r", colorbar="r")
    axs[2].format(title="SHAP Beeswarm (roma_r)", xlabel="Impact")
    return fig.to_png()


PAIRS = [
    ("01_shared_grid_abc", "2×2 Grid, ABC Labels & Outer Guides", "Layout & Guides",
     "Multi-panel grid with rtitle, abc='(a)', outer spanning colorbar (extend='both'), and bottom figure legend.",
     _pair_01_uplt, _pair_01_mp),
    ("02_integer_mosaic", "Integer Mosaic Subplots", "Layout & Guides",
     "UltraPlot integer mosaic [[1, 1, 2], [3, 4, 2]] with colspan=2, rowspan=2, ltitle/rtitle, and extended colorbar.",
     _pair_02_uplt, _pair_02_mp),
    ("03_panels_and_twins", "Marginal Panels & Twin Y (alty)", "Layout & Guides",
     "Top & right marginal histogram panels (ax.panel) alongside an independent right-hand twin axis (ax.alty).",
     _pair_03_uplt, _pair_03_mp),
    ("04_inset_zoom", "Inset Axes with Zoom Connectors", "Layout & Guides",
     "Embedded fractional inset axes (ax.inset(..., zoom=True)) with automatic zoom bounding box & connectors.",
     _pair_04_uplt, _pair_04_mp),
    ("05_statistical_suite", "Grouped Bars, Boxplot & Violinplot", "1D & Stats",
     "Side-by-side statistical distributions: dodged bars with errorbars, boxplots with whiskers, and KDE violins.",
     _pair_05_uplt, _pair_05_mp),
    ("06_raincloud", "Raincloud Distribution Plot", "Specialized",
     "4-group raincloud (half-KDE density cloud + boxplot + jittered points), including a bimodal distribution.",
     _pair_06_uplt, _pair_06_mp),
    ("07_sankey", "Sankey Energy Flow Diagram", "Specialized",
     "Multi-stage flow network rendered with smooth cubic-Bezier ribbons and proportional node bars.",
     _pair_07_uplt, _pair_07_mp),
    ("08_treemap", "Squarified Proportional Treemap", "Specialized",
     "Bruls–Huizing–van Wijk squarified treemap with area conservation, padding, and WCAG-contrasting labels.",
     _pair_08_uplt, _pair_08_mp),
    ("09_heatmap_parametric", "Annotated Heatmap & Parametric Curve", "2D & Fields",
     "Diverging RdBu correlation heatmap with value annotations + color-graded parametric Archimedean spiral.",
     _pair_09_uplt, _pair_09_mp),
    ("10_contour_streamplot", "Contourf, Quiver & Streamplot", "2D & Fields",
     "Filled contours overlaid with vector arrows (quiver) and Runge-Kutta streamlines (streamplot).",
     _pair_10_uplt, _pair_10_mp),
    ("11_polar_projection", "Polar Projection", "Projections & Astro",
     "Native polar coordinate grid with harmonic roses and legend.",
     _pair_11_uplt, _pair_11_mp),
    ("12_taylor_diagram", "Taylor Diagram (Q1)", "Projections & Astro",
     "Native Rust TaylorAxes with correlation spokes, concentric std circles, RMSD contours, and scatter_corr.",
     _pair_12_uplt, _pair_12_mp),
    ("13_geo_projections", "4-Projection Earth Map Gallery", "Projections & Astro",
     "Robinson, Hammer, Orthographic, and North Polar Stereographic with coastlines, country borders, and flight track.",
     _pair_13_uplt, _pair_13_mp),
    ("14_astro_wcs_fits", "FITS WCS Astronomy + SIP + Galactic Overlay", "Projections & Astro",
     "18°-rotated Sgr A* FITS WCS with SIP distortion, white ICRS grid, cyan Galactic overlay, world-coord stars, beam & scalebar.",
     _pair_14_uplt, _pair_14_mp),
    ("15_inset_colorbars", "Inset Colorbars (loc='ul' & loc='lr')", "Layout & Guides",
     "UltraPlot-style corner inset colorbars inside the plot box with translucent backing frame, extend caps, and label.",
     _pair_15_uplt, _pair_15_mp),
    ("16_beeswarm_ridgeline_lollipop", "Lollipop, Beeswarm & Ridgeline", "1D & Stats",
     "Statistical distribution trio: lollipop stems, non-overlapping beeswarm scatter, and stacked KDE ridgeline joyplot.",
     _pair_16_uplt, _pair_16_mp),
    ("17_chord_legends_scales", "Chord Diagram, CatLegend & Native Scales", "Specialized",
     "Circular chord flow diagram, semantic categorical legend (catlegend), and native logit + power axis scales.",
     _pair_17_uplt, _pair_17_mp),
    ("18_extended_geo_20proj", "Extended Earth Projections (Kav7, WinTri, NPLAEA, NPAEQD)", "Projections & Astro",
     "4 of the 30 native Rust Earth projections (+ 3D globe).",
     _pair_18_uplt, _pair_18_mp),
    ("19_nature_minimal_discrete", "Custom Theme (nature_minimal) & Discrete Colorbar", "Layout & Guides",
     "Side-by-side comparison of the 2-spine nature_minimal custom theme and automatic discrete stepped contourf colorbar.",
     _pair_19_uplt, _pair_19_mp),
    ("20_ensemble_negpos_cutcmap", "Ensemble 1σ/2σ, NegPos Bars & Custom Cut Cmap", "1D & Stats",
     "2D column ensemble reduction (means+shadestds+fadestds), real minor gridlines, split-sign bars, and RdBu_r.cut(0.15) with outer length=0.75 & drawedges=True.",
     _pair_20_uplt, _pair_20_mp),
    ("21_regional_geo_polar_taylor", "Regional LCC + Lakes, Pacific Robinson, Polar Sector & Taylor Q2", "Projections & Astro",
     "Regional Lambert Conformal with lakes & lat/lon labels, Pacific-centered Robinson with cmOcean thermal contourf, Polar compass sector (N, CW), and Taylor Q2.",
     _pair_21_uplt, _pair_21_mp),
    ("22_deep_plots_curved_quiver_shap", "RK12 Curved Quiver, Nested Treemap & SHAP Beeswarm", "Specialized",
     "Adaptive RK12 curved quiver (cmOcean thermal), hierarchical nested treemap, and SHAP-style feature-colored beeswarm (Crameri roma_r).",
     _pair_22_uplt, _pair_22_mp),
]


def build_html(records: list[dict], img_prefix: str) -> str:
    total_up = sum(r["uplt_ms"] for r in records)
    total_mp = sum(r["mp_ms"] for r in records)
    geomean = math.exp(sum(math.log(r["speedup"]) for r in records) / len(records))
    cats = ["All"] + list(dict.fromkeys(r["category"] for r in records))

    cat_buttons = "\n".join(
        f'<button class="pill{" active" if c == "All" else ""}" data-cat="{html.escape(c)}">{html.escape(c)}</button>'
        for c in cats
    )

    cards_html = []
    for r in records:
        slug = r["slug"]
        u_img = f"{img_prefix}{slug}_ultraplot.png"
        m_img = f"{img_prefix}{slug}_plotato.png"
        cards_html.append(f"""
    <article class="card" data-cat="{html.escape(r['category'])}">
      <div class="card-head">
        <div>
          <div class="title-row">
            <h2>{html.escape(r['title'])}</h2>
            <span class="badge cat">{html.escape(r['category'])}</span>
          </div>
          <p class="desc">{html.escape(r['description'])}</p>
        </div>
        <div class="metrics">
          <span class="badge up">UltraPlot: {r['uplt_ms']:.1f} ms</span>
          <span class="badge mp">Plotato: {r['mp_ms']:.1f} ms</span>
          <span class="badge fast">{r['speedup']:.1f}× faster</span>
        </div>
      </div>
      <div class="pair">
        <figure class="pane">
          <figcaption><span>UltraPlot 2.7</span><span class="dim">Python / Matplotlib ({r['uplt_ms']:.1f} ms)</span></figcaption>
          <img src="{u_img}" alt="UltraPlot — {html.escape(r['title'])}" loading="lazy" onclick="openLightbox(this.src, this.alt)" />
        </figure>
        <figure class="pane">
          <figcaption><span>Plotato v0.3</span><span class="dim accent">Native Rust ({r['mp_ms']:.1f} ms)</span></figcaption>
          <img src="{m_img}" alt="Plotato — {html.escape(r['title'])}" loading="lazy" onclick="openLightbox(this.src, this.alt)" />
        </figure>
      </div>
    </article>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>UltraPlot 2.7 vs Plotato v0.3 — Side-by-Side Parity Gallery</title>
<style>
  :root {{
    --bg: #f6f7f9;
    --surface: #ffffff;
    --surface-2: #f0f2f6;
    --border: #e1e5ee;
    --text: #161922;
    --muted: #5a6475;
    --accent: #1a6dd4;
    --green-bg: #e7f6ec;
    --green-fg: #137333;
    --blue-bg: #e8f0fe;
    --blue-fg: #1967d2;
    --gray-bg: #eceff4;
    --gray-fg: #475467;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0e1117;
      --surface: #161b22;
      --surface-2: #1f2632;
      --border: #2b3342;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --green-bg: #122d1d;
      --green-fg: #56d364;
      --blue-bg: #132540;
      --blue-fg: #79c0ff;
      --gray-bg: #21262d;
      --gray-fg: #adbac7;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 16px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.4;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 14px;
  }}
  header h1 {{ margin: 0 0 4px; font-size: 20px; }}
  header p {{ margin: 0; color: var(--muted); font-size: 13px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin-top: 14px;
  }}
  .kpi {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .kpi .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
  .kpi .val.fast {{ color: var(--green-fg); }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 14px;
  }}
  .pill {{
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 999px;
    padding: 6px 13px;
    font-size: 12.5px;
    cursor: pointer;
    font-weight: 500;
  }}
  .pill.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px 16px;
    margin-bottom: 14px;
  }}
  .card.hidden {{ display: none; }}
  .card-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .title-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .card-head h2 {{ margin: 0; font-size: 15.5px; }}
  .desc {{ margin: 3px 0 0; font-size: 12.5px; color: var(--muted); }}
  .metrics {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .badge {{
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .badge.cat {{ background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }}
  .badge.up {{ background: var(--gray-bg); color: var(--gray-fg); }}
  .badge.mp {{ background: var(--blue-bg); color: var(--blue-fg); }}
  .badge.fast {{ background: var(--green-bg); color: var(--green-fg); }}
  .pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  @media (max-width: 780px) {{
    .pair {{ grid-template-columns: 1fr; }}
  }}
  .pane {{
    margin: 0;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
    display: flex;
    flex-direction: column;
  }}
  .pane figcaption {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 6px;
    padding: 0 2px;
  }}
  .pane figcaption .dim {{ color: var(--muted); font-weight: 500; }}
  .pane figcaption .accent {{ color: var(--accent); }}
  .pane img {{
    width: 100%;
    height: auto;
    border-radius: 6px;
    background: #ffffff;
    cursor: zoom-in;
    object-fit: contain;
    margin: auto 0;
  }}
  #lightbox {{
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.82);
    display: none;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    padding: 20px;
    z-index: 999;
    cursor: zoom-out;
  }}
  #lightbox.open {{ display: flex; }}
  #lightbox img {{
    max-width: 96vw;
    max-height: 86vh;
    background: #ffffff;
    border-radius: 8px;
    padding: 6px;
  }}
  #lightbox p {{ color: #ffffff; margin: 10px 0 0; font-size: 13px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>UltraPlot 2.7 vs Plotato v0.3 — Side-by-Side Test Figure Gallery</h1>
    <p>14 paired test figures rendered at {DPI} DPI on the exact same data. Click any figure to zoom full-screen.</p>
    <div class="kpi-row">
      <div class="kpi"><div class="label">Test Pairs</div><div class="val">{len(records)} / {len(records)}</div></div>
      <div class="kpi"><div class="label">Total UltraPlot Time</div><div class="val">{total_up:.0f} ms</div></div>
      <div class="kpi"><div class="label">Total Plotato Time</div><div class="val">{total_mp:.0f} ms</div></div>
      <div class="kpi"><div class="label">Total Suite Speedup</div><div class="val fast">{total_up / total_mp:.1f}×</div></div>
      <div class="kpi"><div class="label">Geomean Speedup</div><div class="val fast">{geomean:.1f}×</div></div>
    </div>
  </header>

  <div class="toolbar">
    {cat_buttons}
  </div>

  {''.join(cards_html)}
</div>

<div id="lightbox" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" alt="" />
  <p id="lb-cap"></p>
</div>

<script>
  document.querySelectorAll('.pill').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('.pill').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const cat = btn.dataset.cat;
      document.querySelectorAll('.card').forEach(card => {{
        card.classList.toggle('hidden', cat !== 'All' && card.dataset.cat !== cat);
      }});
    }});
  }});
  function openLightbox(src, alt) {{
    document.getElementById('lb-img').src = src;
    document.getElementById('lb-cap').textContent = alt;
    document.getElementById('lightbox').classList.add('open');
  }}
  document.addEventListener('keydown', e => {{
    if (e.key === 'Escape') document.getElementById('lightbox').classList.remove('open');
  }});
</script>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SCRATCH_DIR is not None and SCRATCH_DIR.exists() and SCRATCH_IMG_DIR is not None:
        SCRATCH_IMG_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for slug, title, cat, desc, fn_up, fn_mp in PAIRS:
        up_bytes, up_ms = _bench_and_render(fn_up, repeats=2)
        mp_bytes, mp_ms = _bench_and_render(fn_mp, repeats=3)
        speedup = up_ms / mp_ms

        (OUT_DIR / f"{slug}_ultraplot.png").write_bytes(up_bytes)
        (OUT_DIR / f"{slug}_plotato.png").write_bytes(mp_bytes)
        if SCRATCH_DIR is not None and SCRATCH_DIR.exists() and SCRATCH_IMG_DIR is not None:
            (SCRATCH_IMG_DIR / f"{slug}_ultraplot.png").write_bytes(up_bytes)
            (SCRATCH_IMG_DIR / f"{slug}_plotato.png").write_bytes(mp_bytes)

        records.append({
            "slug": slug,
            "title": title,
            "category": cat,
            "description": desc,
            "uplt_ms": round(up_ms, 2),
            "mp_ms": round(mp_ms, 2),
            "speedup": round(speedup, 1),
        })
        print(f"[{slug}] UltraPlot: {up_ms:7.1f} ms | Plotato: {mp_ms:6.2f} ms | Speedup: {speedup:5.1f}x")

    (OUT_DIR / "metrics.json").write_text(json.dumps(records, indent=2))
    (OUT_DIR / "index.html").write_text(build_html(records, img_prefix=""))
    if SCRATCH_DIR is not None and SCRATCH_DIR.exists():
        (SCRATCH_DIR / "ultraplot_vs_plotato_gallery.html").write_text(
            build_html(records, img_prefix="parity_gallery/")
        )
    print(f"Done! Rendered {len(records)} pairs into {OUT_DIR}")


if __name__ == "__main__":
    main()
