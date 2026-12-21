#!/usr/bin/env python3
"""Generate two self-contained, collision-free Plotato interactive HTML embeds.

Outputs:
  - website/src/data/embeds/volcano_embed.html
  - website/src/data/embeds/signal_embed.html

Verifies:
  - Both fragments use fig.to_embed_html() natively.
  - Zero duplicate DOM or SVG element IDs across both embeds on the same page.
  - Zero external CDN script, stylesheet, or image URLs.
"""

from __future__ import annotations

import datetime as dt
import re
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

OUT_DIR = REPO_ROOT / "website" / "src" / "data" / "embeds"

COPPER = "#e87d4b"
TEAL = "#5ec2b0"
AMBER = "#ebb35a"
SLATE = "#7a6d66"


def build_volcano_embed() -> str:
    rng = np.random.default_rng(2026)

    # Realistic differential expression profile with named landmark genes
    fc_ns = rng.normal(0.0, 0.72, 130)
    p_ns = 10.0 ** (-np.clip(0.32 * fc_ns**2 + rng.exponential(0.42, 130), 0.05, 1.28))

    fc_up = np.array([2.65, 2.28, 2.52, 1.96, 1.72, 1.54, 1.36, 1.22, 1.88, 2.12, 1.62, 1.41, 2.40, 1.82, 1.48, 1.18, 2.04, 1.68])
    p_up = np.array([2.4e-6, 9.5e-6, 3.8e-5, 1.2e-4, 4.1e-4, 1.1e-3, 3.2e-3, 9.8e-3, 6.2e-5, 2.1e-4, 7.8e-4, 2.4e-3, 1.4e-5, 3.1e-4, 1.9e-3, 1.8e-2, 5.4e-4, 4.5e-3])

    fc_dn = np.array([-2.72, -2.25, -2.48, -1.91, -1.68, -1.49, -1.32, -1.19, -1.78, -2.14, -1.56, -1.38, -2.36, -1.86, -1.44, -1.24, -1.98, -1.61])
    p_dn = np.array([3.6e-6, 1.2e-5, 5.2e-5, 1.5e-4, 4.9e-4, 1.4e-3, 4.1e-3, 1.1e-2, 8.8e-5, 2.7e-4, 9.5e-4, 2.9e-3, 1.9e-5, 3.8e-4, 2.2e-3, 2.1e-2, 6.9e-4, 5.2e-3])

    up_genes = [
        "MYC", "CCND1", "VEGFA", "CDK4", "MKI67", "AURKA", "BIRC5", "TOP2A",
        "PLK1", "E2F1", "FOXM1", "CDC20", "PCNA", "MCM2", "RFC4", "BUB1", "CCNB1", "CDK1",
    ]
    dn_genes = [
        "TP53", "CDKN1A", "PTEN", "BRCA1", "RB1", "BAX", "GADD45A", "ATM",
        "CHEK2", "MDM2", "CDKN2A", "APC", "SMAD4", "NF1", "VHL", "LATS2", "BTG2", "SESN1",
    ]
    ns_genes = [f"LOC{1000 + i}" for i in range(len(fc_ns))]

    log2fc = np.concatenate([fc_ns, fc_up, fc_dn])
    pvalues = np.concatenate([p_ns, p_up, p_dn])
    labels = ns_genes + up_genes + dn_genes

    fig, ax = pt.subplots(figsize=(5.4, 3.7), theme="dark")
    ax.volcano(
        log2fc,
        pvalues,
        labels=labels,
        fc_thresh=1.0,
        p_thresh=0.05,
        top_n_labels=6,
        up_color=COPPER,
        down_color=TEAL,
        ns_color=SLATE,
        marker_size=24.0,
        ns_marker_size=13.0,
        alpha=0.92,
        ns_alpha=0.52,
        show_thresholds=True,
        label_fontsize=7.2,
        up_label="Up",
        down_label="Down",
        ns_label="NS",
        legend="uc",
    )
    ax.format(
        title="Differential expression (volcano)",
        xlabel="log2 fold change",
        ylabel="-log10(p-value)",
        xlim=(-3.5, 3.5),
        ylim=(-0.2, 6.6),
        grid=True,
    )
    return fig.to_embed_html()


def build_signal_embed() -> str:
    start = dt.date(2024, 1, 1)
    dates = [start + dt.timedelta(days=2 * i) for i in range(180)]
    t = np.linspace(0.0, 12.0, 180)
    s_core = 1.05 * np.sin(1.25 * t) * np.exp(-0.11 * t) + 0.12 * np.cos(3.4 * t)
    s_aux = 0.82 * np.cos(1.10 * t - 0.55) * np.exp(-0.08 * t) - 0.08 * np.sin(2.8 * t)
    s_ref = 0.52 * np.sin(0.85 * t + 0.9) * np.exp(-0.04 * t)

    fig, ax = pt.subplots(figsize=(5.4, 3.7), theme="dark")
    ax.plot(dates, s_core, color=COPPER, lw=2.1, label="Sensor A (core)")
    ax.plot(dates, s_aux, color=TEAL, lw=2.0, label="Sensor B (aux)")
    ax.plot(dates, s_ref, color=AMBER, lw=1.8, ls="--", label="Reference model")
    ax.legend(loc="ur", frameon=True)
    ax.format(
        title="DateTime telemetry (zoom for live ticks)",
        xlabel="Date (2024)",
        ylabel="Amplitude (mV)",
        xlocator=pt.DateLocator(count=4),
        xformatter="%b %Y",
        ylim=(-1.15, 1.35),
        grid=True,
    )
    return fig.to_embed_html()


def build_smart_defaults_svg() -> str:
    fig, axs = pt.subplots(
        nrows=1,
        ncols=3,
        figsize=(10.2, 3.1),
        theme="dark",
        share=False,
        wspace=0.45,
    )

    # (a) Auto-contrast cell labels on viridis
    mat = np.array(
        [
            [0.95, 0.78, 0.42, 0.16],
            [0.78, 0.91, 0.61, 0.24],
            [0.42, 0.61, 0.88, 0.53],
            [0.16, 0.24, 0.53, 0.08],
        ]
    )
    axs[0].heatmap(
        mat,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        labels=True,
        labels_kw={"fmt": ".2f", "fontsize": 8.0},
    )
    axs[0].format(
        title="Auto-contrast labels",
        xticks=[0, 1, 2, 3],
        xticklabels=["T2m", "RH", "Wind", "SLP"],
        yticks=[0, 1, 2, 3],
        yticklabels=["T2m", "RH", "Wind", "SLP"],
        grid=False,
    )

    # (b) Tufte range frame (xbounds / ybounds)
    xs = np.linspace(0.6, 9.4, 18)
    ys = 0.85 * xs + 0.55 * np.sin(xs) + 0.6
    inside = (xs >= 2.0) & (xs <= 8.0) & (ys >= 1.8) & (ys <= 8.2)
    axs[1].plot(xs, ys, color="#9e9289", lw=1.4)
    axs[1].scatter(xs[inside], ys[inside], color=TEAL, s=26, label="In bounds")
    axs[1].scatter(xs[~inside], ys[~inside], color=COPPER, s=30, marker="D", label="Visible outside")
    axs[1].format(
        title="Tufte xbounds / ybounds",
        xlabel="x [spine: 2..8]",
        ylabel="y [spine: 2..8]",
        xbounds=(2.0, 8.0),
        ybounds=(2.0, 8.0),
        spines=("bottom", "left"),
        grid=False,
    )

    # (c) Cyclic _s colormap shift (twilight vs twilight_s)
    phi = np.linspace(-np.pi, np.pi, 96)
    yy = np.linspace(0.0, 1.0, 12)
    pp, _ = np.meshgrid(phi, yy)
    axs[2].pcolormesh(phi, np.linspace(0.55, 1.0, 12), pp, cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axs[2].pcolormesh(phi, np.linspace(0.0, 0.45, 12), pp, cmap="twilight_s", vmin=-np.pi, vmax=np.pi)
    axs[2].format(
        title="Cyclic twilight vs twilight_s",
        xlabel="Phase (rad)",
        xticks=[-np.pi, 0.0, np.pi],
        xticklabels=["-π", "0", "+π"],
        yticks=[0.225, 0.775],
        yticklabels=["twilight_s", "twilight"],
        grid=False,
    )

    svg = fig.to_svg()
    ET.fromstring(svg)
    return svg


def verify_embeds(embeds: dict[str, str]) -> None:
    id_re = re.compile(r'\bid="([^"]+)"')
    ext_re = re.compile(r'(?:src|href)\s*=\s*["\']https?://|@import\s+url\(\s*["\']?https?://', re.IGNORECASE)

    all_ids: dict[str, str] = {}
    for name, html in embeds.items():
        if ext_re.search(html):
            raise ValueError(f"{name} contains an external URL reference")
        found_ids = id_re.findall(html)
        if not found_ids:
            raise ValueError(f"{name} has no scoped DOM/SVG IDs")
        # Check for duplicates within the same embed
        if len(found_ids) != len(set(found_ids)):
            dups = sorted({x for x in found_ids if found_ids.count(x) > 1})
            raise ValueError(f"{name} has duplicate internal IDs: {dups[:10]}")
        # Check for collisions across embeds
        for el_id in found_ids:
            if el_id in all_ids:
                raise ValueError(
                    f"ID collision between {all_ids[el_id]} and {name}: id={el_id!r}"
                )
            all_ids[el_id] = name
        print(f"  [ok] {name}: {len(html):,} bytes, {len(found_ids)} unique scoped IDs, 0 external requests")
    print(f"Verified {len(all_ids)} total IDs across {len(embeds)} embeds with 0 collisions.")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    embeds = {
        "volcano_embed.html": build_volcano_embed(),
        "signal_embed.html": build_signal_embed(),
    }
    verify_embeds(embeds)
    for fname, html in embeds.items():
        (OUT_DIR / fname).write_text(html, encoding="utf-8")

    plate_path = REPO_ROOT / "website" / "public" / "generated" / "smart_defaults_plate.svg"
    plate_svg = build_smart_defaults_svg()
    plate_path.write_text(plate_svg, encoding="utf-8")
    print(f"  [ok] {plate_path.name}: {len(plate_svg):,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
