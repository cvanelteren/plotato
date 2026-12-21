#!/usr/bin/env python3
"""Generate crisp, high-contrast dark-stage SVG mini-icons for Plotato's scientific APIs.

All SVGs use viewBox="0 0 172.80 129.60" (4:3), transparent canvas, and Plotato's
dark-espresso-safe palette (teal #5ec2b0, copper #e87d4b, amber #ebb35a, sky #8ab4f8,
rose #e0829d, ivory #faf4ec, subtle frame #7a6860).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "public" / "generated" / "plot_types"

TEAL = "#5ec2b0"
COPPER = "#e87d4b"
AMBER = "#ebb35a"
SKY = "#8ab4f8"
ROSE = "#e0829d"
SAGE = "#9ec165"
IVORY = "#faf4ec"
MIST = "#d8c8b8"
FRAME = "#7a6860"


def wrap(body: str, frame: bool = True) -> str:
    border = ""
    if frame:
        border = (
            f'<rect x="4.50" y="4.50" width="163.80" height="120.60" '
            f'fill="none" stroke="{FRAME}" stroke-opacity="0.52" stroke-width="0.65"/>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="172.80pt" height="129.60pt" '
        'viewBox="0 0 172.80 129.60">\n'
        '<g font-family="TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif">\n'
        f"{body}\n"
        f"{border}\n"
        "</g>\n"
        "</svg>\n"
    )


def svg_stereonet() -> str:
    return wrap(
        f"""
<circle cx="86.4" cy="64.8" r="50" fill="none" stroke="{MIST}" stroke-width="1.5"/>
<line x1="86.4" y1="14.8" x2="86.4" y2="114.8" stroke="{FRAME}" stroke-width="0.8" stroke-opacity="0.65"/>
<line x1="36.4" y1="64.8" x2="136.4" y2="64.8" stroke="{FRAME}" stroke-width="0.8" stroke-opacity="0.65"/>
<path d="M 86.4 14.8 Q 116 64.8 86.4 114.8" fill="none" stroke="{TEAL}" stroke-width="2.0"/>
<path d="M 54 26 Q 108 46 122 100" fill="none" stroke="{AMBER}" stroke-width="1.8"/>
<circle cx="58" cy="78" r="3.4" fill="{COPPER}"/>
<circle cx="104" cy="40" r="11" fill="none" stroke="{COPPER}" stroke-width="1.4" stroke-dasharray="3.2 2.2"/>
<text x="86.4" y="10.5" font-size="7.5" fill="{IVORY}" text-anchor="middle">N</text>
""",
        frame=False,
    )


def svg_smith() -> str:
    return wrap(
        f"""
<circle cx="86.4" cy="64.8" r="50" fill="none" stroke="{MIST}" stroke-width="1.5"/>
<line x1="36.4" y1="64.8" x2="136.4" y2="64.8" stroke="{FRAME}" stroke-width="0.9"/>
<circle cx="104" cy="64.8" r="32.4" fill="none" stroke="{FRAME}" stroke-width="0.9"/>
<circle cx="116" cy="64.8" r="20.4" fill="none" stroke="{FRAME}" stroke-width="0.9"/>
<circle cx="86.4" cy="64.8" r="22" fill="none" stroke="{TEAL}" stroke-width="1.3" stroke-dasharray="3.2 2.2"/>
<path d="M 55 88 Q 88 86 114 42" fill="none" stroke="{COPPER}" stroke-width="2.4" stroke-linecap="round"/>
<circle cx="55" cy="88" r="3.0" fill="{AMBER}"/>
<circle cx="114" cy="42" r="3.2" fill="{COPPER}"/>
""",
        frame=False,
    )


def svg_skewt() -> str:
    lines = []
    for y in (24, 48, 72, 96):
        lines.append(f'<line x1="12" y1="{y}" x2="160" y2="{y}" stroke="{FRAME}" stroke-width="0.7" stroke-opacity="0.55"/>')
    for x0 in (10, 42, 74, 106):
        lines.append(f'<line x1="{x0}" y1="118" x2="{x0 + 54}" y2="12" stroke="{FRAME}" stroke-width="0.8" stroke-opacity="0.65"/>')
    lines.append(f'<polygon points="104,110 92,82 78,52 60,22 72,22 96,52 110,82 118,110" fill="{COPPER}" fill-opacity="0.22"/>')
    lines.append(f'<polyline points="118,110 106,82 90,52 72,22" fill="none" stroke="{COPPER}" stroke-width="2.2" stroke-linecap="round"/>')
    lines.append(f'<polyline points="92,110 82,82 64,52 44,22" fill="none" stroke="{TEAL}" stroke-width="2.1" stroke-linecap="round"/>')
    lines.append(f'<polyline points="118,110 102,82 88,52 64,22" fill="none" stroke="{AMBER}" stroke-width="1.4" stroke-dasharray="3.5 2.2"/>')
    return wrap("\n".join(lines))


def svg_poincare() -> str:
    return wrap(
        f"""
<circle cx="86.4" cy="64.8" r="50" fill="none" stroke="{MIST}" stroke-width="1.5"/>
<circle cx="86.4" cy="64.8" r="30" fill="none" stroke="{FRAME}" stroke-width="0.9" stroke-dasharray="3 2"/>
<path d="M 46 38 Q 86.4 68 126.8 38" fill="none" stroke="{TEAL}" stroke-width="1.9"/>
<path d="M 46 92 Q 86.4 62 126.8 92" fill="none" stroke="{TEAL}" stroke-width="1.9"/>
<path d="M 62 110 Q 86.4 64.8 62 20" fill="none" stroke="{SKY}" stroke-width="1.6"/>
<path d="M 110.8 110 Q 86.4 64.8 110.8 20" fill="none" stroke="{AMBER}" stroke-width="1.6"/>
<circle cx="86.4" cy="64.8" r="4.2" fill="{IVORY}"/>
<circle cx="64" cy="48" r="3.1" fill="{COPPER}"/>
<circle cx="108" cy="48" r="3.1" fill="{COPPER}"/>
<circle cx="64" cy="82" r="3.1" fill="{AMBER}"/>
<circle cx="108" cy="82" r="3.1" fill="{AMBER}"/>
""",
        frame=False,
    )


def svg_quaternary() -> str:
    return wrap(
        f"""
<polygon points="86.4,14 26,108 146.8,108" fill="none" stroke="{MIST}" stroke-width="1.6" stroke-linejoin="round"/>
<line x1="86.4" y1="14" x2="104" y2="78" stroke="{FRAME}" stroke-width="1.1" stroke-dasharray="3.5 2.5"/>
<line x1="26" y1="108" x2="104" y2="78" stroke="{FRAME}" stroke-width="1.1" stroke-dasharray="3.5 2.5"/>
<line x1="146.8" y1="108" x2="104" y2="78" stroke="{FRAME}" stroke-width="1.1" stroke-dasharray="3.5 2.5"/>
<polyline points="62,88 86,68 112,84" fill="none" stroke="{COPPER}" stroke-width="2.0" stroke-linecap="round"/>
<circle cx="62" cy="88" r="3.4" fill="{TEAL}"/>
<circle cx="86" cy="68" r="3.8" fill="{AMBER}"/>
<circle cx="112" cy="84" r="3.4" fill="{SKY}"/>
<circle cx="78" cy="82" r="3.0" fill="{ROSE}"/>
""",
        frame=False,
    )


def svg_broken_axes() -> str:
    return wrap(
        f"""
<polyline points="16,18 16,108 76,108" fill="none" stroke="{MIST}" stroke-width="1.5"/>
<polyline points="96,108 156,108 156,18" fill="none" stroke="{MIST}" stroke-width="1.5"/>
<line x1="72" y1="114" x2="80" y2="102" stroke="{AMBER}" stroke-width="1.8"/>
<line x1="92" y1="114" x2="100" y2="102" stroke="{AMBER}" stroke-width="1.8"/>
<path d="M 20 96 Q 48 26 74 92" fill="none" stroke="{TEAL}" stroke-width="2.3" stroke-linecap="round"/>
<path d="M 98 94 Q 124 22 152 94" fill="none" stroke="{COPPER}" stroke-width="2.3" stroke-linecap="round"/>
""",
        frame=False,
    )


def svg_energy_diagram() -> str:
    return wrap(
        f"""
<path d="M 20 84 C 44 84, 52 24, 72 24 C 92 24, 102 66, 118 66 C 130 66, 136 96, 154 96" fill="none" stroke="{COPPER}" stroke-width="2.0" stroke-dasharray="4 2.5"/>
<path d="M 20 84 C 42 84, 50 48, 72 48 C 94 48, 102 74, 118 74 C 130 74, 136 96, 154 96" fill="none" stroke="{TEAL}" stroke-width="2.4"/>
<line x1="12" y1="84" x2="32" y2="84" stroke="{IVORY}" stroke-width="2.8" stroke-linecap="round"/>
<line x1="62" y1="24" x2="82" y2="24" stroke="{COPPER}" stroke-width="2.8" stroke-linecap="round"/>
<line x1="62" y1="48" x2="82" y2="48" stroke="{TEAL}" stroke-width="2.8" stroke-linecap="round"/>
<line x1="142" y1="96" x2="162" y2="96" stroke="{IVORY}" stroke-width="2.8" stroke-linecap="round"/>
<line x1="88" y1="26" x2="88" y2="46" stroke="{AMBER}" stroke-width="1.6"/>
"""
    )


def svg_nmr_spectrum() -> str:
    return wrap(
        f"""
<polyline points="10,104 30,104 34,42 38,104 42,66 46,104 72,104 76,20 80,104 84,54 88,104 122,104 126,64 130,30 134,64 138,104 162,104" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linejoin="round"/>
<path d="M 28 96 L 36 96 L 44 68 L 54 68" fill="none" stroke="{AMBER}" stroke-width="1.5"/>
<path d="M 70 96 L 78 96 L 86 52 L 96 52" fill="none" stroke="{AMBER}" stroke-width="1.5"/>
<path d="M 120 96 L 130 96 L 136 60 L 148 60" fill="none" stroke="{AMBER}" stroke-width="1.5"/>
"""
    )


def svg_ir_spectrum() -> str:
    return wrap(
        f"""
<rect x="28" y="10" width="24" height="108" fill="{TEAL}" fill-opacity="0.16"/>
<rect x="92" y="10" width="18" height="108" fill="{COPPER}" fill-opacity="0.16"/>
<polyline points="10,24 28,24 38,78 48,24 64,24 72,56 80,24 94,24 101,106 108,24 122,24 128,88 134,36 142,74 150,26 162,24" fill="none" stroke="{SKY}" stroke-width="2.0" stroke-linejoin="round"/>
"""
    )


def svg_ms_mirror() -> str:
    top = [(28, 38), (52, 62), (76, 22), (104, 48), (132, 32), (150, 52)]
    bot = [(28, 92), (52, 74), (76, 108), (104, 84), (132, 98), (150, 78)]
    parts = [f'<line x1="10" y1="64.8" x2="162.8" y2="64.8" stroke="{MIST}" stroke-width="1.2"/>']
    for x, y in top:
        parts.append(f'<line x1="{x}" y1="64.8" x2="{x}" y2="{y}" stroke="{TEAL}" stroke-width="2.6" stroke-linecap="round"/>')
    for x, y in bot:
        parts.append(f'<line x1="{x}" y1="64.8" x2="{x}" y2="{y}" stroke="{COPPER}" stroke-width="2.6" stroke-linecap="round"/>')
    return wrap("\n".join(parts))


def svg_cyclic_voltammetry() -> str:
    return wrap(
        f"""
<line x1="12" y1="64.8" x2="160" y2="64.8" stroke="{FRAME}" stroke-width="0.9" stroke-dasharray="3 2"/>
<line x1="86.4" y1="12" x2="86.4" y2="118" stroke="{FRAME}" stroke-width="0.9" stroke-dasharray="3 2"/>
<path d="M 22 72 C 52 70, 68 62, 82 22 C 92 22, 108 52, 150 56 C 120 62, 104 72, 90 108 C 78 108, 62 78, 22 72" fill="none" stroke="{TEAL}" stroke-width="2.3" stroke-linejoin="round"/>
<circle cx="82" cy="22" r="3.4" fill="{COPPER}"/>
<circle cx="90" cy="108" r="3.4" fill="{AMBER}"/>
"""
    )


def svg_nyquist() -> str:
    return wrap(
        f"""
<path d="M 24 106 A 38 38 0 0 1 100 106" fill="none" stroke="{AMBER}" stroke-width="1.6" stroke-dasharray="4 2.5"/>
<path d="M 24 106 A 38 38 0 0 1 100 106 L 148 56" fill="none" stroke="{SKY}" stroke-width="2.2" stroke-linecap="round"/>
<circle cx="32" cy="84" r="3.0" fill="{TEAL}"/>
<circle cx="62" cy="68" r="3.0" fill="{TEAL}"/>
<circle cx="92" cy="84" r="3.0" fill="{TEAL}"/>
<circle cx="122" cy="82" r="3.0" fill="{COPPER}"/>
<circle cx="148" cy="56" r="3.0" fill="{COPPER}"/>
"""
    )


def svg_arrhenius() -> str:
    return wrap(
        f"""
<polygon points="20,26 152,102 152,114 20,38" fill="{TEAL}" fill-opacity="0.22"/>
<line x1="20" y1="32" x2="152" y2="108" stroke="{TEAL}" stroke-width="2.2" stroke-linecap="round"/>
<circle cx="32" cy="37" r="3.3" fill="{AMBER}"/>
<circle cx="60" cy="56" r="3.3" fill="{AMBER}"/>
<circle cx="88" cy="70" r="3.3" fill="{AMBER}"/>
<circle cx="118" cy="90" r="3.3" fill="{AMBER}"/>
<circle cx="144" cy="102" r="3.3" fill="{AMBER}"/>
"""
    )


def svg_molecule2d() -> str:
    # Stylized benzene + functional groups in high-contrast CPK dark-stage colors
    pts = []
    cx, cy, r = 74.0, 66.0, 32.0
    for k in range(6):
        a = math.radians(60 * k - 30)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return wrap(
        f"""
<polygon points="{poly}" fill="none" stroke="{IVORY}" stroke-width="2.2" stroke-linejoin="round"/>
<circle cx="{cx:.1f}" cy="{cy:.1f}" r="18" fill="none" stroke="{TEAL}" stroke-width="1.5" stroke-dasharray="4 2.5"/>
<line x1="{pts[0][0]:.1f}" y1="{pts[0][1]:.1f}" x2="132" y2="50" stroke="{IVORY}" stroke-width="2.2"/>
<line x1="132" y1="50" x2="148" y2="74" stroke="{COPPER}" stroke-width="2.4"/>
<line x1="{pts[4][0]:.1f}" y1="{pts[4][1]:.1f}" x2="74" y2="16" stroke="{SKY}" stroke-width="2.2"/>
<circle cx="148" cy="74" r="5.0" fill="{COPPER}"/>
<circle cx="74" cy="16" r="5.0" fill="{SKY}"/>
<circle cx="132" cy="50" r="3.4" fill="{AMBER}"/>
""",
        frame=False,
    )


def svg_kaplan_meier() -> str:
    return wrap(
        f"""
<polygon points="14,18 52,18 52,32 96,32 96,48 154,48 154,66 96,66 96,48 52,48 52,30 14,30" fill="{TEAL}" fill-opacity="0.22"/>
<polyline points="14,22 52,22 52,38 96,38 96,56 154,56" fill="none" stroke="{TEAL}" stroke-width="2.3"/>
<polyline points="14,22 40,22 40,52 78,52 78,84 118,84 118,106 154,106" fill="none" stroke="{COPPER}" stroke-width="2.3"/>
<line x1="14" y1="64" x2="154" y2="64" stroke="{AMBER}" stroke-width="1.1" stroke-dasharray="3.5 2.5"/>
"""
    )


def svg_dose_response() -> str:
    pts1, pts2 = [], []
    for i in range(45):
        t = i / 44.0
        x = 16 + t * 140
        y1 = 22 + 86 / (1 + math.exp(-(t - 0.42) * 12))
        y2 = 22 + 86 / (1 + math.exp(-(t - 0.66) * 11))
        pts1.append(f"{x:.1f},{y1:.1f}")
        pts2.append(f"{x:.1f},{y2:.1f}")
    return wrap(
        f"""
<polyline points="{' '.join(pts1)}" fill="none" stroke="{TEAL}" stroke-width="2.3"/>
<polyline points="{' '.join(pts2)}" fill="none" stroke="{ROSE}" stroke-width="2.3"/>
<line x1="74.8" y1="65" x2="74.8" y2="114" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="3 2"/>
<line x1="108.4" y1="65" x2="108.4" y2="114" stroke="{ROSE}" stroke-width="1.2" stroke-dasharray="3 2"/>
<circle cx="74.8" cy="65" r="3.4" fill="{AMBER}"/>
<circle cx="108.4" cy="65" r="3.4" fill="{AMBER}"/>
"""
    )


def svg_manhattan() -> str:
    dots = []
    # Chromosomal baseline bands + 3 sharp GWAS peaks
    peaks = [(42, 22), (92, 16), (138, 30)]
    for i in range(52):
        x = 12 + i * 2.95
        c = SKY if (i // 10) % 2 == 0 else TEAL
        y = 104 - (i * 19 % 24)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.9" fill="{c}" fill-opacity="0.88"/>')
    for px, py in peaks:
        for step in range(5):
            yy = py + step * 11
            dots.append(f'<circle cx="{px}" cy="{yy}" r="2.3" fill="{COPPER}"/>')
    dots.append(f'<line x1="10" y1="54" x2="162" y2="54" stroke="{ROSE}" stroke-width="1.2" stroke-dasharray="4 2.5"/>')
    return wrap("\n".join(dots))


def svg_dotplot() -> str:
    colors = [SKY, TEAL, AMBER, COPPER, ROSE]
    radii = [
        [8.5, 4.0, 2.5, 5.0, 3.0],
        [3.2, 8.8, 6.8, 3.5, 2.8],
        [2.8, 3.5, 4.2, 9.0, 6.2],
        [4.5, 2.8, 7.6, 3.4, 8.6],
    ]
    dots = []
    for r_i, row in enumerate(radii):
        for c_i, rad in enumerate(row):
            x = 26 + c_i * 30
            y = 24 + r_i * 27
            col = colors[(c_i + r_i) % len(colors)] if rad > 6 else MIST
            dots.append(f'<circle cx="{x}" cy="{y}" r="{rad:.1f}" fill="{col}" fill-opacity="0.9"/>')
    return wrap("\n".join(dots))


def svg_upset() -> str:
    bars = [42, 34, 26, 20, 14]
    parts = []
    for i, h in enumerate(bars):
        x = 56 + i * 21
        parts.append(f'<rect x="{x - 6}" y="{58 - h}" width="12" height="{h}" rx="1.5" fill="{TEAL}"/>')
    # Set size bars on left
    for r_i, w in enumerate((30, 22, 26)):
        y = 74 + r_i * 15
        parts.append(f'<rect x="{42 - w}" y="{y - 4}" width="{w}" height="8" rx="1.5" fill="{AMBER}"/>')
    # Matrix dots and vertical connectors
    combos = [(0, 1, 2), (0, 1), (1, 2), (0, 2), (2,)]
    for i, comb in enumerate(combos):
        x = 56 + i * 21
        if len(comb) > 1:
            parts.append(f'<line x1="{x}" y1="{74 + min(comb) * 15}" x2="{x}" y2="{74 + max(comb) * 15}" stroke="{COPPER}" stroke-width="2.0"/>')
        for r_i in range(3):
            y = 74 + r_i * 15
            fill = COPPER if r_i in comb else FRAME
            parts.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{fill}"/>')
    return wrap("\n".join(parts))


def svg_gene_track() -> str:
    return wrap(
        f"""
<path d="M 14 78 Q 36 32 58 78 L 80 78 Q 100 38 120 78 L 136 78 Q 148 48 160 78 Z" fill="{SKY}" fill-opacity="0.32" stroke="{SKY}" stroke-width="1.4"/>
<path d="M 46 76 Q 74 20 100 76" fill="none" stroke="{COPPER}" stroke-width="2.2"/>
<path d="M 100 76 Q 124 34 146 76" fill="none" stroke="{COPPER}" stroke-width="1.8"/>
<line x1="14" y1="102" x2="160" y2="102" stroke="{MIST}" stroke-width="1.6"/>
<rect x="20" y="94" width="26" height="16" rx="1.5" fill="{TEAL}"/>
<rect x="86" y="94" width="28" height="16" rx="1.5" fill="{TEAL}"/>
<rect x="138" y="94" width="18" height="16" rx="1.5" fill="{AMBER}"/>
"""
    )


def svg_seqlogo() -> str:
    cols = [
        ("C", 36, SKY, 46),
        ("A", 54, SAGE, 78),
        ("T", 72, ROSE, 62),
        ("G", 90, AMBER, 90),
        ("G", 108, AMBER, 82),
        ("C", 126, SKY, 54),
        ("A", 144, SAGE, 68),
    ]
    parts = []
    for ch, x, col, h in cols:
        scale_y = h / 22.0
        parts.append(
            f'<text x="{x}" y="114" font-size="22" font-weight="800" fill="{col}" '
            f'text-anchor="middle" transform="translate({x},114) scale(0.95,{scale_y:.2f}) translate({-x},-114)">{ch}</text>'
        )
    return wrap("\n".join(parts))


def svg_oncoprint() -> str:
    palette = [COPPER, TEAL, AMBER, SKY, ROSE]
    parts = []
    for r in range(5):
        for c in range(9):
            x = 16 + c * 16
            y = 18 + r * 20
            parts.append(f'<rect x="{x}" y="{y}" width="12" height="14" rx="1.5" fill="{FRAME}" fill-opacity="0.32"/>')
            if (r + c) % 3 == 0:
                parts.append(f'<rect x="{x}" y="{y}" width="12" height="14" rx="1.5" fill="{palette[(r + c) % 5]}"/>')
            elif (r * 2 + c) % 4 == 1:
                parts.append(f'<rect x="{x}" y="{y + 4}" width="12" height="6" rx="1" fill="{TEAL}"/>')
    return wrap("\n".join(parts))


def svg_ramachandran() -> str:
    return wrap(
        f"""
<line x1="86.4" y1="10" x2="86.4" y2="118" stroke="{FRAME}" stroke-width="0.9" stroke-dasharray="3 2"/>
<line x1="12" y1="64.8" x2="160" y2="64.8" stroke="{FRAME}" stroke-width="0.9" stroke-dasharray="3 2"/>
<ellipse cx="48" cy="36" rx="24" ry="18" fill="{SKY}" fill-opacity="0.28" stroke="{SKY}" stroke-width="1.3"/>
<ellipse cx="52" cy="84" rx="20" ry="15" fill="{TEAL}" fill-opacity="0.30" stroke="{TEAL}" stroke-width="1.3"/>
<ellipse cx="120" cy="56" rx="14" ry="12" fill="{TEAL}" fill-opacity="0.22" stroke="{TEAL}" stroke-width="1.1"/>
<circle cx="44" cy="34" r="2.4" fill="{IVORY}"/>
<circle cx="52" cy="40" r="2.4" fill="{IVORY}"/>
<circle cx="48" cy="84" r="2.4" fill="{IVORY}"/>
<circle cx="56" cy="80" r="2.4" fill="{IVORY}"/>
<circle cx="132" cy="26" r="3.4" fill="{COPPER}"/>
"""
    )


def svg_cytometry_gate() -> str:
    dots = []
    # Low-expression population
    for dx, dy in [(28, 94), (36, 98), (44, 88), (34, 84), (48, 96), (40, 104)]:
        dots.append(f'<circle cx="{dx}" cy="{dy}" r="2.3" fill="{MIST}" fill-opacity="0.65"/>')
    # Gated high-expression population
    for dx, dy in [(106, 44), (118, 38), (126, 52), (114, 56), (132, 42), (122, 48), (108, 60), (136, 54)]:
        dots.append(f'<circle cx="{dx}" cy="{dy}" r="2.5" fill="{TEAL}"/>')
    dots.append(f'<polygon points="94,74 98,26 150,24 146,72" fill="{COPPER}" fill-opacity="0.16" stroke="{COPPER}" stroke-width="2.0"/>')
    return wrap("\n".join(dots))


def svg_clustermap() -> str:
    # Top and left dendrograms + clustered heatmap grid
    colors = [
        [COPPER, COPPER, AMBER, SKY],
        [AMBER, COPPER, SKY, TEAL],
        [SKY, TEAL, COPPER, AMBER],
        [TEAL, SKY, AMBER, COPPER],
    ]
    parts = [
        f'<polyline points="56,30 56,16 80,16 80,30" fill="none" stroke="{MIST}" stroke-width="1.3"/>',
        f'<polyline points="104,30 104,18 128,18 128,30" fill="none" stroke="{MIST}" stroke-width="1.3"/>',
        f'<polyline points="68,16 68,10 116,10 116,18" fill="none" stroke="{MIST}" stroke-width="1.3"/>',
        f'<polyline points="36,46 20,46 20,66 36,66" fill="none" stroke="{MIST}" stroke-width="1.3"/>',
        f'<polyline points="36,86 22,86 22,106 36,106" fill="none" stroke="{MIST}" stroke-width="1.3"/>',
        f'<polyline points="20,56 12,56 12,96 22,96" fill="none" stroke="{MIST}" stroke-width="1.3"/>',
    ]
    for r in range(4):
        for c in range(4):
            parts.append(f'<rect x="{44 + c * 24}" y="{36 + r * 20}" width="22" height="18" rx="1.5" fill="{colors[r][c]}" fill-opacity="0.88"/>')
    return wrap("\n".join(parts))


def svg_stat_annotate() -> str:
    return wrap(
        f"""
<rect x="26" y="72" width="26" height="36" rx="2" fill="{SKY}" fill-opacity="0.72" stroke="{SKY}" stroke-width="1.4"/>
<rect x="74" y="54" width="26" height="54" rx="2" fill="{TEAL}" fill-opacity="0.72" stroke="{TEAL}" stroke-width="1.4"/>
<rect x="122" y="42" width="26" height="66" rx="2" fill="{COPPER}" fill-opacity="0.72" stroke="{COPPER}" stroke-width="1.4"/>
<polyline points="39,40 39,30 87,30 87,40" fill="none" stroke="{IVORY}" stroke-width="1.5"/>
<polyline points="39,24 39,14 135,14 135,24" fill="none" stroke="{AMBER}" stroke-width="1.5"/>
<text x="63" y="27" font-size="9" fill="{IVORY}" text-anchor="middle">**</text>
<text x="87" y="12" font-size="9" fill="{AMBER}" text-anchor="middle">***</text>
"""
    )


def svg_healpix() -> str:
    polys = []
    for k in range(4):
        x0 = 14 + k * 36
        pts = f"{x0},64.8 {x0 + 18},22 {x0 + 36},64.8 {x0 + 18},107.6"
        col = [TEAL, AMBER, COPPER, SKY][k]
        polys.append(f'<polygon points="{pts}" fill="{col}" fill-opacity="0.28" stroke="{MIST}" stroke-width="1.5"/>')
    polys.append(f'<line x1="14" y1="64.8" x2="158" y2="64.8" stroke="{IVORY}" stroke-width="1.2" stroke-dasharray="3.5 2.5"/>')
    return wrap("\n".join(polys), frame=False)


def svg_spilhaus() -> str:
    return wrap(
        f"""
<rect x="34" y="14" width="104" height="102" fill="{SKY}" fill-opacity="0.16" stroke="{MIST}" stroke-width="1.5"/>
<path d="M 42 92 C 62 66, 98 62, 128 32" fill="none" stroke="{COPPER}" stroke-width="2.2" stroke-linecap="round"/>
<path d="M 40 44 Q 76 34, 92 68 T 134 80" fill="none" stroke="{TEAL}" stroke-width="1.8" stroke-dasharray="4 2.5"/>
<circle cx="42" cy="92" r="3.2" fill="{AMBER}"/>
<circle cx="128" cy="32" r="3.2" fill="{AMBER}"/>
""",
        frame=False,
    )


ICONS = {
    "stereonet": svg_stereonet,
    "smith": svg_smith,
    "skewt": svg_skewt,
    "poincare": svg_poincare,
    "quaternary": svg_quaternary,
    "broken_axes": svg_broken_axes,
    "energy_diagram": svg_energy_diagram,
    "nmr_spectrum": svg_nmr_spectrum,
    "ir_spectrum": svg_ir_spectrum,
    "ms_mirror": svg_ms_mirror,
    "cyclic_voltammetry": svg_cyclic_voltammetry,
    "nyquist": svg_nyquist,
    "arrhenius": svg_arrhenius,
    "molecule2d": svg_molecule2d,
    "kaplan_meier": svg_kaplan_meier,
    "dose_response": svg_dose_response,
    "manhattan": svg_manhattan,
    "dotplot": svg_dotplot,
    "upset": svg_upset,
    "gene_track": svg_gene_track,
    "seqlogo": svg_seqlogo,
    "oncoprint": svg_oncoprint,
    "ramachandran": svg_ramachandran,
    "cytometry_gate": svg_cytometry_gate,
    "clustermap": svg_clustermap,
    "stat_annotate": svg_stat_annotate,
    "healpix": svg_healpix,
    "spilhaus": svg_spilhaus,
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in ICONS.items():
        svg = fn()
        ET.fromstring(svg)
        (OUT_DIR / f"{name}.svg").write_text(svg, encoding="utf-8")
    print(f"Generated {len(ICONS)} high-contrast dark-stage scientific icons -> {OUT_DIR}")


if __name__ == "__main__":
    main()
