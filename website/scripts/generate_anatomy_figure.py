#!/usr/bin/env python3
"""Generate the native Plotato 'Anatomy of a figure' illustration.

Renders a two-panel oceanographic temperature figure natively in Plotato's
Roasted Espresso dark theme so it merges seamlessly onto the website canvas
with zero framing box.

Outputs:
  - website/src/data/anatomy_figure.svg (inline-ready SVG with transparent
    outer canvas and namespaced defs IDs for <use href> reuse across beats)
  - website/public/images/anatomy-of-a-figure.png (200 DPI social/OG preview)
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import plotato as plt

SCRIPT_DIR = Path(__file__).resolve().parent
WEBSITE_DIR = SCRIPT_DIR.parent
DEFAULT_SVG_PATH = WEBSITE_DIR / "src" / "data" / "anatomy_figure.svg"
DEFAULT_PNG_PATH = WEBSITE_DIR / "public" / "images" / "anatomy-of-a-figure.png"

# Plotato Roasted Espresso palette (matching website/src/styles/tokens.css)
BG_BROWN = "#14100d"
AX_BROWN = "#191411"
EDGE_BROWN = "#5a473a"
CREAM = "#faf4ec"
MUTED = "#b8a695"
HAIR = "#332720"
AMBER = "#ebb04d"
TEAL = "#28b7b4"
STONE = "#c9b8a6"


def _temp_at_depth(z_val: float | np.ndarray, m_arr: np.ndarray) -> np.ndarray:
    """Synthetic seasonal ocean temperature profile T(month, depth) in deg C."""
    base = 9.0 + 6.5 * np.exp(-z_val / 48.0)
    amp = 7.2 * np.exp(-z_val / 36.0)
    lag = 0.022 * z_val
    return base + amp * np.sin(2.0 * np.pi * (m_arr - 4.8 - lag) / 12.0)


def build_anatomy_figure():
    """Build the two-panel native Plotato figure in Roasted Espresso dark theme."""
    months = np.linspace(1.0, 12.0, 34)
    depths = np.linspace(0.0, 120.0, 23)
    m_grid, z_grid = np.meshgrid(months, depths)
    temp_grid = _temp_at_depth(z_grid, m_grid)

    m_line = np.linspace(1.0, 12.0, 120)
    t_surf = _temp_at_depth(5.0, m_line)
    t_mid = _temp_at_depth(40.0, m_line)
    t_deep = _temp_at_depth(100.0, m_line)

    sd_surf = 1.15 + 0.35 * np.sin(2.0 * np.pi * (m_line - 5.0) / 12.0)
    sd_mid = 0.75 + 0.15 * np.sin(2.0 * np.pi * (m_line - 6.0) / 12.0)
    sd_deep = 0.35 * np.ones_like(m_line)

    plt.rc["theme"] = "dark"
    plt.rc.update(
        {
            "figure.facecolor": BG_BROWN,
            "axes.facecolor": AX_BROWN,
            "axes.edgecolor": EDGE_BROWN,
            "axes.labelcolor": CREAM,
            "axes.titlecolor": CREAM,
            "text.color": CREAM,
            "grid.color": HAIR,
        }
    )

    fig, axs = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(10.6, 4.35),
        sharey=False,
        wspace=11.5,
    )

    # Panel a: depth-season profile with colorbar
    ax0 = axs[0]
    levels = np.linspace(8.0, 23.0, 13)
    cf = ax0.contourf(
        m_grid,
        z_grid,
        temp_grid,
        levels=levels,
        cmap="plasma",
        vmin=8.0,
        vmax=23.0,
    )
    ax0.contour(
        m_grid,
        z_grid,
        temp_grid,
        levels=[10, 13, 16, 19],
        colors=CREAM,
        linewidths=0.6,
        alpha=0.48,
    )
    ax0.axhline(35.0, color=CREAM, linestyle="--", linewidth=1.05, alpha=0.85)
    ax0.colorbar(cf, loc="r", label="Temperature ($T$, °C)")
    ax0.format(
        title="Depth-season profile",
        xlabel="Month of year ($m$)",
        ylabel="Ocean depth ($z$, m)",
        xlim=(1, 12),
        ylim=(120, 0),
        xticks=[2, 4, 6, 8, 10, 12],
        yticks=[0, 30, 60, 90, 120],
    )

    # Panel b: seasonal cycle by depth with uncertainty ribbons, legend, callout
    ax1 = axs[1]
    ax1.fill_between(
        m_line, t_surf - sd_surf, t_surf + sd_surf, color=AMBER, alpha=0.18
    )
    ax1.fill_between(m_line, t_mid - sd_mid, t_mid + sd_mid, color=TEAL, alpha=0.18)
    ax1.fill_between(
        m_line, t_deep - sd_deep, t_deep + sd_deep, color=STONE, alpha=0.14
    )

    ax1.plot(m_line, t_surf, color=AMBER, linewidth=2.2, label="Surface (5 m)")
    ax1.plot(m_line, t_mid, color=TEAL, linewidth=2.0, label="Thermocline (40 m)")
    ax1.plot(
        m_line,
        t_deep,
        color=STONE,
        linewidth=1.6,
        linestyle="--",
        label="Deep (100 m)",
    )

    peak_idx = int(np.argmax(t_surf))
    peak_m = float(m_line[peak_idx])
    peak_t = float(t_surf[peak_idx])
    ax1.scatter([peak_m], [peak_t], color=AMBER, s=36, zorder=6)
    ax1.annotate(
        f"Summer peak ({peak_t:.1f} °C)",
        xy=(peak_m, peak_t),
        xytext=(peak_m + 0.55, peak_t + 1.85),
        fontsize=7.9,
        color=CREAM,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0},
    )

    ax1.legend(loc="ul", frameon=False, fontsize=7.9)
    ax1.format(
        title="Seasonal cycle by depth",
        xlabel="Month of year ($m$)",
        ylabel="Temperature ($T$, °C)",
        xlim=(1, 12),
        ylim=(7.0, 25.0),
        xticks=[2, 4, 6, 8, 10, 12],
        yticks=[8, 12, 16, 20, 24],
        grid=True,
    )

    fig.format(
        suptitle="Warming peaks near the surface in late summer and weakens with depth",
        abc="a",
        abcloc="l",
    )

    return fig, peak_m, peak_t


def postprocess_inline_svg(svg_text: str) -> str:
    """Prepare the rendered SVG for seamless inline embedding and <use> reuse.

    - Prefixes internal clipPath and linearGradient IDs with `anatomy-` to avoid
      collisions with other inline SVGs on the page.
    - Sets the outer canvas background rectangle (`fill="#14100d"`) to
      `fill="none"` so the figure merges seamlessly onto the Roasted Espresso
      background without any visible seam.
    """
    # Namespace defs IDs and their url(#...) references.
    svg_text = svg_text.replace('id="clip-ax-', 'id="anatomy-clip-ax-')
    svg_text = svg_text.replace("url(#clip-ax-", "url(#anatomy-clip-ax-")
    svg_text = svg_text.replace('id="cb-grad-', 'id="anatomy-cb-grad-')
    svg_text = svg_text.replace("url(#cb-grad-", "url(#anatomy-cb-grad-")

    # Make the outer full-bleed figure canvas transparent so it blends seamlessly.
    bg_pattern = re.compile(
        r'(<rect\s+x="0\.00"\s+y="0\.00"\s+width="[0-9.]+"\s+height="[0-9.]+"\s+fill=")'
        + re.escape(BG_BROWN)
        + r'("/>)',
        flags=re.IGNORECASE,
    )
    svg_text, replaced = bg_pattern.subn(r"\1none\2", svg_text, count=1)
    if replaced != 1:
        raise RuntimeError(
            f"Expected to replace 1 outer background rect ({BG_BROWN}), replaced {replaced}"
        )

    # Validate XML well-formedness.
    ET.fromstring(svg_text)
    return svg_text


def inspect_geometry(svg_text: str) -> None:
    """Print key SVG element coordinates for verifying spotlight masks."""
    root = ET.fromstring(svg_text)
    ns = "{http://www.w3.org/2000/svg}"
    print(f"viewBox: {root.attrib.get('viewBox')}")
    for rect in root.iter(f"{ns}rect"):
        fill = rect.attrib.get("fill", "")
        if fill in (AX_BROWN, "url(#anatomy-cb-grad-0)", "none"):
            print(
                f"  rect fill={fill!r} x={rect.attrib.get('x')} y={rect.attrib.get('y')} "
                f"w={rect.attrib.get('width')} h={rect.attrib.get('height')}"
            )
    for text_el in root.iter(f"{ns}text"):
        content = "".join(text_el.itertext()).strip()
        if any(
            kw in content
            for kw in (
                "Warming",
                "Depth-season",
                "Seasonal",
                "Month",
                "Ocean",
                "Temperature",
                "Surface",
                "Thermocline",
                "Deep",
                "Summer",
                "a",
                "b",
            )
        ) and (content in ("a", "b") or len(content) > 2):
            print(
                f"  text x={text_el.attrib.get('x')} y={text_el.attrib.get('y')} "
                f"anchor={text_el.attrib.get('text-anchor')} "
                f"transform={text_el.attrib.get('transform')} text={content!r}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the native Plotato 'Anatomy of a figure' illustration."
    )
    parser.add_argument(
        "--svg-out",
        type=Path,
        default=DEFAULT_SVG_PATH,
        help=f"Output inline-ready SVG path (default: {DEFAULT_SVG_PATH})",
    )
    parser.add_argument(
        "--png-out",
        type=Path,
        default=DEFAULT_PNG_PATH,
        help=f"Output 200 DPI PNG preview path (default: {DEFAULT_PNG_PATH})",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print extracted SVG coordinates for spotlight mask alignment.",
    )
    args = parser.parse_args(argv)

    fig, peak_m, peak_t = build_anatomy_figure()

    report = fig.check()
    errors = (
        getattr(report, "errors", None)
        if not isinstance(report, dict)
        else report.get("errors")
    )
    print(f"Peak surface temperature: month={peak_m:.2f}, T={peak_t:.1f} deg C")
    print(f"fig.check(): {report}")
    if errors:
        print(f"ERROR: fig.check() reported errors: {errors}", file=sys.stderr)
        return 1

    raw_svg = fig.to_svg()
    inline_svg = postprocess_inline_svg(raw_svg)

    args.svg_out.parent.mkdir(parents=True, exist_ok=True)
    args.svg_out.write_text(inline_svg, encoding="utf-8")

    args.png_out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(str(args.png_out), dpi=200)

    print(f"Wrote {args.svg_out} ({args.svg_out.stat().st_size:,} bytes)")
    print(f"Wrote {args.png_out} ({args.png_out.stat().st_size:,} bytes)")

    if args.inspect:
        inspect_geometry(inline_svg)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
