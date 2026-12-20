#!/usr/bin/env python3
"""Introspect Plotato's real public API across Python, Rust, Julia, and C ABI.

Resolves delegated plotting helpers (extra_plots, plot_types, plot3d), extracts
real parameters, types, defaults, return annotations, curated parameter docs,
runnable examples, and live Plotato SVG previews.

Writes website/src/data/api_reference.json for /api and /api/[slug].
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import plotato as plt  # noqa: E402
from plotato import extra_plots, plot3d, plot_types  # noqa: E402
from plotato.axes import Axes  # noqa: E402
from plotato.figure import Figure  # noqa: E402

OUT_JSON = REPO_ROOT / "website" / "src" / "data" / "api_reference.json"

# Map symbol name -> generated Plotato SVG preview in website/public/generated/plot_types/
ICON_MAP: dict[str, str] = {
    "plot": "/generated/plot_types/plot.svg",
    "scatter": "/generated/plot_types/scatter.svg",
    "step": "/generated/plot_types/step.svg",
    "bar": "/generated/plot_types/bar.svg",
    "area": "/generated/plot_types/area.svg",
    "parametric": "/generated/plot_types/parametric.svg",
    "lollipop": "/generated/plot_types/lollipop.svg",
    "errorbar": "/generated/plot_types/errorbar.svg",
    "pie": "/generated/plot_types/pie.svg",
    "raincloud": "/generated/plot_types/raincloud.svg",
    "ridgeline": "/generated/plot_types/ridgeline.svg",
    "violinplot": "/generated/plot_types/violin.svg",
    "violin": "/generated/plot_types/violin.svg",
    "boxplot": "/generated/plot_types/box.svg",
    "box": "/generated/plot_types/box.svg",
    "beeswarm": "/generated/plot_types/beeswarm.svg",
    "hist": "/generated/plot_types/hist.svg",
    "hist2d": "/generated/plot_types/hist2d.svg",
    "ecdf": "/generated/plot_types/ecdf.svg",
    "contourf": "/generated/plot_types/contourf.svg",
    "pcolormesh": "/generated/plot_types/pcolormesh.svg",
    "heatmap": "/generated/plot_types/heatmap.svg",
    "imshow": "/generated/plot_types/imshow.svg",
    "hexbin": "/generated/plot_types/hexbin.svg",
    "tricontourf": "/generated/plot_types/tricontourf.svg",
    "graph": "/generated/plot_types/graph.svg",
    "curved_quiver": "/generated/plot_types/curved_quiver.svg",
    "streamplot": "/generated/plot_types/streamplot.svg",
    "quiver": "/generated/plot_types/quiver.svg",
    "chord": "/generated/plot_types/chord_diagram.svg",
    "chord_diagram": "/generated/plot_types/chord_diagram.svg",
    "sankey": "/generated/plot_types/sankey.svg",
    "treemap": "/generated/plot_types/treemap.svg",
    "phylogeny": "/generated/plot_types/phylogeny.svg",
    "radar": "/generated/plot_types/radar.svg",
    "add_beam": "/generated/plot_types/wcs.svg",
    "add_scalebar": "/generated/plot_types/wcs.svg",
    "pixel_to_world": "/generated/plot_types/wcs.svg",
    "world_to_pixel": "/generated/plot_types/wcs.svg",
}

# Reusable, clear parameter descriptions (NetworkX style)
COMMON_PARAM_DOCS: dict[str, str] = {
    "x": "X-axis coordinates or 1D data sequence (NumPy array, list, or column name when data is set).",
    "y": "Y-axis coordinates or 1D/2D data array.",
    "z": "Z-axis values or 2D scalar field array.",
    "u": "Horizontal (x-direction) vector field component.",
    "v": "Vertical (y-direction) vector field component.",
    "c": "Scalar values or color sequence mapped through cmap and norm.",
    "C": "Optional 2D scalar array used to color arrows or cells.",
    "s": "Marker area in points squared (scalar or array matching x and y).",
    "data": "Input dataset: 1D/2D NumPy array, list of group arrays, or DataFrame-like mapping.",
    "dataset": "Sequence of 1D sample arrays, 2D array, or mapping of label to values.",
    "values": "Numeric values for each category, slice, or tile.",
    "edges_or_adj": "Edge list [(u, v), ...], 2D adjacency matrix, or a NetworkX Graph object.",
    "edges": "Optional explicit edge list overriding edges_or_adj.",
    "nodes": "Optional ordered node sequence to include isolated nodes or fix node order.",
    "pos": "Precomputed node positions as a mapping {node: (x, y)} or (N, 2) array.",
    "layout": "Graph layout algorithm: 'spring', 'circular', 'spectral', 'kamada_kawai', or 'random'.",
    "node_color": "Single color or per-node sequence of colors / scalar values.",
    "node_size": "Node marker area in pt^2 (scalar or per-node sequence).",
    "edge_color": "Stroke color for graph edges.",
    "edge_width": "Line width for graph edges in points.",
    "edge_alpha": "Edge opacity from 0.0 (transparent) to 1.0 (opaque).",
    "directed": "Draw directional arrowheads on edges when True.",
    "with_labels": "Draw node labels inside or beside each node when True.",
    "matrix": "Square (N, N) flow or interaction matrix for chord links.",
    "flows": "Flow magnitudes or link table for Sankey bands.",
    "tree": "Phylogenetic tree as a Newick string or nested dict/tuple structure.",
    "density": "Streamline or arrow seeding density (higher values draw more curves).",
    "grains": "Grid resolution (int or (nx, ny)) controlling curved arrow start points.",
    "scale": "Multiplier controlling arrow length or step size.",
    "arrow_size": "Arrowhead size in points.",
    "arrow_at_end": "Place the arrowhead at the tip of each curved streamline when True.",
    "uniform_length": "Normalize all curved arrows to equal visual length when True.",
    "n_steps": "Number of RK4 integration steps along each curved arrow.",
    "start_points": "Explicit (M, 2) seed coordinates for streamlines or curved arrows.",
    "overlap": "Vertical overlap fraction between adjacent ridgeline curves (0.0 to 1.0).",
    "jitter": "Horizontal/vertical random spread width for raincloud or strip points.",
    "seed": "Deterministic random seed for reproducible layouts and point jitter.",
    "color": "Stroke or fill color (hex string, named color, RGB/RGBA tuple, or cycle index).",
    "colors": "Sequence of colors applied across series, groups, or wedges.",
    "cmap": "Colormap name (e.g. 'Fire', 'IceFire', 'Magma', 'Viridis') or Colormap instance.",
    "norm": "Color normalization (Normalize, LogNorm, DiscreteNorm, TwoSlopeNorm, etc.).",
    "vmin": "Lower data bound for colormap normalization.",
    "vmax": "Upper data bound for colormap normalization.",
    "levels": "Number of contour levels (int) or explicit sorted sequence of threshold values.",
    "bins": "Number of histogram bins (int) or explicit bin edge array.",
    "alpha": "Opacity between 0.0 (transparent) and 1.0 (opaque).",
    "linewidth": "Stroke width in typographic points.",
    "lw": "Shorthand for linewidth in points.",
    "linestyle": "Dash pattern ('-', '--', ':', '-.', or custom dash tuple).",
    "ls": "Shorthand for linestyle.",
    "marker": "Marker glyph ('o', 's', '^', 'D', '+', 'x', etc.).",
    "label": "Legend entry label string for this artist.",
    "labels": "Sequence of tick, group, or node labels.",
    "facecolor": "Interior fill color.",
    "edgecolor": "Outline stroke color.",
    "fontsize": "Text size in typographic points.",
    "orientation": "Plot orientation: 'v'/'vertical' or 'h'/'horizontal'.",
    "positions": "Explicit axis coordinates for each group box, violin, or bar.",
    "width": "Bar, box, or violin width in data units.",
    "height": "Horizontal bar height in data units.",
    "bottom": "Baseline y-offset for stacked vertical bars.",
    "left": "Baseline x-offset for stacked horizontal bars.",
    "yerr": "Vertical error bar half-lengths (scalar, 1D array, or (2, N) asymmetric array).",
    "xerr": "Horizontal error bar half-lengths.",
    "where": "Step transition placement: 'pre', 'post', or 'mid'.",
    "negpos": "Color positive and negative area regions separately when True.",
    "origin": "Image row origin: 'upper' (row 0 at top) or 'lower' (row 0 at bottom).",
    "gridsize": "Number of hexagons across the x-axis (int or (nx, ny)).",
    "colorbar": "Attach an automatic colorbar on the given side ('r', 'l', 't', 'b') or True.",
    "colorbar_kw": "Extra keyword arguments forwarded to ax.colorbar().",
    "loc": "Placement location ('ur', 'ul', 'lr', 'll', 'r', 'l', 't', 'b', 'best', etc.).",
    "nrows": "Number of subplot rows.",
    "ncols": "Number of subplot columns.",
    "array": "2D integer or string mosaic array defining irregular subplot spans.",
    "figsize": "Figure dimensions (width, height) in inches.",
    "refwidth": "Physical width of the reference subplot panel in inches.",
    "refheight": "Physical height of the reference subplot panel in inches.",
    "share": "Axis sharing level across subplots (0/False to 4/True).",
    "proj": "Projection name ('robin', 'ortho', 'moll', 'polar', 'taylor') or Astropy WCS.",
    "projection": "Alias for proj (also accepts astropy.wcs.WCS objects directly).",
    "theme": "Theme name ('light', 'dark') or Theme override.",
    "dpi": "Raster output resolution in dots per inch (default 150).",
    "path": "Destination file path; extension (.png, .svg, .pdf, .typ, .html, .json) selects the backend.",
    "window": "Open a live interactive GPUI 0.3 desktop window when True.",
    "block": "Block execution until the interactive window closes.",
    "major": "Synthesized beam major-axis FWHM in degrees or astropy.units.Quantity.",
    "minor": "Synthesized beam minor-axis FWHM in degrees or astropy.units.Quantity.",
    "pa": "Beam position angle in degrees (east of north).",
    "length": "Angular scalebar length in degrees or astropy.units.Quantity.",
    "corner": "Inset corner ('bottom left', 'bottom right', 'top left', 'top right').",
    "frame": "Draw a background frame around the beam, scalebar, or legend.",
    "title": "Axes or figure title string (supports $...$ LaTeX math).",
    "xlabel": "X-axis label string.",
    "ylabel": "Y-axis label string.",
    "xlim": "X-axis limits as (min, max).",
    "ylim": "Y-axis limits as (min, max).",
    "xscale": "X-axis scale ('linear', 'log', 'symlog', 'logit', etc.).",
    "yscale": "Y-axis scale ('linear', 'log', 'symlog', 'logit', etc.).",
    "grid": "Toggle major gridlines (True or False).",
    "zorder": "Drawing layer order (higher values draw on top).",
    "kwargs": "Additional formatting, styling, or backend keyword arguments.",
    "args": "Positional data or format-string arguments.",
}

# Curated runnable examples for flagship symbols (NetworkX-style copyable tutorials)
CURATED_EXAMPLES: dict[str, dict[str, Any]] = {
    "ax.curved_quiver": {
        "notes": "Integrates streamlines with 4th-order Runge-Kutta (RK4) so each arrow bends smoothly along the local velocity field. Useful for atmospheric circulation, ocean currents, and phase-space flows.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(-2.5, 2.5, 24)
y = np.linspace(-2.0, 2.0, 20)
X, Y = np.meshgrid(x, y)
U = -Y * np.exp(-(X**2 + Y**2) / 5.0)
V = X * np.exp(-(X**2 + Y**2) / 5.0)

fig, ax = plt.subplots(refwidth=3.6)
ax.curved_quiver(X, Y, U, V, density=1.2, grains=14, color="#e87d4b", arrow_size=7.0)
ax.format(title="RK4 curved quiver", xlabel="x", ylabel="y")
fig.save("curved_quiver.svg")""",
        "returns": "LineCollection / Mappable representing the curved arrows and arrowheads.",
    },
    "ax.graph": {
        "notes": "Accepts an edge list [(u, v), ...], a weighted adjacency matrix, or a NetworkX Graph directly. Supports spring (Fruchterman-Reingold), circular, spectral, and explicit node coordinates.",
        "example": """import plotato as plt

edges = [
    (0, 1), (0, 2), (1, 2), (1, 3),
    (2, 4), (3, 4), (3, 5), (4, 5),
]
colors = ["#ebb04d", "#ebb04d", "#28b7b4", "#28b7b4", "#d95840", "#9ec165"]

fig, ax = plt.subplots(refwidth=3.6)
ax.graph(
    edges,
    layout="spring",
    node_color=colors,
    node_size=180,
    edge_color="#8f7b70",
    with_labels=True,
    seed=42,
)
ax.format(title="Force-directed network", grid=False)
fig.save("network.svg")""",
        "returns": "Tuple of (node_proxy, edge_proxy, positions_dict).",
    },
    "ax.raincloud": {
        "notes": "Combines a translucent half-KDE density curve, a slim quartile box plot, and deterministically jittered raw observations so you see both summary statistics and sample structure.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(42)
groups = [rng.normal(mu, 0.65, 120) for mu in (1.2, 2.3, 1.8)]

fig, ax = plt.subplots(refwidth=3.6)
ax.raincloud(groups, labels=["Control", "Model A", "Model B"], seed=42)
ax.format(title="Raincloud comparison", ylabel="score")
fig.save("raincloud.pdf")""",
        "returns": "Axes with half-KDE, boxplot, and scatter artists attached.",
    },
    "ax.ridgeline": {
        "notes": "Stacks overlapping kernel density curves (or histograms) vertically or horizontally to compare many distributions cleanly.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
samples = [rng.normal(i * 0.55, 0.7, 250) for i in range(5)]

fig, ax = plt.subplots(refwidth=3.6)
ax.ridgeline(samples, labels=["Jan", "Feb", "Mar", "Apr", "May"], overlap=0.65)
ax.format(title="Seasonal distributions", xlabel="temperature anomaly")
fig.save("ridgeline.svg")""",
        "returns": "List of ridge fill and outline artists.",
    },
    "ax.chord": {
        "notes": "Draws circular sector arcs sized by row/column totals with quadratic-Bezier ribbons connecting interacting nodes.",
        "example": """import numpy as np
import plotato as plt

M = np.array([
    [0, 12, 5, 3],
    [8, 0, 14, 4],
    [4, 9, 0, 11],
    [6, 2, 7, 0],
])
fig, ax = plt.subplots(refwidth=3.4)
ax.chord(M, labels=["North", "East", "South", "West"], gap_deg=2.0)
ax.format(title="Regional flows")
fig.save("chord.svg")""",
        "returns": "Chord diagram artist container.",
    },
    "ax.sankey": {
        "notes": "Supports both classic Matplotlib-style balanced flow arrays and layered multi-stage node/link Sankey diagrams.",
        "example": """import plotato as plt

links = [
    ("Solar", "Grid", 42),
    ("Wind", "Grid", 31),
    ("Grid", "Homes", 45),
    ("Grid", "Industry", 28),
]
fig, ax = plt.subplots(refwidth=4.0)
ax.sankey(links=links, node_labels=True, flow_alpha=0.72)
ax.format(title="Energy flow")
fig.save("sankey.svg")""",
        "returns": "SankeyDiagram handle.",
    },
    "ax.phylogeny": {
        "notes": "Parses standard Newick tree strings with branch lengths and renders rectangular or radial phylogenetic trees.",
        "example": """import plotato as plt

newick = "((A:0.4,B:0.6):0.5,((C:0.3,D:0.4):0.4,(E:0.5,F:0.3):0.3):0.4);"
fig, ax = plt.subplots(refwidth=3.6)
ax.phylogeny(newick)
ax.format(title="Phylogenetic tree")
fig.save("tree.svg")""",
        "returns": "Axes containing tree branches and tip labels.",
    },
    "ax.treemap": {
        "notes": "Uses a squarified layout to tile nested or flat proportions into low-aspect-ratio rectangles.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.6)
ax.treemap([38, 26, 17, 11, 8], labels=["Core", "GPU", "Geo", "PDF", "WASM"])
ax.format(title="Crate sizes")
fig.save("treemap.svg")""",
        "returns": "Axes containing treemap rectangles and labels.",
    },
    "ax.plot": {
        "notes": "Passes contiguous NumPy arrays directly across PyO3 into Rust without Python per-point loops. Accepts (y), (x, y), format strings ('o--'), or DataFrame column names via data=.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 4 * np.pi, 300)
fig, ax = plt.subplots(refwidth=3.6)
ax.plot(x, np.sin(x), color="#e87d4b", lw=2.0, label="sin(x)")
ax.plot(x, np.cos(x), color="#28b7b4", ls="--", label="cos(x)")
ax.legend(loc="ur")
ax.format(xlabel="x (rad)", ylabel="amplitude", title="Waves")
fig.save("plot.png")""",
        "returns": "List of Line2D artist handles.",
    },
    "ax.contourf": {
        "notes": "Computes filled marching-squares contours natively in Rust and returns a Mappable that automatically produces discrete stepped colorbars when passed to ax.colorbar().",
        "example": """import numpy as np
import plotato as plt

X, Y = np.meshgrid(np.linspace(-2.5, 2.5, 80), np.linspace(-2, 2, 64))
Z = np.exp(-((X - 0.7)**2 + Y**2)) - 0.8 * np.exp(-((X + 0.8)**2 + (Y + 0.4)**2))

fig, ax = plt.subplots(refwidth=3.6)
m = ax.contourf(X, Y, Z, levels=11, cmap="IceFire")
ax.colorbar(m, loc="r", label="potential")
ax.format(xlabel="x", ylabel="y", title="Filled contours")
fig.save("contourf.pdf")""",
        "returns": "Mappable suitable for ax.colorbar(m) or fig.colorbar(m).",
    },
    "ax.heatmap": {
        "notes": "Draws a 2D matrix as colored tiles with optional cell value annotations, row/column labels, and divergent or sequential colormaps.",
        "example": """import numpy as np
import plotato as plt

corr = np.corrcoef(np.random.default_rng(1).normal(size=(6, 40)))
fig, ax = plt.subplots(refwidth=3.4)
m = ax.heatmap(corr, cmap="IceFire", vmin=-1, vmax=1)
ax.colorbar(m, loc="r", label="r")
ax.format(title="Correlation matrix")
fig.save("heatmap.svg")""",
        "returns": "Mappable for colorbar attachment.",
    },
    "ax.format": {
        "notes": "UltraPlot-style single-call axes formatter. Sets limits, major/minor tick locators, scales, labels, titles, gridlines, spines, and geographic overlays (coast, borders, land, ocean, lonlines, latlines).",
        "example": """import plotato as plt

fig, axs = plt.subplots(ncols=2, refwidth=2.5)
axs.format(
    xlim=(0, 100),
    xlocator=20,
    xminorlocator=5,
    xlabel="time (ms)",
    ylabel="signal",
    abc="A.",
    grid=True,
)
fig.save("formatted.svg")""",
        "returns": "The formatted Axes instance.",
    },
    "ax.colorbar": {
        "notes": "Places an outer ('r', 'l', 't', 'b') or inset ('ur', 'ul', 'lr', 'll') colorbar. The Rust layout solver allocates space automatically so labels never collide with adjacent panels.",
        "example": """import numpy as np
import plotato as plt

Z = np.outer(np.sin(np.linspace(0, 3, 40)), np.cos(np.linspace(0, 3, 40)))
fig, ax = plt.subplots(refwidth=3.4)
m = ax.contourf(Z, levels=9, cmap="Fire")
ax.colorbar(m, loc="r", label="intensity")
fig.save("colorbar.pdf")""",
        "returns": "Colorbar handle.",
    },
    "ax.add_beam": {
        "notes": "Draws a synthesized radio/sub-mm astronomical beam ellipse in a corner of a WCS axes. Accepts plain degrees or astropy.units.Quantity values (e.g. 12 * u.arcmin).",
        "example": """import numpy as np
from astropy.wcs import WCS
import astropy.units as u
import plotato as plt

wcs = WCS(naxis=2)
wcs.wcs.crpix = [64, 64]
wcs.wcs.cdelt = [-0.01, 0.01]
wcs.wcs.crval = [180.0, 30.0]
wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

fig, ax = plt.subplots(projection=wcs, refwidth=3.6)
ax.imshow(np.random.default_rng(0).normal(size=(128, 128)), origin="lower", cmap="Magma")
ax.add_beam(major=12 * u.arcmin, minor=8 * u.arcmin, pa=35.0)
ax.add_scalebar(length=30 * u.arcmin, label="30'")
fig.save("wcs_beam.pdf")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "plt.subplots": {
        "notes": "Creates a Figure and grid (or irregular mosaic array) sized in physical inches via refwidth/refheight. Supports 42 pure-Rust geo projections ('robin', 'ortho', 'moll', ...) and Astropy WCS objects directly via proj= / projection=.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 2 * np.pi, 100)
fig, axs = plt.subplots(ncols=2, refwidth=2.6, share=False)
axs[0].plot(x, np.sin(x), color="#e87d4b")
axs[1].plot(x, np.cos(x), color="#28b7b4")
fig.format(abc="A.", suptitle="Two-panel layout")
fig.save("subplots.pdf")""",
        "returns": "(fig, ax) for a single subplot or (fig, axs) SubplotGrid for multiple panels.",
    },
    "plt.load_plotatorc": {
        "notes": "Plotato auto-loads ~/.ultraplotrc, ~/.config/plotato/plotatorc, ~/.plotatorc, ./plotatorc, and $PLOTATORC on import (skip with PLOTATO_NO_RC=1). Call load_plotatorc(path) to load a specific file at runtime.",
        "example": """import plotato as plt

# Save current modified defaults to ~/.plotatorc
plt.rc["font.size"] = 9.5
plt.rc["cmap"] = "IceFire"
plt.rc.save("~/.plotatorc")

# Or load a project-specific style file explicitly
plt.load_plotatorc("./paper.plotatorc")""",
        "returns": "The global RcConfigurator instance.",
    },
    "fig.save": {
        "notes": "Dispatches directly to the backend matching the file extension: .png (wgpu GPU), .svg (pure vector), .pdf (krilla PDF), .typ (Typst + LaTeX math), .html (interactive HTML/WASM), or .json (FigureSpec).",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.4)
ax.plot([0, 1, 2, 3], [0.2, 1.4, 0.9, 2.1])
fig.save("figure.png")
fig.save("figure.svg")
fig.save("figure.pdf")
fig.save("figure.typ")
fig.save("figure.html")""",
        "returns": "Path written to disk.",
    },
}


def make_slug(prefix: str, name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "-", name).strip("-").lower()
    return f"{prefix}-{clean}"


def resolve_delegated(name: str, member: Any) -> Any:
    """When Axes.<name> is a thin wrapper taking (*args, **kwargs), resolve the richer helper."""
    try:
        sig = inspect.signature(member)
        pnames = [p for p in sig.parameters if p != "self"]
        if set(pnames) <= {"args", "kwargs", "data", "x", "y", "u", "v", "matrix", "edges_or_adj", "tree", "dataset", "flows", "values", "labels"}:
            for mod in (extra_plots, plot_types, plot3d):
                fn = getattr(mod, name, None)
                if callable(fn):
                    fn_sig = inspect.signature(fn)
                    if len(fn_sig.parameters) > len(sig.parameters):
                        return fn
    except Exception:
        pass
    return member


def clean_annotation(ann: Any) -> str:
    if ann is inspect.Parameter.empty or ann is inspect.Signature.empty:
        return ""
    s = str(ann)
    s = re.sub(r"<class '([^']+)'>", r"\1", s)
    s = s.replace("typing.", "").replace("collections.abc.", "")
    s = s.strip("'\"")
    if len(s) > 48:
        s = s[:45].rstrip() + "..."
    return s


def clean_default(val: Any) -> str:
    if val is inspect.Parameter.empty:
        return ""
    r = repr(val)
    if len(r) > 36:
        r = r[:33] + "..."
    return r


def parse_doc_sections(doc: str) -> tuple[str, str, dict[str, str], str]:
    """Return (summary, full_desc, param_docs_from_doc, returns_str)."""
    if not doc:
        return "", "", {}, ""
    lines = doc.splitlines()
    summary = ""
    for ln in lines:
        if ln.strip():
            summary = ln.strip().replace("``", "`")
            break
    # Extract Parameters / Returns if NumPy-style sections exist
    param_docs: dict[str, str] = {}
    returns_str = ""
    desc_lines: list[str] = []
    section = "desc"
    cur_param = ""
    for i, raw in enumerate(lines):
        s = raw.strip()
        if s in ("Parameters", "Returns", "Notes", "Examples") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= {"-"}:
            section = s.lower()
            cur_param = ""
            continue
        if set(s) <= {"-"} and len(s) >= 3:
            continue
        if section == "desc":
            desc_lines.append(raw)
        elif section == "parameters":
            if raw and not raw.startswith(" ") and ":" in s:
                cur_param = s.split(":", 1)[0].strip()
                param_docs.setdefault(cur_param, "")
            elif cur_param and s:
                param_docs[cur_param] = (param_docs[cur_param] + " " + s).strip()
        elif section == "returns":
            if s:
                returns_str = (returns_str + " " + s).strip()

    full_desc = "\n".join(desc_lines).strip().replace("``", "`")
    if len(summary) > 155:
        summary = summary[:152].rstrip() + "..."
    return summary, full_desc, param_docs, returns_str


def extract_params(obj: Any, drop_first: bool, doc_params: dict[str, str]) -> tuple[list[dict[str, str]], str]:
    params_out: list[dict[str, str]] = []
    ret_ann = ""
    try:
        sig = inspect.signature(obj)
        ret_ann = clean_annotation(sig.return_annotation)
        plist = list(sig.parameters.values())
        if drop_first and plist and plist[0].name in ("self", "cls", "ax"):
            plist = plist[1:]
        for p in plist:
            pname = p.name
            prefix = "**" if p.kind == inspect.Parameter.VAR_KEYWORD else ("*" if p.kind == inspect.Parameter.VAR_POSITIONAL else "")
            pdesc = doc_params.get(pname) or COMMON_PARAM_DOCS.get(pname) or ""
            params_out.append({
                "name": f"{prefix}{pname}",
                "type": clean_annotation(p.annotation),
                "default": clean_default(p.default),
                "desc": pdesc,
            })
    except Exception:
        pass
    return params_out, ret_ann


def format_sig(symbol: str, params: list[dict[str, str]], max_len: int = 96) -> str:
    parts = []
    for p in params:
        if p["default"]:
            parts.append(f"{p['name']}={p['default']}")
        else:
            parts.append(p["name"])
    joined = ", ".join(parts)
    if len(joined) > max_len:
        joined = joined[: max_len - 3].rstrip(", ") + ", ..."
    return f"{symbol}({joined})"


def default_example(symbol: str, name: str, params: list[dict[str, str]], lang: str) -> str:
    if symbol in CURATED_EXAMPLES:
        return CURATED_EXAMPLES[symbol]["example"]
    if lang == "python":
        if symbol.startswith("ax."):
            req = [p["name"] for p in params if not p["default"] and not p["name"].startswith("*")]
            call_args = ", ".join(req[:3])
            return f"import plotato as plt\n\nfig, ax = plt.subplots(refwidth=3.4)\nax.{name}({call_args})\nfig.save(\"{name}.svg\")"
        if symbol.startswith("fig."):
            req = [p["name"] for p in params if not p["default"] and not p["name"].startswith("*")]
            call_args = ", ".join(req[:2])
            return f"import plotato as plt\n\nfig, ax = plt.subplots()\nax.plot([0, 1, 2], [0.4, 1.2, 0.9])\nfig.{name}({call_args})"
        req = [p["name"] for p in params if not p["default"] and not p["name"].startswith("*")]
        call_args = ", ".join(req[:2])
        return f"import plotato as plt\n\nresult = plt.{name}({call_args})"
    if lang == "rust":
        if symbol.startswith("AxesHandle::"):
            return f"use plotato::subplots;\n\nlet mut fig = subplots(1, 1);\nfig.axes(0).{name}(/* ... */);\nfig.save(\"output.svg\")?;"
        if symbol.startswith("Figure::"):
            return f"use plotato::subplots;\n\nlet mut fig = subplots(1, 1);\nfig.{name}(/* ... */);"
        return "use plotato::subplots;\n\nlet mut fig = subplots(1, 2);\nfig.save(\"output.svg\")?;"
    if lang == "julia":
        return f"using Plotato\n\nfig, ax = subplots(1, 1)\n{name}(ax, ...)\nsavefig(fig, \"output.svg\")"
    return f"#include \"plotato.h\"\n\n/* Call {name}(...) against libplotato_ffi */\n"


def classify_python_top(name: str, obj: Any) -> str:
    low = name.lower()
    if name in ("subplots", "figure", "Figure", "Axes", "SubplotGrid", "Mappable", "Proj", "show", "close"):
        return "Figure & layout"
    if "backend" in low or name in ("render_figure", "available_backends", "set_notebook_format", "get_notebook_format", "set_show_mode", "get_show_mode", "load_ipython_extension"):
        return "Backends & runtime"
    if "rc" in low or name in ("rc", "rc_ultraplot", "rc_matplotlib", "load_plotatorc", "load_ultraplotrc", "load_user_rc", "available_themes"):
        return "Config & rc"
    if "cmap" in low or "color" in low or "cycle" in low or "hue" in low or "luminance" in low or "saturation" in low or "alpha" in low or name in ("to_hex", "to_rgb", "to_rgba", "to_xyz", "to_xyza", "get_colors", "register_fonts", "show_fonts"):
        return "Colors & colormaps"
    if "scale" in low or "norm" in low or name in ("Normalize", "BoundaryNorm", "CenteredNorm", "DiscreteNorm", "DivergingNorm", "LogNorm", "NoNorm", "PowerNorm", "SegmentedNorm", "SymLogNorm", "TwoSlopeNorm"):
        return "Scales & norms"
    if "locator" in low or "formatter" in low:
        return "Ticks & formatters"
    if "legend" in low or name in ("LegendEntry", "curvedtext"):
        return "Legends & annotations"
    if "anim" in low or name == "save_gif":
        return "Animation"
    if name in ("arange", "edges", "edges2d", "units", "version", "available_geo_projections", "from_matplotlib"):
        return "Utilities & interop"
    return "Top-level plotting"


def classify_axes_method(name: str) -> str:
    if name in {
        "plot", "plotx", "scatter", "scatterx", "bar", "barh", "step", "stepx",
        "area", "areax", "fill", "fill_between", "fill_betweenx", "errorbar",
        "parametric", "lollipop", "lollipoph", "stem", "stemx", "pie", "pie_label",
        "stairs", "broken_barh", "eventplot", "axhline", "axvline", "axhspan",
        "axvspan", "axline", "hlines", "vlines", "bar_label", "table",
        "acorr", "xcorr", "psd", "csd", "cohere", "specgram",
        "magnitude_spectrum", "phase_spectrum", "angle_spectrum",
    }:
        return "1D & relational"
    if name in {
        "hist", "histh", "hist2d", "boxplot", "box", "boxh", "violinplot",
        "violin", "violinh", "raincloud", "ridgeline", "ridgelineh",
        "beeswarm", "swarmplot", "stripplot", "kde", "kdeplot", "ecdf", "rugplot",
    }:
        return "Distributions & stats"
    if name in {
        "contour", "contourf", "pcolormesh", "pcolor", "pcolorfast", "heatmap",
        "imshow", "matshow", "spy", "hexbin", "tricontour", "tricontourf",
        "tripcolor", "triplot", "clabel", "plot_corr", "scatter_corr",
    }:
        return "2D & scalar fields"
    if name in {
        "quiver", "quiverkey", "curved_quiver", "streamplot", "barbs",
        "graph", "chord", "chord_diagram", "sankey", "treemap", "phylogeny", "radar",
    }:
        return "Vectors, networks & trees"
    if name in {
        "plot3d", "scatter3d", "plot_surface", "plot_wireframe", "bar3d",
        "quiver3d", "contour3d", "voxels", "view_init",
    }:
        return "3D plotting"
    if name in {
        "add_beam", "add_scalebar", "get_coords_overlay", "pixel_to_world",
        "world_to_pixel", "set_global", "coastlines", "gridlines",
    } or name.startswith("wcs"):
        return "Geo & astronomy (WCS)"
    if name in {
        "colorbar", "legend", "panel", "panel_axes", "inset", "inset_axes",
        "twinx", "twiny", "altx", "alty", "dualx", "dualy", "secondary_xaxis",
        "secondary_yaxis", "indicate_inset_zoom",
    }:
        return "Guides, panels & twins"
    if name in {
        "text", "annotate", "arrow", "curvedtext", "add_patch", "add_artist",
        "add_collection", "add_line",
    }:
        return "Text & patches"
    return "Formatting & axes state"


def build_entry(
    *,
    slug: str,
    symbol: str,
    name: str,
    lang: str,
    section: str,
    group: str,
    kind: str,
    obj: Any = None,
    drop_first: bool = False,
    raw_sig: str | None = None,
    raw_desc: str = "",
) -> dict[str, Any]:
    curated = CURATED_EXAMPLES.get(symbol, {})
    if obj is not None:
        resolved = resolve_delegated(name, obj) if symbol.startswith("ax.") else obj
        doc_primary = inspect.getdoc(obj) or ""
        doc_resolved = inspect.getdoc(resolved) or ""
        raw_doc = doc_resolved if len(doc_resolved) > len(doc_primary) else doc_primary
        summary, full_desc, doc_params, ret_doc = parse_doc_sections(raw_doc)
        params, ret_ann = extract_params(resolved, drop_first=drop_first, doc_params=doc_params)
        sig_short = format_sig(symbol, params, max_len=92) if callable(resolved) else symbol
        sig_full = format_sig(symbol, params, max_len=800) if callable(resolved) else symbol
        returns = curated.get("returns") or ret_doc or ret_ann
    else:
        summary = raw_desc
        full_desc = raw_desc
        params = []
        sig_short = raw_sig or symbol
        sig_full = raw_sig or symbol
        returns = curated.get("returns", "")

    notes = curated.get("notes", "")
    if notes and notes not in full_desc:
        full_desc = (full_desc + "\n\n" + notes).strip() if full_desc else notes

    return {
        "slug": slug,
        "symbol": symbol,
        "name": name,
        "lang": lang,
        "section": section,
        "group": group,
        "kind": kind,
        "signature": sig_short,
        "full_signature": sig_full,
        "desc": summary,
        "full_desc": full_desc,
        "params": params,
        "returns": returns,
        "example": default_example(symbol, name, params, lang),
        "icon": ICON_MAP.get(name, "") if lang == "python" else "",
    }


def extract_python_api() -> dict[str, list[dict[str, Any]]]:
    top_entries: list[dict[str, Any]] = []
    for name in sorted(getattr(plt, "__all__", [])):
        if name.startswith("_"):
            continue
        obj = getattr(plt, name, None)
        if obj is None:
            continue
        kind = "class" if inspect.isclass(obj) else ("function" if callable(obj) else "object")
        top_entries.append(
            build_entry(
                slug=make_slug("plt", name),
                symbol=f"plt.{name}",
                name=name,
                lang="python",
                section="Python top-level",
                group=classify_python_top(name, obj),
                kind=kind,
                obj=obj,
                drop_first=False,
            )
        )

    fig_entries: list[dict[str, Any]] = []
    for name, member in sorted(inspect.getmembers(Figure)):
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            fig_entries.append(
                build_entry(
                    slug=make_slug("fig", name),
                    symbol=f"fig.{name}",
                    name=name,
                    lang="python",
                    section="Python Figure",
                    group="Figure property",
                    kind="property",
                    obj=member.fget,
                    drop_first=True,
                )
            )
        elif callable(member):
            fig_entries.append(
                build_entry(
                    slug=make_slug("fig", name),
                    symbol=f"fig.{name}",
                    name=name,
                    lang="python",
                    section="Python Figure",
                    group="Export & viewer" if name.startswith(("to_", "save", "show", "render")) else "Figure method",
                    kind="method",
                    obj=member,
                    drop_first=True,
                )
            )

    ax_entries: list[dict[str, Any]] = []
    for name, member in sorted(inspect.getmembers(Axes)):
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            ax_entries.append(
                build_entry(
                    slug=make_slug("ax", name),
                    symbol=f"ax.{name}",
                    name=name,
                    lang="python",
                    section="Python Axes",
                    group="Formatting & axes state",
                    kind="property",
                    obj=member.fget,
                    drop_first=True,
                )
            )
        elif callable(member):
            ax_entries.append(
                build_entry(
                    slug=make_slug("ax", name),
                    symbol=f"ax.{name}",
                    name=name,
                    lang="python",
                    section="Python Axes",
                    group=classify_axes_method(name),
                    kind="method",
                    obj=member,
                    drop_first=True,
                )
            )

    return {"top_level": top_entries, "figure": fig_entries, "axes": ax_entries}


def extract_rust_api() -> list[dict[str, Any]]:
    src = (REPO_ROOT / "crates" / "plotato" / "src" / "lib.rs").read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    current_owner = "plotato"
    lines = src.splitlines()
    for i, line in enumerate(lines):
        m_impl = re.match(r"^\s*impl(?:<[^>]+>)?\s+(\w+)", line)
        if m_impl:
            current_owner = m_impl.group(1)
        m_fn = re.match(r"^\s*pub fn (\w+)\s*\((.*)", line)
        if m_fn:
            fn_name = m_fn.group(1)
            sig_parts = [line.strip()]
            j = i + 1
            while "{" not in sig_parts[-1] and j < min(i + 10, len(lines)):
                sig_parts.append(lines[j].strip())
                j += 1
            sig = re.sub(r"\s+", " ", " ".join(sig_parts).split("{")[0].strip())
            docs: list[str] = []
            k = i - 1
            while k >= 0 and lines[k].strip().startswith("///"):
                docs.insert(0, lines[k].strip().lstrip("/").strip())
                k -= 1
            desc = " ".join(docs).strip()
            owner = "plotato" if fn_name == "subplots" else current_owner
            entries.append(
                build_entry(
                    slug=make_slug(f"rust-{owner.lower()}", fn_name),
                    symbol=f"{owner}::{fn_name}",
                    name=fn_name,
                    lang="rust",
                    section="Rust crate",
                    group=owner,
                    kind="fn",
                    raw_sig=sig,
                    raw_desc=desc,
                )
            )
    return entries


def extract_julia_api() -> list[dict[str, Any]]:
    src = (REPO_ROOT / "julia" / "src" / "Plotato.jl").read_text(encoding="utf-8")
    m_exp = re.search(r"export\s+([\s\S]*?)\n\n", src)
    exported: list[str] = []
    if m_exp:
        exported = [tok.strip() for tok in m_exp.group(1).replace("\n", ",").split(",") if tok.strip()]

    entries: list[dict[str, Any]] = []
    for sym in exported:
        m_fn = re.search(rf"function\s+{re.escape(sym)}\s*\(([^)]*)\)", src)
        sig = f"{sym}({re.sub(r'\s+', ' ', m_fn.group(1)).strip()})" if m_fn else sym
        desc = ""
        if m_fn:
            prefix = src[: m_fn.start()].rstrip()
            if prefix.endswith('"""'):
                doc_start = prefix.rfind('"""', 0, len(prefix) - 3)
                if doc_start != -1:
                    for dl in prefix[doc_start + 3 : -3].strip().splitlines():
                        s = dl.strip()
                        if s and not s.startswith(sym):
                            desc = s
                            break
        group = "Export" if sym in ("to_svg", "to_png", "to_pdf", "to_html", "savefig") else (
            "Plotting" if sym.endswith("!") and sym not in ("free!", "set_library!") else "Figure & runtime"
        )
        entries.append(
            build_entry(
                slug=make_slug("julia", sym.replace("!", "_bang")),
                symbol=f"Plotato.{sym}",
                name=sym,
                lang="julia",
                section="Julia (Plotato.jl)",
                group=group,
                kind="function" if m_fn else "type",
                raw_sig=sig,
                raw_desc=desc,
            )
        )
    return entries


def extract_c_abi() -> list[dict[str, Any]]:
    src = (REPO_ROOT / "include" / "plotato.h").read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    for m in re.finditer(r"(/\*\*[\s\S]*?\*/)?\s*([A-Za-z_][A-Za-z0-9_*\s]+?)\s*(plotato_[a-z0-9_]+)\s*\(([^;]*)\);", src):
        raw_doc, ret, name, args = m.group(1) or "", m.group(2).strip(), m.group(3), m.group(4)
        sig = re.sub(r"\s+", " ", f"{ret} {name}({args.strip()})")
        desc = ""
        if raw_doc:
            for line in raw_doc.splitlines():
                s = line.strip().lstrip("/*").rstrip("*/").strip()
                if s:
                    desc = s
                    break
        group = "Rendering" if "render" in name else ("Memory & errors" if ("free" in name or "error" in name) else "Figure & series")
        entries.append(
            build_entry(
                slug=make_slug("c", name),
                symbol=name,
                name=name,
                lang="c-abi",
                section="C99 ABI",
                group=group,
                kind="c-fn",
                raw_sig=sig,
                raw_desc=desc,
            )
        )
    return entries


def main() -> None:
    py = extract_python_api()
    rs = extract_rust_api()
    jl = extract_julia_api()
    c_abi = extract_c_abi()

    # Ensure slugs are strictly unique
    seen: set[str] = set()
    all_entries = py["axes"] + py["figure"] + py["top_level"] + rs + jl + c_abi
    for e in all_entries:
        base = e["slug"]
        s = base
        idx = 2
        while s in seen:
            s = f"{base}-{idx}"
            idx += 1
        e["slug"] = s
        seen.add(s)

    payload = {
        "counts": {
            "python_top": len(py["top_level"]),
            "python_figure": len(py["figure"]),
            "python_axes": len(py["axes"]),
            "python_total": len(py["top_level"]) + len(py["figure"]) + len(py["axes"]),
            "rust": len(rs),
            "julia": len(jl),
            "c_abi": len(c_abi),
            "all": len(all_entries),
        },
        "python": py,
        "rust": rs,
        "julia": jl,
        "c_abi": c_abi,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Generated rich API reference:", payload["counts"])
    cq = next(e for e in py["axes"] if e["name"] == "curved_quiver")
    print(f"Sample ax.curved_quiver -> slug={cq['slug']}, params={len(cq['params'])}, icon={cq['icon']}")


if __name__ == "__main__":
    main()
