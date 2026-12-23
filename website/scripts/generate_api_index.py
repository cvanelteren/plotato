#!/usr/bin/env python3
"""Introspect Plotato's real public API across Python, Rust, Julia, and C ABI.

Resolves delegated plotting helpers (extra_plots, plot_types, plot3d), extracts
real parameters, types, defaults, return annotations, curated parameter docs,
runnable examples, and live Plotato SVG previews.

Writes website/src/data/api_reference.json for /api and /api/[slug].
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from julia_source import read_julia_source

REPO_ROOT = Path(__file__).resolve().parents[2]
try:
    import plotato as plt  # noqa: E402
except ImportError:
    if str(REPO_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python"))
    import plotato as plt  # noqa: E402
from plotato import bio, chem, extra_plots, plot3d, plot_types, sci_proj  # noqa: E402
from plotato.axes import Axes  # noqa: E402
from plotato.figure import Figure  # noqa: E402

OUT_JSON = REPO_ROOT / "website" / "src" / "data" / "api_reference.json"
EXPLORER_ASTRO = (
    REPO_ROOT / "website" / "src" / "components" / "ApiNetworkExplorer.astro"
)
SCI_SUBMODULES: tuple[tuple[str, Any, str], ...] = (
    ("sci_proj", sci_proj, "Scientific projections (plotato.sci_proj)"),
    ("chem", chem, "Chemistry & spectroscopy (plotato.chem)"),
    ("bio", bio, "Biosciences & clinical (plotato.bio)"),
)

# Map symbol name -> generated Plotato SVG preview in website/public/generated/plot_types/
ICON_MAP: dict[str, str] = {
    # 1D & relational
    "plot": "/generated/plot_types/plot.svg",
    "line": "/generated/plot_types/plot.svg",
    "plotx": "/generated/plot_types/plotx.svg",
    "linex": "/generated/plot_types/plotx.svg",
    "scatter": "/generated/plot_types/scatter.svg",
    "scatterx": "/generated/plot_types/scatterx.svg",
    "step": "/generated/plot_types/step.svg",
    "stepx": "/generated/plot_types/stepx.svg",
    "bar": "/generated/plot_types/bar.svg",
    "barh": "/generated/plot_types/barh.svg",
    "bar_label": "/generated/plot_types/bar.svg",
    "broken_barh": "/generated/plot_types/broken_barh.svg",
    "area": "/generated/plot_types/area.svg",
    "areax": "/generated/plot_types/areax.svg",
    "fill": "/generated/plot_types/fill.svg",
    "fill_between": "/generated/plot_types/fill_between.svg",
    "fill_betweenx": "/generated/plot_types/fill_betweenx.svg",
    "stackplot": "/generated/plot_types/stackplot.svg",
    "stairs": "/generated/plot_types/stairs.svg",
    "stem": "/generated/plot_types/stem.svg",
    "stemx": "/generated/plot_types/stemx.svg",
    "parametric": "/generated/plot_types/parametric.svg",
    "lollipop": "/generated/plot_types/lollipop.svg",
    "lollipoph": "/generated/plot_types/lollipoph.svg",
    "errorbar": "/generated/plot_types/errorbar.svg",
    "eventplot": "/generated/plot_types/eventplot.svg",
    "pie": "/generated/plot_types/pie.svg",
    "pie_label": "/generated/plot_types/pie.svg",
    "hlines": "/generated/plot_types/hlines.svg",
    "vlines": "/generated/plot_types/vlines.svg",
    "axhline": "/generated/plot_types/axhline.svg",
    "axvline": "/generated/plot_types/axvline.svg",
    "axline": "/generated/plot_types/axhline.svg",
    "axhspan": "/generated/plot_types/axhspan.svg",
    "axvspan": "/generated/plot_types/axvspan.svg",
    "semilogx": "/generated/plot_types/semilogx.svg",
    "semilogy": "/generated/plot_types/semilogx.svg",
    "loglog": "/generated/plot_types/semilogx.svg",
    "acorr": "/generated/plot_types/acorr.svg",
    "xcorr": "/generated/plot_types/acorr.svg",
    "psd": "/generated/plot_types/psd.svg",
    "csd": "/generated/plot_types/psd.svg",
    "cohere": "/generated/plot_types/psd.svg",
    "magnitude_spectrum": "/generated/plot_types/psd.svg",
    "phase_spectrum": "/generated/plot_types/psd.svg",
    "angle_spectrum": "/generated/plot_types/psd.svg",
    "specgram": "/generated/plot_types/specgram.svg",
    "table": "/generated/plot_types/table.svg",
    # Distributions & stats
    "raincloud": "/generated/plot_types/raincloud.svg",
    "ridgeline": "/generated/plot_types/ridgeline.svg",
    "ridgelineh": "/generated/plot_types/ridgelineh.svg",
    "violinplot": "/generated/plot_types/violin.svg",
    "violin": "/generated/plot_types/violin.svg",
    "violinh": "/generated/plot_types/violinh.svg",
    "violinploth": "/generated/plot_types/violinh.svg",
    "boxplot": "/generated/plot_types/box.svg",
    "box": "/generated/plot_types/box.svg",
    "boxh": "/generated/plot_types/boxh.svg",
    "boxploth": "/generated/plot_types/boxh.svg",
    "bxp": "/generated/plot_types/box.svg",
    "beeswarm": "/generated/plot_types/beeswarm.svg",
    "swarmplot": "/generated/plot_types/beeswarm.svg",
    "stripplot": "/generated/plot_types/beeswarm.svg",
    "hist": "/generated/plot_types/hist.svg",
    "histh": "/generated/plot_types/histh.svg",
    "hist2d": "/generated/plot_types/hist2d.svg",
    "ecdf": "/generated/plot_types/ecdf.svg",
    "kde": "/generated/plot_types/kde.svg",
    "kdeplot": "/generated/plot_types/kde.svg",
    "volcano": "/generated/plot_types/volcano.svg",
    "forest": "/generated/plot_types/forest.svg",
    "qqplot": "/generated/plot_types/qqplot.svg",
    "bland_altman": "/generated/plot_types/bland_altman.svg",
    "parallel_coords": "/generated/plot_types/parallel_coords.svg",
    "parallel_coordinates": "/generated/plot_types/parallel_coords.svg",
    # 2D & scalar fields
    "contour": "/generated/plot_types/contour.svg",
    "clabel": "/generated/plot_types/contour.svg",
    "contourf": "/generated/plot_types/contourf.svg",
    "pcolor": "/generated/plot_types/pcolor.svg",
    "pcolormesh": "/generated/plot_types/pcolormesh.svg",
    "pcolorfast": "/generated/plot_types/pcolormesh.svg",
    "heatmap": "/generated/plot_types/heatmap.svg",
    "imshow": "/generated/plot_types/imshow.svg",
    "matshow": "/generated/plot_types/matshow.svg",
    "spy": "/generated/plot_types/spy.svg",
    "hexbin": "/generated/plot_types/hexbin.svg",
    "tricontour": "/generated/plot_types/tricontour.svg",
    "tricontourf": "/generated/plot_types/tricontourf.svg",
    "tripcolor": "/generated/plot_types/tripcolor.svg",
    "triplot": "/generated/plot_types/triplot.svg",
    "plot_corr": "/generated/plot_types/taylor.svg",
    "scatter_corr": "/generated/plot_types/taylor.svg",
    # Vectors, networks & trees
    "graph": "/generated/plot_types/graph.svg",
    "curved_quiver": "/generated/plot_types/curved_quiver.svg",
    "streamplot": "/generated/plot_types/streamplot.svg",
    "stream": "/generated/plot_types/streamplot.svg",
    "quiver": "/generated/plot_types/quiver.svg",
    "quiverkey": "/generated/plot_types/quiverkey.svg",
    "barbs": "/generated/plot_types/barbs.svg",
    "chord": "/generated/plot_types/chord_diagram.svg",
    "chord_diagram": "/generated/plot_types/chord_diagram.svg",
    "ribbon": "/generated/plot_types/chord_diagram.svg",
    "sankey": "/generated/plot_types/sankey.svg",
    "treemap": "/generated/plot_types/treemap.svg",
    "phylogeny": "/generated/plot_types/phylogeny.svg",
    "radar": "/generated/plot_types/radar.svg",
    "radar_chart": "/generated/plot_types/radar.svg",
    "ternary": "/generated/plot_types/ternary.svg",
    "circos": "/generated/plot_types/circos.svg",
    "circos_bed": "/generated/plot_types/circos.svg",
    "bed": "/generated/plot_types/circos.svg",
    # Dynamical systems
    "fixed_points": "/generated/plot_types/fixed_points.svg",
    "equilibria": "/generated/plot_types/fixed_points.svg",
    "bifurcation": "/generated/plot_types/bifurcation.svg",
    "trajectory": "/generated/plot_types/trajectory.svg",
    # 3D plotting
    "plot3d": "/generated/plot_types/plot3d.svg",
    "line3d": "/generated/plot_types/plot3d.svg",
    "scatter3d": "/generated/plot_types/scatter3d.svg",
    "plot_surface": "/generated/plot_types/plot_surface.svg",
    "plot_wireframe": "/generated/plot_types/plot_surface.svg",
    "mesh3d": "/generated/plot_types/plot_surface.svg",
    "plot_trisurf": "/generated/plot_types/plot_surface.svg",
    "bar3d": "/generated/plot_types/bar3d.svg",
    "quiver3d": "/generated/plot_types/quiver3d.svg",
    "contour3d": "/generated/plot_types/contour3d.svg",
    "voxels": "/generated/plot_types/voxels.svg",
    # Guides, panels & twins
    "colorbar": "/generated/plot_types/colorbar.svg",
    "legend": "/generated/plot_types/legend.svg",
    "add_legend": "/generated/plot_types/legend.svg",
    "catlegend": "/generated/plot_types/legend.svg",
    "entrylegend": "/generated/plot_types/legend.svg",
    "geolegend": "/generated/plot_types/legend.svg",
    "numlegend": "/generated/plot_types/legend.svg",
    "sizelegend": "/generated/plot_types/legend.svg",
    "twinx": "/generated/plot_types/twinx.svg",
    "alty": "/generated/plot_types/twinx.svg",
    "dualy": "/generated/plot_types/twinx.svg",
    "secondary_yaxis": "/generated/plot_types/twinx.svg",
    "twiny": "/generated/plot_types/twiny.svg",
    "altx": "/generated/plot_types/twiny.svg",
    "dualx": "/generated/plot_types/twiny.svg",
    "secondary_xaxis": "/generated/plot_types/twiny.svg",
    "inset_axes": "/generated/plot_types/inset_axes.svg",
    "inset": "/generated/plot_types/inset_axes.svg",
    "indicate_inset_zoom": "/generated/plot_types/inset_axes.svg",
    "hawkeye": "/generated/plot_types/inset_axes.svg",
    "panel": "/generated/plot_types/panel.svg",
    "panel_axes": "/generated/plot_types/panel.svg",
    "card": "/generated/plot_types/card.svg",
    # Text & patches
    "annotate": "/generated/plot_types/annotate.svg",
    "adjust_text": "/generated/plot_types/annotate.svg",
    "arrow": "/generated/plot_types/annotate.svg",
    "text": "/generated/plot_types/annotate.svg",
    "curvedtext": "/generated/plot_types/annotate.svg",
    "add_patch": "/generated/plot_types/add_patch.svg",
    "add_rect": "/generated/plot_types/add_patch.svg",
    "add_circle": "/generated/plot_types/add_patch.svg",
    "add_polygon": "/generated/plot_types/fill.svg",
    "add_line": "/generated/plot_types/plot.svg",
    "add_collection": "/generated/plot_types/scatter.svg",
    "add_artist": "/generated/plot_types/add_patch.svg",
    # Geo & astronomy (WCS)
    "choropleth": "/generated/plot_types/choropleth.svg",
    "basemap": "/generated/plot_types/proj_robin.svg",
    "great_circle": "/generated/plot_types/proj_robin.svg",
    "tissot": "/generated/plot_types/proj_robin.svg",
    "north_arrow": "/generated/plot_types/proj_robin.svg",
    "geo_scalebar": "/generated/plot_types/proj_robin.svg",
    "haversine_km": "/generated/plot_types/proj_robin.svg",
    "builtin_countries": "/generated/plot_types/proj_robin.svg",
    "available_basemaps": "/generated/plot_types/proj_robin.svg",
    "coastlines": "/generated/plot_types/proj_robin.svg",
    "add_beam": "/generated/plot_types/wcs.svg",
    "add_scalebar": "/generated/plot_types/wcs.svg",
    "pixel_to_world": "/generated/plot_types/wcs.svg",
    "world_to_pixel": "/generated/plot_types/wcs.svg",
    "get_coords_overlay": "/generated/plot_types/wcs.svg",
    # Projection constructors
    "Robinson": "/generated/plot_types/proj_robin.svg",
    "EqualEarth": "/generated/plot_types/proj_robin.svg",
    "Mollweide": "/generated/plot_types/proj_robin.svg",
    "PlateCarree": "/generated/plot_types/proj_robin.svg",
    "Miller": "/generated/plot_types/proj_robin.svg",
    "EckertIV": "/generated/plot_types/proj_robin.svg",
    "KavrayskiyVII": "/generated/plot_types/proj_robin.svg",
    "WinkelTripel": "/generated/plot_types/proj_robin.svg",
    "AlbersEqualArea": "/generated/plot_types/proj_robin.svg",
    "LambertConformal": "/generated/plot_types/proj_robin.svg",
    "Mercator": "/generated/plot_types/proj_robin.svg",
    "TransverseMercator": "/generated/plot_types/proj_robin.svg",
    "RotatedPole": "/generated/plot_types/proj_robin.svg",
    "AzimuthalEquidistant": "/generated/plot_types/proj_robin.svg",
    "LambertAzimuthalEqualArea": "/generated/plot_types/proj_robin.svg",
    "Orthographic": "/generated/plot_types/proj_ortho.svg",
    "Geostationary": "/generated/plot_types/proj_ortho.svg",
    "NorthPolarStereo": "/generated/plot_types/proj_ortho.svg",
    "SouthPolarStereo": "/generated/plot_types/proj_ortho.svg",
    "Stereographic": "/generated/plot_types/proj_ortho.svg",
    # Scientific projections
    "stereonet": "/generated/plot_types/stereonet.svg",
    "stereonet_grid": "/generated/plot_types/stereonet.svg",
    "stereonet_planes": "/generated/plot_types/stereonet.svg",
    "stereonet_poles": "/generated/plot_types/stereonet.svg",
    "stereonet_small_circle": "/generated/plot_types/stereonet.svg",
    "ipf_triangle": "/generated/plot_types/stereonet.svg",
    "smith": "/generated/plot_types/smith.svg",
    "smith_grid": "/generated/plot_types/smith.svg",
    "smith_impedance": "/generated/plot_types/smith.svg",
    "skewt": "/generated/plot_types/skewt.svg",
    "skewt_grid": "/generated/plot_types/skewt.svg",
    "skewt_sounding": "/generated/plot_types/skewt.svg",
    "poincare": "/generated/plot_types/poincare.svg",
    "poincare_grid": "/generated/plot_types/poincare.svg",
    "poincare_geodesics": "/generated/plot_types/poincare.svg",
    "poincare_nodes": "/generated/plot_types/poincare.svg",
    "quaternary": "/generated/plot_types/quaternary.svg",
    "quaternary_frame": "/generated/plot_types/quaternary.svg",
    "quaternary_scatter": "/generated/plot_types/quaternary.svg",
    "quaternary_line": "/generated/plot_types/quaternary.svg",
    "broken_axes": "/generated/plot_types/broken_axes.svg",
    "broken_axis": "/generated/plot_types/broken_axes.svg",
    # Chemistry & spectroscopy
    "energy_diagram": "/generated/plot_types/energy_diagram.svg",
    "nmr_spectrum": "/generated/plot_types/nmr_spectrum.svg",
    "ir_spectrum": "/generated/plot_types/ir_spectrum.svg",
    "ms_mirror": "/generated/plot_types/ms_mirror.svg",
    "spectrum": "/generated/plot_types/nmr_spectrum.svg",
    "cyclic_voltammetry": "/generated/plot_types/cyclic_voltammetry.svg",
    "nyquist": "/generated/plot_types/nyquist.svg",
    "bode": "/generated/plot_types/nyquist.svg",
    "arrhenius": "/generated/plot_types/arrhenius.svg",
    "tie_line": "/generated/plot_types/ternary.svg",
    "molecule2d": "/generated/plot_types/molecule2d.svg",
    "ce": "/generated/plot_types/molecule2d.svg",
    "format_chem": "/generated/plot_types/molecule2d.svg",
    # Biosciences & clinical
    "stat_annotate": "/generated/plot_types/stat_annotate.svg",
    "clustermap": "/generated/plot_types/clustermap.svg",
    "hierarchical_cluster": "/generated/plot_types/clustermap.svg",
    "kaplan_meier": "/generated/plot_types/kaplan_meier.svg",
    "dose_response": "/generated/plot_types/dose_response.svg",
    "manhattan": "/generated/plot_types/manhattan.svg",
    "miami": "/generated/plot_types/manhattan.svg",
    "dotplot": "/generated/plot_types/dotplot.svg",
    "upset": "/generated/plot_types/upset.svg",
    "gene_track": "/generated/plot_types/gene_track.svg",
    "seqlogo": "/generated/plot_types/seqlogo.svg",
    "phylo_tree": "/generated/plot_types/phylogeny.svg",
    "oncoprint": "/generated/plot_types/oncoprint.svg",
    "waterfall": "/generated/plot_types/bar.svg",
    "swimmer": "/generated/plot_types/barh.svg",
    "ramachandran": "/generated/plot_types/ramachandran.svg",
    "cytometry_gate": "/generated/plot_types/cytometry_gate.svg",
    "LogicleScale": "/generated/plot_types/cytometry_gate.svg",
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
    "log2fc": "Log2 fold-change values for each feature on the x-axis.",
    "pvalues": "Raw or adjusted p-values plotted as -log10(p) on the y-axis.",
    "fc_thresh": "Absolute log2 fold-change threshold separating significant points.",
    "p_thresh": "Significance p-value threshold for the horizontal cutoff line.",
    "top_n_labels": "Maximum number of top significant points to annotate with labels.",
    "estimates": "Point estimates (effect sizes, odds ratios, or mean differences) for each study.",
    "ci_low": "Lower confidence interval bounds matching estimates.",
    "ci_high": "Upper confidence interval bounds matching estimates.",
    "weights": "Optional study weights scaling square marker area.",
    "null_value": "Reference null-effect coordinate for the vertical dashed line (0.0 or 1.0).",
    "show_pooled": "Compute and append a pooled inverse-variance summary diamond when True.",
    "samples": "1D sample values compared against theoretical Normal quantiles.",
    "quartile_line": "Fit the reference line through the 25th and 75th percentiles when True.",
    "show_ci": "Draw a pointwise normal confidence band around the reference line when True.",
    "ci_level": "Confidence level for the Q-Q band (default 0.95).",
    "m1": "First measurement array for Bland-Altman method comparison.",
    "m2": "Second paired measurement array compared against m1.",
    "loa_sd": "Standard deviation multiplier for limits of agreement (default 1.96).",
    "columns": "Ordered axis labels for each column in a parallel coordinates plot.",
    "curved": "Connect adjacent axes with smooth cubic Bezier curves when True.",
    "split": "When True with exactly 2 hue levels, draw paired back-to-back split half violins (first hue on 'low', second on 'high') sharing each category position.",
    "stability": "Per-point stability classification sequence: 'stable' (filled circle), 'unstable' (open circle), 'saddle' / 'half-stable' (left half-filled circle), 'bifurcation' (diamond), bool, or integer code (1, -1, 0, 2).",
    "stable": "Boolean or integer sequence (True/non-zero = stable solid segment, False/0 = unstable dashed segment) matching x and y.",
    "bifurcation_color": "Accent color for bifurcation diamond markers (defaults to warm copper #d95f2b).",
    "bifurcation_size": "Marker area in points squared for automatically placed bifurcation diamonds (default 48.0).",
    "show_legend": "Attach legend entries for each stability class present when True (defaults to True when legend= is set).",
    "stable_label": "Legend label attached to stable fixed points or the first stable bifurcation branch (default 'Stable').",
    "unstable_label": "Legend label attached to unstable fixed points or the first unstable bifurcation branch (default 'Unstable').",
    "saddle_label": "Legend label attached to saddle / half-stable fixed points (default 'Saddle / half-stable').",
    "bifurcation_label": "Legend label attached to bifurcation diamond markers (default 'Bifurcation').",
    "unstable_color": "Optional separate stroke color for unstable bifurcation segments (defaults to color).",
    "unstable_ls": "Shorthand linestyle for unstable bifurcation segments (default '--').",
    "unstable_linestyle": "Line style for unstable bifurcation segments (overrides unstable_ls when set).",
    "mark_bifurcations": "Automatically place bifurcation diamond markers at stability-flip transitions when True (default True).",
    "arrows": "Number of evenly spaced directional arrowheads placed along normalized arc length (default 3).",
    "n_arrows": "Alias for arrows specifying the number of arc-length directional arrowheads (overrides arrows when set).",
    "arrow_positions": "Optional explicit sequence of normalized arc-length fractions in (0, 1) overriding arrows / n_arrows.",
    "start_marker": "Draw an open circle marker at the trajectory's initial state when True.",
    "end_marker": "Draw a filled circle marker at the trajectory's final state when True.",
    "preset": "Cartographic basemap preset name ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint', or alias).",
    "lon0": "Starting longitude in degrees East.",
    "lat0": "Starting latitude in degrees North.",
    "lon1": "Destination longitude in degrees East.",
    "lat1": "Destination latitude in degrees North.",
    "lons": "Sequence of center longitudes in degrees East.",
    "lats": "Sequence of center latitudes in degrees North matching lons.",
    "radius_km": "True spherical geodesic radius of each Tissot indicatrix circle in kilometers (default 500.0).",
    "n_points": "Number of spherical interpolation vertices sampled along each geodesic arc or Tissot circle.",
    "endpoint_markers": "Draw markers at great-circle origin and destination coordinates when True.",
    "marker_size": "Endpoint marker area in points squared.",
    "geometries": "Country mapping/sequence (with country=True), GeoJSON string or mapping, GeoDataFrame, or polygon rings.",
    "geojson": "GeoJSON document string (FeatureCollection, Feature, Polygon, MultiPolygon, or GeometryCollection).",
    "value_property": "Feature property key holding numeric scalar values in a GeoJSON choropleth.",
    "country": "Match geometries against the 177 bundled Natural Earth 110m countries by ISO-A3, ISO-A2, name, or alias when True.",
    "edgewidth": "Outline stroke width in typographic points.",
    "missing_color": "Fill color for features with missing or NaN values (defaults to a theme-aware neutral fill).",
    "missing_alpha": "Fill opacity between 0.0 and 1.0 for features with missing or NaN values.",
    "missing_kw": "Optional styling dictionary for features with missing or NaN values (such as facecolor or alpha).",
    "x_frac": "Horizontal overlay anchor in axes-fraction coordinates [0, 1].",
    "y_frac": "Vertical overlay anchor in axes-fraction coordinates [0, 1].",
    "size_frac": "Overlay size in axes-fraction units.",
    "units": "Distance unit for a geographic scalebar: 'km' (or 'kilometers') or 'mi' (or 'miles').",
    "segments": "Number of alternating light and dark divisions along a geographic scalebar (default 4).",
    "accent_color": "Secondary fill color for the two-tone compass North arrow (auto-contrasts when None).",
    "bg_color": "Secondary alternating segment color for the geographic scalebar (auto-contrasts when None).",
    "backend": "Target render backend ('auto', 'wgpu-quality', 'wgpu-fast', 'cpu', 'svg', 'pdf', 'typst', 'html').",
    "kwargs": "Additional formatting, styling, or backend keyword arguments.",
    "args": "Positional data or format-string arguments.",
}

# Curated runnable examples for flagship symbols (NetworkX-style copyable tutorials)
CURATED_EXAMPLES: dict[str, dict[str, Any]] = {
    "ax.datashade": {
        "notes": "Aggregates millions of 2D points, polylines, or categorical point clouds onto a pixel grid in a single zero-copy Rust pass with perceptual transfer functions (`eq_hist`, `log`, `cbrt`, `linear`, `power`), optional circular spreading (`spread`, `dynspread`), and transparent-background compositing across SVG, PDF, CPU PNG, WGPU, Typst, and HTML backends.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(42)
x = rng.standard_normal(200_000)
y = 0.6 * x + rng.standard_normal(200_000) * 0.8

fig, ax = plt.subplots(figsize=(5, 3.5))
m = ax.datashade(x, y, cmap="fire", how="eq_hist", colorbar="r")
ax.format(title="200k-point pure-Rust datashade", xlabel="x", ylabel="y")
fig.save("datashade.png")""",
        "returns": "Mappable handle carrying vmin, vmax, colormap, and total_binned for colorbar binding.",
    },
    "ax.adjust_text": {
        "notes": "Runs Plotato's pure-Rust deterministic bounding-box separation and force-directed solver directly in plot-box typographic points (respecting linear, log, and symlog scales). Automatically collects scatter/line points as obstacles when `obstacles=None`, clamps labels strictly inside the axes frame, and draws leader arrows for displaced labels.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0.42, 0.58, 12)
y = 0.50 + 0.04 * np.sin(np.linspace(0, 3.0, 12))
labels = [f"Gene{i + 1}" for i in range(len(x))]

fig, ax = plt.subplots(journal="nature", columns=1.5)
ax.scatter(x, y, s=18, color="#2b5b84")
ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), title="Collision-free labels")
ax.adjust_text(x, y, labels, pad_pt=2.5, draw_arrows=True)
fig.save("adjust_text.svg")""",
        "returns": "List of placed label dicts containing anchor_x, anchor_y, label_x, label_y, text, displaced_pt, and needs_arrow.",
    },
    "plt.adjust_text": {
        "notes": "Top-level convenience helper forwarding to `ax.adjust_text(x, y, labels, **kwargs)`.",
        "example": """import plotato as plt

x = [0.48, 0.50, 0.52, 0.51]
y = [0.50, 0.51, 0.49, 0.52]
fig, ax = plt.subplots()
ax.scatter(x, y)
plt.adjust_text(ax, x, y, ["TP53", "BRCA1", "EGFR", "MYC"])
fig.save("adjust_text_top.svg")""",
        "returns": "List of placed label dicts.",
    },
    "plt.journal_preset": {
        "notes": "Returns exact physical column dimensions (mm and inches), print DPI (300), font family stack, label/tick/panel font sizes, and stroke weights for Nature, Science, PNAS, IEEE, APS, Cell, The Lancet, and NEJM.",
        "example": """import plotato as plt

spec = plt.journal_preset("nature", columns=2)
print(spec["width_mm"], spec["width_in"], spec["dpi"], spec["font_family"])

fig, ax = plt.subplots(journal="nature", columns=2)
ax.plot([0, 1, 2, 3], [0.2, 1.4, 1.1, 2.3])
fig.save("nature_2col.pdf")""",
        "returns": "Dictionary of exact physical dimensions and typography parameters.",
    },
    "plt.available_journals": {
        "notes": "Lists the 8 canonical built-in publication journal presets supported by `plt.journal_preset`, `plt.subplots(..., journal=...)`, and `fig.apply_journal(...)`.",
        "example": """import plotato as plt

print(plt.available_journals())""",
        "returns": "List of canonical journal preset names.",
    },
    "fig.apply_journal": {
        "notes": "Applies a curated publication journal layout preset (`nature`, `science`, `pnas`, `ieee`, `aps`, `cell`, `lancet`, `nejm`) to an existing figure, updating its physical size, 300 DPI print target, and typography/stroke theme.",
        "example": """import plotato as plt

fig, ax = plt.subplots(1, 2)
fig.apply_journal("ieee", columns=2, aspect=2.1)
ax[0].plot([0, 1, 2], [0, 1, 0.5])
ax[1].plot([0, 1, 2], [1, 0.4, 1.2])
fig.save("ieee_2col.pdf")""",
        "returns": "The updated Figure for chaining.",
    },
    "fig.check": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter directly against the FigureSpec and solved LayoutResult: CVD palette separability (Protanopia/Deuteranopia/Tritanopia), rainbow colormap risks, WCAG 2.1 text contrast, minimum font sizes, journal column widths, missing axis labels, overlapping tick labels, canvas clipping, panel/guide overlaps, and legend completeness.",
        "example": """import plotato as plt

fig, ax = plt.subplots(journal="nature", columns=1)
ax.plot([0, 1, 2, 3], [0.2, 1.1, 0.9, 1.8], label="Control")
ax.plot([0, 1, 2, 3], [0.4, 0.8, 1.5, 1.2], label="Treatment")
ax.format(xlabel="Time (s)", ylabel="Signal (mV)", title="Dose Response")
ax.legend()

report = fig.check(journal="nature", cvd=True)
print(report)
assert report.ok""",
        "returns": "CheckReport with `.ok`, `.score` (0-100), `.findings`, `.errors`, `.warnings`, `.to_dict()`, and `.to_json()`.",
    },
    "fig.simulate_cvd": {
        "notes": "Renders the figure via the pure-Rust CPU rasterizer and applies physiologically accurate Machado et al. (2009) linearized-sRGB Color Vision Deficiency simulation (or ITU-R BT.709 achromatopsia) directly to the RGBA pixels before PNG encoding.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.5, 1.5, 1.0], color="#dc1e1e", label="Red")
ax.plot([0, 1, 2], [0.8, 1.1, 1.7], color="#1ea028", label="Green")
ax.legend()

png_bytes = fig.simulate_cvd("deuteranopia", severity=1.0, dpi=150)""",
        "returns": "PNG-encoded image bytes of the simulated figure.",
    },
    "fig.cvd_preview": {
        "notes": "Renders the figure once in pure Rust and composes a 2x2 side-by-side comparison plate showing Normal Vision, Protanopia, Deuteranopia, and Tritanopia.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2, 3], [1.0, 2.2, 1.8, 2.9], label="Series A")
ax.plot([0, 1, 2, 3], [0.6, 1.3, 2.4, 2.1], label="Series B")
ax.format(xlabel="Time (s)", ylabel="Response")
ax.legend()

preview = fig.cvd_preview(severity=1.0, dpi=120)
preview.save("cvd_preview.png")""",
        "returns": "A 2x2 comparison Figure ready for display or saving.",
    },
    "plt.simulate_cvd": {
        "notes": "Simulates Color Vision Deficiency (`protanopia`, `deuteranopia`, `tritanopia`, `achromatopsia`) on a hex/named color string, RGB/RGBA tuple, `(H, W, 3|4)` NumPy image array, or Plotato `Figure` using exact IEC 61966-2-1 linearization and Machado (2009) matrices.",
        "example": """import plotato as plt

sim_hex = plt.simulate_cvd("#dc1e1e", kind="deuteranopia", severity=1.0)
sim_rgb = plt.simulate_cvd((220, 30, 30), kind="protanopia", severity=0.8)
print(sim_hex, sim_rgb)""",
        "returns": "Simulated hex string, RGB/RGBA tuple, NumPy array, or PNG bytes matching the input type.",
    },
    "plt.wcag_contrast": {
        "notes": "Computes the exact WCAG 2.1 relative luminance contrast ratio `(L1 + 0.05) / (L2 + 0.05)` in `[1.0, 21.0]` using exact IEC 61966-2-1 sRGB linearization.",
        "example": """import plotato as plt

ratio = plt.wcag_contrast("#111827", "#ffffff")
print(f"WCAG contrast ratio: {ratio:.2f}:1")""",
        "returns": "Contrast ratio float in `[1.0, 21.0]`.",
    },
    "plt.perceptual_delta_e": {
        "notes": "Computes the exact CIE D65 L*a*b* CIEDE2000 perceptual color difference (ΔE*00) between two colors.",
        "example": """import plotato as plt

de = plt.perceptual_delta_e("#0072b2", "#e69f00")
print(f"CIEDE2000 ΔE*00 = {de:.2f}")""",
        "returns": "Perceptual color difference float in CIEDE2000 units.",
    },
    "plt.check_palette": {
        "notes": "Audits a categorical color palette or Plotato color cycle name for pairwise perceptual collapse under Protanopia, Deuteranopia, and Tritanopia.",
        "example": """import plotato as plt

audit = plt.check_palette("colorblind", severity=1.0, min_delta_e=12.0)
assert audit["ok"] is True
bad = plt.check_palette(["#dc1e1e", "#1ea028"])
print(bad["total_conflicts"])""",
        "returns": "Audit dictionary with `ok`, `colors`, `conflicts` per CVD type, and `total_conflicts`.",
    },
    "plt.CheckReport": {
        "notes": "Structured publication & accessibility audit report returned by `fig.check(...)`, featuring `.ok`, `.score`, `.findings`, `.errors`, `.warnings`, `.to_dict()`, `.to_json()`, and rich Jupyter HTML rendering.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
ax.format(xlabel="X", ylabel="Y")
report: plt.CheckReport = fig.check()
print(report.score, report.ok)""",
        "returns": "Immutable CheckReport dataclass.",
    },
    "plt.CheckFinding": {
        "notes": "Individual publication lint diagnostic inside `CheckReport.findings` with `code`, `severity`, `category`, `message`, `axes_index`, `suggestion`, and `details`.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], color="#dc1e1e")
ax.plot([0, 1], [1, 0], color="#1ea028")
for finding in fig.check().findings:
    print(finding.code, finding.severity, finding.message)""",
        "returns": "Immutable CheckFinding dataclass.",
    },
    # Rust curated CVD & publication linter examples
    "Figure::check": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter with default `CheckOptions`.",
        "example": """use plotato::{LegendLocation, subplots};

let mut fig = subplots(1, 1);
fig.axes(0)
    .plot(&[0.0, 1.0, 2.0], &[0.2, 1.4, 0.9], Some("Control"))
    .xlabel("Time (s)")
    .ylabel("Signal (mV)")
    .legend(LegendLocation::UpperLeft);
let report = fig.check();
assert!(report.ok);""",
        "returns": "CheckReport with ok, score, counts, findings, and summary.",
    },
    "Figure::check_with": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter with custom `CheckOptions` (journal target, CVD toggle/severity, minimum font size, contrast, ΔE*00).",
        "example": """use plotato::{CheckOptions, LegendLocation, subplots};

let mut fig = subplots(1, 1);
fig.journal_preset("nature", 1.0, None).unwrap();
fig.axes(0)
    .plot(&[0.0, 1.0, 2.0], &[0.2, 1.4, 0.9], Some("Control"))
    .xlabel("Time (s)")
    .ylabel("Signal (mV)")
    .legend(LegendLocation::UpperLeft);
let opts = CheckOptions {
    journal: Some("nature".to_string()),
    ..CheckOptions::default()
};
let report = fig.check_with(&opts);
assert!(report.ok);""",
        "returns": "CheckReport.",
    },
    "Figure::try_check_with": {
        "notes": "Fallible variant of `Figure::check_with` that returns `Err(PlotatoError)` when `CheckOptions` are invalid (unknown journal name or out-of-range severity/thresholds).",
        "example": """use plotato::{CheckOptions, subplots};

let mut fig = subplots(1, 1);
fig.axes(0)
    .plot(&[0.0, 1.0, 2.0], &[0.5, 1.2, 1.8], Some("Series"))
    .xlabel("X")
    .ylabel("Y");
let report = fig.try_check_with(&CheckOptions::default()).unwrap();
assert!(report.score <= 100);""",
        "returns": "Result<CheckReport, PlotatoError>.",
    },
    "Figure::to_cvd_png": {
        "notes": "Renders the figure via the pure-Rust CPU rasterizer and applies physiologically accurate Machado (2009) CVD simulation directly to RGBA pixels before PNG encoding.",
        "example": """use plotato::{CvdType, subplots};

let mut fig = subplots(1, 1);
fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.5, 1.5, 1.0], Some("Signal"));
let png_bytes = fig.to_cvd_png(CvdType::Deuteranopia, 1.0, 96.0).unwrap();
assert_eq!(&png_bytes[..8], b"\\x89PNG\\r\\n\\x1a\\n");""",
        "returns": "Result<Vec<u8>, PlotatoError> containing PNG bytes.",
    },
    # Julia curated CVD & publication linter examples
    "Plotato.check_figure": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter on a Julia `Figure` and returns the JSON `CheckReport`.",
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(3.5, 2.6), dpi=150.0)
plot!(ax, [0.0, 1.0, 2.0], [0.4, 1.5, 1.1]; label="Control")
format!(ax; xlabel="Time (s)", ylabel="Signal (mV)")
report_json = check_figure(fig; journal="nature", cvd=true)
free!(fig)""",
        "returns": "UTF-8 JSON String of the CheckReport.",
    },
    "Plotato.simulate_cvd": {
        "notes": "Simulates how an sRGB `(r, g, b)` color (`0..255`) appears under Protanopia, Deuteranopia, Tritanopia, or Achromatopsia at `severity` in `[0.0, 1.0]`.",
        "example": """using Plotato

r, g, b = simulate_cvd(220, 30, 30; kind="deuteranopia", severity=1.0)
r50, g50, b50 = simulate_cvd((255, 0, 0); kind="protanopia", severity=0.5)""",
        "returns": "NTuple{3, UInt8} simulated sRGB color.",
    },
    "Plotato.to_cvd_png": {
        "notes": "Renders a Julia `Figure` to PNG bytes with Machado (2009) CVD simulation applied to the rasterized RGBA pixels.",
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.0, 3.0), dpi=96.0)
plot!(ax, [0.0, 1.0, 2.0], [0.2, 1.4, 0.9]; label="Series", color="#dc1e1e")
png_bytes = to_cvd_png(fig; kind="deuteranopia", severity=1.0, dpi=96.0)
free!(fig)""",
        "returns": "Vector{UInt8} of PNG-encoded bytes.",
    },
    "Plotato.save_cvd_png": {
        "notes": "Renders a Julia `Figure` under CVD simulation and writes the PNG bytes to disk.",
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.0, 3.0), dpi=96.0)
plot!(ax, [0.0, 1.0, 2.0], [0.2, 1.4, 0.9]; label="Series", color="#dc1e1e")
out_path = joinpath(mktempdir(), "cvd_deutan.png")
save_cvd_png(fig, out_path; kind="deuteranopia", severity=1.0, dpi=96.0)
free!(fig)""",
        "returns": "String path written to disk.",
    },
    # C99 ABI curated CVD & publication linter examples
    "plotato_figure_check_json": {
        "notes": "Lints a `PlotatoFigure *` and returns a heap-allocated NUL-terminated JSON `CheckReport` string released with `plotato_string_free()`.",
        "example": """#include <stdbool.h>
#include <stddef.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 150.0);
    double x[3] = {0.0, 1.0, 2.0};
    double y[3] = {0.5, 1.5, 1.0};
    plotato_add_line(fig, 0, x, y, 3, "Series", "#0072b2", 1.5);
    char *report_json = plotato_figure_check_json(fig, "nature", true, 0.0);
    plotato_string_free(report_json);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "Heap-allocated NUL-terminated UTF-8 JSON string or NULL on error.",
    },
    "plotato_string_free": {
        "notes": "Releases a NUL-terminated UTF-8 string returned by `plotato_figure_check_json()`. Safe no-op on NULL.",
        "example": """#include <stdbool.h>
#include <stddef.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 150.0);
    char *report_json = plotato_figure_check_json(fig, NULL, true, 0.0);
    plotato_string_free(report_json);
    plotato_string_free(NULL);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "void.",
    },
    "plotato_figure_to_cvd_png": {
        "notes": "Renders a `PlotatoFigure *` under Machado (2009) CVD simulation into heap-allocated PNG bytes freed with `plotato_bytes_free()`.",
        "example": """#include <stddef.h>
#include <stdint.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 120.0);
    double x[3] = {0.0, 1.0, 2.0};
    double y[3] = {0.5, 1.5, 1.0};
    plotato_add_line(fig, 0, x, y, 3, "Red", "#dc1e1e", 1.5);
    size_t png_len = 0;
    uint8_t *png = plotato_figure_to_cvd_png(
        fig, PLOTATO_CVD_DEUTERANOPIA, 1.0, 96.0, &png_len
    );
    plotato_bytes_free(png, png_len);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "Heap-allocated PNG byte pointer or NULL on error.",
    },
    "plotato_bytes_free": {
        "notes": "Releases a `(ptr, len)` byte buffer returned by `plotato_figure_to_cvd_png()`. Safe no-op on NULL or zero length.",
        "example": """#include <stddef.h>
#include <stdint.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 120.0);
    size_t png_len = 0;
    uint8_t *png = plotato_figure_to_cvd_png(
        fig, PLOTATO_CVD_PROTANOPIA, 0.5, 96.0, &png_len
    );
    plotato_bytes_free(png, png_len);
    plotato_bytes_free(NULL, 0);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "void.",
    },
    "plotato_simulate_cvd_rgb": {
        "notes": "Simulates Color Vision Deficiency on a single sRGB `(r, g, b)` triplet (`0..255`) using Machado (2009) 0.1-spaced severity matrices.",
        "example": """#include <stdint.h>
#include "plotato.h"

int main(void) {
    uint8_t out_r = 0, out_g = 0, out_b = 0;
    int32_t rc = plotato_simulate_cvd_rgb(
        255, 0, 0, PLOTATO_CVD_DEUTERANOPIA, 0.5, &out_r, &out_g, &out_b
    );
    return rc == 0 ? 0 : 1;
}""",
        "returns": "0 on success, -1 on error.",
    },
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
    "plt.facet": {
        "notes": "Declarative DataFrame faceting across dict, pandas, polars, pyarrow, duckdb, narwhals, and xarray with consistent hue colors and a single shared figure-level legend.",
        "example": """import plotato as plt

data = {
    "x": [1, 2, 3, 1, 2, 3],
    "y": [1.2, 2.4, 3.1, 2.0, 2.9, 4.3],
    "panel": ["A", "A", "A", "B", "B", "B"],
    "group": ["ctrl", "treat", "ctrl", "ctrl", "treat", "treat"],
}
g = plt.facet(data, x="x", y="y", col="panel", hue="group", kind="scatter")
svg = g.to_svg()""",
        "returns": "A populated FacetGrid wrapping the Figure and SubplotGrid.",
    },
    "plt.FacetGrid": {
        "notes": "Imperative multi-panel grid for mapping arbitrary Plotato Axes methods or custom callbacks over tabular row, col, and hue subsets.",
        "example": """import plotato as plt

data = {
    "x": [1, 2, 3, 1, 2, 3],
    "y": [1.0, 2.1, 2.9, 1.5, 2.8, 3.7],
    "panel": ["A", "A", "A", "B", "B", "B"],
    "group": ["ctrl", "treat", "ctrl", "ctrl", "treat", "treat"],
}
g = plt.FacetGrid(data, col="panel", hue="group").map("scatter", "x", "y").add_legend()
svg = g.to_svg()""",
        "returns": "A FacetGrid instance supporting .map(), .map_dataframe(), .format(), and .add_legend().",
    },
    "plt.quarto": {
        "notes": "Submodule containing Plotato's native Quarto helpers: enable_quarto, disable_quarto, is_quarto_enabled, quarto_embed, QuartoEmbed, quarto_figure_options, and reset_quarto_runtime.",
        "example": """import plotato as plt

opts = plt.quarto.quarto_figure_options()""",
        "returns": "The plotato.quarto module.",
    },
    "plt.QuartoEmbed": {
        "notes": "IPython/Quarto rich display wrapper returned by plt.quarto_embed(), emitting the shared interactive JS runtime once per HTML document while preserving SVG, PDF, and PNG fallbacks.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.4, 1.2, 0.9])
embed = plt.QuartoEmbed(fig, width="100%")""",
        "returns": "A QuartoEmbed display wrapper.",
    },
    "plt.enable_quarto": {
        "notes": "Configure Plotato display format, DPI, sizing, and optional journal presets for Quarto documents, automatically honoring QUARTO_FIG_WIDTH, QUARTO_FIG_HEIGHT, QUARTO_FIG_DPI, and QUARTO_FIG_FORMAT.",
        "example": """import plotato as plt

plt.enable_quarto(interactive=True, journal="nature")
fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.2, 1.1, 0.8])
plt.disable_quarto()""",
        "returns": "Summary dict of resolved Quarto configuration values.",
    },
    "plt.disable_quarto": {
        "notes": "Disable Quarto display mode and restore the prior plotato.rc, notebook format, and show mode snapshot saved by enable_quarto().",
        "example": """import plotato as plt

plt.enable_quarto(format="svg")
plt.disable_quarto()""",
        "returns": "None.",
    },
    "plt.is_quarto_enabled": {
        "notes": "Return True while enable_quarto() is active in the current Python session.",
        "example": """import plotato as plt

active = plt.is_quarto_enabled()""",
        "returns": "bool indicating whether Quarto mode is enabled.",
    },
    "plt.quarto_figure_options": {
        "notes": "Read and strictly validate QUARTO_FIG_WIDTH, QUARTO_FIG_HEIGHT, QUARTO_FIG_DPI, and QUARTO_FIG_FORMAT environment variables.",
        "example": """import plotato as plt

opts = plt.quarto_figure_options()""",
        "returns": "Dict with width, height, dpi, format, and figsize keys.",
    },
    "plt.reset_quarto_runtime": {
        "notes": "Reset the per-document shared JS runtime emission flag so the next interactive Quarto figure emits the runtime script tag once again.",
        "example": """import plotato as plt

plt.reset_quarto_runtime()""",
        "returns": "None.",
    },
    "plt.quarto_embed": {
        "notes": "Wrap a Figure or FacetGrid for Quarto rich display, emitting the shared interactive JS runtime once per HTML document while keeping SVG, PDF, and PNG fallbacks for print outputs.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.4, 1.2, 0.9])
embed = plt.quarto_embed(fig, width="100%")""",
        "returns": "A QuartoEmbed wrapper exposing _repr_mimebundle_, _repr_html_, _repr_svg_, _repr_png_, and _repr_pdf_.",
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
    "fig.set_facecolor": {
        "notes": "Sets or resets the figure background color across all export backends (SVG, CPU/WGPU PNG, PDF, Typst, and HTML). Accepts hex strings, named CSS/Matplotlib/OpenColor colors, grayscale strings (e.g. '0.95'), 'none'/'transparent', RGB/RGBA tuples in [0, 1], or None to reset to the active theme default.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.4)
ax.plot([0, 1, 2], [0.2, 1.1, 0.8])
fig.set_facecolor("#f5f5f5")
fig.save("tinted.svg")""",
        "returns": "The Figure instance for method chaining.",
    },
    "fig.get_facecolor": {
        "notes": "Returns the active figure background color override as a lowercase hex string ('#rrggbb' or '#rrggbbaa') or 'none', falling back to the active theme's default figure facecolor when no override is set.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
fig.set_facecolor("tab:blue")
assert fig.get_facecolor() == "#1f77b4\"""",
        "returns": "Effective figure background color string ('#rrggbb', '#rrggbbaa', or 'none').",
    },
    "ax.scatter": {
        "notes": "Plots 2D markers with optional per-point color mapping (c + cmap) and area scaling (s). Passes NumPy arrays across PyO3 without Python loops.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
x = rng.normal(0, 1, 150)
y = 0.7 * x + rng.normal(0, 0.55, 150)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.scatter(x, y, c=x + y, s=28, cmap="Fire", alpha=0.9)
ax.colorbar(m, loc="r", label="x + y")
ax.format(xlabel="x", ylabel="y", title="Scatter")
fig.save("scatter.svg")""",
        "returns": "Mappable scatter collection.",
    },
    "ax.bar": {
        "notes": "Draws vertical or stacked bars using bottom= for cumulative offsets. Supports width, edgecolor, and automatic color cycling.",
        "example": """import numpy as np
import plotato as plt

x = np.arange(5)
a = np.array([2.4, 3.8, 3.1, 4.9, 4.2])
b = np.array([1.2, 1.5, 2.0, 1.3, 1.8])

fig, ax = plt.subplots(refwidth=3.4)
ax.bar(x, a, color="#e87d4b", label="Base")
ax.bar(x, b, bottom=a, color="#28b7b4", label="Extra")
ax.legend(loc="ul")
ax.format(xlabel="group", ylabel="count", title="Stacked bars")
fig.save("bar.svg")""",
        "returns": "BarContainer artist.",
    },
    "ax.step": {
        "notes": "Draws piecewise-constant step lines with transition placement controlled by where ('pre', 'mid', or 'post').",
        "example": """import numpy as np
import plotato as plt

x = np.arange(10)
y = [1.2, 2.5, 2.1, 3.8, 3.2, 4.5, 4.0, 5.1, 4.4, 5.6]

fig, ax = plt.subplots(refwidth=3.4)
ax.step(x, y, where="mid", color="#e87d4b", lw=2.0)
ax.format(xlabel="step", ylabel="level", title="Step plot")
fig.save("step.svg")""",
        "returns": "List of step line artists.",
    },
    "ax.area": {
        "notes": "Fills the region between y and a baseline (default 0). Pass negpos=True to shade positive and negative excursions in separate colors.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 2 * np.pi, 120)
y = np.sin(x) + 0.35 * np.cos(2 * x)

fig, ax = plt.subplots(refwidth=3.4)
ax.area(x, y, negpos=True)
ax.format(xlabel="x", ylabel="anomaly", title="Positive/negative area")
fig.save("area.svg")""",
        "returns": "Filled polygon artist(s).",
    },
    "ax.parametric": {
        "notes": "Plots a 1D curve whose color varies continuously along a parameter c using cmap and norm.",
        "example": """import numpy as np
import plotato as plt

t = np.linspace(0, 4 * np.pi, 240)
r = 0.25 + 0.14 * t

fig, ax = plt.subplots(refwidth=3.2)
m = ax.parametric(r * np.cos(t), r * np.sin(t), c=t, cmap="Fire", lw=2.4)
ax.colorbar(m, loc="r", label="angle t")
ax.format(title="Parametric spiral")
fig.save("parametric.svg")""",
        "returns": "Mappable LineCollection.",
    },
    "ax.lollipop": {
        "notes": "Draws vertical stems from the baseline capped with circular markers to compare discrete values with minimal ink.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.4)
ax.lollipop(["A", "B", "C", "D", "E"], [2.1, 3.8, 2.9, 4.7, 3.4])
ax.format(ylabel="score", title="Lollipop chart")
fig.save("lollipop.svg")""",
        "returns": "Axes with stem lines and marker dots.",
    },
    "ax.errorbar": {
        "notes": "Plots data points with symmetric or asymmetric vertical (yerr) and horizontal (xerr) uncertainty bars and caps.",
        "example": """import numpy as np
import plotato as plt

x = np.arange(6)
y = np.array([1.1, 2.3, 1.9, 3.4, 2.8, 3.9])
sigma = np.array([0.25, 0.35, 0.3, 0.4, 0.28, 0.32])

fig, ax = plt.subplots(refwidth=3.4)
ax.errorbar(x, y, yerr=sigma, color="#e87d4b", capsize=3.0)
ax.format(xlabel="trial", ylabel="measurement", title="Error bars")
fig.save("errorbar.svg")""",
        "returns": "ErrorbarContainer.",
    },
    "ax.pie": {
        "notes": "Draws circular wedge proportions with optional slice labels, explode offsets, and custom color sequences.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.2)
ax.pie([32, 24, 18, 14, 12], labels=["A", "B", "C", "D", "E"])
ax.format(title="Share breakdown")
fig.save("pie.svg")""",
        "returns": "Pie wedge artists.",
    },
    "ax.violinplot": {
        "notes": "Computes Gaussian KDE envelopes and inner quartile bars natively in Rust across SVG, PDF, PNG, and WGPU backends. Supports single-sided half violins via side='low' or side='high', tidy data=/x=/y=/hue= dodged grouping, and paired back-to-back split violins via split=True when hue has two levels. Rust equivalent: AxesHandle::violin_with_side.",
        "param_docs": {
            "side": "Which half of each KDE envelope to draw: 'both' (default full symmetric violin), 'low' (left/bottom half), or 'high' (right/top half).",
            "split": "When True with a 2-level hue/by grouping, draw paired back-to-back split half violins (first hue on 'low', second on 'high') sharing each category position.",
            "hue": "Grouping variable used to dodge violins by color, or pair two levels back-to-back when split=True.",
            "by": "Alias for hue grouping.",
        },
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(3)
n = 140
data = {
    "cohort": ["A"] * (2 * n) + ["B"] * (2 * n),
    "arm": (["Control"] * n + ["Treated"] * n) * 2,
    "score": np.concatenate([
        rng.normal(0.9, 0.5, n),
        rng.normal(1.6, 0.55, n),
        rng.normal(1.3, 0.45, n),
        rng.normal(2.1, 0.6, n),
    ]),
}

fig, axs = plt.subplots(ncols=2, refwidth=3.2)
axs[0].violinplot([rng.normal(1.0, 0.5, n), rng.normal(1.8, 0.6, n)], side="high")
axs[0].format(ylabel="score", title="Half violins (side='high')")

axs[1].violinplot(data=data, x="cohort", y="score", hue="arm", split=True)
axs[1].legend(loc="ul")
axs[1].format(title="Paired split violins (split=True)")
fig.save("violin.svg")""",
        "returns": "Violin artist collection.",
    },
    "ax.violin": {
        "notes": "UltraPlot-style alias for ax.violinplot(). Renders native Rust Gaussian KDE violins with optional inner quartile boxes, single-sided half violins via side='low' | 'high', and paired back-to-back split violins via hue=... with split=True. Rust equivalent: AxesHandle::violin_with_side.",
        "param_docs": {
            "side": "Which half of each KDE envelope to draw: 'both' (default full symmetric violin), 'low' (left/bottom half), or 'high' (right/top half).",
            "split": "When True with a 2-level hue/by grouping, draw paired back-to-back split half violins (first hue on 'low', second on 'high') sharing each category position.",
            "hue": "Grouping variable used to dodge violins by color, or pair two levels back-to-back when split=True.",
            "by": "Alias for hue grouping.",
        },
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
n = 120
data = {
    "stage": ["Pre"] * (2 * n) + ["Post"] * (2 * n),
    "group": (["Low"] * n + ["High"] * n) * 2,
    "response": np.concatenate([
        rng.normal(0.8, 0.45, n),
        rng.normal(1.3, 0.5, n),
        rng.normal(1.1, 0.4, n),
        rng.normal(1.9, 0.55, n),
    ]),
}

fig, ax = plt.subplots(refwidth=3.6)
ax.violin(data=data, x="stage", y="response", hue="group", split=True)
ax.legend(loc="ul")
ax.format(ylabel="response", title="Split violin comparison")
fig.save("split_violin.svg")""",
        "returns": "Violin artist collection.",
    },
    "ax.boxplot": {
        "notes": "Draws median lines, interquartile boxes, whiskers, and outlier fliers across one or more sample groups.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(5)
groups = [rng.normal(mu, 0.6, 100) for mu in (1.0, 2.1, 1.6, 2.7)]

fig, ax = plt.subplots(refwidth=3.4)
ax.boxplot(groups)
ax.format(ylabel="value", title="Box plot")
fig.save("box.svg")""",
        "returns": "Boxplot artist collection.",
    },
    "ax.beeswarm": {
        "notes": "Places every observation without overlapping markers using a deterministic swarm packing pass.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(9)
groups = [rng.normal(mu, 0.45, 45) for mu in (1.0, 2.2, 1.5)]

fig, ax = plt.subplots(refwidth=3.4)
ax.beeswarm(groups)
ax.format(ylabel="response", title="Beeswarm")
fig.save("beeswarm.svg")""",
        "returns": "Axes with swarm scatter artists.",
    },
    "ax.hist": {
        "notes": "Bins 1D samples in Rust and renders crisp bar or step histograms with optional density normalization and multiple overlaid series.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(11)
fig, ax = plt.subplots(refwidth=3.4)
ax.hist(rng.normal(0, 1, 500), bins=24, alpha=0.8, color="#e87d4b", label="A")
ax.hist(rng.normal(1.2, 0.8, 500), bins=24, alpha=0.75, color="#28b7b4", label="B")
ax.legend(loc="ur")
ax.format(xlabel="value", ylabel="count", title="Histogram")
fig.save("hist.svg")""",
        "returns": "Histogram counts, bin edges, and bar artists.",
    },
    "ax.hist2d": {
        "notes": "Bins paired (x, y) samples onto a 2D regular grid and colors each cell with cmap.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(19)
x = rng.normal(0, 1, 2000)
y = 0.6 * x + rng.normal(0, 0.7, 2000)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.hist2d(x, y, bins=24, cmap="Magma")
ax.colorbar(m, loc="r", label="counts")
ax.format(xlabel="x", ylabel="y", title="2D histogram")
fig.save("hist2d.svg")""",
        "returns": "Mappable mesh.",
    },
    "ax.ecdf": {
        "notes": "Plots the empirical cumulative distribution function directly from raw samples without choosing bin widths.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(4)
fig, ax = plt.subplots(refwidth=3.4)
ax.ecdf(rng.normal(0, 1, 200), color="#e87d4b", label="Control")
ax.ecdf(rng.normal(0.8, 1.1, 200), color="#28b7b4", label="Treatment")
ax.legend(loc="lr")
ax.format(xlabel="x", ylabel="F(x)", title="ECDF")
fig.save("ecdf.svg")""",
        "returns": "Axes with ECDF step line.",
    },
    "ax.pcolormesh": {
        "notes": "Renders regular or curvilinear quadrilateral meshes directly into Rust vector/GPU primitives.",
        "example": """import numpy as np
import plotato as plt

X, Y = np.meshgrid(np.linspace(-2, 2, 24), np.linspace(-2, 2, 20))
Z = np.sin(X) * np.cos(Y)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.pcolormesh(X, Y, Z, cmap="Fire")
ax.colorbar(m, loc="r", label="Z")
ax.format(title="Quad mesh")
fig.save("pcolormesh.svg")""",
        "returns": "Mappable mesh.",
    },
    "ax.imshow": {
        "notes": "Displays a 2D scalar array or RGBA image with configurable origin ('upper'/'lower'), interpolation, and colormap normalization.",
        "example": """import numpy as np
import plotato as plt

yy, xx = np.mgrid[-2:2:64j, -2:2:64j]
img = np.sin(3 * np.hypot(xx, yy)) * np.exp(-(xx**2 + yy**2) / 3)

fig, ax = plt.subplots(refwidth=3.2)
m = ax.imshow(img, origin="lower", cmap="Magma")
ax.colorbar(m, loc="r", label="intensity")
ax.format(title="2D image")
fig.save("imshow.png")""",
        "returns": "Mappable image.",
    },
    "ax.hexbin": {
        "notes": "Aggregates dense 2D point clouds into hexagonal density cells for fast overplotting-free summaries.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(12)
x = rng.normal(0, 1, 3000)
y = 0.5 * x + rng.normal(0, 0.8, 3000)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.hexbin(x, y, gridsize=16, cmap="Fire")
ax.colorbar(m, loc="r", label="count")
ax.format(xlabel="x", ylabel="y", title="Hexbin")
fig.save("hexbin.svg")""",
        "returns": "Mappable hex collection.",
    },
    "ax.tricontourf": {
        "notes": "Triangulates unstructured (x, y) coordinates and draws filled contours across the resulting Delaunay mesh.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(2)
x = rng.uniform(-2, 2, 120)
y = rng.uniform(-2, 2, 120)
z = np.exp(-(x**2 + y**2)) - 0.5 * np.exp(-((x - 1)**2 + (y + 1)**2))

fig, ax = plt.subplots(refwidth=3.4)
m = ax.tricontourf(x, y, z, levels=9, cmap="Viridis")
ax.colorbar(m, loc="r", label="z")
ax.format(title="Unstructured contours")
fig.save("tricontourf.svg")""",
        "returns": "Mappable TriContourSet.",
    },
    "ax.quiver": {
        "notes": "Draws straight 2D velocity arrows at grid or scattered (X, Y) coordinates.",
        "example": """import numpy as np
import plotato as plt

X, Y = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
fig, ax = plt.subplots(refwidth=3.4)
ax.quiver(X, Y, -Y, X, color="#ebb04d")
ax.format(title="Vector field")
fig.save("quiver.svg")""",
        "returns": "Quiver artist.",
    },
    "ax.streamplot": {
        "notes": "Integrates continuous streamlines across a 2D vector field (U, V) with evenly spaced flow lines and directional arrows.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(-2, 2, 25)
y = np.linspace(-2, 2, 25)
X, Y = np.meshgrid(x, y)
U = -1 - X**2 + Y
V = 1 + X - Y**2

fig, ax = plt.subplots(refwidth=3.4)
ax.streamplot(x, y, U, V, color="#28b7b4")
ax.format(title="Streamlines")
fig.save("streamplot.svg")""",
        "returns": "StreamplotSet.",
    },
    "ax.radar": {
        "notes": "Draws circular or polygonal spider/radar charts natively in Rust, comparing one or more series across named spokes.",
        "example": """import plotato as plt

vals = [
    [0.92, 0.85, 0.95, 0.78, 0.88, 0.90],
    [0.55, 0.76, 0.62, 0.80, 0.68, 0.58],
]
fig, ax = plt.subplots(refwidth=3.4)
ax.radar(
    vals,
    labels=["Speed", "CPU", "PDF", "Geo", "Stats", "API"],
    colors=["#e87d4b", "#5ec2b0"],
    circular=True,
)
ax.format(title="Radar comparison")
fig.save("radar.svg")""",
        "returns": "Axes with native Rust radar polygons and grid rings.",
    },
    "ax.volcano": {
        "notes": "Plots log2 fold change against -log10(p-value) in pure Rust. Highlights upregulated, downregulated, and non-significant features with threshold guides and non-overlapping labels for top hits.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(42)
log2fc = rng.normal(0.0, 1.4, 240)
pvals = 10.0 ** (-np.clip(0.45 * log2fc**2 + rng.exponential(0.6, 240), 0.05, 6.0))
genes = [f"GENE{i}" for i in range(240)]

fig, ax = plt.subplots(refwidth=3.8)
ax.volcano(log2fc, pvals, labels=genes, fc_thresh=1.0, p_thresh=0.05, top_n_labels=8)
ax.format(title="Differential expression")
fig.save("volcano.svg")""",
        "returns": "Axes with threshold lines, grouped scatter points, and hit labels.",
    },
    "ax.forest": {
        "notes": "Draws a publication-grade meta-analysis forest plot in pure Rust with confidence-interval whiskers, weight-scaled squares, a null-effect reference line, and an optional inverse-variance pooled diamond.",
        "example": """import plotato as plt

studies = ["Trial A", "Trial B", "Trial C", "Trial D", "Trial E"]
est = [0.42, 0.18, 0.65, -0.08, 0.51]
lo = [0.18, -0.10, 0.43, -0.34, 0.32]
hi = [0.66, 0.46, 0.87, 0.18, 0.70]

fig, ax = plt.subplots(refwidth=4.2)
ax.forest(studies, est, lo, hi, null_value=0.0, show_pooled=True)
ax.format(title="Treatment effect (95% CI)")
fig.save("forest.svg")""",
        "returns": "Axes with study intervals, markers, CI labels, and optional pooled summary.",
    },
    "ax.qqplot": {
        "notes": "Compares sample quantiles against theoretical Normal quantiles in pure Rust with a quartile or OLS reference line and a shaded pointwise confidence band.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
samples = rng.normal(0.0, 1.0, 120)

fig, ax = plt.subplots(refwidth=3.6)
ax.qqplot(samples, quartile_line=True, show_ci=True, ci_level=0.95)
ax.format(title="Normal Q-Q diagnostic")
fig.save("qqplot.svg")""",
        "returns": "Axes with Q-Q points, reference line, and confidence envelope.",
    },
    "ax.bland_altman": {
        "notes": "Plots paired method means ((m1 + m2) / 2) against differences (m1 - m2) in pure Rust, adding the mean bias line, ±1.96 SD limits of agreement, and shaded agreement bands.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(19)
truth = rng.uniform(10.0, 40.0, 80)
m1 = truth + rng.normal(0.0, 1.1, 80)
m2 = truth + rng.normal(-0.5, 1.3, 80)

fig, ax = plt.subplots(refwidth=3.8)
ax.bland_altman(m1, m2, loa_sd=1.96, show_band=True)
ax.format(title="Method agreement")
fig.save("bland_altman.svg")""",
        "returns": "Axes with difference points, bias line, and limits of agreement.",
    },
    "ax.parallel_coords": {
        "notes": "Maps multidimensional tables onto parallel vertical axes natively in Rust. Supports automatic per-column normalization, group coloring, and smooth cubic Bezier bundles (curved=True).",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(12)
data = np.vstack([
    rng.normal([0.2, 0.8, 0.3, 0.85], 0.12, size=(12, 4)),
    rng.normal([0.75, 0.35, 0.72, 0.25], 0.12, size=(12, 4)),
])
groups = [0] * 12 + [1] * 12

fig, ax = plt.subplots(refwidth=4.2)
ax.parallel_coords(data, columns=["F1", "F2", "F3", "F4"], groups=groups, curved=True)
ax.format(title="Parallel coordinates")
fig.save("parallel_coords.svg")""",
        "returns": "Axes with normalized parallel trajectories and vertical feature axes.",
    },
    "fig.to_embed_html": {
        "notes": "Renders the figure to a self-contained, collision-free HTML fragment with scoped CSS and DOM/SVG IDs. Supports interactive pan/zoom, tooltips, legend toggles, freehand lasso selection, and optional cross-panel linked brushing via linked_brush=True.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 6, 120)
fig, axs = plt.subplots(1, 2, refwidth=3.2)
axs[0].scatter(x, np.sin(x), color="#e87d4b", label="sin(x)")
axs[1].scatter(x, np.cos(x), color="#5ec2b0", label="cos(x)")
axs[0].format(title="Panel A", xlabel="Time ($t$)", ylabel="Amplitude ($y$)")
axs[1].format(title="Panel B", xlabel="Time ($t$)", ylabel="Phase ($z$)")

fragment = fig.to_embed_html(linked_brush=True)
with open("embed.html", "w", encoding="utf-8") as f:
    f.write(fragment)""",
        "returns": "Self-contained HTML <div> fragment with interactive pan, zoom, lasso/box selection, linked brushing, tooltips, legend toggles, and SVG/PNG download.",
    },
    "fig.apply_patch": {
        "notes": "Atomically applies an RFC 6902 JSON Patch (add, remove, replace, move, copy, test) to the figure in place. Validates schema_version and all FigureSpec invariants before committing, rolling back completely on any error while keeping live Axes handles attached.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=4.0)
ax.plot([0, 1, 2], [1, 2, 1.5], label="Signal")
ax.format(title="Initial")

fig.apply_patch([
    {"op": "test", "path": "/schema_version", "value": 1},
    {"op": "replace", "path": "/axes/0/config/title", "value": "Patched Live"},
    {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 3.0},
    {"op": "add", "path": "/axes/0/series/0/Line/y/-", "value": 2.4},
])""",
        "returns": "The mutated Figure instance for chaining.",
    },
    "fig.update_series": {
        "notes": "Mutates series x/y/z arrays directly in Rust with zero JSON serialization round-trips for 60 FPS interactive slider callbacks and streaming widgets.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 2 * np.pi, 100)
fig, ax = plt.subplots(refwidth=4.0)
ax.plot(x, np.sin(x), color="#2b5b84")

# Ultra-fast in-place update for live sliders
fig.update_series(0, 0, y=np.sin(x + 0.5))""",
        "returns": "The mutated Figure instance for chaining.",
    },
    "Figure::apply_patch": {
        "notes": "Atomically applies an RFC 6902 JSON Patch string to the underlying FigureSpec in place, validating schema_version and invariants before committing.",
        "example": """use plotato::{PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0).plot(&[0.0, 1.0, 2.0], &[1.0, 2.0, 1.5], Some("signal"));
    fig.apply_patch(r#"[{"op":"replace","path":"/suptitle","value":"Live Update"}]"#)?;
    Ok(())
}""",
        "returns": "Result<(), PlotatoError>; original Figure is untouched on any error.",
    },
    "Plotato.apply_patch!": {
        "notes": "Atomically applies an RFC 6902 JSON Patch string to a Figure in place via libplotato_ffi, rolling back completely if any operation or validation fails.",
        "example": """using Plotato

fig, ax = subplots(1, 1)
plot!(ax, [0.0, 1.0, 2.0], [1.0, 2.0, 1.5])
apply_patch!(fig, \"\"\"[{"op":"replace","path":"/suptitle","value":"Patched"}]\"\"\")""",
        "returns": "The mutated Figure.",
    },
    "Figure::to_embed_html_configured": {
        "notes": "Renders the figure to a collision-free interactive HTML fragment with explicit EmbedHtmlOptions (include_js, facecolor, and linked_brush cross-panel selection).",
        "example": """use plotato::{EmbedHtmlOptions, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 2);
    fig.axes(0).scatter(&[0.0, 1.0, 2.0], &[1.0, 2.0, 1.5], Some("A"));
    fig.axes(1).scatter(&[2.0, 1.0, 0.0], &[0.5, 1.5, 2.5], Some("B"));
    let opts = EmbedHtmlOptions {
        linked_brush: true,
        ..EmbedHtmlOptions::default()
    };
    let fragment = fig.to_embed_html_configured(&opts)?;
    assert!(fragment.contains("plotato-embed"));
    Ok(())
}""",
        "returns": "Result<String, PlotatoError> with scoped interactive HTML fragment.",
    },
    "plotato_figure_apply_patch": {
        "notes": "Atomically applies an RFC 6902 JSON Patch string (NUL-terminated UTF-8) to a PlotatoFigure in place. Returns 0 on success or -1 on error without mutating the figure.",
        "example": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.5, 3.2, 150.0);
    const char *patch = "[{\\"op\\":\\"replace\\",\\"path\\":\\"/suptitle\\",\\"value\\":\\"Patched\\"}]";
    int32_t rc = plotato_figure_apply_patch(fig, patch);
    plotato_figure_free(fig);
    return rc;
}""",
        "returns": "int32_t status code (0 on success, -1 on error).",
    },
    "plt.animation_runtime_js": {
        "notes": "Returns the shared zero-dependency JavaScript runtime defining window.__plotatoInitAnimation for multi-animation pages using Animation.to_embed_html(include_js=False).",
        "example": """import plotato as plt

runtime_js = plt.animation_runtime_js()
script_tag = plt.animation_script_tag()""",
        "returns": "String containing the shared interactive frame-scrubber JS runtime.",
    },
    "fig.to_png": {
        "notes": "Exports PNG bytes using the active backend or an explicit backend override. Pass backend='cpu' to use the pure-Rust tiny-skia + resvg CPU rasterizer (14.0 ms cold 1x1 PNG with zero GPU setup) for short-lived CLI scripts, CI jobs, or headless containers.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.6)
ax.plot([0, 1, 2, 3], [0.4, 1.5, 1.1, 2.2], color="#e87d4b")
ax.format(title="Fast cold-start PNG")

# Pure-Rust CPU rasterizer (no Vulkan/Metal/DX12 init)
png_bytes = fig.to_png(dpi=150, backend="cpu")
with open("plot.png", "wb") as f:
    f.write(png_bytes)""",
        "returns": "PNG image bytes.",
    },
    "Figure::to_png_cpu": {
        "notes": "Rasterizes the figure to PNG bytes on the CPU with pure-Rust tiny-skia and resvg. Skips wgpu adapter and shader setup for 14 ms cold-start single-figure exports in CLI tools and headless CI containers.",
        "example": """use plotato::{PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .plot(&[0.0, 1.0, 2.0, 3.0], &[0.4, 1.5, 1.1, 2.2], Some("signal"))
        .title("CPU PNG");

    let png = fig.to_png_cpu(150.0)?;
    std::fs::write("plot_cpu.png", png)?;
    Ok(())
}""",
        "returns": "Result<Vec<u8>, PlotatoError> containing encoded PNG bytes.",
    },
    "Figure::to_embed_html": {
        "notes": "Writes a self-contained, collision-free HTML fragment suitable for embedding multiple interactive plots on a single web page without external JavaScript.",
        "example": """use plotato::{PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .plot(&[0.0, 1.0, 2.0], &[0.5, 1.4, 1.1], Some("series"))
        .title("Portable embed");

    let fragment = fig.to_embed_html()?;
    std::fs::write("embed.html", fragment)?;
    Ok(())
}""",
        "returns": "Result<String, PlotatoError> with scoped HTML, CSS, SVG, and inline viewer script.",
    },
    "Plotato.to_embed_html": {
        "notes": 'Returns a collision-free interactive HTML fragment. Pluto.jl and IJulia invoke this automatically through Base.show(io, MIME("text/html"), fig).',
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.2, 3.0))
x = range(0, 2π, length=100)
plot!(ax, x, sin.(x); label="sin(x)", color="#e87d4b")
format!(ax; title="Interactive Julia embed")

html_fragment = to_embed_html(fig)""",
        "returns": "String containing a scoped interactive HTML <div> fragment.",
    },
    "plotato_render_embed_html": {
        "notes": "Renders a PlotatoFigure to a UTF-8 HTML fragment with unique per-figure DOM/SVG IDs and zero external requests. Free the returned PlotatoBuffer with plotato_free_buffer().",
        "example": """#include <stdio.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.5, 3.2, 150.0);
PlotatoBuffer html = plotato_render_embed_html(fig);
if (html.ptr != NULL) {
    fwrite(html.ptr, 1, html.len, stdout);
    plotato_free_buffer(html);
}
plotato_figure_free(fig);""",
        "returns": "PlotatoBuffer holding UTF-8 HTML fragment bytes.",
    },
    "plt.pandas_backend": {
        "notes": "Registers Plotato as a native pandas plotting backend via pd.options.plotting.backend = 'plotato'. Supports line, bar, barh, hist, box, kde, density, area, pie, scatter, and hexbin.",
        "example": """import pandas as pd
import plotato as plt

pd.options.plotting.backend = "plotato"

df = pd.DataFrame({
    "temp": [18.2, 19.5, 21.0, 20.4],
    "humid": [55.0, 52.0, 48.0, 51.0],
})
ax = df.plot(kind="line", title="Station readings")
ax.figure.save("pandas_backend.svg")""",
        "returns": "Module implementing pandas plotting backend hooks.",
    },
    "plt.DateFormatter": {
        "notes": "Formats Unix-seconds datetime ticks natively in Rust using strftime patterns and an optional UTC timezone offset in seconds.",
        "example": """import datetime as dt
import plotato as plt

dates = [dt.datetime(2025, 1, 1, h) for h in range(0, 18, 3)]
fig, ax = plt.subplots(refwidth=3.8)
ax.plot(dates, [1.2, 1.8, 2.5, 2.1, 1.9, 2.6])
ax.format(xformatter=plt.DateFormatter("%H:%M", tz_offset_secs=3600))
fig.save("date_formatter.svg")""",
        "returns": "DateFormatter instance.",
    },
    "plt.ConciseDateFormatter": {
        "notes": "Adaptive calendar-aware datetime formatter that switches precision across years, months, days, and hours with optional timezone offset.",
        "example": """import datetime as dt
import plotato as plt

dates = [dt.date(2025, m, 1) for m in range(1, 7)]
fig, ax = plt.subplots(refwidth=3.8)
ax.plot(dates, [10.0, 12.5, 11.8, 15.2, 16.0, 14.4])
ax.format(xformatter=plt.ConciseDateFormatter())
fig.save("concise_dates.svg")""",
        "returns": "ConciseDateFormatter instance.",
    },
    "plt.DateLocator": {
        "notes": "Calendar-aware tick locator for Unix-seconds datetime axes (supports 'year', 'month', 'day', 'hour', 'minute', and 'second' intervals).",
        "example": """import datetime as dt
import plotato as plt

dates = [dt.date(2025, m, 1) for m in range(1, 7)]
fig, ax = plt.subplots(refwidth=3.8)
ax.plot(dates, [10.0, 12.5, 11.8, 15.2, 16.0, 14.4])
ax.format(xlocator=plt.DateLocator("month"), xformatter="%b %Y")
fig.save("date_locator.svg")""",
        "returns": "DateLocator instance.",
    },
    "AxesHandle::plot_dates": {
        "notes": "Plots a time-series line against chrono::NaiveDate values and sets the x-axis scale to ScaleKind::DateTime automatically.",
        "example": """use plotato::{chrono::NaiveDate, subplots, PlotatoError};

fn main() -> Result<(), PlotatoError> {
    let dates = [
        NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
        NaiveDate::from_ymd_opt(2025, 2, 1).unwrap(),
        NaiveDate::from_ymd_opt(2025, 3, 1).unwrap(),
    ];
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .plot_dates(&dates, &[12.4, 15.1, 14.3], Some("Series A"))
        .xdate_format("%b %Y", 0)
        .title("Monthly trend");
    fig.save("dates.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::twinx": {
        "notes": "Creates a secondary axes sharing the x-axis with an independent right y-axis, matching UltraPlot's twinx() workflow.",
        "example": """use plotato::subplots;

let mut fig = subplots(1, 1);
let mut ax = fig.axes(0);
ax.plot(&[0.0, 1.0, 2.0], &[1.0, 2.5, 2.0], Some("Temp (C)"));
ax.twinx()
    .plot(&[0.0, 1.0, 2.0], &[60.0, 52.0, 58.0], Some("Humidity (%)"))
    .ylabel("Humidity (%)");
fig.save("twinx.svg")?;""",
        "returns": "AxesHandle<'_> targeting the new twin axes.",
    },
    "AxesHandle::violin_with_side": {
        "notes": "Adds a native Rust KDE violin series drawing either full symmetric envelopes (ViolinSide::Both) or a single half (ViolinSide::Low or ViolinSide::High). Combine two calls with ViolinSide::Low and ViolinSide::High at the same positions to render paired back-to-back split violins.",
        "params": [
            {
                "name": "groups",
                "type": "Vec<ViolinGroupData>",
                "default": "",
                "desc": "Sample groups with optional category labels and numeric values.",
            },
            {
                "name": "side",
                "type": "ViolinSide",
                "default": "",
                "desc": "Which KDE half to render: ViolinSide::Both, ViolinSide::Low, or ViolinSide::High.",
            },
            {
                "name": "label",
                "type": "Option<&str>",
                "default": "",
                "desc": "Optional legend label for this violin series.",
            },
        ],
        "example": """use plotato::{ViolinGroupData, ViolinSide, subplots, PlotatoError};

fn main() -> Result<(), PlotatoError> {
    let left = vec![ViolinGroupData {
        label: Some("Cohort A".into()),
        values: vec![0.4, 0.8, 1.1, 1.2, 1.5, 1.9],
    }];
    let right = vec![ViolinGroupData {
        label: Some("Cohort A".into()),
        values: vec![1.0, 1.4, 1.7, 2.0, 2.3, 2.6],
    }];

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .violin_with_side(left, ViolinSide::Low, Some("Control"))
        .violin_with_side(right, ViolinSide::High, Some("Treated"))
        .title("Split violin");
    fig.save("split_violin.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "ax.fixed_points": {
        "notes": "Renders Strogatz-style equilibrium and bifurcation markers natively in Rust: solid filled circles for stable sinks, open circles for unstable sources, left half-filled circles for saddle / half-stable points, and warm-copper diamonds for bifurcation points. Alias: ax.equilibria(). Cross-language equivalents: Rust AxesHandle::fixed_points, Julia fixed_points!, C99 plotato_add_fixed_points.",
        "param_docs": {
            "x": "X-coordinates of equilibrium or bifurcation points.",
            "y": "Y-coordinates matching x.",
            "s": "Marker area in points squared (default 48.0).",
            "size": "Alias for s specifying marker area in points squared (overrides s when set).",
            "edgewidth": "Outline stroke width in points for marker rings and edges (default 1.6).",
            "fontsize": "Font size in points for per-point equilibrium text labels (default 8.5).",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic stability legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import numpy as np
import plotato as plt

x = np.linspace(-1.6, 1.6, 200)
fig, ax = plt.subplots(refwidth=3.8)
ax.axhline(0.0, color="#8f7b70", ls="--", lw=1.0)
ax.plot(x, x - x**3, color="#28b7b4", lw=2.0)
ax.fixed_points(
    [-1.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
    ["stable", "unstable", "stable"],
    labels=["$x_-^*$", "$0$", "$x_+^*$"],
    legend="ur",
)
ax.format(xlabel="$x$", ylabel="$\\\\dot{x}$", title="1D phase-line equilibria")
fig.save("fixed_points.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.equilibria": {
        "notes": "Alias for ax.fixed_points(). Plots Strogatz-style equilibrium and bifurcation markers (filled stable, open unstable, half-filled saddle / half-stable, and diamond bifurcation points) natively in Rust. Cross-language equivalents: Rust AxesHandle::fixed_points, Julia fixed_points!, C99 plotato_add_fixed_points.",
        "param_docs": {
            "x": "X-coordinates of equilibrium or bifurcation points.",
            "y": "Y-coordinates matching x.",
            "s": "Marker area in points squared (default 48.0).",
            "size": "Alias for s specifying marker area in points squared (overrides s when set).",
            "edgewidth": "Outline stroke width in points for marker rings and edges (default 1.6).",
            "fontsize": "Font size in points for per-point equilibrium text labels (default 8.5).",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic stability legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.8)
ax.equilibria(
    [-1.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.8],
    ["stable", "saddle", "unstable", "bifurcation"],
    labels=["Sink", "Saddle", "Source", "Fold"],
    show_legend=True,
    legend="ul",
)
ax.format(xlabel="$x$", ylabel="$y$", title="Equilibria & fold marker")
fig.save("equilibria.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.bifurcation": {
        "notes": "Splits a continuation branch (x, y) by boolean stability flags natively in Rust into solid (stable) and dashed (unstable) segments joined at exact shared midpoints with zero visual gap, deduplicated legend entries, and optional bifurcation diamond markers at stability transitions. Cross-language equivalents: Rust AxesHandle::bifurcation, Julia bifurcation!, C99 plotato_add_bifurcation.",
        "param_docs": {
            "x": "Continuation parameter values along the horizontal axis (e.g. bifurcation parameter mu).",
            "y": "Equilibrium branch coordinates matching x.",
            "lw": "Branch line width in typographic points (default 2.0).",
            "linewidth": "Branch line width in points (overrides lw when set).",
            "label": "Shorthand legend label overriding stable_label when stable_label keeps its default.",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic branch legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import numpy as np
import plotato as plt

mu = np.linspace(-1.0, 1.5, 200)
mu_pos = np.linspace(0.0, 1.5, 140)

fig, ax = plt.subplots(refwidth=4.0)
ax.bifurcation(mu, np.zeros_like(mu), mu < 0.0, color="#28b7b4", mark_bifurcations=True)
ax.bifurcation(mu_pos, np.sqrt(mu_pos), np.ones_like(mu_pos, dtype=bool), color="#28b7b4", stable_label=None, unstable_label=None)
ax.bifurcation(mu_pos, -np.sqrt(mu_pos), np.ones_like(mu_pos, dtype=bool), color="#28b7b4", stable_label=None, unstable_label=None)
ax.legend(loc="ul")
ax.format(xlabel="$\\\\mu$", ylabel="$x^*$", title="Supercritical pitchfork bifurcation")
fig.save("bifurcation.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.trajectory": {
        "notes": "Renders a NaN-safe phase-space trajectory (x, y) natively in Rust with directional arrowheads placed evenly by normalized arc length (or at explicit arrow_positions fractions) plus optional open start and filled end markers. Cross-language equivalents: Rust AxesHandle::trajectory, Julia trajectory!, C99 plotato_add_trajectory.",
        "param_docs": {
            "x": "Phase-space x-coordinates along the orbit (NaN values cleanly break discontinuous segments).",
            "y": "Phase-space y-coordinates matching x.",
            "lw": "Trajectory stroke width in typographic points (default 1.6).",
            "linewidth": "Trajectory stroke width in points (overrides lw when set).",
            "ls": "Trajectory line style shorthand (default '-').",
            "linestyle": "Trajectory line style (overrides ls when set).",
            "arrow_size": "Directional arrowhead length in typographic points (default 7.0).",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import numpy as np
import plotato as plt

t = np.linspace(0.0, 4.0 * np.pi, 320)
r_in = 1.0 - 0.75 * np.exp(-0.25 * t)
r_out = 1.0 + 0.55 * np.exp(-0.28 * t)

fig, ax = plt.subplots(refwidth=3.6)
ax.trajectory(r_in * np.cos(t), r_in * np.sin(t), color="#28b7b4", arrows=4, start_marker=True, label="Inner orbit")
ax.trajectory(r_out * np.cos(t + 1.1), r_out * np.sin(t + 1.1), color="#e87d4b", arrows=4, start_marker=True, label="Outer orbit")
ax.legend(loc="ur")
ax.format(xlabel="$x$", ylabel="$y$", title="Limit-cycle phase trajectories")
fig.save("trajectory.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "AxesHandle::fixed_points": {
        "notes": "Plots Strogatz-style equilibrium and bifurcation markers (Stable filled circle, Unstable open circle, Saddle left half-filled circle, Bifurcation warm-copper diamond) with optional callout labels and legend entries. Cross-language equivalents: Python ax.fixed_points() / ax.equilibria(), Julia fixed_points!, C99 plotato_add_fixed_points.",
        "params": [
            {
                "name": "points",
                "type": "&[FixedPoint]",
                "default": "",
                "desc": "Slice of FixedPoint values specifying (x, y), StabilityKind, and optional text label.",
            },
            {
                "name": "cfg",
                "type": "&FixedPointsConfig",
                "default": "",
                "desc": "Styling config controlling color, bifurcation_color, marker_size, edge_width, label_fontsize, and legend labels.",
            },
        ],
        "example": """use plotato::{FixedPoint, FixedPointsConfig, PlotatoError, StabilityKind, subplots};

fn main() -> Result<(), PlotatoError> {
    let pts = [
        FixedPoint::new(-1.0, 0.0, StabilityKind::Stable).with_label("x_-*"),
        FixedPoint::new(0.0, 0.0, StabilityKind::Unstable).with_label("0"),
        FixedPoint::new(1.0, 0.0, StabilityKind::Stable).with_label("x_+*"),
    ];
    let mut cfg = FixedPointsConfig::default();
    cfg.show_legend = true;

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .fixed_points(&pts, &cfg)
        .xlabel("x")
        .ylabel("dx/dt")
        .title("Fixed points");
    fig.save("fixed_points.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::try_fixed_points": {
        "notes": "Fallible counterpart to AxesHandle::fixed_points returning Result<&mut Self, PlotatoError> instead of panicking on invalid configuration values.",
        "params": [
            {
                "name": "points",
                "type": "&[FixedPoint]",
                "default": "",
                "desc": "Slice of FixedPoint entries with coordinates, StabilityKind, and optional labels.",
            },
            {
                "name": "cfg",
                "type": "&FixedPointsConfig",
                "default": "",
                "desc": "Styling and legend configuration for fixed-point markers.",
            },
        ],
        "example": """use plotato::{FixedPoint, FixedPointsConfig, PlotatoError, StabilityKind, subplots};

fn main() -> Result<(), PlotatoError> {
    let pts = [FixedPoint::new(0.0, 0.0, StabilityKind::Bifurcation).with_label("SN")];
    let mut fig = subplots(1, 1);
    fig.axes(0).try_fixed_points(&pts, &FixedPointsConfig::default())?;
    fig.save("fixed_points.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::bifurcation": {
        "notes": "Splits a continuation branch (x, y) by boolean stable flags into solid (stable) and dashed (unstable) segments with zero-gap transition midpoints and optional bifurcation diamonds. Cross-language equivalents: Python ax.bifurcation(), Julia bifurcation!, C99 plotato_add_bifurcation.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Bifurcation parameter coordinates along the horizontal axis.",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Equilibrium branch coordinates matching x.",
            },
            {
                "name": "stable",
                "type": "impl AsRef<[bool]>",
                "default": "",
                "desc": "Per-point stability flags (true = solid stable, false = dashed unstable).",
            },
            {
                "name": "cfg",
                "type": "&BifurcationConfig",
                "default": "",
                "desc": "Styling config for line colors, linewidth, unstable_linestyle, mark_bifurcations, and legend labels.",
            },
        ],
        "example": """use plotato::{BifurcationConfig, LegendLocation, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mu: Vec<f64> = (-50..=50).map(|i| i as f64 * 0.02).collect();
    let y0 = vec![0.0; mu.len()];
    let stable: Vec<bool> = mu.iter().map(|&m| m < 0.0).collect();

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .bifurcation(&mu, &y0, &stable, &BifurcationConfig::default())
        .xlabel("mu")
        .ylabel("x*")
        .title("Pitchfork branch")
        .legend(LegendLocation::UpperLeft);
    fig.save("bifurcation.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::try_bifurcation": {
        "notes": "Fallible counterpart to AxesHandle::bifurcation returning Result<&mut Self, PlotatoError> on length mismatches or invalid styling options.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Bifurcation parameter coordinates.",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Equilibrium branch coordinates matching x.",
            },
            {
                "name": "stable",
                "type": "impl AsRef<[bool]>",
                "default": "",
                "desc": "Boolean stability flags matching x and y.",
            },
            {
                "name": "cfg",
                "type": "&BifurcationConfig",
                "default": "",
                "desc": "Branch and bifurcation marker configuration.",
            },
        ],
        "example": """use plotato::{BifurcationConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let x = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let y = [0.0; 5];
    let stable = [true, true, false, false, false];
    let mut fig = subplots(1, 1);
    fig.axes(0).try_bifurcation(&x, &y, &stable, &BifurcationConfig::default())?;
    fig.save("bifurcation.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::trajectory": {
        "notes": "Plots a NaN-safe phase-space trajectory (x, y) with directional arrowheads spaced by normalized arc length and optional start/end state markers. Cross-language equivalents: Python ax.trajectory(), Julia trajectory!, C99 plotato_add_trajectory.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space x-coordinates (NaN splits discontinuous segments cleanly).",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space y-coordinates matching x.",
            },
            {
                "name": "cfg",
                "type": "&TrajectoryConfig",
                "default": "",
                "desc": "Styling config for color, linewidth, n_arrows, arrow_positions, arrow_size, start_marker, end_marker, and label.",
            },
        ],
        "example": """use plotato::{PlotatoError, TrajectoryConfig, subplots};

fn main() -> Result<(), PlotatoError> {
    let n = 180;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 * 0.06;
        let r = 1.0 + 0.5 * (-0.25 * t).exp();
        x.push(r * t.cos());
        y.push(r * t.sin());
    }
    let mut cfg = TrajectoryConfig::default();
    cfg.n_arrows = 4;
    cfg.start_marker = true;
    cfg.label = Some("Orbit".into());

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .trajectory(&x, &y, &cfg)
        .xlabel("x")
        .ylabel("y")
        .title("Phase trajectory");
    fig.save("trajectory.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::try_trajectory": {
        "notes": "Fallible counterpart to AxesHandle::trajectory returning Result<&mut Self, PlotatoError> on length mismatches or invalid config values.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space x-coordinates.",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space y-coordinates matching x.",
            },
            {
                "name": "cfg",
                "type": "&TrajectoryConfig",
                "default": "",
                "desc": "Trajectory styling and arrowhead configuration.",
            },
        ],
        "example": """use plotato::{PlotatoError, TrajectoryConfig, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0).try_trajectory(&[0.0, 1.0, 2.0], &[0.0, 0.8, 0.2], &TrajectoryConfig::default())?;
    fig.save("trajectory.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "Plotato.fixed_points!": {
        "notes": "Plots Strogatz-style equilibrium and bifurcation markers on ax. Each stability element accepts a String/Symbol ('stable', 'unstable', 'saddle', 'bifurcation' and aliases), Bool (true = stable, false = unstable), or integer code (1, -1, 0, 2). Cross-language equivalents: Python ax.fixed_points() / ax.equilibria(), Rust AxesHandle::fixed_points, C99 plotato_add_fixed_points.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "X-coordinates of fixed points.",
            },
            {
                "name": "y",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Y-coordinates matching x.",
            },
            {
                "name": "stability",
                "type": "AbstractVector",
                "default": "",
                "desc": "Per-point stability kinds (String/Symbol, Bool, or integer code 1/-1/0/2).",
            },
            {
                "name": "labels",
                "type": "Union{Nothing, AbstractVector}",
                "default": "nothing",
                "desc": "Optional per-point text labels.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional marker color override (defaults to theme ink).",
            },
            {
                "name": "marker_size",
                "type": "Real",
                "default": "48.0",
                "desc": "Marker area in points squared.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.2, 3.0))
x = range(-1.5, 1.5, length=160)
plot!(ax, x, x .- x.^3; color="#28b7b4", linewidth=2.0)
fixed_points!(
    ax,
    [-1.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
    [:stable, :unstable, :stable];
    labels=["x-*", "0", "x+*"],
    marker_size=52.0,
)
format!(ax; title="Equilibria", xlabel="x", ylabel="dx/dt")
savefig(fig, "fixed_points.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.bifurcation!": {
        "notes": "Plots a bifurcation branch (x, y) partitioned by stable flags into solid (stable) and dashed (unstable) segments with shared transition midpoints and optional bifurcation diamonds. Cross-language equivalents: Python ax.bifurcation(), Rust AxesHandle::bifurcation, C99 plotato_add_bifurcation.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Continuation parameter values along the horizontal axis.",
            },
            {
                "name": "y",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Equilibrium branch coordinates matching x.",
            },
            {
                "name": "stable",
                "type": "AbstractVector",
                "default": "",
                "desc": "Boolean or integer stability flags matching x and y.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional branch color override.",
            },
            {
                "name": "linewidth",
                "type": "Real",
                "default": "2.0",
                "desc": "Branch stroke width in points.",
            },
            {
                "name": "mark_bifurcations",
                "type": "Bool",
                "default": "true",
                "desc": "Mark stability-flip transitions with bifurcation diamonds when true.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.4, 3.0))
mu = collect(range(-1.0, 1.5, length=180))
bifurcation!(ax, mu, zeros(length(mu)), mu .< 0.0; color="#28b7b4", linewidth=2.0, mark_bifurcations=true)
format!(ax; title="Bifurcation branch", xlabel="mu", ylabel="x*")
savefig(fig, "bifurcation.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.trajectory!": {
        "notes": "Plots a NaN-safe phase-space trajectory (x, y) with n_arrows directional arrowheads spaced evenly along normalized arc length. Cross-language equivalents: Python ax.trajectory(), Rust AxesHandle::trajectory, C99 plotato_add_trajectory.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Phase-space x-coordinates.",
            },
            {
                "name": "y",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Phase-space y-coordinates matching x.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional trajectory and arrowhead color.",
            },
            {
                "name": "linewidth",
                "type": "Real",
                "default": "1.6",
                "desc": "Trajectory stroke width in points.",
            },
            {
                "name": "n_arrows",
                "type": "Integer",
                "default": "3",
                "desc": "Number of evenly spaced arc-length directional arrowheads.",
            },
            {
                "name": "label",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional legend label for the trajectory.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.0, 3.4))
t = range(0.0, 4pi, length=240)
r = 1.0 .+ 0.5 .* exp.(-0.25 .* t)
trajectory!(ax, r .* cos.(t), r .* sin.(t); color="#e87d4b", linewidth=1.8, n_arrows=4, label="Orbit")
format!(ax; title="Phase trajectory", xlabel="x", ylabel="y")
savefig(fig, "trajectory.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "plotato_add_fixed_points": {
        "notes": "Adds Strogatz-style equilibrium and bifurcation markers to subplot ax_idx via the C99 ABI. stability_codes uses 1 = Stable (filled circle), -1 = Unstable (open circle), 0 = Saddle / half-stable (left half-filled circle), and 2 = Bifurcation (warm-copper diamond). Cross-language equivalents: Python ax.fixed_points() / ax.equilibria(), Rust AxesHandle::fixed_points, Julia fixed_points!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n x-coordinates.",
            },
            {
                "name": "y",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n y-coordinates.",
            },
            {
                "name": "stability_codes",
                "type": "const int32_t *",
                "default": "",
                "desc": "Pointer to n stability codes (1 = stable, -1 = unstable, 0 = saddle, 2 = bifurcation).",
            },
            {
                "name": "labels",
                "type": "const char *const *",
                "default": "NULL",
                "desc": "Optional array of n NUL-terminated UTF-8 labels (or NULL).",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of fixed points.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex color string (NULL or empty for theme ink).",
            },
            {
                "name": "marker_size",
                "type": "double",
                "default": "48.0",
                "desc": "Marker area in pt^2 (pass <= 0.0 for default 48.0).",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.4, 3.0, 150.0);
const double xs[3] = {-1.0, 0.0, 1.0};
const double ys[3] = {0.0, 0.0, 0.0};
const int32_t codes[3] = {1, -1, 1};
const char *labels[3] = {"x-*", "0", "x+*"};

plotato_add_fixed_points(fig, 0, xs, ys, codes, labels, 3, NULL, 48.0);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_bifurcation": {
        "notes": "Adds a bifurcation branch (x, y) partitioned by stable_flags (!= 0 solid stable, 0 dashed unstable) with zero-gap transition midpoints and optional bifurcation diamonds to subplot ax_idx. Cross-language equivalents: Python ax.bifurcation(), Rust AxesHandle::bifurcation, Julia bifurcation!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n bifurcation parameter values.",
            },
            {
                "name": "y",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n equilibrium branch values.",
            },
            {
                "name": "stable_flags",
                "type": "const int32_t *",
                "default": "",
                "desc": "Pointer to n stability flags (non-zero = solid stable, 0 = dashed unstable).",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of points along the branch.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex color string (NULL or empty for next theme cycle color).",
            },
            {
                "name": "linewidth",
                "type": "double",
                "default": "2.0",
                "desc": "Branch stroke width in pt (pass <= 0.0 for default 2.0).",
            },
            {
                "name": "mark_bifurcations",
                "type": "int32_t",
                "default": "1",
                "desc": "Non-zero to mark stability-flip transitions with bifurcation diamonds.",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.4, 3.0, 150.0);
const double mu[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
const double y0[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
const int32_t stable[5] = {1, 1, 0, 0, 0};

plotato_add_bifurcation(fig, 0, mu, y0, stable, 5, "#28b7b4", 2.0, 1);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_trajectory": {
        "notes": "Adds a NaN-safe phase-space trajectory (x, y) with n_arrows normalized arc-length directional arrowheads to subplot ax_idx. Cross-language equivalents: Python ax.trajectory(), Rust AxesHandle::trajectory, Julia trajectory!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n phase-space x-coordinates.",
            },
            {
                "name": "y",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n phase-space y-coordinates.",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of trajectory vertices.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex color string (NULL or empty for next theme cycle color).",
            },
            {
                "name": "linewidth",
                "type": "double",
                "default": "1.6",
                "desc": "Stroke width in pt (pass <= 0.0 for default 1.6).",
            },
            {
                "name": "n_arrows",
                "type": "size_t",
                "default": "3",
                "desc": "Number of evenly spaced normalized arc-length arrowheads.",
            },
            {
                "name": "label",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional NUL-terminated legend label (or NULL).",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.4, 150.0);
double xs[120], ys[120];
for (size_t i = 0; i < 120; ++i) {
    double t = (double)i * 0.1;
    double r = 1.0 + 0.5 * exp(-0.25 * t);
    xs[i] = r * cos(t);
    ys[i] = r * sin(t);
}

plotato_add_trajectory(fig, 0, xs, ys, 120, "#e87d4b", 1.8, 4, "Orbit");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "ax.choropleth": {
        "notes": "Renders geographic choropleths natively in pure Rust with zero Cartopy, GEOS, or PROJ dependencies. Pass a mapping or sequence with country=True to color all 177 bundled Natural Earth 110m countries (matching ISO-A3, ISO-A2, canonical names, and aliases such as 'UK', 'USA', and 'Holland'). Pass a GeoJSON string or mapping with a property key to parse and color GeoJSON FeatureCollections, Polygons, and MultiPolygons directly in Rust with automatic antimeridian ring splitting. Cross-language equivalents: Rust AxesHandle::choropleth_countries / AxesHandle::choropleth_geojson, Julia choropleth! / choropleth_geojson!, C99 plotato_add_country_choropleth / plotato_add_geojson_choropleth.",
        "param_docs": {
            "geometries": "Country dict or sequence (when country=True), GeoJSON string or dict, GeoDataFrame, or list of polygon rings.",
            "values": "Numeric scalar values per feature, or a GeoJSON property key string when geometries is GeoJSON.",
            "country": "Match inputs against the 177 bundled Natural Earth 110m countries when True.",
            "cmap": "Colormap name or Colormap instance (default 'Viridis').",
            "missing_color": "Fill color for unmatched countries or NaN values (defaults to a theme-aware neutral fill).",
            "missing_kw": "Optional style overrides for missing or NaN features.",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.2)
ax.basemap("minimal")
m = ax.choropleth(
    {"USA": 82.0, "FRA": 79.0, "DEU": 88.0, "JPN": 91.0, "BRA": 58.0, "AUS": 84.0},
    country=True,
    cmap="Viridis",
)
ax.colorbar(m, loc="b", label="Index score")
ax.format(title="Pure-Rust 177-country choropleth")
fig.save("choropleth.svg")""",
        "returns": "Mappable suitable for ax.colorbar(m) or fig.colorbar(m).",
    },
    "ax.geo_raster": {
        "notes": "Reprojects and renders 2D scalar or 3D RGB/RGBA geospatial rasters across all 51 built-in projections using native pure-Rust inverse-projection scanlines. Accepts 2D/3D NumPy arrays (with extent or 1D lon/lat), xarray.DataArray (auto-detecting coordinates, rioxarray or CF spatial_ref/grid_mapping CRS, and nodata with zero mandatory rioxarray/rasterio dependency), or a GeoTIFF path (.tif/.tiff with pure-Python TIFF/GeoTIFF tag fallback). Outside-projection, outside-limb, and nodata pixels composite 100% transparently across SVG, PDF, CPU PNG, and WGPU. Cross-language equivalents: Rust AxesHandle::geo_raster, Julia geo_raster!, C99 plotato_add_geo_raster.",
        "param_docs": {
            "data": "2D scalar array, 3D RGB/RGBA array, xarray.DataArray, or path to a GeoTIFF (.tif/.tiff) file.",
            "extent": "Geographic bounds (lon_min, lon_max, lat_min, lat_max); supports [-180, 180], [0, 360], and descending lat rows.",
            "lon": "Optional 1D longitude coordinate array used when extent is omitted.",
            "lat": "Optional 1D latitude coordinate array used when extent is omitted.",
            "cmap": "Colormap name or Colormap instance (default 'Viridis').",
            "interp": "Resampling kernel: 'bilinear' (default) or 'nearest'.",
            "nodata": "Sentinel nodata value masked to transparent alongside NaN/Inf.",
            "out_shape": "Output projected grid resolution (out_rows, out_cols) (default (256, 512)).",
        },
        "example": """import numpy as np
import plotato as plt

lat = np.linspace(89.0, -89.0, 90)
lon = np.linspace(-179.0, 179.0, 180)
LON, LAT = np.meshgrid(lon, lat)
field = np.cos(np.deg2rad(LAT)) * np.cos(np.deg2rad(LON))

fig, ax = plt.subplots(proj="robinson", refwidth=5.4)
m = ax.geo_raster(field, extent=(-180, 180, -90, 90), cmap="Viridis", interp="bilinear")
ax.colorbar(m, loc="b", label="Field")
ax.format(title="Pure-Rust inverse-projected geospatial raster")
fig.save("geo_raster.svg")""",
        "returns": "Mappable suitable for ax.colorbar(m) or fig.colorbar(m).",
    },
    "ax.geo_vector": {
        "notes": "Overlays geographic vector geometries (Polygons, MultiPolygons, LineStrings, MultiLineStrings, Points, and MultiPoints) cleanly across all 51 built-in projections with antimeridian seam handling. Accepts GeoJSON files/strings/dicts, binary ESRI Shapefiles (.shp + optional .dbf via pure-Python reader), GeoParquet (.parquet/.geoparquet via pyarrow + pure-Python WKB decoder), or any object implementing __geo_interface__ (including GeoDataFrame and shapely geometries). Pass column= for automatic choropleth coloring and colorbar support.",
        "param_docs": {
            "source": "Path (.geojson/.json/.shp/.parquet/.geoparquet), GeoJSON dict/string, or __geo_interface__ object.",
            "facecolor": "Fill color for polygons (or 'none' for outline-only).",
            "edgecolor": "Stroke color for polygon edges and lines.",
            "linewidth": "Stroke width in points (default 0.8).",
            "column": "Optional feature attribute key for continuous choropleth coloring.",
            "cmap": "Colormap used when column is specified (default 'Viridis').",
            "size": "Marker area in points^2 for Point/MultiPoint features.",
            "marker": "Marker shape for Point/MultiPoint features (default 'o').",
        },
        "example": """import plotato as plt

fc = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"score": 42.0},
            "geometry": {"type": "Polygon", "coordinates": [[[-10, 35], [20, 35], [20, 55], [-10, 55], [-10, 35]]]},
        },
        {
            "type": "Feature",
            "properties": {"score": 88.0},
            "geometry": {"type": "Polygon", "coordinates": [[[25, 35], [55, 35], [55, 55], [25, 55], [25, 35]]]},
        },
    ],
}
fig, ax = plt.subplots(proj="robinson", refwidth=5.4)
ax.basemap("minimal")
m = ax.geo_vector(fc, column="score", cmap="Plasma", colorbar=True)
ax.format(title="Geospatial vector choropleth overlay")
fig.save("geo_vector.svg")""",
        "returns": "Mappable when column is given, otherwise the Axes instance.",
    },
    "ax.basemap": {
        "notes": "Applies one of 6 curated cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') or common aliases to a geographic axes in one call. Coordinates land, ocean, coastlines, borders, lakes, rivers, graticules, canvas facecolor, and frame colors automatically. Cross-language equivalents: Rust AxesHandle::basemap / AxesHandle::basemap_named, Julia basemap!, C99 plotato_set_basemap.",
        "param_docs": {
            "preset": "Preset name or alias: 'physical' ('atlas', 'natural', 'terrain', 'earth'), 'dark' ('dark_matter', 'night'), 'minimal' ('positron', 'light', 'clean'), 'voyager' ('editorial', 'carto'), 'ocean' ('marine', 'nautical'), or 'blueprint' ('cyanotype', 'technical').",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("physical")
ax.format(title="Physical atlas basemap")
fig.save("basemap.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.great_circle": {
        "notes": "Draws an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) in pure Rust. Splits trans-Pacific paths cleanly across +/-180 deg with no horizontal wrap streak, places optional directional arrowheads and endpoint markers, and returns the exact haversine distance in kilometers. Cross-language equivalents: Rust AxesHandle::great_circle, Julia great_circle!, C99 plotato_add_great_circle.",
        "param_docs": {
            "lon0": "Origin longitude in degrees East.",
            "lat0": "Origin latitude in degrees North.",
            "lon1": "Destination longitude in degrees East.",
            "lat1": "Destination latitude in degrees North.",
            "n_points": "Number of spherical interpolation samples along the geodesic (default 128).",
            "n_arrows": "Number of directional arrowheads placed along the route (0 disables; default 1).",
            "endpoint_markers": "Draw circular markers at origin and destination when True (default True).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.2)
ax.basemap("dark")
km = ax.great_circle(139.69, 35.69, -122.42, 37.77, color="#e87d4b", linewidth=2.0, n_arrows=2, label="Tokyo -> SF")
ax.legend(loc="ll")
ax.format(title=f"Trans-Pacific geodesic ({km:.0f} km)")
fig.save("great_circle.svg")""",
        "returns": "Great-circle distance in kilometers (float).",
    },
    "ax.tissot": {
        "notes": "Draws Tissot's indicatrix spherical circles of true geodesic radius radius_km centered at each (lons[i], lats[i]) to visualize areal and angular map projection distortion. Splits circles that straddle the cut meridian and skips back-hemisphere points on orthographic globes. Cross-language equivalents: Rust AxesHandle::tissot, Julia tissot!, C99 plotato_add_tissot.",
        "param_docs": {
            "lons": "Sequence of center longitudes in degrees East.",
            "lats": "Sequence of center latitudes in degrees North matching lons.",
            "radius_km": "True spherical geodesic radius in kilometers (default 500.0).",
            "n_points": "Number of vertices sampled around each spherical circle (default 64).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("blueprint")
lons = [-120.0, 0.0, 120.0] * 3
lats = [-45.0] * 3 + [0.0] * 3 + [45.0] * 3
ax.tissot(lons, lats, radius_km=600.0, color="#e87d4b", alpha=0.38)
ax.format(title="Tissot indicatrices (600 km)")
fig.save("tissot.svg")""",
        "returns": "Number of projected polygon patches emitted (int).",
    },
    "ax.north_arrow": {
        "notes": "Adds a crisp two-tone cartographic compass North arrow and cardinal label inside a borderless 1:1 inset overlay so the arrow never warps under map projections. Automatically chooses high-contrast colors on light or dark basemaps when color is omitted. Cross-language equivalents: Rust AxesHandle::north_arrow, Julia north_arrow!, C99 plotato_add_north_arrow.",
        "param_docs": {
            "x": "Horizontal center in axes-fraction coordinates [0, 1] (default 0.92).",
            "y": "Vertical center in axes-fraction coordinates [0, 1] (default 0.86).",
            "size": "Overall compass size in axes-fraction units (default 0.11).",
            "label": "Cardinal label placed above the compass arrow (default 'N').",
            "color": "Primary filled half color (auto-contrasts with basemap when None).",
            "accent_color": "Secondary light/highlight half color (auto-contrasts when None).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("physical")
ax.north_arrow(x=0.92, y=0.86, size=0.11, label="N")
fig.save("north_arrow.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.geo_scalebar": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar anchored in axes-fraction coordinates. Computes a clean rounded distance step at the map's center latitude via haversine_km when length is omitted, adapts ink contrast to light or dark basemaps, and returns the chosen length in km or miles. Cross-language equivalents: Rust AxesHandle::geo_scalebar, Julia geo_scalebar!, C99 plotato_add_geo_scalebar.",
        "param_docs": {
            "x": "Bottom-left horizontal anchor in axes-fraction coordinates [0, 1] (default 0.06).",
            "y": "Bottom-left vertical anchor in axes-fraction coordinates [0, 1] (default 0.06).",
            "length": "Explicit bar length in units, or None to auto-select a rounded cartographic step.",
            "units": "Distance unit: 'km' ('kilometers') or 'mi' ('miles'). Default is 'km'.",
            "segments": "Number of alternating dark and light segments along the bar (default 4).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("voyager")
chosen_km = ax.geo_scalebar(x=0.06, y=0.06, units="km", segments=4)
ax.format(title=f"Scalebar ({chosen_km:.0f} km)")
fig.save("geo_scalebar.svg")""",
        "returns": "Chosen scalebar length in the requested unit (float).",
    },
    "plt.haversine_km": {
        "notes": "Computes the spherical great-circle distance in kilometers between (lon0, lat0) and (lon1, lat1) using plotato-geo's mean Earth radius (6371.0088 km). Rust equivalent: plotato_geo::haversine_km.",
        "param_docs": {
            "lon0": "Origin longitude in degrees East.",
            "lat0": "Origin latitude in degrees North.",
            "lon1": "Destination longitude in degrees East.",
            "lat1": "Destination latitude in degrees North.",
        },
        "example": """import plotato as plt

km = plt.haversine_km(-74.006, 40.7128, 139.6917, 35.6895)
print(f"NYC to Tokyo: {km:.1f} km")""",
        "returns": "Great-circle distance in kilometers (float).",
    },
    "plt.builtin_countries": {
        "notes": "Returns metadata for all 177 bundled Natural Earth 110m countries embedded in plotato-geo (44 KiB compressed). Each tuple holds (iso_a3, iso_a2, name) for inspection or validation before calling ax.choropleth(..., country=True). Rust equivalent: plotato_geo::world_countries.",
        "example": """import plotato as plt

countries = plt.builtin_countries()
print(len(countries), countries[:3])""",
        "returns": "List of (iso_a3, iso_a2, name) string tuples for all 177 bundled countries.",
    },
    "plt.available_basemaps": {
        "notes": "Returns the canonical names of all 6 built-in cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') accepted by ax.basemap() and ax.format(basemap=...). Rust equivalent: BasemapPreset::all.",
        "example": """import plotato as plt

print(plt.available_basemaps())""",
        "returns": "List of canonical basemap preset names (list[str]).",
    },
    "AxesHandle::basemap": {
        "notes": "Applies a typed BasemapPreset (Physical, Dark, Minimal, Voyager, Ocean, or Blueprint) to this subplot, coordinating land, ocean, coastlines, borders, lakes, rivers, graticules, and frame colors. Cross-language equivalents: Python ax.basemap(), Julia basemap!, C99 plotato_set_basemap.",
        "params": [
            {
                "name": "preset",
                "type": "BasemapPreset",
                "default": "",
                "desc": "One of Physical, Dark, Minimal, Voyager, Ocean, or Blueprint.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .geo(GeoProjection::Robinson)
        .basemap(BasemapPreset::Physical)
        .title("Physical basemap");
    fig.save("basemap.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::basemap_named": {
        "notes": "Parses a case-insensitive basemap preset name or alias ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint', 'positron', 'dark_matter', 'cyanotype', and others) and applies it to this subplot. Cross-language equivalents: Python ax.basemap(), Julia basemap!, C99 plotato_set_basemap.",
        "params": [
            {
                "name": "name",
                "type": "&str",
                "default": "",
                "desc": "Canonical preset name or cartographic alias.",
            },
        ],
        "example": """use plotato::{GeoProjection, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0).geo(GeoProjection::Mollweide).basemap_named("voyager")?;
    fig.save("voyager.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::choropleth_countries": {
        "notes": "Draws a global country choropleth across all 177 bundled Natural Earth 110m countries using (country_code_or_name, value) pairs. Accepts ISO-A3, ISO-A2, canonical names, and common aliases with zero external GIS files. Cross-language equivalents: Python ax.choropleth(..., country=True), Julia choropleth!, C99 plotato_add_country_choropleth.",
        "params": [
            {
                "name": "country_values",
                "type": "&[(&str, f64)]",
                "default": "",
                "desc": "Slice of (country code or name, scalar value) pairs.",
            },
            {
                "name": "cfg",
                "type": "&ChoroplethConfig",
                "default": "",
                "desc": "Colormap, vmin/vmax, border styling, opacity, and missing-value fill config.",
            },
        ],
        "example": """use plotato::{BasemapPreset, ChoroplethConfig, GeoProjection, PlotatoError, Side, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Minimal);
    let (vmin, vmax) = ax.choropleth_countries(
        &[("USA", 42.0), ("FRA", 68.0), ("JPN", 91.0)],
        &ChoroplethConfig::default(),
    )?;
    ax.colorbar(Side::Bottom, "Viridis", vmin, vmax, Some("Index"));
    fig.save("choropleth.svg")
}""",
        "returns": "Result<(f64, f64), PlotatoError> with the normalized (vmin, vmax) bounds.",
    },
    "AxesHandle::choropleth_geojson": {
        "notes": "Parses a GeoJSON document in pure Rust (FeatureCollection, Feature, Polygon, MultiPolygon, or GeometryCollection) and draws a choropleth keyed by value_property with antimeridian ring splitting. Cross-language equivalents: Python ax.choropleth(geojson, prop), Julia choropleth_geojson!, C99 plotato_add_geojson_choropleth.",
        "params": [
            {
                "name": "geojson",
                "type": "&str",
                "default": "",
                "desc": "UTF-8 GeoJSON document string.",
            },
            {
                "name": "value_property",
                "type": "&str",
                "default": "",
                "desc": "Feature property key holding numeric scalar values.",
            },
            {
                "name": "cfg",
                "type": "&ChoroplethConfig",
                "default": "",
                "desc": "Colormap, normalization, border, and missing-value config.",
            },
        ],
        "example": """use plotato::{ChoroplethConfig, GeoProjection, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let geojson = r#"{"type":"Feature","properties":{"v":50.0},"geometry":{"type":"Polygon","coordinates":[[[-10,35],[20,35],[20,55],[-10,55],[-10,35]]]}}"#;
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson);
    ax.choropleth_geojson(geojson, "v", &ChoroplethConfig::default())?;
    fig.save("geojson.svg")
}""",
        "returns": "Result<(f64, f64), PlotatoError> with the normalized (vmin, vmax) bounds.",
    },
    "AxesHandle::geo_raster": {
        "notes": "Reprojects a 2D geographic scalar raster onto any of the 51 built-in projections via native pure-Rust inverse-projection scanlines with transparent outside-limb and nodata masking across SVG, PDF, CPU PNG, and WGPU. Cross-language equivalents: Python ax.geo_raster(), Julia geo_raster!, C99 plotato_add_geo_raster.",
        "params": [
            {
                "name": "values",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Row-major 2D scalar raster of length nrows * ncols.",
            },
            {
                "name": "nrows",
                "type": "usize",
                "default": "",
                "desc": "Source raster row count (latitude axis).",
            },
            {
                "name": "ncols",
                "type": "usize",
                "default": "",
                "desc": "Source raster column count (longitude axis).",
            },
            {
                "name": "extent",
                "type": "GeoRasterExtent",
                "default": "",
                "desc": "Geographic bounds (lon_min, lon_max, lat_min, lat_max).",
            },
            {
                "name": "cfg",
                "type": "&GeoRasterConfig",
                "default": "",
                "desc": "Colormap, vmin/vmax, resampling kernel, nodata, output resolution, and opacity.",
            },
        ],
        "example": """use plotato::{GeoProjection, GeoRasterConfig, GeoRasterExtent, PlotatoError, Side, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson);
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let (vmin, vmax) = ax.geo_raster(&data, 2, 2, GeoRasterExtent::global(), &GeoRasterConfig::default())?;
    ax.colorbar(Side::Bottom, "Viridis", vmin, vmax, Some("Value"));
    fig.save("geo_raster.svg")
}""",
        "returns": "Result<(f64, f64), PlotatoError> with the normalized (vmin, vmax) bounds.",
    },
    "AxesHandle::great_circle": {
        "notes": "Draws an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) with optional directional arrows and endpoint markers. Returns the geodesic distance in kilometers. Cross-language equivalents: Python ax.great_circle(), Julia great_circle!, C99 plotato_add_great_circle.",
        "params": [
            {
                "name": "lon0",
                "type": "f64",
                "default": "",
                "desc": "Origin longitude in degrees East.",
            },
            {
                "name": "lat0",
                "type": "f64",
                "default": "",
                "desc": "Origin latitude in degrees North.",
            },
            {
                "name": "lon1",
                "type": "f64",
                "default": "",
                "desc": "Destination longitude in degrees East.",
            },
            {
                "name": "lat1",
                "type": "f64",
                "default": "",
                "desc": "Destination latitude in degrees North.",
            },
            {
                "name": "cfg",
                "type": "&GreatCircleConfig",
                "default": "",
                "desc": "Sampling count, stroke style, directional arrow count, endpoint markers, and label.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, GreatCircleConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Dark);
    let km = ax.great_circle(139.69, 35.69, -122.42, 37.77, &GreatCircleConfig::default())?;
    ax.title(&format!("Route: {km:.0} km"));
    fig.save("route.svg")
}""",
        "returns": "Result<f64, PlotatoError> containing the great-circle distance in kilometers.",
    },
    "AxesHandle::tissot": {
        "notes": "Draws Tissot's indicatrix spherical circles of true geodesic radius radius_km centered at each (lons[i], lats[i]). Automatically splits circles crossing the cut meridian and skips back-hemisphere circles on orthographic globes. Cross-language equivalents: Python ax.tissot(), Julia tissot!, C99 plotato_add_tissot.",
        "params": [
            {
                "name": "lons",
                "type": "&[f64]",
                "default": "",
                "desc": "Center longitudes in degrees East.",
            },
            {
                "name": "lats",
                "type": "&[f64]",
                "default": "",
                "desc": "Center latitudes in degrees North matching lons.",
            },
            {
                "name": "radius_km",
                "type": "f64",
                "default": "",
                "desc": "True geodesic radius in kilometers.",
            },
            {
                "name": "cfg",
                "type": "&TissotConfig",
                "default": "",
                "desc": "Vertex count, fill/edge colors, stroke width, alpha, and hatch pattern.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, PlotatoError, TissotConfig, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Mollweide).basemap(BasemapPreset::Blueprint);
    ax.tissot(&[-120.0, 0.0, 120.0], &[-30.0, 0.0, 45.0], 600.0, &TissotConfig::default())?;
    fig.save("tissot.svg")
}""",
        "returns": "Result<usize, PlotatoError> with the number of projected polygon patches emitted.",
    },
    "AxesHandle::north_arrow": {
        "notes": "Adds a two-tone cartographic compass North arrow inside a borderless 1:1 inset overlay that adapts contrast to light or dark basemaps. Cross-language equivalents: Python ax.north_arrow(), Julia north_arrow!, C99 plotato_add_north_arrow.",
        "params": [
            {
                "name": "cfg",
                "type": "&NorthArrowConfig",
                "default": "",
                "desc": "Axes-fraction center (x, y), size, cardinal label, colors, font size, and edgewidth.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, NorthArrowConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Physical);
    ax.north_arrow(&NorthArrowConfig::default())?;
    fig.save("north_arrow.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::geo_scalebar": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar anchored in axes-fraction coordinates and returns the chosen length in cfg.unit (Km or Miles). Cross-language equivalents: Python ax.geo_scalebar(), Julia geo_scalebar!, C99 plotato_add_geo_scalebar.",
        "params": [
            {
                "name": "cfg",
                "type": "&GeoScalebarConfig",
                "default": "",
                "desc": "Anchor (x, y), width/height fractions, unit (Km/Miles), optional explicit length, segment count, and ref_lat.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, GeoScalebarConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Voyager);
    let _km = ax.geo_scalebar(&GeoScalebarConfig::default())?;
    fig.save("scalebar.svg")
}""",
        "returns": "Result<f64, PlotatoError> containing the chosen scalebar length.",
    },
    "Plotato.basemap!": {
        "notes": "Applies one of 6 curated cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') or aliases to ax. Accepts String or Symbol. Cross-language equivalents: Python ax.basemap(), Rust AxesHandle::basemap, C99 plotato_set_basemap.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "preset",
                "type": "Union{AbstractString, Symbol}",
                "default": "",
                "desc": 'Basemap preset name or alias (such as :physical or "voyager").',
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
basemap!(ax, :physical)
format!(ax; title="Physical basemap")
savefig(fig, "basemap.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.choropleth!": {
        "notes": "Draws a global country choropleth across all 177 bundled Natural Earth 110m countries using parallel (codes, values) vectors or a country dictionary (ISO-A3, ISO-A2, names, or aliases). Cross-language equivalents: Python ax.choropleth(..., country=True), Rust AxesHandle::choropleth_countries, C99 plotato_add_country_choropleth.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "codes",
                "type": "AbstractVector{<:AbstractString} | AbstractDict",
                "default": "",
                "desc": "Country codes/names vector paired with values, or a Dict mapping codes/names to values.",
            },
            {
                "name": "values",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Numeric values matching codes (omit when passing a Dict).",
            },
            {
                "name": "colormap",
                "type": "Union{Nothing, AbstractString}",
                "default": '"Viridis"',
                "desc": "Colormap name.",
            },
            {
                "name": "vmin",
                "type": "Real",
                "default": "NaN",
                "desc": "Lower normalization bound (NaN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "Real",
                "default": "NaN",
                "desc": "Upper normalization bound (NaN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional fill color for unmatched countries.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.6))
basemap!(ax, "minimal")
choropleth!(ax, Dict("USA" => 42.0, "FRA" => 68.0, "JPN" => 91.0); colormap="Viridis")
savefig(fig, "choropleth.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.choropleth_geojson!": {
        "notes": "Parses a GeoJSON document in pure Rust and draws a choropleth keyed by value_property. Cross-language equivalents: Python ax.choropleth(geojson, prop), Rust AxesHandle::choropleth_geojson, C99 plotato_add_geojson_choropleth.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "geojson",
                "type": "AbstractString",
                "default": "",
                "desc": "GeoJSON FeatureCollection, Feature, Polygon, or MultiPolygon string.",
            },
            {
                "name": "value_property",
                "type": "Union{AbstractString, Symbol}",
                "default": "",
                "desc": "Property name holding numeric scalar values.",
            },
            {
                "name": "colormap",
                "type": "Union{Nothing, AbstractString}",
                "default": '"Viridis"',
                "desc": "Colormap name.",
            },
            {
                "name": "vmin",
                "type": "Real",
                "default": "NaN",
                "desc": "Lower normalization bound (NaN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "Real",
                "default": "NaN",
                "desc": "Upper normalization bound (NaN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional fill color for features missing value_property.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
basemap!(ax, :voyager)
geojson = \"\"\"{"type":"Feature","properties":{"score":50},"geometry":{"type":"Polygon","coordinates":[[[-10,35],[20,35],[20,55],[-10,55],[-10,35]]]}}\"\"\"
choropleth_geojson!(ax, geojson, :score; colormap="Plasma")
savefig(fig, "geojson.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.geo_raster!": {
        "notes": "Reprojects a 2D geographic scalar matrix onto ax's map projection (all 51 projections) via native pure-Rust inverse-projection scanlines with transparent outside-limb and nodata masking. Cross-language equivalents: Python ax.geo_raster(), Rust AxesHandle::geo_raster, C99 plotato_add_geo_raster.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target geographic subplot handle.",
            },
            {
                "name": "data",
                "type": "AbstractMatrix{<:Real}",
                "default": "",
                "desc": "2D scalar raster matrix (row 1 = lat_max north-up).",
            },
            {
                "name": "extent",
                "type": "NTuple{4, Real}",
                "default": "(-180.0, 180.0, -90.0, 90.0)",
                "desc": "Geographic bounds (lon_min, lon_max, lat_min, lat_max).",
            },
            {
                "name": "colormap",
                "type": "Union{Nothing, AbstractString}",
                "default": '"Viridis"',
                "desc": "Colormap name.",
            },
            {
                "name": "vmin",
                "type": "Real",
                "default": "NaN",
                "desc": "Lower normalization bound (NaN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "Real",
                "default": "NaN",
                "desc": "Upper normalization bound (NaN auto-scales).",
            },
            {
                "name": "interp",
                "type": "AbstractString",
                "default": '"bilinear"',
                "desc": "Resampling kernel ('bilinear' or 'nearest').",
            },
            {
                "name": "nodata",
                "type": "Real",
                "default": "NaN",
                "desc": "Optional nodata sentinel value.",
            },
            {
                "name": "out_shape",
                "type": "NTuple{2, Integer}",
                "default": "(256, 512)",
                "desc": "Output projected raster dimensions (out_rows, out_cols).",
            },
            {
                "name": "alpha",
                "type": "Real",
                "default": "1.0",
                "desc": "Global opacity in [0, 1].",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
geo!(ax, "robinson")
grid = [cosd(lat) * cosd(lon) for lat in range(89, -89; length=36), lon in range(-179, 179; length=72)]
geo_raster!(ax, grid; extent=(-180.0, 180.0, -90.0, 90.0), colormap="Viridis")
series_colorbar!(ax; label="Field")
savefig(fig, "geo_raster.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.great_circle!": {
        "notes": "Draws an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) with optional directional arrowheads and legend label. Cross-language equivalents: Python ax.great_circle(), Rust AxesHandle::great_circle, C99 plotato_add_great_circle.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "lon0",
                "type": "Real",
                "default": "",
                "desc": "Origin longitude in degrees East.",
            },
            {
                "name": "lat0",
                "type": "Real",
                "default": "",
                "desc": "Origin latitude in degrees North.",
            },
            {
                "name": "lon1",
                "type": "Real",
                "default": "",
                "desc": "Destination longitude in degrees East.",
            },
            {
                "name": "lat1",
                "type": "Real",
                "default": "",
                "desc": "Destination latitude in degrees North.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional stroke color.",
            },
            {
                "name": "linewidth",
                "type": "Real",
                "default": "1.8",
                "desc": "Stroke width in points.",
            },
            {
                "name": "n_arrows",
                "type": "Integer",
                "default": "1",
                "desc": "Number of directional arrowheads (0 disables).",
            },
            {
                "name": "label",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional legend label.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
basemap!(ax, :dark)
great_circle!(ax, 139.69, 35.69, -122.42, 37.77; color="#e87d4b", n_arrows=2, label="Tokyo -> SF")
savefig(fig, "great_circle.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.tissot!": {
        "notes": "Draws Tissot's indicatrix spherical circles of radius radius_km centered at each (lons[i], lats[i]). Cross-language equivalents: Python ax.tissot(), Rust AxesHandle::tissot, C99 plotato_add_tissot.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "lons",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Center longitudes in degrees East.",
            },
            {
                "name": "lats",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Center latitudes in degrees North matching lons.",
            },
            {
                "name": "radius_km",
                "type": "Real",
                "default": "500.0",
                "desc": "True geodesic radius in kilometers.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional fill and edge color.",
            },
            {
                "name": "alpha",
                "type": "Real",
                "default": "0.35",
                "desc": "Fill opacity in [0, 1].",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
basemap!(ax, :blueprint)
tissot!(ax, [-120.0, 0.0, 120.0], [-30.0, 0.0, 45.0]; radius_km=600.0, color="#28b7b4", alpha=0.35)
savefig(fig, "tissot.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.north_arrow!": {
        "notes": "Adds a crisp two-tone cartographic compass North arrow overlay at axes-fraction coordinates (x, y). Cross-language equivalents: Python ax.north_arrow(), Rust AxesHandle::north_arrow, C99 plotato_add_north_arrow.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "Real",
                "default": "0.92",
                "desc": "Horizontal center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y",
                "type": "Real",
                "default": "0.86",
                "desc": "Vertical center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "size",
                "type": "Real",
                "default": "0.10",
                "desc": "Overall compass size in axes-fraction units.",
            },
            {
                "name": "label",
                "type": "Union{Nothing, AbstractString}",
                "default": '"N"',
                "desc": "Cardinal label above the compass arrow.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
basemap!(ax, :physical)
north_arrow!(ax; x=0.92, y=0.86, size=0.10, label="N")
savefig(fig, "north_arrow.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.geo_scalebar!": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar anchored at axes-fraction coordinates (x, y). Pass length_km <= 0.0 to auto-select a rounded distance step. Cross-language equivalents: Python ax.geo_scalebar(), Rust AxesHandle::geo_scalebar, C99 plotato_add_geo_scalebar.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "Real",
                "default": "0.08",
                "desc": "Bottom-left horizontal anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y",
                "type": "Real",
                "default": "0.08",
                "desc": "Bottom-left vertical anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "length_km",
                "type": "Real",
                "default": "0.0",
                "desc": "Explicit bar length in kilometers (<= 0.0 auto-selects a clean step).",
            },
            {
                "name": "units",
                "type": "Union{AbstractString, Symbol}",
                "default": '"km"',
                "desc": 'Display unit: "km" or "mi".',
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
basemap!(ax, :voyager)
geo_scalebar!(ax; x=0.08, y=0.08, length_km=0.0, units="km")
savefig(fig, "geo_scalebar.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "plotato_set_basemap": {
        "notes": "Applies one of 6 curated cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') or aliases to subplot ax_idx via the C99 ABI. Cross-language equivalents: Python ax.basemap(), Rust AxesHandle::basemap, Julia basemap!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "preset",
                "type": "const char *",
                "default": "",
                "desc": "NUL-terminated preset name or alias.",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "physical");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_country_choropleth": {
        "notes": "Adds a global country choropleth over all 177 bundled Natural Earth 110m countries to subplot ax_idx. Pass NAN for vmin/vmax to auto-scale from finite values. Cross-language equivalents: Python ax.choropleth(..., country=True), Rust AxesHandle::choropleth_countries, Julia choropleth!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "codes",
                "type": "const char *const *",
                "default": "",
                "desc": "Array of n ISO-A3, ISO-A2, canonical country name, or alias strings.",
            },
            {
                "name": "values",
                "type": "const double *",
                "default": "",
                "desc": "Array of n numeric values matching codes.",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of country entries.",
            },
            {
                "name": "colormap",
                "type": "const char *",
                "default": "NULL",
                "desc": "Colormap name (NULL or empty defaults to 'Viridis').",
            },
            {
                "name": "vmin",
                "type": "double",
                "default": "NAN",
                "desc": "Lower normalization bound (NAN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "double",
                "default": "NAN",
                "desc": "Upper normalization bound (NAN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional fill color for unmatched countries (NULL for theme default).",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
const char *codes[3] = {"USA", "FRA", "JPN"};
const double vals[3] = {42.0, 68.0, 91.0};
plotato_add_country_choropleth(fig, 0, codes, vals, 3, "Viridis", NAN, NAN, NULL);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_geojson_choropleth": {
        "notes": "Parses a UTF-8 GeoJSON document in pure Rust and adds a choropleth keyed by value_property to subplot ax_idx. Cross-language equivalents: Python ax.choropleth(geojson, prop), Rust AxesHandle::choropleth_geojson, Julia choropleth_geojson!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "geojson",
                "type": "const char *",
                "default": "",
                "desc": "NUL-terminated UTF-8 GeoJSON string.",
            },
            {
                "name": "value_property",
                "type": "const char *",
                "default": "",
                "desc": "Feature property name containing numeric values.",
            },
            {
                "name": "colormap",
                "type": "const char *",
                "default": "NULL",
                "desc": "Colormap name (NULL or empty defaults to 'Viridis').",
            },
            {
                "name": "vmin",
                "type": "double",
                "default": "NAN",
                "desc": "Lower normalization bound (NAN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "double",
                "default": "NAN",
                "desc": "Upper normalization bound (NAN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional fill color for features missing value_property.",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

const char *gj = "{\\"type\\":\\"Feature\\",\\"properties\\":{\\"v\\":50},\\"geometry\\":{\\"type\\":\\"Polygon\\",\\"coordinates\\":[[[-10,35],[20,35],[20,55],[-10,55],[-10,35]]]}}";
PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_add_geojson_choropleth(fig, 0, gj, "v", "Plasma", NAN, NAN, NULL);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_geo_raster": {
        "notes": "Reprojects a 2D geographic scalar raster onto subplot ax_idx's map projection (all 51 projections) via inverse-projection scanlines with transparent outside-limb and nodata masking. Cross-language equivalents: Python ax.geo_raster(), Rust AxesHandle::geo_raster, Julia geo_raster!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "values",
                "type": "const double *",
                "default": "",
                "desc": "Row-major 2D scalar raster of length nrows * ncols.",
            },
            {
                "name": "nrows",
                "type": "size_t",
                "default": "",
                "desc": "Source raster row count.",
            },
            {
                "name": "ncols",
                "type": "size_t",
                "default": "",
                "desc": "Source raster column count.",
            },
            {
                "name": "lon_min",
                "type": "double",
                "default": "-180.0",
                "desc": "Minimum source longitude in degrees.",
            },
            {
                "name": "lon_max",
                "type": "double",
                "default": "180.0",
                "desc": "Maximum source longitude in degrees.",
            },
            {
                "name": "lat_min",
                "type": "double",
                "default": "-90.0",
                "desc": "Minimum source latitude in degrees.",
            },
            {
                "name": "lat_max",
                "type": "double",
                "default": "90.0",
                "desc": "Maximum source latitude in degrees.",
            },
            {
                "name": "colormap",
                "type": "const char *",
                "default": "NULL",
                "desc": "Colormap name (NULL defaults to 'Viridis').",
            },
            {
                "name": "vmin",
                "type": "double",
                "default": "NAN",
                "desc": "Lower normalization bound (NAN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "double",
                "default": "NAN",
                "desc": "Upper normalization bound (NAN auto-scales).",
            },
            {
                "name": "interp",
                "type": "const char *",
                "default": '"bilinear"',
                "desc": "Resampling kernel ('bilinear' or 'nearest').",
            },
            {
                "name": "nodata",
                "type": "double",
                "default": "NAN",
                "desc": "Optional sentinel nodata value (NAN disables).",
            },
            {
                "name": "out_rows",
                "type": "size_t",
                "default": "256",
                "desc": "Output projected raster height (0 defaults to 256).",
            },
            {
                "name": "out_cols",
                "type": "size_t",
                "default": "512",
                "desc": "Output projected raster width (0 defaults to 512).",
            },
            {
                "name": "alpha",
                "type": "double",
                "default": "1.0",
                "desc": "Global opacity in [0, 1].",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_axes_geo(fig, 0, "robinson", NAN, NAN);
const double vals[4] = {1.0, 2.0, 3.0, 4.0};
plotato_add_geo_raster(fig, 0, vals, 2, 2, -180.0, 180.0, -90.0, 90.0, "Viridis", NAN, NAN, "bilinear", NAN, 128, 256, 1.0);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_great_circle": {
        "notes": "Adds an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) to subplot ax_idx via the C99 ABI. Cross-language equivalents: Python ax.great_circle(), Rust AxesHandle::great_circle, Julia great_circle!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "lon0",
                "type": "double",
                "default": "",
                "desc": "Origin longitude in degrees East.",
            },
            {
                "name": "lat0",
                "type": "double",
                "default": "",
                "desc": "Origin latitude in degrees North.",
            },
            {
                "name": "lon1",
                "type": "double",
                "default": "",
                "desc": "Destination longitude in degrees East.",
            },
            {
                "name": "lat1",
                "type": "double",
                "default": "",
                "desc": "Destination latitude in degrees North.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex stroke color (NULL for theme cycle).",
            },
            {
                "name": "linewidth",
                "type": "double",
                "default": "1.8",
                "desc": "Stroke width in points (<= 0.0 uses default 1.8).",
            },
            {
                "name": "n_arrows",
                "type": "size_t",
                "default": "1",
                "desc": "Number of directional arrowheads along the route.",
            },
            {
                "name": "label",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional legend label (or NULL).",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "dark");
plotato_add_great_circle(fig, 0, 139.69, 35.69, -122.42, 37.77, "#e87d4b", 1.8, 2, "Tokyo -> SF");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_tissot": {
        "notes": "Adds Tissot's indicatrix spherical circles of radius radius_km centered at (lons[i], lats[i]) to subplot ax_idx via the C99 ABI. Cross-language equivalents: Python ax.tissot(), Rust AxesHandle::tissot, Julia tissot!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "lons",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n center longitudes in degrees East.",
            },
            {
                "name": "lats",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n center latitudes in degrees North.",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of indicatrix centers.",
            },
            {
                "name": "radius_km",
                "type": "double",
                "default": "500.0",
                "desc": "True spherical geodesic radius in kilometers.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional fill/edge color (NULL for theme cycle).",
            },
            {
                "name": "alpha",
                "type": "double",
                "default": "0.38",
                "desc": "Fill opacity in [0, 1] (NaN or < 0 uses default).",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
const double lons[3] = {-120.0, 0.0, 120.0};
const double lats[3] = {-30.0, 0.0, 45.0};
plotato_set_basemap(fig, 0, "blueprint");
plotato_add_tissot(fig, 0, lons, lats, 3, 600.0, "#28b7b4", 0.35);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_north_arrow": {
        "notes": "Adds a two-tone cartographic compass North arrow overlay at axes-fraction coordinates (x_frac, y_frac) on subplot ax_idx. Cross-language equivalents: Python ax.north_arrow(), Rust AxesHandle::north_arrow, Julia north_arrow!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x_frac",
                "type": "double",
                "default": "0.92",
                "desc": "Horizontal center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y_frac",
                "type": "double",
                "default": "0.86",
                "desc": "Vertical center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "size_frac",
                "type": "double",
                "default": "0.11",
                "desc": "Overall compass size in axes-fraction units (0.0 uses default).",
            },
            {
                "name": "label",
                "type": "const char *",
                "default": '"N"',
                "desc": "Optional cardinal label string (NULL keeps 'N').",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "physical");
plotato_add_north_arrow(fig, 0, 0.92, 0.86, 0.10, "N");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_geo_scalebar": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar overlay anchored at axes-fraction coordinates (x_frac, y_frac) on subplot ax_idx. Pass length_km <= 0.0 or NAN to auto-select a rounded cartographic step. Cross-language equivalents: Python ax.geo_scalebar(), Rust AxesHandle::geo_scalebar, Julia geo_scalebar!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x_frac",
                "type": "double",
                "default": "0.06",
                "desc": "Bottom-left horizontal anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y_frac",
                "type": "double",
                "default": "0.06",
                "desc": "Bottom-left vertical anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "length_km",
                "type": "double",
                "default": "0.0",
                "desc": "Explicit bar length in kilometers (<= 0.0 or NAN auto-selects).",
            },
            {
                "name": "units",
                "type": "const char *",
                "default": '"km"',
                "desc": "Display unit: 'km'/'kilometers' or 'mi'/'miles' (NULL defaults to 'km').",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "voyager");
plotato_add_geo_scalebar(fig, 0, 0.08, 0.08, 0.0, "km");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "ax.broken_axis": {
        "notes": "Converts an empty Cartesian subplot slot into an embedded BrokenAxes without disturbing sibling subplots, parent grid ratios, or figure guides. Pass dimensionless slot fractions (e.g. wspace=0.06) or percentages (e.g. '6%') for the break gap.",
        "example": """import numpy as np
import plotato as plt

fig, ax = plt.subplots(figsize=(7.2, 3.4))
bax = ax.broken_axis(xlims=[(0, 10), (90, 100)], wspace=0.06)
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Embedded broken X-axis")
bax.legend(loc="ul")
fig.save("broken_axis.svg")""",
        "returns": "BrokenAxes wrapper owning the slot-local broken sub-axes.",
    },
    "ax.broken_axes": {
        "notes": "Alias for ax.broken_axis(). Embeds a slot-local broken or split-scale axes grid inside an empty Cartesian subplot.",
        "example": """import numpy as np
import plotato as plt

fig, ax = plt.subplots(figsize=(7.2, 3.4))
bax = ax.broken_axes(xlims=[(0, 10), (90, 100)], wspace=0.06)
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Embedded broken X-axis")
bax.legend(loc="ul")
fig.save("broken_axes.svg")""",
        "returns": "BrokenAxes wrapper owning the slot-local broken sub-axes.",
    },
    "plt.broken_axes": {
        "notes": "Creates a standalone figure with broken or split-scale X and/or Y segments, automatic boundary interpolation, diagonal break slashes, and deduplicated legends.",
        "example": """import numpy as np
import plotato as plt

bax = plt.broken_axes(xlims=[(0, 10), (90, 100)], figsize=(7.6, 3.4))
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Broken X-axis")
bax.legend(loc="ul")
bax.save("broken_axes.svg")""",
        "returns": "BrokenAxes figure-level wrapper.",
    },
    "plotato.sci_proj.broken_axes": {
        "notes": "Creates a standalone figure with broken or split-scale X and/or Y segments, automatic boundary interpolation, diagonal break slashes, and deduplicated legends.",
        "example": """import numpy as np
import plotato as plt

bax = plt.broken_axes(xlims=[(0, 10), (90, 100)], figsize=(7.6, 3.4))
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Broken X-axis")
bax.legend(loc="ul")
bax.save("broken_axes.svg")""",
        "returns": "BrokenAxes figure-level wrapper.",
    },
    "broken_axes": {
        "notes": "Creates a standalone figure with broken or split-scale X and/or Y segments, automatic boundary interpolation, diagonal break slashes, and deduplicated legends.",
        "example": """import numpy as np
import plotato as plt

bax = plt.broken_axes(xlims=[(0, 10), (90, 100)], figsize=(7.6, 3.4))
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Broken X-axis")
bax.legend(loc="ul")
bax.save("broken_axes.svg")""",
        "returns": "BrokenAxes figure-level wrapper.",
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
        if set(pnames) <= {
            "args",
            "kwargs",
            "data",
            "columns",
            "x",
            "y",
            "u",
            "v",
            "matrix",
            "edges_or_adj",
            "tree",
            "dataset",
            "flows",
            "values",
            "labels",
        }:
            for mod in (extra_plots, plot_types, plot3d, sci_proj, chem, bio):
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
        if (
            s in ("Parameters", "Returns", "Notes", "Examples")
            and i + 1 < len(lines)
            and set(lines[i + 1].strip()) <= {"-"}
        ):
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


def extract_params(
    obj: Any, drop_first: bool, doc_params: dict[str, str]
) -> tuple[list[dict[str, str]], str]:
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
            prefix = (
                "**"
                if p.kind == inspect.Parameter.VAR_KEYWORD
                else ("*" if p.kind == inspect.Parameter.VAR_POSITIONAL else "")
            )
            pdesc = doc_params.get(pname) or COMMON_PARAM_DOCS.get(pname) or ""
            params_out.append(
                {
                    "name": f"{prefix}{pname}",
                    "type": clean_annotation(p.annotation),
                    "default": clean_default(p.default),
                    "desc": pdesc,
                }
            )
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


def default_example(
    symbol: str,
    name: str,
    params: list[dict[str, str]],
    lang: str,
    kind: str = "method",
) -> str:
    if symbol in CURATED_EXAMPLES:
        return CURATED_EXAMPLES[symbol]["example"]
    if lang == "python":
        if kind == "property":
            if symbol.startswith("ax."):
                return f"import plotato as plt\n\nfig, ax = plt.subplots(refwidth=3.4)\nax.plot([0, 1, 2], [0.4, 1.2, 0.9])\nvalue = ax.{name}"
            if symbol.startswith("fig."):
                return f"import plotato as plt\n\nfig, ax = plt.subplots()\nax.plot([0, 1, 2], [0.4, 1.2, 0.9])\nvalue = fig.{name}"
            return f"import plotato as plt\n\nvalue = plt.{name}"
        if symbol.startswith("ax."):
            req = [
                p["name"]
                for p in params
                if not p["default"] and not p["name"].startswith("*")
            ]
            call_args = ", ".join(req[:3])
            return f'import plotato as plt\n\nfig, ax = plt.subplots(refwidth=3.4)\nax.{name}({call_args})\nfig.save("{name}.svg")'
        if symbol.startswith("fig."):
            req = [
                p["name"]
                for p in params
                if not p["default"] and not p["name"].startswith("*")
            ]
            call_args = ", ".join(req[:2])
            return f"import plotato as plt\n\nfig, ax = plt.subplots()\nax.plot([0, 1, 2], [0.4, 1.2, 0.9])\nfig.{name}({call_args})"
        req = [
            p["name"]
            for p in params
            if not p["default"] and not p["name"].startswith("*")
        ]
        call_args = ", ".join(req[:2])
        return f"import plotato as plt\n\nresult = plt.{name}({call_args})"
    if lang == "rust":
        if symbol.startswith("AxesHandle::"):
            return f'use plotato::subplots;\n\nlet mut fig = subplots(1, 1);\nfig.axes(0).{name}(/* ... */);\nfig.save("output.svg")?;'
        if symbol.startswith("AxesGroup::"):
            return f'use plotato::subplots;\n\nlet mut fig = subplots(1, 2);\nfig.all_axes().{name}(/* ... */);\nfig.save("output.svg")?;'
        if symbol.startswith("Figure::"):
            return f"use plotato::subplots;\n\nlet mut fig = subplots(1, 1);\nfig.{name}(/* ... */);"
        return 'use plotato::subplots;\n\nlet mut fig = subplots(1, 2);\nfig.save("output.svg")?;'
    if lang == "julia":
        return f'using Plotato\n\nfig, ax = subplots(1, 1)\n{name}(ax, ...)\nsavefig(fig, "output.svg")'
    return f'#include "plotato.h"\n\n/* Call {name}(...) against libplotato_ffi */\n'


def classify_python_top(name: str, obj: Any) -> str:
    low = name.lower()
    if name in (
        "subplots",
        "figure",
        "facet",
        "FacetGrid",
        "Figure",
        "Axes",
        "SubplotGrid",
        "Mappable",
        "Proj",
        "show",
        "close",
    ):
        return "Figure & layout"
    if (
        "backend" in low
        or "quarto" in low
        or name
        in (
            "render_figure",
            "available_backends",
            "set_notebook_format",
            "get_notebook_format",
            "set_show_mode",
            "get_show_mode",
            "load_ipython_extension",
        )
    ):
        return "Backends & runtime"
    if "rc" in low or name in (
        "rc",
        "rc_ultraplot",
        "rc_matplotlib",
        "load_plotatorc",
        "load_ultraplotrc",
        "load_user_rc",
        "available_themes",
    ):
        return "Config & rc"
    if (
        "cmap" in low
        or "color" in low
        or "cycle" in low
        or "hue" in low
        or "luminance" in low
        or "saturation" in low
        or "alpha" in low
        or name
        in (
            "to_hex",
            "to_rgb",
            "to_rgba",
            "to_xyz",
            "to_xyza",
            "get_colors",
            "register_fonts",
            "show_fonts",
        )
    ):
        return "Colors & colormaps"
    if (
        "scale" in low
        or "norm" in low
        or name
        in (
            "Normalize",
            "BoundaryNorm",
            "CenteredNorm",
            "DiscreteNorm",
            "DivergingNorm",
            "LogNorm",
            "NoNorm",
            "PowerNorm",
            "SegmentedNorm",
            "SymLogNorm",
            "TwoSlopeNorm",
        )
    ):
        return "Scales & norms"
    if "locator" in low or "formatter" in low:
        return "Ticks & formatters"
    if "legend" in low or name in ("LegendEntry", "curvedtext"):
        return "Legends & annotations"
    if "anim" in low or name == "save_gif":
        return "Animation"
    if name in (
        "arange",
        "edges",
        "edges2d",
        "units",
        "version",
        "available_geo_projections",
        "available_basemaps",
        "builtin_countries",
        "haversine_km",
        "from_matplotlib",
    ):
        return "Utilities & interop"
    return "Top-level plotting"


def classify_axes_method(name: str) -> str:
    if name in {
        "plot",
        "plotx",
        "scatter",
        "scatterx",
        "bar",
        "barh",
        "step",
        "stepx",
        "area",
        "areax",
        "fill",
        "fill_between",
        "fill_betweenx",
        "errorbar",
        "parametric",
        "lollipop",
        "lollipoph",
        "stem",
        "stemx",
        "pie",
        "pie_label",
        "stairs",
        "broken_barh",
        "eventplot",
        "axhline",
        "axvline",
        "axhspan",
        "axvspan",
        "axline",
        "hlines",
        "vlines",
        "bar_label",
        "table",
        "acorr",
        "xcorr",
        "psd",
        "csd",
        "cohere",
        "specgram",
        "magnitude_spectrum",
        "phase_spectrum",
        "angle_spectrum",
    }:
        return "1D & relational"
    if name in {
        "hist",
        "histh",
        "hist2d",
        "boxplot",
        "box",
        "boxh",
        "violinplot",
        "violin",
        "violinh",
        "raincloud",
        "ridgeline",
        "ridgelineh",
        "beeswarm",
        "swarmplot",
        "stripplot",
        "kde",
        "kdeplot",
        "ecdf",
        "rugplot",
        "volcano",
        "forest",
        "qqplot",
        "bland_altman",
        "parallel_coords",
    }:
        return "Distributions & stats"
    if name in {
        "contour",
        "contourf",
        "pcolormesh",
        "pcolor",
        "pcolorfast",
        "heatmap",
        "imshow",
        "matshow",
        "spy",
        "hexbin",
        "tricontour",
        "tricontourf",
        "tripcolor",
        "triplot",
        "clabel",
        "plot_corr",
        "scatter_corr",
    }:
        return "2D & scalar fields"
    if name in {
        "quiver",
        "quiverkey",
        "curved_quiver",
        "streamplot",
        "barbs",
        "graph",
        "chord",
        "chord_diagram",
        "sankey",
        "treemap",
        "phylogeny",
        "radar",
    }:
        return "Vectors, networks & trees"
    if name in {"fixed_points", "equilibria", "bifurcation", "trajectory"}:
        return "Dynamical systems"
    if name in {
        "stereonet",
        "stereonet_planes",
        "stereonet_poles",
        "stereonet_small_circle",
        "ipf_triangle",
        "smith",
        "smith_impedance",
        "skewt",
        "skewt_sounding",
        "poincare",
        "poincare_geodesics",
        "poincare_nodes",
        "quaternary",
        "quaternary_scatter",
        "quaternary_line",
    }:
        return "Scientific projections"
    if name in {
        "energy_diagram",
        "nmr_spectrum",
        "ir_spectrum",
        "ms_mirror",
        "spectrum",
        "cyclic_voltammetry",
        "nyquist",
        "arrhenius",
        "tie_line",
        "molecule2d",
    }:
        return "Chemistry & spectroscopy"
    if name in {
        "stat_annotate",
        "kaplan_meier",
        "dose_response",
        "manhattan",
        "miami",
        "dotplot",
        "gene_track",
        "seqlogo",
        "phylo_tree",
        "oncoprint",
        "waterfall",
        "swimmer",
        "ramachandran",
        "circos",
        "circos_bed",
        "bed",
        "cytometry_gate",
    }:
        return "Biosciences & clinical"
    if name in {
        "plot3d",
        "scatter3d",
        "plot_surface",
        "plot_wireframe",
        "bar3d",
        "quiver3d",
        "contour3d",
        "voxels",
        "view_init",
    }:
        return "3D plotting"
    if name in {
        "add_beam",
        "add_scalebar",
        "get_coords_overlay",
        "pixel_to_world",
        "world_to_pixel",
        "set_global",
        "coastlines",
        "gridlines",
        "basemap",
        "choropleth",
        "geo_raster",
        "geo_vector",
        "great_circle",
        "tissot",
        "north_arrow",
        "geo_scalebar",
        "hawkeye",
    } or name.startswith("wcs"):
        return "Geo & astronomy (WCS)"
    if name in {
        "colorbar",
        "legend",
        "panel",
        "panel_axes",
        "inset",
        "inset_axes",
        "twinx",
        "twiny",
        "altx",
        "alty",
        "dualx",
        "dualy",
        "secondary_xaxis",
        "secondary_yaxis",
        "indicate_inset_zoom",
    }:
        return "Guides, panels & twins"
    if name in {
        "text",
        "annotate",
        "adjust_text",
        "arrow",
        "curvedtext",
        "add_patch",
        "add_artist",
        "add_collection",
        "add_line",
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
        curated_param_docs = curated.get("param_docs")
        if isinstance(curated_param_docs, dict):
            doc_params = {**doc_params, **curated_param_docs}
        params, ret_ann = extract_params(
            resolved, drop_first=drop_first, doc_params=doc_params
        )
        returns = curated.get("returns") or ret_doc or ret_ann
        if kind == "property":
            sig_short = symbol
            sig_full = f"{symbol} -> {returns}" if returns else symbol
        else:
            sig_short = (
                format_sig(symbol, params, max_len=92) if callable(resolved) else symbol
            )
            sig_full = (
                format_sig(symbol, params, max_len=800)
                if callable(resolved)
                else symbol
            )
    else:
        summary = raw_desc
        full_desc = raw_desc
        curated_params = curated.get("params")
        params = (
            [dict(p) for p in curated_params]
            if isinstance(curated_params, list)
            else []
        )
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
        "example": default_example(symbol, name, params, lang, kind=kind),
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
        kind = (
            "module"
            if inspect.ismodule(obj)
            else (
                "class"
                if inspect.isclass(obj)
                else ("function" if callable(obj) else "object")
            )
        )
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

    for mod_name, mod_obj, group_label in SCI_SUBMODULES:
        for name in sorted(getattr(mod_obj, "__all__", [])):
            if name.startswith("_"):
                continue
            obj = getattr(mod_obj, name, None)
            if obj is None:
                continue
            kind = (
                "class"
                if inspect.isclass(obj)
                else ("function" if callable(obj) else "constant")
            )
            top_entries.append(
                build_entry(
                    slug=make_slug(f"plt-{mod_name}", name),
                    symbol=f"plotato.{mod_name}.{name}",
                    name=name,
                    lang="python",
                    section="Python top-level",
                    group=group_label,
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
                    group="Export & viewer"
                    if name.startswith(("to_", "save", "show", "render"))
                    else "Figure method",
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
    src_dir = REPO_ROOT / "crates" / "plotato" / "src"
    preferred_order = [
        "lib.rs",
        "figure.rs",
        "axes.rs",
        "group.rs",
        "index.rs",
        "error.rs",
    ]
    files: list[Path] = []
    for fname in preferred_order:
        p = src_dir / fname
        if p.exists():
            files.append(p)
    for p in sorted(src_dir.glob("*.rs")):
        if p not in files:
            files.append(p)

    entries: list[dict[str, Any]] = []
    for path in files:
        src = path.read_text(encoding="utf-8")
        if "#[cfg(test)]" in src:
            src = src.split("#[cfg(test)]", 1)[0]
        current_owner = "plotato"
        lines = src.splitlines()
        for i, line in enumerate(lines):
            # Ignore trait impls (`impl Trait for Type`); only inherent impl blocks hold `pub fn`.
            if re.match(r"^\s*impl(?:<[^>]+>)?\s+.*\s+for\s+", line):
                continue
            m_impl = re.match(r"^\s*impl(?:<[^>]+>)?\s+(\w+)", line)
            if m_impl:
                current_owner = m_impl.group(1)
            m_fn = re.match(r"^\s*pub fn (\w+)\b", line)
            if m_fn:
                fn_name = m_fn.group(1)
                sig_parts = [line.strip()]
                j = i + 1
                while "{" not in sig_parts[-1] and j < min(i + 25, len(lines)):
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
    src = read_julia_source(REPO_ROOT / "julia/src/Plotato.jl")
    m_exp = re.search(r"export\s+([\s\S]*?)\n\n", src)
    exported: list[str] = []
    if m_exp:
        exported = [
            tok.strip()
            for tok in m_exp.group(1).replace("\n", ",").split(",")
            if tok.strip()
        ]

    entries: list[dict[str, Any]] = []
    for sym in exported:
        m_fn = re.search(rf"function\s+{re.escape(sym)}\s*\(([^)]*)\)", src)
        if m_fn:
            clean_args = re.sub(r"\s+", " ", m_fn.group(1)).strip()
            sig = f"{sym}({clean_args})"
        else:
            sig = sym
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
        group = (
            "Export"
            if sym
            in (
                "to_svg",
                "to_png",
                "to_png_cpu",
                "to_pdf",
                "to_html",
                "to_embed_html",
                "savefig",
            )
            else (
                "Plotting"
                if sym.endswith("!") and sym not in ("free!", "set_library!")
                else "Figure & runtime"
            )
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
    pattern = re.compile(
        r"(/\*\*(?:(?!\*/).)*\*/)?\s*([A-Za-z_][A-Za-z0-9_*\s]+?)\s*(plotato_[a-z0-9_]+)\s*\(([^;]*)\);",
        re.DOTALL,
    )
    for m in pattern.finditer(src):
        raw_doc, ret, name, args = (
            m.group(1) or "",
            m.group(2).strip(),
            m.group(3),
            m.group(4),
        )
        sig = re.sub(r"\s+", " ", f"{ret} {name}({args.strip()})")
        desc = ""
        if raw_doc:
            for line in raw_doc.splitlines():
                s = line.strip().lstrip("/*").rstrip("*/").strip()
                if s:
                    desc = s
                    break
        group = (
            "Rendering"
            if "render" in name
            else (
                "Memory & errors"
                if ("free" in name or "error" in name)
                else "Figure & series"
            )
        )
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


def extract_projections() -> list[dict[str, Any]]:
    """Curated projection & WCS entries so every map/astro node has its own detail page."""
    specs = [
        {
            "slug": "proj-robin",
            "symbol": 'proj="robin"',
            "name": "proj_robin",
            "signature": 'plt.subplots(proj="robin", proj_kw={"lon_0": 0.0})',
            "desc": "Pure-Rust Robinson pseudocylindrical world map projection with bundled Natural Earth coastlines.",
            "full_desc": "Creates a global Robinson map projection inside plotato-geo without Cartopy, GEOS, or PROJ. Supports filled contours, coastlines, country borders, land/ocean fills, and labeled lat/lon graticules.",
            "icon": "/generated/plot_types/proj_robin.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"robin"',
                    "desc": "Selects the Robinson world projection.",
                },
                {
                    "name": "lon_0",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Central meridian longitude in degrees (via proj_kw).",
                },
                {
                    "name": "coast",
                    "type": "bool",
                    "default": "False",
                    "desc": "Draw Natural Earth coastlines (via ax.format).",
                },
                {
                    "name": "borders",
                    "type": "bool",
                    "default": "False",
                    "desc": "Draw country borders (via ax.format).",
                },
                {
                    "name": "lonlines / latlines",
                    "type": "float",
                    "default": "60 / 30",
                    "desc": "Graticule meridian and parallel spacing in degrees.",
                },
            ],
            "returns": "(fig, ax) with a GeoAxes backed by plotato-geo.",
            "example": """import numpy as np
import plotato as plt

lon = np.linspace(-180, 180, 120)
lat = np.linspace(-90, 90, 60)
LON, LAT = np.meshgrid(lon, lat)
Z = np.cos(np.deg2rad(LAT) * 2) * np.sin(np.deg2rad(LON) * 2)

fig, ax = plt.subplots(proj="robin", refwidth=4.6)
m = ax.contourf(lon, lat, Z, levels=11, cmap="IceFire")
ax.colorbar(m, loc="b", label="anomaly")
ax.format(coast=True, borders=True, lonlines=60, latlines=30, labels=True)
fig.save("robinson.png")""",
        },
        {
            "slug": "proj-ortho",
            "symbol": 'proj="ortho"',
            "name": "proj_ortho",
            "signature": 'plt.subplots(proj="ortho", proj_kw={"lon_0": 10.0, "lat_0": 45.0})',
            "desc": "Pure-Rust orthographic hemisphere globe projection with automatic horizon clipping.",
            "full_desc": "Renders Earth as viewed from space with native horizon clipping of continents, coastlines, and data polygons inside plotato-geo.",
            "icon": "/generated/plot_types/proj_ortho.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"ortho"',
                    "desc": "Selects the orthographic globe projection.",
                },
                {
                    "name": "lon_0",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center longitude facing the viewer in degrees.",
                },
                {
                    "name": "lat_0",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center latitude facing the viewer in degrees.",
                },
                {
                    "name": "land / ocean",
                    "type": "bool",
                    "default": "False",
                    "desc": "Fill Natural Earth land and ocean polygons via ax.format().",
                },
            ],
            "returns": "(fig, ax) with an orthographic GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="ortho", proj_kw={"lon_0": 10, "lat_0": 45}, refwidth=3.6)
ax.format(coast=True, land=True, ocean=True, grid=True, title="Europe & Africa")
fig.save("globe.svg")""",
        },
        {
            "slug": "proj-polar",
            "symbol": 'proj="polar"',
            "name": "polar",
            "signature": 'plt.subplots(proj="polar")',
            "desc": "Polar (theta, r) coordinate axes with configurable angular zero location and direction.",
            "full_desc": "Plots curves, scatter points, bars, and filled sectors in polar coordinates (radians, radius) with native circular gridlines and degree labels.",
            "icon": "/generated/plot_types/polar.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"polar"',
                    "desc": "Creates a polar axes.",
                },
                {
                    "name": "theta0",
                    "type": "str",
                    "default": '"E"',
                    "desc": "Direction of 0 degrees ('E', 'N', 'W', 'S') via ax.format().",
                },
                {
                    "name": "thetadir",
                    "type": "int",
                    "default": "1",
                    "desc": "1 for counter-clockwise, -1 for clockwise angles.",
                },
                {
                    "name": "rlim",
                    "type": "tuple",
                    "default": "auto",
                    "desc": "Radial axis limits (rmin, rmax).",
                },
            ],
            "returns": "(fig, ax) with a PolarAxes.",
            "example": """import numpy as np
import plotato as plt

theta = np.linspace(0, 2 * np.pi, 240)
r = 1.0 + 0.45 * np.cos(3 * theta)

fig, ax = plt.subplots(proj="polar", refwidth=3.4)
ax.plot(theta, r, color="#e87d4b", lw=2.0)
ax.format(title="Polar curve")
fig.save("polar.svg")""",
        },
        {
            "slug": "proj-taylor",
            "symbol": 'proj="taylor"',
            "name": "taylor",
            "signature": 'plt.subplots(proj="taylor")',
            "desc": "Taylor diagram axes comparing model standard deviation, correlation, and centered RMS error.",
            "full_desc": "Built-in scientific Taylor diagram displaying standard deviation radially, Pearson correlation azimuthally, and centered RMS contours around a reference observation.",
            "icon": "/generated/plot_types/taylor.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"taylor"',
                    "desc": "Creates a Taylor diagram quadrant or hemisphere.",
                },
                {
                    "name": "ref_std",
                    "type": "float",
                    "default": "1.0",
                    "desc": "Reference observation standard deviation.",
                },
                {
                    "name": "rlim",
                    "type": "tuple",
                    "default": "auto",
                    "desc": "Maximum standard deviation radius.",
                },
            ],
            "returns": "(fig, ax) with a TaylorAxes.",
            "example": """import numpy as np
import plotato as plt

fig, ax = plt.subplots(proj="taylor", refwidth=3.6)
stds = [0.95, 1.15, 0.82]
corrs = [0.94, 0.86, 0.78]
ax.scatter(np.arccos(corrs), stds, s=48, color=["#ebb04d", "#28b7b4", "#d95840"])
ax.format(title="Model skill (Taylor)")
fig.save("taylor.svg")""",
        },
        {
            "slug": "proj-wcs",
            "symbol": "projection=wcs",
            "name": "wcs",
            "signature": "plt.subplots(projection=wcs, slices=None)",
            "desc": "Native Rust astronomy FITS WCS + SIP projection accepting astropy.wcs.WCS objects directly.",
            "full_desc": "Evaluates FITS WCS projections and SIP polynomial distortions natively in Rust to < 1e-6 deg agreement with Astropy wcslib. Draws curved sexagesimal RA/Dec graticules, Galactic/FK5/ICRS/Ecliptic overlays, synthesized radio beams (ax.add_beam), and angular scalebars (ax.add_scalebar).",
            "icon": "/generated/plot_types/wcs.svg",
            "params": [
                {
                    "name": "projection",
                    "type": "astropy.wcs.WCS",
                    "default": "",
                    "desc": "An Astropy WCS object (2D, or 3D/4D spectral cube with slices=).",
                },
                {
                    "name": "slices",
                    "type": "tuple",
                    "default": "None",
                    "desc": "Slice selector for 3D/4D FITS cubes, e.g. ('x', 'y', 10).",
                },
                {
                    "name": "ax.add_beam",
                    "type": "method",
                    "default": "",
                    "desc": "Draw a synthesized radio beam ellipse (accepts astropy.units.Quantity).",
                },
                {
                    "name": "ax.add_scalebar",
                    "type": "method",
                    "default": "",
                    "desc": "Draw an angular scalebar (accepts astropy.units.Quantity).",
                },
                {
                    "name": "ax.get_coords_overlay",
                    "type": "method",
                    "default": "",
                    "desc": "Overlay 'galactic', 'fk5', 'icrs', or 'ecliptic' coordinates.",
                },
            ],
            "returns": "(fig, ax) with a native Rust WCSAxes.",
            "example": """import numpy as np
from astropy.wcs import WCS
import astropy.units as u
import plotato as plt

wcs = WCS(naxis=2)
wcs.wcs.crpix = [64.0, 64.0]
wcs.wcs.cdelt = [-0.01, 0.01]
wcs.wcs.crval = [202.47, 47.20]
wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

yy, xx = np.mgrid[:128, :128]
sky = np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / (2 * 16.0 ** 2))

fig, ax = plt.subplots(projection=wcs, refwidth=3.6)
ax.imshow(sky, origin="lower", cmap="Magma")
ax.add_beam(major=12 * u.arcmin, minor=8 * u.arcmin, pa=32.0)
ax.add_scalebar(length=20 * u.arcmin, label="20'")
ax.format(title="Native Rust TAN WCS")
fig.save("wcs_sky.pdf")""",
        },
        {
            "slug": "proj-ternary",
            "symbol": "proj='ternary'",
            "name": "ternary",
            "signature": 'plt.subplots(proj="ternary", proj_kw={"scale": 1.0, "nticks": 5})',
            "full_signature": 'plt.subplots(proj="ternary", proj_kw={"scale": 1.0, "nticks": 5, "grid": True, "show_ticks": True, "tlabel": None, "llabel": None, "rlabel": None, "edgecolor": None, "gridcolor": None})',
            "desc": "Equilateral ternary simplex axes for barycentric (t, l, r) compositions with 3-way gridlines and ticks.",
            "full_desc": "Creates an equilateral ternary diagram axes for three-component barycentric coordinates (t, l, r). Plotato normalizes each triplet automatically and supports plot, scatter, fill, text, tricontour, and tricontourf directly in (t, l, r) coordinates. Set vertex labels with proj_kw or ax.set_tlabel(), ax.set_llabel(), and ax.set_rlabel().",
            "icon": "/generated/plot_types/ternary.svg",
            "params": [
                {
                    "name": "scale",
                    "type": "float",
                    "default": "1.0",
                    "desc": "Simplex sum for tick labels and coordinate scaling (e.g. 1.0 or 100.0).",
                },
                {
                    "name": "nticks",
                    "type": "int",
                    "default": "5",
                    "desc": "Number of divisions along each triangle edge (minimum 2).",
                },
                {
                    "name": "grid",
                    "type": "bool",
                    "default": "True",
                    "desc": "Draw dashed 3-way constant-component gridlines across the triangle.",
                },
                {
                    "name": "show_ticks",
                    "type": "bool",
                    "default": "True",
                    "desc": "Draw tick marks and numeric tick labels along all three edges.",
                },
                {
                    "name": "tlabel",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Label for the top vertex (t = scale). Also settable via ax.set_tlabel().",
                },
                {
                    "name": "llabel",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Label for the bottom-left vertex (l = scale). Also settable via ax.set_llabel().",
                },
                {
                    "name": "rlabel",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Label for the bottom-right vertex (r = scale). Also settable via ax.set_rlabel().",
                },
                {
                    "name": "edgecolor",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Color of the outer equilateral triangle border and edge tick marks.",
                },
                {
                    "name": "gridcolor",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Color of the internal 3-way dashed gridlines.",
                },
            ],
            "returns": "(fig, ax) with a ternary-configured Axes.",
            "example": """import numpy as np
import plotato as plt

n = 20
pts = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
t, l, r = map(np.array, zip(*pts))
z = np.exp(-((t - 0.5) ** 2 + (l - 0.25) ** 2 + (r - 0.25) ** 2) / 0.08)

fig, ax = plt.subplots(
    proj="ternary",
    proj_kw={"scale": 100.0, "nticks": 5, "tlabel": "A", "llabel": "B", "rlabel": "C"},
    refwidth=3.4,
)
m = ax.tricontourf(t * 100, l * 100, r * 100, z, levels=9, cmap="Magma")
ax.scatter([50, 25, 30], [25, 55, 20], [25, 20, 50], s=36, color="#fff6e0", edgecolor="#1c1412")
ax.colorbar(m, loc="r", label="density")
ax.format(title="Ternary composition")
fig.save("ternary.svg")""",
        },
        {
            "slug": "proj-healpix",
            "symbol": 'proj="healpix"',
            "name": "healpix",
            "signature": 'plt.subplots(proj="healpix", proj_kw={"center_lon": 0.0})',
            "desc": "Pure-Rust HEALPix equal-area sphere projection (H=4, K=3) for all-sky maps and Earth grids.",
            "full_desc": "Projects longitude and latitude onto the equal-area HEALPix (H=4, K=3) layout with an equatorial cylindrical belt and four triangular polar facets per hemisphere.",
            "icon": "/generated/plot_types/healpix.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"healpix"',
                    "desc": "Selects the HEALPix equal-area projection (alias: 'hpx').",
                },
                {
                    "name": "center_lon",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Central meridian longitude in degrees (via proj_kw).",
                },
            ],
            "returns": "(fig, ax) with a HEALPix GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="healpix", refwidth=4.6)
ax.basemap("minimal")
ax.format(title="HEALPix equal-area sphere")
fig.save("healpix.svg")""",
        },
        {
            "slug": "proj-spilhaus",
            "symbol": 'proj="spilhaus"',
            "name": "spilhaus",
            "signature": 'plt.subplots(proj="spilhaus")',
            "desc": "Spilhaus conformal square world-ocean projection showing all major oceans as one connected basin.",
            "full_desc": "Centers the world map on Antarctica (66.95 deg E, 49.56 deg S) inside a conformal Adams square so the Pacific, Atlantic, Indian, and Southern oceans appear unbroken.",
            "icon": "/generated/plot_types/spilhaus.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"spilhaus"',
                    "desc": "Selects the Spilhaus ocean-centered square projection.",
                },
            ],
            "returns": "(fig, ax) with a Spilhaus GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="spilhaus", refwidth=4.2)
ax.basemap("ocean")
ax.format(title="Spilhaus world ocean")
fig.save("spilhaus.svg")""",
        },
        {
            "slug": "proj-oblique_mercator",
            "symbol": 'proj="oblique_mercator"',
            "name": "oblique_mercator",
            "signature": 'plt.subplots(proj="oblique_mercator", proj_kw={"center_lon": -74.0, "center_lat": 40.7, "azimuth_deg": 45.0})',
            "desc": "Hotine Oblique Mercator conformal projection aligned to any tilted great-circle corridor.",
            "full_desc": "Projects regions stretched along an oblique great circle with minimal conformal distortion along the specified azimuth.",
            "icon": "/generated/plot_types/proj_robin.svg",
            "params": [
                {
                    "name": "center_lon",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center longitude in degrees.",
                },
                {
                    "name": "center_lat",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center latitude in degrees.",
                },
                {
                    "name": "azimuth_deg",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Azimuth east of north along the central great circle.",
                },
            ],
            "returns": "(fig, ax) with an Oblique Mercator GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(
    proj="oblique_mercator",
    proj_kw={"center_lon": -74.0, "center_lat": 40.7, "azimuth_deg": 45.0},
    refwidth=4.0,
)
ax.basemap("physical")
ax.format(title="Hotine Oblique Mercator")
fig.save("omerc.svg")""",
        },
        {
            "slug": "proj-natural_earth",
            "symbol": 'proj="natural_earth"',
            "name": "natural_earth",
            "signature": 'plt.subplots(proj="natural_earth", proj_kw={"center_lon": 0.0})',
            "desc": "Natural Earth I and II polynomial pseudocylindrical world projections with rounded poles.",
            "full_desc": "Balances area and shape distortion for thematic world maps. Aliases: 'ne1', 'natural_earth2', 'ne2'.",
            "icon": "/generated/plot_types/proj_robin.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"natural_earth"',
                    "desc": "Selects Natural Earth I ('ne1') or Natural Earth II ('natural_earth2', 'ne2').",
                },
                {
                    "name": "center_lon",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Central meridian longitude in degrees.",
                },
            ],
            "returns": "(fig, ax) with a Natural Earth GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="natural_earth", refwidth=4.6)
ax.basemap("voyager")
ax.format(title="Natural Earth I")
fig.save("natural_earth.svg")""",
        },
    ]
    return [
        {
            "slug": s["slug"],
            "symbol": s["symbol"],
            "name": s["name"],
            "lang": "python",
            "section": "Projections & WCS",
            "group": "Geo & astronomy (WCS)",
            "kind": "projection",
            "signature": s["signature"],
            "full_signature": s.get("full_signature", s["signature"]),
            "desc": s["desc"],
            "full_desc": s["full_desc"],
            "params": s["params"],
            "returns": s["returns"],
            "example": s["example"],
            "icon": s["icon"],
        }
        for s in specs
    ]


def load_existing_entries(path: Path) -> dict[str, dict[str, Any]]:
    """Load existing curated entries from api_reference.json keyed by slug."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    by_slug: dict[str, dict[str, Any]] = {}
    py = raw.get("python", {})
    groups = [
        py.get("top_level", []),
        py.get("figure", []),
        py.get("axes", []),
        raw.get("projections", []),
        raw.get("rust", []),
        raw.get("julia", []),
        raw.get("c_abi", []),
    ]
    for entries in groups:
        if isinstance(entries, list):
            for entry in entries:
                slug = entry.get("slug")
                if isinstance(slug, str) and slug:
                    by_slug[slug] = entry
    return by_slug


def preserve_curated_fields(
    entries: list[dict[str, Any]],
    existing: dict[str, dict[str, Any]],
) -> None:
    """Safeguard curated params, example, icon, returns, and docs across re-runs."""
    for entry in entries:
        prev = existing.get(entry["slug"])
        if not prev:
            continue

        prev_params = prev.get("params") or []
        cur_params = entry.get("params") or []
        if not cur_params and prev_params:
            entry["params"] = prev_params
        elif cur_params and prev_params:
            prev_by_name = {
                p["name"]: p
                for p in prev_params
                if isinstance(p, dict) and p.get("name")
            }
            for param in cur_params:
                prev_p = prev_by_name.get(param["name"])
                if not prev_p:
                    continue
                if prev_p.get("type") and not param.get("type"):
                    param["type"] = prev_p["type"]
                prev_desc = prev_p.get("desc", "")
                raw_name = param["name"].lstrip("*")
                cur_desc = param.get("desc", "")
                if prev_desc and (
                    not cur_desc or cur_desc == COMMON_PARAM_DOCS.get(raw_name, "")
                ):
                    param["desc"] = prev_desc

        prev_example = prev.get("example", "")
        if prev_example and entry["symbol"] not in CURATED_EXAMPLES:
            entry["example"] = prev_example

        prev_icon = prev.get("icon", "")
        if prev_icon and not entry.get("icon"):
            entry["icon"] = prev_icon

        prev_returns = prev.get("returns", "")
        if prev_returns and (
            not entry.get("returns")
            or len(prev_returns) > len(entry.get("returns", ""))
        ):
            entry["returns"] = prev_returns

        prev_desc = prev.get("desc", "")
        if prev_desc and not entry.get("desc"):
            entry["desc"] = prev_desc

        prev_full_desc = prev.get("full_desc", "")
        if prev_full_desc and len(prev_full_desc) > len(entry.get("full_desc", "")):
            entry["full_desc"] = prev_full_desc


def generate_payload(existing: dict[str, dict[str, Any]]) -> dict[str, Any]:
    py = extract_python_api()
    projs = extract_projections()
    rs = extract_rust_api()
    jl = extract_julia_api()
    c_abi = extract_c_abi()

    # Ensure slugs are strictly unique
    seen: set[str] = set()
    all_entries = py["axes"] + py["figure"] + py["top_level"] + projs + rs + jl + c_abi
    for e in all_entries:
        base = e["slug"]
        s = base
        idx = 2
        while s in seen:
            s = f"{base}-{idx}"
            idx += 1
        e["slug"] = s
        seen.add(s)

    preserve_curated_fields(all_entries, existing)

    return {
        "counts": {
            "python_top": len(py["top_level"]),
            "python_figure": len(py["figure"]),
            "python_axes": len(py["axes"]),
            "projections": len(projs),
            "python_total": len(py["top_level"])
            + len(py["figure"])
            + len(py["axes"])
            + len(projs),
            "rust": len(rs),
            "julia": len(jl),
            "c_abi": len(c_abi),
            "all": len(all_entries),
        },
        "python": py,
        "projections": projs,
        "rust": rs,
        "julia": jl,
        "c_abi": c_abi,
    }


def check_api_docs() -> int:
    """Verify api_reference.json covers every public Python API, has valid explorer slugs, and has no drift."""
    errors: list[str] = []
    if not OUT_JSON.exists():
        print(
            f"ERROR: {OUT_JSON} does not exist. Run generate_api_index.py first.",
            file=sys.stderr,
        )
        return 1

    on_disk = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    existing = load_existing_entries(OUT_JSON)
    expected = generate_payload(existing)

    # 1. Verify every public Python API symbol is documented on disk
    disk_py = on_disk.get("python", {})
    disk_ax_names = {e["name"] for e in disk_py.get("axes", [])}
    disk_fig_names = {e["name"] for e in disk_py.get("figure", [])}
    disk_top_symbols = {e["symbol"] for e in disk_py.get("top_level", [])}

    missing_ax = sorted(
        name
        for name, member in inspect.getmembers(Axes)
        if not name.startswith("_")
        and (isinstance(member, property) or callable(member))
        and name not in disk_ax_names
    )
    missing_fig = sorted(
        name
        for name, member in inspect.getmembers(Figure)
        if not name.startswith("_")
        and (isinstance(member, property) or callable(member))
        and name not in disk_fig_names
    )
    missing_top = sorted(
        f"plt.{name}"
        for name in getattr(plt, "__all__", [])
        if not name.startswith("_")
        and getattr(plt, name, None) is not None
        and f"plt.{name}" not in disk_top_symbols
    )
    missing_sub: list[str] = []
    for mod_name, mod_obj, _ in SCI_SUBMODULES:
        for name in sorted(getattr(mod_obj, "__all__", [])):
            if name.startswith("_") or getattr(mod_obj, name, None) is None:
                continue
            sym = f"plotato.{mod_name}.{name}"
            if sym not in disk_top_symbols:
                missing_sub.append(sym)

    if missing_ax:
        errors.append(
            f"Undocumented Axes members ({len(missing_ax)}): {', '.join(missing_ax[:20])}"
        )
    if missing_fig:
        errors.append(
            f"Undocumented Figure members ({len(missing_fig)}): {', '.join(missing_fig[:20])}"
        )
    if missing_top:
        errors.append(
            f"Undocumented plotato.__all__ symbols ({len(missing_top)}): {', '.join(missing_top[:20])}"
        )
    if missing_sub:
        errors.append(
            f"Undocumented scientific submodule symbols ({len(missing_sub)}): {', '.join(missing_sub[:20])}"
        )

    # 2. Verify every slug referenced in ApiNetworkExplorer.astro exists in api_reference.json
    disk_slugs = set(existing.keys())
    if EXPLORER_ASTRO.exists():
        explorer_src = EXPLORER_ASTRO.read_text(encoding="utf-8")
        explorer_slugs = sorted(set(re.findall(r'slug:\s*"([^"]+)"', explorer_src)))
        broken_slugs = [s for s in explorer_slugs if s not in disk_slugs]
        if broken_slugs:
            errors.append(
                f"Broken ApiNetworkExplorer.astro slugs ({len(broken_slugs)}): {', '.join(broken_slugs)}"
            )

    # 3. Verify api_reference.json is up to date (no stale drift)
    if on_disk != expected:
        expected_slugs = {
            e["slug"]
            for grp in (
                expected["python"]["axes"],
                expected["python"]["figure"],
                expected["python"]["top_level"],
                expected["projections"],
                expected["rust"],
                expected["julia"],
                expected["c_abi"],
            )
            for e in grp
        }
        added = sorted(expected_slugs - disk_slugs)
        removed = sorted(disk_slugs - expected_slugs)
        errors.append(
            f"api_reference.json is out of date with generate_api_index.py "
            f"(disk={on_disk.get('counts', {}).get('all')}, expected={expected['counts']['all']}, "
            f"+{len(added)} new, -{len(removed)} removed). Re-run website/scripts/generate_api_index.py."
        )

    if errors:
        print("API docs check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"API docs check PASSED: {on_disk['counts']['all']} total symbols "
        f"(Python {on_disk['counts']['python_total']}, Rust {on_disk['counts']['rust']}, "
        f"Julia {on_disk['counts']['julia']}, C99 {on_disk['counts']['c_abi']}), "
        f"all public Python APIs & ApiNetworkExplorer slugs verified, 0 drift."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or verify Plotato API reference JSON."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify api_reference.json covers all public Python APIs, matches explorer slugs, and has no drift.",
    )
    args = parser.parse_args()
    if args.check:
        raise SystemExit(check_api_docs())

    existing = load_existing_entries(OUT_JSON)
    payload = generate_payload(existing)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Generated rich API reference:", payload["counts"])
    cq = next(e for e in payload["python"]["axes"] if e["name"] == "curved_quiver")
    print(
        f"Sample ax.curved_quiver -> slug={cq['slug']}, params={len(cq['params'])}, icon={cq['icon']}"
    )


if __name__ == "__main__":
    main()
