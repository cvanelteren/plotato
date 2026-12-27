"""Specialized UltraPlot 2.7, statistical, network, bio, and geo plot helpers for Plotato.

Every function accepts `(ax, ...)` as its first argument and renders exclusively
through Plotato's native `Axes` primitives and pure NumPy/math (zero Matplotlib dependency).
"""

from __future__ import annotations

from ._extra_bio_geo import (
    _GEO_PROJECTION_ALIASES as _GEO_PROJECTION_ALIASES,
)
from ._extra_bio_geo import (
    _anchor_to_bounds as _anchor_to_bounds,
)
from ._extra_bio_geo import (
    _emit_curved_text_item as _emit_curved_text_item,
)
from ._extra_bio_geo import (
    _extract_geo_rings as _extract_geo_rings,
)
from ._extra_bio_geo import (
    _find_axes_display_scale as _find_axes_display_scale,
)
from ._extra_bio_geo import (
    _normalize_sectors as _normalize_sectors,
)
from ._extra_bio_geo import (
    _parse_bed_record as _parse_bed_record,
)
from ._extra_bio_geo import (
    align_text as align_text,
)
from ._extra_bio_geo import (
    bed as bed,
)
from ._extra_bio_geo import (
    choropleth as choropleth,
)
from ._extra_bio_geo import (
    circos as circos,
)
from ._extra_bio_geo import (
    circos_bed as circos_bed,
)
from ._extra_bio_geo import (
    curvedtext as curvedtext,
)
from ._extra_bio_geo import (
    hawkeye as hawkeye,
)
from ._extra_flow import (
    _SANKEY_STYLES as _SANKEY_STYLES,
)
from ._extra_flow import (
    ClassicSankeyDiagram as ClassicSankeyDiagram,
)
from ._extra_flow import (
    SankeyDiagram as SankeyDiagram,
)
from ._extra_flow import (
    _CurvedQuiverMappable as _CurvedQuiverMappable,
)
from ._extra_flow import (
    _extract_bipartite_flows as _extract_bipartite_flows,
)
from ._extra_flow import (
    _make_curved_quiver_line_collection as _make_curved_quiver_line_collection,
)
from ._extra_flow import (
    _render_bipartite_ribbon as _render_bipartite_ribbon,
)
from ._extra_flow import (
    _render_classic_sankey as _render_classic_sankey,
)
from ._extra_flow import (
    _sankey_is_layered as _sankey_is_layered,
)
from ._extra_flow import (
    _SankeyLabelProxy as _SankeyLabelProxy,
)
from ._extra_flow import (
    _SankeyNodePatch as _SankeyNodePatch,
)
from ._extra_flow import (
    _SankeyPatchProxy as _SankeyPatchProxy,
)
from ._extra_flow import (
    _squarify as _squarify,
)
from ._extra_flow import (
    _tile_fits_label as _tile_fits_label,
)
from ._extra_flow import (
    curved_quiver as curved_quiver,
)
from ._extra_flow import (
    ribbon as ribbon,
)
from ._extra_flow import (
    sankey as sankey,
)
from ._extra_flow import (
    treemap as treemap,
)
from ._extra_helpers import (
    _annular_sector_poly as _annular_sector_poly,
)
from ._extra_helpers import (
    _arc_pts as _arc_pts,
)
from ._extra_helpers import (
    _find_axes_bounds_from_layout as _find_axes_bounds_from_layout,
)
from ._extra_helpers import (
    _find_axes_layout_entry as _find_axes_layout_entry,
)
from ._extra_helpers import (
    _gaussian_kde as _gaussian_kde,
)
from ._extra_helpers import (
    _is_color_sequence as _is_color_sequence,
)
from ._extra_helpers import (
    _normalize_groups as _normalize_groups,
)
from ._extra_helpers import (
    _normalize_positions as _normalize_positions,
)
from ._extra_helpers import (
    _normalize_twin_layout_entry as _normalize_twin_layout_entry,
)
from ._extra_helpers import (
    _pick_colors as _pick_colors,
)
from ._extra_helpers import (
    _quad_bezier_pts as _quad_bezier_pts,
)
from ._extra_helpers import (
    _step_vertices as _step_vertices,
)
from ._extra_network import (
    _compute_graph_layout as _compute_graph_layout,
)
from ._extra_network import (
    _GraphOffsetProxy as _GraphOffsetProxy,
)
from ._extra_network import (
    _parse_dict_tree as _parse_dict_tree,
)
from ._extra_network import (
    _parse_graph_input as _parse_graph_input,
)
from ._extra_network import (
    _parse_linkage_tree as _parse_linkage_tree,
)
from ._extra_network import (
    _parse_newick as _parse_newick,
)
from ._extra_network import (
    _rescale_graph_coords as _rescale_graph_coords,
)
from ._extra_network import (
    _TreeNode as _TreeNode,
)
from ._extra_network import (
    chord as chord,
)
from ._extra_network import (
    chord_diagram as chord_diagram,
)
from ._extra_network import (
    graph as graph,
)
from ._extra_network import (
    parallel_coords as parallel_coords,
)
from ._extra_network import (
    phylogeny as phylogeny,
)
from ._extra_network import (
    radar as radar,
)
from ._extra_network import (
    spider as spider,
)
from ._extra_primitives import (
    _NAMED_FONT_SIZES as _NAMED_FONT_SIZES,
)
from ._extra_primitives import (
    _build_window as _build_window,
)
from ._extra_primitives import (
    _circumcircle_contains as _circumcircle_contains,
)
from ._extra_primitives import (
    _coerce_fontsize_pt as _coerce_fontsize_pt,
)
from ._extra_primitives import (
    _contour_polylines as _contour_polylines,
)
from ._extra_primitives import (
    _corr_impl as _corr_impl,
)
from ._extra_primitives import (
    _delaunay_2d as _delaunay_2d,
)
from ._extra_primitives import (
    _find_axes_series_in_json as _find_axes_series_in_json,
)
from ._extra_primitives import (
    _format_bar_value as _format_bar_value,
)
from ._extra_primitives import (
    _spectrum_fft as _spectrum_fft,
)
from ._extra_primitives import (
    _welch_csd as _welch_csd,
)
from ._extra_primitives import (
    acorr as acorr,
)
from ._extra_primitives import (
    angle_spectrum as angle_spectrum,
)
from ._extra_primitives import (
    arrow as arrow,
)
from ._extra_primitives import (
    axline as axline,
)
from ._extra_primitives import (
    bar_label as bar_label,
)
from ._extra_primitives import (
    broken_barh as broken_barh,
)
from ._extra_primitives import (
    clabel as clabel,
)
from ._extra_primitives import (
    cohere as cohere,
)
from ._extra_primitives import (
    csd as csd,
)
from ._extra_primitives import (
    ecdf as ecdf,
)
from ._extra_primitives import (
    eventplot as eventplot,
)
from ._extra_primitives import (
    fill as fill,
)
from ._extra_primitives import (
    magnitude_spectrum as magnitude_spectrum,
)
from ._extra_primitives import (
    phase_spectrum as phase_spectrum,
)
from ._extra_primitives import (
    psd as psd,
)
from ._extra_primitives import (
    quiverkey as quiverkey,
)
from ._extra_primitives import (
    specgram as specgram,
)
from ._extra_primitives import (
    stairs as stairs,
)
from ._extra_primitives import (
    table as table,
)
from ._extra_primitives import (
    triplot as triplot,
)
from ._extra_primitives import (
    xcorr as xcorr,
)
from ._extra_stats import (
    _normalize_feature_groups as _normalize_feature_groups,
)
from ._extra_stats import (
    beeswarm as beeswarm,
)
from ._extra_stats import (
    bxp as bxp,
)
from ._extra_stats import (
    fill_betweenx as fill_betweenx,
)
from ._extra_stats import (
    hlines as hlines,
)
from ._extra_stats import (
    lollipop as lollipop,
)
from ._extra_stats import (
    lollipoph as lollipoph,
)
from ._extra_stats import (
    matshow as matshow,
)
from ._extra_stats import (
    ridgeline as ridgeline,
)
from ._extra_stats import (
    ridgelineh as ridgelineh,
)
from ._extra_stats import (
    spy as spy,
)
from ._extra_stats import (
    step as step,
)
from ._extra_stats import (
    stepx as stepx,
)
from ._extra_stats import (
    vlines as vlines,
)

# Public dataclass module identity for pickling and docs.
SankeyDiagram.__module__ = __name__
ClassicSankeyDiagram.__module__ = __name__

__annotations__ = {
    "_GEO_PROJECTION_ALIASES": "dict[str, str]",
    "_NAMED_FONT_SIZES": "dict[str, float]",
    "_SANKEY_STYLES": "dict[str, dict[str, Any]]",
}

__all__ = [
    "step",
    "stepx",
    "fill_betweenx",
    "hlines",
    "vlines",
    "lollipop",
    "lollipoph",
    "beeswarm",
    "ridgeline",
    "ridgelineh",
    "bxp",
    "spy",
    "matshow",
    "chord",
    "chord_diagram",
    "graph",
    "phylogeny",
    "circos",
    "circos_bed",
    "bed",
    "choropleth",
    "hawkeye",
    "curvedtext",
    "align_text",
    "stairs",
    "ecdf",
    "triplot",
    "bar_label",
    "clabel",
    "quiverkey",
    "broken_barh",
    "eventplot",
    "axline",
    "arrow",
    "fill",
    "table",
    "specgram",
    "psd",
    "csd",
    "cohere",
    "acorr",
    "xcorr",
    "magnitude_spectrum",
    "phase_spectrum",
    "angle_spectrum",
    "treemap",
    "ribbon",
    "sankey",
    "curved_quiver",
]
