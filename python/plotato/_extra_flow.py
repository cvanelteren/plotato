"""Treemap, ribbon, curved-quiver, and Sankey flow plot helpers for :mod:`plotato.extra_plots`."""

from __future__ import annotations

from ._extra_flow_quiver import curved_quiver as curved_quiver
from ._extra_flow_ribbon import ribbon as ribbon
from ._extra_flow_ribbon_layout import (
    _extract_bipartite_flows as _extract_bipartite_flows,
)
from ._extra_flow_ribbon_layout import (
    _render_bipartite_ribbon as _render_bipartite_ribbon,
)
from ._extra_flow_sankey import sankey as sankey
from ._extra_flow_sankey_classic import _SANKEY_STYLES as _SANKEY_STYLES
from ._extra_flow_sankey_classic import _render_classic_sankey as _render_classic_sankey
from ._extra_flow_sankey_classic import _sankey_is_layered as _sankey_is_layered
from ._extra_flow_treemap import ClassicSankeyDiagram as ClassicSankeyDiagram
from ._extra_flow_treemap import SankeyDiagram as SankeyDiagram
from ._extra_flow_treemap import _CurvedQuiverMappable as _CurvedQuiverMappable
from ._extra_flow_treemap import (
    _make_curved_quiver_line_collection as _make_curved_quiver_line_collection,
)
from ._extra_flow_treemap import _SankeyLabelProxy as _SankeyLabelProxy
from ._extra_flow_treemap import _SankeyNodePatch as _SankeyNodePatch
from ._extra_flow_treemap import _SankeyPatchProxy as _SankeyPatchProxy
from ._extra_flow_treemap import _squarify as _squarify
from ._extra_flow_treemap import _tile_fits_label as _tile_fits_label
from ._extra_flow_treemap import treemap as treemap
