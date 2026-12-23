"""Specialized UltraPlot 2.7, statistical, network, bio, and geo plot helpers for Plotato.

Every function accepts `(ax, ...)` as its first argument and renders exclusively
through Plotato's native `Axes` primitives and pure NumPy/math (zero Matplotlib dependency).
"""

from __future__ import annotations

import inspect  # noqa: F401
import json  # noqa: F401
import math  # noqa: F401
from collections.abc import Mapping, Sequence  # noqa: F401
from dataclasses import dataclass, field
from pathlib import Path  # noqa: F401
from typing import Any

import numpy as np

from . import _plotato as _native  # noqa: F401
from ._axes_helpers import _rebind_module_objects
from ._extra_bio_geo import (  # noqa: F401
    _GEO_PROJECTION_ALIASES,
    _anchor_to_bounds,
    _emit_curved_text_item,
    _extract_geo_rings,
    _find_axes_display_scale,
    _normalize_sectors,
    _parse_bed_record,
    align_text,
    bed,
    choropleth,
    circos,
    circos_bed,
    curvedtext,
    hawkeye,
)
from ._extra_flow import (  # noqa: F401
    _SANKEY_STYLES,
    _extract_bipartite_flows,
    _render_bipartite_ribbon,
    _render_classic_sankey,
    _sankey_is_layered,
    _squarify,
    _tile_fits_label,
    curved_quiver,
    ribbon,
    sankey,
    treemap,
)
from ._extra_helpers import (  # noqa: F401
    _annular_sector_poly,
    _arc_pts,
    _find_axes_bounds_from_layout,
    _find_axes_layout_entry,
    _gaussian_kde,
    _is_color_sequence,
    _normalize_groups,
    _normalize_positions,
    _normalize_twin_layout_entry,
    _pick_colors,
    _quad_bezier_pts,
    _step_vertices,
)
from ._extra_network import (  # noqa: F401
    _compute_graph_layout,
    _parse_dict_tree,
    _parse_graph_input,
    _parse_linkage_tree,
    _parse_newick,
    _rescale_graph_coords,
    chord,
    chord_diagram,
    graph,
    parallel_coords,
    phylogeny,
    radar,
    spider,
)
from ._extra_primitives import (  # noqa: F401
    _NAMED_FONT_SIZES,
    _build_window,
    _circumcircle_contains,
    _coerce_fontsize_pt,
    _contour_polylines,
    _corr_impl,
    _delaunay_2d,
    _find_axes_series_in_json,
    _format_bar_value,
    _spectrum_fft,
    _welch_csd,
    acorr,
    angle_spectrum,
    arrow,
    axline,
    bar_label,
    broken_barh,
    clabel,
    cohere,
    csd,
    ecdf,
    eventplot,
    fill,
    magnitude_spectrum,
    phase_spectrum,
    psd,
    quiverkey,
    specgram,
    stairs,
    table,
    triplot,
    xcorr,
)
from ._extra_stats import (  # noqa: F401
    _normalize_feature_groups,
    beeswarm,
    bxp,
    fill_betweenx,
    hlines,
    lollipop,
    lollipoph,
    matshow,
    ridgeline,
    ridgelineh,
    spy,
    step,
    stepx,
    vlines,
)
from .axes import Mappable
from .colors import (  # noqa: F401
    Colormap,
    Cycle,
    contrasting_text_color,
    resolve_cmap_name,
    to_hex,
)
from .data import (  # noqa: F401
    compute_dodged_offsets,
    is_sequence_of_sequences,
    to_numeric_or_categorical,
)
from .data import (
    finite_runs as _finite_runs,
)
from .data import (
    split_negpos_runs as _split_negpos_runs,
)
from .rc import rc  # noqa: F401

# Module-level annotations of the constants re-exported above (kept identical to
# the pre-split module so `plotato.extra_plots.__annotations__` does not drift).
__annotations__ = {
    "_GEO_PROJECTION_ALIASES": "dict[str, str]",
    "_NAMED_FONT_SIZES": "dict[str, float]",
    "_SANKEY_STYLES": "dict[str, dict[str, Any]]",
}


# ---------------------------------------------------------------------------
# Result/proxy classes and the local-class factory (declared here so `__module__`,
# `inspect.getsource`, and pickling resolve to `plotato.extra_plots` as before)
# ---------------------------------------------------------------------------


class _GraphOffsetProxy:
    """Lightweight offset-array proxy matching Matplotlib collection `.get_offsets()`."""

    def __init__(self, offsets: np.ndarray) -> None:
        self._offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)

    def get_offsets(self) -> np.ndarray:
        return self._offsets


@dataclass
class _TreeNode:
    name: str = ""
    length: float | None = None
    children: list[_TreeNode] = field(default_factory=list)


class _CurvedQuiverMappable(Mappable):
    """Mappable subclass exposing `.lines` LineCollection for UltraPlot parity."""

    def __init__(self, *args: Any, lines: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cq_lines = lines

    @property
    def lines(self) -> Any:
        return self._cq_lines


def _make_curved_quiver_line_collection(
    segments: list[np.ndarray],
    cvals: np.ndarray | None,
    cm: Colormap | None,
    vmin: float,
    vmax: float,
    axes_id: int,
    levels: list[float] | None,
    norm: Any,
    colors_list: list[str],
    linewidths: list[float],
    alpha: float,
) -> Any:
    """Create a Matplotlib `LineCollection` subclass carrying Plotato Mappable attributes."""
    try:
        from matplotlib.collections import LineCollection
        from matplotlib.colors import ListedColormap

        class _CurvedQuiverLineCollection(LineCollection):
            _mp_norm_ready: bool = False
            _mp_norm: Any = None

            @property
            def norm(self) -> Any:
                if self._mp_norm_ready:
                    return self._mp_norm
                return super().norm

            @norm.setter
            def norm(self, value: Any) -> None:
                if self._mp_norm_ready:
                    self._mp_norm = value
                else:
                    LineCollection.norm.fset(self, value)

        lc_cmap = None
        if cm is not None:
            lc_cmap = ListedColormap(cm.colors(256), name=cm.name)
        lc = _CurvedQuiverLineCollection(
            segments,
            colors=colors_list if cvals is None else None,
            cmap=lc_cmap,
            linewidths=linewidths,
            alpha=float(alpha),
        )
        if cvals is not None:
            lc.set_array(np.asarray(cvals, dtype=np.float64))
            lc.set_clim(float(vmin), float(vmax))
        lc._mp_norm = norm
        lc._mp_norm_ready = True
    except Exception:

        class _FallbackLineCollection:
            def __init__(self, segs: list[np.ndarray]) -> None:
                self._segs = segs
                self._arr = (
                    np.asarray(cvals, dtype=np.float64)
                    if cvals is not None
                    else np.empty(0)
                )
                self._cmap = cm

            def get_segments(self) -> list[np.ndarray]:
                return self._segs

            def get_array(self) -> np.ndarray:
                return self._arr

            def get_cmap(self) -> Any:
                return self._cmap

        lc = _FallbackLineCollection(segments)

    lc.colormap = cm.to_plotato_name() if cm is not None else "Fire"
    lc.vmin = float(vmin)
    lc.vmax = float(vmax)
    lc.axes_id = int(axes_id)
    lc.levels = list(levels) if levels is not None else None
    lc.norm = norm
    return lc


@dataclass
class _SankeyNodePatch:
    x: float
    y: float
    width: float
    height: float
    facecolor: str

    def get_x(self) -> float:
        return self.x

    def get_y(self) -> float:
        return self.y

    def get_width(self) -> float:
        return self.width

    def get_height(self) -> float:
        return self.height


@dataclass
class _SankeyLabelProxy:
    x: float
    y: float
    text: str

    def get_position(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class _SankeyPatchProxy:
    facecolor: str
    edgecolor: str
    linewidth: float

    def get_facecolor(self) -> tuple[float, float, float, float]:
        from .colors import to_rgba

        return to_rgba(self.facecolor)

    def get_edgecolor(self) -> tuple[float, float, float, float]:
        from .colors import to_rgba

        return to_rgba(self.edgecolor)

    def get_linewidth(self) -> float:
        return float(self.linewidth)


@dataclass
class SankeyDiagram:
    nodes: dict[Any, _SankeyNodePatch]
    flows: list[Any]
    labels: dict[Any, _SankeyLabelProxy]
    layout: dict[str, Any]


@dataclass
class ClassicSankeyDiagram:
    patch: _SankeyPatchProxy
    flows: list[float]
    labels: list[_SankeyLabelProxy]
    texts: list[_SankeyLabelProxy]
    extent: tuple[float, float, float, float]


# Rebind every function implemented in the private `plotato._extra_*` submodules
# onto this module's namespace (`__globals__`, `__module__`, `co_qualname`) so
# public identity, monkey-patch hooks, and pickling match the pre-split module.
_rebind_module_objects(
    globals(),
    __name__,
    "plotato._extra_",
    bind_map={
        "_GraphOffsetProxy": _GraphOffsetProxy,
        "_TreeNode": _TreeNode,
        "_CurvedQuiverMappable": _CurvedQuiverMappable,
        "_make_curved_quiver_line_collection": _make_curved_quiver_line_collection,
        "_SankeyNodePatch": _SankeyNodePatch,
        "_SankeyLabelProxy": _SankeyLabelProxy,
        "_SankeyPatchProxy": _SankeyPatchProxy,
        "SankeyDiagram": SankeyDiagram,
        "ClassicSankeyDiagram": ClassicSankeyDiagram,
    },
    submodules=(
        "plotato._extra_helpers",
        "plotato._extra_stats",
        "plotato._extra_network",
        "plotato._extra_bio_geo",
        "plotato._extra_primitives",
        "plotato._extra_flow",
    ),
)
del _rebind_module_objects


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
