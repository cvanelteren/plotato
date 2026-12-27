"""UltraPlot specialized scientific plot types built on Plotato's native Rust primitives."""

from __future__ import annotations

from typing import Any

from ._plot_types_area import area as area
from ._plot_types_area import areax as areax
from ._plot_types_heatmap import _apply_area_df_ticks as _apply_area_df_ticks
from ._plot_types_heatmap import _apply_area_guides as _apply_area_guides
from ._plot_types_heatmap import _bilinear_sample as _bilinear_sample
from ._plot_types_heatmap import (
    _interpolate_vectors_to_grid as _interpolate_vectors_to_grid,
)
from ._plot_types_heatmap import _is_multi_area_data as _is_multi_area_data
from ._plot_types_heatmap import _unpack_area_series as _unpack_area_series
from ._plot_types_heatmap import heatmap as heatmap
from ._plot_types_parametric import _build_colorbar_kw as _build_colorbar_kw
from ._plot_types_parametric import _eval_norm_array as _eval_norm_array
from ._plot_types_parametric import _resolve_color_mapping as _resolve_color_mapping
from ._plot_types_parametric import parametric as parametric
from ._plot_types_raincloud import _gaussian_kde as _gaussian_kde
from ._plot_types_raincloud import _normalize_group_arrays as _normalize_group_arrays
from ._plot_types_raincloud import _pick_colors as _pick_colors
from ._plot_types_raincloud import raincloud as raincloud
from ._plot_types_ribbon import _collect_nested_leaves as _collect_nested_leaves
from ._plot_types_ribbon import _cubic_bezier as _cubic_bezier
from ._plot_types_ribbon import _extract_long_form_rows as _extract_long_form_rows
from ._plot_types_ribbon import _resolve_topic_colors as _resolve_topic_colors
from ._plot_types_ribbon import _ribbon_long_form as _ribbon_long_form
from ._plot_types_ribbon import _sum_tree_node as _sum_tree_node
from ._plot_types_stats import _taylor_xy as _taylor_xy
from ._plot_types_stats import hist2d as hist2d
from ._plot_types_stats import kde as kde
from ._plot_types_stats import plot_corr as plot_corr
from ._plot_types_stats import radar as radar
from ._plot_types_stats import scatter_corr as scatter_corr

_EXTRA_PLOT_EXPORTS = frozenset({"sankey", "treemap", "ribbon", "curved_quiver"})


def __getattr__(name: str) -> Any:
    if name in _EXTRA_PLOT_EXPORTS:
        from . import extra_plots as _extra_plots

        return getattr(_extra_plots, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "raincloud",
    "parametric",
    "heatmap",
    "area",
    "areax",
    "hist2d",
    "kde",
    "radar",
    "plot_corr",
    "scatter_corr",
]
