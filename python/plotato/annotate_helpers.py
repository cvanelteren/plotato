"""Standalone Matplotlib-compatible annotation coordinate and styled-arrow helpers."""

from __future__ import annotations

from ._annotate_helpers_arrow import draw_styled_arrow as draw_styled_arrow
from ._annotate_helpers_clip import (
    _clip_polyline_start_to_text_bbox as _clip_polyline_start_to_text_bbox,
)
from ._annotate_helpers_clip import (
    _compute_custom_arrow_geometry as _compute_custom_arrow_geometry,
)
from ._annotate_helpers_coords import _ARROWSTYLE_HEADS as _ARROWSTYLE_HEADS
from ._annotate_helpers_coords import _BEZIER_SAMPLES as _BEZIER_SAMPLES
from ._annotate_helpers_coords import _DEFAULT_DPI as _DEFAULT_DPI
from ._annotate_helpers_coords import _DEFAULT_FIGSIZE_IN as _DEFAULT_FIGSIZE_IN
from ._annotate_helpers_coords import _DEFAULT_HEAD_LENGTH_PT as _DEFAULT_HEAD_LENGTH_PT
from ._annotate_helpers_coords import _DEFAULT_HEAD_WIDTH_PT as _DEFAULT_HEAD_WIDTH_PT
from ._annotate_helpers_coords import _DEFAULT_MUTATION_SCALE as _DEFAULT_MUTATION_SCALE
from ._annotate_helpers_coords import _NAMED_FONTSIZES_PT as _NAMED_FONTSIZES_PT
from ._annotate_helpers_coords import _coord_spec_for_axis as _coord_spec_for_axis
from ._annotate_helpers_coords import _data_to_axes_frac as _data_to_axes_frac
from ._annotate_helpers_coords import _find_axes_layout as _find_axes_layout
from ._annotate_helpers_coords import _frac_to_data_coord as _frac_to_data_coord
from ._annotate_helpers_coords import _get_axes_bounds as _get_axes_bounds
from ._annotate_helpers_coords import _get_axes_metrics_pt as _get_axes_metrics_pt
from ._annotate_helpers_coords import (
    _get_axes_scale_and_inversion as _get_axes_scale_and_inversion,
)
from ._annotate_helpers_coords import _get_layout_metrics_pt as _get_layout_metrics_pt
from ._annotate_helpers_coords import _normalize_coord_name as _normalize_coord_name
from ._annotate_helpers_coords import _resolve_axis_coord as _resolve_axis_coord
from ._annotate_helpers_coords import resolve_coord as resolve_coord
from ._annotate_helpers_style import _BBOX_VISUAL_KEYS as _BBOX_VISUAL_KEYS
from ._annotate_helpers_style import (
    _active_font_family_for_axes as _active_font_family_for_axes,
)
from ._annotate_helpers_style import (
    _active_text_mode_for_axes as _active_text_mode_for_axes,
)
from ._annotate_helpers_style import _bezier_tangent as _bezier_tangent
from ._annotate_helpers_style import _build_bar_polyline as _build_bar_polyline
from ._annotate_helpers_style import _coerce_color_str as _coerce_color_str
from ._annotate_helpers_style import _coerce_fontsize_pt as _coerce_fontsize_pt
from ._annotate_helpers_style import _default_text_align as _default_text_align
from ._annotate_helpers_style import (
    _estimate_rust_text_size_pt as _estimate_rust_text_size_pt,
)
from ._annotate_helpers_style import _has_visual_bbox as _has_visual_bbox
from ._annotate_helpers_style import _is_bold_font_weight as _is_bold_font_weight
from ._annotate_helpers_style import (
    _make_arrowhead_triangle as _make_arrowhead_triangle,
)
from ._annotate_helpers_style import _normalize_bbox_kw as _normalize_bbox_kw
from ._annotate_helpers_style import _normalize_vec as _normalize_vec
from ._annotate_helpers_style import _parse_style_spec as _parse_style_spec
from ._annotate_helpers_style import _polyline_arclengths as _polyline_arclengths
from ._annotate_helpers_style import (
    _sample_quadratic_bezier as _sample_quadratic_bezier,
)
from ._annotate_helpers_style import _trim_polyline as _trim_polyline
from ._annotate_helpers_sync import (
    _collect_blended_annotation_axes as _collect_blended_annotation_axes,
)
from ._annotate_helpers_sync import (
    _collect_custom_arrow_axes as _collect_custom_arrow_axes,
)
from ._annotate_helpers_sync import (
    _collect_tracked_live_axes as _collect_tracked_live_axes,
)
from ._annotate_helpers_sync import (
    _register_blended_annotation_record as _register_blended_annotation_record,
)
from ._annotate_helpers_sync import (
    _register_custom_arrow_record as _register_custom_arrow_record,
)
from ._annotate_helpers_sync import (
    sync_blended_annotations_in_spec as sync_blended_annotations_in_spec,
)
from ._annotate_helpers_sync import (
    sync_custom_arrows_in_handle as sync_custom_arrows_in_handle,
)
from ._annotate_helpers_sync import (
    sync_custom_arrows_in_spec as sync_custom_arrows_in_spec,
)
from ._spec_tree import find_axes_spec as _find_axes_spec_entry  # noqa: F401

__all__ = [
    "_register_blended_annotation_record",
    "_register_custom_arrow_record",
    "draw_styled_arrow",
    "resolve_coord",
    "sync_blended_annotations_in_spec",
    "sync_custom_arrows_in_spec",
]
