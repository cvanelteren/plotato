"""Semantic legend builders for Plotato following UltraPlot 2.7 conventions."""

from __future__ import annotations

from ._legends_build import _build_legend_entries as _build_legend_entries
from ._legends_build import _handle_to_entry_dict as _handle_to_entry_dict
from ._legends_entries import _LEGEND_STYLE_KEYS as _LEGEND_STYLE_KEYS
from ._legends_entries import LegendEntry as LegendEntry
from ._legends_entries import _coerce_entry as _coerce_entry
from ._legends_entries import _color_to_hex as _color_to_hex
from ._legends_entries import _format_numeric_value as _format_numeric_value
from ._legends_entries import _is_single_color_sequence as _is_single_color_sequence
from ._legends_entries import _normalize_entries as _normalize_entries
from ._legends_entries import _resolve_colors_for_count as _resolve_colors_for_count
from ._legends_entries import (
    _resolve_entry_color_with_alpha as _resolve_entry_color_with_alpha,
)
from ._legends_entries import _resolve_per_label_style as _resolve_per_label_style
from ._legends_entries import _resolve_target as _resolve_target
from ._legends_entries import _resolve_target_cycle as _resolve_target_cycle
from ._legends_entries import (
    _split_entry_and_legend_kwargs as _split_entry_and_legend_kwargs,
)
from ._legends_entry_builders import _normalize_scalar as _normalize_scalar
from ._legends_entry_builders import catlegend as catlegend
from ._legends_entry_builders import entrylegend as entrylegend
from ._legends_entry_builders import numlegend as numlegend
from ._legends_handles import _HATCH_NAME_TO_SYMBOL as _HATCH_NAME_TO_SYMBOL
from ._legends_handles import _RUST_LINESTYLE_MAP as _RUST_LINESTYLE_MAP
from ._legends_handles import _RUST_MARKER_MAP as _RUST_MARKER_MAP
from ._legends_handles import _coerce_handle_color as _coerce_handle_color
from ._legends_handles import (
    _extract_axes_last_series_entry as _extract_axes_last_series_entry,
)
from ._legends_handles import _extract_mappable_color as _extract_mappable_color
from ._legends_handles import _flatten_legend_handles as _flatten_legend_handles
from ._legends_handles import _is_artist_handle_obj as _is_artist_handle_obj
from ._legends_handles import _LegendEntriesList as _LegendEntriesList
from ._legends_handles import _patch_variant_to_entry as _patch_variant_to_entry
from ._legends_handles import (
    _resolve_artist_handle_from_spec as _resolve_artist_handle_from_spec,
)
from ._legends_handles import _rgba_dict_to_hex as _rgba_dict_to_hex
from ._legends_handles import _series_variant_to_entry as _series_variant_to_entry
from ._legends_handles import _unwrap_single_handle as _unwrap_single_handle
from ._legends_proxies import _entry_to_mpl_handle as _entry_to_mpl_handle
from ._legends_proxies import _legend_proxy_for as _legend_proxy_for
from ._legends_proxies import _legend_ref_for as _legend_ref_for
from ._legends_proxies import _LegendProxy as _LegendProxy
from ._legends_proxies import _LegendRef as _LegendRef
from ._legends_proxies import _queued_slots_for as _queued_slots_for
from ._legends_proxies import _ref_for_slot as _ref_for_slot
from ._legends_registry import _ENTRY_STYLE_KEYS as _ENTRY_STYLE_KEYS
from ._legends_registry import _GEO_SHORTHANDS as _GEO_SHORTHANDS
from ._legends_registry import _LABELCOLOR_SWATCH_MODES as _LABELCOLOR_SWATCH_MODES
from ._legends_registry import _MARKER_ALIASES as _MARKER_ALIASES
from ._legends_registry import _TARGET_SPAN_KEYS as _TARGET_SPAN_KEYS
from ._legends_registry import _VALID_KINDS as _VALID_KINDS
from ._legends_registry import _active_country_resolver as _active_country_resolver
from ._legends_registry import _apply_slot_text_colors as _apply_slot_text_colors
from ._legends_registry import _copy_text_colors as _copy_text_colors
from ._legends_registry import _effective_labelcolor as _effective_labelcolor
from ._legends_registry import _empty_text_colors as _empty_text_colors
from ._legends_registry import _entry_tokens as _entry_tokens
from ._legends_registry import _forget_cleared_axes as _forget_cleared_axes
from ._legends_registry import _is_geometry_spec as _is_geometry_spec
from ._legends_registry import _is_rgb_tuple as _is_rgb_tuple
from ._legends_registry import _labelcolor_item_colors as _labelcolor_item_colors
from ._legends_registry import _legend_seq_map as _legend_seq_map
from ._legends_registry import _LegendTextProxy as _LegendTextProxy
from ._legends_registry import _next_legend_seq as _next_legend_seq
from ._legends_registry import _parse_labelcolor as _parse_labelcolor
from ._legends_registry import _rc_modified as _rc_modified
from ._legends_registry import _resolve_country_geometry as _resolve_country_geometry
from ._legends_registry import _set_item_color as _set_item_color
from ._legends_registry import _token_axes_id as _token_axes_id
from ._legends_registry import _token_generation as _token_generation
from ._legends_size_geo import geolegend as geolegend
from ._legends_size_geo import sizelegend as sizelegend

__all__ = [
    "LegendEntry",
    "entrylegend",
    "catlegend",
    "numlegend",
    "sizelegend",
    "geolegend",
]
