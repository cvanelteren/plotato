"""Diagnostic gallery demo plots for Plotato colormaps, cycles, colors, and fonts."""

from __future__ import annotations

from ._demos_catalog import _BASE_COLORS as _BASE_COLORS
from ._demos_catalog import _CATEGORY_ALIASES as _CATEGORY_ALIASES
from ._demos_catalog import _CMAP_ALIAS_DUPLICATES as _CMAP_ALIAS_DUPLICATES
from ._demos_catalog import _CMAP_CATEGORIES as _CMAP_CATEGORIES
from ._demos_catalog import _CYCLE_CATEGORIES as _CYCLE_CATEGORIES
from ._demos_catalog import _FALLBACK_FONTS as _FALLBACK_FONTS
from ._demos_catalog import _OPEN_COLORS as _OPEN_COLORS
from ._demos_catalog import _RUST_ONLY_CYCLES as _RUST_ONLY_CYCLES
from ._demos_colors import _normalize_pct_arg as _normalize_pct_arg
from ._demos_colors import _render_color_swatches as _render_color_swatches
from ._demos_colors import _sort_colors_by_hcl as _sort_colors_by_hcl
from ._demos_colors import show_channels as show_channels
from ._demos_colors import show_colors as show_colors
from ._demos_colors import show_colorspaces as show_colorspaces
from ._demos_fonts import _discover_system_fonts as _discover_system_fonts
from ._demos_fonts import _filter_fonts_by_family as _filter_fonts_by_family
from ._demos_fonts import register_fonts as register_fonts
from ._demos_fonts import show_fonts as show_fonts
from ._demos_swatches import _D65_REF_U as _D65_REF_U
from ._demos_swatches import _D65_REF_V as _D65_REF_V
from ._demos_swatches import _LAB_KAPPA as _LAB_KAPPA
from ._demos_swatches import _RUST_CMAP_LUT_CACHE as _RUST_CMAP_LUT_CACHE
from ._demos_swatches import _ensure_grid as _ensure_grid
from ._demos_swatches import _hcl_to_srgb_clamped as _hcl_to_srgb_clamped
from ._demos_swatches import _linear_to_srgb as _linear_to_srgb
from ._demos_swatches import _matches_filter as _matches_filter
from ._demos_swatches import _normalize_filter_terms as _normalize_filter_terms
from ._demos_swatches import _resolve_cmap_for_channels as _resolve_cmap_for_channels
from ._demos_swatches import _resolve_cycle_obj as _resolve_cycle_obj
from ._demos_swatches import _sample_rust_colormap_rgb as _sample_rust_colormap_rgb
from ._demos_swatches import show_cmaps as show_cmaps
from ._demos_swatches import show_cycles as show_cycles

__all__ = [
    "register_fonts",
    "show_cmaps",
    "show_cycles",
    "show_colors",
    "show_channels",
    "show_colorspaces",
    "show_fonts",
]
