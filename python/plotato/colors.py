"""Colormap, Cycle, and color manipulation helpers for Plotato."""

from __future__ import annotations

from ._colors_cmap import Colormap
from ._colors_cmap_helpers import (
    _format_cmap_suffixes,  # noqa: F401
    _interpolate_stops,  # noqa: F401
    _is_scalar_num,  # noqa: F401
    _lookup_builtin_stops,  # noqa: F401
    _lookup_custom_cmap,  # noqa: F401
    _lookup_custom_cycle,  # noqa: F401
    _make_colormap_from_stops,  # noqa: F401
    _resolve_cycle_colors,  # noqa: F401
    _scalar_cmap_opt,  # noqa: F401
    _split_cmap_suffix,  # noqa: F401
    _split_cmap_suffixes,  # noqa: F401
)
from ._colors_convert import (
    _D65_REF_U,  # noqa: F401
    _D65_REF_V,  # noqa: F401
    _LAB_EPSILON,  # noqa: F401
    _LAB_KAPPA,  # noqa: F401
    _VALID_COLORSPACES,  # noqa: F401
    _clamp01,  # noqa: F401
    _hcl_to_rgb,  # noqa: F401
    _hex_to_rgba,  # noqa: F401
    _linear_to_srgb,  # noqa: F401
    _lookup_rust_named_color,  # noqa: F401
    _normalize_color_string,  # noqa: F401
    _normalize_space,  # noqa: F401
    _resolve_color_pair,  # noqa: F401
    _rgb_to_hcl,  # noqa: F401
    _space_tuple_to_rgba,  # noqa: F401
    _srgb_to_linear,  # noqa: F401
    parse_color_rgba,
    rgba_to_hex,
    to_hex,
    to_rgb,
    to_rgba,
)
from ._colors_cycle import (
    _CYCLE_PROP_ALIASES,  # noqa: F401
    Cycle,
    _extract_cycler_colors,  # noqa: F401
    _normalize_cycle_prop_list,  # noqa: F401
    get_colors,
    resolve_cycle_spec,
)
from ._colors_cycles_data import _BUILTIN_CYCLES  # noqa: F401
from ._colors_data import (
    _BUILTIN_COLORMAPS,  # noqa: F401
    _CUSTOM_CMAPS,  # noqa: F401
    _CUSTOM_COLORS,  # noqa: F401
    _CUSTOM_CYCLES,  # noqa: F401
    _CUSTOM_FONTS,  # noqa: F401
    _NAMED_COLORS,  # noqa: F401
    _rust_colormap_lut,  # noqa: F401
    _rust_cycle_colors,  # noqa: F401
    _rust_named_color_rgba8,  # noqa: F401
)
from ._colors_manip import (
    _transform_color,  # noqa: F401
    contrasting_text_color,
    relative_luminance,
    scale_luminance,
    scale_saturation,
    set_alpha,
    set_hue,
    set_luminance,
    set_saturation,
    shift_hue,
    to_xyz,
    to_xyza,
)
from ._colors_perceptual import (
    PerceptualColormap,
    _interp_perceptual,  # noqa: F401
    resolve_cmap_name,
)
from ._colors_registry import (
    _extract_font_name,  # noqa: F401
    register_cmaps,
    register_colors,
    register_cycles,
    register_fonts,
)
from ._colors_subclasses import (
    ContinuousColormap,
    DiscreteColormap,
    _eval_segment_channel,  # noqa: F401
    _normalize_segmentdata,  # noqa: F401
)

__all__ = [
    "Colormap",
    "ContinuousColormap",
    "DiscreteColormap",
    "PerceptualColormap",
    "Cycle",
    "parse_color_rgba",
    "rgba_to_hex",
    "to_rgb",
    "to_rgba",
    "to_hex",
    "to_xyz",
    "to_xyza",
    "set_alpha",
    "set_hue",
    "set_saturation",
    "set_luminance",
    "shift_hue",
    "scale_saturation",
    "scale_luminance",
    "relative_luminance",
    "contrasting_text_color",
    "get_colors",
    "register_cmaps",
    "register_cycles",
    "register_colors",
    "register_fonts",
    "resolve_cmap_name",
    "resolve_cycle_spec",
]
