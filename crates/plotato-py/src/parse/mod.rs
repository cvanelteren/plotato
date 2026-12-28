//! Parsing helpers converting Python primitives/strings into `plotato-style` and `plotato-core` types.

mod enums;
mod formatter;
mod geo_locator;
mod legend;
mod norm;
mod theme;

#[cfg(test)]
mod tests;

/// Maximum recursion depth for nested Python color norms and legend entries.
pub(super) const MAX_DEPTH: usize = 16;

pub use enums::{
    parse_abc_location, parse_color_spec, parse_interpolation, parse_legend_location,
    parse_line_cap, parse_linestyle, parse_marker, parse_scale_kind, parse_share_mode, parse_side,
    parse_step_mode, parse_text_align, parse_text_valign, parse_tick_direction,
};
pub use formatter::{parse_backend_kind, parse_font_weight, parse_formatter_spec};
pub use geo_locator::{
    GeoProjectionExtra, parse_geo_projection, parse_geo_projection_with_extra, parse_locator_spec,
};
pub use legend::parse_legend_entries;
pub use norm::parse_color_norm;
pub use theme::{
    parse_aspect, parse_cycle, parse_guide_target, parse_hatch, parse_spines, parse_theme_override,
};
