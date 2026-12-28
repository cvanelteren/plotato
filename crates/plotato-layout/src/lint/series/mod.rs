mod backdrop;
mod colors;

pub(super) use backdrop::resolve_annotation_backdrop;
pub(super) use colors::{
    axes_has_legend_or_colorbar, extract_axes_series_colors, extract_series_colormaps,
    has_redundant_encoding, is_risky_rainbow_colormap,
};
