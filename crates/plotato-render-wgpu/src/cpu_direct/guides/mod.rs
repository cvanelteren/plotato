//! Direct CPU rasterization of colorbars and legends (matching `plotato-export-svg`).

mod colorbar;
mod legend;

pub(super) use colorbar::render_colorbar_direct;
pub(super) use legend::render_legend_direct;
