//! Colorbar and legend rendering for PDF output.

mod colorbar;
mod colorbar_ticks;
mod legend;

pub(super) use colorbar::render_colorbar;
pub(super) use legend::render_legend;
