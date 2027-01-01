mod colorbar_layout;
mod colorbar_measure;
mod legend;

pub use colorbar_layout::layout_colorbar;
pub use colorbar_measure::{MeasuredColorbar, measure_colorbar};
pub use legend::{
    LegendSpacingPt, MeasuredLegend, is_outer_legend, layout_legend, layout_legend_in_box,
    measure_legend,
};

pub const LEGEND_SWATCH_WIDTH_PT: f64 = 14.0;
