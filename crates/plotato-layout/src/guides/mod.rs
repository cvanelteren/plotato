mod colorbar_layout;
mod colorbar_measure;
mod legend;

pub use colorbar_layout::layout_colorbar;
pub use colorbar_measure::{MeasuredColorbar, measure_colorbar};
pub use legend::{
    MeasuredLegend, is_outer_legend, layout_legend, layout_legend_in_box, measure_legend,
};

pub const LEGEND_SWATCH_WIDTH_PT: f64 = 14.0;
pub(super) const LEGEND_SWATCH_GAP_PT: f64 = 5.0;
pub(super) const LEGEND_COL_GAP_PT: f64 = 10.0;
pub(super) const LEGEND_ROW_GAP_PT: f64 = 2.5;
pub(super) const LEGEND_PAD_X_PT: f64 = 6.0;
pub(super) const LEGEND_PAD_Y_PT: f64 = 5.0;
pub(super) const LEGEND_TITLE_GAP_PT: f64 = 3.0;
pub(super) const LEGEND_INNER_INSET_PT: f64 = 5.0;
