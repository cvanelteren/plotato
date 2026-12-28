mod panel;
mod span;

pub(super) use panel::{adjust_plot_box_for_axes, build_panel_axes_layout};
pub(super) use span::{
    compute_panel_gap_pt, detect_span_labels, panel_outer_extra_pt, validate_spec,
};
