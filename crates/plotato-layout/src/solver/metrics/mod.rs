mod compute;
mod ticks;

pub(super) use compute::{
    AxesMetricsInput, compute_axes_metrics, effective_title_pad, tick_mark_outward,
    tick_mark_outward_dir_len,
};
pub use ticks::format_abc_label;
pub(super) use ticks::{
    AxesMetrics, SecondaryAxisMetric, auto_tick_target, bar_category_ticks_for_axis, build_ticks,
    is_abc_style_template, resolve_wcs_tick_placement,
};
