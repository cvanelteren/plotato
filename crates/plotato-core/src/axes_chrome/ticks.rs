//! Shared Cartesian axis major/minor tick metrics resolution.

use crate::TickLoc;
use plotato_style::{FontWeight, Theme, TickDirection};

use super::clamp_tick_width_pt;

/// Per-axis overrides used to compute major/minor tick lengths, widths, and font metrics.
#[derive(Debug, Clone, Copy)]
pub struct AxisTickMetricsInput {
    /// Optional tick direction override.
    pub tick_dir: Option<TickDirection>,
    /// Optional tick placement override (`Neither` hides tick marks).
    pub tick_loc: Option<TickLoc>,
    /// Optional major tick length override in points.
    pub major_len_pt: Option<f64>,
    /// Optional major tick width override in points.
    pub major_width_pt: Option<f64>,
    /// Optional minor tick length override in points.
    pub minor_len_pt: Option<f64>,
    /// Optional tick label font size override in points.
    pub label_size_pt: Option<f64>,
    /// Optional tick label font weight override.
    pub label_weight: Option<FontWeight>,
    /// Axis span in points used to clamp dense tick widths.
    pub axis_span_pt: f64,
}

/// Resolved major/minor tick geometry and label typography for one Cartesian axis.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedAxisTickMetrics {
    /// Resolved tick direction.
    pub dir: TickDirection,
    /// Resolved major tick length in points.
    pub major_len: f64,
    /// Clamped major tick linewidth in points.
    pub major_w: f64,
    /// Resolved minor tick length in points.
    pub minor_len: f64,
    /// Clamped minor tick linewidth in points.
    pub minor_w: f64,
    /// Outward tick projection length used for tick label offset.
    pub tick_out: f64,
    /// Resolved tick label font size in points.
    pub tick_fs: f64,
    /// Resolved tick label font weight.
    pub tick_weight: FontWeight,
    /// Whether `tick_weight == FontWeight::Bold`.
    pub tick_bold: bool,
}

/// Resolve major/minor tick lengths, clamped widths, outward projection, and label font settings.
pub fn resolve_axis_tick_metrics(
    inp: AxisTickMetricsInput,
    major_positions_pt: &[f64],
    minor_positions_pt: &[f64],
    theme: &Theme,
) -> ResolvedAxisTickMetrics {
    let dir = inp.tick_dir.unwrap_or(theme.tick_direction);
    let hide_ticks = inp.tick_loc == Some(TickLoc::Neither);
    let major_len = if hide_ticks {
        0.0
    } else {
        inp.major_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w = inp
        .major_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let major_w = clamp_tick_width_pt(raw_major_w, major_positions_pt, inp.axis_span_pt);

    let minor_len = if hide_ticks || major_w <= 0.0 {
        0.0
    } else if let Some(v) = inp.minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if inp.major_len_pt.is_some() {
        major_len * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w = if major_w <= 0.0 {
        0.0
    } else if inp.major_width_pt.is_some() {
        (major_w * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let minor_w = clamp_tick_width_pt(raw_minor_w, minor_positions_pt, inp.axis_span_pt);

    let tick_out = if major_w <= 0.0 {
        0.0
    } else {
        match dir {
            TickDirection::Out | TickDirection::InOut => major_len,
            TickDirection::In => 0.0,
        }
    };
    let tick_fs = inp
        .label_size_pt
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_weight = inp.label_weight.unwrap_or(FontWeight::Normal);
    let tick_bold = tick_weight == FontWeight::Bold;

    ResolvedAxisTickMetrics {
        dir,
        major_len,
        major_w,
        minor_len,
        minor_w,
        tick_out,
        tick_fs,
        tick_weight,
        tick_bold,
    }
}
