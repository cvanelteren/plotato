//! Chemistry, spectroscopy, electrochemistry, phase diagrams, and molecular plots.

pub mod electrochem;
pub mod energy_diagram;
pub mod phase_and_mol;
pub mod spectroscopy;

pub use electrochem::*;
pub use energy_diagram::*;
pub use phase_and_mol::*;
pub use spectroscopy::*;

use std::ops::Range;

use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign,
    TextVAlign, Theme,
};

// ===========================================================================
// Shared pub(crate) helpers across chem submodules
// ===========================================================================

#[inline]
pub(crate) const fn srgb_hex(r: u8, g: u8, b: u8) -> Color {
    Color::rgb(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0)
}

pub(crate) fn validate_positive_finite(name: &str, value: f64) -> Result<(), CoreError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{name} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_non_negative_finite(name: &str, value: f64) -> Result<(), CoreError> {
    if !value.is_finite() || value < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{name} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_finite(name: &str, value: f64) -> Result<(), CoreError> {
    if !value.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "{name} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_same_len(
    context: &str,
    a_name: &str,
    a_len: usize,
    b_name: &str,
    b_len: usize,
) -> Result<(), CoreError> {
    if a_len != b_len {
        return Err(CoreError::DataLengthMismatch(format!(
            "{context} length mismatch: {a_name}={a_len}, {b_name}={b_len}"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn sanitize_alpha(alpha: f32, default: f32) -> f32 {
    if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        default
    }
}

#[inline]
pub(crate) fn sanitize_positive(value: f64, default: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        default
    }
}

#[inline]
pub(crate) fn trimmed_non_empty(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|t| !t.is_empty())
}

#[inline]
pub(crate) fn set_unit_label(slot: &mut Option<String>, base: &str, symbol: &str, unit: &str) {
    if slot.is_none() {
        let u = unit.trim();
        *slot = Some(if u.is_empty() {
            format!("{base} ({symbol})")
        } else {
            format!("{base} ({symbol}, {u})")
        });
    }
}

#[inline]
pub(crate) fn halo_color_for_axes(ax: &AxesSpec, theme: &Theme) -> Color {
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a < 0.05 { Color::WHITE } else { bg }
}

pub(crate) fn configure_blank_axes(ax: &mut AxesSpec) {
    ax.config.aspect = Some(1.0);
    ax.config.spines = Some(SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.minor_ticks_x = Some(false);
    ax.config.minor_ticks_y = Some(false);
    ax.config.margin_x = Some(0.0);
    ax.config.margin_y = Some(0.0);
}

// ---------------------------------------------------------------------------
// Spec Builders
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_line_series(
    x: Vec<f64>,
    y: Vec<f64>,
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    label: Option<String>,
    zorder: i32,
) -> SeriesSpec {
    SeriesSpec::Line {
        x,
        y,
        label,
        color,
        linewidth,
        linestyle,
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        alpha: alpha.clamp(0.0, 1.0),
        step: StepMode::None,
        zorder,
        bounds_override: None,
        exclude_from_bounds: false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_marker_line_series(
    x: Vec<f64>,
    y: Vec<f64>,
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    marker: MarkerShape,
    markersize: f64,
    edge_color: Color,
    edge_width: f64,
    alpha: f32,
    label: Option<String>,
    zorder: i32,
) -> SeriesSpec {
    SeriesSpec::Line {
        x,
        y,
        label,
        color,
        linewidth,
        linestyle,
        marker,
        markersize,
        markerfacecolor: Some(color),
        markeredgecolor: Some(edge_color),
        markeredgewidth: Some(edge_width),
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        alpha: alpha.clamp(0.0, 1.0),
        step: StepMode::None,
        zorder,
        bounds_override: None,
        exclude_from_bounds: false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_scatter_series(
    x: Vec<f64>,
    y: Vec<f64>,
    sizes: Vec<f64>,
    color: Color,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    label: Option<String>,
    zorder: i32,
) -> SeriesSpec {
    SeriesSpec::Scatter {
        x,
        y,
        sizes,
        color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker,
        edgecolor,
        edgewidth,
        alpha: alpha.clamp(0.0, 1.0),
        label,
        zorder,
        source_len: None,
        source_indices: None,
    }
}

pub(crate) fn make_fill_between(
    x: Vec<f64>,
    y1: Vec<f64>,
    y2: Vec<f64>,
    color: Color,
    alpha: f32,
    zorder: i32,
) -> SeriesSpec {
    SeriesSpec::FillBetween {
        x,
        y1,
        y2,
        color,
        alpha: alpha.clamp(0.0, 1.0),
        edgecolor: None,
        edgewidth: 0.0,
        label: None,
        hatch: HatchPattern::None,
        zorder,
    }
}

pub(crate) fn make_hline(
    y: f64,
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    zorder: i32,
) -> PatchSpec {
    PatchSpec::HLine {
        y,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color,
        linewidth,
        linestyle,
        alpha,
        label: None,
        zorder: Some(zorder),
        dash_pattern: None,
        dash_offset: None,
    }
}

pub(crate) fn make_arrow(
    tip: (f64, f64),
    tail: (f64, f64),
    color: Color,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
) -> PatchSpec {
    PatchSpec::Arrow {
        x: tip.0,
        y: tip.1,
        xytext: [tail.0, tail.1],
        text: None,
        color,
        linewidth,
        head_length,
        head_width,
        font_size: None,
        clip_text: None,
        clip_ha: None,
        clip_va: None,
        clip_pad_pt: None,
        zorder: None,
        clip_rotation_deg: None,
        clip_bold: false,
        clip_italic: false,
        clip_linespacing: None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_annotation(
    text: String,
    pos: (f64, f64),
    color: Color,
    font_size: f64,
    align: TextAlign,
    valign: TextVAlign,
    font_weight: FontWeight,
    in_axes_fraction: bool,
) -> AnnotationSpec {
    AnnotationSpec {
        text,
        x: pos.0,
        y: pos.1,
        color: Some(color),
        font_size: Some(font_size),
        align,
        valign,
        font_weight,
        linespacing: None,
        in_axes_fraction,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    }
}

#[inline]
pub(crate) fn with_halo(mut ann: AnnotationSpec, color: Color, width: f64) -> AnnotationSpec {
    ann.border_color = Some(color);
    ann.border_width = width;
    ann
}

pub(crate) fn make_badge_annotation(
    text: String,
    x_frac: f64,
    y_frac: f64,
    align: TextAlign,
    valign: TextVAlign,
    font_size: f64,
    theme: &Theme,
) -> AnnotationSpec {
    let mut ann = make_annotation(
        text,
        (x_frac, y_frac),
        theme.label_color,
        font_size,
        align,
        valign,
        FontWeight::Normal,
        true,
    );
    ann.linespacing = Some(1.3);
    ann.bbox_facecolor = Some(theme.legend_facecolor.with_alpha(0.90));
    ann.bbox_edgecolor = Some(theme.legend_edgecolor.with_alpha(0.75));
    ann.bbox_pad = 4.0;
    ann
}

// ---------------------------------------------------------------------------
// Numerical, Regression, Interpolation, Sorting & Formatting Helpers
// ---------------------------------------------------------------------------

/// Result of exact centered ordinary least squares regression $y = \text{slope}\cdot x + \text{intercept}$.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OlsFit {
    pub mean_x: f64,
    pub sxx: f64,
    pub slope: f64,
    pub intercept: f64,
    pub sse: f64,
    pub r_squared: f64,
}

/// Exact centered OLS linear regression on finite paired slices `(xs, ys)`.
/// Returns `None` when fewer than 2 points are given or `sxx <= 1e-24`.
pub(crate) fn ols_linear_fit(xs: &[f64], ys: &[f64]) -> Option<OlsFit> {
    let n = xs.len();
    if n < 2 || ys.len() != n {
        return None;
    }
    let nf = n as f64;
    let mean_x = xs.iter().sum::<f64>() / nf;
    let mean_y = ys.iter().sum::<f64>() / nf;

    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mean_x;
        let dy = y - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if !sxx.is_finite() || sxx <= 1e-24 {
        return None;
    }

    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    let mut sse = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let resid = y - (slope * x + intercept);
        sse += resid * resid;
    }
    let r_squared = if syy <= 1e-30 {
        if sse <= 1e-30 { 1.0 } else { 0.0 }
    } else {
        (1.0 - sse / syy).clamp(0.0, 1.0)
    };

    Some(OlsFit {
        mean_x,
        sxx,
        slope,
        intercept,
        sse,
        r_squared,
    })
}

/// Interpolate `(x, y)` along a polyline segment given cumulative arc-length array `cum`
/// and local arc-length query `s` in `[0.0, cum[n - 1]]`.
pub(crate) fn interp_polyline(seg_x: &[f64], seg_y: &[f64], cum: &[f64], s: f64) -> (f64, f64) {
    let n = seg_x.len();
    if n == 0 || seg_y.len() != n || cum.len() != n {
        return (f64::NAN, f64::NAN);
    }
    if n == 1 || s <= 0.0 || cum[n - 1] <= 0.0 {
        return (seg_x[0], seg_y[0]);
    }
    if s >= cum[n - 1] {
        return (seg_x[n - 1], seg_y[n - 1]);
    }
    let hi = cum.partition_point(|&v| v <= s).min(n - 1);
    let lo = hi.saturating_sub(1);
    let span = cum[hi] - cum[lo];
    let t = if span > 1e-15 {
        ((s - cum[lo]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (
        seg_x[lo] + t * (seg_x[hi] - seg_x[lo]),
        seg_y[lo] + t * (seg_y[hi] - seg_y[lo]),
    )
}

/// Compute finite `(xmin, xmax, ymin, ymax)` across paired `(xs, ys)` slices.
pub(crate) fn finite_bounds_xy(xs: &[f64], ys: &[f64]) -> Option<(f64, f64, f64, f64)> {
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if x.is_finite() && y.is_finite() {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    (xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite())
        .then_some((xmin, xmax, ymin, ymax))
}

/// Split paired `(xs, ys)` slices into contiguous index ranges where both coordinates are finite.
pub(crate) fn finite_runs_xy(xs: &[f64], ys: &[f64]) -> Vec<Range<usize>> {
    let n = xs.len().min(ys.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        while i < n && !(xs[i].is_finite() && ys[i].is_finite()) {
            i += 1;
        }
        let start = i;
        while i < n && xs[i].is_finite() && ys[i].is_finite() {
            i += 1;
        }
        if i > start {
            runs.push(start..i);
        }
    }
    runs
}

/// Return indices of finite elements in `xs`, sorted by ascending value (ties broken by index).
pub(crate) fn sort_finite_indices_asc(xs: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..xs.len()).filter(|&i| xs[i].is_finite()).collect();
    idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]).then_with(|| a.cmp(&b)));
    idx
}

pub(crate) fn effective_x_bounds(ax: &AxesSpec, data_xmin: f64, data_xmax: f64) -> (f64, f64) {
    if let Some((x0, x1)) = ax.config.xlim
        && x0.is_finite()
        && x1.is_finite()
    {
        return (x0.min(x1), x0.max(x1));
    }
    (data_xmin.min(data_xmax), data_xmin.max(data_xmax))
}

/// Compute the median of a slice by sorting it in place.
pub(crate) fn median_in_place(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    Some(if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    })
}

/// Format a floating-point number cleanly, stripping redundant trailing zeros and `-0`.
pub(crate) fn format_trimmed(val: f64, decimals: usize) -> String {
    if !val.is_finite() {
        return "NaN".to_string();
    }
    let s = format!("{val:.decimals$}");
    if decimals == 0 {
        return if s == "-0" { "0".to_string() } else { s };
    }
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
pub(crate) fn test_axes() -> AxesSpec {
    AxesSpec::new(
        0,
        crate::spec::GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    )
}
