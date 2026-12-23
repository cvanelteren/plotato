//! Pure-Rust publication quality & accessibility linter for Plotato figures.
//!
//! Operates directly on [`FigureSpec`] + solved [`LayoutResult`] so Rust, Python,
//! C99 FFI, Julia, and WASM share a single deterministic implementation with zero
//! divergence.

use std::collections::{HashMap, HashSet};

use plotato_core::{
    AnnotationSpec, AxesProjection, AxesSpec, FigureSpec, GuideSpec, GuideTarget, LegendLocation,
    SeriesSpec, ShareMode, TickLoc, scale_normalize,
};
use plotato_style::{
    Color, CvdType, FontWeight, HatchPattern, JournalPreset, LineStyle, MM_PER_INCH, MarkerShape,
    TextAlign, perceptual_delta_e, simulate_cvd_rgb, wcag_contrast_ratio,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::{
    AxesLayout, LayoutError, LayoutResult, PositionedText, Rect, TwinAxisLayout,
    measure_text_for_mode, solve_layout,
};

/// Default CIEDE2000 threshold ($\Delta E^*_{00}$) for categorical CVD separation.
pub const DEFAULT_MIN_CVD_DELTA_E: f64 = 12.0;

/// Default WCAG 2.1 minimum contrast ratio for graphical/axis text elements.
pub const DEFAULT_MIN_CONTRAST: f64 = 3.0;

/// Default minimum readable font size in points when no journal is specified.
pub const DEFAULT_MIN_FONT_PT: f64 = 5.0;

/// Errors returned when [`CheckOptions`] are invalid or figure layout fails.
#[derive(Debug, Error)]
pub enum LintError {
    #[error("unknown journal preset {0:?}")]
    UnknownJournal(String),
    #[error("invalid check option: {0}")]
    InvalidOption(String),
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
}

/// Configuration controlling publication linting and CVD accessibility checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckOptions {
    /// Optional target journal name (e.g. `"nature"`, `"science"`, `"pnas"`, `"cell"`,
    /// `"ieee"`, `"aps"`, `"lancet"`, `"nejm"`, `"elsevier"`, `"agu"`).
    pub journal: Option<String>,
    /// Whether to run CVD palette conflict and rainbow colormap checks (default `true`).
    pub cvd: bool,
    /// CVD simulation severity in `[0.0, 1.0]` (default `1.0` = full dichromacy).
    pub cvd_severity: f64,
    /// Optional minimum font size threshold in points (defaults to journal minimum or `5.0 pt`).
    pub min_font_pt: Option<f64>,
    /// Minimum WCAG 2.1 contrast ratio for text elements (default `3.0`).
    pub min_contrast: f64,
    /// Minimum CIEDE2000 $\Delta E^*_{00}$ required between categorical series colors under CVD (default `12.0`).
    pub min_cvd_delta_e: f64,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            journal: None,
            cvd: true,
            cvd_severity: 1.0,
            min_font_pt: None,
            min_contrast: DEFAULT_MIN_CONTRAST,
            min_cvd_delta_e: DEFAULT_MIN_CVD_DELTA_E,
        }
    }
}

/// Severity level of a publication lint finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckSeverity {
    Error,
    Warning,
    Info,
}

impl CheckSeverity {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Info => "info",
        }
    }
}

/// Single actionable diagnostic emitted by the publication linter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckFinding {
    pub code: String,
    pub severity: CheckSeverity,
    pub category: String,
    pub message: String,
    pub axes_index: Option<usize>,
    pub suggestion: Option<String>,
    pub details: Value,
}

/// Structured publication & accessibility report for a Plotato figure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckReport {
    pub ok: bool,
    pub score: u8,
    pub error_count: usize,
    pub warning_count: usize,
    pub info_count: usize,
    pub journal: Option<String>,
    pub findings: Vec<CheckFinding>,
    pub summary: Value,
}

impl CheckReport {
    /// Serialize this report to compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serialize this report to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

#[derive(Debug, Clone)]
struct JournalLintSpec {
    canonical_name: String,
    display_name: String,
    col1_mm: f64,
    col15_mm: Option<f64>,
    col2_mm: f64,
    min_font_pt: f64,
}

fn resolve_journal_spec(name: &str) -> Option<JournalLintSpec> {
    if let Some(preset) = JournalPreset::from_name(name) {
        let min_font_pt = match preset.name.as_str() {
            "nature" | "cell" => 5.0,
            _ => 6.0,
        };
        return Some(JournalLintSpec {
            canonical_name: preset.name,
            display_name: preset.display_name,
            col1_mm: preset.col1_mm,
            col15_mm: preset.col15_mm,
            col2_mm: preset.col2_mm,
            min_font_pt,
        });
    }
    let key = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match key.as_str() {
        "elsevier" => Some(JournalLintSpec {
            canonical_name: "elsevier".to_string(),
            display_name: "Elsevier".to_string(),
            col1_mm: 90.0,
            col15_mm: Some(140.0),
            col2_mm: 190.0,
            min_font_pt: 6.0,
        }),
        "agu" => Some(JournalLintSpec {
            canonical_name: "agu".to_string(),
            display_name: "AGU".to_string(),
            col1_mm: 95.0,
            col15_mm: None,
            col2_mm: 190.0,
            min_font_pt: 6.0,
        }),
        _ => None,
    }
}

fn validate_options(opts: &CheckOptions) -> Result<Option<JournalLintSpec>, LintError> {
    if !opts.cvd_severity.is_finite() || !(0.0..=1.0).contains(&opts.cvd_severity) {
        return Err(LintError::InvalidOption(format!(
            "cvd_severity must be finite and in [0.0, 1.0], got {}",
            opts.cvd_severity
        )));
    }
    if let Some(mf) = opts.min_font_pt
        && (!mf.is_finite() || mf <= 0.0)
    {
        return Err(LintError::InvalidOption(format!(
            "min_font_pt must be finite and > 0.0, got {mf}"
        )));
    }
    if !opts.min_contrast.is_finite() || opts.min_contrast < 1.0 {
        return Err(LintError::InvalidOption(format!(
            "min_contrast must be finite and >= 1.0, got {}",
            opts.min_contrast
        )));
    }
    if !opts.min_cvd_delta_e.is_finite() || opts.min_cvd_delta_e <= 0.0 {
        return Err(LintError::InvalidOption(format!(
            "min_cvd_delta_e must be finite and > 0.0, got {}",
            opts.min_cvd_delta_e
        )));
    }
    let journal_spec = if let Some(ref jname) = opts.journal {
        let trimmed = jname.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(resolve_journal_spec(trimmed).ok_or_else(|| {
                LintError::UnknownJournal(format!(
                    "{trimmed} (supported: nature, science, pnas, cell, ieee, aps, lancet, nejm, elsevier, agu)"
                ))
            })?)
        }
    } else {
        None
    };
    Ok(journal_spec)
}

/// Lint a [`FigureSpec`] with default [`CheckOptions`].
pub fn check_figure(spec: &FigureSpec) -> CheckReport {
    check_figure_or_error(spec, &CheckOptions::default())
}

/// Lint a [`FigureSpec`] with explicit [`CheckOptions`], converting any validation or layout
/// error into an error finding on the returned [`CheckReport`].
pub fn check_figure_or_error(spec: &FigureSpec, opts: &CheckOptions) -> CheckReport {
    check_figure_with(spec, opts).unwrap_or_else(|err| {
        let finding = CheckFinding {
            code: "check_error".to_string(),
            severity: CheckSeverity::Error,
            category: "layout".to_string(),
            message: err.to_string(),
            axes_index: None,
            suggestion: Some(
                "Verify check options, figure grid dimensions, and data ranges.".to_string(),
            ),
            details: json!({ "error": err.to_string() }),
        };
        CheckReport {
            ok: false,
            score: 0,
            error_count: 1,
            warning_count: 0,
            info_count: 0,
            journal: opts.journal.clone(),
            findings: vec![finding],
            summary: json!({ "status": "errors" }),
        }
    })
}

/// Lint a [`FigureSpec`] with explicit [`CheckOptions`], validating options and solving layout.
pub fn check_figure_with(spec: &FigureSpec, opts: &CheckOptions) -> Result<CheckReport, LintError> {
    let journal_spec = validate_options(opts)?;
    let layout = solve_layout(spec)?;
    Ok(check_figure_with_layout(
        spec,
        &layout,
        opts,
        journal_spec.as_ref(),
    ))
}

#[inline]
fn color_rgb8(c: Color) -> [u8; 3] {
    let [r, g, b, _] = c.to_rgba8();
    [r, g, b]
}

#[inline]
fn composite_over(fg: Color, bg: [u8; 3]) -> [u8; 3] {
    let a = fg.a.clamp(0.0, 1.0) as f64;
    let inv = 1.0 - a;
    let fr = fg.r.clamp(0.0, 1.0) as f64 * 255.0;
    let fg_g = fg.g.clamp(0.0, 1.0) as f64 * 255.0;
    let fb = fg.b.clamp(0.0, 1.0) as f64 * 255.0;
    [
        (a * fr + inv * bg[0] as f64).round().clamp(0.0, 255.0) as u8,
        (a * fg_g + inv * bg[1] as f64).round().clamp(0.0, 255.0) as u8,
        (a * fb + inv * bg[2] as f64).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn rgb_hex(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

#[inline]
fn rect_intersection_area(a: Rect, b: Rect) -> f64 {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    w * h
}

fn positioned_text_bbox(
    pt: &PositionedText,
    font_stack: &str,
    mode: plotato_core::TextMode,
) -> Rect {
    let bold = matches!(pt.weight, FontWeight::Bold);
    let (tw, th) = measure_text_for_mode(&pt.text, pt.font_size, bold, font_stack, mode);
    let (lx0, lx1) = match pt.align {
        TextAlign::Left => (0.0, tw),
        TextAlign::Center => (-0.5 * tw, 0.5 * tw),
        TextAlign::Right => (-tw, 0.0),
    };
    let ly0 = -0.5 * th;
    let ly1 = 0.5 * th;

    if pt.rotation_deg.abs() <= 1e-6 {
        return Rect::new(pt.x + lx0, pt.y + ly0, tw, th);
    }

    let (sin_r, cos_r) = pt.rotation_deg.to_radians().sin_cos();
    let corners = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (cx, cy) in corners {
        let rx = pt.x + cx * cos_r - cy * sin_r;
        let ry = pt.y + cx * sin_r + cy * cos_r;
        min_x = min_x.min(rx);
        max_x = max_x.max(rx);
        min_y = min_y.min(ry);
        max_y = max_y.max(ry);
    }
    Rect::new(
        min_x,
        min_y,
        (max_x - min_x).max(0.0),
        (max_y - min_y).max(0.0),
    )
}

fn rect_canvas_escape(rect: Rect, fig_w: f64, fig_h: f64) -> f64 {
    let left = (-rect.x).max(0.0);
    let top = (-rect.y).max(0.0);
    let right = (rect.right() - fig_w).max(0.0);
    let bottom = (rect.bottom() - fig_h).max(0.0);
    left.max(top).max(right).max(bottom)
}

#[derive(Debug, Clone)]
struct SeriesColorItem {
    name: String,
    rgb: [u8; 3],
    linestyle: Option<LineStyle>,
    marker: Option<MarkerShape>,
    hatch: Option<HatchPattern>,
    is_pie_slice: bool,
}

fn extract_axes_series_colors(
    ax: &AxesSpec,
    bg_rgb: [u8; 3],
    theme: &plotato_style::Theme,
) -> Vec<SeriesColorItem> {
    let mut out = Vec::new();
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    for (idx, series) in ax.series.iter().enumerate() {
        let label_or_idx = series
            .label()
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("series[{idx}]"));
        match series {
            SeriesSpec::Line {
                color,
                linestyle,
                marker,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: Some(*linestyle),
                        marker: (*marker != MarkerShape::None).then_some(*marker),
                        hatch: None,
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::Scatter {
                color,
                c_values,
                marker,
                alpha,
                ..
            } => {
                if c_values.is_none() && *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: (*marker != MarkerShape::None).then_some(*marker),
                        hatch: None,
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::Bar {
                color,
                hatch,
                alpha,
                ..
            }
            | SeriesSpec::Histogram {
                color,
                hatch,
                alpha,
                ..
            }
            | SeriesSpec::BoxPlot {
                color,
                hatch,
                alpha,
                ..
            }
            | SeriesSpec::FillBetween {
                color,
                hatch,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: (!hatch.is_none()).then_some(*hatch),
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::ViolinPlot { color, alpha, .. }
            | SeriesSpec::Quiver { color, alpha, .. }
            | SeriesSpec::Line3D { color, alpha, .. }
            | SeriesSpec::Barbs { color, alpha, .. } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: None,
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::ErrorBar {
                color,
                marker,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: Some(LineStyle::Solid),
                        marker: (*marker != MarkerShape::None).then_some(*marker),
                        hatch: None,
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::Scatter3D {
                color,
                c_values,
                alpha,
                ..
            } => {
                if c_values.is_none() && *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: Some(MarkerShape::Circle),
                        hatch: None,
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::Stem {
                line_color, alpha, ..
            } => {
                if *alpha > 0.05 && line_color.a > 0.05 {
                    let c = Color::rgba(
                        line_color.r,
                        line_color.g,
                        line_color.b,
                        line_color.a * (*alpha),
                    );
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: None,
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::StreamPlot {
                color: Some(color),
                colormap: None,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: None,
                        is_pie_slice: false,
                    });
                }
            }
            SeriesSpec::Pie {
                values,
                labels,
                colors,
                alpha,
                ..
            } => {
                if *alpha > 0.05 {
                    for (si, _) in values.iter().enumerate() {
                        let base_c = colors
                            .get(si)
                            .copied()
                            .unwrap_or_else(|| cycle.color_at(si));
                        let name = labels
                            .get(si)
                            .filter(|s| !s.trim().is_empty())
                            .cloned()
                            .unwrap_or_else(|| format!("slice[{si}]"));
                        let c = Color::rgba(base_c.r, base_c.g, base_c.b, base_c.a * (*alpha));
                        out.push(SeriesColorItem {
                            name,
                            rgb: composite_over(c, bg_rgb),
                            linestyle: None,
                            marker: None,
                            hatch: None,
                            is_pie_slice: true,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn has_redundant_encoding(a: &SeriesColorItem, b: &SeriesColorItem) -> bool {
    if let (Some(la), Some(lb)) = (a.linestyle, b.linestyle)
        && la != lb
    {
        return true;
    }
    if a.marker != b.marker {
        return true;
    }
    if let (Some(ha), Some(hb)) = (a.hatch, b.hatch)
        && ha != hb
    {
        return true;
    }
    false
}

fn finite_min_max(values: &[f64]) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        Some((lo, hi))
    } else {
        None
    }
}

fn find_edge_bin(edges: &[f64], coord: f64) -> Option<usize> {
    if edges.len() < 2 || !coord.is_finite() {
        return None;
    }
    for idx in 0..(edges.len() - 1) {
        let a = edges[idx];
        let b = edges[idx + 1];
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let lo = a.min(b);
        let hi = a.max(b);
        if coord >= lo && coord <= hi {
            return Some(idx);
        }
    }
    None
}

/// Resolve the actual rendered background RGB behind an annotation.
///
/// Respects explicit `bbox_facecolor` first, then samples the underlying 2D cell fill color
/// for data-coordinate annotations placed inside an `Image`, `QuadMesh`, or `GeoRaster`
/// (e.g. `ax.heatmap(..., annot=True)`), falling back to `ax_bg`.
fn resolve_annotation_backdrop(
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    ann: &AnnotationSpec,
    ax_bg: [u8; 3],
) -> [u8; 3] {
    if let Some(c) = ann.bbox_facecolor {
        return composite_over(c, ax_bg);
    }
    if ann.in_axes_fraction || !ann.x.is_finite() || !ann.y.is_finite() {
        return ax_bg;
    }

    for series in ax_spec.series.iter().rev() {
        match series {
            SeriesSpec::Image {
                data,
                nrows,
                ncols,
                extent,
                colormap,
                vmin,
                vmax,
                origin_lower,
                alpha,
                ..
            } => {
                if *nrows == 0 || *ncols == 0 || *alpha <= 0.05 || data.len() != nrows * ncols {
                    continue;
                }
                let [x0, x1, y0, y1] =
                    extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
                let (xmin, xmax) = (x0.min(x1), x0.max(x1));
                let (ymin, ymax) = (y0.min(y1), y0.max(y1));
                if ann.x < xmin || ann.x > xmax || ann.y < ymin || ann.y > ymax {
                    continue;
                }
                if (x1 - x0).abs() <= 1e-12 || (y1 - y0).abs() <= 1e-12 {
                    continue;
                }
                let fx = ((ann.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
                let fy = ((ann.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
                let c =
                    ((fx * *ncols as f64).floor() as isize).clamp(0, *ncols as isize - 1) as usize;
                let r_raw =
                    ((fy * *nrows as f64).floor() as isize).clamp(0, *nrows as isize - 1) as usize;
                let r = if *origin_lower {
                    r_raw
                } else {
                    *nrows - 1 - r_raw
                };
                let val = data[r * *ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let (auto_lo, auto_hi) = finite_min_max(data).unwrap_or((0.0, 1.0));
                let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
                let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
                let t = ax_spec.config.color_norm.normalize(val, lo, hi);
                if let Ok(cmap) = spec.resolve_colormap(colormap) {
                    let sample = cmap.sample(t);
                    let eff = Color::rgba(sample.r, sample.g, sample.b, sample.a * (*alpha));
                    return composite_over(eff, ax_bg);
                }
            }
            SeriesSpec::QuadMesh {
                x_edges,
                y_edges,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                if *nrows == 0 || *ncols == 0 || *alpha <= 0.05 || z.len() != nrows * ncols {
                    continue;
                }
                let Some(c) = find_edge_bin(x_edges, ann.x) else {
                    continue;
                };
                let Some(r) = find_edge_bin(y_edges, ann.y) else {
                    continue;
                };
                if r >= *nrows || c >= *ncols {
                    continue;
                }
                let val = z[r * *ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let (auto_lo, auto_hi) = finite_min_max(z).unwrap_or((0.0, 1.0));
                let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
                let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
                let t = ax_spec.config.color_norm.normalize(val, lo, hi);
                if let Ok(cmap) = spec.resolve_colormap(colormap) {
                    let sample = cmap.sample(t);
                    let eff = Color::rgba(sample.r, sample.g, sample.b, sample.a * (*alpha));
                    return composite_over(eff, ax_bg);
                }
            }
            SeriesSpec::GeoRaster {
                values,
                rgba,
                nrows,
                ncols,
                x_bounds,
                y_bounds,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                if *nrows == 0 || *ncols == 0 || *alpha <= 0.05 {
                    continue;
                }
                let (xmin, xmax) = (x_bounds.0.min(x_bounds.1), x_bounds.0.max(x_bounds.1));
                let (ymin, ymax) = (y_bounds.0.min(y_bounds.1), y_bounds.0.max(y_bounds.1));
                if ann.x < xmin || ann.x > xmax || ann.y < ymin || ann.y > ymax {
                    continue;
                }
                if (xmax - xmin) <= 1e-12 || (ymax - ymin) <= 1e-12 {
                    continue;
                }
                let fx = ((ann.x - xmin) / (xmax - xmin)).clamp(0.0, 1.0);
                let fy = ((ymax - ann.y) / (ymax - ymin)).clamp(0.0, 1.0);
                let c =
                    ((fx * *ncols as f64).floor() as isize).clamp(0, *ncols as isize - 1) as usize;
                let r =
                    ((fy * *nrows as f64).floor() as isize).clamp(0, *nrows as isize - 1) as usize;
                if let Some(buf) = rgba
                    && buf.len() == nrows * ncols * 4
                {
                    let base = (r * *ncols + c) * 4;
                    let col = Color::from_rgba8(
                        buf[base],
                        buf[base + 1],
                        buf[base + 2],
                        ((buf[base + 3] as f32) * (*alpha)).round() as u8,
                    );
                    if col.a > 0.05 {
                        return composite_over(col, ax_bg);
                    }
                } else if values.len() == nrows * ncols {
                    let val = values[r * *ncols + c];
                    if val.is_finite()
                        && let Ok(cmap) = spec.resolve_colormap(colormap)
                    {
                        let (auto_lo, auto_hi) = finite_min_max(values).unwrap_or((0.0, 1.0));
                        let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
                        let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
                        let t = ax_spec.config.color_norm.normalize(val, lo, hi);
                        let sample = cmap.sample(t);
                        let eff = Color::rgba(sample.r, sample.g, sample.b, sample.a * (*alpha));
                        return composite_over(eff, ax_bg);
                    }
                }
            }
            _ => {}
        }
    }
    ax_bg
}

fn is_risky_rainbow_colormap(name: &str) -> bool {
    let mut base = name.trim();
    loop {
        if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
            base = b;
        } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
            base = b;
        } else {
            break;
        }
    }
    matches!(
        base.to_ascii_lowercase().as_str(),
        "jet"
            | "rainbow"
            | "hsv"
            | "spectral"
            | "gist_rainbow"
            | "nipy_spectral"
            | "prism"
            | "gist_ncar"
            | "flag"
            | "brg"
            | "rdylgn"
            | "gnylrd"
    )
}

fn extract_series_colormaps(ax: &AxesSpec) -> Vec<String> {
    let mut out = Vec::new();
    for series in &ax.series {
        match series {
            SeriesSpec::Image { colormap, .. }
            | SeriesSpec::GeoRaster { colormap, .. }
            | SeriesSpec::QuadMesh { colormap, .. }
            | SeriesSpec::Contour { colormap, .. }
            | SeriesSpec::Surface3D { colormap, .. }
            | SeriesSpec::HexBin { colormap, .. }
            | SeriesSpec::TriColor { colormap, .. }
            | SeriesSpec::TriContour { colormap, .. } => {
                if !colormap.trim().is_empty() {
                    out.push(colormap.clone());
                }
            }
            SeriesSpec::Scatter {
                c_values: Some(_),
                colormap: Some(cm),
                ..
            }
            | SeriesSpec::Scatter3D {
                c_values: Some(_),
                colormap: Some(cm),
                ..
            }
            | SeriesSpec::StreamPlot {
                colormap: Some(cm), ..
            } => {
                if !cm.trim().is_empty() {
                    out.push(cm.clone());
                }
            }
            _ => {}
        }
    }
    out
}

fn axes_has_legend_or_colorbar(spec: &FigureSpec, ax: &AxesSpec) -> (bool, bool) {
    let mut has_legend = false;
    let mut has_colorbar = false;
    for g in &spec.guides {
        let (target, is_leg) = match g {
            GuideSpec::Legend { target, .. } => (target, true),
            GuideSpec::Colorbar { target, .. } => (target, false),
        };
        let matches = match target {
            GuideTarget::Axes(id) => *id == ax.id,
            GuideTarget::Figure => true,
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => {
                ax.cell.row >= *row_start
                    && ax.cell.row <= *row_end
                    && ax.cell.col >= *col_start
                    && ax.cell.col <= *col_end
            }
        };
        if matches {
            if is_leg {
                has_legend = true;
            } else {
                has_colorbar = true;
            }
        }
    }
    (has_legend, has_colorbar)
}

fn check_font(
    findings: &mut Vec<CheckFinding>,
    min_font_pt: f64,
    fs: f64,
    element: String,
    axes_index: Option<usize>,
) {
    if fs.is_finite() && fs < min_font_pt - 1e-6 {
        findings.push(CheckFinding {
            code: "font_too_small".to_string(),
            severity: CheckSeverity::Warning,
            category: "typography".to_string(),
            message: format!(
                "{element} font size ({fs:.1} pt) is below the minimum {min_font_pt:.1} pt."
            ),
            axes_index,
            suggestion: Some(format!(
                "Increase {element} font size to at least {min_font_pt:.1} pt."
            )),
            details: json!({
                "element": element,
                "font_size_pt": (fs * 100.0).round() / 100.0,
                "min_font_pt": min_font_pt,
            }),
        });
    }
}

fn check_contrast(
    findings: &mut Vec<CheckFinding>,
    min_contrast: f64,
    fg_color: Color,
    bg_rgb: [u8; 3],
    element: String,
    axes_index: Option<usize>,
) {
    if fg_color.a < 0.01 {
        return;
    }
    let fg_rgb = composite_over(fg_color, bg_rgb);
    let ratio = wcag_contrast_ratio(fg_rgb, bg_rgb);
    if ratio < min_contrast {
        let severity = if ratio < 2.0 {
            CheckSeverity::Error
        } else {
            CheckSeverity::Warning
        };
        findings.push(CheckFinding {
            code: "low_text_contrast".to_string(),
            severity,
            category: "accessibility".to_string(),
            message: format!(
                "{element} has low WCAG 2.1 contrast ratio ({ratio:.2}:1 < {:.1}:1) for {} on {}.",
                min_contrast,
                rgb_hex(fg_rgb),
                rgb_hex(bg_rgb)
            ),
            axes_index,
            suggestion: Some(
                "Darken text color on light backgrounds (or lighten text on dark backgrounds) to meet WCAG contrast guidelines."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "contrast_ratio": (ratio * 100.0).round() / 100.0,
                "min_contrast": min_contrast,
                "fg_hex": rgb_hex(fg_rgb),
                "bg_hex": rgb_hex(bg_rgb),
            }),
        });
    }
}

fn check_clip(
    findings: &mut Vec<CheckFinding>,
    fig_w: f64,
    fig_h: f64,
    rect: Rect,
    element: String,
    axes_index: Option<usize>,
    is_plot_box: bool,
) {
    if fig_w <= 0.0 || fig_h <= 0.0 {
        return;
    }
    let escape = rect_canvas_escape(rect, fig_w, fig_h);
    if escape > 2.5 {
        let severity = if is_plot_box || escape > 8.0 {
            CheckSeverity::Error
        } else {
            CheckSeverity::Warning
        };
        findings.push(CheckFinding {
            code: "canvas_clipping".to_string(),
            severity,
            category: "layout".to_string(),
            message: format!(
                "{element} extends {escape:.1} pt outside the figure canvas ({fig_w:.1}x{fig_h:.1} pt)."
            ),
            axes_index,
            suggestion: Some(
                "Increase figure size, shorten text, or adjust outer padding so all elements fit inside the canvas."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "escape_pt": (escape * 10.0).round() / 10.0,
                "rect": { "x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height },
                "canvas": { "width_pt": fig_w, "height_pt": fig_h },
            }),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn lint_twin_axes(
    spec: &FigureSpec,
    twin_spec: &AxesSpec,
    twin_layout: Option<&TwinAxisLayout>,
    host_ax_idx: usize,
    host_bg: [u8; 3],
    fig_bg: [u8; 3],
    fig_w: f64,
    fig_h: f64,
    min_font_pt: f64,
    font_stack: &str,
    opts: &CheckOptions,
    theme: &plotato_style::Theme,
    prefix: &str,
    flagged_cmaps: &mut HashSet<(Option<usize>, String)>,
    total_series: &mut usize,
    findings: &mut Vec<CheckFinding>,
) {
    *total_series += twin_spec.series.len();
    let mode = spec.text_mode;
    let ax_bg = twin_spec
        .config
        .facecolor
        .map(|c| composite_over(c, host_bg))
        .unwrap_or(host_bg);

    if let Some(tl) = twin_layout
        && let Some(ref lbl) = tl.label
    {
        let el = format!("{prefix}.label");
        check_font(
            findings,
            min_font_pt,
            lbl.font_size,
            el.clone(),
            Some(host_ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            lbl.color,
            fig_bg,
            el.clone(),
            Some(host_ax_idx),
        );
        check_clip(
            findings,
            fig_w,
            fig_h,
            positioned_text_bbox(lbl, font_stack, mode),
            el,
            Some(host_ax_idx),
            false,
        );
    }

    for (ai, ann) in twin_spec.annotations.iter().enumerate() {
        if ann.text.trim().is_empty() {
            continue;
        }
        let el = format!("{prefix}.annotation[{ai}]");
        let fs = ann.font_size.unwrap_or(theme.font_size);
        check_font(findings, min_font_pt, fs, el.clone(), Some(host_ax_idx));
        let fg = ann.color.unwrap_or(theme.label_color);
        let bg = resolve_annotation_backdrop(spec, twin_spec, ann, ax_bg);
        check_contrast(findings, opts.min_contrast, fg, bg, el, Some(host_ax_idx));
    }

    if opts.cvd {
        let items = extract_axes_series_colors(twin_spec, ax_bg, theme);
        for i in 0..items.len() {
            for j in (i + 1)..items.len() {
                if has_redundant_encoding(&items[i], &items[j]) {
                    continue;
                }
                let normal_de = perceptual_delta_e(items[i].rgb, items[j].rgb);
                if normal_de < opts.min_cvd_delta_e {
                    continue;
                }
                let mut failing_cvds: Vec<&'static str> = Vec::new();
                let mut per_cvd = serde_json::Map::new();
                let mut min_sim_de = f64::INFINITY;
                for &cvd in CvdType::dichromatic() {
                    let sa = simulate_cvd_rgb(items[i].rgb, cvd, opts.cvd_severity);
                    let sb = simulate_cvd_rgb(items[j].rgb, cvd, opts.cvd_severity);
                    let sim_de = perceptual_delta_e(sa, sb);
                    per_cvd.insert(
                        cvd.as_str().to_string(),
                        json!((sim_de * 100.0).round() / 100.0),
                    );
                    if sim_de < opts.min_cvd_delta_e {
                        failing_cvds.push(cvd.as_str());
                        min_sim_de = min_sim_de.min(sim_de);
                    }
                }
                if !failing_cvds.is_empty() {
                    findings.push(CheckFinding {
                        code: "cvd_palette_conflict".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix}: {:?} ({}) and {:?} ({}) are distinguishable in normal vision (ΔE*00={normal_de:.1}) but collapse under {} (min ΔE*00={min_sim_de:.1} < {:.1}).",
                            items[i].name,
                            rgb_hex(items[i].rgb),
                            items[j].name,
                            rgb_hex(items[j].rgb),
                            failing_cvds.join(", "),
                            opts.min_cvd_delta_e
                        ),
                        axes_index: Some(host_ax_idx),
                        suggestion: Some(
                            "Use a colorblind-safe palette (e.g., Okabe-Ito or Plotato's default 'colorblind' cycle) or add distinct linestyles/markers."
                                .to_string(),
                        ),
                        details: json!({
                            "axes_scope": prefix,
                            "series_a": items[i].name,
                            "series_b": items[j].name,
                            "color_a": rgb_hex(items[i].rgb),
                            "color_b": rgb_hex(items[j].rgb),
                            "cvd_types": failing_cvds,
                            "normal_delta_e": (normal_de * 100.0).round() / 100.0,
                            "min_simulated_delta_e": (min_sim_de * 100.0).round() / 100.0,
                            "per_cvd_delta_e": per_cvd,
                        }),
                    });
                }
            }
        }
        for cmap in extract_series_colormaps(twin_spec) {
            if is_risky_rainbow_colormap(&cmap) {
                let key = (
                    Some(host_ax_idx),
                    format!("{prefix}:{}", cmap.to_ascii_lowercase()),
                );
                if flagged_cmaps.insert(key) {
                    findings.push(CheckFinding {
                        code: "cvd_colormap_risk".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix} uses non-colorblind-safe rainbow/red-green colormap {cmap:?}."
                        ),
                        axes_index: Some(host_ax_idx),
                        suggestion: Some(
                            "Replace with a perceptually uniform, CVD-safe colormap such as 'Viridis', 'Cividis', 'Batlow', or 'Plasma'."
                                .to_string(),
                        ),
                        details: json!({ "axes_scope": prefix, "colormap": cmap }),
                    });
                }
            }
        }
    }

    // Recurse if a twin hosts nested twins, panels, or insets
    if let Some(ref tx) = twin_spec.twin_x {
        lint_twin_axes(
            spec,
            tx,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_x"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    if let Some(ref ty) = twin_spec.twin_y {
        lint_twin_axes(
            spec,
            ty,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_y"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (ti, et) in twin_spec.extra_twins.iter().enumerate() {
        lint_twin_axes(
            spec,
            et,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.extra_twin[{ti}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (pi, panel) in twin_spec.panels.iter().enumerate() {
        lint_twin_axes(
            spec,
            &panel.axes,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.panel[{pi}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (ii, inset) in twin_spec.insets.iter().enumerate() {
        lint_twin_axes(
            spec,
            &inset.axes,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.inset[{ii}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn lint_axes_node(
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    ax_l: &AxesLayout,
    ax_idx: usize,
    prefix: &str,
    is_top_level: bool,
    fig_bg: [u8; 3],
    fig_w: f64,
    fig_h: f64,
    min_font_pt: f64,
    font_stack: &str,
    opts: &CheckOptions,
    theme: &plotato_style::Theme,
    has_span_x: bool,
    has_span_y: bool,
    cols_with_xlabel: &HashSet<usize>,
    rows_with_ylabel: &HashSet<usize>,
    flagged_cmaps: &mut HashSet<(Option<usize>, String)>,
    total_series: &mut usize,
    findings: &mut Vec<CheckFinding>,
) {
    let mode = spec.text_mode;
    *total_series += ax_spec.series.len();

    let ax_bg = composite_over(
        ax_spec.config.facecolor.unwrap_or(theme.axes_facecolor),
        fig_bg,
    );

    // Rule 8: plot_box canvas clipping
    check_clip(
        findings,
        fig_w,
        fig_h,
        ax_l.plot_box,
        format!("{prefix}.plot_box"),
        Some(ax_idx),
        true,
    );

    // Rule 3, 4, 8 on title / extra_titles / abc / xlabel / ylabel
    if let Some(ref title) = ax_l.title {
        let el = format!("{prefix}.title");
        check_font(
            findings,
            min_font_pt,
            title.font_size,
            el.clone(),
            Some(ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            title.color,
            fig_bg,
            el.clone(),
            Some(ax_idx),
        );
        check_clip(
            findings,
            fig_w,
            fig_h,
            positioned_text_bbox(title, font_stack, mode),
            el,
            Some(ax_idx),
            false,
        );
    }
    for (ti, extra) in ax_l.extra_titles.iter().enumerate() {
        let el = format!("{prefix}.extra_title[{ti}]");
        check_font(
            findings,
            min_font_pt,
            extra.font_size,
            el.clone(),
            Some(ax_idx),
        );
        let bg = if extra.y >= ax_l.plot_box.y && extra.y <= ax_l.plot_box.bottom() {
            ax_bg
        } else {
            fig_bg
        };
        check_contrast(
            findings,
            opts.min_contrast,
            extra.color,
            bg,
            el.clone(),
            Some(ax_idx),
        );
        check_clip(
            findings,
            fig_w,
            fig_h,
            positioned_text_bbox(extra, font_stack, mode),
            el,
            Some(ax_idx),
            false,
        );
    }
    if let Some(ref abc) = ax_l.abc_label {
        let el = format!("{prefix}.abc");
        check_font(
            findings,
            min_font_pt,
            abc.font_size,
            el.clone(),
            Some(ax_idx),
        );
        let bg = if abc.y >= ax_l.plot_box.y && abc.y <= ax_l.plot_box.bottom() {
            ax_bg
        } else {
            fig_bg
        };
        check_contrast(
            findings,
            opts.min_contrast,
            abc.color,
            bg,
            el.clone(),
            Some(ax_idx),
        );
        check_clip(
            findings,
            fig_w,
            fig_h,
            positioned_text_bbox(abc, font_stack, mode),
            el,
            Some(ax_idx),
            false,
        );
    }
    if let Some(ref xl) = ax_l.xlabel {
        let el = format!("{prefix}.xlabel");
        check_font(
            findings,
            min_font_pt,
            xl.font_size,
            el.clone(),
            Some(ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            xl.color,
            fig_bg,
            el.clone(),
            Some(ax_idx),
        );
        check_clip(
            findings,
            fig_w,
            fig_h,
            positioned_text_bbox(xl, font_stack, mode),
            el,
            Some(ax_idx),
            false,
        );
    }
    if let Some(ref yl) = ax_l.ylabel {
        let el = format!("{prefix}.ylabel");
        check_font(
            findings,
            min_font_pt,
            yl.font_size,
            el.clone(),
            Some(ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            yl.color,
            fig_bg,
            el.clone(),
            Some(ax_idx),
        );
        check_clip(
            findings,
            fig_w,
            fig_h,
            positioned_text_bbox(yl, font_stack, mode),
            el,
            Some(ax_idx),
            false,
        );
    }

    // Tick label font sizes & contrast (only when ticks are shown and non-empty)
    let tick_fs_x = ax_l.tick_label_size_x.unwrap_or(theme.tick_label_size);
    let tick_fs_y = ax_l.tick_label_size_y.unwrap_or(theme.tick_label_size);
    let x_ticks_visible = ax_l.show_x_ticklabels
        && ax_l.xtick_label_loc != Some(TickLoc::Neither)
        && !ax_l.x_ticks.major.is_empty();
    let y_ticks_visible = ax_l.show_y_ticklabels
        && ax_l.ytick_label_loc != Some(TickLoc::Neither)
        && !ax_l.y_ticks.major.is_empty();

    if x_ticks_visible {
        check_font(
            findings,
            min_font_pt,
            tick_fs_x,
            format!("{prefix}.xtick_labels"),
            Some(ax_idx),
        );
        let fg = ax_spec
            .config
            .tick_label_color_x
            .or(ax_spec.config.x_color)
            .unwrap_or(theme.tick_color);
        check_contrast(
            findings,
            opts.min_contrast,
            fg,
            fig_bg,
            format!("{prefix}.xtick_labels"),
            Some(ax_idx),
        );
    }
    if y_ticks_visible {
        check_font(
            findings,
            min_font_pt,
            tick_fs_y,
            format!("{prefix}.ytick_labels"),
            Some(ax_idx),
        );
        let fg = ax_spec
            .config
            .tick_label_color_y
            .or(ax_spec.config.y_color)
            .unwrap_or(theme.tick_color);
        check_contrast(
            findings,
            opts.min_contrast,
            fg,
            fig_bg,
            format!("{prefix}.ytick_labels"),
            Some(ax_idx),
        );
    }

    // Annotations font size & contrast (resolved against actual cell fill for 2D heatmaps/rasters)
    for (ai, ann) in ax_spec.annotations.iter().enumerate() {
        if ann.text.trim().is_empty() {
            continue;
        }
        let el = format!("{prefix}.annotation[{ai}]");
        let fs = ann.font_size.unwrap_or(theme.font_size);
        check_font(findings, min_font_pt, fs, el.clone(), Some(ax_idx));
        let fg = ann.color.unwrap_or(theme.label_color);
        let bg = resolve_annotation_backdrop(spec, ax_spec, ann, ax_bg);
        check_contrast(findings, opts.min_contrast, fg, bg, el, Some(ax_idx));
    }

    // --- Rule 1: CVD palette conflicts ---
    if opts.cvd {
        let items = extract_axes_series_colors(ax_spec, ax_bg, theme);
        for i in 0..items.len() {
            for j in (i + 1)..items.len() {
                if has_redundant_encoding(&items[i], &items[j]) {
                    continue;
                }
                let normal_de = perceptual_delta_e(items[i].rgb, items[j].rgb);
                if normal_de < opts.min_cvd_delta_e {
                    continue;
                }
                let mut failing_cvds: Vec<&'static str> = Vec::new();
                let mut per_cvd = serde_json::Map::new();
                let mut min_sim_de = f64::INFINITY;
                for &cvd in CvdType::dichromatic() {
                    let sa = simulate_cvd_rgb(items[i].rgb, cvd, opts.cvd_severity);
                    let sb = simulate_cvd_rgb(items[j].rgb, cvd, opts.cvd_severity);
                    let sim_de = perceptual_delta_e(sa, sb);
                    per_cvd.insert(
                        cvd.as_str().to_string(),
                        json!((sim_de * 100.0).round() / 100.0),
                    );
                    if sim_de < opts.min_cvd_delta_e {
                        failing_cvds.push(cvd.as_str());
                        min_sim_de = min_sim_de.min(sim_de);
                    }
                }
                if !failing_cvds.is_empty() {
                    findings.push(CheckFinding {
                        code: "cvd_palette_conflict".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix}: {:?} ({}) and {:?} ({}) are distinguishable in normal vision (ΔE*00={normal_de:.1}) but collapse under {} (min ΔE*00={min_sim_de:.1} < {:.1}).",
                            items[i].name,
                            rgb_hex(items[i].rgb),
                            items[j].name,
                            rgb_hex(items[j].rgb),
                            failing_cvds.join(", "),
                            opts.min_cvd_delta_e
                        ),
                        axes_index: Some(ax_idx),
                        suggestion: Some(
                            "Use a colorblind-safe palette (e.g., Okabe-Ito or Plotato's default 'colorblind' cycle) or add distinct linestyles/markers."
                                .to_string(),
                        ),
                        details: json!({
                            "axes_scope": prefix,
                            "series_a": items[i].name,
                            "series_b": items[j].name,
                            "color_a": rgb_hex(items[i].rgb),
                            "color_b": rgb_hex(items[j].rgb),
                            "cvd_types": failing_cvds,
                            "normal_delta_e": (normal_de * 100.0).round() / 100.0,
                            "min_simulated_delta_e": (min_sim_de * 100.0).round() / 100.0,
                            "per_cvd_delta_e": per_cvd,
                        }),
                    });
                }
            }
        }

        // --- Rule 2: CVD colormap risk ---
        for cmap in extract_series_colormaps(ax_spec) {
            if is_risky_rainbow_colormap(&cmap) {
                let key = (
                    Some(ax_idx),
                    format!("{prefix}:{}", cmap.to_ascii_lowercase()),
                );
                if flagged_cmaps.insert(key) {
                    findings.push(CheckFinding {
                        code: "cvd_colormap_risk".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix} uses non-colorblind-safe rainbow/red-green colormap {cmap:?}."
                        ),
                        axes_index: Some(ax_idx),
                        suggestion: Some(
                            "Replace with a perceptually uniform, CVD-safe colormap such as 'Viridis', 'Cividis', 'Batlow', or 'Plasma'."
                                .to_string(),
                        ),
                        details: json!({ "axes_scope": prefix, "colormap": cmap }),
                    });
                }
            }
        }
    }

    // --- Rule 6: Missing axis labels (top-level Cartesian data axes only) ---
    if is_top_level
        && matches!(ax_spec.projection, AxesProjection::Cartesian2D)
        && !ax_spec.series.is_empty()
    {
        let all_pie = ax_spec
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }));
        let spines = ax_spec.config.spines.unwrap_or(theme.axes_spines);
        let axis_off = (!spines.left && !spines.right && !spines.top && !spines.bottom)
            || (ax_spec.config.xtick_loc == Some(TickLoc::Neither)
                && ax_spec.config.ytick_loc == Some(TickLoc::Neither));

        if !all_pie && !axis_off {
            let has_x = ax_spec
                .config
                .xlabel
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                || ax_l.xlabel.is_some()
                || has_span_x
                || (spec.grid.share_x != ShareMode::None
                    && cols_with_xlabel.contains(&ax_spec.cell.col));
            let has_y = ax_spec
                .config
                .ylabel
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                || ax_l.ylabel.is_some()
                || has_span_y
                || (spec.grid.share_y != ShareMode::None
                    && rows_with_ylabel.contains(&ax_spec.cell.row));
            let mut missing = Vec::new();
            if !has_x {
                missing.push("xlabel");
            }
            if !has_y {
                missing.push("ylabel");
            }
            if !missing.is_empty() {
                findings.push(CheckFinding {
                    code: "missing_axis_labels".to_string(),
                    severity: CheckSeverity::Info,
                    category: "completeness".to_string(),
                    message: format!(
                        "Axes {ax_idx} has data series but is missing {}.",
                        missing.join(" and ")
                    ),
                    axes_index: Some(ax_idx),
                    suggestion: Some(
                        "Add descriptive axis labels with units (e.g. `ax.set_xlabel('Time (s)')`, `ax.set_ylabel('Signal (mV)')`)."
                            .to_string(),
                    ),
                    details: json!({ "missing": missing }),
                });
            }
        }
    }

    // --- Rule 7: Tick label overlap (rotation-aware for both X and Y) ---
    if x_ticks_visible && ax_l.x_ticks.major.len() >= 2 && ax_l.plot_box.width > 1.0 {
        let bold_x = matches!(ax_l.tick_label_weight_x, Some(FontWeight::Bold));
        let rot_rad = ax_l.tick_rotation_x.to_radians();
        let (sin_r, cos_r) = (rot_rad.sin().abs(), rot_rad.cos().abs());
        let mut positioned: Vec<(f64, f64, &str)> = Vec::new();
        for tick in &ax_l.x_ticks.major {
            if tick.label.trim().is_empty() {
                continue;
            }
            let mut frac = scale_normalize(
                tick.value,
                ax_l.x_bounds.0,
                ax_l.x_bounds.1,
                &ax_spec.config.xscale,
            );
            if !frac.is_finite() {
                continue;
            }
            if ax_spec.config.invert_x {
                frac = 1.0 - frac;
            }
            let px = ax_l.plot_box.x + frac * ax_l.plot_box.width;
            let (w_pt, h_pt) =
                measure_text_for_mode(&tick.label, tick_fs_x, bold_x, font_stack, mode);
            let eff_w = if ax_l.tick_rotation_x.abs() > 35.0 {
                (h_pt / sin_r.max(0.5)).min(w_pt * cos_r + h_pt * sin_r)
            } else {
                w_pt * cos_r + h_pt * sin_r
            };
            positioned.push((px, eff_w, &tick.label));
        }
        positioned.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut colliding_x = 0usize;
        for pair in positioned.windows(2) {
            let (px_a, w_a, _) = pair[0];
            let (px_b, w_b, _) = pair[1];
            if (px_a + 0.5 * w_a) > (px_b - 0.5 * w_b) - 0.5 {
                colliding_x += 1;
            }
        }
        if colliding_x > 0 {
            findings.push(CheckFinding {
                code: "tick_label_overlap".to_string(),
                severity: CheckSeverity::Warning,
                category: "layout".to_string(),
                message: format!(
                    "{prefix} has {colliding_x} overlapping adjacent x-tick label pair(s)."
                ),
                axes_index: Some(ax_idx),
                suggestion: Some(
                    "Reduce x-tick count, shorten tick formatting, rotate tick labels (`xrotation=45`), or widen the figure."
                        .to_string(),
                ),
                details: json!({
                    "axes_scope": prefix,
                    "axis": "x",
                    "colliding_pairs": colliding_x,
                    "tick_count": positioned.len(),
                }),
            });
        }
    }

    if y_ticks_visible && ax_l.y_ticks.major.len() >= 2 && ax_l.plot_box.height > 1.0 {
        let bold_y = matches!(ax_l.tick_label_weight_y, Some(FontWeight::Bold));
        let rot_rad = ax_l.tick_rotation_y.to_radians();
        let (sin_r, cos_r) = (rot_rad.sin().abs(), rot_rad.cos().abs());
        let mut positioned: Vec<(f64, f64, &str)> = Vec::new();
        for tick in &ax_l.y_ticks.major {
            if tick.label.trim().is_empty() {
                continue;
            }
            let mut frac = scale_normalize(
                tick.value,
                ax_l.y_bounds.0,
                ax_l.y_bounds.1,
                &ax_spec.config.yscale,
            );
            if !frac.is_finite() {
                continue;
            }
            if ax_spec.config.invert_y {
                frac = 1.0 - frac;
            }
            let py = ax_l.plot_box.bottom() - frac * ax_l.plot_box.height;
            let (w_pt, h_pt) =
                measure_text_for_mode(&tick.label, tick_fs_y, bold_y, font_stack, mode);
            let eff_h = w_pt * sin_r + h_pt * cos_r;
            positioned.push((py, eff_h, &tick.label));
        }
        positioned.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut colliding_y = 0usize;
        for pair in positioned.windows(2) {
            let (py_a, h_a, _) = pair[0];
            let (py_b, h_b, _) = pair[1];
            if (py_a + 0.5 * h_a) > (py_b - 0.5 * h_b) - 0.5 {
                colliding_y += 1;
            }
        }
        if colliding_y > 0 {
            findings.push(CheckFinding {
                code: "tick_label_overlap".to_string(),
                severity: CheckSeverity::Warning,
                category: "layout".to_string(),
                message: format!(
                    "{prefix} has {colliding_y} overlapping adjacent y-tick label pair(s)."
                ),
                axes_index: Some(ax_idx),
                suggestion: Some(
                    "Reduce y-tick count, adjust y-tick rotation, or increase figure height."
                        .to_string(),
                ),
                details: json!({
                    "axes_scope": prefix,
                    "axis": "y",
                    "colliding_pairs": colliding_y,
                    "tick_count": positioned.len(),
                }),
            });
        }
    }

    // --- Rule 10 (part A): Missing legend when multiple labeled distinct-color series exist ---
    if is_top_level {
        let (has_legend, has_colorbar) = axes_has_legend_or_colorbar(spec, ax_spec);
        if !has_legend && !has_colorbar {
            let mut distinct_labeled_colors: Vec<[u8; 3]> = Vec::new();
            let mut labeled_count = 0usize;
            for item in extract_axes_series_colors(ax_spec, ax_bg, theme) {
                if item.is_pie_slice {
                    continue;
                }
                if !item.name.starts_with("series[")
                    && !item.name.starts_with("slice[")
                    && !item.name.starts_with('_')
                {
                    labeled_count += 1;
                    if !distinct_labeled_colors.contains(&item.rgb) {
                        distinct_labeled_colors.push(item.rgb);
                    }
                }
            }
            if labeled_count >= 2 && distinct_labeled_colors.len() >= 2 {
                findings.push(CheckFinding {
                    code: "legend_duplicate_or_unlabeled".to_string(),
                    severity: CheckSeverity::Info,
                    category: "completeness".to_string(),
                    message: format!(
                        "Axes {ax_idx} plots {labeled_count} labeled series with {} distinct colors but has no legend.",
                        distinct_labeled_colors.len()
                    ),
                    axes_index: Some(ax_idx),
                    suggestion: Some(
                        "Call `ax.legend()` or `fig.legend()` to identify each series.".to_string(),
                    ),
                    details: json!({
                        "reason": "missing_legend",
                        "labeled_series_count": labeled_count,
                        "distinct_color_count": distinct_labeled_colors.len(),
                    }),
                });
            }
        }
    }

    // --- Recursively lint nested twins, panels, and insets ---
    if let Some(ref tx) = ax_spec.twin_x {
        lint_twin_axes(
            spec,
            tx,
            ax_l.twin_x.as_deref(),
            ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_x"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    if let Some(ref ty) = ax_spec.twin_y {
        lint_twin_axes(
            spec,
            ty,
            ax_l.twin_y.as_deref(),
            ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_y"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (ti, twin) in ax_spec.extra_twins.iter().enumerate() {
        let tl = ax_l.extra_twins.iter().find(|t| t.axes_id == twin.id);
        lint_twin_axes(
            spec,
            twin,
            tl,
            ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.extra_twin[{ti}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (pi, panel) in ax_spec.panels.iter().enumerate() {
        if let Some(pl) = ax_l.panels.iter().find(|p| p.axes.axes_id == panel.axes.id) {
            lint_axes_node(
                spec,
                &panel.axes,
                &pl.axes,
                ax_idx,
                &format!("{prefix}.panel[{pi}]"),
                false,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                has_span_x,
                has_span_y,
                cols_with_xlabel,
                rows_with_ylabel,
                flagged_cmaps,
                total_series,
                findings,
            );
        } else {
            lint_twin_axes(
                spec,
                &panel.axes,
                None,
                ax_idx,
                ax_bg,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                &format!("{prefix}.panel[{pi}]"),
                flagged_cmaps,
                total_series,
                findings,
            );
        }
    }
    for (ii, inset) in ax_spec.insets.iter().enumerate() {
        if let Some(il) = ax_l.insets.iter().find(|i| i.axes.axes_id == inset.axes.id) {
            lint_axes_node(
                spec,
                &inset.axes,
                &il.axes,
                ax_idx,
                &format!("{prefix}.inset[{ii}]"),
                false,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                has_span_x,
                has_span_y,
                cols_with_xlabel,
                rows_with_ylabel,
                flagged_cmaps,
                total_series,
                findings,
            );
        } else {
            lint_twin_axes(
                spec,
                &inset.axes,
                None,
                ax_idx,
                ax_bg,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                &format!("{prefix}.inset[{ii}]"),
                flagged_cmaps,
                total_series,
                findings,
            );
        }
    }
}

fn check_figure_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    opts: &CheckOptions,
    journal_spec: Option<&JournalLintSpec>,
) -> CheckReport {
    let mut findings: Vec<CheckFinding> = Vec::new();
    let theme = &layout.theme;
    let font_stack = theme.font_families.join(", ");
    let mode = spec.text_mode;
    let fig_w = layout.figure_width_pt;
    let fig_h = layout.figure_height_pt;

    let min_font_pt = opts
        .min_font_pt
        .unwrap_or_else(|| journal_spec.map_or(DEFAULT_MIN_FONT_PT, |j| j.min_font_pt));

    let fig_bg = if theme.figure_facecolor.a < 0.05 {
        [255, 255, 255]
    } else {
        color_rgb8(theme.figure_facecolor)
    };

    let axes_by_id: HashMap<usize, (usize, &AxesSpec)> = spec
        .axes
        .iter()
        .enumerate()
        .map(|(idx, ax)| (ax.id, (idx, ax)))
        .collect();

    // --- Rule 5: Journal width mismatch ---
    let fig_width_mm = fig_w / 72.0 * MM_PER_INCH;
    let fig_height_mm = fig_h / 72.0 * MM_PER_INCH;
    if let Some(j) = journal_spec {
        let tol_mm = 3.0;
        let mut allowed = vec![j.col1_mm, j.col2_mm];
        if let Some(c15) = j.col15_mm {
            allowed.push(c15);
        }
        allowed.sort_by(|a, b| a.total_cmp(b));
        let matches_col = allowed.iter().any(|&w| (fig_width_mm - w).abs() <= tol_mm);
        if fig_width_mm > j.col2_mm + tol_mm {
            findings.push(CheckFinding {
                code: "journal_width_mismatch".to_string(),
                severity: CheckSeverity::Warning,
                category: "journal".to_string(),
                message: format!(
                    "Figure width ({fig_width_mm:.1} mm) exceeds {} maximum 2-column width ({:.1} mm).",
                    j.display_name, j.col2_mm
                ),
                axes_index: None,
                suggestion: Some(format!(
                    "Apply the journal preset (e.g. `fig.apply_journal({:?}, columns=2)`) or reduce figure width to <= {:.1} mm.",
                    j.canonical_name, j.col2_mm
                )),
                details: json!({
                    "journal": j.canonical_name,
                    "width_mm": (fig_width_mm * 10.0).round() / 10.0,
                    "allowed_widths_mm": allowed,
                    "max_width_mm": j.col2_mm,
                }),
            });
        } else if !matches_col {
            findings.push(CheckFinding {
                code: "journal_width_mismatch".to_string(),
                severity: CheckSeverity::Warning,
                category: "journal".to_string(),
                message: format!(
                    "Figure width ({fig_width_mm:.1} mm) does not match standard {} column widths ({:?} mm).",
                    j.display_name, allowed
                ),
                axes_index: None,
                suggestion: Some(format!(
                    "Use `fig.apply_journal({:?}, columns=1)` ({:.1} mm) or `columns=2` ({:.1} mm).",
                    j.canonical_name, j.col1_mm, j.col2_mm
                )),
                details: json!({
                    "journal": j.canonical_name,
                    "width_mm": (fig_width_mm * 10.0).round() / 10.0,
                    "allowed_widths_mm": allowed,
                }),
            });
        }
    }

    // --- Figure-level text: suptitle & span labels ---
    if let Some(ref sup) = layout.suptitle {
        check_font(
            &mut findings,
            min_font_pt,
            sup.font_size,
            "suptitle".to_string(),
            None,
        );
        check_contrast(
            &mut findings,
            opts.min_contrast,
            sup.color,
            fig_bg,
            "suptitle".to_string(),
            None,
        );
        let bbox = positioned_text_bbox(sup, &font_stack, mode);
        check_clip(
            &mut findings,
            fig_w,
            fig_h,
            bbox,
            "suptitle".to_string(),
            None,
            false,
        );
    }
    let has_span_x = layout
        .span_labels
        .iter()
        .any(|s| s.rotation_deg.abs() < 45.0 && !s.text.trim().is_empty());
    let has_span_y = layout
        .span_labels
        .iter()
        .any(|s| s.rotation_deg.abs() >= 45.0 && !s.text.trim().is_empty());
    for (idx, span) in layout.span_labels.iter().enumerate() {
        let name = format!("span_label[{idx}]");
        check_font(
            &mut findings,
            min_font_pt,
            span.font_size,
            name.clone(),
            None,
        );
        check_contrast(
            &mut findings,
            opts.min_contrast,
            span.color,
            fig_bg,
            name.clone(),
            None,
        );
        let bbox = positioned_text_bbox(span, &font_stack, mode);
        check_clip(&mut findings, fig_w, fig_h, bbox, name, None, false);
    }

    // Track per-column/per-row explicit labels for shared grids
    let mut cols_with_xlabel: HashSet<usize> = HashSet::new();
    let mut rows_with_ylabel: HashSet<usize> = HashSet::new();
    for ax in &spec.axes {
        if ax
            .config
            .xlabel
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            for c in ax.cell.col..(ax.cell.col + ax.cell.colspan) {
                cols_with_xlabel.insert(c);
            }
        }
        if ax
            .config
            .ylabel
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            for r in ax.cell.row..(ax.cell.row + ax.cell.rowspan) {
                rows_with_ylabel.insert(r);
            }
        }
    }

    let mut flagged_cmaps: HashSet<(Option<usize>, String)> = HashSet::new();
    let mut total_series = 0usize;

    // --- Per-axes checks (recursive across twins, panels, and insets) ---
    for ax_l in &layout.axes {
        let Some(&(ax_idx, ax_spec)) = axes_by_id.get(&ax_l.axes_id) else {
            continue;
        };
        lint_axes_node(
            spec,
            ax_spec,
            ax_l,
            ax_idx,
            &format!("axes[{ax_idx}]"),
            true,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            &font_stack,
            opts,
            theme,
            has_span_x,
            has_span_y,
            &cols_with_xlabel,
            &rows_with_ylabel,
            &mut flagged_cmaps,
            &mut total_series,
            &mut findings,
        );
    }

    // --- Colorbar guides (colormap risk, font size, contrast, canvas clipping) ---
    let mut cb_is_inset: Vec<bool> = Vec::new();
    for g in &spec.guides {
        if let GuideSpec::Colorbar {
            target,
            colormap,
            inset,
            ..
        } = g
        {
            cb_is_inset.push(inset.is_some());
            if opts.cvd && is_risky_rainbow_colormap(colormap) {
                let ax_idx = match target {
                    GuideTarget::Axes(id) => axes_by_id.get(id).map(|&(idx, _)| idx),
                    _ => None,
                };
                let key = (ax_idx, colormap.to_ascii_lowercase());
                if flagged_cmaps.insert(key) {
                    findings.push(CheckFinding {
                        code: "cvd_colormap_risk".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "Colorbar uses non-colorblind-safe rainbow/red-green colormap {colormap:?}."
                        ),
                        axes_index: ax_idx,
                        suggestion: Some(
                            "Replace with a perceptually uniform, CVD-safe colormap such as 'Viridis', 'Cividis', 'Batlow', or 'Plasma'."
                                .to_string(),
                        ),
                        details: json!({ "colormap": colormap }),
                    });
                }
            }
        }
    }

    for (idx, cb) in layout.colorbars.iter().enumerate() {
        let cb_rect = cb.frame_rect.unwrap_or(cb.bar_rect);
        check_clip(
            &mut findings,
            fig_w,
            fig_h,
            cb_rect,
            format!("colorbar[{idx}]"),
            None,
            false,
        );
        let tick_fs = cb.tick_label_size.unwrap_or(theme.tick_label_size);
        if !cb.ticks.major.is_empty() {
            check_font(
                &mut findings,
                min_font_pt,
                tick_fs,
                format!("colorbar[{idx}].tick_labels"),
                None,
            );
            check_contrast(
                &mut findings,
                opts.min_contrast,
                theme.tick_color,
                fig_bg,
                format!("colorbar[{idx}].tick_labels"),
                None,
            );
        }
        if let Some(ref lbl) = cb.label {
            let el = format!("colorbar[{idx}].label");
            check_font(&mut findings, min_font_pt, lbl.font_size, el.clone(), None);
            check_contrast(
                &mut findings,
                opts.min_contrast,
                lbl.color,
                fig_bg,
                el.clone(),
                None,
            );
            check_clip(
                &mut findings,
                fig_w,
                fig_h,
                positioned_text_bbox(lbl, &font_stack, mode),
                el,
                None,
                false,
            );
        }
    }

    // --- Legend guides (font size, contrast, canvas clipping, duplicate entries) ---
    let mut legend_is_outer: Vec<bool> = Vec::new();
    let mut legend_host_bg: Vec<[u8; 3]> = Vec::new();
    for (g_idx, g) in spec.guides.iter().enumerate() {
        if let GuideSpec::Legend {
            target,
            loc,
            entries,
            ..
        } = g
        {
            let is_outer = matches!(
                loc,
                LegendLocation::OuterTop
                    | LegendLocation::OuterBottom
                    | LegendLocation::OuterLeft
                    | LegendLocation::OuterRight
            );
            legend_is_outer.push(is_outer);
            let host_bg = match target {
                GuideTarget::Axes(id) if !is_outer => axes_by_id
                    .get(id)
                    .map(|&(_, ax)| {
                        composite_over(ax.config.facecolor.unwrap_or(theme.axes_facecolor), fig_bg)
                    })
                    .unwrap_or(fig_bg),
                _ => fig_bg,
            };
            legend_host_bg.push(host_bg);

            // Rule 10 (part B): duplicate legend entry labels
            let mut seen = HashSet::new();
            let mut dupes = Vec::new();
            for entry in entries {
                if !entry.label.trim().is_empty() && !seen.insert(entry.label.as_str()) {
                    dupes.push(entry.label.clone());
                }
            }
            if !dupes.is_empty() {
                let ax_idx = match target {
                    GuideTarget::Axes(id) => axes_by_id.get(id).map(|&(idx, _)| idx),
                    _ => None,
                };
                findings.push(CheckFinding {
                    code: "legend_duplicate_or_unlabeled".to_string(),
                    severity: CheckSeverity::Info,
                    category: "completeness".to_string(),
                    message: format!(
                        "Legend[{g_idx}] contains duplicate label(s): {}.",
                        dupes.join(", ")
                    ),
                    axes_index: ax_idx,
                    suggestion: Some(
                        "Deduplicate legend labels or prefix auxiliary series labels with '_'."
                            .to_string(),
                    ),
                    details: json!({
                        "reason": "duplicate_labels",
                        "duplicates": dupes,
                    }),
                });
            }
        }
    }

    for (idx, leg) in layout.legends.iter().enumerate() {
        check_clip(
            &mut findings,
            fig_w,
            fig_h,
            leg.box_rect,
            format!("legend[{idx}]"),
            None,
            false,
        );
        let host_bg = legend_host_bg.get(idx).copied().unwrap_or(fig_bg);
        let leg_bg = if leg.frameon {
            let fc = Color::rgba(
                leg.facecolor.r,
                leg.facecolor.g,
                leg.facecolor.b,
                leg.facecolor.a * leg.framealpha,
            );
            composite_over(fc, host_bg)
        } else {
            host_bg
        };
        if !leg.items.is_empty() {
            check_font(
                &mut findings,
                min_font_pt,
                leg.fontsize,
                format!("legend[{idx}]"),
                None,
            );
            check_contrast(
                &mut findings,
                opts.min_contrast,
                theme.label_color,
                leg_bg,
                format!("legend[{idx}]"),
                None,
            );
            for item in &leg.items {
                if !item.entry.label.is_empty() {
                    let (lw, lh) = measure_text_for_mode(
                        &item.entry.label,
                        leg.fontsize,
                        false,
                        &font_stack,
                        mode,
                    );
                    let item_rect = Rect::new(item.label_x, item.label_y - 0.5 * lh, lw, lh);
                    if rect_canvas_escape(item_rect, fig_w, fig_h) > 2.5 {
                        check_clip(
                            &mut findings,
                            fig_w,
                            fig_h,
                            item_rect,
                            format!("legend[{idx}].item"),
                            None,
                            false,
                        );
                        break;
                    }
                }
            }
        }
        if let Some(ref lt) = leg.title {
            let el = format!("legend[{idx}].title");
            check_font(&mut findings, min_font_pt, lt.font_size, el.clone(), None);
            check_contrast(
                &mut findings,
                opts.min_contrast,
                lt.color,
                leg_bg,
                el.clone(),
                None,
            );
            check_clip(
                &mut findings,
                fig_w,
                fig_h,
                positioned_text_bbox(lt, &font_stack, mode),
                el,
                None,
                false,
            );
        }
    }

    // --- Rule 9: Panel & guide overlaps ---
    for i in 0..layout.axes.len() {
        for j in (i + 1)..layout.axes.len() {
            let area = rect_intersection_area(layout.axes[i].plot_box, layout.axes[j].plot_box);
            if area > 4.0 {
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "Subplot axes[{i}] and axes[{j}] plot areas overlap by {area:.1} pt²."
                    ),
                    axes_index: Some(i),
                    suggestion: Some(
                        "Increase subplot spacing (`wspace`/`hspace`) or figure size.".to_string(),
                    ),
                    details: json!({
                        "axes_indices": [i, j],
                        "overlap_area_pt2": (area * 10.0).round() / 10.0,
                    }),
                });
            }
        }
    }

    // Outer colorbars overlapping plot boxes
    for (ci, cb) in layout.colorbars.iter().enumerate() {
        if cb_is_inset.get(ci).copied().unwrap_or(false) {
            continue;
        }
        for (ai, ax_l) in layout.axes.iter().enumerate() {
            let area = rect_intersection_area(cb.bar_rect, ax_l.plot_box);
            if area > 4.0 {
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "Colorbar[{ci}] overlaps axes[{ai}] plot area by {area:.1} pt²."
                    ),
                    axes_index: Some(ai),
                    suggestion: Some(
                        "Increase figure width/height or colorbar padding.".to_string(),
                    ),
                    details: json!({
                        "elements": [format!("colorbar[{ci}]"), format!("axes[{ai}]")],
                        "overlap_area_pt2": (area * 10.0).round() / 10.0,
                    }),
                });
            }
        }
    }

    // Outer legends overlapping plot boxes
    for (li, leg) in layout.legends.iter().enumerate() {
        if !legend_is_outer.get(li).copied().unwrap_or(false) {
            continue;
        }
        for (ai, ax_l) in layout.axes.iter().enumerate() {
            let area = rect_intersection_area(leg.box_rect, ax_l.plot_box);
            if area > 4.0 {
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "Outer legend[{li}] overlaps axes[{ai}] plot area by {area:.1} pt²."
                    ),
                    axes_index: Some(ai),
                    suggestion: Some(
                        "Increase figure margins or reduce legend columns.".to_string(),
                    ),
                    details: json!({
                        "elements": [format!("legend[{li}]"), format!("axes[{ai}]")],
                        "overlap_area_pt2": (area * 10.0).round() / 10.0,
                    }),
                });
            }
        }
    }

    // Pairwise guide overlaps (legends & colorbars)
    let mut guide_rects: Vec<(String, Rect)> = Vec::new();
    for (li, leg) in layout.legends.iter().enumerate() {
        guide_rects.push((format!("legend[{li}]"), leg.box_rect));
    }
    for (ci, cb) in layout.colorbars.iter().enumerate() {
        guide_rects.push((
            format!("colorbar[{ci}]"),
            cb.frame_rect.unwrap_or(cb.bar_rect),
        ));
    }
    for i in 0..guide_rects.len() {
        for j in (i + 1)..guide_rects.len() {
            let area = rect_intersection_area(guide_rects[i].1, guide_rects[j].1);
            if area > 4.0 {
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "{} and {} overlap by {area:.1} pt².",
                        guide_rects[i].0, guide_rects[j].0
                    ),
                    axes_index: None,
                    suggestion: Some(
                        "Place legend and colorbar on different sides or adjust figure size."
                            .to_string(),
                    ),
                    details: json!({
                        "elements": [guide_rects[i].0, guide_rects[j].0],
                        "overlap_area_pt2": (area * 10.0).round() / 10.0,
                    }),
                });
            }
        }
    }

    // --- Tally severity counts & score ---
    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    for f in &findings {
        match f.severity {
            CheckSeverity::Error => error_count += 1,
            CheckSeverity::Warning => warning_count += 1,
            CheckSeverity::Info => info_count += 1,
        }
    }
    let penalty = (error_count as i32) * 20 + (warning_count as i32) * 10 + (info_count as i32) * 3;
    let score = (100 - penalty).clamp(0, 100) as u8;
    let ok = error_count == 0;
    let status = if error_count > 0 {
        "errors"
    } else if warning_count > 0 {
        "warnings"
    } else {
        "ok"
    };

    let summary = json!({
        "status": status,
        "figure_width_pt": (layout.figure_width_pt * 100.0).round() / 100.0,
        "figure_height_pt": (layout.figure_height_pt * 100.0).round() / 100.0,
        "figure_width_mm": (fig_width_mm * 10.0).round() / 10.0,
        "figure_height_mm": (fig_height_mm * 10.0).round() / 10.0,
        "axes_count": layout.axes.len(),
        "series_count": total_series,
        "cvd_checked": opts.cvd,
        "cvd_severity": opts.cvd_severity,
        "min_font_pt_threshold": min_font_pt,
        "min_contrast_threshold": opts.min_contrast,
        "min_cvd_delta_e_threshold": opts.min_cvd_delta_e,
    });

    CheckReport {
        ok,
        score,
        error_count,
        warning_count,
        info_count,
        journal: journal_spec.map(|j| j.canonical_name.clone()),
        findings,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{AnnotationSpec, FigureSpec, Interpolation, SeriesSpec, StepMode};
    use plotato_style::{Color, JournalPreset, LineStyle, MarkerShape, TextAlign};

    fn make_line(color: Color, label: Option<&str>, ls: LineStyle) -> SeriesSpec {
        SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![0.0, 1.0, 0.5, 2.0],
            label: label.map(ToString::to_string),
            color,
            linewidth: 1.5,
            linestyle: ls,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        }
    }

    #[test]
    fn clean_okabe_ito_nature_figure_scores_100() {
        let mut fig = FigureSpec::subplots(1, 1);
        let nature = JournalPreset::nature();
        fig.theme = nature.to_theme();
        fig.size_in = Some((nature.width_in(1.0), nature.height_in(1.0, None)));
        fig.dpi = nature.dpi;

        let ax = &mut fig.axes[0];
        ax.series.push(make_line(
            Color::from_srgb_u8(0, 114, 178),
            Some("Control"),
            LineStyle::Solid,
        ));
        ax.series.push(make_line(
            Color::from_srgb_u8(230, 159, 0),
            Some("Treatment"),
            LineStyle::Solid,
        ));
        ax.config.title = Some("Response".to_string());
        ax.config.xlabel = Some("Time (s)".to_string());
        ax.config.ylabel = Some("Signal (mV)".to_string());
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

        let opts = CheckOptions {
            journal: Some("nature".to_string()),
            ..CheckOptions::default()
        };
        let report = check_figure_with(&fig, &opts).expect("check should succeed");
        assert!(report.ok, "expected ok, findings: {:?}", report.findings);
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
        assert_eq!(report.score, 100, "findings: {:?}", report.findings);
    }

    #[test]
    fn flags_cvd_red_green_and_skips_distinct_linestyle() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.xlabel = Some("X".to_string());
        fig.axes[0].config.ylabel = Some("Y".to_string());
        fig.axes[0].series.push(make_line(
            Color::from_srgb_u8(220, 30, 30),
            Some("Red"),
            LineStyle::Solid,
        ));
        fig.axes[0].series.push(make_line(
            Color::from_srgb_u8(30, 160, 40),
            Some("Green"),
            LineStyle::Solid,
        ));
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

        let report = check_figure(&fig);
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.code == "cvd_palette_conflict"),
            "expected cvd_palette_conflict, got {:?}",
            report.findings
        );

        // Changing second series linestyle differentiates redundantly -> clears CVD conflict
        if let SeriesSpec::Line { linestyle, .. } = &mut fig.axes[0].series[1] {
            *linestyle = LineStyle::Dashed;
        }
        let report_dashed = check_figure(&fig);
        assert!(
            !report_dashed
                .findings
                .iter()
                .any(|f| f.code == "cvd_palette_conflict"),
            "distinct linestyle should clear cvd_palette_conflict, got {:?}",
            report_dashed.findings
        );
    }

    #[test]
    fn flags_rainbow_colormap_low_contrast_small_font_and_journal_width() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((12.0, 4.0)); // ~304.8 mm >> Nature 183 mm
        fig.theme.font_size = 3.5;
        fig.theme.title_size = 3.5;
        fig.theme.title_color = Color::from_srgb_u8(230, 230, 230); // very low contrast on white
        fig.axes[0].config.title = Some("Tiny Pale Title".to_string());
        fig.axes[0].series.push(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 1.0, 0.0, 1.0]),
            colormap: "jet".to_string(),
            vmin: Some(0.0),
            vmax: Some(3.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        fig.axes[0].annotations.push(AnnotationSpec {
            text: "Tiny".to_string(),
            x: 0.5,
            y: 0.5,
            color: Some(Color::from_srgb_u8(240, 240, 240)),
            font_size: Some(3.0),
            align: TextAlign::Center,
            valign: plotato_style::TextVAlign::Center,
            font_weight: FontWeight::Normal,
            italic: false,
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
        });

        let opts = CheckOptions {
            journal: Some("nature".to_string()),
            ..CheckOptions::default()
        };
        let report = check_figure_with(&fig, &opts).unwrap();
        let codes: HashSet<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
        assert!(codes.contains("cvd_colormap_risk"), "codes={codes:?}");
        assert!(codes.contains("low_text_contrast"), "codes={codes:?}");
        assert!(codes.contains("font_too_small"), "codes={codes:?}");
        assert!(codes.contains("journal_width_mismatch"), "codes={codes:?}");
        assert!(codes.contains("missing_axis_labels"), "codes={codes:?}");
        assert!(!report.ok);
    }

    #[test]
    fn rejects_invalid_options() {
        let fig = FigureSpec::subplots(1, 1);
        assert!(
            check_figure_with(
                &fig,
                &CheckOptions {
                    journal: Some("not_a_journal".to_string()),
                    ..CheckOptions::default()
                }
            )
            .is_err()
        );
        assert!(
            check_figure_with(
                &fig,
                &CheckOptions {
                    cvd_severity: 1.5,
                    ..CheckOptions::default()
                }
            )
            .is_err()
        );
        assert!(
            check_figure_with(
                &fig,
                &CheckOptions {
                    cvd_severity: f64::NAN,
                    ..CheckOptions::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn heatmap_annotations_resolve_actual_cell_backdrop() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.xlabel = Some("Col".to_string());
        fig.axes[0].config.ylabel = Some("Row".to_string());
        fig.axes[0].series.push(SeriesSpec::Image {
            data: vec![0.0, 1.0, 1.0, 0.0],
            nrows: 2,
            ncols: 2,
            extent: Some([-0.5, 1.5, -0.5, 1.5]),
            colormap: "gray".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        // White text on black cell (0,0), black text on white cell (1,0) -> high contrast!
        for &(x, y, txt, col) in &[
            (0.0, 0.0, "0", Color::WHITE),
            (1.0, 0.0, "1", Color::BLACK),
            (0.0, 1.0, "1", Color::BLACK),
            (1.0, 1.0, "0", Color::WHITE),
        ] {
            fig.axes[0].annotations.push(AnnotationSpec {
                text: txt.to_string(),
                x,
                y,
                color: Some(col),
                font_size: Some(8.0),
                align: TextAlign::Center,
                valign: plotato_style::TextVAlign::Center,
                font_weight: FontWeight::Normal,
                italic: false,
                linespacing: None,
                in_axes_fraction: false,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
            });
        }
        let report = check_figure(&fig);
        assert!(
            !report
                .findings
                .iter()
                .any(|f| f.code == "low_text_contrast"),
            "heatmap white-on-black cell text should not trigger low_text_contrast: {:?}",
            report.findings
        );
    }

    #[test]
    fn nested_twin_panel_inset_rotated_y_pie_and_marker_differentiation() {
        use plotato_core::{GridCell, InsetSpec, PanelSpec, Side};

        // 1. Nested twin_x, panel, and inset are linted recursively
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.xlabel = Some("X".to_string());
        fig.axes[0].config.ylabel = Some("Y".to_string());
        fig.axes[0].series.push(make_line(
            Color::from_srgb_u8(0, 114, 178),
            Some("Main"),
            LineStyle::Solid,
        ));

        let make_bad_child = |id: usize| {
            let mut child = AxesSpec::new(
                id,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            child.series.push(make_line(
                Color::from_srgb_u8(220, 30, 30),
                Some("R"),
                LineStyle::Solid,
            ));
            child.series.push(make_line(
                Color::from_srgb_u8(30, 160, 40),
                Some("G"),
                LineStyle::Solid,
            ));
            child.annotations.push(AnnotationSpec {
                text: "Tiny".to_string(),
                x: 0.5,
                y: 0.5,
                color: Some(Color::WHITE),
                font_size: Some(2.0),
                align: TextAlign::Center,
                valign: plotato_style::TextVAlign::Center,
                font_weight: FontWeight::Normal,
                italic: false,
                linespacing: None,
                in_axes_fraction: true,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
            });
            child
        };

        fig.axes[0].twin_x = Some(Box::new(make_bad_child(10)));
        fig.axes[0].panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 72.0,
            pad_pt: 8.0,
            share: false,
            axes: Box::new(make_bad_child(11)),
        });
        fig.axes[0].insets.push(InsetSpec {
            bounds_frac: [0.1, 0.1, 0.3, 0.3],
            indicate_zoom: false,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(make_bad_child(12)),
        });

        let report = check_figure(&fig);
        let codes: HashSet<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
        assert!(codes.contains("cvd_palette_conflict"));
        assert!(codes.contains("font_too_small"));
        assert!(codes.contains("low_text_contrast"));
        assert_eq!(report.summary["series_count"], 7);

        // 2. Rotated 90-degree y-tick labels trigger tick_label_overlap
        let mut fig_y = FigureSpec::subplots(1, 1);
        fig_y.size_in = Some((4.0, 2.5));
        fig_y.axes[0].config.xlabel = Some("X".to_string());
        fig_y.axes[0].config.ylabel = Some("Y".to_string());
        fig_y.axes[0].config.tick_rotation_y = 90.0;
        let ys: Vec<f64> = (0..10).map(|i| i as f64).collect();
        fig_y.axes[0].config.yticks = Some(ys.clone());
        fig_y.axes[0].config.yticklabels =
            Some((0..10).map(|i| format!("Long label {i}")).collect());
        fig_y.axes[0].series.push(SeriesSpec::Line {
            x: ys.clone(),
            y: ys,
            label: None,
            color: Color::from_srgb_u8(0, 114, 178),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        assert!(
            check_figure(&fig_y)
                .findings
                .iter()
                .any(|f| f.code == "tick_label_overlap")
        );

        // 3. Directly labeled pie does NOT trigger legend_duplicate_or_unlabeled
        let mut fig_pie = FigureSpec::subplots(1, 1);
        fig_pie.axes[0].series.push(SeriesSpec::Pie {
            values: vec![1.0, 2.0, 3.0],
            labels: vec!["Apple".into(), "Berry".into(), "Cherry".into()],
            colors: vec![
                Color::from_srgb_u8(0, 114, 178),
                Color::from_srgb_u8(230, 159, 0),
                Color::from_srgb_u8(0, 158, 115),
            ],
            explode: vec![],
            start_angle_deg: 0.0,
            show_pct: false,
            alpha: 1.0,
            zorder: 1,
        });
        assert!(
            !check_figure(&fig_pie)
                .findings
                .iter()
                .any(|f| f.code == "legend_duplicate_or_unlabeled")
        );

        // 4. Marked line vs unmarked line clears cvd_palette_conflict
        let mut fig_mk = FigureSpec::subplots(1, 1);
        fig_mk.axes[0].config.xlabel = Some("X".to_string());
        fig_mk.axes[0].config.ylabel = Some("Y".to_string());
        let mut marked = make_line(
            Color::from_srgb_u8(220, 30, 30),
            Some("A"),
            LineStyle::Solid,
        );
        if let SeriesSpec::Line { marker, .. } = &mut marked {
            *marker = MarkerShape::Circle;
        }
        fig_mk.axes[0].series.push(marked);
        fig_mk.axes[0].series.push(make_line(
            Color::from_srgb_u8(30, 160, 40),
            Some("B"),
            LineStyle::Solid,
        ));
        fig_mk.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);
        assert!(
            !check_figure(&fig_mk)
                .findings
                .iter()
                .any(|f| f.code == "cvd_palette_conflict")
        );
    }
}
