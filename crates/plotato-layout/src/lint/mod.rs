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

mod axes;
mod figure;
mod series;

use figure::check_figure_with_layout;
use series::is_risky_rainbow_colormap;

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

#[cfg(test)]
mod tests;
