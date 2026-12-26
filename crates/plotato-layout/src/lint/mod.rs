//! Pure-Rust publication quality & accessibility linter for Plotato figures.
//!
//! Operates directly on [`FigureSpec`] + solved [`LayoutResult`] so Rust, Python,
//! C99 FFI, Julia, and WASM share a single deterministic implementation with zero
//! divergence.

use std::collections::{HashMap, HashSet};
use std::fmt;

use plotato_core::{
    AnnotationSpec, AxesProjection, AxesSpec, FigureSpec, GuideSpec, GuideTarget, LegendLocation,
    SeriesSpec, ShareMode, TickLoc, scale_normalize,
};
use plotato_style::{
    Color, CvdType, FontWeight, HatchPattern, JournalPreset, LineStyle, MM_PER_INCH, MarkerShape,
    TextAlign, TextVAlign, perceptual_delta_e, simulate_cvd_rgb, wcag_contrast_ratio,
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

/// Default WCAG 2.1 minimum contrast ratio for data series against the axes background.
pub const DEFAULT_MIN_SERIES_CONTRAST: f64 = 1.5;

/// Default minimum readable font size in points when no journal is specified.
pub const DEFAULT_MIN_FONT_PT: f64 = 5.0;

fn default_min_series_contrast() -> f64 {
    DEFAULT_MIN_SERIES_CONTRAST
}

fn default_journal_min_font_pt() -> f64 {
    6.0
}

fn default_journal_min_dpi() -> f64 {
    300.0
}

fn default_journal_font_family() -> String {
    "sans-serif".to_string()
}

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

/// Physical dimension and typography specification for publication QA checks.
///
/// Built-in presets cover journals (`nature`, `science`, `pnas`, `cell`, `ieee`, `aps`,
/// `lancet`, `nejm`, `elsevier`, `agu`) and standard page/column targets (`a4`, `single_col`,
/// `double_col`). Callers may also construct a custom `JournalQaSpec` and pass it via
/// [`CheckOptions::journal_spec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JournalQaSpec {
    /// Canonical lowercase identifier (e.g. `"nature"`, `"a4"`, `"single_col"`, `"custom"`).
    pub name: String,
    /// Optional human-readable display name (defaults to `name` when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Single-column target width in millimeters.
    pub col1_mm: f64,
    /// Optional 1.5-column or content-area target width in millimeters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col15_mm: Option<f64>,
    /// Maximum / double-column target width in millimeters.
    pub col2_mm: f64,
    /// Optional maximum allowed figure height in millimeters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_height_mm: Option<f64>,
    /// Minimum readable font size in typographic points.
    #[serde(default = "default_journal_min_font_pt")]
    pub min_font_pt: f64,
    /// Recommended raster export DPI.
    #[serde(default = "default_journal_min_dpi")]
    pub min_dpi: f64,
    /// Preferred font family classification (`"sans-serif"` or `"serif"`).
    #[serde(default = "default_journal_font_family")]
    pub font_family: String,
}

impl JournalQaSpec {
    /// Return the human-readable display label for diagnostic messages.
    pub fn display_label(&self) -> &str {
        self.display_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.name)
    }

    /// Return sorted, deduplicated allowed column widths in millimeters.
    pub fn allowed_widths_mm(&self) -> Vec<f64> {
        let mut widths = vec![self.col1_mm];
        if let Some(c15) = self.col15_mm
            && widths.iter().all(|&w| (w - c15).abs() > 1e-6)
        {
            widths.push(c15);
        }
        if widths.iter().all(|&w| (w - self.col2_mm).abs() > 1e-6) {
            widths.push(self.col2_mm);
        }
        widths.sort_by(|a, b| a.total_cmp(b));
        widths
    }

    /// Validate that all numeric bounds in this preset are finite and consistent.
    pub fn validate(&self) -> Result<(), LintError> {
        if self.name.trim().is_empty() {
            return Err(LintError::InvalidOption(
                "journal_spec.name must be a non-empty string".to_string(),
            ));
        }
        if !self.col1_mm.is_finite() || self.col1_mm <= 0.0 {
            return Err(LintError::InvalidOption(format!(
                "journal_spec.col1_mm must be finite and > 0.0, got {}",
                self.col1_mm
            )));
        }
        if !self.col2_mm.is_finite() || self.col2_mm < self.col1_mm {
            return Err(LintError::InvalidOption(format!(
                "journal_spec.col2_mm must be finite and >= col1_mm ({}), got {}",
                self.col1_mm, self.col2_mm
            )));
        }
        if let Some(c15) = self.col15_mm
            && (!c15.is_finite() || c15 <= 0.0 || c15 > self.col2_mm)
        {
            return Err(LintError::InvalidOption(format!(
                "journal_spec.col15_mm must be finite and in (0, col2_mm], got {c15}"
            )));
        }
        if let Some(mh) = self.max_height_mm
            && (!mh.is_finite() || mh <= 0.0)
        {
            return Err(LintError::InvalidOption(format!(
                "journal_spec.max_height_mm must be finite and > 0.0, got {mh}"
            )));
        }
        if !self.min_font_pt.is_finite() || self.min_font_pt <= 0.0 {
            return Err(LintError::InvalidOption(format!(
                "journal_spec.min_font_pt must be finite and > 0.0, got {}",
                self.min_font_pt
            )));
        }
        if !self.min_dpi.is_finite() || self.min_dpi <= 0.0 {
            return Err(LintError::InvalidOption(format!(
                "journal_spec.min_dpi must be finite and > 0.0, got {}",
                self.min_dpi
            )));
        }
        Ok(())
    }
}

/// Configuration controlling publication linting and CVD accessibility checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckOptions {
    /// Optional target journal/page preset name (e.g. `"nature"`, `"science"`, `"pnas"`,
    /// `"cell"`, `"ieee"`, `"aps"`, `"lancet"`, `"nejm"`, `"elsevier"`, `"agu"`, `"a4"`,
    /// `"single_col"`, `"double_col"`).
    pub journal: Option<String>,
    /// Optional custom publication dimension and typography specification.
    /// Overrides `journal` when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal_spec: Option<JournalQaSpec>,
    /// When `true`, warnings also cause [`CheckReport::ok`] to be `false`.
    #[serde(default)]
    pub strict: bool,
    /// Whether to run CVD palette conflict and rainbow colormap checks (default `true`).
    pub cvd: bool,
    /// CVD simulation severity in `[0.0, 1.0]` (default `1.0` = full dichromacy).
    pub cvd_severity: f64,
    /// Optional minimum font size threshold in points (defaults to journal minimum or `5.0 pt`).
    pub min_font_pt: Option<f64>,
    /// Minimum WCAG 2.1 contrast ratio for text elements (default `3.0`).
    pub min_contrast: f64,
    /// Minimum WCAG 2.1 contrast ratio for data series vs axes background (default `1.5`).
    #[serde(default = "default_min_series_contrast")]
    pub min_series_contrast: f64,
    /// Minimum CIEDE2000 $\Delta E^*_{00}$ required between categorical series colors under CVD (default `12.0`).
    pub min_cvd_delta_e: f64,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            journal: None,
            journal_spec: None,
            strict: false,
            cvd: true,
            cvd_severity: 1.0,
            min_font_pt: None,
            min_contrast: DEFAULT_MIN_CONTRAST,
            min_series_contrast: DEFAULT_MIN_SERIES_CONTRAST,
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

/// Single actionable diagnostic emitted by the publication QA engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckFinding {
    pub code: String,
    pub severity: CheckSeverity,
    pub category: String,
    pub message: String,
    pub axes_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<Value>,
    pub suggestion: Option<String>,
    pub details: Value,
}

impl CheckFinding {
    /// Return the actionable fix hint for this issue (alias for [`Self::suggestion`]).
    #[inline]
    pub fn fix_hint(&self) -> Option<&str> {
        self.suggestion.as_deref()
    }
}

impl fmt::Display for CheckFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}:{}]",
            self.severity.as_str().to_ascii_uppercase(),
            self.code
        )?;
        if let Some(ax) = self.axes_index {
            write!(f, " (axes {ax})")?;
        }
        write!(f, " {}", self.message)?;
        if let Some(ref hint) = self.suggestion {
            write!(f, "\n  Fix: {hint}")?;
        }
        Ok(())
    }
}

/// Structured publication & accessibility QA report for a Plotato figure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckReport {
    pub ok: bool,
    #[serde(default)]
    pub strict: bool,
    pub score: u8,
    pub error_count: usize,
    pub warning_count: usize,
    pub info_count: usize,
    pub journal: Option<String>,
    pub findings: Vec<CheckFinding>,
    pub summary: Value,
}

impl CheckReport {
    /// Return all detected QA issues (alias for [`Self::findings`]).
    #[inline]
    pub fn issues(&self) -> &[CheckFinding] {
        &self.findings
    }

    /// Return all error-severity issues.
    pub fn errors(&self) -> Vec<&CheckFinding> {
        self.findings
            .iter()
            .filter(|f| f.severity == CheckSeverity::Error)
            .collect()
    }

    /// Return all warning-severity issues.
    pub fn warnings(&self) -> Vec<&CheckFinding> {
        self.findings
            .iter()
            .filter(|f| f.severity == CheckSeverity::Warning)
            .collect()
    }

    /// Return a crisp human-readable summary of the QA report.
    pub fn summary_text(&self) -> String {
        self.to_string()
    }

    /// Serialize this report to compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serialize this report to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

impl fmt::Display for CheckReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.ok { "PASS" } else { "FAIL" };
        write!(f, "Plotato QA Report: {status} (score={}/100", self.score)?;
        if self.strict {
            write!(f, ", strict=true")?;
        }
        if let Some(ref j) = self.journal {
            write!(f, ", journal={j}")?;
        }
        write!(
            f,
            ") - {} error(s), {} warning(s), {} info",
            self.error_count, self.warning_count, self.info_count
        )?;
        if self.findings.is_empty() {
            write!(f, "\n  No issues found.")
        } else {
            for item in &self.findings {
                write!(f, "\n  - {item}")?;
            }
            Ok(())
        }
    }
}

/// Alias for [`CheckOptions`] in publication QA contexts.
pub type QaOptions = CheckOptions;
/// Alias for [`CheckSeverity`] in publication QA contexts.
pub type QaSeverity = CheckSeverity;
/// Alias for [`CheckFinding`] in publication QA contexts.
pub type QaIssue = CheckFinding;
/// Alias for [`CheckReport`] in publication QA contexts.
pub type QaReport = CheckReport;

fn preset_to_qa_spec(preset: JournalPreset) -> JournalQaSpec {
    let (min_font_pt, max_height_mm) = match preset.name.as_str() {
        "nature" => (5.0, Some(247.0)),
        "cell" => (5.0, Some(230.0)),
        "science" => (6.0, Some(230.0)),
        "pnas" => (6.0, Some(230.0)),
        "ieee" => (6.0, Some(240.0)),
        "aps" => (6.0, Some(235.0)),
        "lancet" => (6.0, Some(235.0)),
        "nejm" => (6.0, Some(235.0)),
        _ => (6.0, Some(240.0)),
    };
    JournalQaSpec {
        name: preset.name,
        display_name: Some(preset.display_name),
        col1_mm: preset.col1_mm,
        col15_mm: preset.col15_mm,
        col2_mm: preset.col2_mm,
        max_height_mm,
        min_font_pt,
        min_dpi: preset.dpi,
        font_family: preset.font_family,
    }
}

/// Look up a built-in publication journal or column/page dimension preset by name or alias.
pub fn resolve_journal_qa_spec(name: &str) -> Option<JournalQaSpec> {
    if let Some(preset) = JournalPreset::from_name(name) {
        return Some(preset_to_qa_spec(preset));
    }
    let key = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match key.as_str() {
        "elsevier" => Some(JournalQaSpec {
            name: "elsevier".to_string(),
            display_name: Some("Elsevier".to_string()),
            col1_mm: 90.0,
            col15_mm: Some(140.0),
            col2_mm: 190.0,
            max_height_mm: Some(240.0),
            min_font_pt: 6.0,
            min_dpi: 300.0,
            font_family: "sans-serif".to_string(),
        }),
        "agu" => Some(JournalQaSpec {
            name: "agu".to_string(),
            display_name: Some("AGU".to_string()),
            col1_mm: 95.0,
            col15_mm: None,
            col2_mm: 190.0,
            max_height_mm: Some(230.0),
            min_font_pt: 6.0,
            min_dpi: 300.0,
            font_family: "sans-serif".to_string(),
        }),
        "a4" | "a4_page" | "iso_a4" => Some(JournalQaSpec {
            name: "a4".to_string(),
            display_name: Some("A4".to_string()),
            col1_mm: 89.0,
            col15_mm: Some(170.0),
            col2_mm: 210.0,
            max_height_mm: Some(297.0),
            min_font_pt: 6.0,
            min_dpi: 300.0,
            font_family: "sans-serif".to_string(),
        }),
        "single_col" | "single_column" | "1col" | "1_col" => Some(JournalQaSpec {
            name: "single_col".to_string(),
            display_name: Some("Single Column".to_string()),
            col1_mm: 89.0,
            col15_mm: None,
            col2_mm: 89.0,
            max_height_mm: Some(230.0),
            min_font_pt: 6.0,
            min_dpi: 300.0,
            font_family: "sans-serif".to_string(),
        }),
        "double_col" | "double_column" | "2col" | "2_col" => Some(JournalQaSpec {
            name: "double_col".to_string(),
            display_name: Some("Double Column".to_string()),
            col1_mm: 180.0,
            col15_mm: None,
            col2_mm: 180.0,
            max_height_mm: Some(240.0),
            min_font_pt: 6.0,
            min_dpi: 300.0,
            font_family: "sans-serif".to_string(),
        }),
        _ => None,
    }
}

/// Return all built-in publication journal and column/page QA presets in canonical order.
pub fn list_journal_qa_presets() -> Vec<JournalQaSpec> {
    let mut out: Vec<JournalQaSpec> = JournalPreset::available_names()
        .iter()
        .filter_map(|n| JournalPreset::from_name(n).map(preset_to_qa_spec))
        .collect();
    for extra in ["elsevier", "agu", "a4", "single_col", "double_col"] {
        if let Some(spec) = resolve_journal_qa_spec(extra) {
            out.push(spec);
        }
    }
    out
}

fn validate_options(opts: &CheckOptions) -> Result<Option<JournalQaSpec>, LintError> {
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
    if !opts.min_series_contrast.is_finite() || opts.min_series_contrast < 1.0 {
        return Err(LintError::InvalidOption(format!(
            "min_series_contrast must be finite and >= 1.0, got {}",
            opts.min_series_contrast
        )));
    }
    if !opts.min_cvd_delta_e.is_finite() || opts.min_cvd_delta_e <= 0.0 {
        return Err(LintError::InvalidOption(format!(
            "min_cvd_delta_e must be finite and > 0.0, got {}",
            opts.min_cvd_delta_e
        )));
    }
    if let Some(ref custom) = opts.journal_spec {
        custom.validate()?;
        return Ok(Some(custom.clone()));
    }
    let journal_spec = if let Some(ref jname) = opts.journal {
        let trimmed = jname.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(resolve_journal_qa_spec(trimmed).ok_or_else(|| {
                LintError::UnknownJournal(format!(
                    "{trimmed} (supported: nature, science, pnas, cell, ieee, aps, lancet, nejm, elsevier, agu, a4, single_col, double_col)"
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
            element: Some("figure".to_string()),
            metric: None,
            suggestion: Some(
                "Verify check options, figure grid dimensions, and data ranges.".to_string(),
            ),
            details: json!({ "error": err.to_string() }),
        };
        CheckReport {
            ok: false,
            strict: opts.strict,
            score: 0,
            error_count: 1,
            warning_count: 0,
            info_count: 0,
            journal: opts
                .journal_spec
                .as_ref()
                .map(|j| j.name.clone())
                .or_else(|| opts.journal.clone()),
            findings: vec![finding],
            summary: json!({ "status": "errors", "strict": opts.strict }),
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

#[inline]
fn rotate_local_rect(
    px: f64,
    py: f64,
    lx0: f64,
    lx1: f64,
    ly0: f64,
    ly1: f64,
    rot_deg: f64,
) -> Rect {
    if rot_deg.abs() <= 1e-6 {
        return Rect::new(
            px + lx0,
            py + ly0,
            (lx1 - lx0).max(0.0),
            (ly1 - ly0).max(0.0),
        );
    }
    let (sin_r, cos_r) = rot_deg.to_radians().sin_cos();
    let corners = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (cx, cy) in corners {
        let rx = px + cx * cos_r - cy * sin_r;
        let ry = py + cx * sin_r + cy * cos_r;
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
    rotate_local_rect(pt.x, pt.y, lx0, lx1, ly0, ly1, pt.rotation_deg)
}

fn annotation_bbox(
    ann: &AnnotationSpec,
    px: f64,
    py: f64,
    theme: &plotato_style::Theme,
    font_stack: &str,
    mode: plotato_core::TextMode,
) -> Rect {
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let bold = matches!(ann.font_weight, FontWeight::Bold);
    let (tw, th) = measure_text_for_mode(&ann.text, fs, bold, font_stack, mode);
    let pad = if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        ann.bbox_pad.max(0.0)
    } else {
        0.0
    };
    let (lx0, lx1) = match ann.align {
        TextAlign::Left => (-pad, tw + pad),
        TextAlign::Center => (-0.5 * tw - pad, 0.5 * tw + pad),
        TextAlign::Right => (-tw - pad, pad),
    };
    let (ly0, ly1) = match ann.valign {
        TextVAlign::Top => (-pad, th + pad),
        TextVAlign::Center => (-0.5 * th - pad, 0.5 * th + pad),
        TextVAlign::Bottom | TextVAlign::Baseline => (-th - pad, pad),
    };
    rotate_local_rect(px, py, lx0, lx1, ly0, ly1, ann.rotation_deg)
}

fn map_axes_annotation_point(
    ann: &AnnotationSpec,
    ax_spec: &AxesSpec,
    ax_l: &AxesLayout,
) -> Option<(f64, f64)> {
    if !ann.x.is_finite() || !ann.y.is_finite() {
        return None;
    }
    if ann.in_axes_fraction {
        return Some((
            ax_l.plot_box.x + ann.x * ax_l.plot_box.width,
            ax_l.plot_box.y + (1.0 - ann.y) * ax_l.plot_box.height,
        ));
    }
    if matches!(
        ax_spec.projection,
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
    ) {
        let mut fx = scale_normalize(
            ann.x,
            ax_l.x_bounds.0,
            ax_l.x_bounds.1,
            &ax_spec.config.xscale,
        );
        let mut fy = scale_normalize(
            ann.y,
            ax_l.y_bounds.0,
            ax_l.y_bounds.1,
            &ax_spec.config.yscale,
        );
        if !fx.is_finite() || !fy.is_finite() {
            return None;
        }
        if ax_spec.config.invert_x {
            fx = 1.0 - fx;
        }
        if ax_spec.config.invert_y {
            fy = 1.0 - fy;
        }
        return Some((
            ax_l.plot_box.x + fx * ax_l.plot_box.width,
            ax_l.plot_box.bottom() - fy * ax_l.plot_box.height,
        ));
    }
    None
}

fn rect_canvas_escape(rect: Rect, fig_w: f64, fig_h: f64) -> f64 {
    let left = (-rect.x).max(0.0);
    let top = (-rect.y).max(0.0);
    let right = (rect.right() - fig_w).max(0.0);
    let bottom = (rect.bottom() - fig_h).max(0.0);
    left.max(top).max(right).max(bottom)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QaBoxKind {
    Suptitle,
    SpanLabel,
    FigureAnnotation,
    Title,
    ExtraTitle,
    AbcLabel,
    AxisLabel,
    Annotation,
    Legend,
}

#[derive(Debug, Clone)]
pub(super) struct QaPositionedBox {
    pub(super) label: String,
    pub(super) rect: Rect,
    pub(super) axes_index: Option<usize>,
    pub(super) axes_id: Option<usize>,
    pub(super) kind: QaBoxKind,
}

#[derive(Debug, Clone)]
struct SeriesColorItem {
    name: String,
    rgb: [u8; 3],
    linestyle: Option<LineStyle>,
    marker: Option<MarkerShape>,
    hatch: Option<HatchPattern>,
    is_pie_slice: bool,
    is_translucent_band: bool,
}

fn check_font(
    findings: &mut Vec<CheckFinding>,
    min_font_pt: f64,
    fs: f64,
    element: String,
    axes_index: Option<usize>,
) {
    if fs.is_finite() && fs < min_font_pt - 1e-6 {
        let rounded_fs = (fs * 100.0).round() / 100.0;
        findings.push(CheckFinding {
            code: "font_too_small".to_string(),
            severity: CheckSeverity::Warning,
            category: "typography".to_string(),
            message: format!(
                "{element} font size ({fs:.1} pt) is below the minimum {min_font_pt:.1} pt."
            ),
            axes_index,
            element: Some(element.clone()),
            metric: Some(json!({
                "font_size_pt": rounded_fs,
                "min_font_pt": min_font_pt,
            })),
            suggestion: Some(format!(
                "Increase {element} font size to at least {min_font_pt:.1} pt."
            )),
            details: json!({
                "element": element,
                "font_size_pt": rounded_fs,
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
        let rounded_ratio = (ratio * 100.0).round() / 100.0;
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
            element: Some(element.clone()),
            metric: Some(json!({
                "contrast_ratio": rounded_ratio,
                "min_contrast": min_contrast,
            })),
            suggestion: Some(
                "Darken text color on light backgrounds (or lighten text on dark backgrounds) to meet WCAG contrast guidelines."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "contrast_ratio": rounded_ratio,
                "min_contrast": min_contrast,
                "fg_hex": rgb_hex(fg_rgb),
                "bg_hex": rgb_hex(bg_rgb),
            }),
        });
    }
}

fn check_series_contrast(
    findings: &mut Vec<CheckFinding>,
    min_series_contrast: f64,
    item: &SeriesColorItem,
    bg_rgb: [u8; 3],
    prefix: &str,
    axes_index: Option<usize>,
) {
    if item.is_translucent_band {
        return;
    }
    let ratio = wcag_contrast_ratio(item.rgb, bg_rgb);
    if ratio < min_series_contrast {
        let severity = if ratio < 1.25 {
            CheckSeverity::Error
        } else {
            CheckSeverity::Warning
        };
        let rounded_ratio = (ratio * 100.0).round() / 100.0;
        let element = format!("{prefix}.series[{}]", item.name);
        findings.push(CheckFinding {
            code: "low_series_contrast".to_string(),
            severity,
            category: "accessibility".to_string(),
            message: format!(
                "{element} ({}) has low WCAG 2.1 contrast ({ratio:.2}:1 < {:.2}:1) against axes background {}.",
                rgb_hex(item.rgb),
                min_series_contrast,
                rgb_hex(bg_rgb)
            ),
            axes_index,
            element: Some(element.clone()),
            metric: Some(json!({
                "contrast_ratio": rounded_ratio,
                "min_series_contrast": min_series_contrast,
            })),
            suggestion: Some(
                "Choose a darker or more saturated series color on light backgrounds (or lighter on dark backgrounds), or add a distinct edge/outline."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "series": item.name,
                "contrast_ratio": rounded_ratio,
                "min_series_contrast": min_series_contrast,
                "fg_hex": rgb_hex(item.rgb),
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
        let rounded_escape = (escape * 10.0).round() / 10.0;
        findings.push(CheckFinding {
            code: "canvas_clipping".to_string(),
            severity,
            category: "layout".to_string(),
            message: format!(
                "{element} extends {escape:.1} pt outside the figure canvas ({fig_w:.1}x{fig_h:.1} pt)."
            ),
            axes_index,
            element: Some(element.clone()),
            metric: Some(json!({
                "escape_pt": rounded_escape,
                "canvas_width_pt": (fig_w * 10.0).round() / 10.0,
                "canvas_height_pt": (fig_h * 10.0).round() / 10.0,
            })),
            suggestion: Some(
                "Increase figure size, shorten text, or adjust outer padding so all elements fit inside the canvas."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "escape_pt": rounded_escape,
                "rect": { "x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height },
                "canvas": { "width_pt": fig_w, "height_pt": fig_h },
            }),
        });
    }
}

fn check_box_overlap(findings: &mut Vec<CheckFinding>, a: &QaPositionedBox, b: &QaPositionedBox) {
    let area = rect_intersection_area(a.rect, b.rect);
    if area <= 4.0 {
        return;
    }
    let min_area = (a.rect.width * a.rect.height).min(b.rect.width * b.rect.height);
    if min_area <= 1e-6 {
        return;
    }
    let ratio = area / min_area;
    if ratio <= 0.12 {
        return;
    }
    let severity = if ratio >= 0.5 {
        CheckSeverity::Error
    } else {
        CheckSeverity::Warning
    };
    let rounded_area = (area * 10.0).round() / 10.0;
    let rounded_ratio = (ratio * 1000.0).round() / 1000.0;
    let element = format!("{} / {}", a.label, b.label);
    findings.push(CheckFinding {
        code: "text_overlap".to_string(),
        severity,
        category: "layout".to_string(),
        message: format!(
            "{} and {} bounding boxes overlap by {area:.1} pt^2 ({:.0}% of smaller box).",
            a.label,
            b.label,
            ratio * 100.0
        ),
        axes_index: a.axes_index.or(b.axes_index),
        element: Some(element),
        metric: Some(json!({
            "overlap_area_pt2": rounded_area,
            "overlap_ratio": rounded_ratio,
        })),
        suggestion: Some(
            "Reposition overlapping annotations/legends, use `adjust_text`, shorten titles, or increase subplot padding."
                .to_string(),
        ),
        details: json!({
            "elements": [a.label, b.label],
            "overlap_area_pt2": rounded_area,
            "overlap_ratio": rounded_ratio,
            "rect_a": { "x": a.rect.x, "y": a.rect.y, "width": a.rect.width, "height": a.rect.height },
            "rect_b": { "x": b.rect.x, "y": b.rect.y, "width": b.rect.width, "height": b.rect.height },
        }),
    });
}

#[cfg(test)]
mod tests;
