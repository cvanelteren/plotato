use std::fmt;

use plotato_style::JournalPreset;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::LayoutError;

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

pub(super) fn validate_options(opts: &CheckOptions) -> Result<Option<JournalQaSpec>, LintError> {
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
