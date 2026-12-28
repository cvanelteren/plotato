//! Publication-ready statistical significance brackets (`stat_annotate`) in pure Rust.
//!
//! Emits standard [`SeriesSpec::Line`] and [`crate::spec::AnnotationSpec`] nodes into [`AxesSpec`]
//! so every Plotato backend (SVG, PDF, WGPU, CPU raster, Typst, and interactive HTML)
//! renders identical significance brackets with zero external statistical crate dependencies:
//!
//! - [`welch_ttest_pvalue`] — two-sample Welch's t-test with Welch-Satterthwaite
//!   degrees of freedom and regularized incomplete beta function for exact two-sided p-values.
//! - [`mann_whitney_u_pvalue`] — two-sided Mann-Whitney U (Wilcoxon rank-sum) test with
//!   exact dynamic-programming null distribution for small untied samples and tie-corrected,
//!   continuity-corrected normal approximation for tied or large samples.
//! - [`format_pvalue_stars`] & [`format_pvalue_scientific`] — publication p-value formatters.
//! - [`pack_bracket_levels`] — span-sorted greedy interval packer assigning the lowest
//!   non-overlapping vertical tier to each comparison pair.
//! - [`apply_stat_brackets`] — draws crisp U-shaped bracket polylines with downward ticks
//!   at `(x1, x2)` and centered significance labels above each bar, automatically expanding
//!   `ylim` headroom when required.

mod emit;
mod hypothesis;
mod packing;

pub use emit::apply_stat_brackets;
pub use hypothesis::{mann_whitney_u_pvalue, welch_ttest_pvalue};
pub use packing::{format_pvalue_scientific, format_pvalue_stars, pack_bracket_levels};

use plotato_style::{Color, FontWeight, LineStyle};
use serde::{Deserialize, Serialize};

// Configuration & Data Types
// ============================================================================

/// Built-in two-sample statistical test for computing bracket p-values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatTestKind {
    /// Two-sample Welch's t-test (unequal variances, Welch-Satterthwaite df).
    #[default]
    WelchT,
    /// Two-sided Mann-Whitney U (Wilcoxon rank-sum) test with tie correction.
    MannWhitneyU,
}

impl StatTestKind {
    /// Parse a test name (e.g. `"welch"`, `"t-test"`, `"mann_whitney"`, `"mwu"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "welch" | "welch_t" | "welch-t" | "ttest" | "t-test" | "t_test" | "t_test_welch"
            | "t" => Some(Self::WelchT),
            "mann_whitney" | "mann-whitney" | "mannwhitney" | "mann_whitney_u"
            | "mann-whitney-u" | "mwu" | "wilcoxon" | "rank_sum" | "ranksum" | "u" => {
                Some(Self::MannWhitneyU)
            }
            _ => None,
        }
    }

    /// Compute the two-sided p-value between samples `a` and `b`.
    pub fn compute_pvalue(self, a: &[f64], b: &[f64]) -> Option<f64> {
        match self {
            Self::WelchT => welch_ttest_pvalue(a, b),
            Self::MannWhitneyU => mann_whitney_u_pvalue(a, b),
        }
    }
}

/// Formatting mode for numeric p-values displayed above significance brackets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PValueFormat {
    /// Significance stars (`ns`, `*`, `**`, `***`, `****`).
    #[default]
    Stars,
    /// Compact decimal or scientific notation (e.g. `p = 0.032`, `p = 1.23e-4`).
    Scientific,
    /// Stars followed by formatted p-value in parentheses (e.g. `** (p = 0.0042)`).
    Both,
}

impl PValueFormat {
    /// Parse a format mode from a name (`"stars"`, `"scientific"`, `"pvalue"`, `"both"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "stars" | "star" | "asterisks" | "symbols" => Some(Self::Stars),
            "scientific" | "sci" | "pvalue" | "p_value" | "p-value" | "numeric" | "exact" => {
                Some(Self::Scientific)
            }
            "both" | "full" | "stars_and_p" => Some(Self::Both),
            _ => None,
        }
    }

    /// Format a p-value according to this mode.
    pub fn format(self, p: f64) -> String {
        match self {
            Self::Stars => format_pvalue_stars(p),
            Self::Scientific => format_pvalue_scientific(p),
            Self::Both => format!(
                "{} ({})",
                format_pvalue_stars(p),
                format_pvalue_scientific(p)
            ),
        }
    }
}

/// A single pairwise statistical significance bracket spanning `x1` to `x2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatBracket {
    /// First x-coordinate (group position).
    pub x1: f64,
    /// Second x-coordinate (group position).
    pub x2: f64,
    /// Explicit custom text label (takes precedence over `pvalue` when `Some`).
    pub label: Option<String>,
    /// Numeric p-value (formatted via `StatBracketConfig::pvalue_format` when `label` is `None`).
    pub pvalue: Option<f64>,
    /// Optional explicit y-coordinate in data units for the horizontal bar.
    /// When `None`, placed automatically using [`pack_bracket_levels`].
    pub y: Option<f64>,
}

impl StatBracket {
    /// Create an unlabeled bracket spanning `(x1, x2)`.
    pub fn new(x1: f64, x2: f64) -> Self {
        Self {
            x1,
            x2,
            label: None,
            pvalue: None,
            y: None,
        }
    }

    /// Create a bracket with an explicit custom significance label.
    pub fn with_label(x1: f64, x2: f64, label: impl Into<String>) -> Self {
        Self {
            label: Some(label.into()),
            ..Self::new(x1, x2)
        }
    }

    /// Create a bracket from a precomputed p-value.
    pub fn with_pvalue(x1: f64, x2: f64, pvalue: f64) -> Self {
        Self {
            pvalue: Some(pvalue),
            ..Self::new(x1, x2)
        }
    }

    /// Run `test` on samples `(a, b)` and construct a bracket with the resulting p-value.
    pub fn from_samples(
        x1: f64,
        x2: f64,
        a: &[f64],
        b: &[f64],
        test: StatTestKind,
    ) -> Option<Self> {
        Some(Self::with_pvalue(x1, x2, test.compute_pvalue(a, b)?))
    }

    /// Set an explicit y-coordinate (in data coordinates) for this bracket's horizontal bar.
    pub fn at_y(mut self, y: f64) -> Self {
        self.y = Some(y);
        self
    }
}

/// Visual styling and vertical stacking configuration for [`apply_stat_brackets`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatBracketConfig {
    /// Bracket stroke color (defaults to `theme.label_color`).
    pub color: Option<Color>,
    /// Label text color (defaults to `color` or `theme.label_color`).
    pub text_color: Option<Color>,
    /// Bracket polyline stroke width in points (default `0.9`).
    pub linewidth: f64,
    /// Bracket polyline line style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Label font size in points (default `8.5`).
    pub fontsize: f64,
    /// Label font weight (default [`FontWeight::Normal`]).
    pub font_weight: FontWeight,
    /// P-value formatter when `StatBracket::label` is `None` (default [`PValueFormat::Stars`]).
    pub pvalue_format: PValueFormat,
    /// Downward vertical tick length as a fraction of the data y-span (default `0.025`).
    pub tip_height_frac: f64,
    /// Vertical spacing between adjacent stacked tiers as a fraction of the data y-span (default `0.09`).
    pub tier_step_frac: f64,
    /// Initial vertical clearance above the highest data value as a fraction of the data y-span (default `0.06`).
    pub base_offset_frac: f64,
    /// Vertical gap between the horizontal bracket bar and its label as a fraction of the data y-span (default `0.015`).
    pub text_offset_frac: f64,
    /// Extra headroom above the topmost bracket label when expanding `ylim` as a fraction of the data y-span (default `0.08`).
    pub top_headroom_frac: f64,
    /// Skip brackets that are non-significant (`pvalue >= alpha` or `"ns"`) before level packing (default `false`).
    pub hide_ns: bool,
    /// Significance threshold used when `hide_ns == true` (default `0.05`).
    pub alpha: f64,
    /// Automatically expand `ax.config.ylim` upward so brackets and labels never clip (default `true`).
    pub auto_expand_ylim: bool,
    /// Optional explicit baseline y in data coordinates for tier 0 (overrides auto-detected data ceiling).
    pub y_base: Option<f64>,
    /// Z-order for emitted bracket polylines (default `15`).
    pub zorder: i32,
}

impl Default for StatBracketConfig {
    fn default() -> Self {
        Self {
            color: None,
            text_color: None,
            linewidth: 0.9,
            linestyle: LineStyle::Solid,
            fontsize: 8.5,
            font_weight: FontWeight::Normal,
            pvalue_format: PValueFormat::Stars,
            tip_height_frac: 0.025,
            tier_step_frac: 0.09,
            base_offset_frac: 0.06,
            text_offset_frac: 0.015,
            top_headroom_frac: 0.08,
            hide_ns: false,
            alpha: 0.05,
            auto_expand_ylim: true,
            y_base: None,
            zorder: 15,
        }
    }
}

// ============================================================================

#[cfg(test)]
mod tests;
