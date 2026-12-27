//! Native scientific-publication statistical plots in pure Rust.
//!
//! Provides four workhorse publication plot engines that emit native
//! [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`] primitives into
//! [`AxesSpec`], ensuring identical publication-grade output across every
//! Plotato backend (`wgpu`, CPU raster, SVG, PDF, Typst, HTML):
//!
//! - **Volcano plot** ([`apply_volcano`]): differential expression / fold-change
//!   vs $-\log_{10}(p)$ scatter partitioned into Up / Down / NS with threshold
//!   guide lines and top-N ranked feature callouts.
//! - **Forest plot** ([`apply_forest`]): meta-analysis & effect-size plot with
//!   horizontal 95% CI whiskers, weight-scaled square markers, optional pooled
//!   summary diamond with hairline separator, null-effect reference line, and
//!   right-aligned numeric CI annotations.
//! - **Normal Q-Q plot** ([`apply_qqplot`]): pure-Rust Acklam rational
//!   approximation for the inverse standard normal CDF ([`norm_ppf`]), empirical
//!   vs theoretical quantiles, quartile/OLS reference line, and pointwise 95%
//!   confidence envelope.
//! - **Bland-Altman plot** ([`apply_bland_altman`]): method-comparison scatter of
//!   $(m_1 + m_2)/2$ vs $(m_1 - m_2)$ with solid mean-bias line, dashed
//!   $\pm 1.96\,\text{SD}$ limits of agreement, shaded LOA band, and right-edge
//!   numeric annotations.

use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, measure_text_size_for_family,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

// ===========================================================================
// Standard Normal Distribution Helpers (Pure-Rust Acklam Inverse CDF)
// ===========================================================================

/// Standard normal probability density function $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$.
#[inline]
pub fn norm_pdf(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

/// Inverse standard normal cumulative distribution function $\Phi^{-1}(p)$
/// computed via Peter J. Acklam's minimax rational approximation.
///
/// Achieves maximum relative error $< 1.15 \times 10^{-9}$ across $(0, 1)$
/// with zero external dependencies. Returns `f64::NEG_INFINITY` at `p == 0.0`,
/// `f64::INFINITY` at `p == 1.0`, and `f64::NAN` for `p < 0.0`, `p > 1.0`, or `NaN`.
pub fn norm_ppf(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Linear-interpolated quantile on a non-empty ascending sorted slice (`q` in `[0, 1]`).
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    debug_assert!(n > 0);
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn make_annotation(
    text: String,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
    align: TextAlign,
) -> AnnotationSpec {
    AnnotationSpec {
        text,
        x,
        y,
        color: Some(color),
        font_size: Some(font_size),
        align,
        valign: Default::default(),
        font_weight: Default::default(),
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
        italic: false,
        clip_on: None,
    }
}

// ===========================================================================
// 1. Volcano Plot
// ===========================================================================

/// Configuration for a publication-grade differential-expression volcano plot
/// ([`apply_volcano`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolcanoConfig {
    /// Absolute $\log_2$ fold-change threshold for Up/Down classification (default `1.0`).
    pub fc_thresh: f64,
    /// P-value significance threshold (default `0.05`).
    pub p_thresh: f64,
    /// Maximum number of top significant genes/features to annotate when `labels` is provided (default `10`).
    pub top_n_labels: usize,
    /// Color for significantly up-regulated features (default warm crimson/ember).
    pub up_color: Option<Color>,
    /// Color for significantly down-regulated features (default cool teal/blue).
    pub down_color: Option<Color>,
    /// Color for non-significant features (default muted neutral gray).
    pub ns_color: Option<Color>,
    /// Marker area in `pt^2` for significant (Up/Down) features (default `22.0`).
    pub marker_size: f64,
    /// Marker area in `pt^2` for non-significant features (default `14.0`).
    pub ns_marker_size: f64,
    /// Opacity for significant points in `[0.0, 1.0]` (default `0.88`).
    pub alpha: f32,
    /// Opacity for non-significant points in `[0.0, 1.0]` (default `0.50`).
    pub ns_alpha: f32,
    /// Draw dashed threshold guide lines (`±fc_thresh` and `-log10(p_thresh)`) (default `true`).
    pub show_thresholds: bool,
    /// Font size in pt for top-N feature callout annotations (default `7.5`).
    pub label_fontsize: f64,
    /// Legend label for up-regulated features (default `"Up"`).
    pub up_label: String,
    /// Legend label for down-regulated features (default `"Down"`).
    pub down_label: String,
    /// Legend label for non-significant features (default `"NS"`).
    pub ns_label: String,
}

impl Default for VolcanoConfig {
    fn default() -> Self {
        Self {
            fc_thresh: 1.0,
            p_thresh: 0.05,
            top_n_labels: 10,
            up_color: None,
            down_color: None,
            ns_color: None,
            marker_size: 22.0,
            ns_marker_size: 14.0,
            alpha: 0.88,
            ns_alpha: 0.50,
            show_thresholds: true,
            label_fontsize: 7.5,
            up_label: "Up".to_string(),
            down_label: "Down".to_string(),
            ns_label: "NS".to_string(),
        }
    }
}

/// Emit a native publication-ready volcano plot into `ax`.
///
/// Computes `y = -log10(p.max(1e-300))`, partitions finite points into `Up`
/// (`fc >= fc_thresh && p <= p_thresh`), `Down` (`fc <= -fc_thresh && p <= p_thresh`),
/// and `NS` (remaining finite points), emits 3 [`SeriesSpec::Scatter`] series with
/// automatic legend labels, adds dashed threshold guide lines (`PatchSpec::VLine` /
/// `PatchSpec::HLine`), optionally annotates the top-N most significant labeled
/// features, and applies default axis labels (`"log2 Fold Change"`, `"-log10(p-value)"`).
pub fn apply_volcano(
    ax: &mut AxesSpec,
    log2fc: &[f64],
    pvalues: &[f64],
    labels: Option<&[&str]>,
    cfg: &VolcanoConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if log2fc.len() != pvalues.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "volcano: log2fc length ({}) != pvalues length ({})",
            log2fc.len(),
            pvalues.len()
        )));
    }
    if let Some(lbls) = labels
        && lbls.len() != log2fc.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "volcano: labels length ({}) != log2fc length ({})",
            lbls.len(),
            log2fc.len()
        )));
    }
    if !cfg.fc_thresh.is_finite() || cfg.fc_thresh < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "volcano: fc_thresh must be finite and >= 0, got {}",
            cfg.fc_thresh
        )));
    }
    if !cfg.p_thresh.is_finite() || cfg.p_thresh <= 0.0 || cfg.p_thresh > 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "volcano: p_thresh must be in (0, 1], got {}",
            cfg.p_thresh
        )));
    }

    let dark = is_dark_theme(theme);
    let up_color = cfg.up_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xf0, 0x6a, 0x5c)
        } else {
            Color::from_srgb_u8(0xd6, 0x45, 0x41)
        }
    });
    let down_color = cfg.down_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x56, 0xb4, 0xd3)
        } else {
            Color::from_srgb_u8(0x2b, 0x7b, 0xba)
        }
    });
    let ns_color = cfg.ns_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x6e, 0x75, 0x80)
        } else {
            Color::from_srgb_u8(0x9a, 0xa0, 0xa6)
        }
    });
    let guide_color = if dark {
        Color::from_srgb_u8(0xa8, 0xb0, 0xbc)
    } else {
        Color::from_srgb_u8(0x5f, 0x66, 0x70)
    };

    let mut up_x = Vec::new();
    let mut up_y = Vec::new();
    let mut down_x = Vec::new();
    let mut down_y = Vec::new();
    let mut ns_x = Vec::new();
    let mut ns_y = Vec::new();

    // (index, fc, neg_log10_p, is_up)
    let mut sig_candidates: Vec<(usize, f64, f64, bool)> = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = 0.0_f64;

    for (i, (&fc, &p)) in log2fc.iter().zip(pvalues.iter()).enumerate() {
        if !fc.is_finite() || !p.is_finite() || p < 0.0 {
            continue;
        }
        let neg_log10_p = -p.max(1e-300).log10();
        let neg_log10_p = if neg_log10_p < 0.0 { 0.0 } else { neg_log10_p };

        min_x = min_x.min(fc);
        max_x = max_x.max(fc);
        max_y = max_y.max(neg_log10_p);

        if p <= cfg.p_thresh && fc >= cfg.fc_thresh {
            up_x.push(fc);
            up_y.push(neg_log10_p);
            sig_candidates.push((i, fc, neg_log10_p, true));
        } else if p <= cfg.p_thresh && fc <= -cfg.fc_thresh {
            down_x.push(fc);
            down_y.push(neg_log10_p);
            sig_candidates.push((i, fc, neg_log10_p, false));
        } else {
            ns_x.push(fc);
            ns_y.push(neg_log10_p);
        }
    }

    let sig_size = if cfg.marker_size.is_finite() && cfg.marker_size > 0.0 {
        cfg.marker_size
    } else {
        22.0
    };
    let ns_size = if cfg.ns_marker_size.is_finite() && cfg.ns_marker_size > 0.0 {
        cfg.ns_marker_size
    } else {
        14.0
    };
    let sig_alpha = cfg.alpha.clamp(0.0, 1.0);
    let ns_alpha = cfg.ns_alpha.clamp(0.0, 1.0);

    // Emit NS first, then Down, then Up so significant hits render on top.
    let z0 = ax.series.len() as i32;
    ax.series.push(SeriesSpec::Scatter {
        x: ns_x,
        y: ns_y,
        sizes: vec![ns_size],
        color: ns_color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: ns_alpha,
        label: Some(cfg.ns_label.clone()),
        zorder: z0,
        source_len: None,
        source_indices: None,
    });
    ax.series.push(SeriesSpec::Scatter {
        x: down_x,
        y: down_y,
        sizes: vec![sig_size],
        color: down_color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: Some(theme.axes_facecolor),
        edgewidth: 0.4,
        alpha: sig_alpha,
        label: Some(cfg.down_label.clone()),
        zorder: z0 + 1,
        source_len: None,
        source_indices: None,
    });
    ax.series.push(SeriesSpec::Scatter {
        x: up_x,
        y: up_y,
        sizes: vec![sig_size],
        color: up_color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: Some(theme.axes_facecolor),
        edgewidth: 0.4,
        alpha: sig_alpha,
        label: Some(cfg.up_label.clone()),
        zorder: z0 + 2,
        source_len: None,
        source_indices: None,
    });

    let p_line_y = -cfg.p_thresh.max(1e-300).log10();
    if cfg.show_thresholds {
        ax.patches.push(PatchSpec::HLine {
            y: p_line_y,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: guide_color,
            linewidth: 0.9,
            linestyle: LineStyle::Dashed,
            alpha: 0.72,
            label: None,
            zorder: None,
        });
        if cfg.fc_thresh > 0.0 {
            ax.patches.push(PatchSpec::VLine {
                x: -cfg.fc_thresh,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: guide_color,
                linewidth: 0.9,
                linestyle: LineStyle::Dashed,
                alpha: 0.72,
                label: None,
                zorder: None,
            });
            ax.patches.push(PatchSpec::VLine {
                x: cfg.fc_thresh,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: guide_color,
                linewidth: 0.9,
                linestyle: LineStyle::Dashed,
                alpha: 0.72,
                label: None,
                zorder: None,
            });
        }
    }

    let eff_max_y = max_y.max(p_line_y).max(1.0);
    let x_span = if min_x.is_finite() && max_x.is_finite() {
        (max_x - min_x).max(2.0 * cfg.fc_thresh).max(1.0)
    } else {
        2.0 * cfg.fc_thresh.max(1.0)
    };

    // Optional top-N gene/feature callouts ranked by significance (-log10(p), then |fc|).
    if let Some(lbls) = labels
        && cfg.top_n_labels > 0
        && !sig_candidates.is_empty()
    {
        sig_candidates.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.1.abs().total_cmp(&a.1.abs()))
                .then_with(|| a.0.cmp(&b.0))
        });

        let dy_step = 0.045 * eff_max_y;
        let dx_pad = 0.018 * x_span;
        let fontsize = if cfg.label_fontsize.is_finite() && cfg.label_fontsize > 0.0 {
            cfg.label_fontsize
        } else {
            7.5
        };

        let mut placed: Vec<(f64, f64)> = Vec::new();
        let mut count = 0usize;
        for &(idx, fc, yv, is_up) in &sig_candidates {
            if count >= cfg.top_n_labels {
                break;
            }
            let text = lbls[idx].trim();
            if text.is_empty() {
                continue;
            }
            let lx = if is_up { fc + dx_pad } else { fc - dx_pad };
            let mut ly = yv + 0.025 * eff_max_y;

            // Simple greedy collision avoidance against already-placed callouts.
            for _ in 0..8 {
                let collides = placed
                    .iter()
                    .any(|&(px, py)| (px - lx).abs() < 0.14 * x_span && (py - ly).abs() < dy_step);
                if !collides {
                    break;
                }
                ly += dy_step;
            }
            placed.push((lx, ly));
            let align = if is_up {
                TextAlign::Left
            } else {
                TextAlign::Right
            };
            ax.annotations.push(make_annotation(
                text.to_string(),
                lx,
                ly,
                theme.label_color,
                fontsize,
                align,
            ));
            count += 1;
        }
    }

    if ax.config.ylim.is_none() {
        let top = eff_max_y * 1.15;
        ax.config.ylim = Some((-0.04 * top, top));
    }
    if ax.config.xlabel.is_none() {
        ax.config.xlabel = Some("log2 Fold Change".to_string());
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = Some("-log10(p-value)".to_string());
    }

    Ok(())
}

// ===========================================================================
// 2. Meta-Analysis / Effect-Size Forest Plot
// ===========================================================================

/// A single study or pooled summary row in a forest plot ([`apply_forest`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForestEntry {
    /// Study or subgroup label displayed on the y-axis.
    pub label: String,
    /// Point estimate (e.g. mean difference, log odds ratio, hazard ratio).
    pub estimate: f64,
    /// Lower confidence interval bound (e.g. 95% CI lower).
    pub ci_low: f64,
    /// Upper confidence interval bound (e.g. 95% CI upper).
    pub ci_high: f64,
    /// Optional positive study weight for square marker scaling (defaults to inverse-variance proxy).
    pub weight: Option<f64>,
    /// When `true`, render this row as a pooled summary diamond at the bottom below a separator line.
    pub is_summary: bool,
}

impl ForestEntry {
    /// Create a regular study entry with default automatic inverse-variance weight.
    pub fn new(label: impl Into<String>, estimate: f64, ci_low: f64, ci_high: f64) -> Self {
        Self {
            label: label.into(),
            estimate,
            ci_low,
            ci_high,
            weight: None,
            is_summary: false,
        }
    }

    /// Attach an explicit positive study weight for square marker area scaling.
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = Some(weight);
        self
    }

    /// Mark this entry as a pooled summary diamond row.
    pub fn summary(mut self) -> Self {
        self.is_summary = true;
        self
    }
}

/// Configuration for a publication-grade meta-analysis forest plot ([`apply_forest`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForestConfig {
    /// Vertical null-effect reference line value (default `0.0`; use `1.0` for odds/hazard ratios).
    pub null_value: f64,
    /// Draw the vertical null-effect reference line (default `true`).
    pub show_null_line: bool,
    /// Display right-aligned numeric `"estimate [ci_low, ci_high]"` annotations (default `true`).
    pub show_ci_text: bool,
    /// Number of decimal places for CI numeric text (default `2`).
    pub decimals: usize,
    /// Automatically append a fixed-effect inverse-variance pooled summary diamond if no entry has `is_summary == true` (default `false`).
    pub show_pooled: bool,
    /// Label used for the auto-computed pooled summary row (default `"Overall"`).
    pub pooled_label: String,
    /// Optional explicit pooled summary `(estimate, ci_low, ci_high)` overriding automatic pooling.
    pub pooled_override: Option<(f64, f64, f64)>,
    /// Study marker & whisker color (default theme primary cycle color).
    pub color: Option<Color>,
    /// Pooled summary diamond fill color (default crimson/accent).
    pub summary_color: Option<Color>,
    /// Minimum square marker area in `pt^2` (default `24.0`).
    pub min_marker_size: f64,
    /// Maximum square marker area in `pt^2` (default `120.0`).
    pub max_marker_size: f64,
    /// Horizontal CI whisker line width in pt (default `1.3`).
    pub whisker_linewidth: f64,
    /// Whisker end-cap half-length in pt (default `3.0`).
    pub capsize: f64,
    /// Font size in pt for numeric CI text annotations (default `8.0`).
    pub fontsize: f64,
    /// Optional x-axis label (defaults to `"Effect Size (95% CI)"`).
    pub xlabel: Option<String>,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            null_value: 0.0,
            show_null_line: true,
            show_ci_text: true,
            decimals: 2,
            show_pooled: false,
            pooled_label: "Overall".to_string(),
            pooled_override: None,
            color: None,
            summary_color: None,
            min_marker_size: 24.0,
            max_marker_size: 120.0,
            whisker_linewidth: 1.3,
            capsize: 3.0,
            fontsize: 8.0,
            xlabel: None,
        }
    }
}

/// Emit a native publication-ready forest plot into `ax`.
pub fn apply_forest(
    ax: &mut AxesSpec,
    entries: &[ForestEntry],
    cfg: &ForestConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if entries.is_empty() {
        return Err(CoreError::InvalidSpec(
            "forest: entries must not be empty".to_string(),
        ));
    }
    if !cfg.null_value.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "forest: null_value must be finite, got {}",
            cfg.null_value
        )));
    }

    let mut studies: Vec<(String, f64, f64, f64, Option<f64>)> = Vec::new();
    let mut summaries: Vec<(String, f64, f64, f64)> = Vec::new();

    for (idx, e) in entries.iter().enumerate() {
        if !e.estimate.is_finite() || !e.ci_low.is_finite() || !e.ci_high.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "forest: entry {idx} (`{}`) contains non-finite estimate or CI",
                e.label
            )));
        }
        let (lo, hi) = if e.ci_low <= e.ci_high {
            (e.ci_low, e.ci_high)
        } else {
            (e.ci_high, e.ci_low)
        };
        let label = if e.label.trim().is_empty() {
            format!("Study {}", idx + 1)
        } else {
            e.label.clone()
        };
        if e.is_summary {
            summaries.push((label, e.estimate, lo, hi));
        } else {
            studies.push((label, e.estimate, lo, hi, e.weight));
        }
    }

    // Optional automatic fixed-effect inverse-variance pooled summary row.
    if summaries.is_empty() && (cfg.show_pooled || cfg.pooled_override.is_some()) {
        if let Some((est, lo, hi)) = cfg.pooled_override {
            if !est.is_finite() || !lo.is_finite() || !hi.is_finite() {
                return Err(CoreError::InvalidSpec(
                    "forest: pooled_override values must be finite".to_string(),
                ));
            }
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
            summaries.push((cfg.pooled_label.clone(), est, lo, hi));
        } else if !studies.is_empty() {
            const Z95: f64 = 1.959_963_984_540_054;
            let mut sum_w = 0.0;
            let mut sum_we = 0.0;
            for &(_, est, lo, hi, explicit_w) in &studies {
                let se = (hi - lo) / (2.0 * Z95);
                let w = if se > 1e-12 {
                    1.0 / (se * se)
                } else {
                    explicit_w
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(1.0)
                };
                sum_w += w;
                sum_we += w * est;
            }
            if sum_w > 0.0 {
                let pooled_est = sum_we / sum_w;
                let pooled_se = (1.0 / sum_w).sqrt();
                summaries.push((
                    cfg.pooled_label.clone(),
                    pooled_est,
                    pooled_est - Z95 * pooled_se,
                    pooled_est + Z95 * pooled_se,
                ));
            }
        }
    }

    let dark = is_dark_theme(theme);
    let study_color = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let summary_color = cfg.summary_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xf0, 0x6a, 0x5c)
        } else {
            Color::from_srgb_u8(0xc0, 0x39, 0x2b)
        }
    });
    let guide_color = if dark {
        Color::from_srgb_u8(0xa8, 0xb0, 0xbc)
    } else {
        Color::from_srgb_u8(0x5f, 0x66, 0x70)
    };

    let n_studies = studies.len();
    let n_summaries = summaries.len();
    let summary_gap = if n_summaries > 0 && n_studies > 0 {
        0.5
    } else {
        0.0
    };

    // Assign y coordinates: top study at highest y, descending down to summaries at bottom.
    let mut yticks: Vec<f64> = Vec::with_capacity(n_studies + n_summaries);
    let mut yticklabels: Vec<String> = Vec::with_capacity(n_studies + n_summaries);
    let mut all_rows_for_text: Vec<(f64, f64, f64, f64)> =
        Vec::with_capacity(n_studies + n_summaries);

    let mut min_x = if cfg.show_null_line {
        cfg.null_value
    } else {
        f64::INFINITY
    };
    let mut max_x = if cfg.show_null_line {
        cfg.null_value
    } else {
        f64::NEG_INFINITY
    };

    // Compute study row y positions and raw weights.
    let mut study_ys = Vec::with_capacity(n_studies);
    let mut raw_weights = Vec::with_capacity(n_studies);
    for (i, (label, est, lo, hi, w_opt)) in studies.iter().enumerate() {
        let row_y = (n_summaries as f64) + summary_gap + ((n_studies - 1 - i) as f64);
        study_ys.push(row_y);
        yticks.push(row_y);
        yticklabels.push(label.clone());
        all_rows_for_text.push((row_y, *est, *lo, *hi));
        min_x = min_x.min(*lo).min(*est);
        max_x = max_x.max(*hi).max(*est);

        let w = w_opt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or_else(|| {
                let width = (*hi - *lo).max(1e-6);
                1.0 / (width * width)
            });
        raw_weights.push(w);
    }

    let mut summary_ys = Vec::with_capacity(n_summaries);
    for (j, (label, est, lo, hi)) in summaries.iter().enumerate() {
        let row_y = (n_summaries - 1 - j) as f64;
        summary_ys.push(row_y);
        yticks.push(row_y);
        yticklabels.push(label.clone());
        all_rows_for_text.push((row_y, *est, *lo, *hi));
        min_x = min_x.min(*lo).min(*est);
        max_x = max_x.max(*hi).max(*est);
    }

    // 1. Vertical null-effect reference line.
    if cfg.show_null_line {
        ax.patches.push(PatchSpec::VLine {
            x: cfg.null_value,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: guide_color,
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.78,
            label: None,
            zorder: None,
        });
    }

    // 2. Separator HLine between individual studies and pooled summary diamond(s).
    if n_summaries > 0 && n_studies > 0 {
        let sep_y = (n_summaries as f64) - 1.0 + 0.5 + 0.5 * summary_gap;
        ax.patches.push(PatchSpec::HLine {
            y: sep_y,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: guide_color,
            linewidth: 0.85,
            linestyle: LineStyle::Solid,
            alpha: 0.55,
            label: None,
            zorder: None,
        });
    }

    // 3. Horizontal 95% CI whiskers (single-point ErrorBar per study so asymmetric CIs
    //    have exact [ci_low, ci_high] extents with crisp pt-sized end caps and no connecting line).
    let whisker_lw = if cfg.whisker_linewidth.is_finite() && cfg.whisker_linewidth > 0.0 {
        cfg.whisker_linewidth
    } else {
        1.3
    };
    let capsize = if cfg.capsize.is_finite() && cfg.capsize >= 0.0 {
        cfg.capsize
    } else {
        3.0
    };
    for (idx, &(_, _, lo, hi, _)) in studies.iter().enumerate() {
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo).abs();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![mid],
            y: vec![study_ys[idx]],
            xerr: Some(vec![half]),
            yerr: None,
            xerr_low: None,
            yerr_low: None,
            color: study_color,
            ecolor: None,
            linewidth: whisker_lw,
            elinewidth: None,
            capsize,
            capthick: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 0.92,
            label: None,
            zorder,
        });
    }

    // 4. Weight-scaled square markers for individual studies.
    let mut max_marker_half_pt = 0.0_f64;
    if !studies.is_empty() {
        let min_s = cfg.min_marker_size.clamp(4.0, 400.0);
        let max_s = cfg.max_marker_size.max(min_s).min(600.0);
        let w_min = raw_weights.iter().copied().fold(f64::INFINITY, f64::min);
        let w_max = raw_weights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sizes: Vec<f64> = raw_weights
            .iter()
            .map(|&w| {
                if (w_max - w_min).abs() <= 1e-12 {
                    0.5 * (min_s + max_s)
                } else {
                    let t = ((w - w_min) / (w_max - w_min)).clamp(0.0, 1.0);
                    min_s + t * (max_s - min_s)
                }
            })
            .collect();
        max_marker_half_pt = sizes
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .sqrt()
            .mul_add(0.5, 0.3);

        let est_xs: Vec<f64> = studies.iter().map(|s| s.1).collect();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: est_xs,
            y: study_ys,
            sizes,
            color: study_color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Square,
            edgecolor: Some(theme.axes_facecolor),
            edgewidth: 0.6,
            alpha: 0.96,
            label: None,
            zorder,
            source_len: None,
            source_indices: None,
        });
    }

    // 5. Pooled summary diamond polygon(s) at the bottom.
    for (j, &(_, est, lo, hi)) in summaries.iter().enumerate() {
        let cy = summary_ys[j];
        let half_h = 0.28;
        let pts = vec![[lo, cy], [est, cy + half_h], [hi, cy], [est, cy - half_h]];
        ax.patches.push(PatchSpec::Polygon {
            points: pts,
            facecolor: summary_color,
            edgecolor: Some(theme.axes_edgecolor),
            edgewidth: 0.7,
            alpha: 0.92,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    // 6. Right-aligned numeric CI text annotations ("1.42 [1.10, 1.74]") & axis limits.
    let x_span = if min_x.is_finite() && max_x.is_finite() {
        (max_x - min_x).max(1e-3)
    } else {
        1.0
    };
    let decimals = cfg.decimals.min(6);
    let fontsize = if cfg.fontsize.is_finite() && cfg.fontsize > 0.0 {
        cfg.fontsize
    } else {
        8.0
    };

    if cfg.show_ci_text {
        let formatted_texts: Vec<(f64, String)> = all_rows_for_text
            .iter()
            .map(|&(row_y, est, lo, hi)| {
                (
                    row_y,
                    format!("{est:.decimals$} [{lo:.decimals$}, {hi:.decimals$}]"),
                )
            })
            .collect();

        // Reserve a right-margin label column wide enough for the longest CI annotation
        // plus symbol/whisker clearance so right-aligned labels never collide with long
        // upper confidence whiskers on narrow subplots.
        const NARROW_SUBPLOT_WIDTH_PT: f64 = 165.0;
        const MIN_DATA_BUDGET_PT: f64 = 65.0;
        let max_text_w_pt = formatted_texts
            .iter()
            .map(|(_, txt)| {
                measure_text_size_for_family(txt, fontsize, false, theme.primary_font_family()).0
            })
            .fold(0.0_f64, f64::max)
            * 1.06;
        let symbol_radius_pt = max_marker_half_pt.max(0.5 * whisker_lw).max(1.5);
        let gap_pt = 6.0_f64.max(0.75 * fontsize);
        let right_pad_pt = 4.0_f64.max(0.45 * fontsize);
        let col_pt = symbol_radius_pt + gap_pt + max_text_w_pt;
        let total_right_pt = col_pt + right_pad_pt;
        let data_budget_pt = (NARROW_SUBPLOT_WIDTH_PT - total_right_pt).max(MIN_DATA_BUDGET_PT);

        let left_pad = 0.10 * x_span;
        let data_span = left_pad + x_span;
        let text_offset = (data_span * (col_pt / data_budget_pt)).max(0.50 * x_span);
        let right_edge_pad = (data_span * (right_pad_pt / data_budget_pt)).max(0.04 * x_span);

        let text_x = match ax.config.xlim {
            Some((x0, x1)) if x1 > max_x => {
                let lim_pad = right_edge_pad.min(0.05 * (x1 - x0).max(1e-3));
                (x1 - lim_pad).max(max_x + 0.04 * x_span)
            }
            _ => max_x + text_offset,
        };

        for (row_y, txt) in formatted_texts {
            ax.annotations.push(make_annotation(
                txt,
                text_x,
                row_y,
                theme.label_color,
                fontsize,
                TextAlign::Right,
            ));
        }
        if ax.config.xlim.is_none() {
            ax.config.xlim = Some((min_x - left_pad, text_x + right_edge_pad));
        }
    } else if ax.config.xlim.is_none() {
        ax.config.xlim = Some((min_x - 0.10 * x_span, max_x + 0.10 * x_span));
    }

    let y_min = yticks.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = yticks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if ax.config.ylim.is_none() && y_min.is_finite() && y_max.is_finite() {
        ax.config.ylim = Some((y_min - 0.7, y_max + 0.7));
    }

    ax.config.yticks = Some(yticks);
    ax.config.yticklabels = Some(yticklabels);
    if ax.config.grid_y.is_none() {
        ax.config.grid_y = Some(false);
    }
    if ax.config.xlabel.is_none() {
        ax.config.xlabel = Some(
            cfg.xlabel
                .clone()
                .unwrap_or_else(|| "Effect Size (95% CI)".to_string()),
        );
    }

    Ok(())
}

// ===========================================================================
// 3. Normal Q-Q Plot
// ===========================================================================

/// Configuration for a publication-grade Normal Q-Q plot ([`apply_qqplot`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QqPlotConfig {
    /// Use robust Q1–Q3 quartile reference line when `true` (default, matching R `qqline`),
    /// or ordinary least-squares (OLS) fit when `false`.
    pub quartile_line: bool,
    /// Draw pointwise normal confidence envelope around the reference line (default `true`).
    pub show_ci: bool,
    /// Confidence level in `(0, 1)` for the pointwise envelope (default `0.95`).
    pub ci_level: f64,
    /// Empirical quantile scatter marker color (default theme primary cycle color).
    pub point_color: Option<Color>,
    /// Reference line color (default crimson/accent).
    pub line_color: Option<Color>,
    /// Confidence envelope fill color (default matches `line_color` at low alpha).
    pub band_color: Option<Color>,
    /// Marker area in `pt^2` (default `20.0`).
    pub marker_size: f64,
    /// Reference line width in pt (default `1.4`).
    pub linewidth: f64,
    /// Scatter point opacity in `[0.0, 1.0]` (default `0.82`).
    pub alpha: f32,
    /// Confidence envelope fill opacity in `[0.0, 1.0]` (default `0.18`).
    pub band_alpha: f32,
}

impl Default for QqPlotConfig {
    fn default() -> Self {
        Self {
            quartile_line: true,
            show_ci: true,
            ci_level: 0.95,
            point_color: None,
            line_color: None,
            band_color: None,
            marker_size: 20.0,
            linewidth: 1.4,
            alpha: 0.82,
            band_alpha: 0.18,
        }
    }
}

/// Emit a native publication-ready Normal Q-Q plot into `ax`.
///
/// Uses Blom's normal plotting positions (`ppoints`) and the pure-Rust Acklam
/// inverse normal CDF ([`norm_ppf`]), plots empirical sorted quantiles vs
/// theoretical standard normal quantiles, adds a Q1–Q3 quartile or OLS reference
/// line, and optionally draws a pointwise confidence envelope via
/// [`SeriesSpec::FillBetween`].
pub fn apply_qqplot(
    ax: &mut AxesSpec,
    samples: &[f64],
    cfg: &QqPlotConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if !cfg.ci_level.is_finite() || cfg.ci_level <= 0.0 || cfg.ci_level >= 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "qqplot: ci_level must be in (0, 1), got {}",
            cfg.ci_level
        )));
    }

    let mut y_sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if y_sorted.len() < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "qqplot: requires at least 2 finite samples, got {}",
            y_sorted.len()
        )));
    }
    y_sorted.sort_by(f64::total_cmp);

    let n = y_sorted.len();
    let nf = n as f64;
    // R `ppoints` / Blom's normal plotting positions.
    let a = if n <= 10 { 0.375 } else { 0.5 };
    let denom = nf + 1.0 - 2.0 * a;

    let mut probs = Vec::with_capacity(n);
    let mut z_theo = Vec::with_capacity(n);
    for i in 0..n {
        let p = ((i as f64) + 1.0 - a) / denom;
        probs.push(p);
        z_theo.push(norm_ppf(p));
    }

    // Fit reference line y = slope * z + intercept.
    let compute_ols = || -> (f64, f64) {
        let z_mean = z_theo.iter().sum::<f64>() / nf;
        let y_mean = y_sorted.iter().sum::<f64>() / nf;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for (&z, &y) in z_theo.iter().zip(y_sorted.iter()) {
            let dz = z - z_mean;
            sxx += dz * dz;
            sxy += dz * (y - y_mean);
        }
        let slope = if sxx > 1e-15 { sxy / sxx } else { 0.0 };
        let intercept = y_mean - slope * z_mean;
        (slope, intercept)
    };

    let (slope, intercept) = if cfg.quartile_line {
        let q25 = sorted_quantile(&y_sorted, 0.25);
        let q75 = sorted_quantile(&y_sorted, 0.75);
        let z25 = norm_ppf(0.25);
        let z75 = norm_ppf(0.75);
        let s = (q75 - q25) / (z75 - z25);
        if s.is_finite() && s > 1e-12 {
            (s, q25 - s * z25)
        } else {
            compute_ols()
        }
    } else {
        compute_ols()
    };

    let dark = is_dark_theme(theme);
    let point_color = cfg
        .point_color
        .unwrap_or_else(|| ax.next_cycle_color(theme));
    let line_color = cfg.line_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xf0, 0x6a, 0x5c)
        } else {
            Color::from_srgb_u8(0xd6, 0x45, 0x41)
        }
    });
    let band_color = cfg.band_color.unwrap_or(line_color);

    // 1. Optional pointwise confidence envelope (drawn underneath reference line & points).
    if cfg.show_ci {
        let z_crit = norm_ppf(0.5 + 0.5 * cfg.ci_level);
        let mut y_lo = Vec::with_capacity(n);
        let mut y_hi = Vec::with_capacity(n);
        for (&p, &z) in probs.iter().zip(z_theo.iter()) {
            let y_hat = slope * z + intercept;
            let pdf = norm_pdf(z).max(1e-12);
            let se = (slope.abs() / pdf) * (p * (1.0 - p) / nf).sqrt();
            y_lo.push(y_hat - z_crit * se);
            y_hi.push(y_hat + z_crit * se);
        }
        let ci_pct = (cfg.ci_level * 100.0).round() as i32;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::FillBetween {
            x: z_theo.clone(),
            y1: y_lo,
            y2: y_hi,
            color: band_color,
            alpha: cfg.band_alpha.clamp(0.0, 1.0),
            edgecolor: None,
            edgewidth: 0.0,
            label: Some(format!("{ci_pct}% CI")),
            hatch: HatchPattern::None,
            zorder,
        });
    }

    // 2. Reference line across the theoretical quantile range.
    let z0 = z_theo[0];
    let z1 = z_theo[n - 1];
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.4
    };
    let zorder_line = ax.series.len() as i32;
    ax.series.push(SeriesSpec::Line {
        x: vec![z0, z1],
        y: vec![slope * z0 + intercept, slope * z1 + intercept],
        label: Some("Reference".to_string()),
        color: line_color,
        linewidth: lw,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha: 0.92,
        step: StepMode::None,
        zorder: zorder_line,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });

    // 3. Empirical vs theoretical quantile scatter points.
    let size = if cfg.marker_size.is_finite() && cfg.marker_size > 0.0 {
        cfg.marker_size
    } else {
        20.0
    };
    let zorder_pts = ax.series.len() as i32;
    ax.series.push(SeriesSpec::Scatter {
        x: z_theo,
        y: y_sorted,
        sizes: vec![size],
        color: point_color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: Some(theme.axes_facecolor),
        edgewidth: 0.4,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: Some("Sample".to_string()),
        zorder: zorder_pts,
        source_len: None,
        source_indices: None,
    });

    if ax.config.xlabel.is_none() {
        ax.config.xlabel = Some("Theoretical Quantiles".to_string());
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = Some("Sample Quantiles".to_string());
    }

    Ok(())
}

// ===========================================================================
// 4. Bland-Altman Method Comparison Plot
// ===========================================================================

/// Configuration for a publication-grade Bland-Altman method comparison plot
/// ([`apply_bland_altman`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlandAltmanConfig {
    /// Standard-deviation multiplier for limits of agreement (default `1.96` for 95% LOA).
    pub loa_sd: f64,
    /// Draw subtle shaded band between lower and upper LOA (default `true`).
    pub show_band: bool,
    /// Draw clean right-edge numeric text annotations for Mean bias and ±LOA (default `true`).
    pub show_annotations: bool,
    /// Number of decimal places for numeric annotations (default `2`).
    pub decimals: usize,
    /// Scatter point color (default theme primary cycle color).
    pub point_color: Option<Color>,
    /// Mean bias solid horizontal line color (default steel blue / teal).
    pub mean_color: Option<Color>,
    /// Limits-of-agreement dashed line color (default crimson / ember).
    pub loa_color: Option<Color>,
    /// Shaded LOA band fill color (default matches `loa_color`).
    pub band_color: Option<Color>,
    /// Scatter marker area in `pt^2` (default `24.0`).
    pub marker_size: f64,
    /// Scatter point opacity in `[0.0, 1.0]` (default `0.80`).
    pub alpha: f32,
    /// Shaded LOA band opacity in `[0.0, 1.0]` (default `0.10`).
    pub band_alpha: f32,
    /// Font size in pt for right-edge annotations (default `7.8`).
    pub fontsize: f64,
}

impl Default for BlandAltmanConfig {
    fn default() -> Self {
        Self {
            loa_sd: 1.96,
            show_band: true,
            show_annotations: true,
            decimals: 2,
            point_color: None,
            mean_color: None,
            loa_color: None,
            band_color: None,
            marker_size: 24.0,
            alpha: 0.80,
            band_alpha: 0.10,
            fontsize: 7.8,
        }
    }
}

/// Emit a native publication-ready Bland-Altman method-comparison plot into `ax`.
///
/// Plots `(m1 + m2) / 2` on the x-axis vs `m1 - m2` on the y-axis, adds a solid
/// horizontal mean-bias line, dashed `bias ± loa_sd * sd` limits-of-agreement
/// lines, an optional shaded LOA [`PatchSpec::HSpan`], clean right-edge numeric
/// annotations (`Mean`, `+1.96 SD`, `-1.96 SD`), and clean axis labels.
pub fn apply_bland_altman(
    ax: &mut AxesSpec,
    m1: &[f64],
    m2: &[f64],
    cfg: &BlandAltmanConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if m1.len() != m2.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bland_altman: m1 length ({}) != m2 length ({})",
            m1.len(),
            m2.len()
        )));
    }
    if !cfg.loa_sd.is_finite() || cfg.loa_sd <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "bland_altman: loa_sd must be finite and > 0, got {}",
            cfg.loa_sd
        )));
    }

    let mut means = Vec::with_capacity(m1.len());
    let mut diffs = Vec::with_capacity(m1.len());
    for (&a, &b) in m1.iter().zip(m2.iter()) {
        if a.is_finite() && b.is_finite() {
            means.push(0.5 * (a + b));
            diffs.push(a - b);
        }
    }
    if means.len() < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "bland_altman: requires at least 2 finite paired observations, got {}",
            means.len()
        )));
    }

    let n = means.len() as f64;
    let bias = diffs.iter().sum::<f64>() / n;
    let var = diffs
        .iter()
        .map(|&d| {
            let delta = d - bias;
            delta * delta
        })
        .sum::<f64>()
        / (n - 1.0);
    let sd = var.max(0.0).sqrt();
    let upper_loa = bias + cfg.loa_sd * sd;
    let lower_loa = bias - cfg.loa_sd * sd;

    let dark = is_dark_theme(theme);
    let point_color = cfg
        .point_color
        .unwrap_or_else(|| ax.next_cycle_color(theme));
    let mean_color = cfg.mean_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x5e, 0xc2, 0xb0)
        } else {
            Color::from_srgb_u8(0x2b, 0x5b, 0x84)
        }
    });
    let loa_color = cfg.loa_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xf0, 0x6a, 0x5c)
        } else {
            Color::from_srgb_u8(0xc0, 0x39, 0x2b)
        }
    });
    let band_color = cfg.band_color.unwrap_or(loa_color);

    // 1. Subtle shaded LOA band.
    if cfg.show_band {
        ax.patches.push(PatchSpec::HSpan {
            ymin: lower_loa,
            ymax: upper_loa,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: band_color,
            alpha: cfg.band_alpha.clamp(0.0, 1.0),
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
    }

    // 2. Solid mean bias line + dashed ±LOA lines.
    ax.patches.push(PatchSpec::HLine {
        y: bias,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: mean_color,
        linewidth: 1.4,
        linestyle: LineStyle::Solid,
        alpha: 0.92,
        label: Some("Mean bias".to_string()),
        zorder: None,
    });
    ax.patches.push(PatchSpec::HLine {
        y: upper_loa,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: loa_color,
        linewidth: 1.1,
        linestyle: LineStyle::Dashed,
        alpha: 0.85,
        label: Some(format!("±{:.2} SD", cfg.loa_sd)),
        zorder: None,
    });
    ax.patches.push(PatchSpec::HLine {
        y: lower_loa,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: loa_color,
        linewidth: 1.1,
        linestyle: LineStyle::Dashed,
        alpha: 0.85,
        label: None,
        zorder: None,
    });

    let x_min = means.iter().copied().fold(f64::INFINITY, f64::min);
    let x_max = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let d_min = diffs.iter().copied().fold(f64::INFINITY, f64::min);
    let d_max = diffs.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let x_span = (x_max - x_min).max(1e-3);
    let y_lo = d_min.min(lower_loa);
    let y_hi = d_max.max(upper_loa);
    let y_span = (y_hi - y_lo).max(1e-3);

    // 3. Scatter of paired (mean, difference).
    let size = if cfg.marker_size.is_finite() && cfg.marker_size > 0.0 {
        cfg.marker_size
    } else {
        24.0
    };
    let zorder = ax.series.len() as i32;
    ax.series.push(SeriesSpec::Scatter {
        x: means,
        y: diffs,
        sizes: vec![size],
        color: point_color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: Some(theme.axes_facecolor),
        edgewidth: 0.4,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: Some("Observations".to_string()),
        zorder,
        source_len: None,
        source_indices: None,
    });

    // 4. Right-edge numeric annotations (Mean, +1.96 SD, -1.96 SD).
    if cfg.show_annotations {
        let decimals = cfg.decimals.min(6);
        let fontsize = if cfg.fontsize.is_finite() && cfg.fontsize > 0.0 {
            cfg.fontsize
        } else {
            7.8
        };
        let label_x = x_max + 0.25 * x_span;
        let y_off = 0.03 * y_span;

        ax.annotations.push(make_annotation(
            format!("Mean: {bias:.decimals$}"),
            label_x,
            bias + y_off,
            mean_color,
            fontsize,
            TextAlign::Right,
        ));
        ax.annotations.push(make_annotation(
            format!("+{:.2} SD: {upper_loa:.decimals$}", cfg.loa_sd),
            label_x,
            upper_loa + y_off,
            loa_color,
            fontsize,
            TextAlign::Right,
        ));
        ax.annotations.push(make_annotation(
            format!("-{:.2} SD: {lower_loa:.decimals$}", cfg.loa_sd),
            label_x,
            lower_loa - 1.5 * y_off,
            loa_color,
            fontsize,
            TextAlign::Right,
        ));

        if ax.config.xlim.is_none() {
            ax.config.xlim = Some((x_min - 0.06 * x_span, x_max + 0.28 * x_span));
        }
    }
    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((y_lo - 0.16 * y_span, y_hi + 0.16 * y_span));
    }

    if ax.config.xlabel.is_none() {
        ax.config.xlabel = Some("Mean of Methods".to_string());
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = Some("Difference (Method 1 - Method 2)".to_string());
    }

    Ok(())
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{FigureSpec, GridCell};

    fn fresh_axes() -> AxesSpec {
        AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )
    }

    #[test]
    fn acklam_norm_ppf_matches_known_z_scores_and_edges() {
        let cases: &[(f64, f64)] = &[
            (0.5, 0.0),
            (0.841_344_746_068_542_9, 1.0),
            (0.158_655_253_931_457_07, -1.0),
            (0.975, 1.959_963_984_540_054),
            (0.025, -1.959_963_984_540_054),
            (0.995, 2.575_829_303_548_900_4),
            (0.005, -2.575_829_303_548_900_4),
            (0.999, 3.090_232_306_167_813),
            (0.001, -3.090_232_306_167_813),
            (0.999_999, 4.753_424_308_822_899),
            (1.0e-6, -4.753_424_308_822_899),
            (0.75, 0.674_489_750_196_081_7),
            (0.25, -0.674_489_750_196_081_7),
        ];
        for &(p, expected) in cases {
            let got = norm_ppf(p);
            assert!(
                (got - expected).abs() < 1e-8,
                "norm_ppf({p}) = {got}, expected {expected}"
            );
        }

        // Exact antisymmetry around 0.5
        for p in [0.0005, 0.01, 0.02425, 0.1, 0.33, 0.49] {
            let a = norm_ppf(p);
            let b = norm_ppf(1.0 - p);
            assert!(
                (a + b).abs() < 1e-12,
                "symmetry failed at p={p}: {a} vs {b}"
            );
        }

        // Edge cases
        assert!(norm_ppf(0.0).is_infinite() && norm_ppf(0.0).is_sign_negative());
        assert!(norm_ppf(1.0).is_infinite() && norm_ppf(1.0).is_sign_positive());
        assert!(norm_ppf(-0.1).is_nan());
        assert!(norm_ppf(1.1).is_nan());
        assert!(norm_ppf(f64::NAN).is_nan());

        // PDF sanity at z = 0 and z = 1
        assert!((norm_pdf(0.0) - 0.398_942_280_401_432_7).abs() < 1e-12);
        assert!((norm_pdf(1.0) - 0.241_970_724_519_143_37).abs() < 1e-12);
    }

    #[test]
    fn volcano_partitions_up_down_ns_thresholds_and_top_labels() {
        let mut ax = fresh_axes();
        let theme = Theme::ultraplot();
        let fc = [-2.8, -1.5, -0.4, 0.2, 1.4, 3.1, f64::NAN, 2.0];
        let pvals = [1e-9, 0.01, 0.001, 0.8, 0.02, 0.0, 0.01, 0.5];
        let names = [
            "GENE_D1", "GENE_D2", "MID1", "MID2", "GENE_U2", "GENE_U1", "BAD", "NS_FC",
        ];

        let cfg = VolcanoConfig {
            fc_thresh: 1.0,
            p_thresh: 0.05,
            top_n_labels: 3,
            ..VolcanoConfig::default()
        };
        apply_volcano(&mut ax, &fc, &pvals, Some(&names), &cfg, &theme).unwrap();

        // 3 scatter series: NS, Down, Up
        assert_eq!(ax.series.len(), 3);
        let counts: Vec<(&str, usize)> = ax
            .series
            .iter()
            .map(|s| match s {
                SeriesSpec::Scatter { x, label, .. } => (label.as_deref().unwrap_or(""), x.len()),
                other => panic!("expected Scatter, got {other:?}"),
            })
            .collect();
        // Finite points:
        //   Up: (1.4, 0.02), (3.1, 0.0 -> clamped 1e-300) => 2
        //   Down: (-2.8, 1e-9), (-1.5, 0.01) => 2
        //   NS: (-0.4, 0.001), (0.2, 0.8), (2.0, 0.5) => 3
        assert_eq!(counts, vec![("NS", 3), ("Down", 2), ("Up", 2)]);

        // Up series should have p=0.0 clamped safely to -log10(1e-300) = 300.0
        if let SeriesSpec::Scatter { y, .. } = &ax.series[2] {
            assert!(y.iter().all(|v| v.is_finite()));
            assert!((y[1] - 300.0).abs() < 1e-9);
        }

        // 1 HLine + 2 VLines for thresholds
        assert_eq!(ax.patches.len(), 3);
        assert!(matches!(ax.patches[0], PatchSpec::HLine { .. }));
        assert!(matches!(ax.patches[1], PatchSpec::VLine { .. }));
        assert!(matches!(ax.patches[2], PatchSpec::VLine { .. }));

        // Top-3 ranked significant gene annotations: GENE_U1 (p=0), GENE_D1 (1e-9), GENE_D2 (0.01)
        assert_eq!(ax.annotations.len(), 3);
        assert_eq!(ax.annotations[0].text, "GENE_U1");
        assert_eq!(ax.annotations[1].text, "GENE_D1");
        assert_eq!(ax.annotations[2].text, "GENE_D2");

        // Automatic legend entries for all 3 groups + clean default axis labels
        assert_eq!(ax.auto_legend_entries().len(), 3);
        assert_eq!(ax.config.xlabel.as_deref(), Some("log2 Fold Change"));
        assert_eq!(ax.config.ylabel.as_deref(), Some("-log10(p-value)"));
        assert!(ax.validate().is_ok());

        // Length mismatch rejected
        let mut ax_err = fresh_axes();
        assert!(matches!(
            apply_volcano(&mut ax_err, &[1.0, 2.0], &[0.05], None, &cfg, &theme),
            Err(CoreError::DataLengthMismatch(_))
        ));
    }

    #[test]
    fn forest_emits_whiskers_weight_squares_pooled_diamond_and_ci_text() {
        let mut ax = fresh_axes();
        let theme = Theme::ultraplot();
        let entries = vec![
            ForestEntry::new("Smith 2021", 1.42, 1.10, 1.74).with_weight(12.0),
            ForestEntry::new("Patel 2022", 1.18, 0.92, 1.51).with_weight(28.0),
            ForestEntry::new("Chen 2023", 1.65, 1.20, 2.25).with_weight(8.0),
        ];
        let cfg = ForestConfig {
            null_value: 1.0,
            show_pooled: true,
            pooled_label: "Fixed-Effect Overall".to_string(),
            ..ForestConfig::default()
        };
        apply_forest(&mut ax, &entries, &cfg, &theme).unwrap();

        // 3 study ErrorBar whiskers + 1 Square Scatter series = 4 series
        assert_eq!(ax.series.len(), 4);
        assert!(matches!(ax.series[0], SeriesSpec::ErrorBar { .. }));
        match &ax.series[3] {
            SeriesSpec::Scatter {
                marker, sizes, x, ..
            } => {
                assert_eq!(*marker, MarkerShape::Square);
                assert_eq!(x.len(), 3);
                assert_eq!(sizes.len(), 3);
                // Patel 2022 has highest weight (28.0) -> largest square; Chen (8.0) -> smallest
                assert!(sizes[1] > sizes[0] && sizes[0] > sizes[2]);
            }
            other => panic!("expected square Scatter, got {other:?}"),
        }

        // Patches: VLine (null=1.0) + separator HLine + pooled Polygon diamond
        assert_eq!(ax.patches.len(), 3);
        assert!(matches!(
            ax.patches[0],
            PatchSpec::VLine { x, .. } if (x - 1.0).abs() < 1e-12
        ));
        assert!(matches!(ax.patches[1], PatchSpec::HLine { .. }));
        assert!(matches!(
            &ax.patches[2],
            PatchSpec::Polygon { points, .. } if points.len() == 4
        ));

        // 4 y-axis study + pooled labels and 4 right-aligned CI text annotations
        assert_eq!(
            ax.config.yticklabels.as_deref(),
            Some(
                [
                    "Smith 2021".to_string(),
                    "Patel 2022".to_string(),
                    "Chen 2023".to_string(),
                    "Fixed-Effect Overall".to_string(),
                ]
                .as_slice()
            )
        );
        assert_eq!(ax.annotations.len(), 4);
        assert_eq!(ax.annotations[0].text, "1.42 [1.10, 1.74]");
        assert_eq!(ax.annotations[0].align, TextAlign::Right);
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn forest_narrow_subplot_ci_text_clears_long_upper_whisker_and_symbol() {
        let mut ax = fresh_axes();
        let theme = Theme::ultraplot();
        // Long upper whisker on Study C plus wide 3-decimal negative CI strings.
        let entries = vec![
            ForestEntry::new("Study A", -1.250, -2.410, -0.090).with_weight(10.0),
            ForestEntry::new("Study B", 0.340, -0.820, 1.500).with_weight(35.0),
            ForestEntry::new("Study C", 1.850, 0.250, 4.950).with_weight(18.0),
        ];
        let cfg = ForestConfig {
            null_value: 0.0,
            decimals: 3,
            show_pooled: true,
            max_marker_size: 144.0, // half-width = 6.0 pt
            fontsize: 8.5,
            ..ForestConfig::default()
        };
        apply_forest(&mut ax, &entries, &cfg, &theme).unwrap();

        let (x0, x1) = ax.config.xlim.expect("apply_forest must set xlim");
        let total_span = x1 - x0;
        assert!(total_span > 0.0);

        let max_upper_whisker = 4.950_f64;
        let max_symbol_half_pt = 0.5 * 144.0_f64.sqrt() + 0.3;

        // Verify zero horizontal collision even on a narrow 180 pt (~2.5 in) subplot.
        let narrow_plot_width_pt = 180.0_f64;
        let whisker_right_pt =
            ((max_upper_whisker - x0) / total_span) * narrow_plot_width_pt + max_symbol_half_pt;

        for ann in &ax.annotations {
            assert_eq!(ann.align, TextAlign::Right);
            let anchor_pt = ((ann.x - x0) / total_span) * narrow_plot_width_pt;
            let text_w_pt = measure_text_size_for_family(
                &ann.text,
                cfg.fontsize,
                false,
                theme.primary_font_family(),
            )
            .0;
            let text_left_pt = anchor_pt - text_w_pt;
            assert!(
                text_left_pt > whisker_right_pt,
                "CI text {:?} (left={text_left_pt:.2} pt) overlaps upper whisker+symbol ({whisker_right_pt:.2} pt) on {narrow_plot_width_pt} pt subplot",
                ann.text
            );
            assert!(
                anchor_pt <= narrow_plot_width_pt,
                "CI text anchor ({anchor_pt:.2} pt) must stay inside right spine ({narrow_plot_width_pt} pt)"
            );
        }
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn qqplot_emits_envelope_reference_line_and_sorted_quantiles() {
        let mut ax = fresh_axes();
        let theme = Theme::ultraplot();
        // Construct exact normal quantiles of N(5.0, 2.0^2)
        let n = 40usize;
        let samples: Vec<f64> = (0..n)
            .map(|i| {
                let p = (i as f64 + 0.5) / (n as f64);
                5.0 + 2.0 * norm_ppf(p)
            })
            .rev() // unsorted input to verify sorting
            .collect();

        apply_qqplot(&mut ax, &samples, &QqPlotConfig::default(), &theme).unwrap();

        // FillBetween (CI) + Line (Reference) + Scatter (Sample)
        assert_eq!(ax.series.len(), 3);
        match &ax.series[0] {
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                assert_eq!(x.len(), n);
                for i in 0..n {
                    assert!(y1[i] < y2[i], "CI band must have y1 < y2 at {i}");
                }
            }
            other => panic!("expected FillBetween, got {other:?}"),
        }
        match &ax.series[1] {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.len(), 2);
                let fitted_slope = (y[1] - y[0]) / (x[1] - x[0]);
                let fitted_intercept = y[0] - fitted_slope * x[0];
                assert!(
                    (fitted_slope - 2.0).abs() < 0.08,
                    "expected slope ~2.0, got {fitted_slope}"
                );
                assert!(
                    (fitted_intercept - 5.0).abs() < 0.08,
                    "expected intercept ~5.0, got {fitted_intercept}"
                );
            }
            other => panic!("expected Line, got {other:?}"),
        }
        match &ax.series[2] {
            SeriesSpec::Scatter { x, y, .. } => {
                assert_eq!(x.len(), n);
                assert!(y.windows(2).all(|w| w[0] <= w[1]));
            }
            other => panic!("expected Scatter, got {other:?}"),
        }

        assert_eq!(ax.config.xlabel.as_deref(), Some("Theoretical Quantiles"));
        assert_eq!(ax.config.ylabel.as_deref(), Some("Sample Quantiles"));
        assert!(ax.validate().is_ok());

        // Fewer than 2 finite samples returns error
        let mut ax_small = fresh_axes();
        assert!(
            apply_qqplot(
                &mut ax_small,
                &[1.0, f64::NAN],
                &QqPlotConfig::default(),
                &theme
            )
            .is_err()
        );
    }

    #[test]
    fn bland_altman_computes_bias_loa_band_and_annotations() {
        let mut ax = fresh_axes();
        let theme = Theme::ultraplot();
        let m1 = [10.2, 12.5, 14.1, 16.0, 18.4, 20.1, 22.3, 24.0];
        let m2 = [9.8, 12.0, 14.3, 15.2, 17.9, 19.6, 21.5, 23.4];

        apply_bland_altman(&mut ax, &m1, &m2, &BlandAltmanConfig::default(), &theme).unwrap();

        let diffs: Vec<f64> = m1.iter().zip(m2.iter()).map(|(a, b)| a - b).collect();
        let expected_bias = diffs.iter().sum::<f64>() / (diffs.len() as f64);
        let expected_sd = (diffs
            .iter()
            .map(|d| (d - expected_bias).powi(2))
            .sum::<f64>()
            / ((diffs.len() - 1) as f64))
            .sqrt();
        let expected_upper = expected_bias + 1.96 * expected_sd;
        let expected_lower = expected_bias - 1.96 * expected_sd;

        // 1 HSpan + 3 HLines (mean, +1.96 SD, -1.96 SD)
        assert_eq!(ax.patches.len(), 4);
        match &ax.patches[0] {
            PatchSpec::HSpan { ymin, ymax, .. } => {
                assert!((*ymin - expected_lower).abs() < 1e-12);
                assert!((*ymax - expected_upper).abs() < 1e-12);
            }
            other => panic!("expected HSpan, got {other:?}"),
        }
        match &ax.patches[1] {
            PatchSpec::HLine { y, linestyle, .. } => {
                assert!((*y - expected_bias).abs() < 1e-12);
                assert_eq!(*linestyle, LineStyle::Solid);
            }
            other => panic!("expected solid mean HLine, got {other:?}"),
        }
        match &ax.patches[2] {
            PatchSpec::HLine { y, linestyle, .. } => {
                assert!((*y - expected_upper).abs() < 1e-12);
                assert_eq!(*linestyle, LineStyle::Dashed);
            }
            other => panic!("expected dashed upper LOA HLine, got {other:?}"),
        }
        match &ax.patches[3] {
            PatchSpec::HLine { y, linestyle, .. } => {
                assert!((*y - expected_lower).abs() < 1e-12);
                assert_eq!(*linestyle, LineStyle::Dashed);
            }
            other => panic!("expected dashed lower LOA HLine, got {other:?}"),
        }

        // 1 scatter series with paired (mean, diff)
        assert_eq!(ax.series.len(), 1);
        match &ax.series[0] {
            SeriesSpec::Scatter { x, y, .. } => {
                assert_eq!(x.len(), m1.len());
                assert!((x[0] - 10.0).abs() < 1e-12);
                assert!((y[0] - 0.4).abs() < 1e-12);
            }
            other => panic!("expected Scatter, got {other:?}"),
        }

        // 3 right-edge numeric annotations
        assert_eq!(ax.annotations.len(), 3);
        assert!(ax.annotations[0].text.starts_with("Mean:"));
        assert!(ax.annotations[1].text.starts_with("+1.96 SD:"));
        assert!(ax.annotations[2].text.starts_with("-1.96 SD:"));
        assert!(ax.validate().is_ok());

        // FigureSpec JSON round-trip check
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0] = ax;
        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert!(decoded.validate().is_ok());
        assert_eq!(decoded.axes[0].series.len(), 1);
        assert_eq!(decoded.axes[0].patches.len(), 4);
        assert_eq!(decoded.axes[0].annotations.len(), 3);
    }
}
