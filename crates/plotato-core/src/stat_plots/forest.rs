use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, measure_text_size_for_family,
};
use serde::{Deserialize, Serialize};

use super::make_annotation;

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
            dash_pattern: None,
            dash_offset: None,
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
            dash_pattern: None,
            dash_offset: None,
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
