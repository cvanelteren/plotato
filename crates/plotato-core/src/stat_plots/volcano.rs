use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, LineStyle, MarkerShape, TextAlign, Theme};
use serde::{Deserialize, Serialize};

use super::make_annotation;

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
            dash_pattern: None,
            dash_offset: None,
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
                dash_pattern: None,
                dash_offset: None,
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
                dash_pattern: None,
                dash_offset: None,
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
