use crate::categorical::{compute_beeswarm_offsets, compute_beeswarm_offsets_elliptical};
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::stats::{compute_box_stats, compute_kde};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};
use serde::{Deserialize, Serialize};

/// Configuration for a publication-grade raincloud plot (half-KDE cloud + compact
/// quartile boxplot + deterministic beeswarm/jittered rain scatter).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RaincloudConfig {
    /// Draw classic horizontal rainclouds (values on x, categories on y) when `true`
    /// (default `true`). Set to `false` for vertical rainclouds.
    pub horizontal: bool,
    /// Maximum height/width of each half-violin KDE cloud in category units (default `0.38`).
    pub width: f64,
    /// Compact quartile box thickness in category units (default `0.10`).
    pub box_width: f64,
    /// Positive-side baseline offset of the half-violin cloud from each category center (default `0.07`).
    pub cloud_offset: f64,
    /// Negative-side center offset of the raw-observation rain band from each category center (default `0.24`).
    pub rain_offset: f64,
    /// Maximum half-spread of the deterministic rain scatter band (default `0.10`).
    pub jitter: f64,
    /// Half-violin cloud fill opacity in `[0.0, 1.0]` (default `0.68`).
    pub cloud_alpha: f32,
    /// Raw observation rain scatter opacity in `[0.0, 1.0]` (default `0.72`).
    pub rain_alpha: f32,
    /// Quartile box fill opacity in `[0.0, 1.0]` (default `0.92`).
    pub box_alpha: f32,
    /// Rain scatter marker area in `pt^2` (default `14.0`).
    pub marker_size: f64,
    /// Render the smooth half-violin KDE cloud (default `true`).
    pub show_cloud: bool,
    /// Render the compact quartile box, whiskers, and bold median line (default `true`).
    pub show_box: bool,
    /// Render the deterministic beeswarm/jittered raw observation points (default `true`).
    pub show_rain: bool,
    /// Render a contrasting diamond mean marker on top of the quartile box (default `false`).
    pub show_means: bool,
    /// Number of KDE evaluation points per cloud (default `128`).
    pub kde_points: usize,
    /// Deterministic tie-breaking seed for rain scatter placement (default `0`).
    pub seed: u64,
    /// Optional explicit category centers (defaults to `0.0, 1.0, ...`).
    pub positions: Option<Vec<f64>>,
    /// Optional per-group fill colors (cycles if shorter than groups; defaults to axes/theme color cycle).
    pub colors: Option<Vec<Color>>,
    /// Optional outline stroke color for clouds, boxes, and whiskers (defaults to `theme.axes_edgecolor`).
    pub edgecolor: Option<Color>,
    /// Outline stroke width in pt (default `1.0`).
    pub edgewidth: f64,
}

impl Default for RaincloudConfig {
    fn default() -> Self {
        Self {
            horizontal: true,
            width: 0.38,
            box_width: 0.10,
            cloud_offset: 0.07,
            rain_offset: 0.24,
            jitter: 0.10,
            cloud_alpha: 0.68,
            rain_alpha: 0.72,
            box_alpha: 0.92,
            marker_size: 14.0,
            show_cloud: true,
            show_box: true,
            show_rain: true,
            show_means: false,
            kde_points: 128,
            seed: 0,
            positions: None,
            colors: None,
            edgecolor: None,
            edgewidth: 1.0,
        }
    }
}

/// Emit a publication-grade raincloud plot (half-KDE cloud + compact quartile box with
/// whiskers & bold median + deterministic beeswarm rain) natively into `ax`.
pub fn apply_raincloud(
    ax: &mut AxesSpec,
    groups: &[(&str, &[f64])],
    cfg: &RaincloudConfig,
    theme: &Theme,
) {
    let n_groups = groups.len();
    if n_groups == 0 {
        return;
    }

    let positions: Vec<f64> = match &cfg.positions {
        Some(pos) if pos.len() == n_groups && pos.iter().all(|v| v.is_finite()) => pos.clone(),
        _ => (0..n_groups).map(|i| i as f64).collect(),
    };

    let clean_groups: Vec<Vec<f64>> = groups
        .iter()
        .map(|&(_, vals)| vals.iter().copied().filter(|v| v.is_finite()).collect())
        .collect();

    let mut raw_min = f64::INFINITY;
    let mut raw_max = f64::NEG_INFINITY;
    for g in &clean_groups {
        for &v in g {
            raw_min = raw_min.min(v);
            raw_max = raw_max.max(v);
        }
    }
    if !raw_min.is_finite() || !raw_max.is_finite() {
        return;
    }

    let width = if cfg.width.is_finite() && cfg.width > 0.0 {
        cfg.width
    } else {
        0.38
    };
    let box_w = if cfg.box_width.is_finite() && cfg.box_width > 0.0 {
        cfg.box_width
    } else {
        0.10
    };
    let cloud_offset = if cfg.cloud_offset.is_finite() && cfg.cloud_offset >= 0.0 {
        cfg.cloud_offset
    } else {
        0.07
    };
    let rain_offset = if cfg.rain_offset.is_finite() && cfg.rain_offset >= 0.0 {
        cfg.rain_offset
    } else {
        0.24
    };
    let eff_jitter = if cfg.jitter.is_finite() && cfg.jitter > 0.0 {
        cfg.jitter
    } else {
        0.10
    };
    let cloud_alpha = cfg.cloud_alpha.clamp(0.0, 1.0);
    let rain_alpha = cfg.rain_alpha.clamp(0.0, 1.0);
    let box_alpha = cfg.box_alpha.clamp(0.0, 1.0);
    let marker_size = if cfg.marker_size.is_finite() && cfg.marker_size > 0.0 {
        cfg.marker_size
    } else {
        14.0
    };
    let kde_pts = cfg.kde_points.max(16);
    let ec = cfg.edgecolor.unwrap_or(theme.axes_edgecolor);
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth >= 0.0 {
        cfg.edgewidth
    } else {
        1.0
    };
    let cycle = ax
        .config
        .cycle
        .clone()
        .unwrap_or_else(|| theme.cycle.clone());
    let base_color_idx = ax.series.len();

    // Precompute KDEs to determine full global value span (including KDE tails).
    let kdes: Vec<(Vec<f64>, Vec<f64>)> = clean_groups
        .iter()
        .map(|clean| {
            if clean.is_empty() || !cfg.show_cloud {
                (Vec::new(), Vec::new())
            } else {
                compute_kde(clean, kde_pts)
            }
        })
        .collect();

    let mut val_min = raw_min;
    let mut val_max = raw_max;
    for (grid, _) in &kdes {
        if let (Some(&lo), Some(&hi)) = (grid.first(), grid.last()) {
            val_min = val_min.min(lo);
            val_max = val_max.max(hi);
        }
    }
    let val_span = (val_max - val_min).max(1e-6);
    let med_thick = (0.006 * val_span).max(1e-9);
    let min_box_len = (0.008 * val_span).max(1e-9);

    let make_pt = |val: f64, cat: f64| -> [f64; 2] {
        if cfg.horizontal {
            [val, cat]
        } else {
            [cat, val]
        }
    };

    for (g_idx, (clean, &pos)) in clean_groups.iter().zip(positions.iter()).enumerate() {
        if clean.is_empty() {
            continue;
        }

        let color = match &cfg.colors {
            Some(cols) if !cols.is_empty() => cols[g_idx % cols.len()],
            _ => cycle.color_at(base_color_idx + g_idx),
        };
        let lbl = groups[g_idx].0;
        let series_label = (!lbl.is_empty()).then(|| lbl.to_string());

        // 1. Cloud: smooth half-violin KDE polygon on the positive side (+cloud_offset)
        if cfg.show_cloud {
            let (grid, density) = &kdes[g_idx];
            if grid.len() >= 2 && density.len() == grid.len() {
                let max_d = density.iter().copied().fold(0.0_f64, f64::max);
                let c_base = pos + cloud_offset;
                let mut pts = Vec::with_capacity(grid.len() + 2);
                pts.push(make_pt(grid[0], c_base));
                for (&gx, &d) in grid.iter().zip(density.iter()) {
                    let h = if max_d > 0.0 {
                        (d / max_d) * width
                    } else {
                        0.0
                    };
                    pts.push(make_pt(gx, c_base + h));
                }
                pts.push(make_pt(grid.last().copied().unwrap_or(grid[0]), c_base));
                ax.patches.push(PatchSpec::Polygon {
                    points: pts,
                    facecolor: color,
                    edgecolor: Some(ec),
                    edgewidth,
                    alpha: cloud_alpha,
                    hatch: HatchPattern::None,
                    zorder: None,
                    exclude_from_bounds: false,
                });
            }
        }

        // 2. Box: compact quartile box + whisker lines + bold median + optional mean marker
        // Offset slightly toward the negative side (-0.02) so it never collides with cloud or rain.
        if cfg.show_box {
            let stats = compute_box_stats(clean);
            let box_center = pos - 0.02;
            let cap_half = 0.32 * box_w;
            let whisker_lw = (edgewidth * 0.95).max(0.75);

            let mut push_line = |p0: [f64; 2], p1: [f64; 2]| {
                let z = ax.series.len() as i32;
                ax.series.push(SeriesSpec::Line {
                    x: vec![p0[0], p1[0]],
                    y: vec![p0[1], p1[1]],
                    label: None,
                    color: ec,
                    linewidth: whisker_lw,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                    markersize: 0.0,
                    alpha: 1.0,
                    step: StepMode::None,
                    zorder: z,
                    markerfacecolor: None,
                    markeredgecolor: None,
                    markeredgewidth: None,
                    dash_pattern: None,
                    dash_offset: None,
                    capstyle: None,
                    bounds_override: None,
                    exclude_from_bounds: false,
                });
            };

            // Lower & upper whiskers + caps
            push_line(
                make_pt(stats.min_whisker, box_center),
                make_pt(stats.q1, box_center),
            );
            push_line(
                make_pt(stats.q3, box_center),
                make_pt(stats.max_whisker, box_center),
            );
            push_line(
                make_pt(stats.min_whisker, box_center - cap_half),
                make_pt(stats.min_whisker, box_center + cap_half),
            );
            push_line(
                make_pt(stats.max_whisker, box_center - cap_half),
                make_pt(stats.max_whisker, box_center + cap_half),
            );

            // Quartile box (PatchSpec::Rect)
            let raw_iqr = stats.q3 - stats.q1;
            let (box_val_lo, box_val_len) = if raw_iqr > min_box_len {
                (stats.q1, raw_iqr)
            } else {
                (stats.median - 0.5 * min_box_len, min_box_len)
            };
            let (rx, ry, rw, rh) = if cfg.horizontal {
                (box_val_lo, box_center - 0.5 * box_w, box_val_len, box_w)
            } else {
                (box_center - 0.5 * box_w, box_val_lo, box_w, box_val_len)
            };
            ax.patches.push(PatchSpec::Rect {
                x: rx,
                y: ry,
                width: rw,
                height: rh,
                facecolor: color,
                edgecolor: Some(ec),
                edgewidth: edgewidth.max(0.85),
                alpha: box_alpha,
                hatch: HatchPattern::None,
                zorder: None,
            });

            // Bold median bar rendered as a crisp patch immediately on top of the quartile box
            let (mx, my, mw, mh) = if cfg.horizontal {
                (
                    stats.median - 0.5 * med_thick,
                    box_center - 0.5 * box_w,
                    med_thick,
                    box_w,
                )
            } else {
                (
                    box_center - 0.5 * box_w,
                    stats.median - 0.5 * med_thick,
                    box_w,
                    med_thick,
                )
            };
            ax.patches.push(PatchSpec::Rect {
                x: mx,
                y: my,
                width: mw,
                height: mh,
                facecolor: ec,
                edgecolor: Some(ec),
                edgewidth: 0.0,
                alpha: 1.0,
                hatch: HatchPattern::None,
                zorder: None,
            });

            // Optional contrasting diamond mean marker rendered on top of the box
            if cfg.show_means && stats.mean.is_finite() {
                let d_val = 0.011 * val_span;
                let d_cat = 0.34 * box_w;
                let diamond = vec![
                    make_pt(stats.mean - d_val, box_center),
                    make_pt(stats.mean, box_center + d_cat),
                    make_pt(stats.mean + d_val, box_center),
                    make_pt(stats.mean, box_center - d_cat),
                ];
                ax.patches.push(PatchSpec::Polygon {
                    points: diamond,
                    facecolor: theme.axes_facecolor,
                    edgecolor: Some(ec),
                    edgewidth: edgewidth.max(0.85),
                    alpha: 1.0,
                    hatch: HatchPattern::None,
                    zorder: None,
                    exclude_from_bounds: false,
                });
            }
        }

        // 3. Rain: deterministic beeswarm/jittered observation scatter on the negative side (-rain_offset)
        if cfg.show_rain {
            let rain_center = pos - rain_offset;
            let point_radius = (0.18 * eff_jitter).max(0.006);
            let offsets = if cfg.seed == 0 {
                compute_beeswarm_offsets(clean, 2.0 * eff_jitter, point_radius)
            } else {
                let rx = (2.0 * point_radius).max(1e-6);
                let g_min = clean.iter().copied().fold(f64::INFINITY, f64::min);
                let g_max = clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let g_span = g_max - g_min;
                let ry = if g_span > 1e-12 {
                    (rx / (2.0 * eff_jitter).max(1e-6)).clamp(0.01, 0.5) * g_span
                } else {
                    rx
                };
                compute_beeswarm_offsets_elliptical(
                    clean,
                    eff_jitter,
                    rx,
                    ry,
                    cfg.seed.wrapping_add(g_idx as u64),
                )
            };

            let cat_coords: Vec<f64> = offsets.iter().map(|&o| rain_center + o).collect();
            let (sx, sy) = if cfg.horizontal {
                (clean.clone(), cat_coords)
            } else {
                (cat_coords, clean.clone())
            };
            let z = ax.series.len() as i32;
            ax.series.push(SeriesSpec::Scatter {
                x: sx,
                y: sy,
                sizes: vec![marker_size],
                color,
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: rain_alpha,
                label: series_label,
                zorder: z,
                source_len: None,
                source_indices: None,
            });
        }
    }

    // Category tick positions & labels
    let any_label = groups.iter().any(|&(lbl, _)| !lbl.is_empty());
    if any_label {
        let labels: Vec<String> = groups.iter().map(|&(lbl, _)| lbl.to_string()).collect();
        if cfg.horizontal {
            ax.config.yticks = Some(positions.clone());
            ax.config.yticklabels = Some(labels);
        } else {
            ax.config.xticks = Some(positions.clone());
            ax.config.xticklabels = Some(labels);
        }
    }

    // Comfortable axis limits with balanced padding (respecting any user-specified limits)
    let p_min = positions.iter().copied().fold(f64::INFINITY, f64::min);
    let p_max = positions.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cat_lo = p_min - (rain_offset + eff_jitter + 0.16);
    let cat_hi = p_max + (cloud_offset + width + 0.14);
    let val_pad = 0.05 * val_span;
    let v_lo = val_min - val_pad;
    let v_hi = val_max + val_pad;

    if cfg.horizontal {
        if ax.config.xlim.is_none() {
            ax.config.xlim = Some((v_lo, v_hi));
        }
        if ax.config.ylim.is_none() {
            ax.config.ylim = Some((cat_lo, cat_hi));
        }
    } else {
        if ax.config.xlim.is_none() {
            ax.config.xlim = Some((cat_lo, cat_hi));
        }
        if ax.config.ylim.is_none() {
            ax.config.ylim = Some((v_lo, v_hi));
        }
    }
}
