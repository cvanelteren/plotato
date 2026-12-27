//! Publication-grade pure-Rust distribution plots: **Raincloud** and **Ridgeline (Joy)** plots.
//!
//! All statistical transforms reuse [`compute_kde`], [`compute_box_stats`], and
//! [`compute_beeswarm_offsets`] / [`compute_beeswarm_offsets_elliptical`] from
//! `stats.rs` and `categorical.rs` with zero duplicated math. Emitted geometry uses
//! native [`PatchSpec`] and [`SeriesSpec`] primitives so every Plotato backend
//! (`wgpu`, CPU raster, SVG, PDF, Typst, HTML) renders identically.

use crate::categorical::{compute_beeswarm_offsets, compute_beeswarm_offsets_elliptical};
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::stats::{compute_box_stats, compute_kde};
use plotato_style::{Color, Colormap, HatchPattern, LineStyle, MarkerShape, Theme};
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

/// Configuration for a stacked overlapping KDE ridgeline (joy) plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgelineConfig {
    /// Ridge peak height as a multiple of `baseline_step` (default `1.5`, giving 50% vertical overlap).
    pub overlap: f64,
    /// Optional explicit Gaussian KDE bandwidth `h`. When `None`, uses Silverman's rule via [`compute_kde`].
    pub bandwidth: Option<f64>,
    /// Draw vertical median indicator ticks inside each ridge (default `false`).
    pub show_medians: bool,
    /// Optional colormap name sampled across groups (e.g. `"Viridis"`, `"Plasma"`).
    /// When `None`, uses `colors` or the axes/theme color cycle.
    pub colormap: Option<String>,
    /// Optional explicit per-group fill colors (takes precedence over `colormap` when non-empty).
    pub colors: Option<Vec<Color>>,
    /// Ridge polygon fill opacity in `[0.0, 1.0]` (default `0.85`).
    pub alpha: f32,
    /// Contrasting ridge outline stroke color (defaults to `theme.axes_edgecolor`).
    pub edgecolor: Option<Color>,
    /// Ridge contour stroke width in pt (default `1.1`).
    pub linewidth: f64,
    /// Number of shared x-axis KDE evaluation points (default `160`).
    pub kde_points: usize,
    /// When `true` (default), normalize each ridge's peak independently to `overlap * baseline_step`.
    /// When `false`, normalize globally across all ridges to preserve relative density scales.
    pub normalize_each: bool,
    /// Vertical distance between adjacent ridge baselines (default `1.0`).
    pub baseline_step: f64,
    /// Optional explicit y-baseline coordinate for each group.
    /// Defaults to top-to-bottom `(n_groups - 1 - i) as f64 * baseline_step`.
    pub positions: Option<Vec<f64>>,
}

impl Default for RidgelineConfig {
    fn default() -> Self {
        Self {
            overlap: 1.5,
            bandwidth: None,
            show_medians: false,
            colormap: None,
            colors: None,
            alpha: 0.85,
            edgecolor: None,
            linewidth: 1.1,
            kde_points: 160,
            normalize_each: true,
            baseline_step: 1.0,
            positions: None,
        }
    }
}

/// Linearly interpolate `y` at `x_query` on a monotonically increasing `(xs, ys)` curve,
/// returning `0.0` outside `[xs[0], xs[last]]`.
fn sample_curve_zero_outside(xs: &[f64], ys: &[f64], x_query: f64) -> f64 {
    let n = xs.len().min(ys.len());
    if n == 0 || !x_query.is_finite() {
        return 0.0;
    }
    if x_query < xs[0] || x_query > xs[n - 1] {
        return 0.0;
    }
    if n == 1 || x_query == xs[0] {
        return ys[0];
    }
    if x_query == xs[n - 1] {
        return ys[n - 1];
    }
    let idx = xs
        .partition_point(|&v| v <= x_query)
        .saturating_sub(1)
        .min(n - 2);
    let dx = xs[idx + 1] - xs[idx];
    if dx.abs() <= 1e-15 {
        return 0.5 * (ys[idx] + ys[idx + 1]);
    }
    let t = ((x_query - xs[idx]) / dx).clamp(0.0, 1.0);
    ys[idx] * (1.0 - t) + ys[idx + 1] * t
}

/// Evaluate a Gaussian KDE with explicit positive bandwidth `h` on `grid`.
fn evaluate_kde_fixed_bw(clean_vals: &[f64], grid: &[f64], h: f64) -> Vec<f64> {
    if clean_vals.is_empty() || grid.is_empty() {
        return vec![0.0; grid.len()];
    }
    let n = clean_vals.len() as f64;
    let norm = 1.0 / (n * h * (2.0 * std::f64::consts::PI).sqrt());
    let inv_h = 1.0 / h;
    grid.iter()
        .map(|&gx| {
            let mut sum = 0.0;
            for &v in clean_vals {
                let u = (gx - v) * inv_h;
                sum += (-0.5 * u * u).exp();
            }
            (sum * norm).max(0.0)
        })
        .collect()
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

/// Emit a stacked overlapping KDE ridgeline (joy) plot natively into `ax`.
///
/// Ridges are drawn strictly back-to-front (highest baseline first, lowest baseline last,
/// with monotonically increasing `zorder`) so lower ridges cleanly occlude upper ridges.
pub fn apply_ridgeline(
    ax: &mut AxesSpec,
    groups: &[(&str, &[f64])],
    cfg: &RidgelineConfig,
    theme: &Theme,
) {
    let n_groups = groups.len();
    if n_groups == 0 {
        return;
    }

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

    let step = if cfg.baseline_step.is_finite() && cfg.baseline_step > 0.0 {
        cfg.baseline_step
    } else {
        1.0
    };
    let overlap = if cfg.overlap.is_finite() && cfg.overlap > 0.0 {
        cfg.overlap.max(0.1)
    } else {
        1.5
    };
    let peak_height = overlap * step;
    let kde_pts = cfg.kde_points.max(16);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let ec = cfg.edgecolor.unwrap_or(theme.axes_edgecolor);
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth >= 0.0 {
        cfg.linewidth
    } else {
        1.1
    };

    let y_bases: Vec<f64> = match &cfg.positions {
        Some(pos) if pos.len() == n_groups && pos.iter().all(|v| v.is_finite()) => pos.clone(),
        _ => (0..n_groups)
            .map(|i| (n_groups - 1 - i) as f64 * step)
            .collect(),
    };

    // Resolve fill colors: explicit `colors` > `colormap` > axes/theme color cycle
    let resolved_cmap = cfg
        .colormap
        .as_deref()
        .and_then(|name| Colormap::by_name(name).ok());
    let cycle = ax
        .config
        .cycle
        .clone()
        .unwrap_or_else(|| theme.cycle.clone());
    let base_color_idx = ax.series.len();

    let fill_colors: Vec<Color> = (0..n_groups)
        .map(|i| {
            if let Some(ref cols) = cfg.colors
                && !cols.is_empty()
            {
                cols[i % cols.len()]
            } else if let Some(ref cm) = resolved_cmap {
                let t = if n_groups == 1 {
                    0.5
                } else {
                    0.08 + 0.84 * (i as f64 / (n_groups - 1) as f64)
                };
                cm.sample(t)
            } else {
                cycle.color_at(base_color_idx + i)
            }
        })
        .collect();

    // Compute KDE curves on a unified shared x-domain
    let explicit_bw = cfg.bandwidth.filter(|&b| b.is_finite() && b > 0.0);
    let (shared_x, raw_densities): (Vec<f64>, Vec<Vec<f64>>) = if let Some(bw) = explicit_bw {
        let lo = raw_min - 2.5 * bw;
        let hi = raw_max + 2.5 * bw;
        let x_step = (hi - lo) / (kde_pts - 1) as f64;
        let mut grid: Vec<f64> = (0..kde_pts).map(|k| lo + k as f64 * x_step).collect();
        grid[kde_pts - 1] = hi;
        let dens = clean_groups
            .iter()
            .map(|clean| evaluate_kde_fixed_bw(clean, &grid, bw))
            .collect();
        (grid, dens)
    } else {
        // Reuse `compute_kde` directly for every non-empty group, then resample onto shared grid.
        let per_group: Vec<(Vec<f64>, Vec<f64>)> = clean_groups
            .iter()
            .map(|clean| {
                if clean.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    compute_kde(clean, kde_pts)
                }
            })
            .collect();
        let mut g_lo = raw_min;
        let mut g_hi = raw_max;
        for (gx, _) in &per_group {
            if let (Some(&lo), Some(&hi)) = (gx.first(), gx.last()) {
                g_lo = g_lo.min(lo);
                g_hi = g_hi.max(hi);
            }
        }
        if (g_hi - g_lo).abs() <= 1e-12 {
            g_lo -= 1.0;
            g_hi += 1.0;
        }
        let x_step = (g_hi - g_lo) / (kde_pts - 1) as f64;
        let mut grid: Vec<f64> = (0..kde_pts).map(|k| g_lo + k as f64 * x_step).collect();
        grid[kde_pts - 1] = g_hi;

        let dens = per_group
            .iter()
            .map(|(gx, gd)| {
                if gx.is_empty() {
                    vec![0.0; kde_pts]
                } else {
                    let mut out: Vec<f64> = grid
                        .iter()
                        .map(|&xq| sample_curve_zero_outside(gx, gd, xq))
                        .collect();
                    // Close endpoints seamlessly onto the ridge baseline
                    if let Some(first) = out.first_mut() {
                        *first = 0.0;
                    }
                    if let Some(last) = out.last_mut() {
                        *last = 0.0;
                    }
                    out
                }
            })
            .collect();
        (grid, dens)
    };

    let global_max_d = raw_densities
        .iter()
        .flat_map(|d| d.iter().copied())
        .fold(0.0_f64, f64::max);

    let scaled_heights: Vec<Vec<f64>> = raw_densities
        .iter()
        .map(|d| {
            let denom = if cfg.normalize_each {
                d.iter().copied().fold(0.0_f64, f64::max)
            } else {
                global_max_d
            };
            if denom > 0.0 {
                d.iter().map(|&v| (v / denom) * peak_height).collect()
            } else {
                vec![0.0; d.len()]
            }
        })
        .collect();

    // Sort back-to-front: highest baseline first, lowest baseline last so lower ridges occlude upper ones.
    let mut draw_order: Vec<usize> = (0..n_groups).collect();
    draw_order.sort_by(|&a, &b| y_bases[b].total_cmp(&y_bases[a]).then_with(|| a.cmp(&b)));

    let x_lo = *shared_x.first().unwrap_or(&raw_min);
    let x_hi = *shared_x.last().unwrap_or(&raw_max);
    let x_span = (x_hi - x_lo).max(1e-6);
    let med_tick_w = (0.004 * x_span).max(1e-9);
    let base_zorder = ax.series.len() as i32;

    for (draw_idx, &g_idx) in draw_order.iter().enumerate() {
        let clean = &clean_groups[g_idx];
        if clean.is_empty() {
            continue;
        }
        let base = y_bases[g_idx];
        let heights = &scaled_heights[g_idx];
        let ridge_y: Vec<f64> = heights.iter().map(|&h| base + h).collect();

        // 1. Filled ridge polygon (`PatchSpec::Polygon`) in back-to-front insertion order
        let mut poly = Vec::with_capacity(shared_x.len() + 2);
        poly.push([x_lo, base]);
        for (&gx, &ry) in shared_x.iter().zip(ridge_y.iter()) {
            poly.push([gx, ry]);
        }
        poly.push([x_hi, base]);
        ax.patches.push(PatchSpec::Polygon {
            points: poly,
            facecolor: fill_colors[g_idx],
            edgecolor: Some(ec),
            edgewidth: lw,
            alpha,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });

        // 2. Top ridge contour (`SeriesSpec::Line`) with monotonically increasing `zorder`
        let lbl = groups[g_idx].0;
        let line_z = base_zorder + (draw_idx as i32) * 2;
        ax.series.push(SeriesSpec::Line {
            x: shared_x.clone(),
            y: ridge_y,
            label: (!lbl.is_empty()).then(|| lbl.to_string()),
            color: ec,
            linewidth: lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: line_z,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        // 3. Optional vertical median tick (both as `SeriesSpec::Line` and crisp `PatchSpec::Rect`
        // emitted right after this ridge's polygon so it sits above its own fill and below lower ridges)
        if cfg.show_medians {
            let stats = compute_box_stats(clean);
            let med = stats.median;
            let med_h = sample_curve_zero_outside(&shared_x, heights, med);
            if med.is_finite() && med_h > 0.0 {
                ax.series.push(SeriesSpec::Line {
                    x: vec![med, med],
                    y: vec![base, base + med_h],
                    label: None,
                    color: ec,
                    linewidth: (lw * 1.15).max(1.2),
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                    markersize: 0.0,
                    alpha: 0.95,
                    step: StepMode::None,
                    zorder: line_z + 1,
                    markerfacecolor: None,
                    markeredgecolor: None,
                    markeredgewidth: None,
                    dash_pattern: None,
                    dash_offset: None,
                    capstyle: None,
                    bounds_override: None,
                    exclude_from_bounds: false,
                });
                ax.patches.push(PatchSpec::Rect {
                    x: med - 0.5 * med_tick_w,
                    y: base,
                    width: med_tick_w,
                    height: med_h,
                    facecolor: ec,
                    edgecolor: None,
                    edgewidth: 0.0,
                    alpha: 0.92,
                    hatch: HatchPattern::None,
                    zorder: None,
                });
            }
        }
    }

    // Y-axis baseline ticks & labels
    ax.config.yticks = Some(y_bases.clone());
    let any_label = groups.iter().any(|&(lbl, _)| !lbl.is_empty());
    if any_label {
        let labels: Vec<String> = groups.iter().map(|&(lbl, _)| lbl.to_string()).collect();
        ax.config.yticklabels = Some(labels);
    }

    // Clean shared x-axis domain and padded y-axis limits
    let min_base = y_bases.iter().copied().fold(f64::INFINITY, f64::min);
    let max_base = y_bases.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if ax.config.xlim.is_none() {
        ax.config.xlim = Some((x_lo, x_hi));
    }
    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((min_base - 0.15 * step, max_base + peak_height + 0.15 * step));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::FigureSpec;

    fn sample_groups() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let g0: Vec<f64> = (0..40)
            .map(|i| -1.5 + 3.0 * (i as f64 / 39.0) + ((i * 7) % 5) as f64 * 0.08)
            .collect();
        let g1: Vec<f64> = (0..45)
            .map(|i| 0.5 + 2.6 * (i as f64 / 44.0) + ((i * 11) % 7) as f64 * 0.06)
            .collect();
        let g2: Vec<f64> = (0..35)
            .map(|i| 2.0 + 3.2 * (i as f64 / 34.0) - ((i * 13) % 5) as f64 * 0.07)
            .collect();
        (g0, g1, g2)
    }

    #[test]
    fn raincloud_horizontal_emits_cloud_box_median_mean_and_rain() {
        let (g0, g1, g2) = sample_groups();
        let groups: [(&str, &[f64]); 3] = [("Control", &g0), ("Low", &g1), ("High", &g2)];
        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.effective_theme();
        let cfg = RaincloudConfig {
            horizontal: true,
            show_means: true,
            ..RaincloudConfig::default()
        };

        apply_raincloud(&mut fig.axes[0], &groups, &cfg, &theme);
        fig.validate().expect("raincloud figure must validate");

        let ax = &fig.axes[0];
        // Per group: 1 cloud polygon + 1 box rect + 1 median rect + 1 mean diamond polygon = 4 patches
        assert_eq!(ax.patches.len(), 12);
        let poly_count = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Polygon { .. }))
            .count();
        let rect_count = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Rect { .. }))
            .count();
        assert_eq!(poly_count, 6); // 3 clouds + 3 mean diamonds
        assert_eq!(rect_count, 6); // 3 quartile boxes + 3 median bars

        // Per group: 4 whisker/cap lines + 1 rain scatter = 5 series
        let scatter_count = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
            .count();
        let line_count = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { .. }))
            .count();
        assert_eq!(scatter_count, 3);
        assert_eq!(line_count, 12);

        // Horizontal raincloud sets yticks & yticklabels
        assert_eq!(ax.config.yticks.as_deref(), Some(&[0.0, 1.0, 2.0][..]));
        assert_eq!(
            ax.config.yticklabels.as_deref(),
            Some(&["Control".to_string(), "Low".to_string(), "High".to_string()][..])
        );
        assert!(ax.config.xlim.is_some());
        assert!(ax.config.ylim.is_some());
    }

    #[test]
    fn raincloud_vertical_and_component_toggles_work() {
        let (g0, g1, _) = sample_groups();
        let groups: [(&str, &[f64]); 2] = [("A", &g0), ("B", &g1)];
        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.effective_theme();
        let cfg = RaincloudConfig {
            horizontal: false,
            show_box: false,
            show_rain: true,
            show_cloud: true,
            ..RaincloudConfig::default()
        };

        apply_raincloud(&mut fig.axes[0], &groups, &cfg, &theme);
        fig.validate().expect("vertical raincloud must validate");

        let ax = &fig.axes[0];
        assert_eq!(ax.patches.len(), 2); // only 2 clouds
        assert_eq!(ax.series.len(), 2); // only 2 rain scatters
        assert_eq!(ax.config.xticks.as_deref(), Some(&[0.0, 1.0][..]));
        assert_eq!(
            ax.config.xticklabels.as_deref(),
            Some(&["A".to_string(), "B".to_string()][..])
        );
    }

    #[test]
    fn raincloud_is_deterministic_and_handles_edge_cases() {
        let constant = [5.0, 5.0, 5.0, f64::NAN, f64::INFINITY];
        let empty: [f64; 0] = [];
        let groups: [(&str, &[f64]); 2] = [("Const", &constant), ("Empty", &empty)];

        let mut fig1 = FigureSpec::subplots(1, 1);
        let mut fig2 = FigureSpec::subplots(1, 1);
        let theme = fig1.effective_theme();
        let cfg = RaincloudConfig::default();

        apply_raincloud(&mut fig1.axes[0], &groups, &cfg, &theme);
        apply_raincloud(&mut fig2.axes[0], &groups, &cfg, &theme);
        assert_eq!(
            fig1.axes[0], fig2.axes[0],
            "raincloud must be deterministic"
        );
        fig1.validate()
            .expect("constant/empty groups must validate");

        // All-empty input is a clean no-op
        let mut fig_empty = FigureSpec::subplots(1, 1);
        apply_raincloud(&mut fig_empty.axes[0], &[], &cfg, &theme);
        assert!(fig_empty.axes[0].patches.is_empty());
        assert!(fig_empty.axes[0].series.is_empty());
    }

    #[test]
    fn ridgeline_draws_back_to_front_with_increasing_zorder_and_medians() {
        let (g0, g1, g2) = sample_groups();
        let groups: [(&str, &[f64]); 3] = [("Jan", &g0), ("Feb", &g1), ("Mar", &g2)];
        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.effective_theme();
        let cfg = RidgelineConfig {
            overlap: 1.5,
            show_medians: true,
            colormap: Some("Viridis".to_string()),
            ..RidgelineConfig::default()
        };

        apply_ridgeline(&mut fig.axes[0], &groups, &cfg, &theme);
        fig.validate().expect("ridgeline figure must validate");

        let ax = &fig.axes[0];
        // Back-to-front: Jan is at y=2.0 (drawn 1st), Feb at y=1.0 (2nd), Mar at y=0.0 (3rd)
        assert_eq!(ax.config.yticks.as_deref(), Some(&[2.0, 1.0, 0.0][..]));
        assert_eq!(
            ax.config.yticklabels.as_deref(),
            Some(&["Jan".to_string(), "Feb".to_string(), "Mar".to_string()][..])
        );

        // Verify polygon insertion order is strictly descending baseline (top -> bottom)
        let poly_bases: Vec<f64> = ax
            .patches
            .iter()
            .filter_map(|p| match p {
                PatchSpec::Polygon { points, .. } => Some(points[0][1]),
                _ => None,
            })
            .collect();
        assert_eq!(poly_bases, vec![2.0, 1.0, 0.0]);

        // Verify median tick rects were emitted (1 per group)
        let rect_count = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Rect { .. }))
            .count();
        assert_eq!(rect_count, 3);

        // Verify series zorder is strictly increasing back-to-front
        let zorders: Vec<i32> = ax
            .series
            .iter()
            .map(|s| match s {
                SeriesSpec::Line { zorder, .. } => *zorder,
                _ => panic!("expected Line series in ridgeline"),
            })
            .collect();
        assert_eq!(zorders.len(), 6); // 3 contours + 3 median lines
        assert!(zorders.windows(2).all(|w| w[1] > w[0]));

        // Verify colormap produced distinct colors across groups
        let poly_colors: Vec<Color> = ax
            .patches
            .iter()
            .filter_map(|p| match p {
                PatchSpec::Polygon { facecolor, .. } => Some(*facecolor),
                _ => None,
            })
            .collect();
        assert_ne!(poly_colors[0], poly_colors[1]);
        assert_ne!(poly_colors[1], poly_colors[2]);
    }

    #[test]
    fn ridgeline_custom_bandwidth_and_global_normalization() {
        let (g0, g1, _) = sample_groups();
        let groups: [(&str, &[f64]); 2] = [("Narrow", &g0), ("Wide", &g1)];
        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.effective_theme();
        let cfg = RidgelineConfig {
            overlap: 1.8,
            bandwidth: Some(0.45),
            normalize_each: false,
            show_medians: false,
            ..RidgelineConfig::default()
        };

        apply_ridgeline(&mut fig.axes[0], &groups, &cfg, &theme);
        fig.validate()
            .expect("custom-bandwidth ridgeline must validate");

        let ax = &fig.axes[0];
        assert_eq!(ax.patches.len(), 2);
        assert_eq!(ax.series.len(), 2);
        let (xlo, xhi) = ax.config.xlim.expect("xlim set");
        assert!(xlo < xhi);
        let (ylo, yhi) = ax.config.ylim.expect("ylim set");
        assert!(ylo < 0.0 && yhi > 2.8);
    }
}
