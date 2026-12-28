use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::stats::{compute_box_stats, compute_kde};
use plotato_style::{Color, Colormap, HatchPattern, LineStyle, MarkerShape, Theme};
use serde::{Deserialize, Serialize};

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
