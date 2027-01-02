use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use plotato_style::{Color, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use super::{format_compact_value, push_annotation, resolve_palette_color, theme_muted_text_color};

// ===========================================================================
// 2. Parallel Coordinates
// ===========================================================================

/// Configuration for [`apply_parallel_coords`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParallelCoordsConfig {
    /// Normalize each column independently to `[0, 1]` (default `true`).
    /// When `false`, all columns share the global `[min, max]` vertical scale.
    pub normalize: bool,
    /// Render observation curves as smooth cubic Catmull-Rom splines (default `false`).
    pub curved: bool,
    /// Interpolation subdivisions per column span when `curved == true` (default `16`).
    pub curve_steps: usize,
    /// Stroke width of observation lines in pt (default `1.25`).
    pub linewidth: f64,
    /// Line opacity of observation curves in `[0.0, 1.0]` (default `0.65`).
    pub alpha: f32,
    /// Optional color of vertical column axis rails (`None` uses theme axes edgecolor).
    pub rail_color: Option<Color>,
    /// Line width of vertical column axis rails in pt (default `0.9`).
    pub rail_linewidth: f64,
    /// Whether to annotate each column's min and max values at the bottom and top (default `true`).
    pub show_bounds: bool,
    /// Font size in pt for min/max bound annotations (default `7.0`).
    pub bounds_fontsize: f64,
    /// Optional explicit per-group color palette.
    pub colors: Option<Vec<Color>>,
}

impl Default for ParallelCoordsConfig {
    fn default() -> Self {
        Self {
            normalize: true,
            curved: false,
            curve_steps: 16,
            linewidth: 1.25,
            alpha: 0.65,
            rail_color: None,
            rail_linewidth: 0.9,
            show_bounds: true,
            bounds_fontsize: 7.0,
            colors: None,
        }
    }
}

/// Summary layout returned by [`apply_parallel_coords`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParallelCoordsLayout {
    /// `(min, max)` finite data bounds for each column.
    pub column_bounds: Vec<(f64, f64)>,
    /// Number of plotted observation curves.
    pub curve_count: usize,
    /// Number of distinct groups observed.
    pub group_count: usize,
}

fn catmull_rom_parallel_curve(xs_in: &[f64], ys_in: &[f64], steps: usize) -> (Vec<f64>, Vec<f64>) {
    let k = xs_in.len();
    if k <= 2 {
        return (xs_in.to_vec(), ys_in.to_vec());
    }
    let s = steps.max(4);
    let mut xs = Vec::with_capacity((k - 1) * s + 1);
    let mut ys = Vec::with_capacity((k - 1) * s + 1);

    for i in 0..(k - 1) {
        let p0 = ys_in[i.saturating_sub(1)];
        let p1 = ys_in[i];
        let p2 = ys_in[i + 1];
        let p3 = ys_in[(i + 2).min(k - 1)];
        let x1 = xs_in[i];
        let x2 = xs_in[i + 1];

        let n_seg = if i + 1 == k - 1 { s + 1 } else { s };
        for step in 0..n_seg {
            let t = (step as f64) / (s as f64);
            let t2 = t * t;
            let t3 = t2 * t;
            let y_val = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            xs.push(x1 + t * (x2 - x1));
            ys.push(y_val);
        }
    }

    (xs, ys)
}

/// Emit a native parallel coordinates plot into `ax`.
///
/// - Each feature column in `columns` is drawn as a vertical rail (`PatchSpec::VLine`)
///   at `x = 0, 1, ..., n_cols - 1`, with min/max annotations at bottom and top.
/// - Each observation row is drawn as a colored polyline (or cubic Catmull-Rom curve
///   when `cfg.curved == true`) colored by its class in `group_ids`.
/// - The first observation of each class attaches its label from `group_labels` so
///   `ax` legends show one entry per class.
pub fn apply_parallel_coords(
    ax: &mut AxesSpec,
    columns: &[&str],
    rows: &[&[f64]],
    group_ids: &[usize],
    group_labels: &[&str],
    cfg: &ParallelCoordsConfig,
    theme: &Theme,
) -> Result<ParallelCoordsLayout, CoreError> {
    let n_cols = columns.len();
    if n_cols < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "parallel_coords requires at least 2 columns, got {n_cols}"
        )));
    }
    for (r_idx, row) in rows.iter().enumerate() {
        if row.len() != n_cols {
            return Err(CoreError::DataLengthMismatch(format!(
                "parallel_coords row {r_idx} length ({}) != columns length ({n_cols})",
                row.len()
            )));
        }
    }
    if !group_ids.is_empty() && group_ids.len() != rows.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "parallel_coords group_ids length ({}) != rows length ({})",
            group_ids.len(),
            rows.len()
        )));
    }

    // Compute per-column and global finite min/max.
    let mut col_bounds = Vec::with_capacity(n_cols);
    let mut global_min = f64::INFINITY;
    let mut global_max = f64::NEG_INFINITY;

    for c in 0..n_cols {
        let mut cmin = f64::INFINITY;
        let mut cmax = f64::NEG_INFINITY;
        for row in rows {
            let v = row[c];
            if v.is_finite() {
                if v < cmin {
                    cmin = v;
                }
                if v > cmax {
                    cmax = v;
                }
                if v < global_min {
                    global_min = v;
                }
                if v > global_max {
                    global_max = v;
                }
            }
        }
        if !cmin.is_finite() || !cmax.is_finite() {
            cmin = 0.0;
            cmax = 1.0;
        }
        col_bounds.push((cmin, cmax));
    }

    if !global_min.is_finite() || !global_max.is_finite() {
        global_min = 0.0;
        global_max = 1.0;
    }

    let (y_lo, y_hi) = if cfg.normalize {
        (0.0, 1.0)
    } else if (global_max - global_min).abs() > 1e-15 {
        (global_min, global_max)
    } else {
        (global_min - 1.0, global_max + 1.0)
    };
    let y_span = (y_hi - y_lo).max(1e-12);
    let y_pad = 0.14 * y_span;
    let ylim_lo = y_lo - y_pad;
    let ylim_hi = y_hi + y_pad;
    let rail_ymin_frac = y_pad / (y_span + 2.0 * y_pad);
    let rail_ymax_frac = 1.0 - rail_ymin_frac;

    let rail_col = cfg.rail_color.unwrap_or(theme.axes_edgecolor);
    let rail_lw = if cfg.rail_linewidth.is_finite() && cfg.rail_linewidth > 0.0 {
        cfg.rail_linewidth
    } else {
        0.9
    };
    let bounds_col = theme_muted_text_color(theme);
    let bounds_fs = if cfg.bounds_fontsize.is_finite() && cfg.bounds_fontsize > 0.0 {
        cfg.bounds_fontsize
    } else {
        7.0
    };

    // Emit crisp vertical axis rails and column min/max annotations.
    for (c, &(cmin, cmax)) in col_bounds.iter().enumerate() {
        let xc = c as f64;
        ax.patches.push(PatchSpec::VLine {
            x: xc,
            ymin_frac: rail_ymin_frac,
            ymax_frac: rail_ymax_frac,
            color: rail_col,
            linewidth: rail_lw,
            linestyle: LineStyle::Solid,
            alpha: 0.78,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });

        if cfg.show_bounds {
            let (lbl_lo, lbl_hi) = (cmin, cmax);
            push_annotation(
                ax,
                format_compact_value(lbl_lo),
                xc,
                y_lo - 0.075 * y_span,
                bounds_col,
                bounds_fs,
                TextAlign::Center,
                0.0,
            );
            push_annotation(
                ax,
                format_compact_value(lbl_hi),
                xc,
                y_hi + 0.055 * y_span,
                bounds_col,
                bounds_fs,
                TextAlign::Center,
                0.0,
            );
        }
    }

    // Plot each observation grouped by class.
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.25
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let curve_steps = cfg.curve_steps.max(4);

    let mut seen_groups: HashSet<usize> = HashSet::new();
    let mut curve_count = 0usize;

    for (r_idx, row) in rows.iter().enumerate() {
        let gid = group_ids.get(r_idx).copied().unwrap_or(0);
        let is_first_for_group = seen_groups.insert(gid);
        let col = resolve_palette_color(cfg.colors.as_deref(), ax, theme, gid);

        let mut group_label = if is_first_for_group {
            group_labels
                .get(gid)
                .filter(|s| !s.is_empty())
                .map(|s| (*s).to_string())
        } else {
            None
        };

        // Split observation into contiguous finite runs so NaNs never corrupt paths.
        let mut run_x: Vec<f64> = Vec::with_capacity(n_cols);
        let mut run_y: Vec<f64> = Vec::with_capacity(n_cols);

        let mut flush_run = |rx: &mut Vec<f64>, ry: &mut Vec<f64>, lbl: &mut Option<String>| {
            if rx.len() >= 2 {
                let (px, py) = if cfg.curved {
                    catmull_rom_parallel_curve(rx, ry, curve_steps)
                } else {
                    (rx.clone(), ry.clone())
                };
                let zorder = ax.series.len() as i32;
                ax.series.push(SeriesSpec::Line {
                    x: px,
                    y: py,
                    label: lbl.take(),
                    color: col,
                    linewidth: lw,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                    markersize: 0.0,
                    alpha,
                    step: StepMode::None,
                    zorder,
                    markerfacecolor: None,
                    markeredgecolor: None,
                    markeredgewidth: None,
                    dash_pattern: None,
                    dash_offset: None,
                    capstyle: None,
                    bounds_override: None,
                    exclude_from_bounds: false,
                });
                curve_count += 1;
            }
            rx.clear();
            ry.clear();
        };

        for (c, &v) in row.iter().enumerate() {
            if v.is_finite() {
                let yv = if cfg.normalize {
                    let (cmin, cmax) = col_bounds[c];
                    let span = cmax - cmin;
                    if span.abs() > 1e-15 {
                        (v - cmin) / span
                    } else {
                        0.5
                    }
                } else {
                    v
                };
                run_x.push(c as f64);
                run_y.push(yv);
            } else {
                flush_run(&mut run_x, &mut run_y, &mut group_label);
            }
        }
        flush_run(&mut run_x, &mut run_y, &mut group_label);
    }

    // Configure clean feature column x-ticks and axes framing.
    ax.config.xlim = Some((-0.35, (n_cols - 1) as f64 + 0.35));
    ax.config.ylim = Some((ylim_lo, ylim_hi));
    ax.config.xticks = Some((0..n_cols).map(|i| i as f64).collect());
    ax.config.xticklabels = Some(columns.iter().map(|s| (*s).to_string()).collect());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);

    if cfg.normalize {
        ax.config.yticks = Some(Vec::new());
        ax.config.spines = Some(SpineVisibility {
            top: false,
            right: false,
            left: false,
            bottom: true,
        });
    } else {
        ax.config.spines = Some(SpineVisibility {
            top: false,
            right: false,
            left: true,
            bottom: true,
        });
    }

    Ok(ParallelCoordsLayout {
        column_bounds: col_bounds,
        curve_count,
        group_count: seen_groups.len(),
    })
}
