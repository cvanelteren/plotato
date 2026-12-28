use crate::CoreError;
use crate::scale::{scale_forward, scale_inverse};
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use plotato_style::{Color, LineStyle, MarkerShape, Theme};
use serde::{Deserialize, Serialize};

use super::{FixedPoint, FixedPointsConfig, StabilityKind, apply_fixed_points};

/// Configuration for [`apply_bifurcation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BifurcationConfig {
    /// Branch line color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Optional separate color for unstable branches (defaults to `color`).
    pub unstable_color: Option<Color>,
    /// Branch linewidth in pt (default `2.0`).
    pub linewidth: f64,
    /// Line style for unstable branch segments (default [`LineStyle::Dashed`]).
    pub unstable_linestyle: LineStyle,
    /// Whether to mark stability-flip transition points as bifurcation diamonds (default `true`).
    pub mark_bifurcations: bool,
    /// Optional color for bifurcation markers (defaults to `#d95f2b`).
    pub bifurcation_color: Option<Color>,
    /// Marker area in pt^2 for bifurcation points (default `48.0`).
    pub bifurcation_size: f64,
    /// Legend label attached to the first stable branch segment (default `Some("Stable")`).
    pub stable_label: Option<String>,
    /// Legend label attached to the first unstable branch segment (default `Some("Unstable")`).
    pub unstable_label: Option<String>,
    /// Branch line opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Base z-order for branch line segments.
    pub zorder: Option<i32>,
}

impl Default for BifurcationConfig {
    fn default() -> Self {
        Self {
            color: None,
            unstable_color: None,
            linewidth: 2.0,
            unstable_linestyle: LineStyle::Dashed,
            mark_bifurcations: true,
            bifurcation_color: None,
            bifurcation_size: 48.0,
            stable_label: Some("Stable".to_string()),
            unstable_label: Some("Unstable".to_string()),
            alpha: 1.0,
            zorder: None,
        }
    }
}

/// Plot a bifurcation branch `(x, y)` partitioned by boolean `stable` flags into solid
/// (stable) and dashed (unstable) segments with shared transition midpoints (zero gap).
///
/// Returns the `(x, y)` coordinates of all detected stability-transition points.
pub fn apply_bifurcation(
    ax: &mut AxesSpec,
    x: &[f64],
    y: &[f64],
    stable: &[bool],
    cfg: &BifurcationConfig,
    theme: &Theme,
) -> Result<Vec<(f64, f64)>, CoreError> {
    if x.len() != y.len() || x.len() != stable.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bifurcation length mismatch: x={}, y={}, stable={}",
            x.len(),
            y.len(),
            stable.len()
        )));
    }
    if !cfg.linewidth.is_finite() || cfg.linewidth <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "bifurcation linewidth must be finite and > 0, got {}",
            cfg.linewidth
        )));
    }
    if cfg.mark_bifurcations && (!cfg.bifurcation_size.is_finite() || cfg.bifurcation_size <= 0.0) {
        return Err(CoreError::InvalidSpec(format!(
            "bifurcation marker size must be finite and > 0, got {}",
            cfg.bifurcation_size
        )));
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }

    let stable_col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let unstable_col = cfg.unstable_color.unwrap_or(stable_col);
    let lw = cfg.linewidth;
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);

    struct BranchRun {
        stable: bool,
        x: Vec<f64>,
        y: Vec<f64>,
    }

    let mut runs: Vec<BranchRun> = Vec::new();
    let mut transitions: Vec<(f64, f64)> = Vec::new();
    let mut cur_stable = false;
    let mut cur_x: Vec<f64> = Vec::new();
    let mut cur_y: Vec<f64> = Vec::new();

    for i in 0..x.len() {
        let xv = x[i];
        let yv = y[i];
        if !xv.is_finite() || !yv.is_finite() {
            if !cur_x.is_empty() {
                runs.push(BranchRun {
                    stable: cur_stable,
                    x: std::mem::take(&mut cur_x),
                    y: std::mem::take(&mut cur_y),
                });
            }
            continue;
        }

        let st = stable[i];
        if cur_x.is_empty() {
            cur_stable = st;
            cur_x.push(xv);
            cur_y.push(yv);
        } else if st == cur_stable {
            cur_x.push(xv);
            cur_y.push(yv);
        } else if let (Some(&prev_x), Some(&prev_y)) = (cur_x.last(), cur_y.last()) {
            let mx = 0.5 * (prev_x + xv);
            let my = 0.5 * (prev_y + yv);

            // End outgoing run at midpoint and start incoming run at the exact same midpoint.
            cur_x.push(mx);
            cur_y.push(my);
            runs.push(BranchRun {
                stable: cur_stable,
                x: std::mem::take(&mut cur_x),
                y: std::mem::take(&mut cur_y),
            });
            transitions.push((mx, my));

            cur_stable = st;
            cur_x.push(mx);
            cur_y.push(my);
            cur_x.push(xv);
            cur_y.push(yv);
        }
    }
    if !cur_x.is_empty() {
        runs.push(BranchRun {
            stable: cur_stable,
            x: cur_x,
            y: cur_y,
        });
    }

    let mut emitted_stable_label = false;
    let mut emitted_unstable_label = false;

    for run in runs {
        if run.x.len() < 2 {
            continue;
        }
        let label = if run.stable {
            if !emitted_stable_label {
                emitted_stable_label = true;
                cfg.stable_label.clone()
            } else {
                None
            }
        } else if !emitted_unstable_label {
            emitted_unstable_label = true;
            cfg.unstable_label.clone()
        } else {
            None
        };

        ax.series.push(SeriesSpec::Line {
            x: run.x,
            y: run.y,
            label,
            color: if run.stable { stable_col } else { unstable_col },
            linewidth: lw,
            linestyle: if run.stable {
                LineStyle::Solid
            } else {
                cfg.unstable_linestyle
            },
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha,
            step: StepMode::None,
            zorder: base_z,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    if cfg.mark_bifurcations && !transitions.is_empty() {
        let bif_pts: Vec<FixedPoint> = transitions
            .iter()
            .map(|&(bx, by)| FixedPoint::new(bx, by, StabilityKind::Bifurcation))
            .collect();
        let fp_cfg = FixedPointsConfig {
            bifurcation_color: cfg.bifurcation_color,
            marker_size: cfg.bifurcation_size,
            show_legend: false,
            zorder: Some(base_z.max(10) + 2),
            ..FixedPointsConfig::default()
        };
        apply_fixed_points(ax, &bif_pts, &fp_cfg, theme)?;
    }

    Ok(transitions)
}

/// Configuration for [`apply_trajectory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryConfig {
    /// Trajectory line and arrow color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Line width in pt (default `1.6`).
    pub linewidth: f64,
    /// Line style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Opacity in `[0.0, 1.0]` (default `0.9`).
    pub alpha: f32,
    /// Number of evenly spaced directional arrowheads along normalized arc length (default `3`).
    pub n_arrows: usize,
    /// Optional explicit normalized arc-length fractions in `(0.0, 1.0)` overriding `n_arrows`.
    pub arrow_positions: Option<Vec<f64>>,
    /// Directional arrowhead length in pt (default `7.0`).
    pub arrow_size: f64,
    /// Draw an open circle at the initial state (default `false`).
    pub start_marker: bool,
    /// Draw a filled circle at the final state (default `false`).
    pub end_marker: bool,
    /// Optional legend label (attached only to the first continuous segment).
    pub label: Option<String>,
    /// Optional z-order for trajectory lines and start/end markers.
    pub zorder: Option<i32>,
}

impl Default for TrajectoryConfig {
    fn default() -> Self {
        Self {
            color: None,
            linewidth: 1.6,
            linestyle: LineStyle::Solid,
            alpha: 0.9,
            n_arrows: 3,
            arrow_positions: None,
            arrow_size: 7.0,
            start_marker: false,
            end_marker: false,
            label: None,
            zorder: None,
        }
    }
}

/// Interpolate `(x, y)` along a polyline segment given cumulative arc-length array `cum`
/// and local arc-length query `s` in `[0.0, cum.last()]`.
fn interp_polyline(seg_x: &[f64], seg_y: &[f64], cum: &[f64], s: f64) -> (f64, f64) {
    let n = seg_x.len();
    debug_assert!(n >= 2 && cum.len() == n);
    let total = cum[n - 1];
    if s <= 0.0 || total <= 0.0 {
        return (seg_x[0], seg_y[0]);
    }
    if s >= total {
        return (seg_x[n - 1], seg_y[n - 1]);
    }
    // Binary search for the largest index `lo` with `cum[lo] <= s`.
    let idx = cum.partition_point(|&v| v <= s);
    let hi = idx.min(n - 1);
    let lo = hi.saturating_sub(1);
    let span = cum[hi] - cum[lo];
    let t = if span > 1e-15 {
        ((s - cum[lo]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (
        seg_x[lo] + t * (seg_x[hi] - seg_x[lo]),
        seg_y[lo] + t * (seg_y[hi] - seg_y[lo]),
    )
}

/// Plot a phase-space trajectory `(x, y)` with NaN-safe segment splitting, normalized
/// arc-length directional arrowheads, and optional start/end markers.
///
/// Returns the number of directional arrowheads emitted.
pub fn apply_trajectory(
    ax: &mut AxesSpec,
    x: &[f64],
    y: &[f64],
    cfg: &TrajectoryConfig,
    theme: &Theme,
) -> Result<usize, CoreError> {
    if x.len() != y.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "trajectory length mismatch: x={}, y={}",
            x.len(),
            y.len()
        )));
    }
    if !cfg.linewidth.is_finite() || cfg.linewidth <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "trajectory linewidth must be finite and > 0, got {}",
            cfg.linewidth
        )));
    }
    if !cfg.arrow_size.is_finite() || cfg.arrow_size < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "trajectory arrow_size must be finite and >= 0, got {}",
            cfg.arrow_size
        )));
    }
    if x.is_empty() {
        return Ok(0);
    }

    let xscale = ax.config.xscale.clone();
    let yscale = ax.config.yscale.clone();

    // Split on NaN / non-finite points into contiguous finite segments.
    type FiniteSegment = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let mut segments: Vec<FiniteSegment> = Vec::new();
    let mut cur_x = Vec::new();
    let mut cur_y = Vec::new();
    let mut cur_tx = Vec::new();
    let mut cur_ty = Vec::new();
    let mut first_pt: Option<(f64, f64)> = None;
    let mut last_pt: Option<(f64, f64)> = None;
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;

    for (&xv, &yv) in x.iter().zip(y.iter()) {
        let tx = scale_forward(xv, &xscale);
        let ty = scale_forward(yv, &yscale);
        if xv.is_finite() && yv.is_finite() && tx.is_finite() && ty.is_finite() {
            if first_pt.is_none() {
                first_pt = Some((xv, yv));
            }
            last_pt = Some((xv, yv));
            xmin = xmin.min(tx);
            xmax = xmax.max(tx);
            ymin = ymin.min(ty);
            ymax = ymax.max(ty);
            cur_x.push(xv);
            cur_y.push(yv);
            cur_tx.push(tx);
            cur_ty.push(ty);
        } else if !cur_x.is_empty() {
            segments.push((
                std::mem::take(&mut cur_x),
                std::mem::take(&mut cur_y),
                std::mem::take(&mut cur_tx),
                std::mem::take(&mut cur_ty),
            ));
        }
    }
    if !cur_x.is_empty() {
        segments.push((cur_x, cur_y, cur_tx, cur_ty));
    }

    if first_pt.is_none() {
        return Ok(0);
    }

    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);

    let x_span = if (xmax - xmin) > 1e-12 {
        xmax - xmin
    } else {
        1.0
    };
    let y_span = if (ymax - ymin) > 1e-12 {
        ymax - ymin
    } else {
        1.0
    };

    // Emit line segments and build normalized cumulative arc lengths in scale-transformed space.
    struct SegArc {
        tx: Vec<f64>,
        ty: Vec<f64>,
        cum: Vec<f64>,
        start_arc: f64,
        len: f64,
    }

    let mut seg_arcs: Vec<SegArc> = Vec::new();
    let mut total_arc = 0.0;
    let mut emitted_label = false;

    for (sx, sy, stx, sty) in segments {
        if sx.len() < 2 {
            continue;
        }
        let mut cum = Vec::with_capacity(stx.len());
        cum.push(0.0);
        let mut seg_len = 0.0;
        for i in 1..stx.len() {
            let d = ((stx[i] - stx[i - 1]) / x_span).hypot((sty[i] - sty[i - 1]) / y_span);
            seg_len += d;
            cum.push(seg_len);
        }

        let label = if !emitted_label {
            emitted_label = true;
            cfg.label.clone()
        } else {
            None
        };
        ax.series.push(SeriesSpec::Line {
            x: sx,
            y: sy,
            label,
            color: col,
            linewidth: cfg.linewidth,
            linestyle: cfg.linestyle,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha,
            step: StepMode::None,
            zorder: base_z,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        if seg_len > 1e-12 {
            seg_arcs.push(SegArc {
                tx: stx,
                ty: sty,
                cum,
                start_arc: total_arc,
                len: seg_len,
            });
            total_arc += seg_len;
        }
    }

    // Place crisp shaftless directional arrowheads at normalized arc-length fractions.
    let fractions: Vec<f64> = if let Some(ref custom) = cfg.arrow_positions {
        custom
            .iter()
            .copied()
            .filter(|f| f.is_finite() && *f > 0.0 && *f < 1.0)
            .collect()
    } else if cfg.n_arrows > 0 {
        (1..=cfg.n_arrows)
            .map(|k| k as f64 / (cfg.n_arrows + 1) as f64)
            .collect()
    } else {
        Vec::new()
    };

    let mut arrows_emitted = 0usize;
    if total_arc > 1e-12 && cfg.arrow_size > 0.0 {
        let arrow_color = col.with_alpha((col.a * alpha).clamp(0.0, 1.0));
        let head_len = cfg.arrow_size;
        let head_width = cfg.arrow_size * 0.72;

        for frac in fractions {
            let s_global = frac * total_arc;
            // Find the segment owning s_global.
            let Some(seg) = seg_arcs
                .iter()
                .find(|s| s_global >= s.start_arc && s_global <= s.start_arc + s.len)
                .or_else(|| seg_arcs.last())
            else {
                continue;
            };
            let s_local = (s_global - seg.start_arc).clamp(0.0, seg.len);
            let ds = (0.004 * seg.len).max(1e-9);
            let s_minus = (s_local - ds).max(0.0);
            let s_plus = (s_local + ds).min(seg.len);
            if s_plus <= s_minus + 1e-15 {
                continue;
            }
            let t_tail = interp_polyline(&seg.tx, &seg.ty, &seg.cum, s_minus);
            let t_tip = interp_polyline(&seg.tx, &seg.ty, &seg.cum, s_plus);
            let tail = (
                scale_inverse(t_tail.0, &xscale),
                scale_inverse(t_tail.1, &yscale),
            );
            let tip = (
                scale_inverse(t_tip.0, &xscale),
                scale_inverse(t_tip.1, &yscale),
            );
            if !tail.0.is_finite()
                || !tail.1.is_finite()
                || !tip.0.is_finite()
                || !tip.1.is_finite()
                || (tip.0 - tail.0).hypot(tip.1 - tail.1) <= 1e-15
            {
                continue;
            }

            ax.patches.push(PatchSpec::Arrow {
                x: tip.0,
                y: tip.1,
                xytext: [tail.0, tail.1],
                text: None,
                color: arrow_color,
                linewidth: 0.0, // shaftless aspect-independent directional arrowhead
                head_length: head_len,
                head_width,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                zorder: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
            });
            arrows_emitted += 1;
        }
    }

    if cfg.start_marker
        && let Some((sx, sy)) = first_pt
    {
        ax.series.push(SeriesSpec::Scatter {
            x: vec![sx],
            y: vec![sy],
            sizes: vec![34.0],
            color: bg,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: Some(col),
            edgewidth: 1.4,
            alpha,
            label: None,
            zorder: base_z + 2,
            source_len: None,
            source_indices: None,
        });
    }

    if cfg.end_marker
        && let Some((ex, ey)) = last_pt
    {
        ax.series.push(SeriesSpec::Scatter {
            x: vec![ex],
            y: vec![ey],
            sizes: vec![34.0],
            color: col,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: Some(col),
            edgewidth: 1.0,
            alpha,
            label: None,
            zorder: base_z + 2,
            source_len: None,
            source_indices: None,
        });
    }

    Ok(arrows_emitted)
}
