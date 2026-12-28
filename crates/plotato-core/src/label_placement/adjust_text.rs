use plotato_style::{Color, FontWeight, TextAlign, TextVAlign};

use crate::scale::{ScaleKind, scale_forward, scale_inverse};
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec};

use super::boxes::BoxProjector;
use super::solver::{SolveBoxes2dParams, solve_boxes_2d};
use super::{LabelPlacementConfig, LabelPlacementInput, PlacedLabel};

/// Automatically collect 2D data obstacle points `(x, y)` from scatter/line/stem/errorbar
/// series currently attached to `ax`.
pub fn collect_axes_obstacles(ax: &AxesSpec) -> Vec<(f64, f64)> {
    let mut pts = Vec::new();
    for s in &ax.series {
        match s {
            SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::Line { x, y, .. }
            | SeriesSpec::ErrorBar { x, y, .. }
            | SeriesSpec::Quiver { x, y, .. }
            | SeriesSpec::HexBin { x, y, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let (xv, yv) = (x[i], y[i]);
                    if xv.is_finite() && yv.is_finite() {
                        pts.push((xv, yv));
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                for i in 0..n {
                    let b = bottoms
                        .as_ref()
                        .and_then(|bs| bs.get(i).copied())
                        .unwrap_or(0.0);
                    let top = b + heights[i];
                    let pos = positions[i];
                    if pos.is_finite() && top.is_finite() {
                        if *horizontal {
                            pts.push((top, pos));
                        } else {
                            pts.push((pos, top));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    pts
}

/// Infer effective axis bounds `(x_bounds, y_bounds)` directly from an [`AxesSpec`],
/// label anchors, and obstacles when explicit bounds from `plotato-layout` are unavailable.
fn infer_axes_bounds(
    ax: &AxesSpec,
    labels: &[LabelPlacementInput],
    obstacles: &[(f64, f64)],
) -> ((f64, f64), (f64, f64)) {
    let infer_axis = |explicit: Option<(f64, f64)>,
                      scale: &ScaleKind,
                      margin: f64,
                      vals: &[f64]|
     -> (f64, f64) {
        if let Some((lo, hi)) = explicit
            && lo.is_finite()
            && hi.is_finite()
            && (hi - lo).abs() > 1e-15
        {
            return (lo.min(hi), lo.max(hi));
        }
        let is_log = matches!(
            scale,
            ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. }
        );
        let is_logit = matches!(scale, ScaleKind::Logit);
        let mut dmin = f64::INFINITY;
        let mut dmax = f64::NEG_INFINITY;
        for &v in vals {
            if !v.is_finite() || (is_log && v <= 0.0) || (is_logit && !(v > 0.0 && v < 1.0)) {
                continue;
            }
            if v < dmin {
                dmin = v;
            }
            if v > dmax {
                dmax = v;
            }
        }
        if !dmin.is_finite() || !dmax.is_finite() {
            return if is_log { (0.1, 1.0) } else { (0.0, 1.0) };
        }
        let fmin = scale_forward(dmin, scale);
        let fmax = scale_forward(dmax, scale);
        if !fmin.is_finite() || !fmax.is_finite() {
            return (dmin, dmax);
        }
        let span = fmax - fmin;
        let pad = if span.abs() < 1e-12 {
            if fmin.abs() > 1e-12 {
                (0.05 * fmin.abs()).max(1e-6)
            } else {
                0.5
            }
        } else {
            span * margin.max(0.0)
        };
        let lo = scale_inverse(fmin - pad, scale);
        let hi = scale_inverse(fmax + pad, scale);
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() > 1e-15 {
            (lo.min(hi), lo.max(hi))
        } else {
            (dmin, dmax)
        }
    };

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for &(ox, oy) in obstacles {
        xs.push(ox);
        ys.push(oy);
    }
    for l in labels {
        xs.push(l.x);
        ys.push(l.y);
    }
    let x_margin = ax.config.margin_x.unwrap_or(0.05);
    let y_margin = ax.config.margin_y.unwrap_or(0.05);
    (
        infer_axis(ax.config.xlim, &ax.config.xscale, x_margin, &xs),
        infer_axis(ax.config.ylim, &ax.config.yscale, y_margin, &ys),
    )
}

/// Place labels on `ax` using explicitly supplied data bounds `(x_bounds, y_bounds)` and
/// plot-box dimensions `(plot_w_pt, plot_h_pt)`.
///
/// Automatically collects obstacle points from `ax.series` when `obstacles` is empty.
/// Emits positioned [`AnnotationSpec`] items and clean leader [`PatchSpec::Arrow`] connectors
/// from each label box edge to its anchor point whenever `cfg.draw_arrows && placed.needs_arrow`.
#[allow(clippy::too_many_arguments)]
pub fn apply_adjust_text_with_bounds(
    ax: &mut AxesSpec,
    labels: &[LabelPlacementInput],
    obstacles: &[(f64, f64)],
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    plot_w_pt: f64,
    plot_h_pt: f64,
    cfg: &LabelPlacementConfig,
) -> Vec<PlacedLabel> {
    if labels.is_empty() {
        return Vec::new();
    }

    let auto_obstacles: Vec<(f64, f64)>;
    let eff_obstacles: &[(f64, f64)] = if obstacles.is_empty() {
        auto_obstacles = collect_axes_obstacles(ax);
        &auto_obstacles
    } else {
        obstacles
    };

    let (placed, boxes, _) = solve_boxes_2d(&SolveBoxes2dParams {
        labels,
        obstacles: eff_obstacles,
        x_bounds,
        y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        plot_w_pt,
        plot_h_pt,
        cfg,
    });

    let proj = BoxProjector::new(
        x_bounds,
        y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        plot_w_pt,
        plot_h_pt,
    );

    let default_fs = if cfg.font_size.is_finite() && cfg.font_size > 0.0 {
        cfg.font_size
    } else {
        8.0
    };
    let arrow_col = cfg
        .arrow_color
        .unwrap_or_else(|| Color::from_srgb_u8(0x5a, 0x62, 0x6e));
    let arrow_lw = if cfg.arrow_width.is_finite() && cfg.arrow_width > 0.0 {
        cfg.arrow_width
    } else {
        0.7
    };
    let weight = if cfg.bold {
        FontWeight::Bold
    } else {
        FontWeight::Normal
    };

    for (b, pl) in boxes.iter().zip(placed.iter()) {
        let lbl = &labels[b.input_idx];
        let fs = lbl
            .font_size
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(default_fs);

        if cfg.draw_arrows
            && pl.needs_arrow
            && let Some(ref p) = proj
        {
            let vx = b.anchor_px - b.cx;
            let vy = b.anchor_py - b.cy;
            let dist = vx.hypot(vy);
            if dist > 1e-6 {
                let box_hw = b.text_hw + 1.5;
                let box_hh = b.text_hh + 1.5;
                let tx = if vx.abs() > 1e-9 {
                    box_hw / vx.abs()
                } else {
                    f64::INFINITY
                };
                let ty = if vy.abs() > 1e-9 {
                    box_hh / vy.abs()
                } else {
                    f64::INFINITY
                };
                let t_edge = tx.min(ty).min(0.95);
                let edge_px = b.cx + vx * t_edge;
                let edge_py = b.cy + vy * t_edge;

                // Stop the arrow tip slightly short of the scatter marker center.
                let edge_len = (1.0 - t_edge) * dist;
                let tip_backoff = if edge_len > 4.5 { 2.4 } else { 0.0 };
                let tip_px = b.anchor_px - (vx / dist) * tip_backoff;
                let tip_py = b.anchor_py - (vy / dist) * tip_backoff;

                if let (Some((ex, ey)), Some((tx_d, ty_d))) =
                    (p.to_data(edge_px, edge_py), p.to_data(tip_px, tip_py))
                {
                    ax.patches.push(PatchSpec::Arrow {
                        x: tx_d,
                        y: ty_d,
                        xytext: [ex, ey],
                        text: None,
                        color: arrow_col,
                        linewidth: arrow_lw,
                        head_length: 3.2,
                        head_width: 2.2,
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
                }
            }
        }

        ax.annotations.push(AnnotationSpec {
            text: pl.text.clone(),
            x: pl.label_x,
            y: pl.label_y,
            color: cfg.text_color,
            font_size: Some(fs),
            align: TextAlign::Center,
            valign: TextVAlign::Center,
            font_weight: weight,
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
            font_family: None,
        });
    }

    placed
}

/// Place non-overlapping labels onto `ax`, inferring axis bounds from `ax` and automatically
/// collecting obstacle points from `ax.series` when `obstacles` is empty.
pub fn apply_adjust_text(
    ax: &mut AxesSpec,
    labels: &[LabelPlacementInput],
    obstacles: &[(f64, f64)],
    plot_w_pt: f64,
    plot_h_pt: f64,
    cfg: &LabelPlacementConfig,
) -> Vec<PlacedLabel> {
    if labels.is_empty() {
        return Vec::new();
    }

    let auto_obstacles: Vec<(f64, f64)>;
    let eff_obstacles: &[(f64, f64)] = if obstacles.is_empty() {
        auto_obstacles = collect_axes_obstacles(ax);
        &auto_obstacles
    } else {
        obstacles
    };

    let (x_bounds, y_bounds) = infer_axes_bounds(ax, labels, eff_obstacles);
    apply_adjust_text_with_bounds(
        ax,
        labels,
        eff_obstacles,
        x_bounds,
        y_bounds,
        plot_w_pt,
        plot_h_pt,
        cfg,
    )
}
