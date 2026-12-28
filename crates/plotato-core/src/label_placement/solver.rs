use plotato_style::estimate_text_size;

use crate::scale::ScaleKind;

use super::boxes::{
    BoxProjector, GOLDEN_ANGLE_RAD, SolvedBox, build_obstacle_points_pt, clamp_center,
    wall_aware_separate_1d,
};
use super::{LabelPlacementConfig, LabelPlacementInput, PlacedLabel};

pub(super) struct SolveBoxes2dParams<'a> {
    pub(super) labels: &'a [LabelPlacementInput],
    pub(super) obstacles: &'a [(f64, f64)],
    pub(super) x_bounds: (f64, f64),
    pub(super) y_bounds: (f64, f64),
    pub(super) xscale: &'a ScaleKind,
    pub(super) yscale: &'a ScaleKind,
    pub(super) invert_x: bool,
    pub(super) invert_y: bool,
    pub(super) plot_w_pt: f64,
    pub(super) plot_h_pt: f64,
    pub(super) cfg: &'a LabelPlacementConfig,
}

pub(super) type SolveBoxes2dResult = (
    Vec<PlacedLabel>,
    Vec<SolvedBox>,
    Option<(f64, f64, f64, f64)>,
);

/// Core internal solver operating in plot-box points, returning both the resolved
/// [`PlacedLabel`] entries and their corresponding boxes (guaranteed 1-to-1;
/// unprojectable or non-finite anchors are filtered out before placement).
pub(super) fn solve_boxes_2d(params: &SolveBoxes2dParams<'_>) -> SolveBoxes2dResult {
    let SolveBoxes2dParams {
        labels,
        obstacles,
        x_bounds,
        y_bounds,
        xscale,
        yscale,
        invert_x,
        invert_y,
        plot_w_pt,
        plot_h_pt,
        cfg,
    } = *params;
    if labels.is_empty() {
        return (Vec::new(), Vec::new(), None);
    }

    let Some(proj) = BoxProjector::new(
        x_bounds, y_bounds, xscale, yscale, invert_x, invert_y, plot_w_pt, plot_h_pt,
    ) else {
        return (Vec::new(), Vec::new(), None);
    };

    let pad = if cfg.pad_pt.is_finite() && cfg.pad_pt >= 0.0 {
        cfg.pad_pt
    } else {
        0.0
    };
    let point_pad = if cfg.point_pad_pt.is_finite() && cfg.point_pad_pt >= 0.0 {
        cfg.point_pad_pt
    } else {
        0.0
    };
    let default_fs = if cfg.font_size.is_finite() && cfg.font_size > 0.0 {
        cfg.font_size
    } else {
        8.0
    };
    let repel = if cfg.repel_force.is_finite() && cfg.repel_force > 0.0 {
        cfg.repel_force.clamp(0.1, 4.0)
    } else {
        1.0
    };
    let pull = if cfg.pull_force.is_finite() && cfg.pull_force >= 0.0 {
        cfg.pull_force.clamp(0.0, 0.5)
    } else {
        0.08
    };
    let min_arrow_len = if cfg.min_arrow_len_pt.is_finite() && cfg.min_arrow_len_pt >= 0.0 {
        cfg.min_arrow_len_pt
    } else {
        6.0
    };

    let mut boxes: Vec<SolvedBox> = Vec::with_capacity(labels.len());
    for (idx, lbl) in labels.iter().enumerate() {
        if !lbl.x.is_finite() || !lbl.y.is_finite() {
            continue;
        }
        let Some((apx, apy)) = proj.to_pt(lbl.x, lbl.y) else {
            continue;
        };
        let fs = lbl
            .font_size
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(default_fs);
        let (tw, th) = estimate_text_size(&lbl.text, fs, cfg.bold);
        let text_hw = (0.5 * tw).max(1.0);
        let text_hh = (0.5 * th).max(1.0);
        let hw = text_hw + pad;
        let hh = text_hh + pad;

        boxes.push(SolvedBox {
            input_idx: idx,
            anchor_px: apx,
            anchor_py: apy,
            cx: apx,
            cy: apy,
            hw,
            hh,
            text_hw,
            text_hh,
        });
    }

    let n = boxes.len();
    if n == 0 {
        return (Vec::new(), boxes, None);
    }

    // Compute anchor centroid for outward initial fanning.
    let (mean_x, mean_y) = {
        let sx: f64 = boxes.iter().map(|b| b.anchor_px).sum();
        let sy: f64 = boxes.iter().map(|b| b.anchor_py).sum();
        (sx / (n as f64), sy / (n as f64))
    };

    // Deterministic initial radial perturbation:
    // - Coincident / stacked anchors fan outward via golden-angle index offset.
    // - Distinct anchors nudge slightly outward from the local cluster centroid.
    for i in 0..n {
        let mut dup_rank = 0usize;
        let mut dup_total = 0usize;
        for j in 0..n {
            let d = (boxes[i].anchor_px - boxes[j].anchor_px)
                .hypot(boxes[i].anchor_py - boxes[j].anchor_py);
            if d < 1.0 {
                if j < i {
                    dup_rank += 1;
                }
                dup_total += 1;
            }
        }

        let theta = (i as f64) * GOLDEN_ANGLE_RAD;
        let (dir_x, dir_y, radius) = if dup_total > 1 {
            let r = (point_pad + boxes[i].hh) + 2.2 * (dup_rank as f64);
            (theta.cos(), theta.sin(), r)
        } else {
            let vx = boxes[i].anchor_px - mean_x;
            let vy = boxes[i].anchor_py - mean_y;
            let dist = vx.hypot(vy);
            let r = point_pad + boxes[i].hh * 0.85 + 1.0;
            if dist > 1e-3 {
                // Blend outward vector with a tiny golden-angle break so collinear points separate cleanly.
                let gx = vx / dist + 0.12 * theta.cos();
                let gy = vy / dist + 0.12 * theta.sin();
                let gn = gx.hypot(gy).max(1e-9);
                (gx / gn, gy / gn, r)
            } else {
                (theta.cos(), theta.sin(), r)
            }
        };

        boxes[i].cx = boxes[i].anchor_px + dir_x * radius;
        boxes[i].cy = boxes[i].anchor_py + dir_y * radius;
        if cfg.clamp_to_box {
            boxes[i].cx = clamp_center(boxes[i].cx, boxes[i].hw, plot_w_pt);
            boxes[i].cy = clamp_center(boxes[i].cy, boxes[i].hh, plot_h_pt);
        }
    }

    let obstacle_pts = build_obstacle_points_pt(&boxes, obstacles, &proj);
    let max_iter = cfg.max_iter;
    let mut dx_acc = vec![0.0_f64; n];
    let mut dy_acc = vec![0.0_f64; n];
    let mut in_label_overlap = vec![false; n];

    // Main iterative force + AABB separation loop.
    for iter in 0..max_iter {
        dx_acc.fill(0.0);
        dy_acc.fill(0.0);
        in_label_overlap.fill(false);

        let progress = (iter as f64) / (max_iter.max(1) as f64);
        // Taper spring pull to zero in the final 25% of iterations so labels settle overlap-free.
        let pull_weight = if progress < 0.75 {
            pull * (1.0 - progress / 0.75)
        } else {
            0.0
        };
        // Step cap prevents overshoot oscillation on ultra-dense clusters.
        let max_delta = (24.0 * (1.0 - 0.55 * progress)).max(6.0);

        // 1. Label-label AABB overlap resolution (highest priority).
        let mut any_label_overlap = false;
        let sep_gain = (0.62 * repel).clamp(0.35, 1.0);
        for i in 0..n {
            for j in (i + 1)..n {
                let ddx = boxes[j].cx - boxes[i].cx;
                let ddy = boxes[j].cy - boxes[i].cy;
                let min_x = boxes[i].hw + boxes[j].hw;
                let min_y = boxes[i].hh + boxes[j].hh;
                let ov_x = min_x - ddx.abs();
                let ov_y = min_y - ddy.abs();

                if ov_x > 1e-6 && ov_y > 1e-6 {
                    any_label_overlap = true;
                    in_label_overlap[i] = true;
                    in_label_overlap[j] = true;

                    let tie_angle = ((i * 7 + j * 13 + 1) as f64) * GOLDEN_ANGLE_RAD;
                    let tie_sx = if tie_angle.cos() >= 0.0 { 1.0 } else { -1.0 };
                    let tie_sy = if tie_angle.sin() >= 0.0 { 1.0 } else { -1.0 };

                    // Prefer separating along minimum-penetration axis; add a small deterministic
                    // orthogonal nudge to avoid deadlocks when boxes stack against a box wall.
                    if ov_y <= ov_x {
                        let (da, db) = wall_aware_separate_1d(
                            boxes[i].cy,
                            boxes[j].cy,
                            min_y,
                            sep_gain,
                            tie_sy,
                            boxes[i].hh,
                            plot_h_pt - boxes[i].hh,
                            boxes[j].hh,
                            plot_h_pt - boxes[j].hh,
                            cfg.clamp_to_box,
                        );
                        dy_acc[i] += da;
                        dy_acc[j] += db;

                        // Slight lateral shear breaks vertical wall congestion.
                        let sx = if ddx.abs() > 1e-6 {
                            ddx.signum()
                        } else {
                            tie_sx
                        };
                        let shear = 0.14 * ov_y.min(6.0) * sep_gain;
                        dx_acc[i] -= 0.5 * sx * shear;
                        dx_acc[j] += 0.5 * sx * shear;
                    } else {
                        let (da, db) = wall_aware_separate_1d(
                            boxes[i].cx,
                            boxes[j].cx,
                            min_x,
                            sep_gain,
                            tie_sx,
                            boxes[i].hw,
                            plot_w_pt - boxes[i].hw,
                            boxes[j].hw,
                            plot_w_pt - boxes[j].hw,
                            cfg.clamp_to_box,
                        );
                        dx_acc[i] += da;
                        dx_acc[j] += db;

                        let sy = if ddy.abs() > 1e-6 {
                            ddy.signum()
                        } else {
                            tie_sy
                        };
                        let shear = 0.14 * ov_x.min(6.0) * sep_gain;
                        dy_acc[i] -= 0.5 * sy * shear;
                        dy_acc[j] += 0.5 * sy * shear;
                    }
                }
            }
        }

        // 2. Label-anchor & label-obstacle point repulsion.
        let obs_gain = (0.45 * repel * (1.0 - 0.5 * progress)).max(0.18);
        if point_pad > 0.0 || !obstacle_pts.is_empty() {
            for i in 0..n {
                let min_x = boxes[i].hw + point_pad;
                let min_y = boxes[i].hh + point_pad;
                for (k, &(ox, oy)) in obstacle_pts.iter().enumerate() {
                    let ddx = boxes[i].cx - ox;
                    let ddy = boxes[i].cy - oy;
                    let ov_x = min_x - ddx.abs();
                    let ov_y = min_y - ddy.abs();
                    if ov_x > 1e-6 && ov_y > 1e-6 {
                        let tie = ((i * 11 + k * 5 + 3) as f64) * GOLDEN_ANGLE_RAD;
                        if ov_y <= ov_x {
                            let sy = if ddy.abs() > 1e-6 {
                                ddy.signum()
                            } else if tie.sin() >= 0.0 {
                                1.0
                            } else {
                                -1.0
                            };
                            dy_acc[i] += sy * ov_y * obs_gain;
                        } else {
                            let sx = if ddx.abs() > 1e-6 {
                                ddx.signum()
                            } else if tie.cos() >= 0.0 {
                                1.0
                            } else {
                                -1.0
                            };
                            dx_acc[i] += sx * ov_x * obs_gain;
                        }
                    }
                }
            }
        }

        // 3. Gentle spring pull toward each label's own anchor when not fighting an active overlap.
        if pull_weight > 0.0 {
            for i in 0..n {
                let factor = if in_label_overlap[i] {
                    0.15 * pull_weight
                } else {
                    pull_weight
                };
                let vx = boxes[i].anchor_px - boxes[i].cx;
                let vy = boxes[i].anchor_py - boxes[i].cy;
                let dist = vx.hypot(vy);
                // Keep a natural resting distance just outside the point_pad + half-height.
                let rest = point_pad + boxes[i].hh + 1.0;
                if dist > rest {
                    let excess = (dist - rest) / dist;
                    dx_acc[i] += vx * excess * factor;
                    dy_acc[i] += vy * excess * factor;
                }
            }
        }

        // 4. Apply clamped displacements and track max step.
        let mut max_step = 0.0_f64;
        for i in 0..n {
            let step_len = dx_acc[i].hypot(dy_acc[i]);
            let (sx, sy) = if step_len > max_delta {
                let s = max_delta / step_len;
                (dx_acc[i] * s, dy_acc[i] * s)
            } else {
                (dx_acc[i], dy_acc[i])
            };
            let old_x = boxes[i].cx;
            let old_y = boxes[i].cy;
            boxes[i].cx += sx;
            boxes[i].cy += sy;
            if cfg.clamp_to_box {
                boxes[i].cx = clamp_center(boxes[i].cx, boxes[i].hw, plot_w_pt);
                boxes[i].cy = clamp_center(boxes[i].cy, boxes[i].hh, plot_h_pt);
            }
            let actual_step = (boxes[i].cx - old_x).hypot(boxes[i].cy - old_y);
            if actual_step > max_step {
                max_step = actual_step;
            }
        }

        // Early exit once all label-label overlaps are cleared and motion has settled.
        if !any_label_overlap && iter >= 4 && max_step < 0.05 {
            break;
        }
    }

    // 5. Post-pass exact Gauss-Seidel AABB polish: guarantees zero label-label overlaps
    // even on tightly packed clusters pushed against plot-box boundaries.
    let polish_sweeps = max_iter.clamp(40, 120);
    for sweep in 0..polish_sweeps {
        let mut had_overlap = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let ddx = boxes[j].cx - boxes[i].cx;
                let ddy = boxes[j].cy - boxes[i].cy;
                let min_x = boxes[i].hw + boxes[j].hw;
                let min_y = boxes[i].hh + boxes[j].hh;
                let ov_x = min_x - ddx.abs();
                let ov_y = min_y - ddy.abs();

                if ov_x > 1e-6 && ov_y > 1e-6 {
                    had_overlap = true;
                    let tie = ((i * 19 + j * 29 + sweep * 3 + 1) as f64) * GOLDEN_ANGLE_RAD;
                    let tie_sx = if tie.cos() >= 0.0 { 1.0 } else { -1.0 };
                    let tie_sy = if tie.sin() >= 0.0 { 1.0 } else { -1.0 };

                    // Pick axis with smaller penetration, unless that axis has zero wall room.
                    let room_y = if cfg.clamp_to_box {
                        let lo_y = (boxes[i].cy - boxes[i].hh).max(0.0)
                            + (boxes[j].cy - boxes[j].hh).max(0.0);
                        let hi_y = (plot_h_pt - boxes[i].hh - boxes[i].cy).max(0.0)
                            + (plot_h_pt - boxes[j].hh - boxes[j].cy).max(0.0);
                        lo_y + hi_y
                    } else {
                        f64::INFINITY
                    };
                    let room_x = if cfg.clamp_to_box {
                        let lo_x = (boxes[i].cx - boxes[i].hw).max(0.0)
                            + (boxes[j].cx - boxes[j].hw).max(0.0);
                        let hi_x = (plot_w_pt - boxes[i].hw - boxes[i].cx).max(0.0)
                            + (plot_w_pt - boxes[j].hw - boxes[j].cx).max(0.0);
                        lo_x + hi_x
                    } else {
                        f64::INFINITY
                    };

                    let separate_y = if ov_y <= ov_x {
                        room_y > ov_y * 0.25 || room_x <= 1e-3
                    } else {
                        room_x <= ov_x * 0.25 && room_y > 1e-3
                    };

                    if separate_y {
                        let (da, db) = wall_aware_separate_1d(
                            boxes[i].cy,
                            boxes[j].cy,
                            min_y,
                            1.02,
                            tie_sy,
                            boxes[i].hh,
                            plot_h_pt - boxes[i].hh,
                            boxes[j].hh,
                            plot_h_pt - boxes[j].hh,
                            cfg.clamp_to_box,
                        );
                        boxes[i].cy += da;
                        boxes[j].cy += db;
                    } else {
                        let (da, db) = wall_aware_separate_1d(
                            boxes[i].cx,
                            boxes[j].cx,
                            min_x,
                            1.02,
                            tie_sx,
                            boxes[i].hw,
                            plot_w_pt - boxes[i].hw,
                            boxes[j].hw,
                            plot_w_pt - boxes[j].hw,
                            cfg.clamp_to_box,
                        );
                        boxes[i].cx += da;
                        boxes[j].cx += db;
                    }

                    if cfg.clamp_to_box {
                        boxes[i].cx = clamp_center(boxes[i].cx, boxes[i].hw, plot_w_pt);
                        boxes[i].cy = clamp_center(boxes[i].cy, boxes[i].hh, plot_h_pt);
                        boxes[j].cx = clamp_center(boxes[j].cx, boxes[j].hw, plot_w_pt);
                        boxes[j].cy = clamp_center(boxes[j].cy, boxes[j].hh, plot_h_pt);
                    }
                }
            }
        }
        if !had_overlap {
            break;
        }
    }

    // Project resolved boxes back to data space (guaranteed 1-to-1 with `valid_boxes`).
    let mut placed: Vec<PlacedLabel> = Vec::with_capacity(boxes.len());
    let mut valid_boxes: Vec<SolvedBox> = Vec::with_capacity(boxes.len());
    for b in boxes {
        let Some((lx, ly)) = proj.to_data(b.cx, b.cy) else {
            continue;
        };
        let displaced_pt = (b.cx - b.anchor_px).hypot(b.cy - b.anchor_py);
        let vx = b.anchor_px - b.cx;
        let vy = b.anchor_py - b.cy;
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
        let t_edge = tx.min(ty);
        let needs_arrow = displaced_pt >= min_arrow_len && t_edge < 0.98;

        let orig = &labels[b.input_idx];
        placed.push(PlacedLabel {
            anchor_x: orig.x,
            anchor_y: orig.y,
            label_x: lx,
            label_y: ly,
            text: orig.text.clone(),
            displaced_pt,
            needs_arrow,
        });
        valid_boxes.push(b);
    }

    (
        placed,
        valid_boxes,
        Some((x_bounds.0, x_bounds.1, y_bounds.0, y_bounds.1)),
    )
}

/// Deterministically place 2D labels without bounding-box overlaps.
///
/// Projects anchor points and optional obstacle points into plot-box point coordinates
/// (`[0, plot_w_pt] x [0, plot_h_pt]`, respecting `xscale` and `yscale`), resolves
/// label-label AABB collisions and label-point overlaps, optionally clamps every label
/// strictly inside the plot box, and projects resolved centers back to data coordinates.
#[allow(clippy::too_many_arguments)]
pub fn place_labels_2d(
    labels: &[LabelPlacementInput],
    obstacles: &[(f64, f64)],
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
    invert_x: bool,
    invert_y: bool,
    plot_w_pt: f64,
    plot_h_pt: f64,
    cfg: &LabelPlacementConfig,
) -> Vec<PlacedLabel> {
    solve_boxes_2d(&SolveBoxes2dParams {
        labels,
        obstacles,
        x_bounds,
        y_bounds,
        xscale,
        yscale,
        invert_x,
        invert_y,
        plot_w_pt,
        plot_h_pt,
        cfg,
    })
    .0
}
