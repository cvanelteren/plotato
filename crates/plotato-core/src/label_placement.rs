//! Pure-Rust deterministic smart label placement (`adjust_text` / `ggrepel`-style
//! bounding-box collision avoidance with optional leader/callout connectors).
//!
//! Operates strictly in plot-box typographic point coordinates (respecting all
//! [`ScaleKind`] transforms including `Linear`, `Log`, `Symlog`, `Logicle`, etc.)
//! with zero randomness: repeated invocations on identical inputs produce
//! bit-identical output.

use std::collections::HashSet;

use plotato_style::{Color, FontWeight, TextAlign, TextVAlign, estimate_text_size};
use serde::{Deserialize, Serialize};

use crate::scale::{ScaleKind, scale_forward, scale_inverse};
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec};

/// Golden angle `pi * (3 - sqrt(5))` in radians (~137.507764 deg) used for
/// deterministic radial fanning of coincident or stacked anchor points.
const GOLDEN_ANGLE_RAD: f64 = 2.399_963_229_728_653;

/// Maximum number of deduplicated external obstacle points evaluated during force iterations
/// to keep O(ms) latency even on 100k-point scatter/volcano plots.
const MAX_OBSTACLE_POINTS: usize = 512;

/// Input specification for a single point label to be placed without overlaps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelPlacementInput {
    /// Anchor X coordinate in data space.
    pub x: f64,
    /// Anchor Y coordinate in data space.
    pub y: f64,
    /// Label text (supports Plotato mathtext `$...$` and multi-line `\n`).
    pub text: String,
    /// Optional per-label font size override in points (defaults to `cfg.font_size`).
    pub font_size: Option<f64>,
}

impl LabelPlacementInput {
    /// Create a new label placement input at data anchor `(x, y)`.
    pub fn new(x: f64, y: f64, text: impl Into<String>) -> Self {
        Self {
            x,
            y,
            text: text.into(),
            font_size: None,
        }
    }

    /// Attach a per-label font size override in points.
    pub fn with_font_size(mut self, font_size: f64) -> Self {
        self.font_size = Some(font_size);
        self
    }
}

/// Configuration for the deterministic 2D label collision-avoidance solver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelPlacementConfig {
    /// Extra whitespace margin around each label bounding box in points (default `2.5`).
    pub pad_pt: f64,
    /// Exclusion radius around anchor and obstacle points in points (default `4.0`).
    pub point_pad_pt: f64,
    /// Maximum solver iterations (default `150`).
    pub max_iter: usize,
    /// Repulsion step multiplier (default `1.0`).
    pub repel_force: f64,
    /// Gentle spring pull multiplier toward each label's anchor (default `0.08`).
    pub pull_force: f64,
    /// Minimum center displacement in points before drawing a leader connector (default `6.0`).
    pub min_arrow_len_pt: f64,
    /// Whether to emit leader/callout connector arrows for displaced labels (default `true`).
    pub draw_arrows: bool,
    /// Optional connector arrow color (defaults to a subtle slate/neutral tone).
    pub arrow_color: Option<Color>,
    /// Connector arrow shaft linewidth in points (default `0.7`).
    pub arrow_width: f64,
    /// Optional text color override for emitted annotations.
    pub text_color: Option<Color>,
    /// Default label font size in points (default `8.0`).
    pub font_size: f64,
    /// Render placed labels in bold weight (default `false`).
    pub bold: bool,
    /// Clamp every label's full bounding box strictly inside `[0, plot_w_pt] x [0, plot_h_pt]`
    /// (default `true`).
    pub clamp_to_box: bool,
}

impl Default for LabelPlacementConfig {
    fn default() -> Self {
        Self {
            pad_pt: 2.5,
            point_pad_pt: 4.0,
            max_iter: 150,
            repel_force: 1.0,
            pull_force: 0.08,
            min_arrow_len_pt: 6.0,
            draw_arrows: true,
            arrow_color: None,
            arrow_width: 0.7,
            text_color: None,
            font_size: 8.0,
            bold: false,
            clamp_to_box: true,
        }
    }
}

/// Result for a single label after collision-avoidance placement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacedLabel {
    /// Original anchor X coordinate in data space.
    pub anchor_x: f64,
    /// Original anchor Y coordinate in data space.
    pub anchor_y: f64,
    /// Resolved label center X coordinate in data space.
    pub label_x: f64,
    /// Resolved label center Y coordinate in data space.
    pub label_y: f64,
    /// Label text.
    pub text: String,
    /// Euclidean center displacement from the anchor in typographic points.
    pub displaced_pt: f64,
    /// Whether the label moved far enough (and clear of its own box) to warrant a leader line.
    pub needs_arrow: bool,
}

/// Scale-aware 2D projector between data space and plot-box point coordinates
/// `[0, plot_w_pt] x [0, plot_h_pt]`.
struct BoxProjector<'a> {
    fx0: f64,
    fx1: f64,
    fy0: f64,
    fy1: f64,
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
    plot_w_pt: f64,
    plot_h_pt: f64,
}

impl<'a> BoxProjector<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        xscale: &'a ScaleKind,
        yscale: &'a ScaleKind,
        invert_x: bool,
        invert_y: bool,
        plot_w_pt: f64,
        plot_h_pt: f64,
    ) -> Option<Self> {
        if !plot_w_pt.is_finite() || !plot_h_pt.is_finite() || plot_w_pt <= 0.0 || plot_h_pt <= 0.0
        {
            return None;
        }
        let fx0 = scale_forward(x_bounds.0, xscale);
        let fx1 = scale_forward(x_bounds.1, xscale);
        let fy0 = scale_forward(y_bounds.0, yscale);
        let fy1 = scale_forward(y_bounds.1, yscale);
        if !fx0.is_finite()
            || !fx1.is_finite()
            || !fy0.is_finite()
            || !fy1.is_finite()
            || (fx1 - fx0).abs() < 1e-15
            || (fy1 - fy0).abs() < 1e-15
        {
            return None;
        }
        Some(Self {
            fx0,
            fx1,
            fy0,
            fy1,
            xscale,
            yscale,
            invert_x,
            invert_y,
            plot_w_pt,
            plot_h_pt,
        })
    }

    #[inline]
    fn to_pt(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let fx = scale_forward(x, self.xscale);
        let fy = scale_forward(y, self.yscale);
        if !fx.is_finite() || !fy.is_finite() {
            return None;
        }
        let mut nx = (fx - self.fx0) / (self.fx1 - self.fx0);
        let mut ny = (fy - self.fy0) / (self.fy1 - self.fy0);
        if self.invert_x {
            nx = 1.0 - nx;
        }
        if self.invert_y {
            ny = 1.0 - ny;
        }
        let px = nx * self.plot_w_pt;
        let py = ny * self.plot_h_pt;
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    #[inline]
    fn to_data(&self, px: f64, py: f64) -> Option<(f64, f64)> {
        let mut nx = px / self.plot_w_pt;
        let mut ny = py / self.plot_h_pt;
        if self.invert_x {
            nx = 1.0 - nx;
        }
        if self.invert_y {
            ny = 1.0 - ny;
        }
        let fx = self.fx0 + nx * (self.fx1 - self.fx0);
        let fy = self.fy0 + ny * (self.fy1 - self.fy0);
        let dx = scale_inverse(fx, self.xscale);
        let dy = scale_inverse(fy, self.yscale);
        if dx.is_finite() && dy.is_finite() {
            Some((dx, dy))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
struct SolvedBox {
    input_idx: usize,
    anchor_px: f64,
    anchor_py: f64,
    cx: f64,
    cy: f64,
    /// Full padded half-width (`0.5 * text_w + pad_pt`).
    hw: f64,
    /// Full padded half-height (`0.5 * text_h + pad_pt`).
    hh: f64,
    /// Unpadded text half-width (`0.5 * text_w`).
    text_hw: f64,
    /// Unpadded text half-height (`0.5 * text_h`).
    text_hh: f64,
}

#[inline]
fn clamp_center(val: f64, half: f64, limit: f64) -> f64 {
    if limit <= 2.0 * half {
        0.5 * limit
    } else {
        val.clamp(half, limit - half)
    }
}

/// Deterministic wall-aware axis separation helper.
/// Given centers `a`, `b`, required minimum separation `min_sep`, bounds `[min_a, max_a]` and
/// `[min_b, max_b]` (when `clamp_to_box`), returns `(delta_a, delta_b)` to push them apart.
#[inline]
#[allow(clippy::too_many_arguments)]
fn wall_aware_separate_1d(
    a: f64,
    b: f64,
    min_sep: f64,
    gain: f64,
    tie_sign: f64,
    min_a: f64,
    max_a: f64,
    min_b: f64,
    max_b: f64,
    clamp_to_box: bool,
) -> (f64, f64) {
    let diff = b - a;
    let pen = min_sep - diff.abs();
    if pen <= 0.0 {
        return (0.0, 0.0);
    }
    let sign = if diff.abs() > 1e-9 {
        diff.signum()
    } else {
        tie_sign
    };
    let push = (pen + 0.05) * gain;
    if !clamp_to_box {
        return (-0.5 * sign * push, 0.5 * sign * push);
    }
    // Check available room in each box's push direction so a label pinned to a wall
    // transfers its remaining push to its non-walled neighbor.
    let room_a = if sign > 0.0 {
        (a - min_a).max(0.0)
    } else {
        (max_a - a).max(0.0)
    };
    let room_b = if sign > 0.0 {
        (max_b - b).max(0.0)
    } else {
        (b - min_b).max(0.0)
    };
    let total_room = room_a + room_b;
    if total_room <= 1e-9 {
        return (-0.5 * sign * push, 0.5 * sign * push);
    }
    let mut move_a = (0.5 * push).min(room_a);
    let mut move_b = (0.5 * push).min(room_b);
    let rem = push - (move_a + move_b);
    if rem > 0.0 {
        let extra_a = (room_a - move_a).max(0.0).min(rem);
        move_a += extra_a;
        let extra_b = (room_b - move_b).max(0.0).min(rem - extra_a);
        move_b += extra_b;
    }
    (-sign * move_a, sign * move_b)
}

/// Deduplicate external obstacle points on a coarse spatial grid when huge point clouds
/// are present, while always preserving every label anchor point.
fn build_obstacle_points_pt(
    boxes: &[SolvedBox],
    obstacles: &[(f64, f64)],
    proj: &BoxProjector<'_>,
) -> Vec<(f64, f64)> {
    let mut pts = Vec::with_capacity(boxes.len() + obstacles.len().min(MAX_OBSTACLE_POINTS));
    for b in boxes {
        pts.push((b.anchor_px, b.anchor_py));
    }
    if obstacles.is_empty() {
        return pts;
    }

    // Margin around plot box so points just inside/near the frame still repel labels cleanly.
    let margin = 12.0;
    let mut ext_pts: Vec<(f64, f64)> = Vec::new();
    let mut seen_cells: HashSet<(i32, i32)> = HashSet::new();
    let use_grid = obstacles.len() > MAX_OBSTACLE_POINTS;
    let cell_pt = 3.5;

    for &(ox, oy) in obstacles {
        if let Some((px, py)) = proj.to_pt(ox, oy)
            && px >= -margin
            && px <= proj.plot_w_pt + margin
            && py >= -margin
            && py <= proj.plot_h_pt + margin
        {
            if use_grid {
                let gx = (px / cell_pt).floor() as i32;
                let gy = (py / cell_pt).floor() as i32;
                if !seen_cells.insert((gx, gy)) {
                    continue;
                }
            }
            ext_pts.push((px, py));
        }
    }

    if ext_pts.len() > MAX_OBSTACLE_POINTS {
        // Deterministic uniform stride sampling across ext_pts.
        let n = ext_pts.len();
        for k in 0..MAX_OBSTACLE_POINTS {
            let idx = (k * n) / MAX_OBSTACLE_POINTS;
            pts.push(ext_pts[idx]);
        }
    } else {
        pts.extend(ext_pts);
    }

    pts
}

/// Core internal solver operating in plot-box points, returning both the resolved
/// [`PlacedLabel`] entries and their corresponding boxes (guaranteed 1-to-1;
/// unprojectable or non-finite anchors are filtered out before placement).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_boxes_2d(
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
) -> (
    Vec<PlacedLabel>,
    Vec<SolvedBox>,
    Option<(f64, f64, f64, f64)>,
) {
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
    solve_boxes_2d(
        labels, obstacles, x_bounds, y_bounds, xscale, yscale, invert_x, invert_y, plot_w_pt,
        plot_h_pt, cfg,
    )
    .0
}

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

    let (placed, boxes, _) = solve_boxes_2d(
        labels,
        eff_obstacles,
        x_bounds,
        y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        plot_w_pt,
        plot_h_pt,
        cfg,
    );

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    #[allow(clippy::too_many_arguments)]
    fn count_aabb_overlaps(
        placed: &[PlacedLabel],
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        xscale: &ScaleKind,
        yscale: &ScaleKind,
        plot_w_pt: f64,
        plot_h_pt: f64,
        cfg: &LabelPlacementConfig,
    ) -> usize {
        let proj = BoxProjector::new(
            x_bounds, y_bounds, xscale, yscale, false, false, plot_w_pt, plot_h_pt,
        )
        .unwrap();
        let boxes: Vec<(f64, f64, f64, f64)> = placed
            .iter()
            .map(|p| {
                let (cx, cy) = proj.to_pt(p.label_x, p.label_y).unwrap();
                let (tw, th) = estimate_text_size(&p.text, cfg.font_size, cfg.bold);
                let hw = 0.5 * tw + cfg.pad_pt;
                let hh = 0.5 * th + cfg.pad_pt;
                (cx - hw, cy - hh, cx + hw, cy + hh)
            })
            .collect();

        let mut overlaps = 0;
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let (ax0, ay0, ax1, ay1) = boxes[i];
                let (bx0, by0, bx1, by1) = boxes[j];
                if ax0 + 1e-3 < bx1 && bx0 + 1e-3 < ax1 && ay0 + 1e-3 < by1 && by0 + 1e-3 < ay1 {
                    overlaps += 1;
                }
            }
        }
        overlaps
    }

    #[test]
    fn dense_25_point_cluster_zero_overlaps_and_clamped() {
        let mut labels = Vec::with_capacity(25);
        for i in 0..25 {
            // Tightly clustered 5x5 grid around (0.5, 0.5)
            let gx = (i % 5) as f64;
            let gy = (i / 5) as f64;
            let x = 0.45 + 0.025 * gx;
            let y = 0.45 + 0.025 * gy;
            labels.push(LabelPlacementInput::new(x, y, format!("GENE{:02}", i + 1)));
        }
        let cfg = LabelPlacementConfig::default();
        let plot_w = 320.0;
        let plot_h = 240.0;
        let x_bounds = (0.0, 1.0);
        let y_bounds = (0.0, 1.0);

        let placed = place_labels_2d(
            &labels,
            &[],
            x_bounds,
            y_bounds,
            &ScaleKind::Linear,
            &ScaleKind::Linear,
            false,
            false,
            plot_w,
            plot_h,
            &cfg,
        );
        assert_eq!(placed.len(), 25);

        let overlaps = count_aabb_overlaps(
            &placed,
            x_bounds,
            y_bounds,
            &ScaleKind::Linear,
            &ScaleKind::Linear,
            plot_w,
            plot_h,
            &cfg,
        );
        assert_eq!(
            overlaps, 0,
            "expected ZERO AABB overlaps on 25-point cluster"
        );

        // Verify strict clamp-to-box bounds for every placed label AABB.
        let proj = BoxProjector::new(
            x_bounds,
            y_bounds,
            &ScaleKind::Linear,
            &ScaleKind::Linear,
            false,
            false,
            plot_w,
            plot_h,
        )
        .unwrap();
        for p in &placed {
            let (cx, cy) = proj.to_pt(p.label_x, p.label_y).unwrap();
            let (tw, th) = estimate_text_size(&p.text, cfg.font_size, cfg.bold);
            let hw = 0.5 * tw + cfg.pad_pt;
            let hh = 0.5 * th + cfg.pad_pt;
            assert!(
                cx - hw >= -1e-6 && cx + hw <= plot_w + 1e-6,
                "label {} X bounds [{}, {}] escaped [0, {}]",
                p.text,
                cx - hw,
                cx + hw,
                plot_w
            );
            assert!(
                cy - hh >= -1e-6 && cy + hh <= plot_h + 1e-6,
                "label {} Y bounds [{}, {}] escaped [0, {}]",
                p.text,
                cy - hh,
                cy + hh,
                plot_h
            );
        }
    }

    #[test]
    fn identical_coincident_anchors_separate_deterministically() {
        let labels: Vec<LabelPlacementInput> = (0..12)
            .map(|i| LabelPlacementInput::new(5.0, 5.0, format!("P{i}")))
            .collect();
        let cfg = LabelPlacementConfig::default();

        let run1 = place_labels_2d(
            &labels,
            &[],
            (0.0, 10.0),
            (0.0, 10.0),
            &ScaleKind::Linear,
            &ScaleKind::Linear,
            false,
            false,
            260.0,
            200.0,
            &cfg,
        );
        let run2 = place_labels_2d(
            &labels,
            &[],
            (0.0, 10.0),
            (0.0, 10.0),
            &ScaleKind::Linear,
            &ScaleKind::Linear,
            false,
            false,
            260.0,
            200.0,
            &cfg,
        );

        // Bit-identical determinism
        assert_eq!(run1, run2);

        let overlaps = count_aabb_overlaps(
            &run1,
            (0.0, 10.0),
            (0.0, 10.0),
            &ScaleKind::Linear,
            &ScaleKind::Linear,
            260.0,
            200.0,
            &cfg,
        );
        assert_eq!(
            overlaps, 0,
            "coincident anchors must separate with zero overlaps"
        );
        assert!(run1.iter().any(|p| p.needs_arrow));
    }

    #[test]
    fn log_and_symlog_scales_produce_valid_finite_non_overlapping_labels() {
        let labels = vec![
            LabelPlacementInput::new(10.0, 100.0, "Alpha"),
            LabelPlacementInput::new(11.0, 105.0, "Beta"),
            LabelPlacementInput::new(12.0, 110.0, "Gamma"),
            LabelPlacementInput::new(13.0, 108.0, "Delta"),
            LabelPlacementInput::new(10.5, 102.0, "Epsilon"),
        ];
        let cfg = LabelPlacementConfig::default();
        let log10 = ScaleKind::Log { base: 10.0 };
        let placed_log = place_labels_2d(
            &labels,
            &[],
            (1.0, 1000.0),
            (1.0, 10000.0),
            &log10,
            &log10,
            false,
            false,
            280.0,
            200.0,
            &cfg,
        );
        for p in &placed_log {
            assert!(p.label_x.is_finite() && p.label_x > 0.0);
            assert!(p.label_y.is_finite() && p.label_y > 0.0);
        }
        assert_eq!(
            count_aabb_overlaps(
                &placed_log,
                (1.0, 1000.0),
                (1.0, 10000.0),
                &log10,
                &log10,
                280.0,
                200.0,
                &cfg,
            ),
            0
        );

        let symlog = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        let sym_labels = vec![
            LabelPlacementInput::new(-10.0, 0.0, "Neg"),
            LabelPlacementInput::new(-9.5, 0.2, "NearNeg"),
            LabelPlacementInput::new(0.0, 0.0, "Zero"),
            LabelPlacementInput::new(0.1, 0.1, "NearZero"),
            LabelPlacementInput::new(10.0, 0.0, "Pos"),
        ];
        let placed_sym = place_labels_2d(
            &sym_labels,
            &[],
            (-100.0, 100.0),
            (-10.0, 10.0),
            &symlog,
            &ScaleKind::Linear,
            false,
            false,
            280.0,
            200.0,
            &cfg,
        );
        for p in &placed_sym {
            assert!(p.label_x.is_finite() && p.label_y.is_finite());
        }
        assert_eq!(
            count_aabb_overlaps(
                &placed_sym,
                (-100.0, 100.0),
                (-10.0, 10.0),
                &symlog,
                &ScaleKind::Linear,
                280.0,
                200.0,
                &cfg,
            ),
            0
        );
    }

    #[test]
    fn apply_adjust_text_emits_annotations_and_leader_arrows() {
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax.add_scatter(
            vec![1.0, 1.02, 1.04, 1.06, 5.0],
            vec![2.0, 2.02, 2.04, 2.06, 5.0],
            Some("pts"),
            &plotato_style::Theme::default(),
        );
        let labels = vec![
            LabelPlacementInput::new(1.0, 2.0, "TP53"),
            LabelPlacementInput::new(1.02, 2.02, "BRCA1"),
            LabelPlacementInput::new(1.04, 2.04, "EGFR"),
            LabelPlacementInput::new(1.06, 2.06, "MYC"),
        ];
        let cfg = LabelPlacementConfig {
            draw_arrows: true,
            min_arrow_len_pt: 5.0,
            ..LabelPlacementConfig::default()
        };
        let placed = apply_adjust_text(&mut ax, &labels, &[], 300.0, 220.0, &cfg);
        assert_eq!(placed.len(), 4);
        assert_eq!(ax.annotations.len(), 4);
        let arrow_count = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Arrow { .. }))
            .count();
        assert!(
            arrow_count >= 2,
            "clustered labels should emit leader arrows"
        );
    }

    #[test]
    fn unprojectable_log_anchors_are_filtered_1_to_1() {
        let labels = vec![
            LabelPlacementInput::new(-1.0, 2.0, "NegX"),
            LabelPlacementInput::new(0.0, 2.0, "ZeroX"),
            LabelPlacementInput::new(1.0, 2.0, "PosX"),
        ];
        let log10 = ScaleKind::Log { base: 10.0 };
        let cfg = LabelPlacementConfig::default();

        let placed = place_labels_2d(
            &labels,
            &[],
            (0.1, 100.0),
            (0.0, 10.0),
            &log10,
            &ScaleKind::Linear,
            false,
            false,
            260.0,
            180.0,
            &cfg,
        );
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].text, "PosX");
        assert!(placed[0].label_x.is_finite() && placed[0].label_x > 0.0);

        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax.config.xscale = log10;
        ax.config.xlim = Some((0.1, 100.0));
        ax.config.ylim = Some((0.0, 10.0));
        let applied = apply_adjust_text_with_bounds(
            &mut ax,
            &labels,
            &[],
            (0.1, 100.0),
            (0.0, 10.0),
            260.0,
            180.0,
            &cfg,
        );
        assert_eq!(applied.len(), 1);
        assert_eq!(ax.annotations.len(), 1);
        assert_eq!(ax.annotations[0].text, "PosX");
    }
}
