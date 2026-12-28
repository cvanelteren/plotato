use std::collections::HashSet;

use plotato_style::Color;
use serde::{Deserialize, Serialize};

use crate::scale::{ScaleKind, scale_forward, scale_inverse};

/// Golden angle `pi * (3 - sqrt(5))` in radians (~137.507764 deg) used for
/// deterministic radial fanning of coincident or stacked anchor points.
pub(super) const GOLDEN_ANGLE_RAD: f64 = 2.399_963_229_728_653;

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
pub(super) struct BoxProjector<'a> {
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
    pub(super) fn new(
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
    pub(super) fn to_pt(&self, x: f64, y: f64) -> Option<(f64, f64)> {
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
    pub(super) fn to_data(&self, px: f64, py: f64) -> Option<(f64, f64)> {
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
pub(super) struct SolvedBox {
    pub(super) input_idx: usize,
    pub(super) anchor_px: f64,
    pub(super) anchor_py: f64,
    pub(super) cx: f64,
    pub(super) cy: f64,
    /// Full padded half-width (`0.5 * text_w + pad_pt`).
    pub(super) hw: f64,
    /// Full padded half-height (`0.5 * text_h + pad_pt`).
    pub(super) hh: f64,
    /// Unpadded text half-width (`0.5 * text_w`).
    pub(super) text_hw: f64,
    /// Unpadded text half-height (`0.5 * text_h`).
    pub(super) text_hh: f64,
}

#[inline]
pub(super) fn clamp_center(val: f64, half: f64, limit: f64) -> f64 {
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
pub(super) fn wall_aware_separate_1d(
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
pub(super) fn build_obstacle_points_pt(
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
