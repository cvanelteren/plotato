//! Shared Cartesian axes chrome geometry planners used across SVG, PDF, Typst, CPU-direct, and GPU backends.

pub mod secondary;
pub mod spines;
pub mod ticks;
pub mod twins;

use crate::display_list::DisplayRect;
use crate::{Side, SpineOffset};
use plotato_style::{TextAlign, TickDirection, estimate_text_size};

/// Resolve the screen coordinate (in points) of an axes spine given optional spine offsets.
pub fn resolve_spine_coord_rect(pb: DisplayRect, side: Side, offsets: &[SpineOffset]) -> f64 {
    if let Some(off) = offsets.iter().rev().find(|o| o.side == side) {
        if let Some(f) = off.axes_frac.filter(|v| v.is_finite()) {
            return match side {
                Side::Left | Side::Right => pb.x + f * pb.width,
                Side::Top | Side::Bottom => pb.bottom() - f * pb.height,
            };
        }
        if let Some(pt) = off.outward_pt.filter(|v| v.is_finite()) {
            return match side {
                Side::Left => pb.x - pt,
                Side::Right => pb.right() + pt,
                Side::Top => pb.y - pt,
                Side::Bottom => pb.bottom() + pt,
            };
        }
    }
    match side {
        Side::Left => pb.x,
        Side::Right => pb.right(),
        Side::Top => pb.y,
        Side::Bottom => pb.bottom(),
    }
}

/// Clamp a requested tick stroke width in points so adjacent ticks never fuse into a solid band.
pub fn clamp_tick_width_pt(raw_w: f64, tick_positions: &[f64], axis_span_pt: f64) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return 0.0;
    }
    let mut min_gap = f64::INFINITY;
    if tick_positions.len() >= 2 {
        let mut sorted = tick_positions.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            let g = (w[1] - w[0]).abs();
            if g > 1e-3 {
                min_gap = min_gap.min(g);
            }
        }
    }
    let span_cap = (axis_span_pt * 0.12).max(1.0);
    let gap_cap = if min_gap.is_finite() {
        (min_gap * 0.4).max(1.0)
    } else {
        span_cap
    };
    raw_w.min(gap_cap).min(span_cap).min(8.0)
}

/// Compute the `(start, end)` endpoints of a tick mark along the axis normal.
#[inline]
pub fn tick_endpoints(
    pos: f64,
    size: f64,
    dir: TickDirection,
    positive_outward: bool,
) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

/// Typography and padding parameters for tick label placement.
#[derive(Debug, Clone, Copy)]
pub struct TickLabelPlacement {
    /// Outward tick offset from the spine in points.
    pub out_off: f64,
    /// Padding between tick tip and label in points.
    pub tick_pad: f64,
    /// Font size in points.
    pub font_size: f64,
    /// Whether the tick label is bold.
    pub bold: bool,
    /// Rotation angle in degrees (spec convention, negated for SVG/screen).
    pub rotation_deg: f64,
}

/// Compute `(anchor_y, text_align, svg_rotation_deg)` for a horizontal (X) tick label.
#[inline]
pub fn place_x_tick_label(
    label: &str,
    spine_y: f64,
    cfg: TickLabelPlacement,
    is_bottom: bool,
) -> (f64, TextAlign, f64) {
    let rot = if cfg.rotation_deg.is_finite() {
        -cfg.rotation_deg
    } else {
        0.0
    };
    let (_, th) = estimate_text_size(label, cfg.font_size, cfg.bold);
    let cos_t = rot.to_radians().cos().abs();
    if is_bottom {
        let ay = spine_y + cfg.out_off + cfg.tick_pad + 0.5 * th * cos_t;
        let aln = if rot > 1e-6 {
            TextAlign::Left
        } else if rot < -1e-6 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        (ay, aln, rot)
    } else {
        let ay = spine_y - cfg.out_off - cfg.tick_pad - 0.5 * th * cos_t;
        let aln = if rot > 1e-6 {
            TextAlign::Right
        } else if rot < -1e-6 {
            TextAlign::Left
        } else {
            TextAlign::Center
        };
        (ay, aln, rot)
    }
}

/// Compute `(anchor_x, text_align, svg_rotation_deg)` for a vertical (Y) tick label.
#[inline]
pub fn place_y_tick_label(
    label: &str,
    spine_x: f64,
    cfg: TickLabelPlacement,
    is_left: bool,
) -> (f64, TextAlign, f64) {
    let rot_y = if cfg.rotation_deg.is_finite() {
        -cfg.rotation_deg
    } else {
        0.0
    };
    let (_, th) = estimate_text_size(label, cfg.font_size, cfg.bold);
    let sin_t = rot_y.to_radians().sin().abs();
    let (label_x, align) = if is_left {
        if (rot_y.abs() - 90.0).abs() < 1.0 {
            (
                spine_x - cfg.out_off - cfg.tick_pad - 0.5 * th,
                TextAlign::Center,
            )
        } else {
            (
                spine_x - cfg.out_off - cfg.tick_pad - 0.5 * th * sin_t,
                TextAlign::Right,
            )
        }
    } else if (rot_y.abs() - 90.0).abs() < 1.0 {
        (
            spine_x + cfg.out_off + cfg.tick_pad + 0.5 * th,
            TextAlign::Center,
        )
    } else {
        (
            spine_x + cfg.out_off + cfg.tick_pad + 0.5 * th * sin_t,
            TextAlign::Left,
        )
    };
    (label_x, align, rot_y)
}
