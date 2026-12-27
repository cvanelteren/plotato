//! Shared renderer geometry helpers used across SVG, CPU-direct, and GPU backends.

use crate::{PositionedText, Rect};
use plotato_style::{FontWeight, TextAlign, TickDirection, estimate_text_size};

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

/// Filter non-finite values, sort ascending, and deduplicate colorbar boundary edges.
pub fn clean_sorted_boundaries(boundaries: &[f64]) -> Option<Vec<f64>> {
    let mut clean: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|b| b.is_finite())
        .collect();
    if clean.len() < 2 {
        return None;
    }
    if !clean.windows(2).all(|w| w[0] <= w[1]) {
        clean.sort_by(|a, b| a.total_cmp(b));
    }
    clean.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0));
    if clean.len() < 2 {
        return None;
    }
    Some(clean)
}

/// Adjust an unframed colorbar rectangle and its optional label so the label stays inside the figure.
pub fn adjust_colorbar_rect_and_label(
    mut bar_rect: Rect,
    horizontal: bool,
    label: Option<&PositionedText>,
    fig_w: f64,
    fig_h: f64,
) -> (Rect, Option<PositionedText>) {
    let Some(orig_lbl) = label else {
        return (bar_rect, None);
    };
    let mut lbl = orig_lbl.clone();
    if !fig_w.is_finite() || !fig_h.is_finite() || fig_w <= 8.0 || fig_h <= 8.0 {
        return (bar_rect, Some(lbl));
    }
    let margin = 2.0;
    let (tw, th) = estimate_text_size(&lbl.text, lbl.font_size, lbl.weight == FontWeight::Bold);
    let (sin_r, cos_r) = lbl.rotation_deg.to_radians().sin_cos();
    let box_w = tw * cos_r.abs() + th * sin_r.abs();
    let box_h = tw * sin_r.abs() + th * cos_r.abs();
    let (left_ext, right_ext) = match lbl.align {
        TextAlign::Left => (0.5 * th * sin_r.abs(), box_w - 0.5 * th * sin_r.abs()),
        TextAlign::Right => (box_w - 0.5 * th * sin_r.abs(), 0.5 * th * sin_r.abs()),
        TextAlign::Center => (0.5 * box_w, 0.5 * box_w),
    };
    let half_h = 0.5 * box_h;

    if horizontal {
        if lbl.x > bar_rect.right() && lbl.x + right_ext > fig_w - margin {
            let overflow = (lbl.x + right_ext) - (fig_w - margin);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.width -= shrink;
            lbl.x -= shrink;
        } else if lbl.x < bar_rect.x && lbl.x - left_ext < margin {
            let overflow = margin - (lbl.x - left_ext);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.x += shrink;
            bar_rect.width -= shrink;
            lbl.x += shrink;
        }
    } else if lbl.y < bar_rect.y && lbl.y - half_h < margin {
        let overflow = margin - (lbl.y - half_h);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.y += shrink;
        bar_rect.height -= shrink;
        lbl.y += shrink;
    } else if lbl.y > bar_rect.bottom() && lbl.y + half_h > fig_h - margin {
        let overflow = (lbl.y + half_h) - (fig_h - margin);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.height -= shrink;
        lbl.y -= shrink;
    }

    let min_x = margin + left_ext;
    let max_x = fig_w - margin - right_ext;
    if min_x <= max_x {
        lbl.x = lbl.x.clamp(min_x, max_x);
    }
    let min_y = margin + half_h;
    let max_y = fig_h - margin - half_h;
    if min_y <= max_y {
        lbl.y = lbl.y.clamp(min_y, max_y);
    }
    (bar_rect, Some(lbl))
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_style::Color;

    #[test]
    fn clamp_tick_width_handles_nonpositive_nonfinite_and_caps() {
        assert_eq!(clamp_tick_width_pt(0.0, &[0.0, 10.0], 100.0), 0.0);
        assert_eq!(clamp_tick_width_pt(-1.0, &[0.0, 10.0], 100.0), 0.0);
        assert_eq!(clamp_tick_width_pt(f64::NAN, &[0.0, 10.0], 100.0), 0.0);
        assert_eq!(clamp_tick_width_pt(f64::INFINITY, &[0.0, 10.0], 100.0), 0.0);

        // Absolute ceiling of 8 pt even on wide spans.
        assert_eq!(clamp_tick_width_pt(20.0, &[0.0, 500.0], 1000.0), 8.0);

        // Spacing cap is 40% of minimum gap (> 1e-3), floored at 1.0 pt.
        assert!((clamp_tick_width_pt(5.0, &[30.0, 10.0, 20.0], 200.0) - 4.0).abs() < 1e-12);
        assert!((clamp_tick_width_pt(5.0, &[0.0, 1.0], 200.0) - 1.0).abs() < 1e-12);

        // Coincident ticks within 1e-3 are ignored when computing min_gap.
        assert!((clamp_tick_width_pt(5.0, &[10.0 - 5e-4, 10.0, 20.0], 200.0) - 4.0).abs() < 1e-12);
        // All ticks coincident -> falls back to span_cap.
        assert!((clamp_tick_width_pt(5.0, &[10.0, 10.0], 20.0) - 2.4).abs() < 1e-12);
        // Non-finite positions do not panic thanks to total_cmp.
        assert!((clamp_tick_width_pt(5.0, &[f64::NAN, 10.0, 20.0], 200.0) - 4.0).abs() < 1e-12);

        // Single tick or empty ticks -> falls back to span_cap (floored at 1.0 pt).
        assert!((clamp_tick_width_pt(5.0, &[10.0], 20.0) - 2.4).abs() < 1e-12);
        assert!((clamp_tick_width_pt(5.0, &[], 5.0) - 1.0).abs() < 1e-12);
        assert!((clamp_tick_width_pt(0.6, &[], 5.0) - 0.6).abs() < 1e-12);
    }

    #[test]
    fn tick_endpoints_preserves_direction_and_sign() {
        assert_eq!(
            tick_endpoints(10.0, 4.0, TickDirection::Out, true),
            (10.0, 14.0)
        );
        assert_eq!(
            tick_endpoints(10.0, 4.0, TickDirection::Out, false),
            (10.0, 6.0)
        );
        assert_eq!(
            tick_endpoints(10.0, 4.0, TickDirection::In, true),
            (6.0, 10.0)
        );
        assert_eq!(
            tick_endpoints(10.0, 4.0, TickDirection::In, false),
            (14.0, 10.0)
        );
        assert_eq!(
            tick_endpoints(10.0, 4.0, TickDirection::InOut, true),
            (8.0, 12.0)
        );
        assert_eq!(
            tick_endpoints(10.0, 4.0, TickDirection::InOut, false),
            (12.0, 8.0)
        );
    }

    #[test]
    fn clean_sorted_boundaries_filters_sorts_and_dedups() {
        assert_eq!(clean_sorted_boundaries(&[]), None);
        assert_eq!(clean_sorted_boundaries(&[1.0]), None);
        assert_eq!(
            clean_sorted_boundaries(&[f64::NAN, 1.0, f64::INFINITY]),
            None
        );
        assert_eq!(clean_sorted_boundaries(&[5.0, 5.0 + 1e-13]), None);
        assert_eq!(
            clean_sorted_boundaries(&[3.0, f64::NAN, 1.0, 2.0, 1.0 + 1e-13, f64::NEG_INFINITY]),
            Some(vec![1.0, 2.0, 3.0])
        );
        // Relative tolerance scales with large magnitudes.
        assert_eq!(
            clean_sorted_boundaries(&[1e9, 1e9 + 5e-4, 2e9]),
            Some(vec![1e9, 2e9])
        );
    }

    #[test]
    fn adjust_colorbar_rect_and_label_handles_bypass_and_overflow() {
        let bar = Rect::new(20.0, 20.0, 100.0, 10.0);
        // No label -> unchanged.
        assert_eq!(
            adjust_colorbar_rect_and_label(bar, true, None, 200.0, 100.0),
            (bar, None)
        );

        let make_lbl = |x: f64, y: f64, align: TextAlign, rotation_deg: f64| PositionedText {
            text: "Temperature (K)".to_string(),
            x,
            y,
            font_size: 10.0,
            weight: FontWeight::Normal,
            color: Color::BLACK,
            align,
            rotation_deg,
        };

        // Tiny or non-finite figure dimensions bypass shrinking/clamping.
        let orig = make_lbl(125.0, 25.0, TextAlign::Left, 0.0);
        assert_eq!(
            adjust_colorbar_rect_and_label(bar, true, Some(&orig), 8.0, 100.0),
            (bar, Some(orig.clone()))
        );
        assert_eq!(
            adjust_colorbar_rect_and_label(bar, true, Some(&orig), f64::NAN, 100.0),
            (bar, Some(orig.clone()))
        );

        // Horizontal colorbar with right-side label overflowing figure width shrinks bar width
        // (preserving >= 12 pt minimum) and shifts label left.
        let right_lbl = make_lbl(124.0, 25.0, TextAlign::Left, 0.0);
        let (adj_bar, adj_lbl) =
            adjust_colorbar_rect_and_label(bar, true, Some(&right_lbl), 140.0, 100.0);
        let adj_lbl = adj_lbl.unwrap();
        assert!(adj_bar.width < bar.width);
        assert!(adj_bar.width >= 12.0);
        assert!(adj_lbl.x < right_lbl.x);

        // Vertical colorbar with bottom label overflowing figure height shrinks bar height.
        let vbar = Rect::new(50.0, 20.0, 10.0, 80.0);
        let bot_lbl = make_lbl(55.0, 106.0, TextAlign::Center, 0.0);
        let (adj_vbar, adj_vlbl) =
            adjust_colorbar_rect_and_label(vbar, false, Some(&bot_lbl), 200.0, 110.0);
        let adj_vlbl = adj_vlbl.unwrap();
        assert!(adj_vbar.height < vbar.height);
        assert!(adj_vbar.height >= 12.0);
        assert!(adj_vlbl.y < bot_lbl.y);

        // Rotated vertical label on top side overflowing top margin shifts y downward.
        let top_lbl = make_lbl(55.0, 10.0, TextAlign::Center, -90.0);
        let (adj_vbar_top, adj_top_lbl) =
            adjust_colorbar_rect_and_label(vbar, false, Some(&top_lbl), 200.0, 150.0);
        let adj_top_lbl = adj_top_lbl.unwrap();
        assert!(adj_vbar_top.y > vbar.y);
        assert!(adj_vbar_top.height < vbar.height);
        assert!(adj_top_lbl.y > top_lbl.y);
    }
}
