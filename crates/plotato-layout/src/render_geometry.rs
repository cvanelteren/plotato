//! Shared renderer geometry helpers used across SVG, CPU-direct, and GPU backends.

use plotato_style::TickDirection;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
