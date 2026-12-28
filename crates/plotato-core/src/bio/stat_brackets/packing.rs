use super::super::clinical_and_struct::bio_clean_pos;
use super::{StatBracket, StatBracketConfig};
use crate::scale::{ScaleKind, scale_forward};
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};

/// Small geometric tolerance used when checking horizontal bracket interval overlap.
const INTERVAL_OVERLAP_EPS: f64 = 1e-9;

// ============================================================================

/// Format a p-value using standard publication significance stars:
/// - `p < 1e-4` -> `"****"`
/// - `p < 1e-3` -> `"***"`
/// - `p < 1e-2` -> `"**"`
/// - `p < 0.05` -> `"*"`
/// - `p >= 0.05` (or non-finite / negative) -> `"ns"`
pub fn format_pvalue_stars(p: f64) -> String {
    let s = if !p.is_finite() || p < 0.0 || p >= 0.05 {
        "ns"
    } else if p < 1e-4 {
        "****"
    } else if p < 1e-3 {
        "***"
    } else if p < 1e-2 {
        "**"
    } else {
        "*"
    };
    s.to_string()
}

/// Format a p-value in compact publication decimal or scientific notation.
///
/// - Non-finite or negative values -> `"p = NaN"`
/// - `p == 0.0` or `p < 1e-300` -> `"p < 1e-300"`
/// - `p < 1e-3` -> scientific notation with 2 decimal places (e.g. `"p = 1.23e-4"`)
/// - `1e-3 <= p < 1e-2` -> 4 decimal places (e.g. `"p = 0.0042"`)
/// - `1e-2 <= p < 0.1` -> 3 decimal places (e.g. `"p = 0.032"`)
/// - `p >= 0.1` -> 2 decimal places (e.g. `"p = 0.42"`)
pub fn format_pvalue_scientific(p: f64) -> String {
    if !p.is_finite() || p < 0.0 {
        return "p = NaN".to_string();
    }
    let p = p.min(1.0);
    if p == 0.0 || p < 1e-300 {
        return "p < 1e-300".to_string();
    }
    if p >= 0.1 {
        return format!("p = {p:.2}");
    }
    if p >= 0.01 {
        return format!("p = {p:.3}");
    }
    if p >= 0.001 {
        return format!("p = {p:.4}");
    }

    let mut exp = p.log10().floor() as i32;
    let mut mantissa = p / 10_f64.powi(exp);
    // Round mantissa to 2 decimal places cleanly and handle carry at 10.00.
    mantissa = (mantissa * 100.0).round() / 100.0;
    if mantissa >= 10.0 {
        mantissa /= 10.0;
        exp += 1;
    }
    format!("p = {mantissa:.2}e{exp}")
}

// ============================================================================
// Interval-Packing Layout Engine
// ============================================================================

/// Pack horizontal bracket intervals `(x1, x2)` into non-overlapping vertical tiers.
///
/// Sorts brackets by span width `|x2 - x1|` ascending (breaking ties by left endpoint
/// ascending, then original index), and greedily assigns each bracket the lowest vertical
/// tier (`0, 1, 2, ...`) whose existing intervals do not overlap it (closed-interval
/// overlap so adjacent brackets sharing an endpoint do not collide visually) while never
/// placing a bracket below any already-placed bracket whose interior it strictly overlaps.
///
/// Returns a `Vec<usize>` of length `pairs.len()` in the **original** input order.
pub fn pack_bracket_levels(pairs: &[(f64, f64)]) -> Vec<usize> {
    let n = pairs.len();
    if n == 0 {
        return Vec::new();
    }

    // Normalize intervals and track finite coordinate scale for relative overlap tolerance.
    let mut order: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(n);
    let mut global_min = f64::INFINITY;
    let mut global_max = f64::NEG_INFINITY;
    let mut max_abs = 0.0_f64;
    for (idx, &(a, b)) in pairs.iter().enumerate() {
        if a.is_finite() && b.is_finite() {
            let lo = a.min(b);
            let hi = a.max(b);
            global_min = global_min.min(lo);
            global_max = global_max.max(hi);
            max_abs = max_abs.max(lo.abs()).max(hi.abs());
            order.push((idx, lo, hi, hi - lo));
        }
    }

    let global_span = if global_min.is_finite() && global_max.is_finite() {
        let span = global_max - global_min;
        if span.is_finite() { span } else { max_abs }
    } else {
        0.0
    };
    let eps = if max_abs == 0.0 {
        INTERVAL_OVERLAP_EPS
    } else {
        (INTERVAL_OVERLAP_EPS * global_span).max(64.0 * f64::EPSILON * max_abs)
    };

    order.sort_by(|lhs, rhs| {
        lhs.3
            .total_cmp(&rhs.3)
            .then_with(|| lhs.1.total_cmp(&rhs.1))
            .then_with(|| lhs.0.cmp(&rhs.0))
    });

    let mut levels = vec![0usize; n];
    // tiers[level] holds the normalized (lo, hi) intervals already placed on that tier.
    let mut tiers: Vec<Vec<(f64, f64)>> = Vec::new();

    for (orig_idx, lo, hi, _) in order {
        // Disallow tier inversion: never place a bracket below any already-placed bracket
        // whose interior it strictly overlaps (preserving compact packing for endpoint-touching chains).
        let min_tier = tiers
            .iter()
            .enumerate()
            .filter(|(_, placed)| {
                placed
                    .iter()
                    .any(|&(p_lo, p_hi)| lo < p_hi - eps && hi > p_lo + eps)
            })
            .map(|(t, _)| t + 1)
            .next_back()
            .unwrap_or(0);

        let tier_idx = if let Some((t, placed)) =
            tiers
                .iter_mut()
                .enumerate()
                .skip(min_tier)
                .find(|(_, placed)| {
                    !placed
                        .iter()
                        .any(|&(p_lo, p_hi)| lo <= p_hi + eps && hi >= p_lo - eps)
                }) {
            placed.push((lo, hi));
            t
        } else {
            tiers.push(vec![(lo, hi)]);
            tiers.len() - 1
        };
        levels[orig_idx] = tier_idx;
    }

    levels
}

// ============================================================================
// AxesSpec Data Bounds Inspection & Bracket Emission
// ============================================================================

/// Inspect existing series and patches on `ax` to estimate `(data_ymin, data_ymax, has_zero_bar)`
/// over values whose transformed y-coordinate under `yscale` is finite.
pub(super) fn estimate_data_y_bounds(
    ax: &AxesSpec,
    yscale: &ScaleKind,
) -> (Option<(f64, f64)>, bool) {
    struct Bounds<'a> {
        ymin: f64,
        ymax: f64,
        yscale: &'a ScaleKind,
    }
    impl Bounds<'_> {
        #[inline]
        fn push(&mut self, y: f64) {
            if y.is_finite() && scale_forward(y, self.yscale).is_finite() {
                self.ymin = self.ymin.min(y);
                self.ymax = self.ymax.max(y);
            }
        }
        #[inline]
        fn push_slice(&mut self, ys: &[f64]) {
            for &y in ys {
                self.push(y);
            }
        }
        #[inline]
        fn push_span(&mut self, positions: &[f64], width: f64) {
            let half = 0.5 * width.abs();
            for &p in positions {
                self.push(p - half);
                self.push(p + half);
            }
        }
    }

    let mut bounds = Bounds {
        ymin: f64::INFINITY,
        ymax: f64::NEG_INFINITY,
        yscale,
    };
    let mut has_zero_bar = false;
    let zero_valid = scale_forward(0.0, yscale).is_finite();

    for s in &ax.series {
        match s {
            SeriesSpec::Line { y, .. }
            | SeriesSpec::Scatter { y, .. }
            | SeriesSpec::HexBin { y, .. }
            | SeriesSpec::StreamPlot { y, .. }
            | SeriesSpec::Barbs { y, .. }
            | SeriesSpec::TriColor { y, .. }
            | SeriesSpec::TriContour { y, .. }
            | SeriesSpec::Contour { y, .. } => bounds.push_slice(y),
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                if *horizontal {
                    bounds.push_span(positions, *width);
                } else {
                    for (i, &h) in heights.iter().enumerate() {
                        let base = bottoms
                            .as_ref()
                            .and_then(|bs| bs.get(i).copied())
                            .filter(|v| v.is_finite())
                            .unwrap_or(0.0);
                        if base == 0.0 && h >= 0.0 && zero_valid {
                            has_zero_bar = true;
                        }
                        bounds.push(base);
                        bounds.push(base + h);
                    }
                }
            }
            SeriesSpec::BoxPlot {
                groups,
                positions,
                width,
                horizontal,
                ..
            } => {
                if *horizontal {
                    bounds.push_span(positions, *width);
                } else {
                    for g in groups {
                        bounds.push_slice(&g.values);
                    }
                }
            }
            SeriesSpec::ViolinPlot {
                groups,
                positions,
                width,
                horizontal,
                ..
            } => {
                if *horizontal {
                    bounds.push_span(positions, *width);
                } else {
                    for g in groups {
                        bounds.push_slice(&g.values);
                    }
                }
            }
            SeriesSpec::FillBetween { y1, y2, .. } => {
                bounds.push_slice(y1);
                bounds.push_slice(y2);
            }
            SeriesSpec::ErrorBar { y, yerr, .. } => {
                for (i, &yv) in y.iter().enumerate() {
                    bounds.push(yv);
                    if let Some(err) = yerr
                        .as_ref()
                        .and_then(|e| e.get(i).copied())
                        .filter(|v| v.is_finite())
                    {
                        let ae = err.abs();
                        bounds.push(yv - ae);
                        bounds.push(yv + ae);
                    }
                }
            }
            SeriesSpec::Stem { y, baseline, .. } => {
                bounds.push(*baseline);
                bounds.push_slice(y);
            }
            SeriesSpec::QuadMesh { y_edges, .. } => bounds.push_slice(y_edges),
            SeriesSpec::Image {
                extent: Some([_, _, ey0, ey1]),
                ..
            } => {
                bounds.push(*ey0);
                bounds.push(*ey1);
            }
            SeriesSpec::GeoRaster { y_bounds, .. } => {
                bounds.push(y_bounds.0);
                bounds.push(y_bounds.1);
            }
            _ => {}
        }
    }

    for patch in &ax.patches {
        match patch {
            PatchSpec::Rect { y, height, .. } => {
                bounds.push(*y);
                bounds.push(*y + *height);
            }
            PatchSpec::Polygon { points, .. } => {
                for pt in points {
                    bounds.push(pt[1]);
                }
            }
            PatchSpec::Circle { cy, radius, .. } => {
                let r = radius.abs();
                bounds.push(*cy - r);
                bounds.push(*cy + r);
            }
            _ => {}
        }
    }

    let range =
        (bounds.ymin.is_finite() && bounds.ymax.is_finite()).then_some((bounds.ymin, bounds.ymax));
    (range, has_zero_bar)
}

/// Resolve the display label for a bracket, returning `None` if it should be hidden under `hide_ns`.
pub(super) fn resolve_bracket_label(
    bracket: &StatBracket,
    cfg: &StatBracketConfig,
) -> Option<Option<String>> {
    let alpha = bio_clean_pos(cfg.alpha, 0.05);

    if cfg.hide_ns {
        if let Some(p) = bracket.pvalue
            && (!p.is_finite() || p < 0.0 || p >= alpha)
        {
            return None;
        }
        if bracket.pvalue.is_none()
            && let Some(ref lbl) = bracket.label
            && lbl.trim().eq_ignore_ascii_case("ns")
        {
            return None;
        }
    }

    if let Some(ref lbl) = bracket.label {
        let trimmed = lbl.trim();
        return Some((!trimmed.is_empty()).then(|| lbl.clone()));
    }

    if let Some(p) = bracket.pvalue {
        let formatted = cfg.pvalue_format.format(p);
        return Some((!formatted.trim().is_empty()).then_some(formatted));
    }

    Some(None)
}
