//! Shared colorbar normalization, gradient stop, cap/body geometry, legend swatch,
//! and polar radius math used across SVG, CPU-direct, and GPU backends.

use crate::{ColorNorm, ColorbarExtend, LegendEntry, LegendSwatchKind, Side};
use plotato_style::{Color, Colormap, TickDirection};

/// Filter non-finite values, sort ascending, and deduplicate colorbar boundary edges
/// using the shared scale-aware relative tolerance from [`crate::norm::clean_sorted_edges`].
pub fn clean_sorted_boundaries(boundaries: &[f64]) -> Option<Vec<f64>> {
    crate::norm::clean_sorted_edges(boundaries).map(std::borrow::Cow::into_owned)
}

/// Sample `cmap` at clamped `t` in `[0.0, 1.0]`, reversing when `reverse` is true.
#[inline]
pub fn sample_cmap_clamped(cmap: &Colormap, t: f64, reverse: bool) -> Color {
    let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
    cmap.sample(if reverse { 1.0 - clamped } else { clamped })
}

fn boundary_value_to_frac(v: f64, edges: &[f64]) -> Option<Option<f64>> {
    let clean = clean_sorted_boundaries(edges)?;
    let n_bins = clean.len() - 1;
    let lo = clean[0];
    let hi = clean[n_bins];
    let span = (hi - lo).abs();
    if span < 1e-30 {
        return Some(None);
    }
    let tol = 1e-6 * span;
    if v < lo - tol || v > hi + tol {
        return Some(None);
    }
    if v <= lo {
        return Some(Some(0.0));
    }
    if v >= hi {
        return Some(Some(1.0));
    }
    let idx = clean
        .partition_point(|&b| b <= v)
        .saturating_sub(1)
        .min(n_bins - 1);
    let e0 = clean[idx];
    let e1 = clean[idx + 1];
    let local = if (e1 - e0).abs() < 1e-30 {
        0.0
    } else {
        ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
    };
    Some(Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0)))
}

/// Map a colorbar tick/data value `v` to a normalized bar coordinate in `[0.0, 1.0]`,
/// keeping tick positions strictly synced with gradient stop warping across backends.
pub fn colorbar_value_to_frac(v: f64, vmin: f64, vmax: f64, norm: &ColorNorm) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    match norm {
        ColorNorm::Boundary(edges) | ColorNorm::Segmented(edges) => {
            if let Some(res) = boundary_value_to_frac(v, edges) {
                return res;
            }
        }
        ColorNorm::Discrete {
            boundaries, inner, ..
        } => {
            if let Some(res) = boundary_value_to_frac(v, boundaries) {
                return res;
            }
            // Degenerate boundaries fall back to the inner norm.
            return colorbar_value_to_frac(v, vmin, vmax, inner);
        }
        _ => {}
    }

    if !vmin.is_finite() || !vmax.is_finite() {
        return None;
    }
    let (lo, hi) = if vmin <= vmax {
        (vmin, vmax)
    } else {
        (vmax, vmin)
    };
    let span = hi - lo;
    if span.abs() < 1e-30 {
        return ((v - lo).abs() <= 1e-12 * lo.abs().max(1.0)).then_some(0.5);
    }
    let raw_u = (v - lo) / span;
    if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
        return None;
    }
    // TwoSlope / Diverging (finite vcenter), SeaLevel (finite sea_level), and Power warp
    // gradient stops over linear bar coordinates `t = (v - lo) / span`, so tick `v` aligns
    // with `raw_u`. Other norms use uniform stops and place ticks at `norm.normalize(v, lo, hi)`.
    let u = match norm {
        ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. }
            if vcenter.is_finite() =>
        {
            raw_u
        }
        ColorNorm::SeaLevel { sea_level } if sea_level.is_finite() => raw_u,
        ColorNorm::Power { .. } => raw_u,
        _ => norm.normalize(v, lo, hi),
    };
    Some(u.clamp(0.0, 1.0))
}

/// Compute `(bar_position_t, colormap_sample_t)` pairs for a continuous colorbar gradient.
pub fn colorbar_continuous_stop_pairs(
    norm: &ColorNorm,
    lo: f64,
    hi: f64,
    n_stops: usize,
) -> Vec<(f64, f64)> {
    let n_stops = n_stops.max(2);
    let span = hi - lo;
    let valid_span = lo.is_finite() && hi.is_finite() && span.abs() >= 1e-30;
    let mut pairs = Vec::with_capacity(n_stops + 2);

    match norm {
        ColorNorm::SeaLevel { sea_level } if valid_span && sea_level.is_finite() => {
            const OCEAN_TOP: f64 = 127.0 / 255.0;
            const LAND_BASE: f64 = 128.0 / 255.0;
            let tc = ((sea_level - lo) / span).clamp(0.0, 1.0);
            if tc > 1e-6 && tc < 1.0 - 1e-6 {
                let half = (n_stops / 2).max(2);
                for s in 0..half {
                    let frac = s as f64 / half as f64;
                    pairs.push((frac * tc, frac * OCEAN_TOP));
                }
                pairs.push((tc, OCEAN_TOP));
                pairs.push((tc, LAND_BASE));
                for s in 1..=half {
                    let frac = s as f64 / half as f64;
                    pairs.push((tc + frac * (1.0 - tc), LAND_BASE + frac * (1.0 - LAND_BASE)));
                }
            } else {
                for s in 0..n_stops {
                    let t = s as f64 / (n_stops - 1) as f64;
                    let val = lo + t * span;
                    pairs.push((t, norm.normalize(val, lo, hi)));
                }
            }
        }
        ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. }
            if valid_span && vcenter.is_finite() =>
        {
            let mut ts: Vec<f64> = (0..n_stops)
                .map(|s| s as f64 / (n_stops - 1) as f64)
                .collect();
            let tc = ((vcenter - lo) / span).clamp(0.0, 1.0);
            if tc > 0.0 && tc < 1.0 {
                ts.push(tc);
                ts.sort_by(f64::total_cmp);
                ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
            for t in ts {
                let val = lo + t * span;
                pairs.push((t, norm.normalize(val, lo, hi)));
            }
        }
        ColorNorm::Power { .. } if valid_span => {
            for s in 0..n_stops {
                let t = s as f64 / (n_stops - 1) as f64;
                let val = lo + t * span;
                pairs.push((t, norm.normalize(val, lo, hi)));
            }
        }
        _ => {
            for s in 0..n_stops {
                let t = s as f64 / (n_stops - 1) as f64;
                pairs.push((t, t));
            }
        }
    }
    pairs
}

/// Compute discrete colorbar bins `(lo_u, hi_u, color)` when `norm` is `Boundary` or `Discrete`
/// with valid sorted boundaries.
pub fn colorbar_discrete_bins(
    norm: &ColorNorm,
    cmap: &Colormap,
    reverse: bool,
    lo_v: f64,
    hi_v: f64,
) -> Option<Vec<(f64, f64, Color)>> {
    let (clean, inner_opt, inner_vmin, inner_vmax, descending) = match norm {
        ColorNorm::Discrete {
            boundaries,
            inner,
            inner_vmin,
            inner_vmax,
            descending,
        } => (
            clean_sorted_boundaries(boundaries)?,
            Some(inner.as_ref()),
            *inner_vmin,
            *inner_vmax,
            *descending,
        ),
        ColorNorm::Boundary(boundaries) => (
            clean_sorted_boundaries(boundaries)?,
            None,
            None,
            None,
            false,
        ),
        _ => return None,
    };
    let n_bins = clean.len() - 1;
    let lo_b = clean[0];
    let hi_b = clean[n_bins];
    let mut bins = Vec::with_capacity(n_bins);
    for i in 0..n_bins {
        let lo_u = i as f64 / n_bins as f64;
        let hi_u = (i + 1) as f64 / n_bins as f64;
        let col = if let Some(inner) = inner_opt {
            let center = 0.5 * (clean[i] + clean[i + 1]);
            let base_t = ColorNorm::discrete_bin_t(
                inner,
                center,
                (lo_b, hi_b),
                (lo_v, hi_v),
                (inner_vmin, inner_vmax),
            );
            let raw_t = if descending { 1.0 - base_t } else { base_t };
            sample_cmap_clamped(cmap, raw_t, reverse)
        } else {
            cmap.sample_discrete_bin(i, n_bins, reverse)
        };
        bins.push((lo_u, hi_u, col));
    }
    Some(bins)
}

/// Compute `(offset_t, Color)` gradient stops for any [`ColorNorm`], including step-function
/// stops for `Boundary`/`Discrete` norms and warped stops for `SeaLevel`/`TwoSlope`/`Diverging`/`Power`.
pub fn colorbar_gradient_stops(
    cmap: &Colormap,
    reverse: bool,
    norm: &ColorNorm,
    lo: f64,
    hi: f64,
    n_stops: usize,
) -> Vec<(f64, Color)> {
    match norm {
        ColorNorm::Boundary(boundaries) if boundaries.len() >= 2 => {
            if let Some(bins) = colorbar_discrete_bins(norm, cmap, reverse, lo, hi) {
                let mut stops = Vec::with_capacity(bins.len() * 2);
                for (lo_t, hi_t, col) in bins {
                    stops.push((lo_t, col));
                    stops.push((hi_t, col));
                }
                return stops;
            }
        }
        ColorNorm::Discrete {
            inner, descending, ..
        } => {
            if let Some(bins) = colorbar_discrete_bins(norm, cmap, reverse, lo, hi) {
                let mut stops = Vec::with_capacity(bins.len() * 2);
                for (lo_t, hi_t, col) in bins {
                    stops.push((lo_t, col));
                    stops.push((hi_t, col));
                }
                return stops;
            }
            return colorbar_gradient_stops(cmap, reverse ^ *descending, inner, lo, hi, n_stops);
        }
        _ => {}
    }

    colorbar_continuous_stop_pairs(norm, lo, hi, n_stops)
        .into_iter()
        .map(|(t, sample_t)| (t, sample_cmap_clamped(cmap, sample_t, reverse)))
        .collect()
}

/// Derived cap flags and main ramp rectangle for a colorbar with optional `extend` caps.
#[derive(Debug, Clone, Copy)]
pub struct ColorbarBodyGeom {
    pub has_min: bool,
    pub has_max: bool,
    pub cap_len: f64,
    /// `[x, y, width, height]` of the main ramp body.
    pub body: [f64; 4],
}

impl ColorbarBodyGeom {
    /// Compute cap lengths and body rectangle inside `full = [x, y, width, height]`.
    pub fn compute(
        full: [f64; 4],
        horizontal: bool,
        extend: ColorbarExtend,
        extend_size_pt: Option<f64>,
    ) -> Self {
        let [fx, fy, fw, fh] = full;
        let has_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let has_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let (thickness, length) = if horizontal { (fh, fw) } else { (fw, fh) };
        let cap_len = if has_min || has_max {
            if let Some(custom_cap) = extend_size_pt.filter(|v| v.is_finite() && *v > 0.0) {
                custom_cap.min(length * 0.35)
            } else {
                (thickness * 0.7).min(length * 0.18).max(0.0)
            }
        } else {
            0.0
        };
        let body = if horizontal {
            let bx = fx + if has_min { cap_len } else { 0.0 };
            let br = (fx + fw) - if has_max { cap_len } else { 0.0 };
            [bx, fy, (br - bx).max(1.0), fh]
        } else {
            let by = fy + if has_max { cap_len } else { 0.0 };
            let bb = (fy + fh) - if has_min { cap_len } else { 0.0 };
            [fx, by, fw, (bb - by).max(1.0)]
        };
        Self {
            has_min,
            has_max,
            cap_len,
            body,
        }
    }

    /// Vertices of the pointed min-extension cap triangle.
    pub fn min_cap_tri(&self, full: [f64; 4], horizontal: bool) -> [(f64, f64); 3] {
        let [fx, fy, _fw, fh] = full;
        let [bx, by, bw, bh] = self.body;
        if horizontal {
            [(fx, by + 0.5 * bh), (bx, by), (bx, by + bh)]
        } else {
            [(bx + 0.5 * bw, fy + fh), (bx, by + bh), (bx + bw, by + bh)]
        }
    }

    /// Vertices of the pointed max-extension cap triangle.
    pub fn max_cap_tri(&self, full: [f64; 4], horizontal: bool) -> [(f64, f64); 3] {
        let [fx, fy, fw, _fh] = full;
        let [bx, by, bw, bh] = self.body;
        if horizontal {
            [(fx + fw, by + 0.5 * bh), (bx + bw, by), (bx + bw, by + bh)]
        } else {
            [(bx + 0.5 * bw, fy), (bx, by), (bx + bw, by)]
        }
    }

    /// Seamless outer perimeter polygon (4 to 6 vertices) around the body plus active pointed caps.
    pub fn perimeter_points(&self, full: [f64; 4], horizontal: bool) -> Vec<(f64, f64)> {
        let [fx, fy, fw, fh] = full;
        let [bx, by, bw, bh] = self.body;
        let mut perim = Vec::with_capacity(6);
        if horizontal {
            perim.push((bx, by));
            perim.push((bx + bw, by));
            if self.has_max {
                perim.push((fx + fw, by + 0.5 * bh));
            }
            perim.push((bx + bw, by + bh));
            perim.push((bx, by + bh));
            if self.has_min {
                perim.push((fx, by + 0.5 * bh));
            }
        } else {
            perim.push((bx, by));
            if self.has_max {
                perim.push((bx + 0.5 * bw, fy));
            }
            perim.push((bx + bw, by));
            perim.push((bx + bw, by + bh));
            if self.has_min {
                perim.push((bx + 0.5 * bw, fy + fh));
            }
            perim.push((bx, by + bh));
        }
        perim
    }
}

/// Resolve the active tick side for a colorbar given orientation and optional `tick_loc` override.
#[inline]
pub fn colorbar_tick_side(horizontal: bool, tick_loc: Option<Side>, default_side: Side) -> Side {
    match (horizontal, tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => default_side,
    }
}

/// Outward tick overhang length for label offset calculation.
#[inline]
pub fn colorbar_outward_len(tick_len: f64, tick_dir: TickDirection) -> f64 {
    match tick_dir {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => tick_len,
    }
}

/// Coarse discriminant tag for grouping homogeneous [`LegendSwatchKind::Tuple`] entries.
#[inline]
pub fn swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

/// Returns `true` when `sub_entries` has at least two entries all sharing the same swatch kind.
#[inline]
pub fn legend_tuple_is_homogeneous(sub_entries: &[LegendEntry]) -> bool {
    if sub_entries.len() <= 1 {
        return false;
    }
    let first = swatch_kind_tag(&sub_entries[0].kind);
    sub_entries
        .iter()
        .all(|s| swatch_kind_tag(&s.kind) == first)
}

/// Lower radial bound for logarithmic polar plots.
#[inline]
pub fn polar_log_lo(r_origin: f64, r_min: f64, r_max: f64) -> f64 {
    if r_origin > 0.0 {
        r_origin
    } else if r_min > 0.0 {
        r_min
    } else {
        (r_max * 1e-3).clamp(1e-12, 1.0)
    }
}

/// Map a polar radius `r` into screen points/pixels in `[0, radius]` for linear or log radial scales.
#[inline]
pub fn polar_r_to_radius(
    r: f64,
    r_origin: f64,
    r_min: f64,
    r_max: f64,
    r_scale_log: bool,
    radius: f64,
) -> Option<f64> {
    if !r.is_finite() {
        return None;
    }
    if r_scale_log {
        if r <= 0.0 || !r_max.is_finite() || r_max <= 0.0 {
            return None;
        }
        let lo = polar_log_lo(r_origin, r_min, r_max);
        if r_max <= lo {
            return None;
        }
        let log_span = r_max.log10() - lo.log10();
        if !log_span.is_finite() || log_span.abs() < 1e-30 {
            return None;
        }
        let frac = ((r.log10() - lo.log10()) / log_span).max(0.0);
        Some(frac * radius)
    } else {
        let span = r_max - r_origin;
        if !span.is_finite() || span.abs() < 1e-30 {
            return None;
        }
        let frac = ((r - r_origin) / span).max(0.0);
        Some(frac * radius)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colorbar_value_to_frac_handles_linear_log_and_boundary() {
        assert_eq!(
            colorbar_value_to_frac(5.0, 0.0, 10.0, &ColorNorm::Linear),
            Some(0.5)
        );
        assert_eq!(
            colorbar_value_to_frac(f64::NAN, 0.0, 10.0, &ColorNorm::Linear),
            None
        );
        let log_mid = colorbar_value_to_frac(10.0, 1.0, 100.0, &ColorNorm::Log).unwrap();
        assert!((log_mid - 0.5).abs() < 1e-12);

        let bnorm = ColorNorm::Boundary(vec![0.0, 10.0, 100.0]);
        let bmid = colorbar_value_to_frac(10.0, 0.0, 100.0, &bnorm).unwrap();
        assert!((bmid - 0.5).abs() < 1e-12);

        let dnorm = ColorNorm::Discrete {
            boundaries: vec![1.0],
            inner: Box::new(ColorNorm::Linear),
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
        };
        assert_eq!(colorbar_value_to_frac(2.5, 0.0, 10.0, &dnorm), Some(0.25));

        let cmap = Colormap::by_name("RdBu_r").unwrap();
        let asc = ColorNorm::Discrete {
            boundaries: vec![0.0, 1.0, 2.0, 3.0],
            inner: Box::new(ColorNorm::Boundary(vec![0.0, 1.0, 2.0, 3.0])),
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
        };
        let desc = ColorNorm::Discrete {
            boundaries: vec![0.0, 1.0, 2.0, 3.0],
            inner: Box::new(ColorNorm::Boundary(vec![0.0, 1.0, 2.0, 3.0])),
            inner_vmin: None,
            inner_vmax: None,
            descending: true,
        };
        let asc_bins = colorbar_discrete_bins(&asc, &cmap, false, 0.0, 3.0).unwrap();
        let desc_bins = colorbar_discrete_bins(&desc, &cmap, false, 0.0, 3.0).unwrap();
        assert_eq!(asc_bins.len(), 3);
        assert_eq!(desc_bins.len(), 3);
        assert_eq!(desc_bins[0].2, asc_bins[2].2);
        assert_eq!(desc_bins[2].2, asc_bins[0].2);
    }

    #[test]
    fn colorbar_body_geom_caps_and_perimeter() {
        let full = [10.0, 20.0, 100.0, 12.0];
        let g = ColorbarBodyGeom::compute(full, true, ColorbarExtend::Both, None);
        assert!(g.has_min && g.has_max);
        assert!(g.cap_len > 0.0);
        assert!(g.body[0] > full[0]);
        assert!(g.body[2] < full[2]);
        assert_eq!(g.perimeter_points(full, true).len(), 6);
    }

    #[test]
    fn polar_radius_linear_and_log() {
        assert_eq!(
            polar_r_to_radius(5.0, 0.0, 0.0, 10.0, false, 100.0),
            Some(50.0)
        );
        let lr = polar_r_to_radius(10.0, 1.0, 1.0, 100.0, true, 100.0).unwrap();
        assert!((lr - 50.0).abs() < 1e-12);
    }
}
