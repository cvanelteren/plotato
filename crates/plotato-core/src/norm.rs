use serde::{Deserialize, Serialize};
use std::borrow::Cow;

fn default_true() -> bool {
    true
}

fn default_one() -> f64 {
    1.0
}

fn default_ten() -> f64 {
    10.0
}

/// Normalization mapping data values into `[0.0, 1.0]` for colormap sampling.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ColorNorm {
    #[default]
    Linear,
    Log,
    TwoSlope {
        vcenter: f64,
    },
    /// Split bathymetric/hypsometric normalization anchored at `sea_level` (default `0.0 m`).
    ///
    /// Values strictly below `sea_level` map into `[0.0, 127/255]` (ocean half of a 256-entry
    /// split LUT) and values at or above `sea_level` map into `[128/255, 1.0]` (land half),
    /// preserving a crisp shoreline discontinuity with zero cross-boundary color bleeding.
    SeaLevel {
        #[serde(default)]
        sea_level: f64,
    },
    Boundary(Vec<f64>),
    /// Piecewise-linear interpolation across uneven sorted levels into `[0.0, 1.0]`.
    Segmented(Vec<f64>),
    /// Diverging norm centered at `vcenter`; when `fair == true`, stretches bounds
    /// symmetrically to `[vcenter - max_off, vcenter + max_off]` for equal color slope.
    Diverging {
        vcenter: f64,
        #[serde(default = "default_true")]
        fair: bool,
    },
    /// Power-law normalization `((v - vmin) / span).clamp(0, 1).powf(gamma)`.
    Power {
        gamma: f64,
    },
    /// Symmetric log normalization with linear region `[-linthresh, linthresh]`.
    SymLog {
        linthresh: f64,
        #[serde(default = "default_one")]
        linscale: f64,
        #[serde(default = "default_ten")]
        base: f64,
    },
    /// Meta-wrapping discrete norm that bins values into `boundaries` and maps bin
    /// centers through `inner.normalize(...)` using optional explicit `inner_vmin`/`inner_vmax`
    /// bounds (falling back to the outer boundary span when omitted). When `descending` is
    /// `true`, the normalized coordinate is mirrored via `1.0 - t`.
    Discrete {
        boundaries: Vec<f64>,
        inner: Box<ColorNorm>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inner_vmin: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inner_vmax: Option<f64>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        descending: bool,
    },
}

/// Translation- and scale-invariant tolerance for testing whether two adjacent sorted
/// boundary or contour edges `(a, b)` across total interval `span = |last - first|` are
/// genuinely indistinguishable floating-point duplicates.
///
/// Combines `1e-12 * span` with `16 * f64::EPSILON * max(|a|, |b|)` so both tiny fields
/// (`base = 0, span = 2e-11, step = 1e-12`) and largely offset intervals (`base = 1e11,
/// span = 1.0, step = 0.05`) retain every distinct band while collapsing IEEE-754
/// duplicate edges.
#[inline]
pub fn sorted_edge_pair_tol(a: f64, b: f64, span: f64) -> f64 {
    let span_tol = if span.is_finite() && span > 0.0 {
        1e-12 * span
    } else {
        0.0
    };
    let mag = a.abs().max(b.abs());
    let ulp_tol = if mag.is_finite() {
        16.0 * f64::EPSILON * mag
    } else {
        0.0
    };
    span_tol.max(ulp_tol)
}

/// Deduplicate an ascending finite slice of boundary or contour edges in place using
/// [`sorted_edge_pair_tol`].
pub fn dedup_sorted_edges_in_place(edges: &mut Vec<f64>) {
    if edges.len() < 2 {
        return;
    }
    let span = (edges[edges.len() - 1] - edges[0]).abs();
    edges.dedup_by(|a, b| (*a - *b).abs() <= sorted_edge_pair_tol(*a, *b, span));
}

/// Filter non-finite values, sort ascending, and deduplicate boundary edges with one
/// shared translation-invariant tolerance across geometry, normalization, and guides.
pub fn clean_sorted_edges(boundaries: &[f64]) -> Option<Cow<'_, [f64]>> {
    if boundaries.len() >= 2 && boundaries.iter().all(|b| b.is_finite()) {
        let span = (boundaries[boundaries.len() - 1] - boundaries[0]).abs();
        if boundaries
            .windows(2)
            .all(|w| w[1] - w[0] > sorted_edge_pair_tol(w[0], w[1], span))
        {
            return Some(Cow::Borrowed(boundaries));
        }
    }
    let mut edges: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|b| b.is_finite())
        .collect();
    if edges.len() < 2 {
        return None;
    }
    if !edges.windows(2).all(|w| w[0] <= w[1]) {
        edges.sort_by(|a, b| a.total_cmp(b));
    }
    dedup_sorted_edges_in_place(&mut edges);
    if edges.len() < 2 {
        return None;
    }
    Some(Cow::Owned(edges))
}

fn symlog_fwd(x: f64, lt: f64, ls: f64, base: f64) -> f64 {
    if x.abs() <= lt {
        (x / lt) * ls
    } else {
        x.signum() * (ls + (x.abs() / lt).log(base))
    }
}

impl ColorNorm {
    /// Split bathymetric/hypsometric normalization anchored at mean sea level (`0.0 m`).
    pub const fn sea_level() -> Self {
        Self::SeaLevel { sea_level: 0.0 }
    }

    /// Evaluate the normalized `[0.0, 1.0]` coordinate for a discrete bin `center`
    /// through `inner`, honoring explicit `explicit_bounds` when set and otherwise
    /// falling back to the outer `boundary_span` (or `fallback_span` if degenerate).
    pub fn discrete_bin_t(
        inner: &Self,
        center: f64,
        boundary_span: (f64, f64),
        fallback_span: (f64, f64),
        explicit_bounds: (Option<f64>, Option<f64>),
    ) -> f64 {
        let (lo_b, hi_b) = boundary_span;
        let (lo_v, hi_v) = fallback_span;
        let degenerate_bounds = (hi_b - lo_b).abs() < 1e-30;
        let default_lo = if degenerate_bounds { lo_v } else { lo_b };
        let default_hi = if degenerate_bounds { hi_v } else { hi_b };
        let lo = explicit_bounds
            .0
            .filter(|x| x.is_finite())
            .unwrap_or(default_lo);
        let hi = explicit_bounds
            .1
            .filter(|x| x.is_finite())
            .unwrap_or(default_hi);
        inner.normalize(center, lo, hi)
    }

    /// Normalize a scalar value `v` given bounds `[vmin, vmax]` into `[0.0, 1.0]`.
    ///
    /// Handles `NaN`, `±Infinity`, and degenerate bounds gracefully without panicking.
    pub fn normalize(&self, v: f64, vmin: f64, vmax: f64) -> f64 {
        match self {
            Self::Linear => {
                if v.is_nan() {
                    return 0.0;
                }
                if !vmin.is_finite() || !vmax.is_finite() {
                    return 0.5;
                }
                let span = vmax - vmin;
                if span.abs() < 1e-30 {
                    return 0.5;
                }
                if v == f64::INFINITY {
                    return if span > 0.0 { 1.0 } else { 0.0 };
                }
                if v == f64::NEG_INFINITY {
                    return if span > 0.0 { 0.0 } else { 1.0 };
                }
                ((v - vmin) / span).clamp(0.0, 1.0)
            }
            Self::Log => {
                if v.is_nan() || v <= 0.0 {
                    return 0.0;
                }
                if !vmin.is_finite() || !vmax.is_finite() || vmin <= 0.0 || vmax <= 0.0 {
                    return 0.5;
                }
                let lmin = vmin.ln();
                let lmax = vmax.ln();
                let span = lmax - lmin;
                if span.abs() < 1e-30 {
                    return 0.5;
                }
                if v == f64::INFINITY {
                    return if span > 0.0 { 1.0 } else { 0.0 };
                }
                ((v.ln() - lmin) / span).clamp(0.0, 1.0)
            }
            Self::TwoSlope { vcenter } => {
                if v.is_nan() {
                    return 0.0;
                }
                if !vmin.is_finite() || !vmax.is_finite() || !vcenter.is_finite() {
                    return 0.5;
                }
                if (vmax - vmin).abs() < 1e-30 {
                    return 0.5;
                }
                if v == f64::NEG_INFINITY {
                    return 0.0;
                }
                if v == f64::INFINITY {
                    return 1.0;
                }
                if v <= *vcenter {
                    let span = *vcenter - vmin;
                    if span <= 1e-30 {
                        if v < *vcenter { 0.0 } else { 0.5 }
                    } else {
                        (0.5 * (v - vmin) / span).clamp(0.0, 0.5)
                    }
                } else {
                    let span = vmax - *vcenter;
                    if span <= 1e-30 {
                        1.0
                    } else {
                        (0.5 + 0.5 * (v - *vcenter) / span).clamp(0.5, 1.0)
                    }
                }
            }
            Self::SeaLevel { sea_level } => {
                const OCEAN_TOP: f64 = 127.0 / 255.0;
                const LAND_BASE: f64 = 128.0 / 255.0;
                if v.is_nan() {
                    return 0.0;
                }
                if !vmin.is_finite() || !vmax.is_finite() || !sea_level.is_finite() {
                    return LAND_BASE;
                }
                if v == f64::NEG_INFINITY {
                    return 0.0;
                }
                if v == f64::INFINITY {
                    return 1.0;
                }
                if v < *sea_level {
                    let span = *sea_level - vmin;
                    if span <= 1e-30 {
                        0.0
                    } else {
                        (OCEAN_TOP * (v - vmin) / span).clamp(0.0, OCEAN_TOP)
                    }
                } else {
                    let span = vmax - *sea_level;
                    if span <= 1e-30 {
                        LAND_BASE
                    } else {
                        (LAND_BASE + (1.0 - LAND_BASE) * (v - *sea_level) / span)
                            .clamp(LAND_BASE, 1.0)
                    }
                }
            }
            Self::Boundary(boundaries) => {
                if v.is_nan() {
                    return 0.0;
                }
                let Some(edges) = clean_sorted_edges(boundaries) else {
                    return Self::Linear.normalize(v, vmin, vmax);
                };
                let n_bins = edges.len() - 1;
                let idx = if v == f64::NEG_INFINITY {
                    0
                } else if v == f64::INFINITY {
                    n_bins - 1
                } else {
                    edges
                        .partition_point(|&b| b <= v)
                        .saturating_sub(1)
                        .min(n_bins - 1)
                };
                (idx as f64 + 0.5) / n_bins as f64
            }
            Self::Segmented(levels) => {
                if v.is_nan() {
                    return 0.0;
                }
                let Some(edges) = clean_sorted_edges(levels) else {
                    return Self::Linear.normalize(v, vmin, vmax);
                };
                let n_seg = edges.len() - 1;
                if v == f64::NEG_INFINITY || v <= edges[0] {
                    return 0.0;
                }
                if v == f64::INFINITY || v >= edges[n_seg] {
                    return 1.0;
                }
                let idx = edges
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_seg - 1);
                let lo = edges[idx];
                let hi = edges[idx + 1];
                let span = hi - lo;
                let local_t = if span.abs() < 1e-30 {
                    0.0
                } else {
                    ((v - lo) / span).clamp(0.0, 1.0)
                };
                ((idx as f64 + local_t) / n_seg as f64).clamp(0.0, 1.0)
            }
            Self::Diverging { vcenter, fair } => {
                if !*fair {
                    return Self::TwoSlope { vcenter: *vcenter }.normalize(v, vmin, vmax);
                }
                if v.is_nan() {
                    return 0.0;
                }
                if !vmin.is_finite() || !vmax.is_finite() || !vcenter.is_finite() {
                    return 0.5;
                }
                let max_off = (vcenter - vmin).abs().max((vmax - vcenter).abs());
                if max_off < 1e-30 {
                    return 0.5;
                }
                Self::Linear.normalize(v, *vcenter - max_off, *vcenter + max_off)
            }
            Self::Power { gamma } => {
                if v.is_nan() {
                    return 0.0;
                }
                if !vmin.is_finite() || !vmax.is_finite() {
                    return 0.5;
                }
                if (vmax - vmin).abs() < 1e-30 {
                    return 0.5;
                }
                let g = if gamma.is_finite() && *gamma > 0.0 {
                    *gamma
                } else {
                    1.0
                };
                Self::Linear
                    .normalize(v, vmin, vmax)
                    .powf(g)
                    .clamp(0.0, 1.0)
            }
            Self::SymLog {
                linthresh,
                linscale,
                base,
            } => {
                if v.is_nan() {
                    return 0.0;
                }
                if !vmin.is_finite() || !vmax.is_finite() {
                    return 0.5;
                }
                let raw_span = vmax - vmin;
                if raw_span.abs() < 1e-30 {
                    return 0.5;
                }
                if v == f64::INFINITY {
                    return if raw_span > 0.0 { 1.0 } else { 0.0 };
                }
                if v == f64::NEG_INFINITY {
                    return if raw_span > 0.0 { 0.0 } else { 1.0 };
                }
                let lt = linthresh.abs().max(1e-12);
                let ls = if linscale.is_finite() && *linscale > 0.0 {
                    *linscale
                } else {
                    1.0
                };
                let b = if base.is_finite() && *base > 1.0 + 1e-9 {
                    *base
                } else {
                    10.0
                };
                let fmin = symlog_fwd(vmin, lt, ls, b);
                let fmax = symlog_fwd(vmax, lt, ls, b);
                let fv = symlog_fwd(v, lt, ls, b);
                let fspan = fmax - fmin;
                if !fspan.is_finite() || fspan.abs() < 1e-30 {
                    0.5
                } else {
                    ((fv - fmin) / fspan).clamp(0.0, 1.0)
                }
            }
            Self::Discrete {
                boundaries,
                inner,
                inner_vmin,
                inner_vmax,
                descending,
            } => {
                if v.is_nan() {
                    return 0.0;
                }
                let Some(edges) = clean_sorted_edges(boundaries) else {
                    let lo = inner_vmin.filter(|x| x.is_finite()).unwrap_or(vmin);
                    let hi = inner_vmax.filter(|x| x.is_finite()).unwrap_or(vmax);
                    let t = inner.normalize(v, lo, hi);
                    return if *descending { 1.0 - t } else { t };
                };
                let n_bins = edges.len() - 1;
                let idx = if v == f64::NEG_INFINITY {
                    0
                } else if v == f64::INFINITY {
                    n_bins - 1
                } else {
                    edges
                        .partition_point(|&b| b <= v)
                        .saturating_sub(1)
                        .min(n_bins - 1)
                };
                let center = 0.5 * (edges[idx] + edges[idx + 1]);
                let t = Self::discrete_bin_t(
                    inner,
                    center,
                    (edges[0], edges[n_bins]),
                    (vmin, vmax),
                    (*inner_vmin, *inner_vmax),
                );
                if *descending { 1.0 - t } else { t }
            }
        }
    }

    /// Returns `true` when this norm reverses colormap polarity (descending discrete boundaries).
    pub fn is_descending(&self) -> bool {
        matches!(
            self,
            Self::Discrete {
                descending: true,
                ..
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_norm_and_edge_cases() {
        let norm = ColorNorm::Linear;
        assert_eq!(ColorNorm::default(), ColorNorm::Linear);
        assert!((norm.normalize(0.0, 0.0, 10.0) - 0.0).abs() < 1e-12);
        assert!((norm.normalize(5.0, 0.0, 10.0) - 0.5).abs() < 1e-12);
        assert!((norm.normalize(10.0, 0.0, 10.0) - 1.0).abs() < 1e-12);
        assert_eq!(norm.normalize(-5.0, 0.0, 10.0), 0.0);
        assert_eq!(norm.normalize(20.0, 0.0, 10.0), 1.0);
        assert_eq!(norm.normalize(f64::NAN, 0.0, 10.0), 0.0);
        assert_eq!(norm.normalize(f64::INFINITY, 0.0, 10.0), 1.0);
        assert_eq!(norm.normalize(f64::NEG_INFINITY, 0.0, 10.0), 0.0);
        assert_eq!(norm.normalize(5.0, 5.0, 5.0), 0.5);
        assert_eq!(norm.normalize(5.0, f64::NAN, 10.0), 0.5);
    }

    #[test]
    fn log_norm_and_edge_cases() {
        let norm = ColorNorm::Log;
        assert!((norm.normalize(1.0, 1.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((norm.normalize(10.0, 1.0, 100.0) - 0.5).abs() < 1e-12);
        assert!((norm.normalize(100.0, 1.0, 100.0) - 1.0).abs() < 1e-12);
        assert_eq!(norm.normalize(0.0, 1.0, 100.0), 0.0);
        assert_eq!(norm.normalize(-10.0, 1.0, 100.0), 0.0);
        assert_eq!(norm.normalize(f64::NAN, 1.0, 100.0), 0.0);
        assert_eq!(norm.normalize(f64::INFINITY, 1.0, 100.0), 1.0);
        assert_eq!(norm.normalize(10.0, 0.0, 100.0), 0.5);
        assert_eq!(norm.normalize(10.0, 10.0, 10.0), 0.5);
    }

    #[test]
    fn two_slope_norm() {
        let norm = ColorNorm::TwoSlope { vcenter: 0.0 };
        assert!((norm.normalize(-2.0, -2.0, 10.0) - 0.0).abs() < 1e-12);
        assert!((norm.normalize(-1.0, -2.0, 10.0) - 0.25).abs() < 1e-12);
        assert!((norm.normalize(0.0, -2.0, 10.0) - 0.5).abs() < 1e-12);
        assert!((norm.normalize(5.0, -2.0, 10.0) - 0.75).abs() < 1e-12);
        assert!((norm.normalize(10.0, -2.0, 10.0) - 1.0).abs() < 1e-12);
        assert_eq!(norm.normalize(-100.0, -2.0, 10.0), 0.0);
        assert_eq!(norm.normalize(100.0, -2.0, 10.0), 1.0);
        assert_eq!(norm.normalize(f64::NAN, -2.0, 10.0), 0.0);
        assert_eq!(norm.normalize(0.0, 0.0, 0.0), 0.5);
    }

    #[test]
    fn sea_level_norm_preserves_crisp_zero_break() {
        let norm = ColorNorm::sea_level();
        // Asymmetric Earth-like elevation: -6000 m trench to +4000 m peak
        assert!((norm.normalize(-6000.0, -6000.0, 4000.0) - 0.0).abs() < 1e-12);
        let t_shallow = norm.normalize(-0.001, -6000.0, 4000.0);
        let t_shore = norm.normalize(0.0, -6000.0, 4000.0);
        let t_coast = norm.normalize(0.001, -6000.0, 4000.0);
        assert!(t_shallow <= 127.0 / 255.0 + 1e-12);
        assert!((t_shore - 128.0 / 255.0).abs() < 1e-12);
        assert!(t_coast >= 128.0 / 255.0);
        assert!((norm.normalize(4000.0, -6000.0, 4000.0) - 1.0).abs() < 1e-12);

        // Serde default sea_level == 0.0
        let default_sl: ColorNorm = serde_json::from_str(r#"{"SeaLevel":{}}"#).unwrap();
        assert_eq!(default_sl, ColorNorm::SeaLevel { sea_level: 0.0 });
    }

    #[test]
    fn boundary_norm() {
        let norm = ColorNorm::Boundary(vec![0.0, 10.0, 20.0, 30.0]);
        assert!((norm.normalize(-5.0, 0.0, 30.0) - (0.5 / 3.0)).abs() < 1e-12);
        assert!((norm.normalize(0.0, 0.0, 30.0) - (0.5 / 3.0)).abs() < 1e-12);
        assert!((norm.normalize(5.0, 0.0, 30.0) - (0.5 / 3.0)).abs() < 1e-12);
        assert!((norm.normalize(10.0, 0.0, 30.0) - (1.5 / 3.0)).abs() < 1e-12);
        assert!((norm.normalize(25.0, 0.0, 30.0) - (2.5 / 3.0)).abs() < 1e-12);
        assert!((norm.normalize(30.0, 0.0, 30.0) - (2.5 / 3.0)).abs() < 1e-12);
        assert!((norm.normalize(100.0, 0.0, 30.0) - (2.5 / 3.0)).abs() < 1e-12);
        assert_eq!(norm.normalize(f64::NAN, 0.0, 30.0), 0.0);

        // Degenerate empty boundary falls back to linear
        let empty = ColorNorm::Boundary(vec![]);
        assert!((empty.normalize(5.0, 0.0, 10.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn segmented_norm_piecewise_linear() {
        let norm = ColorNorm::Segmented(vec![0.0, 10.0, 100.0]);
        assert!((norm.normalize(-5.0, 0.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((norm.normalize(0.0, 0.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((norm.normalize(5.0, 0.0, 100.0) - 0.25).abs() < 1e-12);
        assert!((norm.normalize(10.0, 0.0, 100.0) - 0.5).abs() < 1e-12);
        assert!((norm.normalize(55.0, 0.0, 100.0) - 0.75).abs() < 1e-12);
        assert!((norm.normalize(100.0, 0.0, 100.0) - 1.0).abs() < 1e-12);
        assert!((norm.normalize(200.0, 0.0, 100.0) - 1.0).abs() < 1e-12);
        assert_eq!(norm.normalize(f64::NAN, 0.0, 100.0), 0.0);
    }

    #[test]
    fn diverging_norm_fair_and_unfair() {
        let fair = ColorNorm::Diverging {
            vcenter: 0.0,
            fair: true,
        };
        // vmin=-2, vmax=10 -> max_off=10 -> symmetric [-10, 10]
        assert!((fair.normalize(0.0, -2.0, 10.0) - 0.5).abs() < 1e-12);
        assert!((fair.normalize(10.0, -2.0, 10.0) - 1.0).abs() < 1e-12);
        assert!((fair.normalize(-2.0, -2.0, 10.0) - 0.4).abs() < 1e-12);
        assert!((fair.normalize(2.0, -2.0, 10.0) - 0.6).abs() < 1e-12);

        let unfair = ColorNorm::Diverging {
            vcenter: 0.0,
            fair: false,
        };
        assert!((unfair.normalize(-2.0, -2.0, 10.0) - 0.0).abs() < 1e-12);
        assert!((unfair.normalize(-1.0, -2.0, 10.0) - 0.25).abs() < 1e-12);
        assert!((unfair.normalize(0.0, -2.0, 10.0) - 0.5).abs() < 1e-12);
        assert!((unfair.normalize(5.0, -2.0, 10.0) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn power_symlog_and_discrete_norms() {
        let pow = ColorNorm::Power { gamma: 0.5 };
        assert!((pow.normalize(0.0, 0.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((pow.normalize(25.0, 0.0, 100.0) - 0.5).abs() < 1e-12);
        assert!((pow.normalize(100.0, 0.0, 100.0) - 1.0).abs() < 1e-12);

        let symlog = ColorNorm::SymLog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        assert!((symlog.normalize(0.0, -100.0, 100.0) - 0.5).abs() < 1e-12);
        assert!((symlog.normalize(-100.0, -100.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((symlog.normalize(100.0, -100.0, 100.0) - 1.0).abs() < 1e-12);
        let t_pos = symlog.normalize(10.0, -100.0, 100.0);
        let t_neg = symlog.normalize(-10.0, -100.0, 100.0);
        assert!((t_pos + t_neg - 1.0).abs() < 1e-12);

        let disc = ColorNorm::Discrete {
            boundaries: vec![0.0, 10.0, 20.0, 30.0],
            inner: Box::new(ColorNorm::Linear),
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
        };
        // Bin centers are 5, 15, 25 -> normalized on [0, 30] are 1/6, 0.5, 5/6
        assert!((disc.normalize(2.0, 0.0, 30.0) - (5.0 / 30.0)).abs() < 1e-12);
        assert!((disc.normalize(12.0, 0.0, 30.0) - 0.5).abs() < 1e-12);
        assert!((disc.normalize(29.0, 0.0, 30.0) - (25.0 / 30.0)).abs() < 1e-12);

        // Descending mirrors bin coordinates via 1 - t
        let disc_desc = ColorNorm::Discrete {
            boundaries: vec![0.0, 10.0, 20.0, 30.0],
            inner: Box::new(ColorNorm::Boundary(vec![0.0, 10.0, 20.0, 30.0])),
            inner_vmin: None,
            inner_vmax: None,
            descending: true,
        };
        assert!((disc_desc.normalize(2.0, 0.0, 30.0) - (5.0 / 6.0)).abs() < 1e-12);
        assert!((disc_desc.normalize(29.0, 0.0, 30.0) - (1.0 / 6.0)).abs() < 1e-12);

        // Explicit inner_vmin/inner_vmax override outer boundary span when mapping bin centers
        let disc_explicit = ColorNorm::Discrete {
            boundaries: vec![-0.5, 0.0, 0.5, 1.0],
            inner: Box::new(ColorNorm::Diverging {
                vcenter: 0.0,
                fair: true,
            }),
            inner_vmin: Some(-10.0),
            inner_vmax: Some(10.0),
            descending: false,
        };
        // Bin [0.5, 1.0] has center 0.75 -> Diverging(0, -10, 10) gives 0.5 + 0.75/20 = 0.5375
        assert!((disc_explicit.normalize(0.8, -0.5, 1.0) - 0.5375).abs() < 1e-12);

        // Scale-aware edge cleaning preserves 21 levels spanning [-1e-11, 1e-11]
        let tiny_edges: Vec<f64> = (0..=20).map(|i| -1e-11 + (i as f64) * 1e-12).collect();
        let cleaned = clean_sorted_edges(&tiny_edges).expect("tiny edges must survive");
        assert_eq!(cleaned.len(), 21);

        // Translation-invariant edge cleaning preserves 21 levels at base = 1e11, span = 1.0
        let base = 1e11_f64;
        let offset_edges: Vec<f64> = (0..=20).map(|i| base - 0.5 + (i as f64) * 0.05).collect();
        let cleaned_offset = clean_sorted_edges(&offset_edges).expect("offset edges must survive");
        assert_eq!(cleaned_offset.len(), 21);
    }

    #[test]
    fn color_norm_serde_round_trip() {
        for norm in [
            ColorNorm::Linear,
            ColorNorm::Log,
            ColorNorm::TwoSlope { vcenter: 1.5 },
            ColorNorm::SeaLevel { sea_level: 0.0 },
            ColorNorm::Boundary(vec![0.0, 1.0, 2.0]),
            ColorNorm::Segmented(vec![0.0, 5.0, 50.0]),
            ColorNorm::Diverging {
                vcenter: 0.0,
                fair: true,
            },
            ColorNorm::Power { gamma: 0.5 },
            ColorNorm::SymLog {
                linthresh: 1.0,
                linscale: 2.0,
                base: 10.0,
            },
            ColorNorm::Discrete {
                boundaries: vec![-2.0, 0.0, 10.0],
                inner: Box::new(ColorNorm::Diverging {
                    vcenter: 0.0,
                    fair: true,
                }),
                inner_vmin: Some(-10.0),
                inner_vmax: Some(10.0),
                descending: true,
            },
        ] {
            let json = serde_json::to_string(&norm).unwrap();
            let back: ColorNorm = serde_json::from_str(&json).unwrap();
            assert_eq!(norm, back);
        }

        // Backward-compat defaults on Diverging.fair and SymLog.linscale/base
        let div_default: ColorNorm =
            serde_json::from_str(r#"{"Diverging":{"vcenter":0.0}}"#).unwrap();
        assert_eq!(
            div_default,
            ColorNorm::Diverging {
                vcenter: 0.0,
                fair: true
            }
        );
        let sym_default: ColorNorm =
            serde_json::from_str(r#"{"SymLog":{"linthresh":1.0}}"#).unwrap();
        assert_eq!(
            sym_default,
            ColorNorm::SymLog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0
            }
        );
    }

    #[test]
    fn clean_sorted_edges_borrows_sorted_and_handles_unsorted_nan() {
        let sorted = [0.0, 10.0, 20.0, 30.0];
        let borrowed = clean_sorted_edges(&sorted).unwrap();
        assert!(matches!(borrowed, Cow::Borrowed(_)));

        let messy = [30.0, f64::NAN, 0.0, 20.0, f64::INFINITY, 10.0];
        let owned = clean_sorted_edges(&messy).unwrap();
        assert!(matches!(owned, Cow::Owned(_)));
        assert_eq!(&*owned, &sorted);

        let b_sorted = ColorNorm::Boundary(sorted.to_vec());
        let b_messy = ColorNorm::Boundary(messy.to_vec());
        for &v in &[-5.0, 0.0, 5.0, 15.0, 25.0, 40.0] {
            assert!(
                (b_sorted.normalize(v, 0.0, 30.0) - b_messy.normalize(v, 0.0, 30.0)).abs() < 1e-12
            );
        }
    }
}
