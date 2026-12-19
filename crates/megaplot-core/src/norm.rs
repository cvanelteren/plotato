use serde::{Deserialize, Serialize};

/// Normalization mapping data values into `[0.0, 1.0]` for colormap sampling.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ColorNorm {
    #[default]
    Linear,
    Log,
    TwoSlope {
        vcenter: f64,
    },
    Boundary(Vec<f64>),
}

impl ColorNorm {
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
            Self::Boundary(boundaries) => {
                if v.is_nan() {
                    return 0.0;
                }
                if boundaries.len() < 2 {
                    return Self::Linear.normalize(v, vmin, vmax);
                }
                let all_finite = boundaries.iter().all(|b| b.is_finite());
                let owned_clean: Vec<f64>;
                let edges: &[f64] = if all_finite {
                    boundaries.as_slice()
                } else {
                    owned_clean = boundaries
                        .iter()
                        .copied()
                        .filter(|b| b.is_finite())
                        .collect();
                    if owned_clean.len() < 2 {
                        return Self::Linear.normalize(v, vmin, vmax);
                    }
                    owned_clean.as_slice()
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
        }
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
    fn color_norm_serde_round_trip() {
        for norm in [
            ColorNorm::Linear,
            ColorNorm::Log,
            ColorNorm::TwoSlope { vcenter: 1.5 },
            ColorNorm::Boundary(vec![0.0, 1.0, 2.0]),
        ] {
            let json = serde_json::to_string(&norm).unwrap();
            let back: ColorNorm = serde_json::from_str(&json).unwrap();
            assert_eq!(norm, back);
        }
    }
}
