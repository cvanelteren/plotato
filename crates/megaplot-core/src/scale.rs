use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ScaleKind {
    #[default]
    Linear,
    Log { base: f64 },
    Symlog { linthresh: f64, base: f64 },
    Categorical(Vec<String>),
    /// Unix timestamp in seconds (UTC).
    DateTime,
}

pub fn scale_forward(v: f64, scale: &ScaleKind) -> f64 {
    match scale {
        ScaleKind::Linear | ScaleKind::Categorical(_) | ScaleKind::DateTime => v,
        ScaleKind::Log { base } => {
            if v <= 0.0 || !v.is_finite() {
                f64::NAN
            } else {
                v.log(*base)
            }
        }
        ScaleKind::Symlog { linthresh, base } => {
            let lt = linthresh.abs().max(1e-12);
            if v.abs() <= lt {
                v / lt
            } else {
                v.signum() * (1.0 + (v.abs() / lt).log(*base))
            }
        }
    }
}

pub fn scale_inverse(t: f64, scale: &ScaleKind) -> f64 {
    match scale {
        ScaleKind::Linear | ScaleKind::Categorical(_) | ScaleKind::DateTime => t,
        ScaleKind::Log { base } => base.powf(t),
        ScaleKind::Symlog { linthresh, base } => {
            let lt = linthresh.abs().max(1e-12);
            if t.abs() <= 1.0 {
                t * lt
            } else {
                t.signum() * lt * base.powf(t.abs() - 1.0)
            }
        }
    }
}

/// Map a data value into `[0.0, 1.0]` within `[min, max]` under `scale`.
pub fn scale_normalize(v: f64, min: f64, max: f64, scale: &ScaleKind) -> f64 {
    let fmin = scale_forward(min, scale);
    let fmax = scale_forward(max, scale);
    let fv = scale_forward(v, scale);
    let span = fmax - fmin;
    if !span.is_finite() || span.abs() < 1e-30 {
        0.5
    } else {
        (fv - fmin) / span
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_and_log_round_trip() {
        let lin = ScaleKind::Linear;
        assert_eq!(scale_forward(5.0, &lin), 5.0);
        assert_eq!(scale_inverse(5.0, &lin), 5.0);
        assert!((scale_normalize(5.0, 0.0, 10.0, &lin) - 0.5).abs() < 1e-12);

        let log10 = ScaleKind::Log { base: 10.0 };
        assert!((scale_forward(100.0, &log10) - 2.0).abs() < 1e-12);
        assert!((scale_inverse(2.0, &log10) - 100.0).abs() < 1e-12);
        assert!((scale_normalize(10.0, 1.0, 100.0, &log10) - 0.5).abs() < 1e-12);
        assert!(scale_forward(0.0, &log10).is_nan());
        assert!(scale_forward(-5.0, &log10).is_nan());
        assert!(scale_forward(f64::NAN, &log10).is_nan());
    }

    #[test]
    fn symlog_round_trip_and_normalize() {
        let sym = ScaleKind::Symlog {
            linthresh: 1.0,
            base: 10.0,
        };
        for &v in &[-1000.0, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0, 1000.0] {
            let f = scale_forward(v, &sym);
            let inv = scale_inverse(f, &sym);
            assert!((inv - v).abs() < 1e-10, "v={v}, f={f}, inv={inv}");
        }
        assert!((scale_normalize(0.0, -100.0, 100.0, &sym) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn normalize_degenerate_bounds() {
        assert_eq!(scale_normalize(5.0, 5.0, 5.0, &ScaleKind::Linear), 0.5);
        assert_eq!(
            scale_normalize(1.0, f64::NAN, 10.0, &ScaleKind::Linear),
            0.5
        );
    }
}
