use serde::{Deserialize, Serialize};
use std::f64::consts::{E, FRAC_PI_2, FRAC_PI_4};

const LOGIT_EPS: f64 = 1e-7;

fn default_one() -> f64 {
    1.0
}

fn default_85() -> f64 {
    85.0
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ScaleKind {
    #[default]
    Linear,
    Log {
        base: f64,
    },
    Symlog {
        linthresh: f64,
        #[serde(default = "default_one")]
        linscale: f64,
        base: f64,
    },
    Categorical(Vec<String>),
    /// Unix timestamp in seconds (UTC).
    DateTime,
    /// Logit scale for open interval `(0, 1)`: `ln(x / (1 - x))`.
    Logit,
    /// Signed power scale: `sign(x) * |x|^gamma` (`gamma > 0`; when `inverse == true`, applies `1 / gamma`).
    Power {
        gamma: f64,
        #[serde(default)]
        inverse: bool,
    },
    /// Monotone inverse scale for `x > 0`: `-1 / x`.
    Inverse,
    /// Sine latitude scale for `lat in [-90, 90]`: `sin(lat_rad)`.
    SineLat,
    /// Mercator latitude scale for `lat in (-thresh, thresh)`: `ln(tan(pi/4 + lat_rad/2))`.
    MercatorLat {
        #[serde(default = "default_85")]
        thresh: f64,
    },
    /// UltraPlot exponential scale: `a^(b * x^c)` (or inverse log when `inverse == true`).
    Exp {
        a: f64,
        b: f64,
        c: f64,
        #[serde(default)]
        inverse: bool,
    },
    /// UltraPlot piecewise linear/stretched cutoff scale (supports `f64::INFINITY` jumps).
    Cutoff {
        thresholds: Vec<f64>,
        scales: Vec<f64>,
    },
    /// Matplotlib/UltraPlot `asinh(x / linear_width)` scale.
    Asinh {
        #[serde(default = "default_one")]
        linear_width: f64,
    },
}

fn exp_params(a: f64, b: f64, c: f64) -> (f64, f64, f64) {
    let ea = if a.is_finite() && a > 0.0 && (a - 1.0).abs() > 1e-12 {
        a
    } else {
        E
    };
    let eb = if b.is_finite() && b.abs() > 1e-12 {
        b
    } else {
        1.0
    };
    let ec = if c.is_finite() && c.abs() > 1e-12 {
        c
    } else {
        1.0
    };
    (ea, eb, ec)
}

fn exp_fwd_direct(v: f64, a: f64, b: f64, c: f64) -> f64 {
    if !v.is_finite() {
        return f64::NAN;
    }
    let xc = if v == 0.0 {
        0.0
    } else {
        v.signum() * v.abs().powf(c)
    };
    a.powf(b * xc)
}

fn exp_inv_direct(t: f64, a: f64, b: f64, c: f64) -> f64 {
    if !t.is_finite() || t <= 0.0 {
        return f64::NAN;
    }
    let u = t.log(a) / b;
    if u == 0.0 {
        0.0
    } else {
        u.signum() * u.abs().powf(1.0 / c)
    }
}

#[inline]
fn cutoff_finite_pos(s: f64) -> f64 {
    if s.is_finite() && s > 0.0 { s } else { 1.0 }
}

#[inline]
fn cutoff_seg_slope(s: f64) -> f64 {
    if s.is_infinite() {
        0.0
    } else if s.is_finite() && s > 0.0 {
        s
    } else {
        1.0
    }
}

#[inline]
fn cutoff_slopes_for(scales: &[f64], m: usize) -> (f64, f64) {
    if scales.len() == m + 1 {
        (cutoff_finite_pos(scales[0]), cutoff_finite_pos(scales[m]))
    } else {
        (
            1.0,
            cutoff_finite_pos(scales.get(m.saturating_sub(1)).copied().unwrap_or(1.0)),
        )
    }
}

#[inline]
fn cutoff_seg_slope_at(scales: &[f64], m: usize, i: usize) -> f64 {
    let raw = if scales.len() == m + 1 {
        scales[i + 1]
    } else {
        scales.get(i).copied().unwrap_or(1.0)
    };
    cutoff_seg_slope(raw)
}

#[inline]
fn cutoff_is_sorted_finite(thresholds: &[f64]) -> bool {
    !thresholds.is_empty()
        && thresholds.iter().all(|v| v.is_finite())
        && thresholds.windows(2).all(|w| w[0] <= w[1])
}

fn cutoff_forward_sorted(v: f64, ts: &[f64], scales: &[f64]) -> f64 {
    let m = ts.len();
    let (pre, post) = cutoff_slopes_for(scales, m);
    if v <= ts[0] {
        return ts[0] + (v - ts[0]) * pre;
    }
    let mut y = ts[0];
    for i in 0..m - 1 {
        let s = cutoff_seg_slope_at(scales, m, i);
        if v <= ts[i + 1] {
            return y + (v - ts[i]) * s;
        }
        y += (ts[i + 1] - ts[i]) * s;
    }
    y + (v - ts[m - 1]) * post
}

fn cutoff_inverse_sorted(t: f64, ts: &[f64], scales: &[f64]) -> f64 {
    let m = ts.len();
    let (pre, post) = cutoff_slopes_for(scales, m);
    let y0 = ts[0];
    if t <= y0 {
        return ts[0] + (t - y0) / pre;
    }
    let mut y = y0;
    for i in 0..m - 1 {
        let s = cutoff_seg_slope_at(scales, m, i);
        let y_next = y + (ts[i + 1] - ts[i]) * s;
        if y_next > y && t >= y && t <= y_next {
            return ts[i] + (t - y) / s;
        }
        y = y_next;
    }
    if t >= y {
        ts[m - 1] + (t - y) / post
    } else {
        ts[m - 1]
    }
}

fn cutoff_clean_thresholds(thresholds: &[f64]) -> Option<Vec<f64>> {
    let mut ts: Vec<f64> = thresholds
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if ts.is_empty() {
        return None;
    }
    if !ts.windows(2).all(|w| w[0] <= w[1]) {
        ts.sort_by(|a, b| a.total_cmp(b));
    }
    Some(ts)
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
        ScaleKind::Symlog {
            linthresh,
            linscale,
            base,
        } => {
            if !v.is_finite() {
                return f64::NAN;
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
            if v.abs() <= lt {
                (v / lt) * ls
            } else {
                v.signum() * (ls + (v.abs() / lt).log(b))
            }
        }
        ScaleKind::Logit => {
            if !v.is_finite() {
                f64::NAN
            } else {
                let p = v.clamp(LOGIT_EPS, 1.0 - LOGIT_EPS);
                (p / (1.0 - p)).ln()
            }
        }
        ScaleKind::Power { gamma, inverse } => {
            if !v.is_finite() {
                f64::NAN
            } else if v == 0.0 {
                0.0
            } else {
                let g = if gamma.is_finite() && *gamma > 0.0 {
                    *gamma
                } else {
                    1.0
                };
                let eff = if *inverse { 1.0 / g } else { g };
                v.signum() * v.abs().powf(eff)
            }
        }
        ScaleKind::Inverse => {
            if v <= 0.0 || !v.is_finite() {
                f64::NAN
            } else {
                -1.0 / v
            }
        }
        ScaleKind::SineLat => {
            if !v.is_finite() {
                f64::NAN
            } else {
                v.clamp(-90.0, 90.0).to_radians().sin()
            }
        }
        ScaleKind::MercatorLat { thresh } => {
            if !v.is_finite() {
                f64::NAN
            } else {
                let bound = if thresh.is_finite() {
                    thresh.abs().clamp(1.0, 89.999)
                } else {
                    85.0
                };
                let lat_rad = v.clamp(-bound, bound).to_radians();
                (FRAC_PI_4 + 0.5 * lat_rad).tan().ln()
            }
        }
        ScaleKind::Exp { a, b, c, inverse } => {
            let (ea, eb, ec) = exp_params(*a, *b, *c);
            if *inverse {
                exp_inv_direct(v, ea, eb, ec)
            } else {
                exp_fwd_direct(v, ea, eb, ec)
            }
        }
        ScaleKind::Cutoff { thresholds, scales } => {
            if !v.is_finite() {
                return f64::NAN;
            }
            if cutoff_is_sorted_finite(thresholds) {
                return cutoff_forward_sorted(v, thresholds, scales);
            }
            let Some(ts) = cutoff_clean_thresholds(thresholds) else {
                return v;
            };
            cutoff_forward_sorted(v, &ts, scales)
        }
        ScaleKind::Asinh { linear_width } => {
            if !v.is_finite() {
                f64::NAN
            } else {
                let w = if linear_width.is_finite() && *linear_width > 0.0 {
                    *linear_width
                } else {
                    1.0
                };
                (v / w).asinh()
            }
        }
    }
}

pub fn scale_inverse(t: f64, scale: &ScaleKind) -> f64 {
    match scale {
        ScaleKind::Linear | ScaleKind::Categorical(_) | ScaleKind::DateTime => t,
        ScaleKind::Log { base } => base.powf(t),
        ScaleKind::Symlog {
            linthresh,
            linscale,
            base,
        } => {
            if !t.is_finite() {
                return f64::NAN;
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
            if t.abs() <= ls {
                (t / ls) * lt
            } else {
                t.signum() * lt * b.powf(t.abs() - ls)
            }
        }
        ScaleKind::Logit => {
            if !t.is_finite() {
                f64::NAN
            } else {
                1.0 / (1.0 + (-t).exp())
            }
        }
        ScaleKind::Power { gamma, inverse } => {
            if !t.is_finite() {
                f64::NAN
            } else if t == 0.0 {
                0.0
            } else {
                let g = if gamma.is_finite() && *gamma > 0.0 {
                    *gamma
                } else {
                    1.0
                };
                let eff = if *inverse { 1.0 / g } else { g };
                t.signum() * t.abs().powf(1.0 / eff)
            }
        }
        ScaleKind::Inverse => {
            if t >= 0.0 || !t.is_finite() {
                f64::NAN
            } else {
                -1.0 / t
            }
        }
        ScaleKind::SineLat => {
            if !t.is_finite() {
                f64::NAN
            } else {
                t.clamp(-1.0, 1.0).asin().to_degrees()
            }
        }
        ScaleKind::MercatorLat { .. } => {
            if !t.is_finite() {
                f64::NAN
            } else {
                (2.0 * t.exp().atan() - FRAC_PI_2).to_degrees()
            }
        }
        ScaleKind::Exp { a, b, c, inverse } => {
            let (ea, eb, ec) = exp_params(*a, *b, *c);
            if *inverse {
                exp_fwd_direct(t, ea, eb, ec)
            } else {
                exp_inv_direct(t, ea, eb, ec)
            }
        }
        ScaleKind::Cutoff { thresholds, scales } => {
            if !t.is_finite() {
                return f64::NAN;
            }
            if cutoff_is_sorted_finite(thresholds) {
                return cutoff_inverse_sorted(t, thresholds, scales);
            }
            let Some(ts) = cutoff_clean_thresholds(thresholds) else {
                return t;
            };
            cutoff_inverse_sorted(t, &ts, scales)
        }
        ScaleKind::Asinh { linear_width } => {
            if !t.is_finite() {
                f64::NAN
            } else {
                let w = if linear_width.is_finite() && *linear_width > 0.0 {
                    *linear_width
                } else {
                    1.0
                };
                w * t.sinh()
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
            linscale: 2.0,
            base: 10.0,
        };
        for &v in &[-1000.0, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0, 1000.0] {
            let f = scale_forward(v, &sym);
            let inv = scale_inverse(f, &sym);
            assert!((inv - v).abs() < 1e-10, "v={v}, f={f}, inv={inv}");
        }
        assert!((scale_forward(1.0, &sym) - 2.0).abs() < 1e-12);
        assert!((scale_forward(10.0, &sym) - 3.0).abs() < 1e-12);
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

    #[test]
    fn logit_round_trip_clamping_and_normalize() {
        let logit = ScaleKind::Logit;
        assert!(scale_forward(0.5, &logit).abs() < 1e-12);
        assert!((scale_inverse(0.0, &logit) - 0.5).abs() < 1e-12);
        // Clamped cleanly near boundaries -> never NaN
        assert!(scale_forward(0.0, &logit).is_finite());
        assert!(scale_forward(1.0, &logit).is_finite());
        assert!(scale_forward(-0.5, &logit).is_finite());
        assert!(scale_forward(1.5, &logit).is_finite());

        for &p in &[0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999] {
            let f = scale_forward(p, &logit);
            let inv = scale_inverse(f, &logit);
            assert!((inv - p).abs() < 1e-12, "p={p}, inv={inv}");
        }
        assert!((scale_normalize(0.5, 0.01, 0.99, &logit) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn power_signed_round_trip_and_normalize() {
        let pow_sqrt = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };
        for &v in &[-100.0, -9.0, -1.0, 0.0, 1.0, 4.0, 25.0] {
            let f = scale_forward(v, &pow_sqrt);
            let inv = scale_inverse(f, &pow_sqrt);
            assert!((inv - v).abs() < 1e-10, "v={v}, f={f}, inv={inv}");
        }
        assert!((scale_forward(-9.0, &pow_sqrt) + 3.0).abs() < 1e-12);
        assert!((scale_normalize(0.0, -4.0, 4.0, &pow_sqrt) - 0.5).abs() < 1e-12);

        let pow_inv = ScaleKind::Power {
            gamma: 2.0,
            inverse: true,
        };
        assert!((scale_forward(9.0, &pow_inv) - 3.0).abs() < 1e-12);
        assert!((scale_inverse(3.0, &pow_inv) - 9.0).abs() < 1e-12);
    }

    #[test]
    fn inverse_scale_round_trip_and_monotone() {
        let inv_scale = ScaleKind::Inverse;
        assert!(scale_forward(0.0, &inv_scale).is_nan());
        assert!(scale_forward(-2.0, &inv_scale).is_nan());
        assert!(scale_inverse(0.0, &inv_scale).is_nan());
        assert!(scale_inverse(1.0, &inv_scale).is_nan());

        // Monotone increasing for x > 0
        assert!(scale_forward(1.0, &inv_scale) < scale_forward(2.0, &inv_scale));
        assert!(scale_forward(2.0, &inv_scale) < scale_forward(10.0, &inv_scale));
        for &v in &[0.01, 0.25, 1.0, 2.5, 100.0] {
            let f = scale_forward(v, &inv_scale);
            let inv = scale_inverse(f, &inv_scale);
            assert!((inv - v).abs() < 1e-12);
        }
        assert!((scale_normalize(2.0, 1.0, 3.0, &inv_scale) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn sine_lat_and_mercator_lat_round_trip() {
        let sine = ScaleKind::SineLat;
        assert!((scale_forward(30.0, &sine) - 0.5).abs() < 1e-12);
        assert!((scale_inverse(0.5, &sine) - 30.0).abs() < 1e-12);
        assert!((scale_normalize(0.0, -90.0, 90.0, &sine) - 0.5).abs() < 1e-12);
        for &lat in &[-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0] {
            let f = scale_forward(lat, &sine);
            let inv = scale_inverse(f, &sine);
            assert!((inv - lat).abs() < 1e-10);
        }

        let merc = ScaleKind::MercatorLat { thresh: 80.0 };
        assert!(scale_forward(0.0, &merc).abs() < 1e-12);
        assert!(scale_inverse(0.0, &merc).abs() < 1e-12);
        assert!((scale_normalize(0.0, -60.0, 60.0, &merc) - 0.5).abs() < 1e-12);
        for &lat in &[-80.0, -60.0, -30.0, 0.0, 30.0, 60.0, 80.0] {
            let f = scale_forward(lat, &merc);
            let inv = scale_inverse(f, &merc);
            assert!((inv - lat).abs() < 1e-10);
        }
        // Clamped cleanly at thresh
        assert!((scale_forward(90.0, &merc) - scale_forward(80.0, &merc)).abs() < 1e-12);
        assert!((scale_forward(-90.0, &merc) - scale_forward(-80.0, &merc)).abs() < 1e-12);
    }

    #[test]
    fn exp_cutoff_and_asinh_round_trips() {
        let exp_s = ScaleKind::Exp {
            a: 10.0,
            b: 1.0,
            c: 1.0,
            inverse: false,
        };
        assert!((scale_forward(2.0, &exp_s) - 100.0).abs() < 1e-10);
        assert!((scale_inverse(100.0, &exp_s) - 2.0).abs() < 1e-10);
        let exp_inv = ScaleKind::Exp {
            a: 10.0,
            b: 1.0,
            c: 1.0,
            inverse: true,
        };
        assert!((scale_forward(100.0, &exp_inv) - 2.0).abs() < 1e-10);
        assert!((scale_inverse(2.0, &exp_inv) - 100.0).abs() < 1e-10);

        let cut = ScaleKind::Cutoff {
            thresholds: vec![0.0, 10.0, 20.0, 30.0],
            scales: vec![1.0, 0.5, 2.0],
        };
        for &v in &[-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0] {
            let f = scale_forward(v, &cut);
            let inv = scale_inverse(f, &cut);
            assert!((inv - v).abs() < 1e-10, "v={v}, f={f}, inv={inv}");
        }
        assert!((scale_forward(15.0, &cut) - 12.5).abs() < 1e-12);

        // Cutoff with infinity jump
        let jump = ScaleKind::Cutoff {
            thresholds: vec![0.0, 10.0, 20.0, 30.0],
            scales: vec![1.0, f64::INFINITY, 1.0],
        };
        assert!((scale_forward(5.0, &jump) - 5.0).abs() < 1e-12);
        assert!((scale_forward(15.0, &jump) - 10.0).abs() < 1e-12);
        assert!((scale_forward(25.0, &jump) - 15.0).abs() < 1e-12);
        assert!((scale_inverse(15.0, &jump) - 25.0).abs() < 1e-12);

        let asinh_s = ScaleKind::Asinh { linear_width: 2.0 };
        for &v in &[-100.0, -2.0, 0.0, 2.0, 100.0] {
            let f = scale_forward(v, &asinh_s);
            let inv = scale_inverse(f, &asinh_s);
            assert!((inv - v).abs() < 1e-10);
        }
    }

    #[test]
    fn scale_kind_serde_round_trip() {
        let kinds = [
            ScaleKind::Linear,
            ScaleKind::Log { base: 10.0 },
            ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            },
            ScaleKind::Categorical(vec!["a".into(), "b".into()]),
            ScaleKind::DateTime,
            ScaleKind::Logit,
            ScaleKind::Power {
                gamma: 0.5,
                inverse: false,
            },
            ScaleKind::Inverse,
            ScaleKind::SineLat,
            ScaleKind::MercatorLat { thresh: 85.0 },
            ScaleKind::Exp {
                a: 10.0,
                b: 1.0,
                c: 1.0,
                inverse: false,
            },
            ScaleKind::Cutoff {
                thresholds: vec![0.0, 10.0, 20.0],
                scales: vec![1.0, 0.5],
            },
            ScaleKind::Asinh { linear_width: 1.0 },
        ];
        for k in &kinds {
            let json = serde_json::to_string(k).unwrap();
            let decoded: ScaleKind = serde_json::from_str(&json).unwrap();
            assert_eq!(&decoded, k);
        }

        // Backward-compat defaults on Symlog.linscale, Power.inverse, MercatorLat.thresh, Asinh.linear_width
        let old_sym: ScaleKind =
            serde_json::from_str(r#"{"Symlog":{"linthresh":1.0,"base":10.0}}"#).unwrap();
        assert_eq!(
            old_sym,
            ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0
            }
        );
        let old_pow: ScaleKind = serde_json::from_str(r#"{"Power":{"gamma":0.5}}"#).unwrap();
        assert_eq!(
            old_pow,
            ScaleKind::Power {
                gamma: 0.5,
                inverse: false
            }
        );
        let old_merc: ScaleKind = serde_json::from_str(r#"{"MercatorLat":{}}"#).unwrap();
        assert_eq!(old_merc, ScaleKind::MercatorLat { thresh: 85.0 });
    }

    #[test]
    fn cutoff_fast_and_unsorted_paths_agree() {
        let sorted = ScaleKind::Cutoff {
            thresholds: vec![0.0, 10.0, 30.0],
            scales: vec![0.5, 2.0, 0.25, 1.5],
        };
        let unsorted = ScaleKind::Cutoff {
            thresholds: vec![30.0, f64::NAN, 0.0, 10.0],
            scales: vec![0.5, 2.0, 0.25, 1.5],
        };
        for &v in &[-5.0, 0.0, 5.0, 10.0, 20.0, 30.0, 50.0] {
            let f_s = scale_forward(v, &sorted);
            let f_u = scale_forward(v, &unsorted);
            assert!((f_s - f_u).abs() < 1e-12, "v={v}, f_s={f_s}, f_u={f_u}");
            let inv_s = scale_inverse(f_s, &sorted);
            let inv_u = scale_inverse(f_u, &unsorted);
            assert!((inv_s - v).abs() < 1e-12, "v={v}, inv_s={inv_s}");
            assert!((inv_u - v).abs() < 1e-12, "v={v}, inv_u={inv_u}");
        }
    }
}
