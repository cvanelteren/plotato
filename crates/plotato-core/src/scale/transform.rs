use super::{ScaleKind, logicle_coeffs_cached};
use std::f64::consts::{E, FRAC_PI_2, FRAC_PI_4};

const LOGIT_EPS: f64 = 1e-7;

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
        ScaleKind::Logicle { t, w, m, a } => {
            if !v.is_finite() {
                f64::NAN
            } else {
                match logicle_coeffs_cached(*t, *w, *m, *a) {
                    Some(c) => c.forward(v),
                    None => f64::NAN,
                }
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
        ScaleKind::Logicle { t: top, w, m, a } => {
            if !t.is_finite() {
                f64::NAN
            } else {
                match logicle_coeffs_cached(*top, *w, *m, *a) {
                    Some(c) => c.inverse(t),
                    None => f64::NAN,
                }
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
