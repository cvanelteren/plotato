use serde::{Deserialize, Serialize};
use std::f64::consts::{E, FRAC_PI_2, FRAC_PI_4};

const LOGIT_EPS: f64 = 1e-7;

fn default_one() -> f64 {
    1.0
}

fn default_85() -> f64 {
    85.0
}

fn default_logicle_t() -> f64 {
    262_144.0
}

fn default_logicle_w() -> f64 {
    0.5
}

fn default_logicle_m() -> f64 {
    4.5
}

fn default_logicle_a() -> f64 {
    0.0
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
    /// Parks / Moore / Roederer Logicle biexponential scale for flow cytometry.
    ///
    /// Defaults: `t = 262144.0` (top of scale), `w = 0.5` (linearization width in decades),
    /// `m = 4.5` (asymptotic display decades), `a = 0.0` (additional negative display decades).
    Logicle {
        #[serde(default = "default_logicle_t")]
        t: f64,
        #[serde(default = "default_logicle_w")]
        w: f64,
        #[serde(default = "default_logicle_m")]
        m: f64,
        #[serde(default = "default_logicle_a")]
        a: f64,
    },
}

impl ScaleKind {
    /// Standard Parks / Moore / Roederer Logicle scale (`t = 262144.0, w = 0.5, m = 4.5, a = 0.0`).
    #[inline]
    pub const fn logicle_default() -> Self {
        Self::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: 0.0,
        }
    }
}

/// Precomputed zero-centered Parks / Moore / Roederer Logicle biexponential coefficients.
///
/// Uses the cancellation-free form around `x1 = (w + a) / (m + a)`:
/// `B(y) = a0 * expm1(b * (y - x1)) - c0 * expm1(-d * (y - x1))`,
/// satisfying `B(x1) = 0`, `B''(x1) = 0`, `B(1) = T`, and `B'(y) > 0` for all real `y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LogicleCoeffs {
    x1: f64,
    b: f64,
    d: f64,
    a0: f64,
    c0: f64,
    a0_ln: f64,
    c0_ln: f64,
    max_ac_ln: f64,
    slope0: f64,
    max_bu_val: f64,
    max_bu_deriv: f64,
    max_neg_du_val: f64,
    max_neg_du_deriv: f64,
}

/// Safe exponent limit below `ln(f64::MAX) ≈ 709.78` with headroom for adding
/// bounded opposing terms without overflowing to `±INFINITY`.
const LOGICLE_EXP_SAFE_LIMIT: f64 = 708.0;

/// Solve Moore & Parks' transcendental equation `2 * (ln(d) - ln(b)) + w_norm * (b + d) = 0`
/// for the unique root `d` in `(0, b]`, returning `(d, z)` where `z = ln(d / b) <= 0`.
///
/// Reformulates in shifted log-space `delta = z + 0.5 * p` (`p = w_norm * b`) to solve
/// `h(delta) = 2 * delta + p * exp(-0.5 * p + delta) = 0` on `[-0.5 * p, 0]`, avoiding
/// both linear-space premature termination and `2 * z + p` cancellation for large `p`.
fn solve_logicle_d(b: f64, w_norm: f64) -> (f64, f64) {
    if w_norm <= 0.0 {
        return (b, 0.0);
    }
    let p = w_norm * b;
    let half_p = 0.5 * p;
    let mut lo = -half_p;
    let mut hi = 0.0_f64;
    let mut delta = 0.0_f64;

    for _ in 0..80 {
        let z = -half_p + delta;
        let p_ez = p * z.exp();
        let h = 2.0 * delta + p_ez;
        let tol_h = 1e-15 * (2.0 * delta.abs() + p_ez).max(f64::MIN_POSITIVE);
        if h.abs() <= tol_h {
            break;
        }
        if h < 0.0 {
            lo = delta;
        } else {
            hi = delta;
        }
        let dh = 2.0 + p_ez;
        let cand = delta - h / dh;
        let next = if cand > lo && cand < hi && cand.is_finite() {
            cand
        } else {
            0.5 * (lo + hi)
        };
        let scale = delta.abs().max(next.abs()).max(f64::MIN_POSITIVE);
        if (next - delta).abs() <= 1e-15 * scale || (hi - lo).abs() <= 1e-15 * scale {
            delta = next;
            break;
        }
        delta = next;
    }

    let z = -half_p + delta;
    let d = b * z.exp();
    (d, z)
}

thread_local! {
    static LOGICLE_CACHE: std::cell::Cell<Option<([u64; 4], Option<LogicleCoeffs>)>> =
        const { std::cell::Cell::new(None) };
}

/// Lookup or compute validated `LogicleCoeffs` using a lock-free per-thread single-entry cache.
pub(crate) fn logicle_coeffs_cached(t: f64, w: f64, m: f64, a: f64) -> Option<LogicleCoeffs> {
    let key = [t.to_bits(), w.to_bits(), m.to_bits(), a.to_bits()];
    LOGICLE_CACHE.with(|cell| {
        if let Some((cached_key, cached_val)) = cell.get()
            && cached_key == key
        {
            return cached_val;
        }
        let val = LogicleCoeffs::try_new(t, w, m, a).ok();
        cell.set(Some((key, val)));
        val
    })
}

impl LogicleCoeffs {
    /// Validate Moore & Parks Logicle parameters and precompute biexponential coefficients.
    ///
    /// Requires finite `T > 0`, `M > 0`, `W >= 0`, `A` with `2*W < M`, `-W <= A`, `W + A < M`,
    /// and `M + A > 0`, as well as finite positive derived coefficients.
    pub(crate) fn try_new(t: f64, w: f64, m: f64, a: f64) -> Result<Self, String> {
        if !t.is_finite() || t <= 0.0 {
            return Err(format!("logicle T must be finite and > 0, got {t}"));
        }
        if !m.is_finite() || m <= 0.0 {
            return Err(format!("logicle M must be finite and > 0, got {m}"));
        }
        if !w.is_finite() || w < 0.0 {
            return Err(format!("logicle W must be finite and >= 0, got {w}"));
        }
        if !a.is_finite() {
            return Err(format!("logicle A must be finite, got {a}"));
        }
        let m_plus_a = m + a;
        if m_plus_a <= 0.0 || a < -w || (2.0 * w) >= m || (w + a) >= m {
            return Err(format!(
                "invalid logicle parameters (T={t}, M={m}, W={w}, A={a}): require M+A > 0, -W <= A, 2*W < M, and W+A < M"
            ));
        }

        let w_norm = w / m_plus_a;
        let x1 = (w + a) / m_plus_a;
        let b = m_plus_a * 10.0_f64.ln();
        let (d, z) = solve_logicle_d(b, w_norm);
        if !d.is_finite() || d <= 0.0 {
            return Err(format!(
                "logicle parameter underflow solving biexponential decay rate d (M={m}, W={w}, A={a})"
            ));
        }

        // From 2*z + w_norm*(b + d) = 0, ratio = C0 / A0 = exp(w_norm * (b + d)) = exp(-2 * z) = (b / d)^2.
        let ratio = (-2.0 * z).exp();
        let u_top = 1.0 - x1;
        let denom = (b * u_top).exp_m1() - ratio * (-d * u_top).exp_m1();
        if !ratio.is_finite() || ratio <= 0.0 || !denom.is_finite() || denom <= 0.0 {
            return Err("logicle parameter overflow computing scale factor".to_string());
        }
        let a0 = t / denom;
        let c0 = a0 * ratio;
        let ab = a0 * b;
        let cd = c0 * d;
        let slope0 = ab + cd;
        if !a0.is_finite()
            || !c0.is_finite()
            || a0 <= 0.0
            || c0 <= 0.0
            || !ab.is_finite()
            || !cd.is_finite()
            || !slope0.is_finite()
            || slope0 <= 0.0
        {
            return Err(
                "logicle parameter overflow/underflow computing scale coefficients".to_string(),
            );
        }

        let a0_ln = a0.ln();
        let c0_ln = c0.ln();
        let max_ac_ln = a0_ln.max(c0_ln);
        let max_bu_val = LOGICLE_EXP_SAFE_LIMIT - 0.0_f64.max(a0_ln);
        let max_bu_deriv = LOGICLE_EXP_SAFE_LIMIT - 0.0_f64.max(a0_ln).max(ab.ln());
        let max_neg_du_val = LOGICLE_EXP_SAFE_LIMIT - 0.0_f64.max(c0_ln);
        let max_neg_du_deriv = LOGICLE_EXP_SAFE_LIMIT - 0.0_f64.max(c0_ln).max(cd.ln());

        Ok(Self {
            x1,
            b,
            d,
            a0,
            c0,
            a0_ln,
            c0_ln,
            max_ac_ln,
            slope0,
            max_bu_val,
            max_bu_deriv,
            max_neg_du_val,
            max_neg_du_deriv,
        })
    }

    #[inline]
    pub(crate) const fn x1(&self) -> f64 {
        self.x1
    }

    /// Evaluate `B(y)` and `B'(y)` at offset `u = y - x1` with multiplier-aware overflow guards.
    #[inline]
    fn eval_u(&self, u: f64) -> (f64, f64) {
        let bu = self.b * u;
        let neg_du = -self.d * u;
        if bu > 0.0 && bu > self.max_bu_val {
            return (f64::INFINITY, f64::INFINITY);
        }
        if neg_du > 0.0 && neg_du > self.max_neg_du_val {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let val = self.a0 * bu.exp_m1() - self.c0 * neg_du.exp_m1();
        let deriv = if (bu > 0.0 && bu > self.max_bu_deriv)
            || (neg_du > 0.0 && neg_du > self.max_neg_du_deriv)
        {
            f64::INFINITY
        } else {
            self.a0 * self.b * bu.exp() + self.c0 * self.d * neg_du.exp()
        };
        (val, deriv)
    }

    /// Map Logicle display coordinate `y` to raw data value `x`.
    ///
    /// Preserves `±INFINITY` as the extended-real monotone limit and returns `NaN` for `NaN`.
    pub(crate) fn inverse(&self, y: f64) -> f64 {
        if y.is_nan() {
            return f64::NAN;
        }
        if y.is_infinite() {
            return y;
        }
        self.eval_u(y - self.x1).0
    }

    /// Map raw data value `x` to Logicle display coordinate `y` via safeguarded Newton-Raphson.
    ///
    /// Preserves `±INFINITY` as the extended-real monotone limit and returns `NaN` for `NaN`.
    pub(crate) fn forward(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return x;
        }
        if x == 0.0 {
            return self.x1;
        }

        let (mut lo, mut hi, mut u) = if x > 0.0 {
            let ln_x = x.ln();
            let ratio = x / self.a0;
            let bu_asym = if ratio.is_finite() {
                ratio.ln_1p()
            } else {
                ln_x - self.a0_ln
            };
            let u_asym = bu_asym / self.b;
            if (bu_asym > 40.0 && (ln_x - self.max_ac_ln) > 40.0) || bu_asym > self.max_bu_val {
                return self.x1 + (ln_x - self.a0_ln) / self.b;
            }
            let u_lin = x / self.slope0;
            let u_est = if u_asym > 0.0 && u_asym < u_lin {
                u_asym
            } else {
                u_lin
            };
            if u_est <= 0.0 {
                return self.x1;
            }
            let u_cap = (self.max_bu_val.max(0.0) + 2.0) / self.b;
            let mut upper = u_est.min(u_cap);
            while self.eval_u(upper).0 < x && upper < u_cap {
                upper = (upper * 2.0).min(u_cap);
            }
            (0.0, upper, u_est.min(upper))
        } else {
            let neg_x = -x;
            let ln_nx = neg_x.ln();
            let ratio = neg_x / self.c0;
            let neg_du_asym = if ratio.is_finite() {
                ratio.ln_1p()
            } else {
                ln_nx - self.c0_ln
            };
            let u_asym = -neg_du_asym / self.d;
            if (neg_du_asym > 40.0 && (ln_nx - self.max_ac_ln) > 40.0)
                || neg_du_asym > self.max_neg_du_val
            {
                return self.x1 - (ln_nx - self.c0_ln) / self.d;
            }
            let u_lin = -neg_x / self.slope0;
            let u_est = if u_asym < 0.0 && u_asym > u_lin {
                u_asym
            } else {
                u_lin
            };
            if u_est >= 0.0 {
                return self.x1;
            }
            let u_neg_cap = (self.max_neg_du_val.max(0.0) + 2.0) / self.d;
            let mut lower = u_est.max(-u_neg_cap);
            while self.eval_u(lower).0 > x && (-lower) < u_neg_cap {
                lower = (lower * 2.0).max(-u_neg_cap);
            }
            (lower, 0.0, u_est.max(lower))
        };

        let tol_x = 1e-14 * x.abs();
        for _ in 0..80 {
            let (val, deriv) = self.eval_u(u);
            let err = val - x;
            if err.abs() <= tol_x {
                break;
            }
            if err < 0.0 {
                lo = u;
            } else {
                hi = u;
            }
            let next = if deriv.is_finite() && deriv > 0.0 {
                let cand = u - err / deriv;
                if cand > lo && cand < hi && cand.is_finite() {
                    cand
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            };
            let u_scale = u.abs().max(next.abs()).max(f64::MIN_POSITIVE);
            if (next - u).abs() <= 1e-15 * u_scale || (hi - lo).abs() <= 1e-15 * u_scale {
                u = next;
                break;
            }
            u = next;
        }

        self.x1 + u
    }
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
            ScaleKind::logicle_default(),
        ];
        for k in &kinds {
            let json = serde_json::to_string(k).unwrap();
            let decoded: ScaleKind = serde_json::from_str(&json).unwrap();
            assert_eq!(&decoded, k);
        }

        // Backward-compat defaults on Symlog.linscale, Power.inverse, MercatorLat.thresh, Asinh.linear_width, Logicle.*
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
        let default_logicle: ScaleKind = serde_json::from_str(r#"{"Logicle":{}}"#).unwrap();
        assert_eq!(
            default_logicle,
            ScaleKind::Logicle {
                t: 262_144.0,
                w: 0.5,
                m: 4.5,
                a: 0.0,
            }
        );
    }

    #[test]
    fn logicle_round_trip_monotonicity_and_anchors() {
        let configs = [
            ScaleKind::logicle_default(),
            ScaleKind::Logicle {
                t: 262_144.0,
                w: 0.5,
                m: 4.5,
                a: 0.5,
            },
            ScaleKind::Logicle {
                t: 10_000.0,
                w: 0.75,
                m: 4.0,
                a: 0.0,
            },
            ScaleKind::Logicle {
                t: 1_000_000.0,
                w: 0.0,
                m: 5.0,
                a: 0.0,
            },
            ScaleKind::Logicle {
                t: 65_536.0,
                w: 1.0,
                m: 4.5,
                a: 0.25,
            },
        ];

        for scale in &configs {
            let ScaleKind::Logicle { t, w, m, a } = *scale else {
                unreachable!();
            };
            // Exact anchor points: B(x1) = 0 and B(1) = T
            let expected_x1 = (w + a) / (m + a);
            let y0 = scale_forward(0.0, scale);
            assert!(
                (y0 - expected_x1).abs() < 1e-14,
                "y0={y0}, x1={expected_x1}"
            );
            assert!(scale_inverse(y0, scale).abs() < 1e-12);

            let y_top = scale_forward(t, scale);
            assert!((y_top - 1.0).abs() < 1e-12, "y_top={y_top}");
            assert!((scale_inverse(1.0, scale) - t).abs() < 1e-7);

            // Strict monotonicity & high-precision round-trip across negative, linear, and log regimes
            let mut samples = vec![
                -5_000.0,
                -500.0,
                -50.0,
                -1.0,
                -1e-4,
                0.0,
                1e-4,
                1.0,
                10.0,
                100.0,
                1_000.0,
                10_000.0,
                100_000.0,
                t,
                10.0 * t,
            ];
            samples.sort_by(|lhs, rhs| lhs.total_cmp(rhs));
            samples.dedup();
            let mut prev = f64::NEG_INFINITY;
            for &x in &samples {
                let y = scale_forward(x, scale);
                assert!(y.is_finite(), "x={x}, y={y}");
                assert!(y > prev, "non-monotone at x={x}: {y} <= {prev}");
                prev = y;

                let x_back = scale_inverse(y, scale);
                let tol = 1e-9 * (1.0 + x.abs());
                assert!(
                    (x_back - x).abs() <= tol,
                    "round-trip failed for x={x}: y={y}, x_back={x_back}"
                );
            }
        }

        // Non-finite inputs and invalid parameter combinations return NaN safely without panicking
        let def = ScaleKind::logicle_default();
        assert!(scale_forward(f64::NAN, &def).is_nan());
        assert!(scale_forward(f64::INFINITY, &def).is_nan());
        assert!(scale_forward(f64::NEG_INFINITY, &def).is_nan());
        assert!(scale_inverse(f64::NAN, &def).is_nan());
        assert!(scale_inverse(f64::INFINITY, &def).is_nan());
        assert!(scale_inverse(f64::NEG_INFINITY, &def).is_nan());

        // Normalized mapping over [0, T]
        let norm_zero = scale_normalize(0.0, 0.0, 262_144.0, &def);
        let norm_top = scale_normalize(262_144.0, 0.0, 262_144.0, &def);
        assert!(norm_zero.abs() < 1e-12);
        assert!((norm_top - 1.0).abs() < 1e-12);

        // Invalid parameter combination (w >= m) returns NaN safely
        let bad = ScaleKind::Logicle {
            t: 262_144.0,
            w: 5.0,
            m: 4.5,
            a: 0.0,
        };
        assert!(scale_forward(100.0, &bad).is_nan());
        assert!(scale_inverse(0.5, &bad).is_nan());
    }

    #[test]
    fn logicle_small_t_near_zero_monotonicity_and_accuracy() {
        // Near-zero strict non-decreasing monotonicity on default params (regression for unscaled 1e-13 floor).
        let def = ScaleKind::logicle_default();
        let near_zero = [
            -1e-12, -5e-14, -4e-14, -1e-14, 0.0, 1e-14, 4e-14, 5e-14, 1e-13, 1e-12,
        ];
        let mut prev = f64::NEG_INFINITY;
        for &x in &near_zero {
            let y = scale_forward(x, &def);
            assert!(y.is_finite(), "x={x}, y={y}");
            assert!(y >= prev, "non-monotone near zero at x={x}: {y} < {prev}");
            prev = y;
        }
        assert!(scale_forward(4e-14, &def) <= scale_forward(5e-14, &def));
        assert!(scale_forward(-5e-14, &def) <= scale_forward(-4e-14, &def));

        // Small T scales must maintain purely relative accuracy (no 1e-13 absolute floor).
        let small_cases = [
            (1e-6, -1e-9),
            (1e-6, 1e-9),
            (1e-12, 1e-15),
            (1e-12, -1e-15),
            (1e-24, 1e-27),
        ];
        for &(t, x) in &small_cases {
            let s = ScaleKind::Logicle {
                t,
                w: 0.5,
                m: 4.5,
                a: 0.0,
            };
            let y = scale_forward(x, &s);
            let x_back = scale_inverse(y, &s);
            let rel_err = (x_back - x).abs() / x.abs();
            assert!(
                rel_err < 1e-11,
                "small T={t}, x={x}: y={y}, x_back={x_back}, rel_err={rel_err}"
            );
        }
    }

    #[test]
    fn logicle_log_space_d_solver_and_overflow_guards() {
        // Large w_norm * b where linear-space bisection previously stalled with lo == 0.
        let coeffs = LogicleCoeffs::try_new(262_144.0, 39.0, 80.0, 0.0)
            .expect("M=80, W=39, A=0 must solve cleanly in log-space");
        let w_norm = 39.0 / 80.0;
        let residual = 2.0 * (coeffs.d.ln() - coeffs.b.ln()) + w_norm * (coeffs.b + coeffs.d);
        assert!(
            residual.abs() < 1e-12,
            "transcendental residual too large: {residual}"
        );
        // Verify B''(x1) = a0 * b^2 - c0 * d^2 == 0 to machine precision.
        let b2_pos = coeffs.a0 * coeffs.b * coeffs.b;
        let b2_neg = coeffs.c0 * coeffs.d * coeffs.d;
        let b2_rel = (b2_pos - b2_neg).abs() / b2_pos;
        assert!(b2_rel < 1e-13, "B''(x1) broken: rel_err={b2_rel}");

        // Round-trip on M=80, W=39, A=0.
        for &x in &[-1e3, -1.0, 0.0, 1.0, 1e3, 262_144.0] {
            let y = coeffs.forward(x);
            let x_back = coeffs.inverse(y);
            let tol = 1e-10 * (1.0 + x.abs());
            assert!(
                (x_back - x).abs() <= tol,
                "M=80 round-trip failed for x={x}: y={y}, x_back={x_back}"
            );
        }

        // Underflow in d (z < -745) is rejected gracefully instead of producing d = 0.
        assert!(LogicleCoeffs::try_new(262_144.0, 999.0, 2000.0, 0.0).is_err());

        // Multiplier-aware overflow guards in eval_u: bu in (704.2, 709.0] must never produce NaN.
        let def = LogicleCoeffs::try_new(262_144.0, 0.5, 4.5, 0.0).unwrap();
        for &bu in &[700.0, 704.0, 705.0, 707.0, 709.0, 800.0] {
            let u = bu / def.b;
            let (val, deriv) = def.eval_u(u);
            assert!(!val.is_nan() && !deriv.is_nan(), "NaN at bu={bu}");
            if bu <= def.max_bu_deriv {
                assert!(val.is_finite() && deriv.is_finite(), "overflow at bu={bu}");
            }
            if bu <= def.max_bu_val {
                assert!(val.is_finite(), "val overflow at bu={bu}");
            }
        }

        // Extreme |x| round-trips and stays finite in forward().
        for &x in &[-1e300, -1e100, 1e100, 1e300, f64::MAX, -f64::MAX] {
            let y = def.forward(x);
            assert!(y.is_finite(), "forward({x}) not finite: {y}");
            if x.abs() <= 1e300 {
                let x_back = def.inverse(y);
                let rel = (x_back - x).abs() / x.abs();
                assert!(rel < 1e-12, "extreme roundtrip x={x}: x_back={x_back}");
            }
        }
    }

    #[test]
    fn logicle_domain_validation_rejects_invalid_params_without_silent_defaults() {
        let invalid_cases = [
            ScaleKind::Logicle {
                t: -10.0,
                w: 0.5,
                m: 4.5,
                a: 0.0,
            },
            ScaleKind::Logicle {
                t: 0.0,
                w: 0.5,
                m: 4.5,
                a: 0.0,
            },
            ScaleKind::Logicle {
                t: f64::NAN,
                w: 0.5,
                m: 4.5,
                a: 0.0,
            },
            ScaleKind::Logicle {
                t: 262_144.0,
                w: -0.1,
                m: 4.5,
                a: 0.0,
            },
            ScaleKind::Logicle {
                t: 262_144.0,
                w: 0.5,
                m: 0.0,
                a: 0.0,
            },
            ScaleKind::Logicle {
                t: 262_144.0,
                w: 0.5,
                m: 4.5,
                a: f64::NAN,
            },
            // 2*w >= m must be rejected even when 2*w < m + a!
            ScaleKind::Logicle {
                t: 262_144.0,
                w: 2.5,
                m: 4.5,
                a: 1.0,
            },
            // w + a >= m must be rejected.
            ScaleKind::Logicle {
                t: 262_144.0,
                w: 0.5,
                m: 4.5,
                a: 4.0,
            },
            // a < -w must be rejected.
            ScaleKind::Logicle {
                t: 262_144.0,
                w: 0.5,
                m: 4.5,
                a: -0.6,
            },
        ];
        for s in &invalid_cases {
            assert!(
                scale_forward(100.0, s).is_nan(),
                "expected NaN forward for invalid {s:?}"
            );
            assert!(
                scale_inverse(0.5, s).is_nan(),
                "expected NaN inverse for invalid {s:?}"
            );
        }

        // Valid negative a with -w <= a and 2*w < m works cleanly.
        let neg_a = ScaleKind::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: -0.5,
        };
        assert!(scale_forward(0.0, &neg_a).abs() < 1e-14);
        assert!((scale_forward(262_144.0, &neg_a) - 1.0).abs() < 1e-12);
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
