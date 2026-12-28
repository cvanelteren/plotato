/// Precomputed zero-centered Parks / Moore / Roederer Logicle biexponential coefficients.
///
/// Uses the cancellation-free form around `x1 = (w + a) / (m + a)`:
/// `B(y) = a0 * expm1(b * (y - x1)) - c0 * expm1(-d * (y - x1))`,
/// satisfying `B(x1) = 0`, `B''(x1) = 0`, `B(1) = T`, and `B'(y) > 0` for all real `y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LogicleCoeffs {
    x1: f64,
    pub(super) b: f64,
    pub(super) d: f64,
    pub(super) a0: f64,
    pub(super) c0: f64,
    a0_ln: f64,
    c0_ln: f64,
    max_ac_ln: f64,
    slope0: f64,
    pub(super) max_bu_val: f64,
    pub(super) max_bu_deriv: f64,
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
    pub(super) fn eval_u(&self, u: f64) -> (f64, f64) {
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
