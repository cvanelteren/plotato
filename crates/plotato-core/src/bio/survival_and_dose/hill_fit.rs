use super::kaplan_meier::gaussian_solve;
use crate::CoreError;
use serde::{Deserialize, Serialize};
use std::f64::consts::LN_10;

// 2. 4-Parameter Logistic (4PL / Hill) Dose-Response
// ===========================================================================

/// Fitted 4-parameter logistic (Hill) dose-response parameters.
///
/// Uses the canonical parameterization with `bottom <= top`:
/// $$y(x) = \mathrm{bottom} + \frac{\mathrm{top} - \mathrm{bottom}}{1 + (x / \mathrm{IC}_{50})^{h}}$$
/// where $h = \mathrm{hill\_slope}$ is positive for inhibitory curves (decreasing from
/// `top` at low dose to `bottom` at high dose) and negative for stimulatory / agonist
/// curves (increasing from `bottom` at low dose to `top` at high dose).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillFit {
    pub bottom: f64,
    pub top: f64,
    pub ic50: f64,
    pub hill_slope: f64,
    pub r_squared: f64,
}

impl HillFit {
    /// Evaluate the fitted 4PL curve at a positive concentration `dose`.
    pub fn predict(&self, dose: f64) -> f64 {
        if !dose.is_finite() || dose <= 0.0 || !self.ic50.is_finite() || self.ic50 <= 0.0 {
            return f64::NAN;
        }
        eval_4pl_log10(
            dose.log10(),
            self.bottom,
            self.top,
            self.ic50.log10(),
            self.hill_slope,
        )
    }
}

/// Overflow-safe descending logistic sigmoid `1 / (1 + exp(z))`.
#[inline]
fn logistic_sig(z: f64) -> f64 {
    let z = z.clamp(-60.0, 60.0);
    if z >= 0.0 {
        let e = (-z).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + z.exp())
    }
}

/// Overflow-safe logistic evaluation in $\log_{10}$-dose space:
/// `bottom + (top - bottom) / (1 + 10^(hill_slope * (u - u0)))`.
#[inline]
pub(super) fn eval_4pl_log10(u: f64, bottom: f64, top: f64, u0: f64, hill_slope: f64) -> f64 {
    bottom + (top - bottom) * logistic_sig(hill_slope * (u - u0) * LN_10)
}

/// Aggregate sorted `(log10_dose, response)` pairs by matching dose levels (within `1e-7`
/// in log10 space) to compute `(mean_u, mean_y, sd_y, count)` for initialization and error bars.
pub(super) fn aggregate_dose_levels(pairs: &[(f64, f64)]) -> Vec<(f64, f64, f64, usize)> {
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut groups = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let u_ref = sorted[i].0;
        let mut j = i + 1;
        while j < sorted.len() && (sorted[j].0 - u_ref).abs() <= 1e-7 {
            j += 1;
        }
        let slice = &sorted[i..j];
        let n = slice.len();
        let mean_u = slice.iter().map(|p| p.0).sum::<f64>() / (n as f64);
        let mean_y = slice.iter().map(|p| p.1).sum::<f64>() / (n as f64);
        let sd_y = if n >= 2 {
            let var = slice
                .iter()
                .map(|p| {
                    let d = p.1 - mean_y;
                    d * d
                })
                .sum::<f64>()
                / ((n - 1) as f64);
            var.max(0.0).sqrt()
        } else {
            0.0
        };
        groups.push((mean_u, mean_y, sd_y, n));
        i = j;
    }
    groups
}

/// Run box-constrained Levenberg-Marquardt damped Gauss-Newton optimization in centered
/// $\log_{10}$-dose and normalized $[0, 1]$ response space from a single initial seed
/// `[bottom, top, u0_centered, hill_slope]`.
pub(super) fn run_lm_4pl(
    u_vals: &[f64],
    y_vals: &[f64],
    mut theta: [f64; 4],
    u_bounds: (f64, f64),
    y_bounds: (f64, f64),
) -> ([f64; 4], f64) {
    const H_MAX: f64 = 10.0;
    let bounds_lo = [y_bounds.0, y_bounds.0, u_bounds.0, -H_MAX];
    let bounds_hi = [y_bounds.1, y_bounds.1, u_bounds.1, H_MAX];

    for p in 0..4 {
        theta[p] = theta[p].clamp(bounds_lo[p], bounds_hi[p]);
    }
    if theta[3].abs() < 1e-4 {
        theta[3] = if theta[3] >= 0.0 { 1e-4 } else { -1e-4 };
    }

    let eval_ssr = |th: &[f64; 4]| -> f64 {
        let mut ssr = 0.0;
        for (&u, &y) in u_vals.iter().zip(y_vals.iter()) {
            let r = y - eval_4pl_log10(u, th[0], th[1], th[2], th[3]);
            ssr += r * r;
        }
        ssr
    };

    let mut ssr = eval_ssr(&theta);
    let mut lambda = 1e-2_f64;

    for _ in 0..250 {
        let mut jtj = [[0.0_f64; 4]; 4];
        let mut jtr = [0.0_f64; 4];

        let b = theta[0];
        let t = theta[1];
        let u0 = theta[2];
        let h = theta[3];
        let span = t - b;

        for (&u, &y) in u_vals.iter().zip(y_vals.iter()) {
            let du = u - u0;
            let sig = logistic_sig(h * du * LN_10);
            let r = y - (b + span * sig);
            let dsig = sig * (1.0 - sig);

            let jac = [
                1.0 - sig,
                sig,
                span * dsig * h * LN_10,
                -span * dsig * du * LN_10,
            ];

            for p in 0..4 {
                jtr[p] += jac[p] * r;
                for q in p..4 {
                    jtj[p][q] += jac[p] * jac[q];
                }
            }
        }
        for p in 0..4 {
            for q in 0..p {
                jtj[p][q] = jtj[q][p];
            }
        }

        // Active-set projected gradient: identify parameters pinned on a box bound
        // whose steepest-descent direction (-grad = jtr) pushes further outside the box.
        let mut active = [false; 4];
        let mut max_proj_grad = 0.0_f64;
        for p in 0..4 {
            let at_lo = theta[p] <= bounds_lo[p] + 1e-12 && jtr[p] < 0.0;
            let at_hi = theta[p] >= bounds_hi[p] - 1e-12 && jtr[p] > 0.0;
            active[p] = at_lo || at_hi;
            if !active[p] {
                max_proj_grad = max_proj_grad.max(jtr[p].abs());
            }
        }
        if max_proj_grad <= 1e-14 {
            return (theta, ssr);
        }

        let mut accepted = false;
        for _ in 0..16 {
            let mut lhs = [[0.0_f64; 4]; 4];
            let mut rhs = [0.0_f64; 4];
            for p in 0..4 {
                if active[p] {
                    lhs[p][p] = 1.0;
                } else {
                    for q in 0..4 {
                        lhs[p][q] = if active[q] { 0.0 } else { jtj[p][q] };
                    }
                    lhs[p][p] += lambda * jtj[p][p].abs().max(1e-8);
                    rhs[p] = jtr[p];
                }
            }

            if gaussian_solve(&mut lhs, &mut rhs, 1e-14).is_some() {
                let mut cand = [0.0; 4];
                for p in 0..4 {
                    cand[p] = (theta[p] + rhs[p]).clamp(bounds_lo[p], bounds_hi[p]);
                }
                if cand[3].abs() < 1e-4 {
                    cand[3] = if theta[3] >= 0.0 { 1e-4 } else { -1e-4 };
                }
                let cand_ssr = eval_ssr(&cand);
                if cand_ssr.is_finite() && cand_ssr < ssr {
                    let improvement = ssr - cand_ssr;
                    let step_norm = (0..4)
                        .map(|p| (cand[p] - theta[p]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    theta = cand;
                    ssr = cand_ssr;
                    lambda = (lambda * 0.3).max(1e-12);
                    accepted = true;
                    if improvement <= 1e-14 * (1.0 + ssr) && step_norm <= 1e-10 {
                        return (theta, ssr);
                    }
                    break;
                }
            }
            lambda = (lambda * 5.0).min(1e12);
            if lambda >= 1e12 {
                return (theta, ssr);
            }
        }
        if !accepted {
            break;
        }
    }

    (theta, ssr)
}

/// Linear-interpolated quantile on a non-empty ascending sorted slice (`q` in `[0, 1]`).
fn sorted_quantile_u(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    debug_assert!(n > 0);
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Fit a 4-parameter logistic (Hill) dose-response curve using multi-start damped
/// Gauss-Newton / Levenberg-Marquardt optimization in $\log_{10}$-dose space.
///
/// Non-finite or non-positive doses and non-finite responses are filtered out.
/// Requires at least 4 valid points spanning at least 4 distinct positive concentrations.
/// The returned [`HillFit`] is canonically normalized so `bottom <= top` and `ic50 > 0`.
pub fn fit_4pl_hill(doses: &[f64], responses: &[f64]) -> Result<HillFit, CoreError> {
    if doses.len() != responses.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "fit_4pl_hill: doses length ({}) != responses length ({})",
            doses.len(),
            responses.len()
        )));
    }

    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(doses.len());
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y_min, mut y_max, mut y_sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
    for (&d, &y) in doses.iter().zip(responses.iter()) {
        if d.is_finite() && d > 0.0 && y.is_finite() {
            let u = d.log10();
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
            y_sum += y;
            pairs.push((u, y));
        }
    }
    if pairs.len() < 4 {
        return Err(CoreError::InvalidSpec(format!(
            "fit_4pl_hill: requires at least 4 finite positive (dose, response) points, got {}",
            pairs.len()
        )));
    }

    let levels = aggregate_dose_levels(&pairs);
    if levels.len() < 4 || (u_max - u_min) <= 1e-12 {
        return Err(CoreError::InvalidSpec(format!(
            "fit_4pl_hill: requires at least 4 distinct positive concentrations, got {}",
            levels.len()
        )));
    }

    let n = pairs.len();
    let y_span = y_max - y_min;
    let y_mean = y_sum / (n as f64);
    let u_mid = 0.5 * (u_min + u_max);

    let constant_fit = || HillFit {
        bottom: y_mean,
        top: y_mean,
        ic50: 10.0_f64.powf(u_mid),
        hill_slope: 1.0,
        r_squared: 0.0,
    };

    if y_span <= 1e-12 * y_mean.abs().max(1.0) {
        return Ok(constant_fit());
    }

    // Center u around u_mid and normalize y to [0, 1] for scale-invariant conditioning.
    let u_centered: Vec<f64> = pairs.iter().map(|p| p.0 - u_mid).collect();
    let y_norm: Vec<f64> = pairs.iter().map(|p| (p.1 - y_min) / y_span).collect();
    let y_mean_norm = (y_mean - y_min) / y_span;
    let sst_norm: f64 = y_norm
        .iter()
        .map(|&y| {
            let d = y - y_mean_norm;
            d * d
        })
        .sum();
    if !sst_norm.is_finite() || sst_norm <= 1e-30 {
        return Ok(constant_fit());
    }

    // Derive robust initial asymptotes and midpoint crossing from aggregated dose-level means.
    let level_u: Vec<f64> = levels.iter().map(|g| g.0 - u_mid).collect();
    let level_y: Vec<f64> = levels.iter().map(|g| (g.1 - y_min) / y_span).collect();
    let (y_lvl_min, y_lvl_max) = level_y
        .iter()
        .copied()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let h_sign = if *level_y.first().unwrap_or(&y_lvl_max) >= *level_y.last().unwrap_or(&y_lvl_min)
    {
        1.0
    } else {
        -1.0
    };

    let y_mid_lvl = 0.5 * (y_lvl_min + y_lvl_max);
    let u0_est = level_u
        .windows(2)
        .zip(level_y.windows(2))
        .find_map(|(uw, yw)| {
            ((yw[0] - y_mid_lvl) * (yw[1] - y_mid_lvl) <= 0.0 && (yw[1] - yw[0]).abs() > 1e-15)
                .then(|| {
                    uw[0]
                        + ((y_mid_lvl - yw[0]) / (yw[1] - yw[0])).clamp(0.0, 1.0) * (uw[1] - uw[0])
                })
        })
        .unwrap_or(0.0);

    let [u_q25, u_q50, u_q75] = [0.25, 0.50, 0.75].map(|q| sorted_quantile_u(&level_u, q));
    let u_half = 0.5 * (u_max - u_min);
    let (u_lo, u_hi) = (
        (-u_half - 2.0).max(-300.0 - u_mid),
        (u_half + 2.0).min(300.0 - u_mid),
    );
    let u_bounds = if u_lo <= u_hi {
        (u_lo, u_hi)
    } else {
        (-u_half, u_half)
    };
    let y_bounds = (-1.5, 2.5);

    let seeds = [
        [y_lvl_min, y_lvl_max, u0_est, h_sign * 1.0],
        [y_lvl_min, y_lvl_max, u0_est, h_sign * 2.5],
        [y_lvl_min, y_lvl_max, u0_est, h_sign * 0.5],
        [y_lvl_min, y_lvl_max, u_q25, h_sign * 1.0],
        [y_lvl_min, y_lvl_max, u_q50, h_sign * 1.5],
        [y_lvl_min, y_lvl_max, u_q75, h_sign * 1.0],
        [y_lvl_min, y_lvl_max, u0_est, -h_sign * 1.0],
        [y_lvl_min, y_lvl_max, u_q50, -h_sign * 1.0],
        [0.0, 1.0, u0_est, h_sign * 1.0],
    ];

    let mut best_theta = seeds[0];
    let mut best_ssr_norm = f64::INFINITY;
    for seed in seeds {
        let (cand_theta, cand_ssr) = run_lm_4pl(&u_centered, &y_norm, seed, u_bounds, y_bounds);
        if cand_ssr.is_finite() && cand_ssr < best_ssr_norm {
            best_ssr_norm = cand_ssr;
            best_theta = cand_theta;
        }
    }

    // Fall back to the constant-mean model if 4PL does not improve on the mean (preventing
    // negative R^2) or fails F-test / BIC model selection against flat noise for n >= 6.
    let use_constant = !best_ssr_norm.is_finite()
        || best_ssr_norm >= sst_norm
        || (best_ssr_norm > 1e-30 * sst_norm && n >= 6 && {
            let f_stat = ((sst_norm - best_ssr_norm) / 3.0) / (best_ssr_norm / ((n - 4) as f64));
            let ll_gain = (n as f64) * (sst_norm / best_ssr_norm).ln();
            f_stat < 2.0 || ll_gain <= 3.0 * (n as f64).ln()
        });

    if use_constant {
        return Ok(constant_fit());
    }

    // Un-transform from normalized/centered coordinates back to original units.
    let mut bottom = y_min + y_span * best_theta[0];
    let mut top = y_min + y_span * best_theta[1];
    let u0 = u_mid + best_theta[2];
    let mut hill_slope = best_theta[3];

    // Canonical normalization: ensure bottom <= top by exploiting the exact 4PL symmetry.
    if bottom > top {
        std::mem::swap(&mut bottom, &mut top);
        hill_slope = -hill_slope;
    }
    let ic50 = 10.0_f64.powf(u0);
    if !ic50.is_finite() || ic50 <= 0.0 {
        return Err(CoreError::InvalidSpec(
            "fit_4pl_hill: failed to converge to a finite positive IC50".to_string(),
        ));
    }

    let r_squared = (1.0 - best_ssr_norm / sst_norm).clamp(0.0, 1.0);

    Ok(HillFit {
        bottom,
        top,
        ic50,
        hill_slope,
        r_squared,
    })
}
