use super::super::survival_and_dose::{ln_gamma, regularized_upper_gamma};
use std::f64::consts::SQRT_2;

/// Maximum per-group sample size for exact untied Mann-Whitney U dynamic programming.
const MWU_EXACT_MAX_N: usize = 20;

// Pure-Rust Special Functions (Incomplete Beta & erfc)
// ============================================================================

/// Asymptotic Stirling remainder $R(z) = \ln\Gamma(z) - \bigl((z - \tfrac{1}{2})\ln z - z + \tfrac{1}{2}\ln(2\pi)\bigr)$
/// for $z \ge 20$, accurate to full `f64` machine precision.
fn stirling_remainder(z: f64) -> f64 {
    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;
    // Bernoulli coefficients B_{2k} / (2k * (2k - 1)) for k = 1..=6.
    inv_z
        * (1.0 / 12.0
            + inv_z2
                * (-1.0 / 360.0
                    + inv_z2
                        * (1.0 / 1260.0
                            + inv_z2
                                * (-1.0 / 1680.0
                                    + inv_z2 * (1.0 / 1188.0 + inv_z2 * (-691.0 / 360_360.0))))))
}

/// Evaluate $\operatorname{betacf}(a, b, x) / a$ via the exact even-contracted
/// continued fraction scaled by $a$ (modified Lentz's method), taking both $x$
/// and `one_minus_x` ($= 1 - x$) to prevent cancellation when $x \approx 1$ and $a \gg b$.
fn betacf_div_a(a: f64, b: f64, x: f64, one_minus_x: f64) -> f64 {
    const MAX_ITER: usize = 500;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    // B_0 = a * (1 + d_1) = a * (1 - x) + a * (1 - b) * x / (a + 1)
    let b0 = a * one_minus_x + (a / (a + 1.0)) * (x - b * x);
    let mut f = if b0.abs() < FPMIN { FPMIN } else { b0 };
    let mut c = f;
    let mut d = 0.0;

    for k in 1..=MAX_ITER {
        let kf = k as f64;
        let km1 = kf - 1.0;
        let k2 = 2.0 * kf;
        let km1_2 = 2.0 * km1;

        // p_k = -d_{2k-1} = (a + k - 1)(a + b + k - 1) x / ((a + 2k - 2)(a + 2k - 1))
        let denom_p1 = a + km1_2;
        let denom_p2 = a + km1_2 + 1.0;
        let p_k = ((a + km1) / denom_p1) * (((a + km1) / denom_p2) * x + (b * x) / denom_p2);

        // q_k = a^2 * d_{2k} = k(b - k) x * a / (a + 2k - 1) * a / (a + 2k)
        let denom_q1 = a + k2 - 1.0;
        let denom_q2 = a + k2;
        let q_k = kf * (b * x - kf * x) * (a / denom_q1) * (a / denom_q2);

        // A_k = a^2 * (-d_{2k-1} * d_{2k}) = p_k * q_k
        let ak = p_k * q_k;

        // B_k = a * d_{2k} + a * (1 + d_{2k+1})
        // where a * (1 + d_{2k+1}) = a*(1-x) + (a/(a+2k)) * (((2k+1-b)*a + k*(3k+2-b))/(a+2k+1)) * x
        let denom_b2 = a + k2 + 1.0;
        let term1 = (a / denom_b2) * ((k2 + 1.0) * x - b * x);
        let term2 = (kf / denom_b2) * ((3.0 * kf + 2.0) * x - b * x);
        let bk = q_k / a + a * one_minus_x + (a / denom_q2) * (term1 + term2);

        d = bk + ak * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = bk + ak / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = c * d;
        f *= del;

        if (del - 1.0).abs() <= EPS {
            break;
        }
    }

    1.0 / f
}

/// Cancellation-free asymptotic log-prefactor `ln(x^big * other_x^small / B(big, small))`
/// when `big >= small` and `big >= 20`.
fn ln_beta_asymptotic(big: f64, small: f64, other_x: f64, ln_big_x: f64, ln_other_x: f64) -> f64 {
    let r = small / big;
    let ln_1pr = r.ln_1p();
    let ln1pmx = if r < 1e-3 {
        let r2 = r * r;
        -r2 * (0.5 - r * (1.0 / 3.0 - r * (0.25 - r * (0.2 - r * (1.0 / 6.0 - r / 7.0)))))
    } else {
        ln_1pr - r
    };
    let prod = big * other_x;
    let small_log_term = if prod.is_finite() && prod > 0.0 {
        small * prod.ln()
    } else {
        small * big.ln() + small * ln_other_x
    };
    small_log_term
        + big * ln1pmx
        + (small - 0.5) * ln_1pr
        + (stirling_remainder(big + small) - stirling_remainder(big))
        - ln_gamma(small)
        + big * ln_big_x
}

/// Regularized incomplete beta function $I_x(a, b)$ given both $x$ and $1 - x$
/// to prevent catastrophic cancellation when $x \approx 1$ or $a \gg b$.
pub(super) fn regularized_incomplete_beta_pair(a: f64, b: f64, x: f64, one_minus_x: f64) -> f64 {
    if !a.is_finite()
        || !b.is_finite()
        || a <= 0.0
        || b <= 0.0
        || !x.is_finite()
        || !one_minus_x.is_finite()
    {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if one_minus_x <= 0.0 || x > 1.0 {
        return 1.0;
    }

    let ln_x = if one_minus_x < 0.5 {
        (-one_minus_x).ln_1p()
    } else {
        x.ln()
    };
    let ln_1mx = if x < 0.5 {
        (-x).ln_1p()
    } else {
        one_minus_x.ln()
    };

    // Compute ln(x^a * (1 - x)^b / B(a, b)) without O(u ln u) cancellation for large u = max(a, b).
    let ln_bt = if a >= b && a >= 20.0 {
        ln_beta_asymptotic(a, b, one_minus_x, ln_x, ln_1mx)
    } else if b > a && b >= 20.0 {
        ln_beta_asymptotic(b, a, x, ln_1mx, ln_x)
    } else {
        ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * ln_x + b * ln_1mx
    };

    let bt = ln_bt.exp();

    // Equivalent to x < (a + 1) / (a + b + 2), without cancellation when x ≈ 1.
    let use_direct = if x > 0.5 {
        one_minus_x > (b + 1.0) / (a + b + 2.0)
    } else {
        x < (a + 1.0) / (a + b + 2.0)
    };

    if use_direct {
        (bt * betacf_div_a(a, b, x, one_minus_x)).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf_div_a(b, a, one_minus_x, x)).clamp(0.0, 1.0)
    }
}

/// Complementary error function $\operatorname{erfc}(x)$ for $x \ge 0$ via the
/// regularized upper incomplete gamma function $Q(\tfrac{1}{2}, x^2)$.
pub(super) fn erfc_nonneg(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() { f64::NAN } else { 0.0 };
    }
    if x <= 0.0 {
        return 1.0;
    }
    // For x > 27.5, erfc(x) < 3e-329 == 0.0 in IEEE 754 f64; prevents x * x overflow.
    if x > 27.5 {
        return 0.0;
    }
    regularized_upper_gamma(0.5, x * x)
}

// ============================================================================
// Pure-Rust Statistical Hypothesis Tests
// ============================================================================

/// Compute an exact power-of-two scale (or `max_abs` in the subnormal range) across
/// finite elements of `a` and `b` so Welford variance never overflows or underflows.
fn common_sample_scale(a: &[f64], b: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in a.iter().chain(b.iter()) {
        if v.is_finite() {
            max_abs = max_abs.max(v.abs());
        }
    }
    if max_abs == 0.0 {
        1.0
    } else if max_abs >= f64::MIN_POSITIVE {
        // Exact power of two <= max_abs: dividing by it introduces zero mantissa rounding.
        f64::from_bits(max_abs.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        max_abs
    }
}

/// Compute `(count, mean, unbiased_sample_variance)` over finite elements divided by `scale`
/// using Welford's algorithm.
fn finite_mean_and_var_scaled(values: &[f64], scale: f64) -> (usize, f64, f64) {
    let mut n = 0usize;
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for &raw in values {
        if !raw.is_finite() {
            continue;
        }
        let v = raw / scale;
        n += 1;
        let delta = v - mean;
        mean += delta / (n as f64);
        let delta2 = v - mean;
        m2 += delta * delta2;
    }
    let var = if n >= 2 {
        m2 / ((n - 1) as f64)
    } else {
        f64::NAN
    };
    (n, mean, var)
}

/// Two-sample Welch's t-test returning the exact two-sided p-value.
///
/// Uses Welch-Satterthwaite degrees of freedom and the regularized incomplete
/// beta function $I_{\nu / (\nu + t^2)}(\nu / 2, 1 / 2)$. Non-finite values (`NaN`, `±Inf`)
/// are ignored; returns `None` if either group has fewer than 2 finite observations.
pub fn welch_ttest_pvalue(a: &[f64], b: &[f64]) -> Option<f64> {
    let scale = common_sample_scale(a, b);
    let (n1, mean1, var1) = finite_mean_and_var_scaled(a, scale);
    let (n2, mean2, var2) = finite_mean_and_var_scaled(b, scale);
    if n1 < 2 || n2 < 2 {
        return None;
    }
    if !mean1.is_finite() || !mean2.is_finite() || !var1.is_finite() || !var2.is_finite() {
        return None;
    }

    let v1 = (var1 / (n1 as f64)).max(0.0);
    let v2 = (var2 / (n2 as f64)).max(0.0);
    let se2 = v1 + v2;
    let diff = (mean1 - mean2).abs();

    if se2 <= 0.0 {
        // Both groups are constant: identical means => p = 1.0, distinct means => p = 0.0.
        return Some(if diff == 0.0 { 1.0 } else { 0.0 });
    }
    if diff == 0.0 {
        return Some(1.0);
    }

    // Normalize by se2 to avoid overflow/underflow in v1^2, v2^2, se2^2, and diff^2.
    let t = diff / se2.sqrt();
    let t2 = t * t;
    let r1 = v1 / se2;
    let r2 = v2 / se2;
    let df_denom = (r1 * r1) / ((n1 - 1) as f64) + (r2 * r2) / ((n2 - 1) as f64);
    if !df_denom.is_finite() || df_denom <= 0.0 {
        return None;
    }
    let df = 1.0 / df_denom;
    if !df.is_finite() || df <= 0.0 {
        return None;
    }

    let denom = df + t2;
    if !denom.is_finite() {
        return Some(0.0);
    }
    let x = df / denom;
    let one_minus_x = t2 / denom;
    let p = regularized_incomplete_beta_pair(0.5 * df, 0.5, x, one_minus_x);
    p.is_finite().then(|| p.clamp(0.0, 1.0))
}

/// Exact binomial coefficient $\binom{n}{k}$ in `u128` for small sample sizes.
fn binom_u128(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    let mut res: u128 = 1;
    for i in 1..=k {
        res = res * ((n - k + i) as u128) / (i as u128);
    }
    res
}

/// Exact lower-tail CDF $P(U \le u_{\max})$ for untied Mann-Whitney U with sizes `(n1, n2)`.
fn mann_whitney_exact_cdf(n1: usize, n2: usize, u_max: usize) -> f64 {
    let m = n1.min(n2);
    let n = n1.max(n2);
    let total_pairs = m * n;
    let cap = u_max.min(total_pairs);
    let width = cap + 1;

    // dp[k * width + u] = number of k-element subsets of {1..=step} with U-statistic u.
    let mut dp = vec![0u128; (m + 1) * width];
    dp[0] = 1;

    for step in 1..=(m + n) {
        let k_hi = step.min(m);
        for k in (1..=k_hi).rev() {
            let shift = step - k;
            if shift > cap {
                continue;
            }
            let row_cur = k * width;
            let row_prev = (k - 1) * width;
            for u in shift..=cap {
                dp[row_cur + u] += dp[row_prev + (u - shift)];
            }
        }
    }

    let row_m = m * width;
    let favorable: u128 = dp[row_m..row_m + width].iter().copied().sum();
    let total = binom_u128(m + n, m);
    if total == 0 {
        return 1.0;
    }
    ((favorable as f64) / (total as f64)).clamp(0.0, 1.0)
}

/// Two-sided Mann-Whitney U (Wilcoxon rank-sum) test returning the p-value.
///
/// - Filters non-finite values (`NaN`, `±Inf`); returns `None` if either group is empty.
/// - For small untied samples (`n1 <= 20 && n2 <= 20`), evaluates the exact two-sided
///   p-value via dynamic programming.
/// - For tied or larger samples, evaluates the tie-corrected, continuity-corrected
///   asymptotic normal approximation using [`erfc_nonneg`].
pub fn mann_whitney_u_pvalue(a: &[f64], b: &[f64]) -> Option<f64> {
    let mut combined: Vec<(f64, bool)> = Vec::with_capacity(a.len() + b.len());
    combined.extend(
        a.iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(|v| (v, true)),
    );
    let n1 = combined.len();
    combined.extend(
        b.iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(|v| (v, false)),
    );
    let n2 = combined.len() - n1;
    if n1 == 0 || n2 == 0 {
        return None;
    }

    combined.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));

    let n_total = n1 + n2;
    let (mut u1_twice, mut b_below, mut tie_term) = (0u128, 0u128, 0u128);
    let mut has_ties = false;

    let mut idx = 0usize;
    while idx < n_total {
        let val = combined[idx].0;
        let mut end = idx + 1;
        while end < n_total && combined[end].0 == val {
            end += 1;
        }
        let count = end - idx;
        if count == n_total {
            return Some(1.0);
        }
        if count > 1 {
            has_ties = true;
            let t = count as u128;
            tie_term += t * (t * t - 1);
        }
        let count_a = combined[idx..end].iter().filter(|&&(_, is_a)| is_a).count() as u128;
        let count_b = (count as u128) - count_a;
        u1_twice += count_a * (2 * b_below + count_b);
        b_below += count_b;
        idx = end;
    }

    let n1_128 = n1 as u128;
    let n2_128 = n2 as u128;
    let max_u_twice = 2 * n1_128 * n2_128;
    let u2_twice = max_u_twice.saturating_sub(u1_twice);

    if !has_ties && n1 <= MWU_EXACT_MAX_N && n2 <= MWU_EXACT_MAX_N {
        let u_int = (u1_twice.min(u2_twice) / 2) as usize;
        let cdf = mann_whitney_exact_cdf(n1, n2, u_int);
        return Some((2.0 * cdf).clamp(0.0, 1.0));
    }

    if n_total <= 1 {
        return Some(1.0);
    }

    let n128 = n_total as u128;
    let total_cube = n128 * (n128 * n128 - 1);
    let var_num = total_cube.saturating_sub(tie_term);
    if var_num == 0 {
        return Some(1.0);
    }

    let nf = n_total as f64;
    let max_u = (n1 as f64) * (n2 as f64);
    let var_u = (max_u / 12.0) * ((var_num as f64) / (nf * (nf - 1.0)));
    if !var_u.is_finite() || var_u <= 0.0 {
        return Some(1.0);
    }

    let sigma_u = var_u.sqrt();
    let mean_u_twice = n1_128 * n2_128;
    let diff = 0.5 * (u1_twice.abs_diff(mean_u_twice) as f64);
    // Apply 0.5 continuity correction toward the mean.
    let z = ((diff - 0.5).max(0.0)) / sigma_u;
    let p = erfc_nonneg(z / SQRT_2);
    p.is_finite().then(|| p.clamp(0.0, 1.0))
}

// ============================================================================
// P-Value Formatting
