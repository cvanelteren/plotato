use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec};
use crate::stat_plots::norm_ppf;
use crate::ternary::is_dark_theme;
use plotato_style::{Color, FontWeight, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

// ===========================================================================

/// Log-gamma function $\ln \Gamma(z)$ via the 9-term Lanczos approximation
/// ($g = 7$, accuracy $\approx 2 \times 10^{-15}$), with reflection for $z < 0.5$.
pub(crate) fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let sin_pi_z = (PI * z).sin().abs();
        return if sin_pi_z == 0.0 {
            f64::INFINITY
        } else {
            PI.ln() - sin_pi_z.ln() - ln_gamma(1.0 - z)
        };
    }
    let zm1 = z - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + sum.ln()
}

/// Regularized upper incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a)$
/// for $a > 0, x \ge 0$.
///
/// Uses the power-series complement for $x < a + 1$ and Lentz's modified continued
/// fraction for $x \ge a + 1$, preserving accuracy into extreme upper tails.
pub(crate) fn regularized_upper_gamma(a: f64, x: f64) -> f64 {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    let log_prefactor = -x + a * x.ln() - ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..500 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * log_prefactor.exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        const FPMIN: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=500 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        (log_prefactor.exp() * h).clamp(0.0, 1.0)
    }
}

/// Upper-tail survival probability $P(\chi^2_{\mathrm{df}} \ge x) = Q(\mathrm{df}/2, x/2)$.
pub(super) fn chi2_survival(chi2: f64, df: usize) -> f64 {
    if df == 0 || !chi2.is_finite() {
        return f64::NAN;
    }
    if chi2 <= 0.0 {
        return 1.0;
    }
    regularized_upper_gamma(0.5 * (df as f64), 0.5 * chi2)
}

/// Solve `a * x = b` in place via Gaussian elimination with partial pivoting, storing `x` in `b`.
pub(super) fn gaussian_solve<R: AsMut<[f64]>>(
    a: &mut [R],
    b: &mut [f64],
    rel_tol: f64,
) -> Option<()> {
    let n = b.len();
    if n == 0 || a.len() != n || a.iter_mut().any(|row| row.as_mut().len() != n) {
        return None;
    }
    let mut norm = 0.0_f64;
    for row in a.iter_mut() {
        let mut row_sum = 0.0_f64;
        for &val in row.as_mut().iter() {
            if !val.is_finite() {
                return None;
            }
            row_sum += val.abs();
        }
        norm = norm.max(row_sum);
    }
    if !norm.is_finite() || norm == 0.0 {
        return None;
    }
    let pivot_tol = norm * rel_tol;
    for col in 0..n {
        let (mut pivot_row, mut max_abs) = (col, a[col].as_mut()[col].abs());
        for (row, a_row) in a.iter_mut().enumerate().skip(col + 1) {
            let v = a_row.as_mut()[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= pivot_tol {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let pivot = a[col].as_mut()[col];
        for row in (col + 1)..n {
            let factor = a[row].as_mut()[col] / pivot;
            a[row].as_mut()[col] = 0.0;
            for k in (col + 1)..n {
                let ak = a[col].as_mut()[k];
                a[row].as_mut()[k] -= factor * ak;
            }
            b[row] -= factor * b[col];
        }
    }
    for row in (0..n).rev() {
        let mut rhs = b[row];
        for (col, &bv) in b.iter().enumerate().take(n).skip(row + 1) {
            rhs -= a[row].as_mut()[col] * bv;
        }
        let val = rhs / a[row].as_mut()[row];
        if !val.is_finite() {
            return None;
        }
        b[row] = val;
    }
    Some(())
}

/// Solve a small dense linear system `a * x = b` via Gaussian elimination with partial pivoting.
#[cfg(test)]
pub(super) fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    gaussian_solve(&mut a, &mut b, 1e-11).map(|()| b)
}

/// Symmetric Jacobi eigendecomposition fallback for rank-deficient Mantel-Cox covariance matrices.
///
/// Computes `(u^T V^+ u, effective_rank)` for symmetric positive semidefinite `v`.
pub(super) fn quadratic_form_pinv(v_in: &[Vec<f64>], u: &[f64]) -> Option<(f64, usize)> {
    let n = u.len();
    if n == 0 || v_in.len() != n || v_in.iter().any(|row| row.len() != n) {
        return None;
    }
    let mut norm = 0.0_f64;
    for &val in v_in.iter().flat_map(|r| r.iter()) {
        if !val.is_finite() {
            return None;
        }
        norm = norm.max(val.abs());
    }
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let off_tol = 1e-14 * norm;

    let mut a = v_in.to_vec();
    let mut q = vec![vec![0.0; n]; n];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _ in 0..(64 * n * n) {
        let (mut p, mut r, mut max_off) = (0, 0, 0.0_f64);
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                if val.abs() > max_off {
                    max_off = val.abs();
                    p = i;
                    r = j;
                }
            }
        }
        if max_off <= off_tol {
            break;
        }
        let (app, arr, apr) = (a[p][p], a[r][r], a[p][r]);
        let tau = (arr - app) / (2.0 * apr);
        let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apr;
        a[r][r] = arr + t * apr;
        a[p][r] = 0.0;
        a[r][p] = 0.0;

        for k in 0..n {
            if k != p && k != r {
                let (akp, akr) = (a[k][p], a[k][r]);
                a[k][p] = c * akp - s * akr;
                a[p][k] = a[k][p];
                a[k][r] = s * akp + c * akr;
                a[r][k] = a[k][r];
            }
        }
        for q_row in &mut q {
            let (qkp, qkr) = (q_row[p], q_row[r]);
            q_row[p] = c * qkp - s * qkr;
            q_row[r] = s * qkp + c * qkr;
        }
    }

    let max_eig = (0..n).map(|i| a[i][i]).fold(0.0_f64, f64::max);
    if !max_eig.is_finite() || max_eig <= 1e-14 * norm {
        return None;
    }
    let tol = max_eig * 1e-11;
    let (mut chi2, mut rank) = (0.0, 0usize);
    for i in 0..n {
        if a[i][i] > tol {
            let proj: f64 = (0..n).map(|k| q[k][i] * u[k]).sum();
            chi2 += (proj * proj) / a[i][i];
            rank += 1;
        }
    }
    (rank > 0 && chi2.is_finite()).then(|| (chi2.max(0.0), rank))
}

pub(super) fn make_badge_annotation(
    text: String,
    pos_frac: (f64, f64),
    align: TextAlign,
    valign: TextVAlign,
    font_size: f64,
    ax: &AxesSpec,
    theme: &Theme,
) -> AnnotationSpec {
    let bg = if is_dark_theme(theme) {
        ax.config
            .facecolor
            .unwrap_or(theme.axes_facecolor)
            .with_alpha(0.88)
    } else {
        Color::WHITE.with_alpha(0.90)
    };
    AnnotationSpec {
        text,
        x: pos_frac.0,
        y: pos_frac.1,
        color: Some(theme.label_color),
        font_size: Some(font_size),
        align,
        valign,
        font_weight: FontWeight::Normal,
        linespacing: Some(1.25),
        in_axes_fraction: true,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(bg),
        bbox_edgecolor: Some(theme.axes_edgecolor.with_alpha(0.35)),
        bbox_pad: 3.5,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    }
}

/// Expand a `(times, y1, y2)` step schedule into explicit post-step polygon coordinates
/// so [`SeriesSpec::FillBetween`] renders exact stair-step bands across all backends.
///
/// Stops cleanly at the first non-finite bound (such as undefined terminal CI when
/// `S(t) = 0`), extending the last defined interval horizontally to the transition
/// time without emitting any `NaN` polygon vertices.
pub(super) fn expand_post_step_band(
    x: &[f64],
    y1: &[f64],
    y2: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut ox = Vec::with_capacity(2 * n - 1);
    let mut oy1 = Vec::with_capacity(2 * n - 1);
    let mut oy2 = Vec::with_capacity(2 * n - 1);
    for i in 0..n {
        if !x[i].is_finite() || !y1[i].is_finite() || !y2[i].is_finite() {
            break;
        }
        ox.push(x[i]);
        oy1.push(y1[i]);
        oy2.push(y2[i]);
        if i + 1 < n && x[i + 1].is_finite() {
            ox.push(x[i + 1]);
            oy1.push(y1[i]);
            oy2.push(y2[i]);
        }
    }
    (ox, oy1, oy2)
}

// ===========================================================================
// 1. Kaplan-Meier Survival Analysis
// ===========================================================================

/// Kaplan-Meier product-limit survival curve estimate with Greenwood log-log
/// confidence intervals, censoring locations, and median survival time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KmCurve {
    pub times: Vec<f64>,
    pub survival: Vec<f64>,
    pub ci_low: Vec<f64>,
    pub ci_high: Vec<f64>,
    pub censored_times: Vec<f64>,
    pub censored_survival: Vec<f64>,
    pub median_survival: Option<f64>,
}

/// Compute the exact Kaplan-Meier product-limit survival curve and pointwise
/// Greenwood complementary log-log $(1 - \alpha_{\mathrm{ci}})$ confidence intervals.
///
/// - Non-finite times (`NaN`, `Inf`) are ignored; negative times return [`CoreError::InvalidSpec`].
/// - Tied events and censorings at the same time $t_i$ follow the standard convention
///   that events occur immediately prior to censorings (both remain in the risk set $n_i$).
/// - Confidence intervals use the Kalbfleisch-Prentice log-log transformation
///   $S(t)^{\exp(\pm z_{1-\alpha/2} \sqrt{G(t)} / |\ln S(t)|)}$ clamped to $[0, 1]$.
/// - `median_survival` is the smallest time $t$ where $\hat{S}(t) \le 0.5$ (`None` if
///   the curve never reaches $0.5$).
pub fn kaplan_meier_estimate(
    times: &[f64],
    events: &[bool],
    alpha_ci: f64,
) -> Result<KmCurve, CoreError> {
    if times.len() != events.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "kaplan_meier_estimate: times length ({}) != events length ({})",
            times.len(),
            events.len()
        )));
    }
    if !alpha_ci.is_finite() || alpha_ci <= 0.0 || alpha_ci >= 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "kaplan_meier_estimate: alpha_ci must be finite and in (0, 1), got {alpha_ci}"
        )));
    }

    let mut obs: Vec<(f64, bool)> = Vec::with_capacity(times.len());
    for (&t, &e) in times.iter().zip(events.iter()) {
        if !t.is_finite() {
            continue;
        }
        if t < 0.0 {
            return Err(CoreError::InvalidSpec(format!(
                "kaplan_meier_estimate: survival time must be non-negative, got {t}"
            )));
        }
        obs.push((t, e));
    }
    if obs.is_empty() {
        return Err(CoreError::InvalidSpec(
            "kaplan_meier_estimate: at least one finite observation is required".to_string(),
        ));
    }

    obs.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Use lower-tail Acklam branch directly to avoid catastrophic cancellation in 1 - alpha/2.
    let z = -norm_ppf(0.5 * alpha_ci);
    let mut curve_times = Vec::with_capacity(obs.len() + 1);
    let mut survival = Vec::with_capacity(obs.len() + 1);
    let mut ci_low = Vec::with_capacity(obs.len() + 1);
    let mut ci_high = Vec::with_capacity(obs.len() + 1);
    let mut censored_times = Vec::new();
    let mut censored_survival = Vec::new();

    if obs[0].0 > 0.0 {
        curve_times.push(0.0);
        survival.push(1.0);
        ci_low.push(1.0);
        ci_high.push(1.0);
    }

    let mut n_at_risk = obs.len();
    let mut s = 1.0_f64;
    let mut greenwood_sum = 0.0_f64;
    let mut last_defined_ci_high = 1.0_f64;
    let mut median_survival: Option<f64> = None;

    let mut idx = 0;
    while idx < obs.len() {
        let t = obs[idx].0;
        let mut d = 0usize;
        let mut c = 0usize;
        while idx < obs.len() && obs[idx].0 == t {
            if obs[idx].1 {
                d += 1;
            } else {
                c += 1;
            }
            idx += 1;
        }

        if d > 0 && n_at_risk > 0 {
            let n_f = n_at_risk as f64;
            let d_f = d as f64;
            if d < n_at_risk {
                s *= (n_at_risk - d) as f64 / n_f;
                greenwood_sum += d_f / (n_f * ((n_at_risk - d) as f64));
            } else {
                s = 0.0;
            }
            s = s.clamp(0.0, 1.0);
        }

        let (lo, hi) = if s <= 0.0 {
            // Carry forward last defined upper CI bound at terminal S(t) = 0 so the band
            // does not pinch discontinuously to [0.0, 0.0].
            (0.0, last_defined_ci_high)
        } else if s >= 1.0 || greenwood_sum <= 0.0 || s.ln().abs() <= 1e-15 {
            let v = s.clamp(0.0, 1.0);
            last_defined_ci_high = v;
            (v, v)
        } else {
            let step = (z * greenwood_sum.sqrt() / s.ln().abs()).min(700.0);
            let lo_val = s.powf(step.exp()).clamp(0.0, 1.0);
            let hi_val = s.powf((-step).exp()).clamp(0.0, 1.0).max(s);
            last_defined_ci_high = hi_val;
            (lo_val.min(s), hi_val)
        };

        curve_times.push(t);
        survival.push(s);
        ci_low.push(lo);
        ci_high.push(hi);

        if median_survival.is_none() && s <= 0.5 + 1e-12 {
            median_survival = Some(t);
        }

        for _ in 0..c {
            censored_times.push(t);
            censored_survival.push(s);
        }

        n_at_risk = n_at_risk.saturating_sub(d + c);
    }

    Ok(KmCurve {
        times: curve_times,
        survival,
        ci_low,
        ci_high,
        censored_times,
        censored_survival,
        median_survival,
    })
}
