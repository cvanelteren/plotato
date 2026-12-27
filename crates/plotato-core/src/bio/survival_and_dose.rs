//! Publication-grade biostatistics and pharmacology plotting primitives in pure Rust.
//!
//! All primitives emit standard [`SeriesSpec`], [`crate::spec::PatchSpec`], and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst, and interactive HTML
//! render identically:
//! - **Kaplan-Meier survival analysis** ([`kaplan_meier_estimate`], [`log_rank_test`],
//!   [`number_at_risk`], [`apply_kaplan_meier`], [`apply_risk_table`]): exact
//!   product-limit estimator with Greenwood log-log transformed confidence intervals,
//!   exact $k$-sample Mantel-Cox log-rank test with regularized upper incomplete
//!   gamma $p$-value, post-step survival curves and CI bands, `+` censoring tick
//!   markers, median survival drop lines, log-rank $p$-value badge, and aligned
//!   number-at-risk table panel.
//! - **4-Parameter Logistic (4PL / Hill) dose-response** ([`fit_4pl_hill`],
//!   [`apply_dose_response`]): multi-start damped Gauss-Newton / Levenberg-Marquardt
//!   optimizer in $\log_{10}$-dose space, replicate scatter and mean/error-bar
//!   summaries on a $\log_{10}$ axis, smooth fitted 4PL curves, dashed $\text{IC}_{50}$
//!   drop lines, and summary badge.

use super::clinical_and_struct::{
    bio_clean_nonneg, bio_clean_pos, bio_no_spines, bio_push_hline, bio_push_line,
    bio_push_scatter, bio_push_text, bio_validate_pos,
};
use crate::CoreError;
use crate::scale::ScaleKind;
use crate::spec::{AnnotationSpec, AxesSpec, SeriesSpec, StepMode};
use crate::stat_plots::norm_ppf;
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::{LN_10, PI};

// ===========================================================================
// Special Functions (Pure-Rust Incomplete Gamma & Chi-Square Survival)
// ===========================================================================

/// Log-gamma function $\ln \Gamma(z)$ via the 9-term Lanczos approximation
/// ($g = 7$, accuracy $\approx 2 \times 10^{-15}$), with reflection for $z < 0.5$.
pub(super) fn ln_gamma(z: f64) -> f64 {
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
pub(super) fn regularized_upper_gamma(a: f64, x: f64) -> f64 {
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
fn chi2_survival(chi2: f64, df: usize) -> f64 {
    if df == 0 || !chi2.is_finite() {
        return f64::NAN;
    }
    if chi2 <= 0.0 {
        return 1.0;
    }
    regularized_upper_gamma(0.5 * (df as f64), 0.5 * chi2)
}

/// Solve `a * x = b` in place via Gaussian elimination with partial pivoting, storing `x` in `b`.
fn gaussian_solve<R: AsMut<[f64]>>(a: &mut [R], b: &mut [f64], rel_tol: f64) -> Option<()> {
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
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    gaussian_solve(&mut a, &mut b, 1e-11).map(|()| b)
}

/// Symmetric Jacobi eigendecomposition fallback for rank-deficient Mantel-Cox covariance matrices.
///
/// Computes `(u^T V^+ u, effective_rank)` for symmetric positive semidefinite `v`.
fn quadratic_form_pinv(v_in: &[Vec<f64>], u: &[f64]) -> Option<(f64, usize)> {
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

fn make_badge_annotation(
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
    }
}

/// Expand a `(times, y1, y2)` step schedule into explicit post-step polygon coordinates
/// so [`SeriesSpec::FillBetween`] renders exact stair-step bands across all backends.
///
/// Stops cleanly at the first non-finite bound (such as undefined terminal CI when
/// `S(t) = 0`), extending the last defined interval horizontally to the transition
/// time without emitting any `NaN` polygon vertices.
fn expand_post_step_band(x: &[f64], y1: &[f64], y2: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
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

/// Exact $k$-sample Mantel-Cox log-rank test comparing survival distributions across groups.
///
/// Returns `Some((chi2_statistic, p_value))` with $\mathrm{df} = k - 1$ (or effective
/// covariance rank if a stratum is degenerate), where $p = Q(\mathrm{df}/2, \chi^2/2)$
/// is evaluated via the regularized upper incomplete gamma function. Returns `None` if
/// fewer than 2 non-empty valid groups are supplied, slice lengths mismatch, any finite
/// time is negative, or there are no events with positive variance.
pub fn log_rank_test(groups: &[(&[f64], &[bool])]) -> Option<(f64, f64)> {
    let k = groups.len();
    if k < 2 {
        return None;
    }

    let mut obs: Vec<(f64, bool, usize)> = Vec::new();
    let mut n_risk = vec![0usize; k];
    for (g, &(times, events)) in groups.iter().enumerate() {
        if times.len() != events.len() {
            return None;
        }
        for (&t, &e) in times.iter().zip(events.iter()) {
            if !t.is_finite() {
                continue;
            }
            if t < 0.0 {
                return None;
            }
            obs.push((t, e, g));
            n_risk[g] += 1;
        }
    }

    let active_groups = n_risk.iter().filter(|&&n| n > 0).count();
    if active_groups < 2 || obs.is_empty() {
        return None;
    }

    obs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut u = vec![0.0_f64; k];
    let mut v = vec![vec![0.0_f64; k]; k];
    let mut d_group = vec![0usize; k];
    let mut c_group = vec![0usize; k];
    let mut total_events = 0usize;

    let mut idx = 0;
    while idx < obs.len() {
        let t = obs[idx].0;
        d_group.fill(0);
        c_group.fill(0);
        while idx < obs.len() && obs[idx].0 == t {
            let (_, ev, g) = obs[idx];
            if ev {
                d_group[g] += 1;
            } else {
                c_group[g] += 1;
            }
            idx += 1;
        }

        let d_tot: usize = d_group.iter().sum();
        let n_tot: usize = n_risk.iter().sum();
        if d_tot > 0 && n_tot > 0 {
            total_events += d_tot;
            let n_tot_f = n_tot as f64;
            let d_tot_f = d_tot as f64;

            for g in 0..k {
                let p_g = (n_risk[g] as f64) / n_tot_f;
                u[g] += (d_group[g] as f64) - d_tot_f * p_g;
            }

            if n_tot > 1 {
                let factor = d_tot_f * ((n_tot - d_tot) as f64) / ((n_tot - 1) as f64);
                for g in 0..k {
                    let p_g = (n_risk[g] as f64) / n_tot_f;
                    v[g][g] += factor * p_g * (1.0 - p_g);
                    for h in (g + 1)..k {
                        let p_h = (n_risk[h] as f64) / n_tot_f;
                        let cov = -factor * p_g * p_h;
                        v[g][h] += cov;
                        v[h][g] += cov;
                    }
                }
            }
        }

        for g in 0..k {
            n_risk[g] = n_risk[g].saturating_sub(d_group[g] + c_group[g]);
        }
    }

    if total_events == 0 {
        return None;
    }

    let (chi2, df) = if k == 2 {
        let var = v[0][0];
        if !var.is_finite() || var <= 1e-15 {
            return None;
        }
        ((u[0] * u[0]) / var, 1usize)
    } else {
        // Route k >= 3 directly through symmetric Jacobi pseudoinverse so rank-deficient
        // covariance matrices (e.g. empty or pre-censored strata) always use exact rank
        // and remain strictly invariant under group permutations.
        quadratic_form_pinv(&v, &u)?
    };

    if !chi2.is_finite() || df == 0 {
        return None;
    }
    let pval = chi2_survival(chi2, df);
    if !pval.is_finite() {
        return None;
    }
    Some((chi2, pval))
}

/// Count the number of subjects still at risk (`time >= eval_time`) at each evaluation time.
///
/// Non-finite observation times are excluded; non-finite evaluation times yield `0`.
pub fn number_at_risk(times: &[f64], eval_times: &[f64]) -> Vec<usize> {
    let mut sorted: Vec<f64> = times.iter().copied().filter(|t| t.is_finite()).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let total = sorted.len();

    eval_times
        .iter()
        .map(|&t| {
            if !t.is_finite() {
                0
            } else {
                let before = sorted.partition_point(|&x| x < t);
                total - before
            }
        })
        .collect()
}

/// Input cohort for [`apply_kaplan_meier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KmGroupInput {
    pub label: String,
    pub times: Vec<f64>,
    pub events: Vec<bool>,
    pub color: Option<Color>,
}

impl KmGroupInput {
    /// Construct a survival group with automatic theme color assignment.
    pub fn new(label: impl Into<String>, times: Vec<f64>, events: Vec<bool>) -> Self {
        Self {
            label: label.into(),
            times,
            events,
            color: None,
        }
    }

    /// Override the stroke/band color for this survival group.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }
}

/// Visual and statistical configuration for [`apply_kaplan_meier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KmConfig {
    /// Significance level for pointwise Greenwood log-log CI (default `0.05` for 95% CI).
    pub alpha_ci: f64,
    /// Draw post-step shaded confidence bands (default `true`).
    pub show_ci: bool,
    /// Confidence band opacity in `[0.0, 1.0]` (default `0.18`).
    pub ci_alpha: f32,
    /// Draw `+` censoring tick markers along each survival curve (default `true`).
    pub show_censors: bool,
    /// Marker area in `pt^2` for `+` censoring ticks (default `28.0`).
    pub censor_size: f64,
    /// Draw dashed median survival drop lines from $S(t) = 0.5$ to the time axis (default `true`).
    pub show_median: bool,
    /// Draw Mantel-Cox log-rank $p$-value badge when 2 or more groups are plotted (default `true`).
    pub show_pvalue: bool,
    /// Survival step-curve linewidth in pt (default `2.0`).
    pub linewidth: f64,
    /// Font size in pt for the log-rank $p$-value badge (default `8.5`).
    pub fontsize: f64,
    /// Optional base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for KmConfig {
    fn default() -> Self {
        Self {
            alpha_ci: 0.05,
            show_ci: true,
            ci_alpha: 0.18,
            show_censors: true,
            censor_size: 28.0,
            show_median: true,
            show_pvalue: true,
            linewidth: 2.0,
            fontsize: 8.5,
            zorder: None,
        }
    }
}

/// Summary statistics and resolved colors returned by [`apply_kaplan_meier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KmSummary {
    pub curves: Vec<KmCurve>,
    pub log_rank_chi2: Option<f64>,
    pub log_rank_pvalue: Option<f64>,
    pub group_colors: Vec<Color>,
}

fn format_pvalue_badge(chi2: f64, pval: f64) -> String {
    if pval < 1e-4 {
        format!("Log-rank $p$ < 0.0001\n$\\chi^2$ = {chi2:.2}")
    } else if pval < 0.01 {
        format!("Log-rank $p$ = {pval:.4}\n$\\chi^2$ = {chi2:.2}")
    } else {
        format!("Log-rank $p$ = {pval:.3}\n$\\chi^2$ = {chi2:.2}")
    }
}

/// Emit Kaplan-Meier survival curves, post-step Greenwood confidence bands, `+` censoring
/// ticks, optional median survival drop lines, and an optional log-rank $p$-value badge
/// into `ax`.
pub fn apply_kaplan_meier(
    ax: &mut AxesSpec,
    groups: &[KmGroupInput],
    cfg: &KmConfig,
    theme: &Theme,
) -> Result<KmSummary, CoreError> {
    if groups.is_empty() {
        return Err(CoreError::InvalidSpec(
            "apply_kaplan_meier: at least one survival group is required".to_string(),
        ));
    }
    bio_validate_pos("apply_kaplan_meier", "linewidth", cfg.linewidth)?;
    bio_validate_pos("apply_kaplan_meier", "censor_size", cfg.censor_size)?;

    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();
    let z_base = cfg.zorder.unwrap_or(4);
    let ci_alpha = if cfg.ci_alpha.is_finite() {
        cfg.ci_alpha.clamp(0.0, 1.0)
    } else {
        0.18
    };
    let fontsize = bio_clean_pos(cfg.fontsize, 8.5);

    let mut curves = Vec::with_capacity(groups.len());
    let mut group_colors = Vec::with_capacity(groups.len());
    let mut max_time = 0.0_f64;
    let mut max_median: Option<f64> = None;

    for (i, grp) in groups.iter().enumerate() {
        let curve = kaplan_meier_estimate(&grp.times, &grp.events, cfg.alpha_ci)?;
        if let Some(&last_t) = curve.times.last()
            && last_t.is_finite()
        {
            max_time = max_time.max(last_t);
        }
        if let Some(med) = curve.median_survival {
            max_median = Some(max_median.map_or(med, |cur| cur.max(med)));
        }
        group_colors.push(grp.color.unwrap_or_else(|| cycle.color_at(i)));
        curves.push(curve);
    }

    // 1. Optional shared horizontal reference segment at S(t) = 0.5 up to the largest median.
    if cfg.show_median
        && let Some(med_hi) = max_median
    {
        bio_push_line(
            ax,
            vec![0.0, med_hi],
            vec![0.5, 0.5],
            theme.axes_edgecolor,
            0.9,
            LineStyle::Dashed,
            0.50,
            None,
            StepMode::None,
            z_base + 1,
        );
    }

    // 2. Per-group CI band, median drop line, survival step curve, and censoring ticks.
    for (i, (grp, curve)) in groups.iter().zip(curves.iter()).enumerate() {
        let color = group_colors[i];

        if cfg.show_ci && curve.times.len() >= 2 {
            let (bx, blo, bhi) = expand_post_step_band(&curve.times, &curve.ci_low, &curve.ci_high);
            if bx.len() >= 2 {
                ax.series.push(SeriesSpec::FillBetween {
                    x: bx,
                    y1: blo,
                    y2: bhi,
                    color,
                    alpha: ci_alpha,
                    edgecolor: None,
                    edgewidth: 0.0,
                    label: None,
                    hatch: HatchPattern::None,
                    zorder: z_base,
                });
            }
        }

        if cfg.show_median
            && let Some(med) = curve.median_survival
        {
            bio_push_line(
                ax,
                vec![med, med],
                vec![0.5, 0.0],
                color,
                1.0,
                LineStyle::Dashed,
                0.72,
                None,
                StepMode::None,
                z_base + 1,
            );
        }

        let lbl = (!grp.label.trim().is_empty()).then(|| grp.label.clone());
        bio_push_line(
            ax,
            curve.times.clone(),
            curve.survival.clone(),
            color,
            cfg.linewidth,
            LineStyle::Solid,
            1.0,
            lbl,
            StepMode::Post,
            z_base + 2,
        );

        if cfg.show_censors && !curve.censored_times.is_empty() {
            bio_push_scatter(
                ax,
                curve.censored_times.clone(),
                curve.censored_survival.clone(),
                cfg.censor_size,
                color,
                MarkerShape::Plus,
                Some(color),
                (cfg.linewidth * 0.75).max(1.0),
                1.0,
                None,
                z_base + 4,
            );
        }
    }

    // 3. Log-rank test & badge when >= 2 groups.
    let (log_rank_chi2, log_rank_pvalue) = if groups.len() >= 2 {
        let group_slices: Vec<(&[f64], &[bool])> = groups
            .iter()
            .map(|g| (g.times.as_slice(), g.events.as_slice()))
            .collect();
        match log_rank_test(&group_slices) {
            Some((chi2, pval)) => {
                if cfg.show_pvalue {
                    let badge = format_pvalue_badge(chi2, pval);
                    ax.annotations.push(make_badge_annotation(
                        badge,
                        (0.04, 0.06),
                        TextAlign::Left,
                        TextVAlign::Bottom,
                        fontsize,
                        ax,
                        theme,
                    ));
                }
                (Some(chi2), Some(pval))
            }
            None => (None, None),
        }
    } else {
        (None, None)
    };

    // 4. Clean axis defaults without overwriting caller overrides.
    ax.config.ylim.get_or_insert((-0.02, 1.04));
    if max_time > 0.0 {
        ax.config.xlim.get_or_insert((0.0, max_time * 1.04));
    }
    ax.config
        .xlabel
        .get_or_insert_with(|| "Time ($t$)".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Survival probability ($S(t)$)".to_string());

    Ok(KmSummary {
        curves,
        log_rank_chi2,
        log_rank_pvalue,
        group_colors,
    })
}

/// Populate a clean aligned bottom risk-table panel matching the Kaplan-Meier time axis.
///
/// Each cohort is drawn as a horizontal row ordered top-to-bottom (`group_names[0]` at
/// the top row), with centered at-risk counts positioned at each finite `eval_times`
/// coordinate and tinted with the corresponding cohort color.
pub fn apply_risk_table(
    ax: &mut AxesSpec,
    group_names: &[String],
    eval_times: &[f64],
    counts: &[Vec<usize>],
    colors: &[Color],
    theme: &Theme,
) {
    let n_rows = group_names.len().min(counts.len());
    if n_rows == 0 || eval_times.is_empty() {
        return;
    }

    let (min_t, max_t) = eval_times
        .iter()
        .copied()
        .filter(|t| t.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
            (lo.min(t), hi.max(t))
        });
    if !min_t.is_finite() || !max_t.is_finite() {
        return;
    }

    let font_size = theme.tick_label_size.max(7.5);
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();

    for (row_idx, row_counts) in counts.iter().take(n_rows).enumerate() {
        let y_row = (n_rows - 1 - row_idx) as f64;
        let row_color = colors
            .get(row_idx)
            .copied()
            .unwrap_or_else(|| cycle.color_at(row_idx));
        for (col_idx, &t) in eval_times.iter().enumerate() {
            if !t.is_finite() {
                continue;
            }
            if let Some(&n_at_risk) = row_counts.get(col_idx) {
                bio_push_text(
                    ax,
                    n_at_risk.to_string(),
                    t,
                    y_row,
                    row_color,
                    font_size,
                    TextAlign::Center,
                    TextVAlign::Center,
                    FontWeight::Medium,
                    0.0,
                );
            }
        }
    }

    // Subtle top rule separating the risk table from the main KM panel.
    bio_push_hline(
        ax,
        (n_rows as f64) - 0.45,
        theme.axes_edgecolor,
        0.6,
        LineStyle::Solid,
        0.25,
        1,
    );

    ax.config.ylim = Some((-0.6, (n_rows as f64) - 0.4));
    if ax.config.xlim.is_none() {
        if min_t >= 0.0 && max_t > 0.0 {
            ax.config.xlim = Some((0.0, max_t * 1.04));
        } else if (max_t - min_t).abs() > 1e-12 {
            let pad = 0.04 * (max_t - min_t);
            ax.config.xlim = Some((min_t - pad, max_t + pad));
        }
    }
    ax.config.yticks = Some((0..n_rows).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(group_names.iter().take(n_rows).rev().cloned().collect());
    ax.config.xticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    ax.config.xtick_len_pt = Some(0.0);
    ax.config.ytick_len_pt = Some(0.0);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.minor_ticks_x = Some(false);
    ax.config.minor_ticks_y = Some(false);
    ax.config.spines = Some(bio_no_spines());
    if ax.config.ltitle.is_none() && ax.config.title.is_none() {
        ax.config.ltitle = Some("Number at risk".to_string());
    }
}

// ===========================================================================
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
fn eval_4pl_log10(u: f64, bottom: f64, top: f64, u0: f64, hill_slope: f64) -> f64 {
    bottom + (top - bottom) * logistic_sig(hill_slope * (u - u0) * LN_10)
}

/// Aggregate sorted `(log10_dose, response)` pairs by matching dose levels (within `1e-7`
/// in log10 space) to compute `(mean_u, mean_y, sd_y, count)` for initialization and error bars.
fn aggregate_dose_levels(pairs: &[(f64, f64)]) -> Vec<(f64, f64, f64, usize)> {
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
fn run_lm_4pl(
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

/// Input dose-response dataset for [`apply_dose_response`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseCurveInput {
    pub label: String,
    pub doses: Vec<f64>,
    pub responses: Vec<f64>,
    pub color: Option<Color>,
    pub marker: Option<MarkerShape>,
}

impl DoseCurveInput {
    /// Construct a dose-response curve with automatic theme color and marker assignment.
    pub fn new(label: impl Into<String>, doses: Vec<f64>, responses: Vec<f64>) -> Self {
        Self {
            label: label.into(),
            doses,
            responses,
            color: None,
            marker: None,
        }
    }

    /// Override the stroke and marker color for this compound / condition.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Override the marker shape for replicate and mean points.
    pub fn with_marker(mut self, marker: MarkerShape) -> Self {
        self.marker = Some(marker);
        self
    }
}

/// Visual and fitting configuration for [`apply_dose_response`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseResponseConfig {
    /// Number of evenly spaced points (in $\log_{10}$-dose space) along each fitted 4PL curve (default `200`).
    pub curve_points: usize,
    /// Show individual replicate measurements as translucent scatter markers (default `true`).
    pub show_replicates: bool,
    /// Show dose-aggregated mean and error bars (default `true`).
    pub show_errorbars: bool,
    /// Use SEM (`SD / sqrt(n)`) instead of sample SD for dose error bars (default `false` -> SD).
    pub use_sem: bool,
    /// Draw dashed $\text{IC}_{50}$ drop lines to the axes (default `true`).
    pub show_ic50_lines: bool,
    /// Show an axes-fraction annotation badge summarizing $\text{IC}_{50}$, Hill slope, and $R^2$ (default `true`).
    pub show_ic50_badge: bool,
    /// Optional concentration unit shown in the default x-axis label and $\text{IC}_{50}$ badge (e.g. `Some("nM")`).
    pub dose_unit: Option<String>,
    /// Fitted curve linewidth in pt (default `2.0`).
    pub linewidth: f64,
    /// Marker area in `pt^2` for individual replicate scatter points (default `18.0`).
    pub replicate_size: f64,
    /// Marker diameter in pt for dose-mean error bar markers (default `5.0`).
    pub mean_marker_size: f64,
    /// Error-bar cap width in pt (default `3.0`).
    pub capsize: f64,
    /// Font size in pt for the $\text{IC}_{50}$ summary badge (default `8.0`).
    pub fontsize: f64,
    /// Optional base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for DoseResponseConfig {
    fn default() -> Self {
        Self {
            curve_points: 200,
            show_replicates: true,
            show_errorbars: true,
            use_sem: false,
            show_ic50_lines: true,
            show_ic50_badge: true,
            dose_unit: None,
            linewidth: 2.0,
            replicate_size: 18.0,
            mean_marker_size: 5.0,
            capsize: 3.0,
            fontsize: 8.0,
            zorder: None,
        }
    }
}

fn format_dose_value(val: f64, unit: Option<&str>) -> String {
    let num = if val.abs() < 1e-2 || val.abs() >= 1e4 {
        format!("{val:.2e}")
    } else if val.abs() < 1.0 {
        format!("{val:.3}")
    } else if val.abs() < 100.0 {
        format!("{val:.2}")
    } else {
        format!("{val:.1}")
    };
    match unit.map(str::trim).filter(|u| !u.is_empty()) {
        Some(u) => format!("{num} {u}"),
        None => num,
    }
}

/// Emit a publication-grade 4PL / Hill dose-response plot into `ax` on a $\log_{10}$
/// concentration axis, with replicate scatter, mean $\pm$ SD/SEM error bars, smooth
/// fitted 4PL curves, dashed $\text{IC}_{50}$ drop lines, and an $\text{IC}_{50}$ summary badge.
pub fn apply_dose_response(
    ax: &mut AxesSpec,
    curves: &[DoseCurveInput],
    cfg: &DoseResponseConfig,
    theme: &Theme,
) -> Result<Vec<HillFit>, CoreError> {
    if curves.is_empty() {
        return Err(CoreError::InvalidSpec(
            "apply_dose_response: at least one dose-response curve is required".to_string(),
        ));
    }
    if cfg.curve_points < 8 {
        return Err(CoreError::InvalidSpec(format!(
            "apply_dose_response: curve_points must be >= 8, got {}",
            cfg.curve_points
        )));
    }
    bio_validate_pos("apply_dose_response", "linewidth", cfg.linewidth)?;

    const DEFAULT_MARKERS: [MarkerShape; 6] = [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::TriangleUp,
        MarkerShape::Diamond,
        MarkerShape::TriangleDown,
        MarkerShape::Hexagon,
    ];

    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();
    let z_base = cfg.zorder.unwrap_or(4);
    let rep_size = bio_clean_pos(cfg.replicate_size, 18.0);
    let mean_ms = bio_clean_nonneg(cfg.mean_marker_size, 5.0);
    let capsize = bio_clean_nonneg(cfg.capsize, 3.0);
    let fontsize = bio_clean_pos(cfg.fontsize, 8.0);

    // First pass: fit all curves, evaluate in-range curve trajectories, and establish
    // shared domain bounds strictly from observed data and in-range evaluated curves
    // (never from unbounded extrapolated asymptotes).
    let pad_u = 0.30;
    let n_pts = cfg.curve_points;
    let mut fits = Vec::with_capacity(curves.len());
    let mut valid_datasets: Vec<Vec<(f64, f64)>> = Vec::with_capacity(curves.len());
    let mut evaluated_curves: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(curves.len());
    let mut global_u_min = f64::INFINITY;
    let mut global_u_max = f64::NEG_INFINITY;
    let mut global_y_min = f64::INFINITY;
    let mut global_y_max = f64::NEG_INFINITY;

    for curve in curves {
        let fit = fit_4pl_hill(&curve.doses, &curve.responses)?;
        let mut pts = Vec::with_capacity(curve.doses.len());
        let mut c_u_lo = f64::INFINITY;
        let mut c_u_hi = f64::NEG_INFINITY;
        for (&d, &y) in curve.doses.iter().zip(curve.responses.iter()) {
            if d.is_finite() && d > 0.0 && y.is_finite() {
                let u = d.log10();
                c_u_lo = c_u_lo.min(u);
                c_u_hi = c_u_hi.max(u);
                global_u_min = global_u_min.min(u);
                global_u_max = global_u_max.max(u);
                global_y_min = global_y_min.min(y);
                global_y_max = global_y_max.max(y);
                pts.push((u, y));
            }
        }
        let c_u_min = c_u_lo - pad_u;
        let c_u_max = c_u_hi + pad_u;
        let mut cx = Vec::with_capacity(n_pts);
        let mut cy = Vec::with_capacity(n_pts);
        for k in 0..n_pts {
            let frac = (k as f64) / ((n_pts - 1) as f64);
            let u = c_u_min + frac * (c_u_max - c_u_min);
            let dose = 10.0_f64.powf(u);
            let pred = fit.predict(dose);
            cx.push(dose);
            cy.push(pred);
            if pred.is_finite() {
                global_y_min = global_y_min.min(pred);
                global_y_max = global_y_max.max(pred);
            }
        }
        fits.push(fit);
        valid_datasets.push(pts);
        evaluated_curves.push((cx, cy));
    }

    let x_left = 10.0_f64.powf(global_u_min - pad_u);
    let x_right = 10.0_f64.powf(global_u_max + pad_u);
    let y_span = (global_y_max - global_y_min).max(1e-6);
    let y_floor = global_y_min - 0.06 * y_span;
    let y_ceil = global_y_max + 0.08 * y_span;

    let mut badge_lines = Vec::with_capacity(curves.len());

    for (i, (((curve, fit), pts), (cx, cy))) in curves
        .iter()
        .zip(fits.iter())
        .zip(valid_datasets.iter())
        .zip(evaluated_curves)
        .enumerate()
    {
        let color = curve.color.unwrap_or_else(|| cycle.color_at(i));
        let marker = curve
            .marker
            .unwrap_or(DEFAULT_MARKERS[i % DEFAULT_MARKERS.len()]);

        // 1. Replicate scatter points.
        if cfg.show_replicates && !pts.is_empty() {
            let rx: Vec<f64> = pts.iter().map(|&(u, _)| 10.0_f64.powf(u)).collect();
            let ry: Vec<f64> = pts.iter().map(|&(_, y)| y).collect();
            bio_push_scatter(
                ax,
                rx,
                ry,
                rep_size,
                color,
                marker,
                None,
                0.0,
                0.42,
                None,
                z_base + 1,
            );
        }

        // 2. Dose-aggregated mean +/- SD (or SEM) error bars.
        let levels = aggregate_dose_levels(pts);
        if cfg.show_errorbars && !levels.is_empty() {
            let mx: Vec<f64> = levels
                .iter()
                .map(|&(u, _, _, _)| 10.0_f64.powf(u))
                .collect();
            let my: Vec<f64> = levels.iter().map(|&(_, y, _, _)| y).collect();
            let yerr: Vec<f64> = levels
                .iter()
                .map(|&(_, _, sd, n)| {
                    if cfg.use_sem && n > 1 {
                        sd / (n as f64).sqrt()
                    } else {
                        sd
                    }
                })
                .collect();
            ax.series.push(SeriesSpec::ErrorBar {
                x: mx,
                y: my,
                xerr: None,
                yerr: Some(yerr),
                xerr_low: None,
                yerr_low: None,
                color,
                ecolor: None,
                linewidth: 1.2,
                elinewidth: None,
                capsize,
                capthick: None,
                marker,
                markersize: mean_ms,
                alpha: 0.95,
                label: None,
                zorder: z_base + 3,
            });
        }

        // 3. Smooth fitted 4PL curve in log10-dose space.
        let lbl = (!curve.label.trim().is_empty()).then(|| curve.label.clone());
        bio_push_line(
            ax,
            cx,
            cy,
            color,
            cfg.linewidth,
            LineStyle::Solid,
            1.0,
            lbl,
            StepMode::None,
            z_base + 4,
        );

        // 4. Dashed IC50 drop lines (only when a non-flat transition exists and IC50
        // lies within the plotted dose and response domain).
        let has_transition =
            (fit.top - fit.bottom).abs() > 1e-12 * fit.top.abs().max(fit.bottom.abs()).max(1.0);
        let ic50_in_range = fit.ic50.is_finite() && fit.ic50 >= x_left && fit.ic50 <= x_right;
        let y_mid = 0.5 * (fit.bottom + fit.top);
        if cfg.show_ic50_lines
            && has_transition
            && ic50_in_range
            && y_mid.is_finite()
            && y_mid >= y_floor
            && y_mid <= y_ceil
        {
            bio_push_line(
                ax,
                vec![x_left, fit.ic50, fit.ic50],
                vec![y_mid, y_mid, y_floor],
                color,
                1.0,
                LineStyle::Dashed,
                0.68,
                None,
                StepMode::None,
                z_base + 2,
            );
        }

        // 5. IC50 badge summary line (no circular/middle dots).
        let param_name = if fit.hill_slope >= 0.0 {
            "IC$_{50}$"
        } else {
            "EC$_{50}$"
        };
        let summary_text = if !has_transition {
            format!("{param_name} = N/A, $R^2$ = {:.3}", fit.r_squared)
        } else {
            let unit = cfg.dose_unit.as_deref();
            let val_part = if !ic50_in_range {
                if fit.ic50 > x_right {
                    format!("> {}", format_dose_value(x_right, unit))
                } else {
                    format!("< {}", format_dose_value(x_left, unit))
                }
            } else {
                format!("= {}", format_dose_value(fit.ic50, unit))
            };
            format!(
                "{param_name} {val_part}, $h$ = {:.2}, $R^2$ = {:.3}",
                fit.hill_slope, fit.r_squared
            )
        };
        let line = if curves.len() == 1 || curve.label.trim().is_empty() {
            summary_text
        } else {
            format!("{}: {summary_text}", curve.label.trim())
        };
        badge_lines.push(line);
    }

    if cfg.show_ic50_badge && !badge_lines.is_empty() {
        // Place badge in lower-left for inhibitory curves (descending) and upper-left for stimulatory.
        let predominantly_inhibitory =
            fits.iter().filter(|f| f.hill_slope >= 0.0).count() * 2 >= fits.len();
        let (y_frac, valign) = if predominantly_inhibitory {
            (0.06, TextVAlign::Bottom)
        } else {
            (0.94, TextVAlign::Top)
        };
        ax.annotations.push(make_badge_annotation(
            badge_lines.join("\n"),
            (0.04, y_frac),
            TextAlign::Left,
            valign,
            fontsize,
            ax,
            theme,
        ));
    }

    // Configure log10 concentration axis and default labels.
    ax.config.xscale = ScaleKind::Log { base: 10.0 };
    ax.config.ylim.get_or_insert((y_floor, y_ceil));
    ax.config.xlabel.get_or_insert_with(|| {
        match cfg
            .dose_unit
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
        {
            Some(u) => format!("Concentration ($c$, {u})"),
            None => "Concentration ($c$)".to_string(),
        }
    });
    ax.config
        .ylabel
        .get_or_insert_with(|| "Response ($y$)".to_string());

    Ok(fits)
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    fn fresh_axes() -> AxesSpec {
        AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )
    }

    #[test]
    fn special_functions_match_exact_identities() {
        // ln_gamma(0.5) = ln(sqrt(pi)), ln_gamma(5) = ln(24).
        assert!((ln_gamma(0.5) - 0.5 * PI.ln()).abs() < 1e-13);
        assert!((ln_gamma(1.0)).abs() < 1e-13);
        assert!((ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-13);

        // Q(1, x) = exp(-x) exactly for chi^2 with df = 2.
        for &x in &[0.2, 1.5, 4.0, 12.0] {
            assert!((chi2_survival(2.0 * x, 2) - (-x).exp()).abs() < 1e-12);
        }
        // Q(2, x) = (1 + x) * exp(-x) for chi^2 with df = 4.
        assert!((chi2_survival(6.0, 4) - 4.0 * (-3.0_f64).exp()).abs() < 1e-12);
        // Critical value chi^2_{1, 0.95} = 3.84145882 -> p = 0.05.
        assert!((chi2_survival(3.841_458_820_694_124, 1) - 0.05).abs() < 1e-7);
    }

    #[test]
    fn kaplan_meier_matches_hand_calculated_values_with_censoring() {
        // Hand calculation:
        // Observations: (2, E), (3, C), (5, E), (5, E), (7, C), (9, E)
        // n=6 initially:
        // t=0: S=1.0
        // t=2: n=6, d=1 -> S = 5/6, G = 1/(6*5) = 1/30
        // t=3: n=5, d=0, c=1 -> S = 5/6 (censored at (3, 5/6)), n -> 4
        // t=5: n=4, d=2 -> S = (5/6)*(2/4) = 5/12, G = 1/30 + 2/(4*2) = 1/30 + 1/4 = 17/60
        // t=7: n=2, d=0, c=1 -> S = 5/12 (censored at (7, 5/12)), n -> 1
        // t=9: n=1, d=1 -> S = 0.0
        // Median survival: first t with S(t) <= 0.5 is t = 5.0.
        let times = [5.0, 2.0, 9.0, 3.0, 7.0, 5.0];
        let events = [true, true, true, false, false, true];

        let km = kaplan_meier_estimate(&times, &events, 0.05).expect("valid KM estimate");
        assert_eq!(km.times, vec![0.0, 2.0, 3.0, 5.0, 7.0, 9.0]);

        let expected_s = [1.0, 5.0 / 6.0, 5.0 / 6.0, 5.0 / 12.0, 5.0 / 12.0, 0.0];
        for (got, exp) in km.survival.iter().zip(expected_s.iter()) {
            assert!((got - exp).abs() < 1e-12, "got {got}, expected {exp}");
        }

        // Verify Greenwood log-log 95% CI at t = 5.0 (index 3):
        let s5: f64 = 5.0 / 12.0;
        let g5: f64 = 1.0 / 30.0 + 1.0 / 4.0;
        let z = norm_ppf(0.975);
        let se_ll = g5.sqrt() / s5.ln().abs();
        let expected_lo5 = s5.powf((z * se_ll).exp());
        let expected_hi5 = s5.powf((-z * se_ll).exp());
        assert!((km.ci_low[3] - expected_lo5).abs() < 1e-10);
        assert!((km.ci_high[3] - expected_hi5).abs() < 1e-10);

        // Verify CI monotonicity and [0, 1] containment bounds everywhere, with terminal S(t) = 0
        // carrying forward the last defined ci_high rather than collapsing to [0.0, 0.0].
        for i in 0..km.times.len() {
            assert!(km.ci_low[i] >= 0.0 && km.ci_low[i] <= km.survival[i] + 1e-12);
            assert!(km.ci_high[i] >= km.survival[i] - 1e-12 && km.ci_high[i] <= 1.0);
            if km.survival[i] <= 0.0 {
                assert_eq!(km.ci_low[i], 0.0);
                assert!((km.ci_high[i] - expected_hi5).abs() < 1e-10);
            }
        }

        // Verify censored markers and median survival.
        assert_eq!(km.censored_times, vec![3.0, 7.0]);
        assert!((km.censored_survival[0] - 5.0 / 6.0).abs() < 1e-12);
        assert!((km.censored_survival[1] - 5.0 / 12.0).abs() < 1e-12);
        assert_eq!(km.median_survival, Some(5.0));
    }

    #[test]
    fn log_rank_test_separates_distinct_hazards_and_matches_exact_2group() {
        // Hand-verified 2-group case:
        // Group A: events at 1, 2, 3, 4; Group B: events at 5, 6, 7, 8
        // Exact chi^2 = 7.3444068..., p = 0.006727... < 0.01
        let t_a = [1.0, 2.0, 3.0, 4.0];
        let e_a = [true, true, true, true];
        let t_b = [5.0, 6.0, 7.0, 8.0];
        let e_b = [true, true, true, true];

        let (chi2, pval) =
            log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b)]).expect("log-rank should succeed");
        assert!((chi2 - 7.344_406_8).abs() < 1e-4, "chi2 = {chi2}");
        assert!(pval < 0.01, "expected p < 0.01, got {pval}");

        // Identical cohorts should yield chi^2 = 0 and p = 1.
        let (chi2_eq, pval_eq) =
            log_rank_test(&[(&t_a, &e_a), (&t_a, &e_a)]).expect("identical groups valid");
        assert!(chi2_eq.abs() < 1e-12);
        assert!((pval_eq - 1.0).abs() < 1e-12);

        // 3-group separated hazards should also have p < 0.01.
        let t_c = [10.0, 11.0, 12.0, 13.0];
        let e_c = [true, true, true, true];
        let (chi2_3, pval_3) =
            log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b), (&t_c, &e_c)]).expect("3-group log-rank");
        assert!(chi2_3 > 10.0, "3-group chi2 = {chi2_3}");
        assert!(pval_3 < 0.01, "3-group pval = {pval_3}");
    }

    #[test]
    fn number_at_risk_counts_exact_thresholds() {
        let times = [1.0, 2.5, 5.0, 5.0, 8.0, f64::NAN, 12.0];
        let eval = [0.0, 2.5, 5.0, 6.0, 12.0, 15.0];
        assert_eq!(number_at_risk(&times, &eval), vec![6, 5, 4, 2, 1, 0]);
    }

    #[test]
    fn fit_4pl_hill_recovers_known_parameters_within_1_percent() {
        let true_bottom = 8.0;
        let true_top = 96.0;
        let true_ic50 = 2.5e-6;
        let true_slope = 1.65;

        // 9 log-spaced concentrations with 3 replicates each and deterministic small noise.
        let log_doses = [-9.0, -8.25, -7.5, -6.75, -6.0, -5.25, -4.5, -3.75, -3.0];
        let noise_offsets = [-0.35, 0.0, 0.35];
        let mut doses = Vec::new();
        let mut responses = Vec::new();
        for &u in &log_doses {
            let d = 10.0_f64.powf(u);
            let clean =
                true_bottom + (true_top - true_bottom) / (1.0 + (d / true_ic50).powf(true_slope));
            for &eps in &noise_offsets {
                doses.push(d);
                responses.push(clean + eps);
            }
        }

        let fit = fit_4pl_hill(&doses, &responses).expect("inhibitory 4PL fit");
        assert!(
            ((fit.bottom - true_bottom) / true_bottom).abs() < 0.01,
            "bottom: got {}, true {}",
            fit.bottom,
            true_bottom
        );
        assert!(
            ((fit.top - true_top) / true_top).abs() < 0.01,
            "top: got {}, true {}",
            fit.top,
            true_top
        );
        assert!(
            ((fit.ic50 - true_ic50) / true_ic50).abs() < 0.01,
            "ic50: got {}, true {}",
            fit.ic50,
            true_ic50
        );
        assert!(
            ((fit.hill_slope - true_slope) / true_slope).abs() < 0.01,
            "slope: got {}, true {}",
            fit.hill_slope,
            true_slope
        );
        assert!(fit.r_squared > 0.999);

        // Also verify a stimulatory / agonist curve (negative hill_slope, bottom < top).
        let ag_bottom = 12.0;
        let ag_top = 120.0;
        let ag_ec50 = 15.0;
        let ag_slope = -1.4;
        let ag_doses: Vec<f64> = (-2..=5).map(|k| 10.0_f64.powf(k as f64 * 0.5)).collect();
        let ag_resps: Vec<f64> = ag_doses
            .iter()
            .map(|&d| ag_bottom + (ag_top - ag_bottom) / (1.0 + (d / ag_ec50).powf(ag_slope)))
            .collect();
        let ag_fit = fit_4pl_hill(&ag_doses, &ag_resps).expect("agonist 4PL fit");
        assert!(((ag_fit.bottom - ag_bottom) / ag_bottom).abs() < 0.01);
        assert!(((ag_fit.top - ag_top) / ag_top).abs() < 0.01);
        assert!(((ag_fit.ic50 - ag_ec50) / ag_ec50).abs() < 0.01);
        assert!(((ag_fit.hill_slope - ag_slope) / ag_slope).abs() < 0.01);
        assert!(ag_fit.r_squared > 0.9999);
    }

    #[test]
    fn apply_kaplan_meier_and_risk_table_emit_valid_specs() {
        let theme = Theme::ultraplot();
        let mut ax = fresh_axes();
        let groups = vec![
            KmGroupInput::new(
                "Control",
                vec![2.0, 4.0, 5.0, 6.0, 8.0],
                vec![true, true, false, true, true],
            ),
            KmGroupInput::new(
                "Treatment",
                vec![6.0, 9.0, 12.0, 14.0, 16.0],
                vec![true, false, true, true, false],
            ),
        ];
        let summary = apply_kaplan_meier(&mut ax, &groups, &KmConfig::default(), &theme)
            .expect("apply_kaplan_meier");

        assert_eq!(summary.curves.len(), 2);
        assert_eq!(summary.group_colors.len(), 2);
        assert!(summary.log_rank_pvalue.is_some());
        assert!(ax.series.iter().any(|s| matches!(
            s,
            SeriesSpec::Line {
                step: StepMode::Post,
                ..
            }
        )));
        assert!(
            ax.series
                .iter()
                .any(|s| matches!(s, SeriesSpec::FillBetween { .. }))
        );
        assert!(ax.series.iter().any(|s| matches!(
            s,
            SeriesSpec::Scatter {
                marker: MarkerShape::Plus,
                ..
            }
        )));
        assert_eq!(ax.annotations.len(), 1);
        assert_eq!(ax.config.xlabel.as_deref(), Some("Time ($t$)"));
        assert_eq!(
            ax.config.ylabel.as_deref(),
            Some("Survival probability ($S(t)$)")
        );

        let eval_times = [0.0, 4.0, 8.0, 12.0, 16.0];
        let names: Vec<String> = groups.iter().map(|g| g.label.clone()).collect();
        let counts: Vec<Vec<usize>> = groups
            .iter()
            .map(|g| number_at_risk(&g.times, &eval_times))
            .collect();
        let mut risk_ax = fresh_axes();
        apply_risk_table(
            &mut risk_ax,
            &names,
            &eval_times,
            &counts,
            &summary.group_colors,
            &theme,
        );
        assert_eq!(risk_ax.annotations.len(), names.len() * eval_times.len());
        assert_eq!(
            risk_ax.config.yticklabels,
            Some(vec!["Treatment".to_string(), "Control".to_string()])
        );
    }

    #[test]
    fn apply_dose_response_emits_log10_axis_and_primitives() {
        let theme = Theme::ultraplot();
        let mut ax = fresh_axes();
        let doses: Vec<f64> = vec![1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e-2, 1.0, 100.0];
        let responses: Vec<f64> = doses
            .iter()
            .map(|&d| 5.0 + 95.0 / (1.0 + (d / 0.5).powf(1.3)))
            .collect();
        let curves = vec![DoseCurveInput::new("Compound A", doses, responses)];
        let cfg = DoseResponseConfig {
            dose_unit: Some("nM".to_string()),
            ..DoseResponseConfig::default()
        };

        let fits = apply_dose_response(&mut ax, &curves, &cfg, &theme).expect("dose response");
        assert_eq!(fits.len(), 1);
        assert!((fits[0].ic50 - 0.5).abs() < 0.01);
        assert_eq!(ax.config.xscale, ScaleKind::Log { base: 10.0 });
        assert_eq!(ax.config.xlabel.as_deref(), Some("Concentration ($c$, nM)"));
        assert!(
            ax.series
                .iter()
                .any(|s| matches!(s, SeriesSpec::Scatter { .. }))
        );
        assert!(
            ax.series
                .iter()
                .any(|s| matches!(s, SeriesSpec::ErrorBar { .. }))
        );
        assert!(ax.series.iter().any(|s| matches!(
            s,
            SeriesSpec::Line {
                linestyle: LineStyle::Dashed,
                ..
            }
        )));
        assert_eq!(ax.annotations.len(), 1);
        // Verify standing convention: no circular/middle dots in badge or labels.
        for ann in &ax.annotations {
            assert!(!ann.text.contains('·') && !ann.text.contains('•') && !ann.text.contains('●'));
        }
    }

    #[test]
    fn invalid_and_degenerate_inputs_fail_gracefully_without_panics() {
        assert!(kaplan_meier_estimate(&[], &[], 0.05).is_err());
        assert!(kaplan_meier_estimate(&[1.0], &[true, false], 0.05).is_err());
        assert!(kaplan_meier_estimate(&[-1.0, 2.0], &[true, true], 0.05).is_err());
        assert!(kaplan_meier_estimate(&[1.0], &[true], 0.0).is_err());
        assert!(kaplan_meier_estimate(&[f64::NAN], &[true], 0.05).is_err());

        // All censored: valid curve with median_survival == None.
        let km_cens =
            kaplan_meier_estimate(&[1.0, 3.0, 5.0], &[false, false, false], 0.05).expect("cens");
        assert_eq!(km_cens.median_survival, None);
        assert_eq!(km_cens.censored_times, vec![1.0, 3.0, 5.0]);

        assert!(log_rank_test(&[]).is_none());
        assert!(log_rank_test(&[(&[1.0, 2.0], &[true, true])]).is_none());
        assert!(log_rank_test(&[(&[1.0], &[false]), (&[2.0], &[false])]).is_none());

        assert!(fit_4pl_hill(&[1.0, 2.0], &[10.0, 5.0]).is_err());
        assert!(fit_4pl_hill(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0, 3.0, 4.0]).is_err());
        assert!(fit_4pl_hill(&[-1.0, 0.0, f64::NAN, 1.0], &[1.0, 2.0, 3.0, 4.0]).is_err());
        // Fewer than 4 distinct concentrations must fail even with >= 4 total points.
        assert!(
            fit_4pl_hill(&[1.0, 1.0, 10.0, 10.0], &[90.0, 88.0, 12.0, 10.0]).is_err(),
            "2 distinct concentrations must be rejected"
        );
        assert!(
            fit_4pl_hill(
                &[1.0, 1.0, 10.0, 10.0, 100.0, 100.0],
                &[95.0, 93.0, 50.0, 48.0, 10.0, 8.0]
            )
            .is_err(),
            "3 distinct concentrations must be rejected"
        );
    }

    #[test]
    fn log_rank_test_rank_deficient_is_permutation_invariant() {
        // 3-group test where one group is empty or all-censored before the first event.
        // All 6 permutations must match the 2-group Mantel-Cox statistic and p-value (df = 1).
        let t_a = [1.0, 2.0, 3.0, 4.0, 6.0];
        let e_a = [true, true, true, false, true];
        let t_b = [3.0, 5.0, 7.0, 8.0, 9.0, 11.0, 12.0];
        let e_b = [true, true, true, false, true, true, true];

        let (ref_chi2, ref_p) =
            log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b)]).expect("2-group reference");

        let empty_t: [f64; 0] = [];
        let empty_e: [bool; 0] = [];
        let pre_cens_t = [0.1, 0.2, 0.5];
        let pre_cens_e = [false, false, false];

        let perms3 = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];

        for &(label, g2_t, g2_e) in &[
            ("empty", &empty_t[..], &empty_e[..]),
            ("pre_censored", &pre_cens_t[..], &pre_cens_e[..]),
        ] {
            let base: [(&[f64], &[bool]); 3] = [(&t_a, &e_a), (&t_b, &e_b), (g2_t, g2_e)];
            for perm in perms3 {
                let ordered = [base[perm[0]], base[perm[1]], base[perm[2]]];
                let (chi2, pval) = log_rank_test(&ordered)
                    .unwrap_or_else(|| panic!("{label} perm {perm:?} failed"));
                assert!(
                    (chi2 - ref_chi2).abs() < 1e-10,
                    "{label} perm {perm:?}: chi2 {chi2} != ref {ref_chi2}"
                );
                assert!(
                    (pval - ref_p).abs() < 1e-10,
                    "{label} perm {perm:?}: pval {pval} != ref {ref_p}"
                );
            }
        }

        // 4-group test with 3 active groups of unequal sizes (3, 5, 7) and 1 pre-censored group:
        // tests all 24 permutations for exact rank = 2 and permutation invariance.
        let t_c = [8.0, 10.0, 13.0];
        let e_c = [true, true, true];
        let (ref3_chi2, ref3_p) =
            log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b), (&t_c, &e_c)]).expect("3-group reference");

        let base4: [(&[f64], &[bool]); 4] = [
            (&t_a, &e_a),
            (&t_b, &e_b),
            (&t_c, &e_c),
            (&pre_cens_t, &pre_cens_e),
        ];
        let mut perm_count = 0usize;
        for i in 0..4 {
            for j in 0..4 {
                if j == i {
                    continue;
                }
                for k in 0..4 {
                    if k == i || k == j {
                        continue;
                    }
                    let l = 6 - i - j - k;
                    perm_count += 1;
                    let ordered = [base4[i], base4[j], base4[k], base4[l]];
                    let (chi2, pval) = log_rank_test(&ordered).expect("4-group rank-2");
                    assert!(
                        (chi2 - ref3_chi2).abs() < 1e-10,
                        "4-group perm [{i},{j},{k},{l}]: chi2 {chi2} != ref {ref3_chi2}"
                    );
                    assert!(
                        (pval - ref3_p).abs() < 1e-10,
                        "4-group perm [{i},{j},{k},{l}]: pval {pval} != ref {ref3_p}"
                    );
                }
            }
        }
        assert_eq!(perm_count, 24);

        // Verify matrix-norm-relative pivot threshold in solve_linear_system.
        let near_singular = vec![vec![10.0, 10.0], vec![10.0, 10.0 + 1e-12]];
        assert!(solve_linear_system(near_singular, vec![1.0, 1.0]).is_none());
        let tiny_well_cond = vec![vec![2e-20, 0.0], vec![0.0, 4e-20]];
        let sol = solve_linear_system(tiny_well_cond, vec![6e-20, 12e-20])
            .expect("well-conditioned tiny matrix");
        assert!((sol[0] - 3.0).abs() < 1e-12);
        assert!((sol[1] - 3.0).abs() < 1e-12);

        // Verify scale invariance and zero-matrix handling in quadratic_form_pinv.
        assert!(quadratic_form_pinv(&[vec![0.0, 0.0], vec![0.0, 0.0]], &[1.0, -1.0]).is_none());
        let v_unit = vec![vec![2.0, -2.0], vec![-2.0, 2.0]];
        let u_unit = vec![1.0, -1.0];
        let (c_unit, r_unit) = quadratic_form_pinv(&v_unit, &u_unit).expect("unit pinv");
        let scale = 1e-18;
        let v_tiny: Vec<Vec<f64>> = v_unit
            .iter()
            .map(|row| row.iter().map(|&x| x * scale).collect())
            .collect();
        let u_tiny: Vec<f64> = u_unit.iter().map(|&x| x * scale.sqrt()).collect();
        let (c_tiny, r_tiny) = quadratic_form_pinv(&v_tiny, &u_tiny).expect("tiny pinv");
        assert_eq!(r_unit, 1);
        assert_eq!(r_tiny, 1);
        assert!((c_unit - c_tiny).abs() < 1e-12);
    }

    #[test]
    fn kaplan_meier_terminal_zero_survival_ci_carries_forward_upper_bound_without_pinch() {
        let times = [2.0, 4.0, 6.0, 8.0];
        let events = [true, true, true, true];
        let km = kaplan_meier_estimate(&times, &events, 0.05).expect("terminal S=0 KM");

        let n = km.times.len();
        assert_eq!(km.survival[n - 1], 0.0);
        assert_eq!(km.ci_low[n - 1], 0.0);
        assert!(
            (km.ci_high[n - 1] - km.ci_high[n - 2]).abs() < 1e-15 && km.ci_high[n - 1] > 0.5,
            "terminal S=0 should carry forward last defined ci_high (> 0), got {}",
            km.ci_high[n - 1]
        );
        for i in 0..n {
            assert!(km.ci_low[i].is_finite() && km.ci_high[i].is_finite());
            assert!(0.0 <= km.ci_low[i] && km.ci_low[i] <= km.survival[i] + 1e-12);
            assert!(km.survival[i] - 1e-12 <= km.ci_high[i] && km.ci_high[i] <= 1.0);
        }

        let theme = Theme::ultraplot();
        let mut ax = fresh_axes();
        let groups = vec![KmGroupInput::new(
            "AllEvents",
            times.to_vec(),
            events.to_vec(),
        )];
        apply_kaplan_meier(&mut ax, &groups, &KmConfig::default(), &theme)
            .expect("apply_kaplan_meier with terminal S=0");
        ax.validate().expect("AxesSpec must validate cleanly");

        let mut saw_band = false;
        for series in &ax.series {
            if let SeriesSpec::FillBetween { x, y1, y2, .. } = series {
                saw_band = true;
                assert!(x.len() >= 2);
                assert!(x.iter().all(|v| v.is_finite()), "NaN in band x");
                assert!(y1.iter().all(|v| v.is_finite()), "NaN in band y1");
                assert!(y2.iter().all(|v| v.is_finite()), "NaN in band y2");
                assert_eq!(*x.last().unwrap(), 8.0);
                // Band must not pinch to [0.0, 0.0] at t_max.
                assert!((*y2.last().unwrap() - km.ci_high[n - 2]).abs() < 1e-15);
                assert!(*y2.last().unwrap() > 0.5);
            }
        }
        assert!(saw_band, "expected a FillBetween CI band");

        // All subjects failing at a single time > 0 also emits a finite non-zero band [0, 1].
        let km_jump = kaplan_meier_estimate(&[5.0, 5.0], &[true, true], 0.05).expect("single jump");
        assert_eq!(*km_jump.ci_low.last().unwrap(), 0.0);
        assert_eq!(*km_jump.ci_high.last().unwrap(), 1.0);
        let mut ax_jump = fresh_axes();
        let jump_groups = vec![KmGroupInput::new(
            "SingleJump",
            vec![5.0, 5.0],
            vec![true, true],
        )];
        apply_kaplan_meier(&mut ax_jump, &jump_groups, &KmConfig::default(), &theme)
            .expect("apply_kaplan_meier single jump");
        ax_jump.validate().expect("single jump validates");
        for series in &ax_jump.series {
            if let SeriesSpec::FillBetween { x, y1, y2, .. } = series {
                assert!(x.iter().all(|v| v.is_finite()));
                assert!(y1.iter().all(|v| v.is_finite()));
                assert!(y2.iter().all(|v| v.is_finite()));
                assert_eq!(*y2.last().unwrap(), 1.0);
            }
        }
    }

    #[test]
    fn kaplan_meier_tiny_alpha_ci_avoids_cancellation() {
        // Construct a 200-subject cohort so Greenwood SE is modest at S(t) = 0.5.
        let times: Vec<f64> = (1..=200).map(|i| i as f64).collect();
        let events: Vec<bool> = (1..=200).map(|i| i <= 120).collect();

        // alpha_ci = 1e-17 causes 1.0 - 0.5 * alpha_ci == 1.0 in f64; lower-tail
        // -norm_ppf(0.5 * alpha_ci) avoids cancellation and gives z ≈ 8.573944.
        let z_tiny = -norm_ppf(0.5 * 1e-17);
        assert!(
            z_tiny.is_finite() && (z_tiny - 8.573_944).abs() < 1e-4,
            "z_tiny = {z_tiny}"
        );

        let km_95 = kaplan_meier_estimate(&times, &events, 0.05).expect("alpha=0.05");
        let km_12 = kaplan_meier_estimate(&times, &events, 1e-12).expect("alpha=1e-12");
        let km_17 = kaplan_meier_estimate(&times, &events, 1e-17).expect("alpha=1e-17");

        // Index 100 corresponds to t = 100 where S(t) = 0.5.
        assert!((km_17.survival[100] - 0.5).abs() < 1e-12);
        assert!(
            km_17.ci_low[100] > 0.0 && km_17.ci_low[100] < 0.5,
            "tiny alpha ci_low should be strictly in (0, 0.5), got {}",
            km_17.ci_low[100]
        );
        assert!(
            km_17.ci_high[100] > 0.5 && km_17.ci_high[100] < 1.0,
            "tiny alpha ci_high should be strictly in (0.5, 1), got {}",
            km_17.ci_high[100]
        );
        // Strictly wider intervals as alpha_ci decreases.
        assert!(km_17.ci_low[100] < km_12.ci_low[100] && km_12.ci_low[100] < km_95.ci_low[100]);
        assert!(km_17.ci_high[100] > km_12.ci_high[100] && km_12.ci_high[100] > km_95.ci_high[100]);
    }

    #[test]
    fn fit_4pl_hill_handles_small_large_and_near_flat_scales() {
        let log_doses = [-9.0, -8.25, -7.5, -6.75, -6.0, -5.25, -4.5, -3.75, -3.0];
        let doses: Vec<f64> = log_doses.iter().map(|&u| 10.0_f64.powf(u)).collect();
        let true_ic50 = 2.5e-6;
        let true_slope = 1.65;

        // 1. Tiny response magnitude (y_span ~ 8.8e-10).
        let scale_small = 1e-11;
        let b_small = 8.0 * scale_small;
        let t_small = 96.0 * scale_small;
        let y_small: Vec<f64> = doses
            .iter()
            .map(|&d| b_small + (t_small - b_small) / (1.0 + (d / true_ic50).powf(true_slope)))
            .collect();
        let fit_small = fit_4pl_hill(&doses, &y_small).expect("small-scale 4PL fit");
        assert!(((fit_small.bottom - b_small) / b_small).abs() < 1e-3);
        assert!(((fit_small.top - t_small) / t_small).abs() < 1e-3);
        assert!(((fit_small.ic50 - true_ic50) / true_ic50).abs() < 1e-3);
        assert!(((fit_small.hill_slope - true_slope) / true_slope).abs() < 1e-3);
        assert!(fit_small.r_squared > 0.9999);

        // 2. Huge response magnitude with large offset (y ~ 1e9 + 1e8).
        let offset_big = 1e9;
        let scale_big = 1e6;
        let b_big = offset_big + 8.0 * scale_big;
        let t_big = offset_big + 96.0 * scale_big;
        let y_big: Vec<f64> = doses
            .iter()
            .map(|&d| b_big + (t_big - b_big) / (1.0 + (d / true_ic50).powf(true_slope)))
            .collect();
        let fit_big = fit_4pl_hill(&doses, &y_big).expect("large-scale 4PL fit");
        assert!(((fit_big.bottom - b_big) / (t_big - b_big)).abs() < 1e-3);
        assert!(((fit_big.top - t_big) / (t_big - b_big)).abs() < 1e-3);
        assert!(((fit_big.ic50 - true_ic50) / true_ic50).abs() < 1e-3);
        assert!(((fit_big.hill_slope - true_slope) / true_slope).abs() < 1e-3);
        assert!(fit_big.r_squared > 0.9999);

        // 3. Near-flat curve around large offset (relative flatness guard).
        let y_near_flat: Vec<f64> = (0..doses.len())
            .map(|i| 1e6 + if i % 2 == 0 { 1e-8 } else { -1e-8 })
            .collect();
        let fit_flat = fit_4pl_hill(&doses, &y_near_flat).expect("near-flat 4PL fit");
        assert!((fit_flat.top - fit_flat.bottom).abs() < 1e-12);
        assert_eq!(fit_flat.r_squared, 0.0);

        // 4. Replicate-only variance (identical dose means): never negative R^2.
        let mut rep_doses = Vec::new();
        let mut rep_y = Vec::new();
        for &d in &doses[0..6] {
            for &eps in &[-2.0, 0.0, 2.0] {
                rep_doses.push(d);
                rep_y.push(50.0 + eps);
            }
        }
        let fit_rep = fit_4pl_hill(&rep_doses, &rep_y).expect("replicate-only variance");
        assert!(fit_rep.r_squared >= 0.0 && fit_rep.r_squared <= 1e-12);
        assert!((fit_rep.bottom - 50.0).abs() < 1e-9);
        assert!((fit_rep.top - 50.0).abs() < 1e-9);
    }

    #[test]
    fn fit_4pl_hill_and_apply_dose_response_prevent_runaway_on_noisy_flat_partial_and_outliers() {
        let theme = Theme::ultraplot();

        // 1. Noisy flat curve (no real dose-response): falls back to constant mean, no runaway.
        let flat_doses: Vec<f64> = (0..8)
            .flat_map(|i| {
                let d = 10.0_f64.powf(i as f64 - 3.0);
                [d, d, d]
            })
            .collect();
        let noise = [
            1.4, -1.8, 0.5, -0.9, 1.7, -0.6, 0.8, -1.2, 0.3, -1.5, 1.1, 0.2, 1.6, -0.7, -1.0, 0.4,
            -1.3, 1.2, -0.5, 0.9, -0.2, 1.0, -1.4, 0.6,
        ];
        let flat_y: Vec<f64> = noise.iter().map(|&e| 50.0 + e).collect();
        let fit_noisy_flat = fit_4pl_hill(&flat_doses, &flat_y).expect("noisy flat fit");
        assert_eq!(fit_noisy_flat.r_squared, 0.0);
        assert!((fit_noisy_flat.bottom - fit_noisy_flat.top).abs() < 1e-12);
        assert!((fit_noisy_flat.bottom - 50.0).abs() < 1.0);

        let mut ax_flat = fresh_axes();
        let curves_flat = vec![DoseCurveInput::new("FlatNoise", flat_doses, flat_y)];
        apply_dose_response(
            &mut ax_flat,
            &curves_flat,
            &DoseResponseConfig::default(),
            &theme,
        )
        .expect("apply_dose_response flat");
        let (ymin_f, ymax_f) = ax_flat.config.ylim.expect("ylim set");
        assert!(
            ymin_f > 45.0 && ymax_f < 55.0,
            "flat ylim blown up: ({ymin_f}, {ymax_f})"
        );
        // No dashed IC50 drop line on a flat constant fit.
        assert!(!ax_flat.series.iter().any(|s| matches!(
            s,
            SeriesSpec::Line {
                linestyle: LineStyle::Dashed,
                ..
            }
        )));

        // 2a. Partial curve with small observed drop (true IC50 far above max dose):
        // tightened bounds prevent bottom/IC50 runaway and keep ylim tight around data.
        let partial_doses: Vec<f64> = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]
            .iter()
            .map(|&u| 10.0_f64.powf(u))
            .collect();
        let partial_y: Vec<f64> = partial_doses
            .iter()
            .map(|&d| 0.0 + 100.0 / (1.0 + (d / 5.0).powf(1.2)))
            .collect();
        let fit_partial = fit_4pl_hill(&partial_doses, &partial_y).expect("partial curve fit");
        assert!(fit_partial.r_squared > 0.99);
        assert!(fit_partial.ic50 >= 10.0_f64.powf(-5.0) && fit_partial.ic50 <= 10.0_f64.powf(2.0));
        assert!(fit_partial.bottom >= 50.0 && fit_partial.top <= 130.0);

        let mut ax_partial = fresh_axes();
        let curves_partial = vec![DoseCurveInput::new(
            "Partial",
            partial_doses.clone(),
            partial_y.clone(),
        )];
        apply_dose_response(
            &mut ax_partial,
            &curves_partial,
            &DoseResponseConfig::default(),
            &theme,
        )
        .expect("apply_dose_response partial");
        let (ymin_p, ymax_p) = ax_partial.config.ylim.expect("partial ylim");
        assert!(
            ymin_p > 55.0 && ymax_p < 110.0,
            "partial ylim was squashed by extrapolated asymptotes: ({ymin_p}, {ymax_p})"
        );

        // 2b. Shallow partial curve whose recovered IC50 genuinely lies above x_right (~1.995):
        // apply_dose_response must base ylim on observed+evaluated range (not bottom ~ 0)
        // and omit the out-of-range dashed IC50 drop line.
        let shallow_y: Vec<f64> = partial_doses
            .iter()
            .map(|&d| 0.0 + 100.0 / (1.0 + (d / 3.0).powf(0.35)))
            .collect();
        let fit_shallow = fit_4pl_hill(&partial_doses, &shallow_y).expect("shallow partial fit");
        assert!(fit_shallow.r_squared > 0.999);
        assert!(
            fit_shallow.ic50 > 10.0_f64.powf(0.30),
            "expected out-of-range IC50 > x_right, got {}",
            fit_shallow.ic50
        );

        let mut ax_shallow = fresh_axes();
        let curves_shallow = vec![DoseCurveInput::new("Shallow", partial_doses, shallow_y)];
        apply_dose_response(
            &mut ax_shallow,
            &curves_shallow,
            &DoseResponseConfig::default(),
            &theme,
        )
        .expect("apply_dose_response shallow");
        let (ymin_s, ymax_s) = ax_shallow.config.ylim.expect("shallow ylim");
        assert!(
            ymin_s > 40.0 && ymax_s < 105.0,
            "shallow partial ylim pulled down by bottom asymptote: ({ymin_s}, {ymax_s})"
        );
        assert!(!ax_shallow.series.iter().any(|s| matches!(
            s,
            SeriesSpec::Line {
                linestyle: LineStyle::Dashed,
                ..
            }
        )));
        assert!(ax_shallow.annotations[0].text.contains('>'));

        // 3. Replicate outlier does not corrupt aggregated-mean seeding or blow up asymptotes.
        let log_doses = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let mut out_doses = Vec::new();
        let mut out_y = Vec::new();
        for (idx, &u) in log_doses.iter().enumerate() {
            let d = 10.0_f64.powf(u);
            let clean = 10.0 + 90.0 / (1.0 + (d / 0.1).powf(1.3));
            for rep in 0..3 {
                out_doses.push(d);
                let val = if idx == 0 && rep == 0 {
                    clean + 80.0 // single upward replicate outlier
                } else {
                    clean
                };
                out_y.push(val);
            }
        }
        let fit_out = fit_4pl_hill(&out_doses, &out_y).expect("outlier curve fit");
        assert!(
            fit_out.r_squared > 0.65,
            "outlier R^2 = {}",
            fit_out.r_squared
        );
        assert!(
            fit_out.ic50 > 0.02 && fit_out.ic50 < 0.5,
            "outlier corrupted IC50: {}",
            fit_out.ic50
        );
        assert!(fit_out.bottom > -20.0 && fit_out.top < 200.0);

        // 4. Legitimate noisy 4PL curve still fits accurately without falsely reverting to constant.
        let mut noisy_doses = Vec::new();
        let mut noisy_y = Vec::new();
        let rep_noise = [-8.0, 3.0, 5.0];
        for (idx, &u) in log_doses.iter().enumerate() {
            let d = 10.0_f64.powf(u);
            let clean = 10.0 + 90.0 / (1.0 + (d / 0.25).powf(1.2));
            for (r, &eps) in rep_noise.iter().enumerate() {
                noisy_doses.push(d);
                let sign = if (idx + r) % 2 == 0 { 1.0 } else { -1.0 };
                noisy_y.push(clean + sign * eps);
            }
        }
        let fit_legit = fit_4pl_hill(&noisy_doses, &noisy_y).expect("legitimate noisy fit");
        assert!(
            fit_legit.r_squared > 0.90,
            "legit R^2 = {}",
            fit_legit.r_squared
        );
        assert!(
            ((fit_legit.ic50 - 0.25) / 0.25).abs() < 0.15,
            "legit noisy IC50 = {}",
            fit_legit.ic50
        );
    }

    #[test]
    fn run_lm_4pl_active_set_descends_along_clamped_bound() {
        // True curve has bottom = -0.3 (below lower bound 0.0), top = 1.0, u0 = 0.2, h = 1.5.
        // Starting pinned at bottom = 0.0 with wrong top/u0/h, active-set LM must descend
        // along the free variables without stalling at lambda = 1e12.
        let u_vals: Vec<f64> = (-3..=3).map(|k| k as f64 * 0.5).collect();
        let y_vals: Vec<f64> = u_vals
            .iter()
            .map(|&u| eval_4pl_log10(u, -0.3, 1.0, 0.2, 1.5))
            .collect();

        let seed = [0.0, 0.4, -1.2, 0.5];
        let init_ssr: f64 = u_vals
            .iter()
            .zip(y_vals.iter())
            .map(|(&u, &y)| {
                let r = y - eval_4pl_log10(u, seed[0], seed[1], seed[2], seed[3]);
                r * r
            })
            .sum();

        let (theta, final_ssr) = run_lm_4pl(&u_vals, &y_vals, seed, (-2.5, 2.5), (0.0, 1.5));
        assert!(
            final_ssr < 0.25 * init_ssr,
            "active-set LM stalled: init_ssr={init_ssr}, final_ssr={final_ssr}, theta={theta:?}"
        );
        assert!(
            (theta[0] - 0.0).abs() < 1e-9,
            "bottom should stay at bound 0.0"
        );
        assert!(
            theta[1] > 0.85,
            "top should move toward 1.0, got {}",
            theta[1]
        );
        assert!(
            (theta[2] - 0.2).abs() < 0.5,
            "u0 should move toward 0.2, got {}",
            theta[2]
        );
    }
}
