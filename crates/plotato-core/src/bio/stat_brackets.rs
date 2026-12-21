//! Publication-ready statistical significance brackets (`stat_annotate`) in pure Rust.
//!
//! Emits standard [`SeriesSpec::Line`] and [`crate::spec::AnnotationSpec`] nodes into [`AxesSpec`]
//! so every Plotato backend (SVG, PDF, WGPU, CPU raster, Typst, and interactive HTML)
//! renders identical significance brackets with zero external statistical crate dependencies:
//!
//! - [`welch_ttest_pvalue`] — two-sample Welch's t-test with Welch-Satterthwaite
//!   degrees of freedom and regularized incomplete beta function for exact two-sided p-values.
//! - [`mann_whitney_u_pvalue`] — two-sided Mann-Whitney U (Wilcoxon rank-sum) test with
//!   exact dynamic-programming null distribution for small untied samples and tie-corrected,
//!   continuity-corrected normal approximation for tied or large samples.
//! - [`format_pvalue_stars`] & [`format_pvalue_scientific`] — publication p-value formatters.
//! - [`pack_bracket_levels`] — span-sorted greedy interval packer assigning the lowest
//!   non-overlapping vertical tier to each comparison pair.
//! - [`apply_stat_brackets`] — draws crisp U-shaped bracket polylines with downward ticks
//!   at `(x1, x2)` and centered significance labels above each bar, automatically expanding
//!   `ylim` headroom when required.

use super::clinical_and_struct::{bio_clean_nonneg, bio_clean_pos, bio_push_line, bio_push_text};
use super::survival_and_dose::{ln_gamma, regularized_upper_gamma};
use crate::scale::{ScaleKind, scale_forward, scale_inverse};
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use plotato_style::{Color, FontWeight, LineStyle, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};
use std::f64::consts::SQRT_2;

/// Maximum per-group sample size for exact untied Mann-Whitney U dynamic programming.
const MWU_EXACT_MAX_N: usize = 20;

/// Small geometric tolerance used when checking horizontal bracket interval overlap.
const INTERVAL_OVERLAP_EPS: f64 = 1e-9;

// ============================================================================
// Configuration & Data Types
// ============================================================================

/// Built-in two-sample statistical test for computing bracket p-values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatTestKind {
    /// Two-sample Welch's t-test (unequal variances, Welch-Satterthwaite df).
    #[default]
    WelchT,
    /// Two-sided Mann-Whitney U (Wilcoxon rank-sum) test with tie correction.
    MannWhitneyU,
}

impl StatTestKind {
    /// Parse a test name (e.g. `"welch"`, `"t-test"`, `"mann_whitney"`, `"mwu"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "welch" | "welch_t" | "welch-t" | "ttest" | "t-test" | "t_test" | "t_test_welch"
            | "t" => Some(Self::WelchT),
            "mann_whitney" | "mann-whitney" | "mannwhitney" | "mann_whitney_u"
            | "mann-whitney-u" | "mwu" | "wilcoxon" | "rank_sum" | "ranksum" | "u" => {
                Some(Self::MannWhitneyU)
            }
            _ => None,
        }
    }

    /// Compute the two-sided p-value between samples `a` and `b`.
    pub fn compute_pvalue(self, a: &[f64], b: &[f64]) -> Option<f64> {
        match self {
            Self::WelchT => welch_ttest_pvalue(a, b),
            Self::MannWhitneyU => mann_whitney_u_pvalue(a, b),
        }
    }
}

/// Formatting mode for numeric p-values displayed above significance brackets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PValueFormat {
    /// Significance stars (`ns`, `*`, `**`, `***`, `****`).
    #[default]
    Stars,
    /// Compact decimal or scientific notation (e.g. `p = 0.032`, `p = 1.23e-4`).
    Scientific,
    /// Stars followed by formatted p-value in parentheses (e.g. `** (p = 0.0042)`).
    Both,
}

impl PValueFormat {
    /// Parse a format mode from a name (`"stars"`, `"scientific"`, `"pvalue"`, `"both"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "stars" | "star" | "asterisks" | "symbols" => Some(Self::Stars),
            "scientific" | "sci" | "pvalue" | "p_value" | "p-value" | "numeric" | "exact" => {
                Some(Self::Scientific)
            }
            "both" | "full" | "stars_and_p" => Some(Self::Both),
            _ => None,
        }
    }

    /// Format a p-value according to this mode.
    pub fn format(self, p: f64) -> String {
        match self {
            Self::Stars => format_pvalue_stars(p),
            Self::Scientific => format_pvalue_scientific(p),
            Self::Both => format!(
                "{} ({})",
                format_pvalue_stars(p),
                format_pvalue_scientific(p)
            ),
        }
    }
}

/// A single pairwise statistical significance bracket spanning `x1` to `x2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatBracket {
    /// First x-coordinate (group position).
    pub x1: f64,
    /// Second x-coordinate (group position).
    pub x2: f64,
    /// Explicit custom text label (takes precedence over `pvalue` when `Some`).
    pub label: Option<String>,
    /// Numeric p-value (formatted via `StatBracketConfig::pvalue_format` when `label` is `None`).
    pub pvalue: Option<f64>,
    /// Optional explicit y-coordinate in data units for the horizontal bar.
    /// When `None`, placed automatically using [`pack_bracket_levels`].
    pub y: Option<f64>,
}

impl StatBracket {
    /// Create an unlabeled bracket spanning `(x1, x2)`.
    pub fn new(x1: f64, x2: f64) -> Self {
        Self {
            x1,
            x2,
            label: None,
            pvalue: None,
            y: None,
        }
    }

    /// Create a bracket with an explicit custom significance label.
    pub fn with_label(x1: f64, x2: f64, label: impl Into<String>) -> Self {
        Self {
            label: Some(label.into()),
            ..Self::new(x1, x2)
        }
    }

    /// Create a bracket from a precomputed p-value.
    pub fn with_pvalue(x1: f64, x2: f64, pvalue: f64) -> Self {
        Self {
            pvalue: Some(pvalue),
            ..Self::new(x1, x2)
        }
    }

    /// Run `test` on samples `(a, b)` and construct a bracket with the resulting p-value.
    pub fn from_samples(
        x1: f64,
        x2: f64,
        a: &[f64],
        b: &[f64],
        test: StatTestKind,
    ) -> Option<Self> {
        Some(Self::with_pvalue(x1, x2, test.compute_pvalue(a, b)?))
    }

    /// Set an explicit y-coordinate (in data coordinates) for this bracket's horizontal bar.
    pub fn at_y(mut self, y: f64) -> Self {
        self.y = Some(y);
        self
    }
}

/// Visual styling and vertical stacking configuration for [`apply_stat_brackets`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatBracketConfig {
    /// Bracket stroke color (defaults to `theme.label_color`).
    pub color: Option<Color>,
    /// Label text color (defaults to `color` or `theme.label_color`).
    pub text_color: Option<Color>,
    /// Bracket polyline stroke width in points (default `0.9`).
    pub linewidth: f64,
    /// Bracket polyline line style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Label font size in points (default `8.5`).
    pub fontsize: f64,
    /// Label font weight (default [`FontWeight::Normal`]).
    pub font_weight: FontWeight,
    /// P-value formatter when `StatBracket::label` is `None` (default [`PValueFormat::Stars`]).
    pub pvalue_format: PValueFormat,
    /// Downward vertical tick length as a fraction of the data y-span (default `0.025`).
    pub tip_height_frac: f64,
    /// Vertical spacing between adjacent stacked tiers as a fraction of the data y-span (default `0.09`).
    pub tier_step_frac: f64,
    /// Initial vertical clearance above the highest data value as a fraction of the data y-span (default `0.06`).
    pub base_offset_frac: f64,
    /// Vertical gap between the horizontal bracket bar and its label as a fraction of the data y-span (default `0.015`).
    pub text_offset_frac: f64,
    /// Extra headroom above the topmost bracket label when expanding `ylim` as a fraction of the data y-span (default `0.08`).
    pub top_headroom_frac: f64,
    /// Skip brackets that are non-significant (`pvalue >= alpha` or `"ns"`) before level packing (default `false`).
    pub hide_ns: bool,
    /// Significance threshold used when `hide_ns == true` (default `0.05`).
    pub alpha: f64,
    /// Automatically expand `ax.config.ylim` upward so brackets and labels never clip (default `true`).
    pub auto_expand_ylim: bool,
    /// Optional explicit baseline y in data coordinates for tier 0 (overrides auto-detected data ceiling).
    pub y_base: Option<f64>,
    /// Z-order for emitted bracket polylines (default `15`).
    pub zorder: i32,
}

impl Default for StatBracketConfig {
    fn default() -> Self {
        Self {
            color: None,
            text_color: None,
            linewidth: 0.9,
            linestyle: LineStyle::Solid,
            fontsize: 8.5,
            font_weight: FontWeight::Normal,
            pvalue_format: PValueFormat::Stars,
            tip_height_frac: 0.025,
            tier_step_frac: 0.09,
            base_offset_frac: 0.06,
            text_offset_frac: 0.015,
            top_headroom_frac: 0.08,
            hide_ns: false,
            alpha: 0.05,
            auto_expand_ylim: true,
            y_base: None,
            zorder: 15,
        }
    }
}

// ============================================================================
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
fn regularized_incomplete_beta_pair(a: f64, b: f64, x: f64, one_minus_x: f64) -> f64 {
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
fn erfc_nonneg(x: f64) -> f64 {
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
// ============================================================================

/// Format a p-value using standard publication significance stars:
/// - `p < 1e-4` -> `"****"`
/// - `p < 1e-3` -> `"***"`
/// - `p < 1e-2` -> `"**"`
/// - `p < 0.05` -> `"*"`
/// - `p >= 0.05` (or non-finite / negative) -> `"ns"`
pub fn format_pvalue_stars(p: f64) -> String {
    let s = if !p.is_finite() || p < 0.0 || p >= 0.05 {
        "ns"
    } else if p < 1e-4 {
        "****"
    } else if p < 1e-3 {
        "***"
    } else if p < 1e-2 {
        "**"
    } else {
        "*"
    };
    s.to_string()
}

/// Format a p-value in compact publication decimal or scientific notation.
///
/// - Non-finite or negative values -> `"p = NaN"`
/// - `p == 0.0` or `p < 1e-300` -> `"p < 1e-300"`
/// - `p < 1e-3` -> scientific notation with 2 decimal places (e.g. `"p = 1.23e-4"`)
/// - `1e-3 <= p < 1e-2` -> 4 decimal places (e.g. `"p = 0.0042"`)
/// - `1e-2 <= p < 0.1` -> 3 decimal places (e.g. `"p = 0.032"`)
/// - `p >= 0.1` -> 2 decimal places (e.g. `"p = 0.42"`)
pub fn format_pvalue_scientific(p: f64) -> String {
    if !p.is_finite() || p < 0.0 {
        return "p = NaN".to_string();
    }
    let p = p.min(1.0);
    if p == 0.0 || p < 1e-300 {
        return "p < 1e-300".to_string();
    }
    if p >= 0.1 {
        return format!("p = {p:.2}");
    }
    if p >= 0.01 {
        return format!("p = {p:.3}");
    }
    if p >= 0.001 {
        return format!("p = {p:.4}");
    }

    let mut exp = p.log10().floor() as i32;
    let mut mantissa = p / 10_f64.powi(exp);
    // Round mantissa to 2 decimal places cleanly and handle carry at 10.00.
    mantissa = (mantissa * 100.0).round() / 100.0;
    if mantissa >= 10.0 {
        mantissa /= 10.0;
        exp += 1;
    }
    format!("p = {mantissa:.2}e{exp}")
}

// ============================================================================
// Interval-Packing Layout Engine
// ============================================================================

/// Pack horizontal bracket intervals `(x1, x2)` into non-overlapping vertical tiers.
///
/// Sorts brackets by span width `|x2 - x1|` ascending (breaking ties by left endpoint
/// ascending, then original index), and greedily assigns each bracket the lowest vertical
/// tier (`0, 1, 2, ...`) whose existing intervals do not overlap it (closed-interval
/// overlap so adjacent brackets sharing an endpoint do not collide visually) while never
/// placing a bracket below any already-placed bracket whose interior it strictly overlaps.
///
/// Returns a `Vec<usize>` of length `pairs.len()` in the **original** input order.
pub fn pack_bracket_levels(pairs: &[(f64, f64)]) -> Vec<usize> {
    let n = pairs.len();
    if n == 0 {
        return Vec::new();
    }

    // Normalize intervals and track finite coordinate scale for relative overlap tolerance.
    let mut order: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(n);
    let mut global_min = f64::INFINITY;
    let mut global_max = f64::NEG_INFINITY;
    let mut max_abs = 0.0_f64;
    for (idx, &(a, b)) in pairs.iter().enumerate() {
        if a.is_finite() && b.is_finite() {
            let lo = a.min(b);
            let hi = a.max(b);
            global_min = global_min.min(lo);
            global_max = global_max.max(hi);
            max_abs = max_abs.max(lo.abs()).max(hi.abs());
            order.push((idx, lo, hi, hi - lo));
        }
    }

    let global_span = if global_min.is_finite() && global_max.is_finite() {
        let span = global_max - global_min;
        if span.is_finite() { span } else { max_abs }
    } else {
        0.0
    };
    let eps = if max_abs == 0.0 {
        INTERVAL_OVERLAP_EPS
    } else {
        (INTERVAL_OVERLAP_EPS * global_span).max(64.0 * f64::EPSILON * max_abs)
    };

    order.sort_by(|lhs, rhs| {
        lhs.3
            .total_cmp(&rhs.3)
            .then_with(|| lhs.1.total_cmp(&rhs.1))
            .then_with(|| lhs.0.cmp(&rhs.0))
    });

    let mut levels = vec![0usize; n];
    // tiers[level] holds the normalized (lo, hi) intervals already placed on that tier.
    let mut tiers: Vec<Vec<(f64, f64)>> = Vec::new();

    for (orig_idx, lo, hi, _) in order {
        // Disallow tier inversion: never place a bracket below any already-placed bracket
        // whose interior it strictly overlaps (preserving compact packing for endpoint-touching chains).
        let min_tier = tiers
            .iter()
            .enumerate()
            .filter(|(_, placed)| {
                placed
                    .iter()
                    .any(|&(p_lo, p_hi)| lo < p_hi - eps && hi > p_lo + eps)
            })
            .map(|(t, _)| t + 1)
            .last()
            .unwrap_or(0);

        let tier_idx = if let Some((t, placed)) =
            tiers
                .iter_mut()
                .enumerate()
                .skip(min_tier)
                .find(|(_, placed)| {
                    !placed
                        .iter()
                        .any(|&(p_lo, p_hi)| lo <= p_hi + eps && hi >= p_lo - eps)
                }) {
            placed.push((lo, hi));
            t
        } else {
            tiers.push(vec![(lo, hi)]);
            tiers.len() - 1
        };
        levels[orig_idx] = tier_idx;
    }

    levels
}

// ============================================================================
// AxesSpec Data Bounds Inspection & Bracket Emission
// ============================================================================

/// Inspect existing series and patches on `ax` to estimate `(data_ymin, data_ymax, has_zero_bar)`
/// over values whose transformed y-coordinate under `yscale` is finite.
fn estimate_data_y_bounds(ax: &AxesSpec, yscale: &ScaleKind) -> (Option<(f64, f64)>, bool) {
    struct Bounds<'a> {
        ymin: f64,
        ymax: f64,
        yscale: &'a ScaleKind,
    }
    impl Bounds<'_> {
        #[inline]
        fn push(&mut self, y: f64) {
            if y.is_finite() && scale_forward(y, self.yscale).is_finite() {
                self.ymin = self.ymin.min(y);
                self.ymax = self.ymax.max(y);
            }
        }
        #[inline]
        fn push_slice(&mut self, ys: &[f64]) {
            for &y in ys {
                self.push(y);
            }
        }
        #[inline]
        fn push_span(&mut self, positions: &[f64], width: f64) {
            let half = 0.5 * width.abs();
            for &p in positions {
                self.push(p - half);
                self.push(p + half);
            }
        }
    }

    let mut bounds = Bounds {
        ymin: f64::INFINITY,
        ymax: f64::NEG_INFINITY,
        yscale,
    };
    let mut has_zero_bar = false;
    let zero_valid = scale_forward(0.0, yscale).is_finite();

    for s in &ax.series {
        match s {
            SeriesSpec::Line { y, .. }
            | SeriesSpec::Scatter { y, .. }
            | SeriesSpec::HexBin { y, .. }
            | SeriesSpec::StreamPlot { y, .. }
            | SeriesSpec::Barbs { y, .. }
            | SeriesSpec::TriColor { y, .. }
            | SeriesSpec::TriContour { y, .. }
            | SeriesSpec::Contour { y, .. } => bounds.push_slice(y),
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                if *horizontal {
                    bounds.push_span(positions, *width);
                } else {
                    for (i, &h) in heights.iter().enumerate() {
                        let base = bottoms
                            .as_ref()
                            .and_then(|bs| bs.get(i).copied())
                            .filter(|v| v.is_finite())
                            .unwrap_or(0.0);
                        if base == 0.0 && h >= 0.0 && zero_valid {
                            has_zero_bar = true;
                        }
                        bounds.push(base);
                        bounds.push(base + h);
                    }
                }
            }
            SeriesSpec::BoxPlot {
                groups,
                positions,
                width,
                horizontal,
                ..
            } => {
                if *horizontal {
                    bounds.push_span(positions, *width);
                } else {
                    for g in groups {
                        bounds.push_slice(&g.values);
                    }
                }
            }
            SeriesSpec::ViolinPlot {
                groups,
                positions,
                width,
                horizontal,
                ..
            } => {
                if *horizontal {
                    bounds.push_span(positions, *width);
                } else {
                    for g in groups {
                        bounds.push_slice(&g.values);
                    }
                }
            }
            SeriesSpec::FillBetween { y1, y2, .. } => {
                bounds.push_slice(y1);
                bounds.push_slice(y2);
            }
            SeriesSpec::ErrorBar { y, yerr, .. } => {
                for (i, &yv) in y.iter().enumerate() {
                    bounds.push(yv);
                    if let Some(err) = yerr
                        .as_ref()
                        .and_then(|e| e.get(i).copied())
                        .filter(|v| v.is_finite())
                    {
                        let ae = err.abs();
                        bounds.push(yv - ae);
                        bounds.push(yv + ae);
                    }
                }
            }
            SeriesSpec::Stem { y, baseline, .. } => {
                bounds.push(*baseline);
                bounds.push_slice(y);
            }
            SeriesSpec::QuadMesh { y_edges, .. } => bounds.push_slice(y_edges),
            SeriesSpec::Image {
                extent: Some([_, _, ey0, ey1]),
                ..
            } => {
                bounds.push(*ey0);
                bounds.push(*ey1);
            }
            SeriesSpec::GeoRaster { y_bounds, .. } => {
                bounds.push(y_bounds.0);
                bounds.push(y_bounds.1);
            }
            _ => {}
        }
    }

    for patch in &ax.patches {
        match patch {
            PatchSpec::Rect { y, height, .. } => {
                bounds.push(*y);
                bounds.push(*y + *height);
            }
            PatchSpec::Polygon { points, .. } => {
                for pt in points {
                    bounds.push(pt[1]);
                }
            }
            PatchSpec::Circle { cy, radius, .. } => {
                let r = radius.abs();
                bounds.push(*cy - r);
                bounds.push(*cy + r);
            }
            _ => {}
        }
    }

    let range =
        (bounds.ymin.is_finite() && bounds.ymax.is_finite()).then_some((bounds.ymin, bounds.ymax));
    (range, has_zero_bar)
}

/// Resolve the display label for a bracket, returning `None` if it should be hidden under `hide_ns`.
fn resolve_bracket_label(bracket: &StatBracket, cfg: &StatBracketConfig) -> Option<Option<String>> {
    let alpha = bio_clean_pos(cfg.alpha, 0.05);

    if cfg.hide_ns {
        if let Some(p) = bracket.pvalue
            && (!p.is_finite() || p < 0.0 || p >= alpha)
        {
            return None;
        }
        if bracket.pvalue.is_none()
            && let Some(ref lbl) = bracket.label
            && lbl.trim().eq_ignore_ascii_case("ns")
        {
            return None;
        }
    }

    if let Some(ref lbl) = bracket.label {
        let trimmed = lbl.trim();
        return Some((!trimmed.is_empty()).then(|| lbl.clone()));
    }

    if let Some(p) = bracket.pvalue {
        let formatted = cfg.pvalue_format.format(p);
        return Some((!formatted.trim().is_empty()).then_some(formatted));
    }

    Some(None)
}

/// Emit publication-ready statistical significance brackets and labels into `ax`.
///
/// For each visible bracket:
/// 1. Packs auto-placed brackets into non-overlapping vertical tiers via [`pack_bracket_levels`].
/// 2. Draws a crisp 4-point inverted-U polyline (`SeriesSpec::Line`) with downward ticks
///    at `x1` and `x2`.
/// 3. Places a centered significance annotation (`AnnotationSpec`) directly above the
///    horizontal bar using `TextAlign::Center` and `TextVAlign::Bottom`.
/// 4. When `cfg.auto_expand_ylim` is enabled, expands `ax.config.ylim` upward so all
///    brackets and significance labels sit cleanly inside the axes frame with headroom.
pub fn apply_stat_brackets(
    ax: &mut AxesSpec,
    brackets: &[StatBracket],
    cfg: &StatBracketConfig,
    theme: &Theme,
) {
    if brackets.is_empty() {
        return;
    }

    // Filter out non-finite x-coordinates and hidden non-significant brackets before packing.
    let visible: Vec<(&StatBracket, Option<String>)> = brackets
        .iter()
        .filter(|br| br.x1.is_finite() && br.x2.is_finite())
        .filter_map(|br| resolve_bracket_label(br, cfg).map(|lbl| (br, lbl)))
        .collect();
    if visible.is_empty() {
        return;
    }

    let xscale = ax.config.xscale.clone();
    let yscale = ax.config.yscale.clone();
    let fwd_y = |v: f64| {
        v.is_finite()
            .then(|| scale_forward(v, &yscale))
            .filter(|t| t.is_finite())
    };

    // Pack only brackets without a scale-valid explicit y-override so explicit brackets don't waste tiers,
    // while brackets with scale-invalid explicit y (e.g. y <= 0 on Log/Inverse) still get packed cleanly.
    let auto_indices: Vec<usize> = visible
        .iter()
        .enumerate()
        .filter_map(|(i, (br, _))| br.y.and_then(fwd_y).is_none().then_some(i))
        .collect();
    let auto_pairs: Vec<(f64, f64)> = auto_indices
        .iter()
        .map(|&i| (visible[i].0.x1, visible[i].0.x2))
        .collect();
    let auto_tiers = pack_bracket_levels(&auto_pairs);

    let mut tier_for_visible = vec![0usize; visible.len()];
    for (&vis_idx, &tier) in auto_indices.iter().zip(auto_tiers.iter()) {
        tier_for_visible[vis_idx] = tier;
    }

    // Estimate existing data y-range and compute spacing in transformed y-scale space.
    let (data_bounds, has_zero_bar) = estimate_data_y_bounds(ax, &yscale);

    let explicit_y_minmax = visible
        .iter()
        .filter_map(|(br, _)| br.y.filter(|&v| fwd_y(v).is_some()))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });

    let (ref_ymin, ref_ymax) = match data_bounds {
        Some(bounds) => bounds,
        None => match ax.config.ylim {
            Some((ylo, yhi)) if fwd_y(ylo).is_some() && fwd_y(yhi).is_some() => {
                (ylo.min(yhi), ylo.max(yhi))
            }
            _ if explicit_y_minmax.0.is_finite() && explicit_y_minmax.1.is_finite() => {
                explicit_y_minmax
            }
            Some((ylo, yhi)) => match (fwd_y(ylo).is_some(), fwd_y(yhi).is_some()) {
                (true, false) => (ylo, ylo),
                (false, true) => (yhi, yhi),
                _ => (0.0, 1.0),
            },
            None => (0.0, 1.0),
        },
    };

    let (t_min, t_max) = match (fwd_y(ref_ymin), fwd_y(ref_ymax)) {
        (Some(a), Some(b)) => (a.min(b), a.max(b)),
        (None, Some(b)) => (b, b),
        (Some(a), None) => (a, a),
        (None, None) => (0.0, 1.0),
    };

    // Use existing ylim span as a fallback if all data points share the same y-value.
    let mut t_span = (t_max - t_min).abs();
    if t_span <= 1e-12
        && let Some((ylo, yhi)) = ax.config.ylim
        && let (Some(ty0), Some(ty1)) = (fwd_y(ylo), fwd_y(yhi))
    {
        t_span = (ty1 - ty0).abs();
    }
    if !t_span.is_finite() || t_span <= 1e-12 {
        t_span = if t_max.abs() > 1e-9 {
            t_max.abs() * 0.25
        } else {
            1.0
        };
    }

    let t_tip_h = bio_clean_nonneg(cfg.tip_height_frac, 0.025) * t_span;
    let t_tier_step = bio_clean_nonneg(cfg.tier_step_frac, 0.09) * t_span;
    let base_frac = bio_clean_nonneg(cfg.base_offset_frac, 0.06);
    let t_text_off = bio_clean_nonneg(cfg.text_offset_frac, 0.015) * t_span;
    let headroom_frac = bio_clean_nonneg(cfg.top_headroom_frac, 0.08);

    let t_base = cfg
        .y_base
        .and_then(fwd_y)
        .unwrap_or_else(|| t_max + base_frac * t_span);

    let line_color = cfg.color.unwrap_or(theme.label_color);
    let text_color = cfg.text_color.unwrap_or(line_color);
    let linewidth = bio_clean_pos(cfg.linewidth, 0.9);
    let fontsize = bio_clean_pos(cfg.fontsize, 8.5);

    let mut highest_t = t_max;

    for (vis_idx, (br, label_opt)) in visible.iter().enumerate() {
        let (x_lo, x_hi) = (br.x1.min(br.x2), br.x1.max(br.x2));
        let t_bar =
            br.y.and_then(fwd_y)
                .unwrap_or_else(|| t_base + (tier_for_visible[vis_idx] as f64) * t_tier_step);

        let t_text = t_bar + t_text_off;
        let y_bar = scale_inverse(t_bar, &yscale);
        let y_tip = scale_inverse(t_bar - t_tip_h, &yscale);
        let y_text = scale_inverse(t_text, &yscale);

        if !y_bar.is_finite() || !y_tip.is_finite() {
            continue;
        }

        // Crisp 4-point inverted-U bracket polyline with downward ticks at x_lo and x_hi.
        bio_push_line(
            ax,
            vec![x_lo, x_lo, x_hi, x_hi],
            vec![y_tip, y_bar, y_bar, y_tip],
            line_color,
            linewidth,
            cfg.linestyle,
            1.0,
            None,
            StepMode::None,
            cfg.zorder,
        );

        let top_t_for_bracket = if let Some(text) = label_opt {
            if y_text.is_finite() {
                let tx_lo = scale_forward(x_lo, &xscale);
                let tx_hi = scale_forward(x_hi, &xscale);
                let x_mid = (tx_lo.is_finite() && tx_hi.is_finite())
                    .then(|| scale_inverse(0.5 * (tx_lo + tx_hi), &xscale))
                    .filter(|v| v.is_finite())
                    .unwrap_or_else(|| 0.5 * (x_lo + x_hi));
                bio_push_text(
                    ax,
                    text.clone(),
                    x_mid,
                    y_text,
                    text_color,
                    fontsize,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                    cfg.font_weight,
                    0.0,
                );
            }
            t_text
        } else {
            t_bar
        };

        highest_t = highest_t.max(top_t_for_bracket);
    }

    // Auto-expand ylim headroom so topmost brackets and labels are never clipped.
    if cfg.auto_expand_ylim {
        let needed_hi = scale_inverse(highest_t + headroom_frac * t_span, &yscale);
        if needed_hi.is_finite() {
            match ax.config.ylim {
                Some((ylo, yhi)) if ylo.is_finite() && yhi.is_finite() => {
                    if yhi >= ylo && needed_hi > yhi {
                        ax.config.ylim = Some((ylo, needed_hi));
                    } else if ylo > yhi && needed_hi > ylo {
                        ax.config.ylim = Some((needed_hi, yhi));
                    }
                }
                _ => {
                    let lo = if has_zero_bar
                        && ref_ymin == 0.0
                        && scale_forward(0.0, &yscale).is_finite()
                    {
                        0.0
                    } else {
                        let padded = scale_inverse(t_min - 0.05 * t_span, &yscale);
                        if padded.is_finite() { padded } else { ref_ymin }
                    };
                    if lo.is_finite() && needed_hi > lo {
                        ax.config.ylim = Some((lo, needed_hi));
                    }
                }
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scale::ScaleKind;
    use crate::spec::GridCell;
    use plotato_style::Theme;
    use std::f64::consts::PI;

    #[test]
    fn welch_ttest_matches_textbook_and_scipy_values() {
        // Case 1: Balanced samples with unequal variance (SciPy reference: p = 0.0077586112)
        let a1 = [
            27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7,
            21.4,
        ];
        let b1 = [
            27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 24.2, 22.9, 23.7,
            24.2,
        ];
        let p1 = welch_ttest_pvalue(&a1, &b1).expect("valid Welch p-value");
        assert!(
            (p1 - 0.007_758_611_218_291_672).abs() < 1e-6,
            "case 1 expected ~0.0077586, got {p1}"
        );

        // Case 2: Unequal sample sizes and variances (SciPy reference: p = 0.0359722710)
        let a2 = [19.8, 20.4, 19.6, 17.8, 18.5, 18.9, 18.3, 18.9, 19.5, 22.0];
        let b2 = [
            28.2, 26.6, 20.1, 23.3, 25.2, 22.1, 17.7, 27.6, 20.6, 13.7, 23.2, 17.5, 20.6, 18.0,
            23.9, 21.6, 24.3, 20.4, 24.0, 13.2,
        ];
        let p2 = welch_ttest_pvalue(&a2, &b2).expect("valid Welch p-value");
        assert!(
            (p2 - 0.035_972_271_029_796_85).abs() < 1e-6,
            "case 2 expected ~0.0359723, got {p2}"
        );

        // Case 3: Small sample sizes (n1=3, n2=4; SciPy reference: p = 0.0097609612)
        let a3 = [1.0, 2.0, 3.0];
        let b3 = [4.0, 5.5, 6.0, 7.5];
        let p3 = welch_ttest_pvalue(&a3, &b3).expect("valid Welch p-value");
        assert!(
            (p3 - 0.009_760_961_159_941_135).abs() < 1e-6,
            "case 3 expected ~0.0097610, got {p3}"
        );

        // Case 4: Identical groups => p = 1.0
        let a4 = [1.0, 2.0, 3.0, 4.0];
        let p4 = welch_ttest_pvalue(&a4, &a4).expect("identical groups");
        assert!(
            (p4 - 1.0).abs() < 1e-12,
            "identical groups expected 1.0, got {p4}"
        );

        // Case 5: Extreme tail significance (SciPy reference: p = 2.407933e-18)
        let a5 = [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 10.1, 10.0];
        let b5 = [15.0, 15.2, 14.8, 15.1, 14.9, 15.3, 15.0, 14.9];
        let p5 = welch_ttest_pvalue(&a5, &b5).expect("extreme tail p-value");
        assert!(
            ((p5 - 2.407_932_997_155_14e-18) / 2.407_932_997_155_14e-18).abs() < 1e-4,
            "case 5 expected ~2.4079e-18, got {p5:e}"
        );
    }

    #[test]
    fn welch_ttest_handles_nan_inf_and_degenerate_inputs() {
        assert!(welch_ttest_pvalue(&[], &[1.0, 2.0]).is_none());
        assert!(welch_ttest_pvalue(&[1.0], &[1.0, 2.0]).is_none());
        assert!(welch_ttest_pvalue(&[f64::NAN, 1.0], &[2.0, 3.0]).is_none());

        // Ignores NaN / Inf cleanly and matches filtered samples.
        let a_dirty = [1.0, f64::NAN, 2.0, f64::INFINITY, 3.0];
        let b_dirty = [4.0, 5.5, f64::NEG_INFINITY, 6.0, 7.5];
        let p_dirty = welch_ttest_pvalue(&a_dirty, &b_dirty).expect("filtered p-value");
        let p_clean = welch_ttest_pvalue(&[1.0, 2.0, 3.0], &[4.0, 5.5, 6.0, 7.5]).unwrap();
        assert!((p_dirty - p_clean).abs() < 1e-12);

        // Zero-variance groups: identical constants => 1.0, distinct constants => 0.0.
        assert_eq!(
            welch_ttest_pvalue(&[5.0, 5.0, 5.0], &[5.0, 5.0, 5.0]),
            Some(1.0)
        );
        assert_eq!(
            welch_ttest_pvalue(&[5.0, 5.0, 5.0], &[6.0, 6.0, 6.0]),
            Some(0.0)
        );
    }

    #[test]
    fn mann_whitney_exact_ties_and_asymptotic_accuracy() {
        // Exact small-sample separated (n1=5, n2=5): 2 / C(10,5) = 2/252 = 0.0079365079
        let p_sep = mann_whitney_u_pvalue(&[1.0, 2.0, 3.0, 4.0, 5.0], &[6.0, 7.0, 8.0, 9.0, 10.0])
            .expect("exact separated");
        assert!(
            (p_sep - 2.0 / 252.0).abs() < 1e-12,
            "exact separated expected {}, got {p_sep}",
            2.0 / 252.0
        );

        // Exact small-sample overlapping (n1=4, n2=5; SciPy exact reference: 52/126 = 0.4126984127)
        let p_ov = mann_whitney_u_pvalue(&[1.0, 3.0, 5.0, 7.0], &[2.0, 4.0, 6.0, 8.0, 9.0])
            .expect("exact overlap");
        assert!(
            (p_ov - 52.0 / 126.0).abs() < 1e-12,
            "exact overlap expected {}, got {p_ov}",
            52.0 / 126.0
        );

        // Tie-corrected continuity-corrected normal approximation (SciPy reference: 0.0621104744)
        let a_ties = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 5.0];
        let b_ties = [2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0];
        let p_ties = mann_whitney_u_pvalue(&a_ties, &b_ties).expect("tied MWU");
        assert!(
            (p_ties - 0.062_110_474_423_939_81).abs() < 1e-6,
            "tied MWU expected ~0.0621105, got {p_ties}"
        );

        // Large sample asymptotic (n1=25, n2=25; SciPy reference: 0.0179257774)
        let a_lg: Vec<f64> = (0..25).map(|i| (2 * i) as f64).collect();
        let b_lg: Vec<f64> = (0..25).map(|i| (2 * i) as f64 + 10.5).collect();
        let p_lg = mann_whitney_u_pvalue(&a_lg, &b_lg).expect("large MWU");
        assert!(
            (p_lg - 0.017_925_777_357_406_476).abs() < 1e-6,
            "large MWU expected ~0.0179258, got {p_lg}"
        );

        // All values identical => variance is 0 => p = 1.0 (no division by zero).
        assert_eq!(
            mann_whitney_u_pvalue(&[3.0, 3.0, 3.0], &[3.0, 3.0, 3.0]),
            Some(1.0)
        );
        // Empty or all-NaN returns None.
        assert!(mann_whitney_u_pvalue(&[], &[1.0, 2.0]).is_none());
        assert!(mann_whitney_u_pvalue(&[f64::NAN], &[1.0]).is_none());
    }

    #[test]
    fn format_pvalue_stars_and_scientific_thresholds() {
        assert_eq!(format_pvalue_stars(0.25), "ns");
        assert_eq!(format_pvalue_stars(0.05), "ns");
        assert_eq!(format_pvalue_stars(0.049), "*");
        assert_eq!(format_pvalue_stars(0.01), "*");
        assert_eq!(format_pvalue_stars(0.0099), "**");
        assert_eq!(format_pvalue_stars(0.001), "**");
        assert_eq!(format_pvalue_stars(0.0009), "***");
        assert_eq!(format_pvalue_stars(1e-4), "***");
        assert_eq!(format_pvalue_stars(9.9e-5), "****");
        assert_eq!(format_pvalue_stars(0.0), "****");
        assert_eq!(format_pvalue_stars(f64::NAN), "ns");
        assert_eq!(format_pvalue_stars(-0.01), "ns");

        assert_eq!(format_pvalue_scientific(0.423), "p = 0.42");
        assert_eq!(format_pvalue_scientific(0.0456), "p = 0.046");
        assert_eq!(format_pvalue_scientific(0.00421), "p = 0.0042");
        assert_eq!(format_pvalue_scientific(1.234e-4), "p = 1.23e-4");
        assert_eq!(format_pvalue_scientific(9.999e-5), "p = 1.00e-4");
        assert_eq!(format_pvalue_scientific(0.0), "p < 1e-300");
        assert_eq!(format_pvalue_scientific(f64::NAN), "p = NaN");
    }

    #[test]
    fn pack_bracket_levels_is_non_overlapping_and_span_ordered() {
        // Empty input.
        assert!(pack_bracket_levels(&[]).is_empty());

        // Disjoint intervals share tier 0; spanning interval goes to tier 1.
        let pairs = [(0.0, 3.0), (0.0, 1.0), (2.0, 3.0)];
        let levels = pack_bracket_levels(&pairs);
        assert_eq!(levels, vec![1, 0, 0]);

        // Reversed endpoints are normalized; adjacent intervals sharing x=1 do not collide.
        let adj = [(2.0, 0.0), (1.0, 0.0), (1.0, 2.0)];
        let adj_levels = pack_bracket_levels(&adj);
        assert_eq!(adj_levels[1], 0);
        assert_eq!(adj_levels[2], 1);
        assert_eq!(adj_levels[0], 2);

        // General invariant check: no two intervals assigned the same tier overlap.
        let many = [
            (0.0, 4.0),
            (0.0, 1.0),
            (1.0, 2.0),
            (2.0, 3.0),
            (3.0, 4.0),
            (0.0, 2.0),
            (2.0, 4.0),
            (1.0, 3.0),
        ];
        let many_levels = pack_bracket_levels(&many);
        for i in 0..many.len() {
            for j in (i + 1)..many.len() {
                if many_levels[i] == many_levels[j] {
                    let (a_lo, a_hi) = (many[i].0.min(many[i].1), many[i].0.max(many[i].1));
                    let (b_lo, b_hi) = (many[j].0.min(many[j].1), many[j].0.max(many[j].1));
                    assert!(
                        a_hi < b_lo || b_hi < a_lo,
                        "intervals {:?} and {:?} overlapped on tier {}",
                        many[i],
                        many[j],
                        many_levels[i]
                    );
                }
            }
        }
    }

    fn test_axes() -> AxesSpec {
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
    fn apply_stat_brackets_emits_u_polylines_labels_and_expands_ylim() {
        let theme = Theme::default();
        let mut ax = test_axes();
        ax.add_bar(vec![0.0, 1.0, 2.0], vec![4.0, 8.0, 10.0], 0.6, None, &theme);

        let brackets = vec![
            StatBracket::with_pvalue(0.0, 2.0, 2e-5),
            StatBracket::with_pvalue(0.0, 1.0, 0.008),
            StatBracket::with_pvalue(1.0, 2.0, 0.25),
        ];
        let cfg = StatBracketConfig::default();
        apply_stat_brackets(&mut ax, &brackets, &cfg, &theme);

        // 1 bar series + 3 bracket polyline series.
        assert_eq!(ax.series.len(), 4);
        assert_eq!(ax.annotations.len(), 3);

        // Verify each bracket is a 4-point inverted-U polyline (tips below horizontal bar).
        for series in &ax.series[1..] {
            match series {
                SeriesSpec::Line { x, y, .. } => {
                    assert_eq!(x.len(), 4);
                    assert_eq!(y.len(), 4);
                    assert_eq!(x[0], x[1]);
                    assert_eq!(x[2], x[3]);
                    assert!(x[0] < x[3]);
                    assert_eq!(y[0], y[3]);
                    assert_eq!(y[1], y[2]);
                    assert!(y[1] > y[0], "horizontal bar must sit above downward tips");
                    assert!(y[0] > 10.0, "tips must clear the highest bar (10.0)");
                }
                other => panic!("expected SeriesSpec::Line for bracket, got {other:?}"),
            }
        }

        // Verify centered annotation texts and vertical ordering.
        assert_eq!(ax.annotations[0].text, "****");
        assert_eq!(ax.annotations[1].text, "**");
        assert_eq!(ax.annotations[2].text, "ns");
        assert!((ax.annotations[0].x - 1.0).abs() < 1e-12);
        assert!((ax.annotations[1].x - 0.5).abs() < 1e-12);
        assert!((ax.annotations[2].x - 1.5).abs() < 1e-12);
        assert!(ax.annotations[0].y > ax.annotations[2].y);
        assert!(ax.annotations[2].y > ax.annotations[1].y);

        // Auto-expanded ylim must clear the highest label and keep bar baseline at 0.
        let (ylo, yhi) = ax.config.ylim.expect("ylim should be auto-expanded");
        assert_eq!(ylo, 0.0);
        assert!(yhi > ax.annotations[0].y);
    }

    #[test]
    fn apply_stat_brackets_hide_ns_and_log_scale_work_cleanly() {
        let theme = Theme::default();
        let mut ax = test_axes();
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        ax.add_scatter(vec![0.0, 1.0, 2.0], vec![1.0, 10.0, 100.0], None, &theme);

        let brackets = vec![
            StatBracket::with_pvalue(0.0, 1.0, 0.42),
            StatBracket::with_pvalue(0.0, 2.0, 0.002),
            StatBracket::with_label(f64::NAN, 1.0, "*"),
        ];
        let cfg = StatBracketConfig {
            hide_ns: true,
            pvalue_format: PValueFormat::Scientific,
            ..Default::default()
        };
        apply_stat_brackets(&mut ax, &brackets, &cfg, &theme);

        // Only the significant finite bracket is emitted (1 scatter + 1 bracket).
        assert_eq!(ax.series.len(), 2);
        assert_eq!(ax.annotations.len(), 1);
        assert_eq!(ax.annotations[0].text, "p = 0.0020");

        let (ylo, yhi) = ax.config.ylim.expect("log ylim expanded");
        assert!(ylo > 0.0 && ylo < 1.0);
        assert!(yhi > 100.0 && yhi > ax.annotations[0].y);
    }

    #[test]
    fn apply_stat_brackets_from_samples_explicit_y_and_empty_inputs() {
        let theme = Theme::default();
        let mut ax = test_axes();
        // Empty brackets on empty axes is a clean no-op.
        apply_stat_brackets(&mut ax, &[], &StatBracketConfig::default(), &theme);
        assert!(ax.series.is_empty());
        assert!(ax.annotations.is_empty());

        // Construct directly from raw samples and explicit y override.
        let ctrl = [10.0, 10.4, 9.8, 10.2, 10.1, 9.9];
        let treat = [14.1, 14.5, 13.8, 14.2, 14.0, 14.4];
        let br = StatBracket::from_samples(0.0, 1.0, &ctrl, &treat, StatTestKind::WelchT)
            .expect("welch bracket")
            .at_y(16.0);
        let cfg = StatBracketConfig {
            pvalue_format: PValueFormat::Both,
            ..Default::default()
        };
        apply_stat_brackets(&mut ax, &[br], &cfg, &theme);

        assert_eq!(ax.series.len(), 1);
        assert_eq!(ax.annotations.len(), 1);
        assert!(ax.annotations[0].text.starts_with("**** (p = "));
        if let SeriesSpec::Line { y, .. } = &ax.series[0] {
            assert!((y[1] - 16.0).abs() < 1e-12);
        } else {
            panic!("expected bracket line series");
        }
    }

    #[test]
    fn apply_stat_brackets_log_and_inverse_bar_scales_do_not_collapse() {
        let theme = Theme::default();

        // Log10 vertical bar chart: default bar base=0.0 must not collapse y-bounds.
        let mut ax_log = test_axes();
        ax_log.config.yscale = ScaleKind::Log { base: 10.0 };
        ax_log.add_bar(
            vec![0.0, 1.0, 2.0],
            vec![10.0, 100.0, 1000.0],
            0.6,
            None,
            &theme,
        );
        let brackets = vec![
            StatBracket::with_pvalue(0.0, 1.0, 0.01),
            StatBracket::with_pvalue(0.0, 2.0, 1e-4),
        ];
        apply_stat_brackets(
            &mut ax_log,
            &brackets,
            &StatBracketConfig::default(),
            &theme,
        );

        assert_eq!(ax_log.series.len(), 3);
        assert_eq!(ax_log.annotations.len(), 2);
        for series in &ax_log.series[1..] {
            if let SeriesSpec::Line { y, .. } = series {
                assert!(
                    y[0] > 1000.0 && y[1] > y[0],
                    "log bar bracket must sit above 1000.0, got tips={} bar={}",
                    y[0],
                    y[1]
                );
            } else {
                panic!("expected bracket line");
            }
        }
        let (ylo, yhi) = ax_log.config.ylim.expect("log bar ylim");
        assert!(
            ylo > 0.0 && ylo < 10.0,
            "log ylim lower must be >0, got {ylo}"
        );
        assert!(
            yhi > 1000.0 && yhi > ax_log.annotations[1].y,
            "log ylim upper must clear labels, got {yhi}"
        );

        // Scatter with non-positive points on log scale ignores <=0 points.
        let mut ax_mixed = test_axes();
        ax_mixed.config.yscale = ScaleKind::Log { base: 10.0 };
        ax_mixed.add_scatter(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![-5.0, 0.0, 10.0, 500.0],
            None,
            &theme,
        );
        apply_stat_brackets(
            &mut ax_mixed,
            &[StatBracket::with_label(2.0, 3.0, "*")],
            &StatBracketConfig::default(),
            &theme,
        );
        if let SeriesSpec::Line { y, .. } = &ax_mixed.series[1] {
            assert!(
                y[1] > 500.0,
                "mixed log bracket must clear 500.0, got {}",
                y[1]
            );
        }
        let (mlo, mhi) = ax_mixed.config.ylim.expect("mixed log ylim");
        assert!(mlo > 0.0 && mhi > 500.0);

        // Inverse y-scale vertical bar chart: base=0.0 is scale-invalid and must be skipped.
        let mut ax_inv = test_axes();
        ax_inv.config.yscale = ScaleKind::Inverse;
        ax_inv.add_bar(vec![0.0, 1.0], vec![1.0, 2.0], 0.6, None, &theme);
        apply_stat_brackets(
            &mut ax_inv,
            &[StatBracket::with_label(0.0, 1.0, "**")],
            &StatBracketConfig::default(),
            &theme,
        );
        assert_eq!(
            ax_inv.series.len(),
            2,
            "inverse bar bracket must be emitted"
        );
        assert_eq!(ax_inv.annotations.len(), 1);
        if let SeriesSpec::Line { y, .. } = &ax_inv.series[1] {
            assert!(y[1] > 2.0 && y[1].is_finite(), "inverse bar y={}", y[1]);
        }
        let (ilo, ihi) = ax_inv.config.ylim.expect("inverse bar ylim");
        assert!(ilo > 0.0 && ihi > 2.0 && ihi > ax_inv.annotations[0].y);
    }

    #[test]
    fn welch_ttest_handles_extreme_magnitudes_without_overflow_or_underflow() {
        let a_ref = [1.0, 2.0, 3.0];
        let b_ref = [4.0, 5.5, 6.0, 7.5];
        let p_ref = welch_ttest_pvalue(&a_ref, &b_ref).expect("reference p-value");

        for &scale in &[
            1e-300, 1e-200, 1e-100, 1e-82, 1e-80, 1e80, 1e100, 1e200, 1e300,
        ] {
            let a: Vec<f64> = a_ref.iter().map(|&v| v * scale).collect();
            let b: Vec<f64> = b_ref.iter().map(|&v| v * scale).collect();
            let p = welch_ttest_pvalue(&a, &b)
                .unwrap_or_else(|| panic!("expected Some(p) at scale {scale:e}"));
            assert!(
                (p - p_ref).abs() < 1e-12,
                "scale {scale:e}: expected {p_ref}, got {p}"
            );
        }

        // Subnormal scale still produces a finite, accurate p-value.
        let sub_scale = 1e-315;
        let a_sub: Vec<f64> = a_ref.iter().map(|&v| v * sub_scale).collect();
        let b_sub: Vec<f64> = b_ref.iter().map(|&v| v * sub_scale).collect();
        let p_sub = welch_ttest_pvalue(&a_sub, &b_sub).expect("subnormal Welch p-value");
        assert!(
            (p_sub - p_ref).abs() < 1e-5,
            "subnormal scale expected ~{p_ref}, got {p_sub}"
        );
    }

    #[test]
    fn pack_bracket_levels_handles_extreme_x_scales_and_prevents_tier_inversion() {
        // Picomolar scale: disjoint intervals share tier 0, touching intervals separate.
        let pico_disjoint = [(1e-12, 2e-12), (3e-12, 4e-12), (5e-12, 6e-12)];
        assert_eq!(pack_bracket_levels(&pico_disjoint), vec![0, 0, 0]);
        let pico_touching = [(1e-12, 2e-12), (2e-12, 3e-12)];
        assert_eq!(pack_bracket_levels(&pico_touching), vec![0, 1]);

        // Large-scale Unix timestamps (~1.7e9): 1-ULP noise at shared endpoint still overlaps,
        // while 1-second disjoint brackets still pack onto tier 0.
        let ts0 = 1_700_000_000.0;
        let ts_jitter = [
            (ts0, ts0 + 86_400.0),
            (ts0 + 86_400.0 + 3e-7, ts0 + 172_800.0 + 3e-7),
        ];
        assert_eq!(pack_bracket_levels(&ts_jitter), vec![0, 1]);
        let ts_disjoint = [(ts0, ts0 + 1.0), (ts0 + 2.0, ts0 + 3.0)];
        assert_eq!(pack_bracket_levels(&ts_disjoint), vec![0, 0]);

        // All-zero fallback still separates overlapping degenerate intervals.
        assert_eq!(pack_bracket_levels(&[(0.0, 0.0), (0.0, 0.0)]), vec![0, 1]);

        // Tier inversion regression cases: wider overlapping bracket must sit ABOVE narrower one.
        let inv1 = [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0)];
        assert_eq!(pack_bracket_levels(&inv1), vec![0, 1, 2]);

        let inv2 = [(0.0, 1.0), (1.0, 2.0), (1.2, 2.8)];
        assert_eq!(pack_bracket_levels(&inv2), vec![0, 1, 2]);

        // Endpoint-touching chain retains compact alternating [0, 1, 0, 1] packing.
        let chain = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)];
        assert_eq!(pack_bracket_levels(&chain), vec![0, 1, 0, 1]);
    }

    #[test]
    fn incomplete_beta_large_df_and_erfc_overflow_are_accurate() {
        // erfc_nonneg must never overflow to NaN for large finite x.
        for &x in &[27.5, 100.0, 1e155, f64::MAX] {
            let v = erfc_nonneg(x);
            assert_eq!(v, 0.0, "erfc_nonneg({x:e}) expected 0.0, got {v}");
        }

        // Compare two-sided Student's t survival probability I_{df/(df+t^2)}(df/2, 1/2)
        // against the asymptotic expansion erfc(t/sqrt(2)) + t*(t^2+1)/(2*sqrt(2*pi)*df)*exp(-t^2/2).
        for &df in &[1e8_f64, 1e12, 1e15, 1e20] {
            for &t in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
                let t2 = t * t;
                let denom = df + t2;
                let x = df / denom;
                let one_minus_x = t2 / denom;
                let p = regularized_incomplete_beta_pair(0.5 * df, 0.5, x, one_minus_x);
                let normal = erfc_nonneg(t / SQRT_2);
                let corr = t * (t2 + 1.0) * (-0.5 * t2).exp() / (2.0 * (2.0 * PI).sqrt() * df);
                let expected = normal + corr;
                let rel_err = (p - expected).abs() / expected;
                // O((t^4 / (4*df))^2) bounds the omitted second-order Student-t expansion term;
                // for df >= 1e12 this enforces < 1e-12 relative error.
                let tol = 1e-12_f64.max((t2 * t2 / (4.0 * df)).powi(2));
                assert!(
                    p.is_finite() && rel_err <= tol,
                    "df={df:e} t={t}: got {p:e}, expected {expected:e}, rel_err={rel_err:e}, tol={tol:e}"
                );
            }
        }
    }

    #[test]
    fn mann_whitney_large_n_ties_preserve_exact_precision() {
        // All-tied N = 500_010 previously bypassed var_u <= 0 due to f64 t^3 rounding.
        let a_all = vec![7.0; 250_005];
        let b_all = vec![7.0; 250_005];
        assert_eq!(mann_whitney_u_pvalue(&a_all, &b_all), Some(1.0));

        // Heavily tied sparse arrays: 250_000 zeros + 10 ones vs 250_000 zeros.
        let mut a_sparse = vec![0.0; 250_010];
        for v in a_sparse.iter_mut().skip(250_000) {
            *v = 1.0;
        }
        let b_sparse = vec![0.0; 250_000];
        let p = mann_whitney_u_pvalue(&a_sparse, &b_sparse).expect("sparse tied MWU");

        // Closed-form exact variance via u128:
        let n1: u128 = 250_010;
        let n2: u128 = 250_000;
        let n: u128 = n1 + n2;
        let t0: u128 = 500_000;
        let t1: u128 = 10;
        let var_num = n * (n * n - 1) - (t0 * (t0 * t0 - 1) + t1 * (t1 * t1 - 1));
        let var_u = ((n1 as f64) * (n2 as f64) / 12.0)
            * ((var_num as f64) / ((n as f64) * ((n - 1) as f64)));
        let diff = 1_250_000.0;
        let z = (diff - 0.5) / var_u.sqrt();
        let expected = erfc_nonneg(z / SQRT_2);
        assert!(
            (p - expected).abs() < 1e-13,
            "sparse tied MWU expected {expected:e}, got {p:e}"
        );
    }

    #[test]
    fn apply_stat_brackets_packs_scale_invalid_explicit_y_and_centers_nonlinear_x() {
        let theme = Theme::default();

        // Explicit-y brackets with scale-invalid y (<=0 on Log scale) must be packed,
        // not dropped onto tier 0 colliding with auto-placed brackets.
        let mut ax = test_axes();
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        ax.add_scatter(vec![0.0, 1.0], vec![1.0, 100.0], None, &theme);

        let brackets = vec![
            StatBracket::with_label(0.0, 1.0, "auto"),
            StatBracket::with_label(0.0, 1.0, "neg_y").at_y(-5.0),
            StatBracket::with_label(0.0, 1.0, "zero_y").at_y(0.0),
        ];
        apply_stat_brackets(&mut ax, &brackets, &StatBracketConfig::default(), &theme);

        assert_eq!(ax.series.len(), 4);
        let y_bars: Vec<f64> = ax.series[1..]
            .iter()
            .map(|s| match s {
                SeriesSpec::Line { y, .. } => y[1],
                _ => panic!("expected bracket line"),
            })
            .collect();
        assert!(
            y_bars[0] < y_bars[1] && y_bars[1] < y_bars[2],
            "invalid explicit-y brackets must pack onto distinct tiers, got {y_bars:?}"
        );

        // Nonlinear x-scale label centering: Log10 (1, 100) -> visual midpoint 10.0.
        let mut ax_logx = test_axes();
        ax_logx.config.xscale = ScaleKind::Log { base: 10.0 };
        ax_logx.add_scatter(vec![1.0, 100.0], vec![2.0, 5.0], None, &theme);
        apply_stat_brackets(
            &mut ax_logx,
            &[
                StatBracket::with_label(1.0, 100.0, "***"),
                StatBracket::with_label(-1.0, 100.0, "fallback"),
            ],
            &StatBracketConfig::default(),
            &theme,
        );
        assert_eq!(ax_logx.annotations.len(), 2);
        assert!(
            (ax_logx.annotations[0].x - 10.0).abs() < 1e-12,
            "log10 midpoint expected 10.0, got {}",
            ax_logx.annotations[0].x
        );
        assert!(
            (ax_logx.annotations[1].x - 49.5).abs() < 1e-12,
            "invalid log10 x fallback expected 49.5, got {}",
            ax_logx.annotations[1].x
        );

        // Power(0.5) x-scale (1, 9) -> visual midpoint 4.0.
        let mut ax_powx = test_axes();
        ax_powx.config.xscale = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };
        ax_powx.add_scatter(vec![1.0, 9.0], vec![2.0, 5.0], None, &theme);
        apply_stat_brackets(
            &mut ax_powx,
            &[StatBracket::with_label(1.0, 9.0, "*")],
            &StatBracketConfig::default(),
            &theme,
        );
        assert!(
            (ax_powx.annotations[0].x - 4.0).abs() < 1e-12,
            "sqrt xscale midpoint expected 4.0, got {}",
            ax_powx.annotations[0].x
        );

        // hide_ns must also hide negative p-values (treated as invalid/ns by formatters).
        let mut ax_negp = test_axes();
        ax_negp.add_scatter(vec![0.0, 1.0], vec![1.0, 2.0], None, &theme);
        let cfg_hide = StatBracketConfig {
            hide_ns: true,
            ..Default::default()
        };
        apply_stat_brackets(
            &mut ax_negp,
            &[
                StatBracket::with_pvalue(0.0, 1.0, -0.01),
                StatBracket::with_pvalue(0.0, 1.0, 0.01),
            ],
            &cfg_hide,
            &theme,
        );
        assert_eq!(
            ax_negp.series.len(),
            2,
            "negative p-value must be hidden under hide_ns"
        );
        assert_eq!(ax_negp.annotations.len(), 1);
        assert_eq!(ax_negp.annotations[0].text, "*");
    }
}
