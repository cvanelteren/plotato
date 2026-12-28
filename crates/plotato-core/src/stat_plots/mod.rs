//! Native scientific-publication statistical plots in pure Rust.
//!
//! Provides four workhorse publication plot engines that emit native
//! [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`] primitives into
//! [`AxesSpec`], ensuring identical publication-grade output across every
//! Plotato backend (`wgpu`, CPU raster, SVG, PDF, Typst, HTML):
//!
//! - **Volcano plot** ([`apply_volcano`]): differential expression / fold-change
//!   vs $-\log_{10}(p)$ scatter partitioned into Up / Down / NS with threshold
//!   guide lines and top-N ranked feature callouts.
//! - **Forest plot** ([`apply_forest`]): meta-analysis & effect-size plot with
//!   horizontal 95% CI whiskers, weight-scaled square markers, optional pooled
//!   summary diamond with hairline separator, null-effect reference line, and
//!   right-aligned numeric CI annotations.
//! - **Normal Q-Q plot** ([`apply_qqplot`]): pure-Rust Acklam rational
//!   approximation for the inverse standard normal CDF ([`norm_ppf`]), empirical
//!   vs theoretical quantiles, quartile/OLS reference line, and pointwise 95%
//!   confidence envelope.
//! - **Bland-Altman plot** ([`apply_bland_altman`]): method-comparison scatter of
//!   $(m_1 + m_2)/2$ vs $(m_1 - m_2)$ with solid mean-bias line, dashed
//!   $\pm 1.96\,\text{SD}$ limits of agreement, shaded LOA band, and right-edge
//!   numeric annotations.

mod forest;
mod qq_bland_altman;
#[cfg(test)]
mod tests;
mod volcano;

pub use forest::{ForestConfig, ForestEntry, apply_forest};
pub use qq_bland_altman::{BlandAltmanConfig, QqPlotConfig, apply_bland_altman, apply_qqplot};
pub use volcano::{VolcanoConfig, apply_volcano};

use crate::spec::AnnotationSpec;
use plotato_style::{Color, TextAlign};
use std::f64::consts::PI;

// ===========================================================================
// Standard Normal Distribution Helpers (Pure-Rust Acklam Inverse CDF)
// ===========================================================================

/// Standard normal probability density function $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$.
#[inline]
pub fn norm_pdf(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

/// Inverse standard normal cumulative distribution function $\Phi^{-1}(p)$
/// computed via Peter J. Acklam's minimax rational approximation.
///
/// Achieves maximum relative error $< 1.15 \times 10^{-9}$ across $(0, 1)$
/// with zero external dependencies. Returns `f64::NEG_INFINITY` at `p == 0.0`,
/// `f64::INFINITY` at `p == 1.0`, and `f64::NAN` for `p < 0.0`, `p > 1.0`, or `NaN`.
pub fn norm_ppf(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Linear-interpolated quantile on a non-empty ascending sorted slice (`q` in `[0, 1]`).
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    debug_assert!(n > 0);
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn make_annotation(
    text: String,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
    align: TextAlign,
) -> AnnotationSpec {
    AnnotationSpec {
        text,
        x,
        y,
        color: Some(color),
        font_size: Some(font_size),
        align,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    }
}
