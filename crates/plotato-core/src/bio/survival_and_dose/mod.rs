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

mod dose_emit;
mod hill_fit;
mod kaplan_meier;
mod logrank_risk;

pub use dose_emit::{DoseCurveInput, DoseResponseConfig, apply_dose_response};
pub use hill_fit::{HillFit, fit_4pl_hill};
pub use kaplan_meier::{KmCurve, kaplan_meier_estimate};
pub(super) use kaplan_meier::{ln_gamma, regularized_upper_gamma};
pub use logrank_risk::{
    KmConfig, KmGroupInput, KmSummary, apply_kaplan_meier, apply_risk_table, log_rank_test,
    number_at_risk,
};

#[cfg(test)]
mod tests;
