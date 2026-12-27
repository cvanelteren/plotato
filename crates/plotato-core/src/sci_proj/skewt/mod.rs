//! Atmospheric thermodynamics Skew-T log-P diagram primitives in pure Rust.
//!
//! All plotting primitives emit standard [`SeriesSpec`], [`PatchSpec`], and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU PNG, Typst,
//! and interactive HTML backends render identically:
//! - [`skew_x`] / [`inv_skew_x`] — exact skewed temperature coordinate in log-P space.
//! - [`dry_adiabat_temp_c`] / [`potential_temp_c`] — Poisson dry adiabat (`Rd / cp = 0.2854`).
//! - [`saturation_vapor_pressure_hpa`] / [`mixing_ratio_temp_c`] — Bolton (1980) moisture relations.
//! - [`moist_adiabat_profile`] — 4th-order Runge-Kutta (RK4) integration of the
//!   pseudoadiabatic lapse rate in `ln(p)` space.
//! - [`lcl`] / [`parcel_profile`] — Bolton (1980) lifting condensation level and
//!   surface-based parcel ascent.
//! - [`apply_skewt_grid`] — inverted log-P axis (`1050 -> 100` hPa), isobars,
//!   skewed isotherms (with highlighted 0 °C freezing level), dry adiabats,
//!   moist pseudoadiabats, saturation mixing-ratio lines, and crisp inline labels.
//! - [`apply_skewt_sounding`] — environmental temperature (`T`, red), dewpoint
//!   (`Td`, green/teal), optional lifted parcel profile, LCL marker, and exact
//!   CAPE/CIN buoyancy shading polygons.

mod config;
mod grid;
mod sounding;
#[cfg(test)]
mod tests;
mod thermo;

pub use config::{SkewTConfig, SkewTSoundingConfig, SkewTSoundingSummary};
pub use grid::apply_skewt_grid;
pub use sounding::apply_skewt_sounding;
pub use thermo::{
    CP_D, EPSILON, KAPPA, KELVIN_OFFSET, LV0, P0_HPA, RD, dewpoint_from_vapor_pressure_c,
    dry_adiabat_temp_c, inv_skew_x, lcl, mixing_ratio_temp_c, moist_adiabat_profile,
    parcel_profile, potential_temp_c, saturation_vapor_pressure_hpa, skew_x,
};
