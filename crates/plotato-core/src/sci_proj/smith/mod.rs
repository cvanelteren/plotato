//! RF and impedance spectroscopy Smith chart projection and scene primitives.
//!
//! All plotting primitives emit standard [`SeriesSpec`] and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so every Plotato backend (SVG, PDF, WGPU, CPU PNG,
//! Typst, and interactive HTML) renders identical Smith charts:
//! - [`z_to_gamma`] - bilinear (Mobius) transform `Gamma = (z - 1) / (z + 1)`
//!   mapping normalized impedance `z = r + jx` into the complex reflection plane.
//! - [`gamma_to_z`] - exact inverse transform `z = (1 + Gamma) / (1 - Gamma)`.
//! - [`y_to_gamma`] - normalized admittance transform `Gamma = (1 - y) / (1 + y)`.
//! - [`vswr_from_gamma`] - voltage standing wave ratio `(1 + |Gamma|) / (1 - |Gamma|)`.
//! - [`apply_smith_grid`] - outer unit circle `|Gamma| = 1`, real axis `x = 0`,
//!   constant-resistance circles, clipped constant-reactance arcs, optional dual
//!   admittance grid, optional concentric VSWR circles, crisp axis and rim labels,
//!   equal aspect ratio, and hidden Cartesian spines.
//! - [`apply_smith_impedance`] - normalizes complex impedance sweeps by `z0`,
//!   maps to `Gamma`, and plots NaN-safe curves with optional frequency markers
//!   and start/end highlights.

#[allow(unused_imports)]
use crate::spec::{AxesSpec, SeriesSpec};
mod emit;
mod math;
#[cfg(test)]
mod tests;

#[cfg(test)]
use emit::sample_reactance_arc;
pub use emit::*;
pub use math::*;
