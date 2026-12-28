//! Textbook-grade dynamical systems plotting primitives in pure Rust.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst, and interactive HTML
//! render identically:
//! - [`apply_fixed_points`] — Strogatz-style equilibrium markers (solid filled circle
//!   for stable, hollow open circle for unstable, left-half-filled circle for saddle /
//!   half-stable, warm-copper diamond for bifurcation points) with crisp labels.
//! - [`apply_bifurcation`] — solid/dashed stability branch splitting with zero-gap
//!   shared midpoints at stability flips, automatic deduplicated legend labels, and
//!   optional bifurcation markers.
//! - [`apply_trajectory`] — NaN-safe phase-space trajectories with normalized
//!   arc-length directional arrowheads (`PatchSpec::Arrow` shaftless heads) and
//!   optional start/end state markers.

mod fixed_points;
#[cfg(test)]
mod tests;
mod trajectory;

pub use fixed_points::{FixedPoint, FixedPointsConfig, StabilityKind, apply_fixed_points};
pub use trajectory::{BifurcationConfig, TrajectoryConfig, apply_bifurcation, apply_trajectory};
