//! Poincare disk hyperbolic geometry projection and scene primitives.
//!
//! All plotting primitives emit standard [`SeriesSpec`], [`PatchSpec`], and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so every Plotato backend
//! (SVG, PDF, WGPU, CPU PNG, Typst, and interactive HTML) renders identical
//! hyperbolic geometry:
//! - [`hyperbolic_distance`] - exact curvature `K = -1` Poincare disk distance
//!   `d_H(u, v)` with cancellation-free `asinh` evaluation.
//! - [`mobius_translate`] - isometric Mobius re-centering `T_a(z) = (z - a) / (1 - conj(a) z)`.
//! - [`geodesic_points`] - exact circular arc orthogonal to the unit disk boundary
//!   (or Euclidean diameter when collinear with the origin).
//! - [`apply_poincare_grid`] - unit boundary circle, concentric hyperbolic distance
//!   rings `r = tanh(d / 2)`, radial geodesic rays, optional horocycles and regular
//!   `{p, q}` hyperbolic tilings, equal aspect ratio, and hidden Cartesian spines.
//! - [`apply_poincare_geodesics`] - hyperbolic geodesic edges between point pairs.
//! - [`apply_poincare_nodes`] - hyperbolic nodes with optional conformal-factor
//!   size scaling and quadrant-aware text labels.

mod config;
mod emit;
mod geometry;
#[cfg(test)]
mod tests;

pub use config::{
    HorocycleSpec, HyperbolicTiling, PoincareConfig, PoincareGeodesicConfig, PoincareNodesConfig,
};
pub use emit::{apply_poincare_geodesics, apply_poincare_grid, apply_poincare_nodes};
pub use geometry::{
    geodesic_circle, geodesic_points, horocycle_points, hyperbolic_distance,
    hyperbolic_tiling_edges, mobius_inverse_translate, mobius_translate,
};
