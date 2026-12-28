//! 4-component quaternary tetrahedral phase and mixture diagrams projected cleanly to 2D.
//!
//! Uses a centered unit-edge regular tetrahedron in 3D with a singularity-free orthonormal
//! orthographic camera (`azim_deg`, `elev_deg`) and emits standard [`SeriesSpec`] and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU PNG, Typst, and HTML
//! backends render identically:
//! - [`barycentric4_to_3d`] maps 4-component barycentric coordinates `(a, b, c, d)` (auto-normalized
//!   to unit sum) to 3D Cartesian coordinates on/inside the regular tetrahedron.
//! - [`project_tet_3d`] applies an orthonormal orthographic camera projection returning 2D screen
//!   coordinates and signed viewer-facing depth for exact back-to-front sorting.
//! - [`apply_quaternary_frame`] configures equal-aspect hidden-spine axes and draws subtle interior
//!   face gridlines, depth-classified dashed back edges, solid front edges, and vertex labels.
//! - [`apply_quaternary_scatter`] renders back-to-front depth-sorted scatter points with optional
//!   vertical drop-lines to the base `(A, B, C)` triangle.
//! - [`apply_quaternary_line`] renders NaN-safe projected 3D composition paths inside the simplex.

#[allow(unused_imports)]
use crate::spec::{AxesSpec, SeriesSpec};
mod emit;
mod geometry;
#[cfg(test)]
mod tests;

pub use emit::*;
pub use geometry::*;
