//! Lower-hemisphere stereonets (Wulff equal-angle and Schmidt equal-area) and
//! cubic inverse pole figure (IPF) triangles in pure Rust.
//!
//! All plotting primitives emit standard [`SeriesSpec`], [`PatchSpec`], and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst,
//! and interactive HTML render identically:
//! - [`project_plunge_trend`] - Lower-hemisphere Wulff (stereographic) and Schmidt
//!   (Lambert azimuthal equal-area) projection of a lineation or axis `(trend, plunge)`.
//! - [`project_strike_dip_plane`] - Great-circle trace of a planar feature using the
//!   right-hand rule (`dip direction = strike + 90 deg`).
//! - [`pole_to_plane`] - Normal pole `(trend, plunge)` orthogonal to a plane `(strike, dip)`.
//! - [`small_circle`] - Conical small-circle arcs around an axis, split cleanly at
//!   the primitive circle with antipodal lower-hemisphere wrapping.
//! - [`apply_stereonet_grid`] - Unit-circle primitive, N/E/S/W cardinal ticks and
//!   labels, great-circle meridians, small-circle parallels, equal aspect, and hidden
//!   Cartesian spines.
//! - [`apply_stereonet_planes`] & [`apply_stereonet_poles`] - Great-circle traces and
//!   pole/lineation scatter markers.
//! - [`apply_ipf_triangle`] - Cubic `[001]-[101]-[111]` inverse pole figure triangle
//!   with symmetry-reduced crystal direction projections and optional EBSD RGB coloring.

mod config;
mod grid_planes;
mod poles_ipf;
mod projection;
#[cfg(test)]
mod tests;

pub use config::{
    IpfTriangleConfig, StereonetConfig, StereonetKind, StereonetPlanesConfig, StereonetPolesConfig,
};
pub use grid_planes::{apply_stereonet_grid, apply_stereonet_planes};
pub use poles_ipf::{
    apply_ipf_triangle, apply_stereonet_plane_poles, apply_stereonet_poles,
    apply_stereonet_small_circle,
};
pub use projection::{
    ipf_cubic_color, ipf_triangle_boundary, plunge_trend_to_unit_vec, pole_to_plane,
    project_ipf_direction, project_plunge_trend, project_strike_dip_plane, reduce_cubic_direction,
    small_circle,
};
