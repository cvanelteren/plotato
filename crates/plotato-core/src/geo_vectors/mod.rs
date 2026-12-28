//! Pure-Rust meteorological wind barbs and pole-safe spherical RK4 streamlines.
//!
//! Shared across SVG, PDF, WGPU, and CPU raster backends so all output formats emit
//! identical WMO wind-barb geometry and singularity-free spherical streamlines.

mod barbs_arrows;
mod stream_field;
mod stream_integrate;
mod stream_project;
#[cfg(test)]
mod tests;

pub use barbs_arrows::{
    BarbDecomposition, BarbFlip, BarbGeometry, BarbIncrements, GeoStreamline, StreamArrowAnchor,
    build_barb_geometry, decompose_wind_barb, resolve_barb_flip, resolve_barb_scalar_bounds,
    resolve_stream_segment_linewidth, sample_regular_grid_2d, stream_arrow_anchors,
};
pub use stream_integrate::compute_geo_streamlines;
