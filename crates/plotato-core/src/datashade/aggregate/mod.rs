//! Bounds resolution and point/line raster aggregation.

mod kernels;
#[cfg(test)]
mod kernels_tests;
mod lines;
mod points;

pub use lines::aggregate_lines;
pub use points::aggregate_points;
pub(super) use points::resolve_bounds;
