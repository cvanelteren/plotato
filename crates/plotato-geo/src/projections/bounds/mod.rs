mod boundary;
mod core;

pub use boundary::{
    project_polyline_lonlat, project_polyline_lonlat_shifted, project_polyline_prepared,
    projection_boundary, projection_extent_boundary, projection_extent_bounds,
};
pub use core::projection_bounds;
pub(super) use core::{default_lat_range, polar_radius_at_lat, rect_boundary};
