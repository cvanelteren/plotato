//! Pure-Rust geographic map projections, bundled world coastlines, graticules, and 3D globe geometry.

pub mod coastlines;
pub mod globe;
pub mod projections;

pub use coastlines::world_coastlines;
pub use globe::{
    GlobeMesh, build_globe_mesh, land_mask_equirectangular, lonlat_to_sphere3d, point_in_land,
};
pub use projections::{
    GeoProjection, graticule_lines, project_lonlat, project_polyline_lonlat, projection_boundary,
    projection_bounds,
};
