//! Pure-Rust curvilinear 2D grids, HEALPix spherical pixelization, and unstructured
//! spherical polygon/cell mesh projection & rasterization.

pub mod curvilinear;
pub mod healpix_grid;
pub mod spherical_mesh;

pub use curvilinear::{centers_to_corners_2d, project_curvilinear_quad, quad_is_valid_projected};
pub use healpix_grid::{
    HealpixOrder, ang2pix, ang2pix_nest, ang2pix_ring, healpix_cell_polygons, nest2ring,
    npix_to_nside, nside_is_valid, nside_to_npix, pix_boundaries, pix2ang, pix2ang_nest,
    pix2ang_ring, rasterize_healpix_map, ring2nest,
};
pub use spherical_mesh::{
    h3_hex_ring, project_spherical_cell, projected_polygon_area, tri_mesh_to_cells,
};
