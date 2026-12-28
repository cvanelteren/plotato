//! Native pure-Rust geographic choropleth engine.
//!
//! Renders country-level choropleths (backed by the bundled public-domain Natural Earth
//! 110m country polygons in [`plotato_geo::world_countries`]), GeoJSON choropleths
//! (backed by [`plotato_geo::parse_geojson_features`]), and arbitrary polygon-ring
//! choropleths onto any Plotato [`AxesSpec`] via [`PatchSpec::Polygon`] primitives so
//! SVG, PDF, and WGPU backends project and render them identically.

mod choropleth;
pub mod marks;
mod mesh;
mod raster;
#[cfg(test)]
mod tests;

pub(crate) use choropleth::split_antimeridian_ring;
pub use choropleth::{
    ChoroplethConfig, apply_choropleth, apply_country_choropleth, apply_geojson_choropleth,
};
pub use mesh::{
    GeoMeshConfig, HealpixConfig, apply_curvilinear_quadmesh, apply_geo_mesh, apply_geo_mesh_rings,
    apply_geo_trimesh, apply_healpix,
};
pub use raster::{GeoRasterConfig, apply_geo_raster, apply_geo_rgba_raster};
