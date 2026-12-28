//! Pure-Rust inverse-projection geospatial raster reprojection across all 51 projections.
//!
//! Uses inverse-projection scanlines: for each output pixel `(px, py)` in projected
//! `(x_bounds, y_bounds)`, maps `(x, y)` back to geographic `(lon, lat)` via
//! [`crate::inverse_project_lonlat_shifted`], verifies forward round-trip consistency to
//! reject outside-limb / outside-domain artifacts, wraps longitude cleanly into the source
//! raster extent (`[-180, 180]`, `[0, 360]`, or antimeridian-crossing regional domains),
//! and samples using nearest-neighbor or nodata-aware bilinear interpolation.

mod reproject;
mod sample;
#[cfg(test)]
mod tests;

pub use reproject::{
    reproject_rgba_raster, reproject_rgba_raster_crs, reproject_rgba_raster_shifted,
    reproject_scalar_raster, reproject_scalar_raster_crs, reproject_scalar_raster_shifted,
    source_raster_wgs84_bounds,
};
pub use sample::{GeoRasterExtent, RasterInterp, ReprojectedRaster, ReprojectedRgbaRaster};
