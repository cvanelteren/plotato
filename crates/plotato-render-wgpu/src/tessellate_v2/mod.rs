//! v0.2.0 GPU tessellation extensions: Polar, Geo, Globe3D, Twin axes, Patches,
//! Ear-clipping triangulation, HexBin, Stem, Pie, and StreamPlot.

mod cartesian;
mod geo;
mod geo_series;
mod globe3d;
mod polar;

pub(crate) use cartesian::{
    push_circle_fill, push_circle_outline, tessellate_hexbin, tessellate_patches_2d,
    tessellate_pie, tessellate_reference_patches_2d, tessellate_shape_patches_2d,
    tessellate_span_reference_patches_2d, tessellate_stem, tessellate_streamplot,
    tessellate_twin_x_chrome, tessellate_twin_y_chrome,
};
#[allow(unused_imports)]
pub(crate) use cartesian::{push_polygon_ear_clip, tessellate_single_ref_line_2d};
pub(crate) use geo::{GeoRenderParams, tessellate_axes_geo};
pub(crate) use globe3d::tessellate_axes_globe3d;
pub(crate) use polar::{PolarMapper, tessellate_axes_polar};
