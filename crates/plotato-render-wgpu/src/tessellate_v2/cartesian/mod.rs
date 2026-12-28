//! 2D geometry helpers (ear-clip, circles, arrows), patches, twin axes, and extended 2D series.

mod patches;
mod polygons;
mod series;
mod streamplot;

pub(crate) use patches::{
    tessellate_patches_2d, tessellate_reference_patches_2d, tessellate_shape_patches_2d,
    tessellate_span_reference_patches_2d,
};
pub(super) use polygons::push_arrow_2d;
pub(crate) use polygons::{push_circle_fill, push_circle_outline, push_polygon_ear_clip};
pub(crate) use series::{
    tessellate_hexbin, tessellate_pie, tessellate_stem, tessellate_twin_x_chrome,
    tessellate_twin_y_chrome,
};
pub(crate) use streamplot::tessellate_streamplot;
