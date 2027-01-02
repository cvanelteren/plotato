//! Backend-agnostic 2D paint intermediate representation (`DisplayList`).
//!
//! Custom plot recipes and high-level scientific plots can emit a [`DisplayList`]
//! once and render identically across SVG, PDF, Typst, direct CPU rasterization,
//! and WGPU without coupling plot geometry to any specific rendering backend.

mod builder;
mod command;
mod ordering;
mod resample;
pub mod walker;

#[cfg(test)]
mod tests;

pub use builder::{DisplayList, DisplayListBuilder};
pub use command::{
    CoordSpace, DisplayRect, FillStyle, GroupPivot, LineJoin, PaintCmd, PathFillRule, PathSeg,
    StrokeStyle, TextStyle,
};
pub use ordering::{
    flatten_path_subpaths, ordered_command_indices, rotate_screen_pt, sample_arc_points,
    sample_ellipse_points, sample_wedge_polygon, split_finite_subpaths,
};
pub use resample::AxisScaleTransform;
pub use walker::{
    DisplayListViewport, DisplayListVisitor, MappedRect, PolygonRings, ResolvedRaster,
    ResolvedText, WalkScratch, orient_raster_rgba, walk_display_list,
    walk_display_list_with_scratch,
};
