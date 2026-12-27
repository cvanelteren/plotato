//! v0.3.0 GPU tessellation extensions: HatchPattern clipping, Barbs, TriColor,
//! TriContour, SecondaryAxisLayout, exact Orthographic horizon-arc clipping, and Taylor diagrams.

mod fields;
mod hatch;
mod orthographic;
mod secondary;
mod taylor;

pub(crate) use fields::{tessellate_barbs, tessellate_tricolor, tessellate_tricontour};
pub(crate) use hatch::{effective_hatch, push_hatch_polygon, push_hatch_rect, resolve_hatch_color};
pub(crate) use orthographic::{orthographic_clip_polygon, orthographic_clip_polyline};
pub(crate) use secondary::tessellate_secondary_axes;
pub use taylor::taylor_circle_geometry;
pub(crate) use taylor::{TaylorMapper, tessellate_axes_taylor};
