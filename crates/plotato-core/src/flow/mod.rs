//! Native layout and geometry engines for flow and vector-field plots:
//!
//! - **Treemap**: Bruls-Huizing-van Wijk squarified tiling emitting [`PatchSpec::Rect`]
//!   and auto-fitted centered [`AnnotationSpec`] labels.
//! - **Sankey**: Topological column assignment, vertical node stacking, and cubic-Bezier
//!   flow ribbons emitting [`PatchSpec::Polygon`], [`PatchSpec::Rect`], and [`AnnotationSpec`].
//! - **Curved Quiver**: Bilinear grid interpolation + RK2 / RK4 streamline integration
//!   with tangent-aligned arrowhead triangles emitting [`SeriesSpec::Line`] and
//!   [`PatchSpec::Polygon`].
//!
//! All primitives populate [`AxesSpec`] natively so every Plotato backend (`wgpu`, SVG,
//! PDF, Typst, HTML) renders identical geometry.

mod curved_quiver;
mod sankey;
#[cfg(test)]
mod tests;
mod treemap;

pub use curved_quiver::{
    CurvedQuiverConfig, CurvedQuiverResult, CurvedQuiverTrajectory, IntegratorKind,
    apply_curved_quiver, bilinear_sample, compute_curved_quiver,
};
pub use sankey::{
    SankeyAlign, SankeyConfig, SankeyFlow, SankeyLayout, SankeyNodeLayout, SankeyRibbonLayout,
    apply_sankey, compute_sankey_layout,
};
pub use treemap::{TreemapConfig, TreemapRect, apply_treemap, squarify_treemap};
