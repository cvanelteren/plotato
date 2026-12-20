//! MegaPlot core: typed scene graph (`FigureSpec`), scales, ticks, statistical transforms, and 3D camera.

pub mod backend;
pub mod camera;
pub mod norm;
pub mod scale;
pub mod spec;
pub mod stats;
pub mod ticks;

pub use backend::{BackendKind, RenderBackend, RenderOptions, RenderOutput};
pub use camera::Camera3D;
pub use norm::ColorNorm;
pub use scale::{ScaleKind, scale_forward, scale_inverse, scale_normalize};
pub use spec::*;
pub use stats::{
    BoxStats, ContourLevel, HexCell, HistogramResult, Streamline, ViolinStats, compute_box_stats,
    compute_contours, compute_dodged_offsets, compute_hexbin, compute_histogram, compute_kde,
    compute_streamlines, compute_tricontour_filled_bands, compute_tricontours,
    compute_violin_stats, delaunay_triangulate,
};
pub use ticks::{
    FormatterSpec, LocatorSpec, Tick, TickResult, compute_discrete_ticks, compute_ticks,
    compute_ticks_with_spec, format_tick, format_tick_with_spec, round_sigfig,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid figure specification: {0}")]
    InvalidSpec(String),
    #[error("mismatched data lengths: {0}")]
    DataLengthMismatch(String),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("style error: {0}")]
    Style(#[from] megaplot_style::StyleError),
}
