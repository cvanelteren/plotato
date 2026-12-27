//! Deterministic CPU software 3D rasterizer stub (implemented in PR-B).

use crate::CoreError;
use crate::scene3d::{Frame3D, SceneContent};
use crate::spec::Lighting;

/// Straight-alpha RGBA8 raster output produced by the CPU software 3D rasterizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raster3DOutput {
    /// Raster width in pixels.
    pub width: u32,
    /// Raster height in pixels.
    pub height: u32,
    /// Row-major top-to-bottom straight-alpha RGBA8 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Rasterize `content` into a `width x height` RGBA8 plot-rect inset on the CPU.
pub fn rasterize_scene(
    content: &SceneContent,
    _frame: &Frame3D,
    _width: u32,
    _height: u32,
    _lighting: &Lighting,
) -> Result<Raster3DOutput, CoreError> {
    Err(CoreError::InvalidSpec(format!(
        "layer '{}' CPU software 3D rasterizer is not yet implemented",
        content.primary_kind_name()
    )))
}
