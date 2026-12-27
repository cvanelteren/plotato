//! Flattening contract converting lowered [`SceneContent`] into a 2D [`DisplayList`].
//!
//! Full vector depth-sorting and deterministic CPU raster-inset flattening are implemented
//! in the publication-3D follow-up PR; this PR-0 stub returns an explicit typed error naming
//! the layer kind and backend so no layer is ever silently omitted.

use crate::CoreError;
use crate::display_list::DisplayList;
use crate::scene3d::content::SceneContent;
use crate::scene3d::frame::Frame3D;
use crate::spec::{RasterPolicy, Scene3DOptions};

/// Flatten lowered 3D [`SceneContent`] into a [`DisplayList`] targeting `backend`.
///
/// Returns an empty [`DisplayList`] when `content.is_empty()`, validates `options`, and
/// otherwise returns an explicit typed [`CoreError`] naming the layer kind and backend
/// until the publication-3D flattener lands.
pub fn flatten(
    content: &SceneContent,
    _frame: &Frame3D,
    options: &Scene3DOptions,
    backend: &str,
) -> Result<DisplayList, CoreError> {
    options.validate()?;
    if content.is_empty() {
        return Ok(DisplayList::new());
    }
    if options.rasterize == RasterPolicy::Never && !content.volumes.is_empty() {
        return Err(CoreError::InvalidSpec(format!(
            "layer 'volume' cannot be flattened with RasterPolicy::Never on backend '{backend}'"
        )));
    }
    Err(CoreError::InvalidSpec(format!(
        "layer '{}' flattening is not yet implemented for backend '{backend}'",
        content.primary_kind_name()
    )))
}
