//! Image cube slice extraction and lowering stub (implemented in PR-C).

use crate::CoreError;
use crate::scene3d::{Frame3D, SceneContent};
use crate::spec::{FigureSpec, ImageCubeLayer};

/// Extracted 2D scalar plane from an [`ImageCubeLayer`].
#[derive(Debug, Clone)]
pub struct ExtractedSlice {
    /// Flattened row-major scalar values of length `nrows * ncols`.
    pub values: Vec<f64>,
    /// Number of rows in the extracted slice.
    pub nrows: usize,
    /// Number of columns in the extracted slice.
    pub ncols: usize,
    /// 2D display extent `[xmin, xmax, ymin, ymax]`.
    pub extent: [f64; 4],
}

/// Extract the currently selected 2D slice plane from an [`ImageCubeLayer`].
pub fn extract_cube_slice(_layer: &ImageCubeLayer) -> Result<ExtractedSlice, CoreError> {
    Err(CoreError::InvalidSpec(
        "layer 'cube' slice extraction is not yet implemented for backend 'core'".to_string(),
    ))
}

/// Lower an [`ImageCubeLayer`] slice into a textured 3D quad in [`SceneContent`].
pub fn lower_cube_slice(
    _spec: &FigureSpec,
    _layer: &ImageCubeLayer,
    _frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    Err(CoreError::InvalidSpec(
        "layer 'cube' 3D slice lowering is not yet implemented for backend 'core'".to_string(),
    ))
}
