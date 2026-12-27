//! Marching-cubes 3D isosurface extraction stub (implemented in PR-B).

use crate::CoreError;
use crate::scene3d::{Frame3D, SceneContent};
use crate::spec::{FigureSpec, IsosurfaceLayer};

/// Extracted indexed triangle mesh with outward gradient normals.
#[derive(Debug, Clone, Default)]
pub struct IsosurfaceMesh {
    /// Vertex positions in data coordinates.
    pub positions: Vec<[f32; 3]>,
    /// Outward unit vertex normals in data coordinates.
    pub normals: Vec<[f32; 3]>,
    /// Triangle vertex index triples.
    pub indices: Vec<[u32; 3]>,
}

/// Extract and lower an [`IsosurfaceLayer`] into [`SceneContent`].
pub fn extract_isosurface(
    _spec: &FigureSpec,
    _layer: &IsosurfaceLayer,
    _frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    Err(CoreError::InvalidSpec(
        "layer 'isosurface' marching-cubes extraction is not yet implemented for backend 'core'"
            .to_string(),
    ))
}
