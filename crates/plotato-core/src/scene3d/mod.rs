//! Unified 3D scene lowering, coordinate frame, studio material, transfer table, and flattening.

pub mod clip;
pub(crate) mod codec;
pub mod content;
pub mod flatten;
pub mod frame;
pub mod frame_draw;
pub mod lower;
pub mod material;
pub mod painter_3d;
pub mod painter_profile;
pub mod pdf_frame;
pub mod series_lower;
#[cfg(test)]
mod tests;
pub mod transfer;

pub use content::{SceneContent, SceneLines, SceneMesh, ScenePoints, SceneVolume};
pub use flatten::flatten;
pub use frame::Frame3D;
pub use lower::{decode_layer_from_buffers, lower_layer, lower_layers};
pub use material::{oct_decode_snorm16, oct_encode_snorm16, ray_dir_from_eye, shade_studio};
pub use transfer::{TRANSFER_TABLE_LEN, TransferTable, eval_opacity_curve};

use crate::CoreError;
use crate::spec::{LayerSpec, SeriesSpec};

/// Construct a typed error naming the layer kind and rendering backend for unimplemented paths.
pub fn unsupported_layer_error(layer: &LayerSpec, backend: &str) -> CoreError {
    CoreError::InvalidSpec(format!(
        "layer '{}' is not yet implemented for backend '{backend}'",
        layer.kind_name()
    ))
}

/// Fail explicitly if `series` contains any [`SeriesSpec::Layer`] not yet implemented by `backend`.
pub fn ensure_no_unimplemented_layers(
    series: &[SeriesSpec],
    backend: &str,
) -> Result<(), CoreError> {
    for s in series {
        if let SeriesSpec::Layer(l) = s {
            return Err(unsupported_layer_error(l, backend));
        }
    }
    Ok(())
}
