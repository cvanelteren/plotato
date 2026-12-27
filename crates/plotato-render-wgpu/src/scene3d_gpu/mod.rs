//! GPU 3D layer rendering engine (`scene3d_gpu`): 128-byte `Scene3DUniform`,
//! 3-pass opaque/volume/overlay pipeline, 20 B lit meshes, 20 B instanced point impostors,
//! volumetric raymarching, and LRU retained GPU cache.

pub(crate) mod pipelines;
pub(crate) mod retained;
pub(crate) mod upload;
pub(crate) mod volume;

use glam::{Mat4, Vec3};
use plotato_core::scene3d::SceneContent;
use plotato_core::{Camera3D, FigureSpec, Lighting, SeriesSpec};
use plotato_layout::LayoutResult;

use crate::WgpuError;
use crate::scene3d_gpu::upload::Scene3DUniform;

/// Lowered 3D layer primitives and studio lighting carried inside a [`crate::DrawBatch3D`].
#[derive(Debug, Clone)]
pub struct Scene3DBatchContent {
    /// Backend-agnostic 3D meshes, points, lines, and volumes lowered in `axes_3d`.
    pub content: SceneContent,
    /// Studio Blinn-Phong + view-facing fill lighting parameters.
    pub lighting: Lighting,
}

/// Build the 128-byte [`Scene3DUniform`] and `Mat4` `view_proj` for a 3D axes viewport.
pub(crate) fn build_scene3d_uniform(
    camera: &Camera3D,
    viewport_w_px: f32,
    viewport_h_px: f32,
    dpi: f64,
    lighting: &Lighting,
) -> (Scene3DUniform, Mat4) {
    let aspect = (viewport_w_px / viewport_h_px.max(1.0)).max(0.1);
    let view_proj = camera.view_proj(aspect);
    let eye = camera.eye_position();
    let eye_h = if camera.orthographic {
        let dir = eye.normalize_or_zero();
        [dir.x, dir.y, dir.z, 0.0]
    } else {
        [eye.x, eye.y, eye.z, 1.0]
    };
    let l = Vec3::from_array(lighting.direction).normalize_or_zero();
    let px_per_pt = (dpi / 72.0) as f32;
    let uniform = Scene3DUniform {
        view_proj: view_proj.to_cols_array_2d(),
        eye_h,
        light_ambient: [l.x, l.y, l.z, lighting.ambient],
        viewport: [
            viewport_w_px.max(1.0),
            viewport_h_px.max(1.0),
            px_per_pt,
            0.0,
        ],
        material: [lighting.diffuse, lighting.fill, lighting.specular, 0.0],
    };
    (uniform, view_proj)
}

/// Draw hook invoked from [`crate::RetainedGpuScene::render_interactive`] after 3D passes.
///
/// Supported 3D layers (`Mesh`, `Points`, `Volume`, and lowered `Isosurface`/`Cube`) are executed
/// directly inside their per-axes 3-pass `Batch3D` flow. This hook validates that no unhandled
/// 3D layer was dropped outside a `ThreeD` axes.
pub(crate) fn draw(
    spec: &FigureSpec,
    _layout: &LayoutResult,
    _rpass: &mut wgpu::RenderPass<'_>,
) -> Result<(), WgpuError> {
    for ax in &spec.axes {
        if matches!(ax.projection, plotato_core::AxesProjection::ThreeD(_)) {
            continue;
        }
        for s in &ax.series {
            if let SeriesSpec::Layer(l) = s
                && l.is_3d()
            {
                return Err(WgpuError::Device(
                    plotato_core::scene3d::unsupported_layer_error(l, "wgpu-interactive")
                        .to_string(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::pipelines::validate_all_wgsl;
    use super::upload::chunk_ranges;
    use super::volume::{
        VolumeTextureFormat, downsample_grid_box_average, f32_to_f16, select_volume_format,
    };

    #[test]
    fn wgsl_modules_validate_without_gpu() {
        validate_all_wgsl().expect("all Scene3D WGSL shaders must pass naga validation");
    }

    #[test]
    fn f32_to_f16_encodes_key_values_and_sanitizes_nan() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(1e9), 0x7BFF);
        assert_eq!(f32_to_f16(f32::NAN), 0x0000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x0000);
    }

    #[test]
    fn volume_format_selection_prefers_rg16_for_nan_and_r32_when_filterable() {
        assert_eq!(
            select_volume_format(true, true),
            VolumeTextureFormat::Rg16Float
        );
        assert_eq!(
            select_volume_format(true, false),
            VolumeTextureFormat::Rg16Float
        );
        assert_eq!(
            select_volume_format(false, true),
            VolumeTextureFormat::R32Float
        );
        assert_eq!(
            select_volume_format(false, false),
            VolumeTextureFormat::R16Float
        );
    }

    #[test]
    fn downsample_grid_box_averages_and_skips_nan() {
        let vals = vec![1.0_f32, f32::NAN, 3.0, 5.0, 7.0, 9.0, f32::NAN, 11.0];
        let (out, dims, did_ds) = downsample_grid_box_average(&vals, [2, 2, 2], 1);
        assert!(did_ds);
        assert_eq!(dims, [1, 1, 1]);
        let expected = (1.0 + 3.0 + 5.0 + 7.0 + 9.0 + 11.0) / 6.0;
        assert!((out[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn chunk_ranges_aligns_and_covers_entire_slice() {
        let ranges = chunk_ranges(100, 33);
        assert_eq!(ranges, vec![0..32, 32..64, 64..96, 96..100]);
        assert!(chunk_ranges(0, 32).is_empty());
    }
}
