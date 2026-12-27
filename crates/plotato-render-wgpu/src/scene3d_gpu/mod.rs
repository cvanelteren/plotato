//! GPU 3D layer rendering engine stub (implemented in PR-A).

use crate::WgpuError;
use plotato_core::{FigureSpec, SeriesSpec};
use plotato_layout::LayoutResult;

/// Draw hook invoked from [`crate::RetainedGpuScene::render_interactive`] for 3D layers.
pub(crate) fn draw(
    spec: &FigureSpec,
    _layout: &LayoutResult,
    _rpass: &mut wgpu::RenderPass<'_>,
) -> Result<(), WgpuError> {
    for ax in &spec.axes {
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
