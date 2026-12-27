//! GPU compute datashader and image-cube slice engine stub (implemented in PR-C).

use crate::WgpuError;
use plotato_core::{FigureSpec, SeriesSpec};
use plotato_layout::LayoutResult;

/// Draw hook invoked from [`crate::RetainedGpuScene::render_interactive`] for image-cube slices.
pub(crate) fn draw_slices(
    spec: &FigureSpec,
    _layout: &LayoutResult,
    _rpass: &mut wgpu::RenderPass<'_>,
) -> Result<(), WgpuError> {
    for ax in &spec.axes {
        for s in &ax.series {
            if let SeriesSpec::Layer(l) = s
                && !l.is_3d()
            {
                return Err(WgpuError::Device(
                    plotato_core::scene3d::unsupported_layer_error(l, "wgpu-compute").to_string(),
                ));
            }
        }
    }
    Ok(())
}
