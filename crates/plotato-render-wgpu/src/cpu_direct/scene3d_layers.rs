//! Direct native-resolution CPU 3D layer rasterization hook for `cpu_direct`.
//!
//! Renders [`plotato_core::SeriesSpec::Layer`] (and any coexisting legacy 3D series in a
//! mixed axes) directly at output pixel resolution via `plotato_core::raster3d` so high-DPI
//! PNG and 600 DPI TIFF exports never resample a lower-DPI SVG inset.

use crate::WgpuError;
use plotato_core::display_list::DisplayRect;
use plotato_core::raster3d::rasterize_scene;
use plotato_core::scene3d::Frame3D;
use plotato_core::scene3d::flatten::lower_axes_3d_content;
use plotato_core::{AxesSpec, Camera3D, FigureSpec, LayerSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::Theme;
use resvg::tiny_skia::Pixmap;

/// Return `true` when `ax` contains at least one [`SeriesSpec::Layer`].
#[inline]
pub(super) fn has_layer_series(ax: &AxesSpec) -> bool {
    ax.series.iter().any(|s| matches!(s, SeriesSpec::Layer(_)))
}

/// Return `true` when `layer` is supported natively by the direct 3D CPU renderer.
pub(super) fn is_layer_3d_supported(spec: &FigureSpec, layer: &LayerSpec) -> bool {
    if matches!(layer, LayerSpec::Cube(_)) {
        return false;
    }
    if let Some(cmap) = layer.colormap_name()
        && spec.resolve_colormap(cmap).is_err()
    {
        return false;
    }
    true
}

/// Lower and rasterize all 3D layers in `ax` directly at native output pixel resolution and
/// composite straight-alpha RGBA8 pixels onto premultiplied `pixmap`.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_3d_layers(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    sx: f64,
    sy: f64,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let frame = Frame3D::from_axes_bounds(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        al.x_bounds,
        al.y_bounds,
        z_bounds,
        [
            ax.config.xscale.clone(),
            ax.config.yscale.clone(),
            ax.config.zscale.clone(),
        ],
        ax.config.invert_x,
        ax.config.invert_y,
    );

    let opts = ax.config.scene3d.unwrap_or_default();
    opts.validate()
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;

    let content = lower_axes_3d_content(
        spec,
        ax,
        &frame,
        &theme.cmap_sequential,
        theme.marker_size,
        theme.axes_edgecolor,
    )
    .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;

    if content.is_empty() {
        return Ok(());
    }

    let px0 = (pb.x * sx).floor() as i32;
    let py0 = (pb.y * sy).floor() as i32;
    let px1 = ((pb.x + pb.width) * sx).ceil() as i32;
    let py1 = ((pb.y + pb.height) * sy).ceil() as i32;
    let rw = (px1 - px0).max(1) as u32;
    let rh = (py1 - py0).max(1) as u32;

    let raster = rasterize_scene(&content, &frame, rw, rh, &opts.lighting)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;

    let dst_w = pixmap.width() as i32;
    let dst_h = pixmap.height() as i32;
    let dst_pixels = pixmap.data_mut();
    let src_w = raster.width as usize;

    for ry in 0..(raster.height as i32) {
        let dy = py0 + ry;
        if dy < 0 || dy >= dst_h {
            continue;
        }
        let dst_row = (dy as usize) * (dst_w as usize) * 4;
        let src_row = (ry as usize) * src_w * 4;
        for rx in 0..(raster.width as i32) {
            let dx = px0 + rx;
            if dx < 0 || dx >= dst_w {
                continue;
            }
            let s_idx = src_row + (rx as usize) * 4;
            let sa = raster.rgba[s_idx + 3];
            if sa == 0 {
                continue;
            }
            let d_idx = dst_row + (dx as usize) * 4;
            let sr = raster.rgba[s_idx];
            let sg = raster.rgba[s_idx + 1];
            let sb = raster.rgba[s_idx + 2];
            if sa == 255 {
                dst_pixels[d_idx] = sr;
                dst_pixels[d_idx + 1] = sg;
                dst_pixels[d_idx + 2] = sb;
                dst_pixels[d_idx + 3] = 255;
            } else {
                // Convert straight-alpha source to premultiplied and composite over premultiplied dst.
                let a = f32::from(sa) * (1.0 / 255.0);
                let inv_a = 1.0 - a;
                let out_r = (f32::from(sr) * a + f32::from(dst_pixels[d_idx]) * inv_a + 0.5)
                    .clamp(0.0, 255.0) as u8;
                let out_g = (f32::from(sg) * a + f32::from(dst_pixels[d_idx + 1]) * inv_a + 0.5)
                    .clamp(0.0, 255.0) as u8;
                let out_b = (f32::from(sb) * a + f32::from(dst_pixels[d_idx + 2]) * inv_a + 0.5)
                    .clamp(0.0, 255.0) as u8;
                let out_a = (f32::from(sa) + f32::from(dst_pixels[d_idx + 3]) * inv_a + 0.5)
                    .clamp(0.0, 255.0) as u8;
                dst_pixels[d_idx] = out_r;
                dst_pixels[d_idx + 1] = out_g;
                dst_pixels[d_idx + 2] = out_b;
                dst_pixels[d_idx + 3] = out_a;
            }
        }
    }

    Ok(())
}
