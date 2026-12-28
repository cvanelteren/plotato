//! Retained GPU display list (`SceneCache`) and `wgpu` render pass execution.

mod passes;
mod prepare;
mod types;

use plotato_core::{FigureSpec, RenderOptions};
use plotato_layout::{LayoutResult, Rect};
use plotato_style::pt_to_px;

use crate::context::{BufferUnmapGuard, GpuContext, compute_readback_layout};
use crate::tessellate;
use crate::text;
use crate::{RgbaImage, WgpuError, encode_png};

pub(crate) use passes::resolve_pass_target;
use passes::{PassEncodeParams, encode_scene_passes};
use prepare::prepare_scene_resources;

pub use types::{
    Batch2DKind, DrawBatch2D, DrawBatch3D, DrawBatchGlobe, DrawBatchImage, DrawBatchMarkers,
    SceneCache, SceneItem,
};

impl SceneCache {
    /// Tessellate `spec` and `layout` into a reusable GPU display list using default quality options.
    pub fn build(spec: &FigureSpec, layout: &LayoutResult) -> Result<Self, WgpuError> {
        Self::build_with_options(spec, layout, &RenderOptions::quality(spec.dpi))
    }

    /// Tessellate `spec` and `layout` into a GPU display list configured by `options`.
    pub fn build_with_options(
        spec: &FigureSpec,
        layout: &LayoutResult,
        options: &RenderOptions,
    ) -> Result<Self, WgpuError> {
        let _text_mode_guard =
            text::ActiveWgpuTextModeGuard::set(crate::native_fallback_text_mode(spec.text_mode));
        tessellate::build_scene(spec, layout, options)
    }

    /// Execute the retained display list on the cached GPU device at `dpi` and composite text.
    pub fn render_rgba(&self, dpi: f64) -> Result<RgbaImage, WgpuError> {
        self.render_rgba_with_msaa(dpi, self.default_msaa)
    }

    /// Execute the retained display list on the cached GPU device with explicit 1x vs 4x MSAA.
    pub fn render_rgba_with_msaa(&self, dpi: f64, msaa: bool) -> Result<RgbaImage, WgpuError> {
        self.render_pixels_with_msaa(dpi, msaa, false)
    }

    /// Execute the retained display list returning BGRA8 pixels directly (zero-swap GPUI fast path).
    pub fn render_bgra_with_msaa(&self, dpi: f64, msaa: bool) -> Result<RgbaImage, WgpuError> {
        self.render_pixels_with_msaa(dpi, msaa, true)
    }

    fn render_pixels_with_msaa(
        &self,
        dpi: f64,
        msaa: bool,
        bgra: bool,
    ) -> Result<RgbaImage, WgpuError> {
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(WgpuError::Device(format!("invalid dpi: {dpi}")));
        }
        if !self.fig_width_pt.is_finite()
            || !self.fig_height_pt.is_finite()
            || self.fig_width_pt <= 0.0
            || self.fig_height_pt <= 0.0
        {
            return Err(WgpuError::Device(format!(
                "invalid figure dimensions: {}x{} pt",
                self.fig_width_pt, self.fig_height_pt
            )));
        }
        let ctx = GpuContext::shared()?;
        let pipelines = ctx.pipelines(msaa);

        let raw_w = pt_to_px(self.fig_width_pt, dpi).round();
        let raw_h = pt_to_px(self.fig_height_pt, dpi).round();
        let max_dim = ctx.device.limits().max_texture_dimension_2d;
        if !raw_w.is_finite()
            || !raw_h.is_finite()
            || raw_w > max_dim as f64
            || raw_h > max_dim as f64
        {
            return Err(WgpuError::Device(format!(
                "target size {raw_w}x{raw_h} exceeds GPU max_texture_dimension_2d ({max_dim})"
            )));
        }
        let width_px = raw_w.max(1.0) as u32;
        let height_px = raw_h.max(1.0) as u32;

        let tex_extent = wgpu::Extent3d {
            width: width_px,
            height: height_px,
            depth_or_array_layers: 1,
        };

        let mut resources = prepare_scene_resources(self, &ctx, dpi, width_px, height_px)?;

        let (_, unpadded_bpr, _, pixel_bytes) = compute_readback_layout(width_px, height_px)?;
        let mut rt_guard = ctx
            .render_targets
            .lock()
            .map_err(|e| WgpuError::Device(format!("render target cache poisoned: {e}")))?;
        let needs_alloc = match rt_guard.as_ref() {
            Some(rt) => rt.width_px != width_px || rt.height_px != height_px || rt.msaa != msaa,
            None => true,
        };
        if needs_alloc {
            *rt_guard = Some(ctx.create_render_targets(width_px, height_px, msaa)?);
        }
        let Some(rt) = rt_guard.as_ref() else {
            return Err(WgpuError::Device(
                "render targets missing after initialization".to_string(),
            ));
        };
        let padded_bpr = rt.padded_bpr;
        let output_tex = &rt.output_tex;
        let staging_buf = &rt.staging_buf;

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plotato-encoder"),
            });

        let pass_params = PassEncodeParams {
            scene: self,
            ctx: &ctx,
            pipelines,
            rt,
            dpi,
            msaa,
        };
        encode_scene_passes(&mut encoder, &pass_params, &mut resources);

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: output_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height_px),
                },
            },
            tex_extent,
        );

        ctx.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let unmap_guard = BufferUnmapGuard::new(staging_buf);
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| WgpuError::Device(format!("device poll failed: {e:?}")))?;
        rx.recv()
            .map_err(|e| WgpuError::Device(format!("map channel failed: {e}")))?
            .map_err(|e| WgpuError::Device(format!("buffer map_async failed: {e:?}")))?;

        let mut pixels = vec![0u8; pixel_bytes];
        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| WgpuError::Device(format!("get_mapped_range failed: {e}")))?;
            copy_readback_rows(
                &mapped,
                &mut pixels,
                width_px,
                height_px,
                padded_bpr,
                unpadded_bpr,
                bgra,
            );
        }
        drop(unmap_guard);
        drop(rt_guard);

        // WGPU `ALPHA_BLENDING` over a transparent clear target produces premultiplied
        // RGB channels (`c * a`); convert back to straight RGBA/BGRA before text compositing
        // and PNG encoding so transparent exports match CPU pixel-for-pixel.
        if self.clear_color.a < 0.999 {
            for px in pixels.as_chunks_mut::<4>().0 {
                let a = px[3];
                if a > 0 && a < 255 {
                    let a_u32 = a as u32;
                    let half = a_u32 / 2;
                    px[0] = ((px[0] as u32 * 255 + half) / a_u32).min(255) as u8;
                    px[1] = ((px[1] as u32 * 255 + half) / a_u32).min(255) as u8;
                    px[2] = ((px[2] as u32 * 255 + half) / a_u32).min(255) as u8;
                }
            }
        }

        let _text_mode_guard = text::ActiveWgpuTextModeGuard::set(self.text_mode);
        if bgra {
            text::composite_labels_bgra_with_family(
                &mut pixels,
                width_px,
                height_px,
                &self.labels,
                dpi,
                &self.font_family,
            )?;
        } else {
            text::composite_labels_with_family(
                &mut pixels,
                width_px,
                height_px,
                &self.labels,
                dpi,
                &self.font_family,
            )?;
        }

        Ok(RgbaImage {
            width: width_px,
            height: height_px,
            pixels,
        })
    }

    /// Render the retained display list and encode as PNG bytes.
    pub fn render_png(&self, dpi: f64) -> Result<Vec<u8>, WgpuError> {
        let img = self.render_rgba(dpi)?;
        encode_png(&img)
    }
}

pub(crate) fn rect_to_scissor(
    rect: Rect,
    dpi: f64,
    tex_w: u32,
    tex_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    if tex_w == 0
        || tex_h == 0
        || !dpi.is_finite()
        || dpi <= 0.0
        || !rect.x.is_finite()
        || !rect.y.is_finite()
        || !rect.width.is_finite()
        || !rect.height.is_finite()
        || rect.width <= 0.0
        || rect.height <= 0.0
    {
        return None;
    }
    let max_w = tex_w as f64;
    let max_h = tex_h as f64;
    let x0 = pt_to_px(rect.x, dpi).floor().clamp(0.0, max_w) as u32;
    let y0 = pt_to_px(rect.y, dpi).floor().clamp(0.0, max_h) as u32;
    let x1 = pt_to_px(rect.right(), dpi).ceil().clamp(0.0, max_w) as u32;
    let y1 = pt_to_px(rect.bottom(), dpi).ceil().clamp(0.0, max_h) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0, y0, x1 - x0, y1 - y0))
}

pub(crate) type ViewportAndScissor = (f32, f32, f32, f32, u32, u32, u32, u32);

pub(crate) fn rect_to_viewport_and_scissor(
    rect: Rect,
    dpi: f64,
    tex_w: u32,
    tex_h: u32,
) -> Option<ViewportAndScissor> {
    let (sx, sy, sw, sh) = rect_to_scissor(rect, dpi, tex_w, tex_h)?;
    let max_w = tex_w as f32;
    let max_h = tex_h as f32;
    let vx = (pt_to_px(rect.x, dpi) as f32).clamp(0.0, (tex_w - 1) as f32);
    let vy = (pt_to_px(rect.y, dpi) as f32).clamp(0.0, (tex_h - 1) as f32);
    let mut vw = (pt_to_px(rect.width, dpi) as f32).clamp(1.0, (max_w - vx).max(0.0));
    let mut vh = (pt_to_px(rect.height, dpi) as f32).clamp(1.0, (max_h - vy).max(0.0));
    // Guard against IEEE-754 f32 rounding where `vx + vw > max_w` would trigger wgpu validation panic.
    while vx + vw > max_w && vw > 0.0 {
        vw = vw.next_down();
    }
    while vy + vh > max_h && vh > 0.0 {
        vh = vh.next_down();
    }
    if !vx.is_finite()
        || !vy.is_finite()
        || !vw.is_finite()
        || !vh.is_finite()
        || vw <= 0.0
        || vh <= 0.0
    {
        return None;
    }
    Some((vx, vy, vw, vh, sx, sy, sw, sh))
}

pub(crate) fn copy_readback_rows(
    mapped: &[u8],
    pixels: &mut [u8],
    _width_px: u32,
    height_px: u32,
    padded_bpr: u32,
    unpadded_bpr: usize,
    bgra: bool,
) {
    let row_bytes = unpadded_bpr;
    let src_stride = padded_bpr as usize;
    if !bgra {
        for row in 0..height_px as usize {
            let src_start = row * src_stride;
            let dst_start = row * row_bytes;
            pixels[dst_start..dst_start + row_bytes]
                .copy_from_slice(&mapped[src_start..src_start + row_bytes]);
        }
    } else {
        for row in 0..height_px as usize {
            let src = &mapped[row * src_stride..row * src_stride + row_bytes];
            let dst = &mut pixels[row * row_bytes..row * row_bytes + row_bytes];
            for (s, d) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0)
            {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = s[3];
            }
        }
    }
}
