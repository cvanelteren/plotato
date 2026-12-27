//! Retained GPU display list (`SceneCache`) and `wgpu` render pass execution.

use std::ops::Range;
use std::sync::Arc;

use glam::Vec3;
use plotato_core::{Camera3D, FigureSpec, RenderOptions};
use plotato_layout::{LayoutResult, Rect};
use plotato_style::{Color, pt_to_px};
use wgpu::util::DeviceExt as _;

use crate::context::{
    BufferUnmapGuard, CachedImageTexture, GpuContext, MarkerInstance, Uniforms2D, Uniforms3D,
    UniformsGlobe, UniformsImage, Vertex2D, Vertex3D, compute_readback_layout,
};
use crate::tessellate;
use crate::text::{self, TextLabel};
use crate::{RgbaImage, WgpuError, encode_png};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Batch2DKind {
    Static,
    Data(usize),
    Grid(usize),
    Ticks(usize),
}

#[derive(Debug, Clone)]
pub struct DrawBatch2D {
    pub scissor: Option<Rect>,
    pub kind: Batch2DKind,
    pub index_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchMarkers {
    pub scissor: Option<Rect>,
    pub data_axes_id: Option<usize>,
    pub instance_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatch3D {
    pub axes_id: usize,
    pub plot_box: Rect,
    pub camera: Camera3D,
    pub back_solid_range: Range<u32>,
    pub back_line_range: Range<u32>,
    pub solid_range: Range<u32>,
    pub line_range: Range<u32>,
    pub translucent_solid_range: Range<u32>,
    pub front_line_range: Range<u32>,
    pub(crate) translucent_base_indices: Vec<u32>,
    pub(crate) layer_content: Option<Arc<crate::scene3d_gpu::Scene3DBatchContent>>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchGlobe {
    pub axes_id: usize,
    pub plot_box: Rect,
    pub camera: Camera3D,
    pub ocean_color: [f32; 4],
    pub land_color: [f32; 4],
    pub globe_range: Range<u32>,
    pub solid_range: Range<u32>,
    pub line_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchImage {
    pub scissor: Option<Rect>,
    pub data_axes_id: Option<usize>,
    pub rect_pt: Rect,
    pub uv_rect: [f32; 4],
    pub nearest: bool,
    pub preserve_coverage: bool,
    pub texture_key: u64,
    pub width: u32,
    pub height: u32,
    pub rgba_pixels: Option<Arc<Vec<u8>>>,
}

#[derive(Debug, Clone)]
pub enum SceneItem {
    Batch2D(DrawBatch2D),
    BatchMarkers(DrawBatchMarkers),
    BatchImage(DrawBatchImage),
    Batch3D(DrawBatch3D),
    BatchGlobe(DrawBatchGlobe),
}

/// Retained GPU display list built from `FigureSpec` + `LayoutResult`.
#[derive(Debug, Clone)]
pub struct SceneCache {
    pub fig_width_pt: f64,
    pub fig_height_pt: f64,
    pub clear_color: Color,
    pub default_msaa: bool,
    pub vertices_2d: Vec<Vertex2D>,
    pub indices_2d: Vec<u32>,
    pub marker_instances: Vec<MarkerInstance>,
    pub vertices_3d: Vec<Vertex3D>,
    pub indices_3d: Vec<u32>,
    pub items: Vec<SceneItem>,
    pub labels: Vec<TextLabel>,
    pub tick_label_ranges: Vec<(usize, Range<usize>)>,
    pub font_family: String,
    pub text_mode: plotato_core::TextMode,
}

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

        let vbuf_2d = if !self.vertices_2d.is_empty() && !self.indices_2d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-2d-vbuf"),
                        contents: bytemuck::cast_slice(&self.vertices_2d),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let ibuf_2d = if !self.vertices_2d.is_empty() && !self.indices_2d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-2d-ibuf"),
                        contents: bytemuck::cast_slice(&self.indices_2d),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
            )
        } else {
            None
        };

        let inst_buf = if !self.marker_instances.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-markers-inst"),
                        contents: bytemuck::cast_slice(&self.marker_instances),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };

        let vbuf_3d = if !self.vertices_3d.is_empty() && !self.indices_3d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-3d-vbuf"),
                        contents: bytemuck::cast_slice(&self.vertices_3d),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let ibuf_3d = if !self.vertices_3d.is_empty() && !self.indices_3d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-3d-ibuf"),
                        contents: bytemuck::cast_slice(&self.indices_3d),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
            )
        } else {
            None
        };

        let u2d = Uniforms2D::identity(self.fig_width_pt, self.fig_height_pt);
        let ubuf_2d = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-2d-ubuf"),
                contents: bytemuck::bytes_of(&u2d),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg_2d = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("plotato-2d-bg"),
            layout: &ctx.bind_group_layout_2d,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf_2d.as_entire_binding(),
            }],
        });

        let light_dir = Vec3::new(0.38, -0.52, 0.76).normalize().to_array();
        let mut bg_image_list: Vec<Option<(Arc<CachedImageTexture>, wgpu::BindGroup)>> =
            Vec::with_capacity(self.items.len());
        let mut bg_3d_list: Vec<Option<wgpu::BindGroup>> = Vec::with_capacity(self.items.len());
        let mut bg_globe_list: Vec<Option<wgpu::BindGroup>> = Vec::with_capacity(self.items.len());
        let mut prepared_s3d_list: Vec<Option<crate::scene3d_gpu::retained::PreparedAxes3D>> =
            vec![None; self.items.len()];
        let has_s3d_layers = self
            .items
            .iter()
            .any(|item| matches!(item, SceneItem::Batch3D(b3) if b3.layer_content.is_some()));
        let mut s3d_cache = has_s3d_layers.then(|| {
            let mut c = crate::scene3d_gpu::retained::Scene3DLruCache::new(
                ctx.device.limits().max_buffer_size,
            );
            c.begin_frame();
            c
        });
        let s3d_bundle = has_s3d_layers.then(|| ctx.scene3d_pipelines());
        let sx_px = (width_px as f64) / self.fig_width_pt.max(1e-6);
        let sy_px = (height_px as f64) / self.fig_height_pt.max(1e-6);
        for (item_idx, item) in self.items.iter().enumerate() {
            match item {
                SceneItem::BatchImage(bi) => {
                    let dest_w_px = (bi.rect_pt.width * sx_px).ceil().max(1.0) as u32;
                    let dest_h_px = (bi.rect_pt.height * sy_px).ceil().max(1.0) as u32;
                    let downsampled_storage: Vec<u8>;
                    let (upload_key, upload_w, upload_h, upload_pixels): (
                        u64,
                        u32,
                        u32,
                        Option<&[u8]>,
                    ) = if bi.preserve_coverage
                        && bi.nearest
                        && (bi.width > dest_w_px || bi.height > dest_h_px)
                        && let Some(src_px) = bi.rgba_pixels.as_deref()
                    {
                        let dw = bi.width.min(dest_w_px).max(1);
                        let dh = bi.height.min(dest_h_px).max(1);
                        let k = bi.texture_key.rotate_left(17)
                            ^ ((dw as u64) << 32)
                            ^ (dh as u64)
                            ^ 0x9e37_79b9_7f4a_7c15;
                        downsampled_storage = crate::cpu_direct::downsample_rgba_coverage(
                            src_px,
                            bi.width as usize,
                            bi.height as usize,
                            dw as usize,
                            dh as usize,
                        );
                        (k, dw, dh, Some(downsampled_storage.as_slice()))
                    } else {
                        (
                            bi.texture_key,
                            bi.width,
                            bi.height,
                            bi.rgba_pixels.as_deref().map(Vec::as_slice),
                        )
                    };
                    let cached =
                        ctx.get_or_upload_image(upload_key, upload_w, upload_h, upload_pixels);
                    if let Some(tex) = cached {
                        let ui = UniformsImage {
                            fig_size: [self.fig_width_pt as f32, self.fig_height_pt as f32],
                            _pad0: [0.0, 0.0],
                            rect_pt: [
                                bi.rect_pt.x as f32,
                                bi.rect_pt.y as f32,
                                bi.rect_pt.width as f32,
                                bi.rect_pt.height as f32,
                            ],
                            uv_rect: bi.uv_rect,
                        };
                        let ubuf_img =
                            ctx.device
                                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                    label: Some("plotato-image-ubuf"),
                                    contents: bytemuck::bytes_of(&ui),
                                    usage: wgpu::BufferUsages::UNIFORM,
                                });
                        let sampler = if bi.nearest {
                            &ctx.sampler_nearest
                        } else {
                            &ctx.sampler_linear
                        };
                        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("plotato-image-bg"),
                            layout: &ctx.bind_group_layout_image,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: ubuf_img.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(&tex.view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Sampler(sampler),
                                },
                            ],
                        });
                        bg_image_list.push(Some((tex, bg)));
                    } else {
                        bg_image_list.push(None);
                    }
                    bg_3d_list.push(None);
                    bg_globe_list.push(None);
                }
                SceneItem::Batch3D(b3) => {
                    let aspect = if b3.plot_box.width.is_finite()
                        && b3.plot_box.height.is_finite()
                        && b3.plot_box.width > 0.0
                    {
                        (b3.plot_box.width / b3.plot_box.height.max(1.0)) as f32
                    } else {
                        1.0
                    };
                    let u3d = Uniforms3D {
                        view_proj: b3.camera.view_proj(aspect).to_cols_array_2d(),
                        light_dir,
                        _pad: 0.0,
                    };
                    let ubuf_3d =
                        ctx.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("plotato-3d-ubuf"),
                                contents: bytemuck::bytes_of(&u3d),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("plotato-3d-bg"),
                        layout: &ctx.bind_group_layout_3d,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf_3d.as_entire_binding(),
                        }],
                    });
                    bg_image_list.push(None);
                    bg_3d_list.push(Some(bg));
                    bg_globe_list.push(None);
                    if let (Some(lc), Some(cache), Some(bundle)) =
                        (b3.layer_content.as_ref(), s3d_cache.as_mut(), s3d_bundle)
                        && let Some((_, _, vw, vh, _, _, _, _)) =
                            rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                    {
                        let (u, vp) = crate::scene3d_gpu::build_scene3d_uniform(
                            &b3.camera,
                            vw,
                            vh,
                            dpi,
                            &lc.lighting,
                        );
                        let prep = cache.prepare_axes(
                            &ctx.device,
                            &ctx.queue,
                            bundle,
                            ctx.float32_filterable,
                            b3.axes_id,
                            &lc.content,
                            &u,
                            vp,
                        )?;
                        prepared_s3d_list[item_idx] = Some(prep);
                    }
                }
                SceneItem::BatchGlobe(bg_item) => {
                    let aspect = if bg_item.plot_box.width.is_finite()
                        && bg_item.plot_box.height.is_finite()
                        && bg_item.plot_box.width > 0.0
                    {
                        (bg_item.plot_box.width / bg_item.plot_box.height.max(1.0)) as f32
                    } else {
                        1.0
                    };
                    let vp = bg_item.camera.view_proj(aspect).to_cols_array_2d();
                    let ug = UniformsGlobe {
                        view_proj: vp,
                        light_dir: [light_dir[0], light_dir[1], light_dir[2], 0.0],
                        ocean_color: bg_item.ocean_color,
                        land_color: bg_item.land_color,
                    };
                    let ubuf_globe =
                        ctx.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("plotato-globe-ubuf"),
                                contents: bytemuck::bytes_of(&ug),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg_globe = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("plotato-globe-bg"),
                        layout: &ctx.bind_group_layout_globe,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: ubuf_globe.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&ctx.land_mask_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&ctx.land_mask_sampler),
                            },
                        ],
                    });
                    let u3d = Uniforms3D {
                        view_proj: vp,
                        light_dir,
                        _pad: 0.0,
                    };
                    let ubuf_3d =
                        ctx.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("plotato-globe-3d-ubuf"),
                                contents: bytemuck::bytes_of(&u3d),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg3 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("plotato-globe-3d-bg"),
                        layout: &ctx.bind_group_layout_3d,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf_3d.as_entire_binding(),
                        }],
                    });
                    bg_image_list.push(None);
                    bg_3d_list.push(Some(bg3));
                    bg_globe_list.push(Some(bg_globe));
                }
                _ => {
                    bg_image_list.push(None);
                    bg_3d_list.push(None);
                    bg_globe_list.push(None);
                }
            }
        }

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
        let rt = rt_guard.as_ref().expect("render targets initialized");
        let padded_bpr = rt.padded_bpr;
        let depth_gen = rt.depth_gen;
        let msaa_view = rt.msaa_view.as_ref();
        let output_view = &rt.output_view;
        let depth_view = &rt.depth_view;
        let output_tex = &rt.output_tex;
        let staging_buf = &rt.staging_buf;

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plotato-encoder"),
            });

        // Split into sub-passes whenever a 2nd+ 3D subplot begins so every 3D subplot
        // gets a pristine cleared hardware depth buffer (1.0) without cross-subplot leakage.
        let mut pass_ranges: Vec<Range<usize>> = Vec::new();
        let mut pass_start = 0usize;
        let mut seen_3d_in_pass = false;
        for (idx, item) in self.items.iter().enumerate() {
            if matches!(item, SceneItem::Batch3D(_) | SceneItem::BatchGlobe(_)) {
                if seen_3d_in_pass {
                    pass_ranges.push(pass_start..idx);
                    pass_start = idx;
                }
                seen_3d_in_pass = true;
            }
        }
        pass_ranges.push(pass_start..self.items.len());

        // Premultiply clear RGB by alpha so ALPHA_BLENDING and the final straight-RGBA
        // unpremultiplication recover exact straight channels for partial-alpha backgrounds.
        let clear_a = self.clear_color.a as f64;
        let clear = wgpu::Color {
            r: self.clear_color.r as f64 * clear_a,
            g: self.clear_color.g as f64 * clear_a,
            b: self.clear_color.b as f64 * clear_a,
            a: clear_a,
        };
        let last_pass = pass_ranges.len() - 1;

        for (pass_idx, range) in pass_ranges.into_iter().enumerate() {
            let is_first = pass_idx == 0;
            let is_last = pass_idx == last_pass;
            let vol_item_idx = range.clone().find(|&idx| {
                prepared_s3d_list[idx]
                    .as_ref()
                    .is_some_and(|p| p.has_volumes())
            });
            let draw_2d_or_globe = |rpass: &mut wgpu::RenderPass<'_>, item_idx: usize| match &self
                .items[item_idx]
            {
                SceneItem::Batch2D(b2) => {
                    if b2.index_range.start >= b2.index_range.end {
                        return;
                    }
                    let (Some(vb), Some(ib)) = (&vbuf_2d, &ibuf_2d) else {
                        return;
                    };
                    rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                    if let Some(scissor_pt) = b2.scissor {
                        let Some((sx, sy, sw, sh)) =
                            rect_to_scissor(scissor_pt, dpi, width_px, height_px)
                        else {
                            return;
                        };
                        rpass.set_scissor_rect(sx, sy, sw, sh);
                    } else {
                        rpass.set_scissor_rect(0, 0, width_px, height_px);
                    }
                    rpass.set_pipeline(&pipelines.pipeline_2d);
                    rpass.set_bind_group(0, &bg_2d, &[]);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(b2.index_range.clone(), 0, 0..1);
                }
                SceneItem::BatchMarkers(bm) => {
                    if bm.instance_range.start >= bm.instance_range.end {
                        return;
                    }
                    let Some(ibuf) = &inst_buf else {
                        return;
                    };
                    rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                    if let Some(scissor_pt) = bm.scissor {
                        let Some((sx, sy, sw, sh)) =
                            rect_to_scissor(scissor_pt, dpi, width_px, height_px)
                        else {
                            return;
                        };
                        rpass.set_scissor_rect(sx, sy, sw, sh);
                    } else {
                        rpass.set_scissor_rect(0, 0, width_px, height_px);
                    }
                    rpass.set_pipeline(&pipelines.pipeline_markers);
                    rpass.set_bind_group(0, &bg_2d, &[]);
                    rpass.set_vertex_buffer(0, ctx.quad_vbuf.slice(..));
                    rpass.set_vertex_buffer(1, ibuf.slice(..));
                    rpass.draw(0..6, bm.instance_range.clone());
                }
                SceneItem::BatchImage(bi) => {
                    let Some((_, bg_img)) = bg_image_list[item_idx].as_ref() else {
                        return;
                    };
                    rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                    if let Some(scissor_pt) = bi.scissor {
                        let Some((sx, sy, sw, sh)) =
                            rect_to_scissor(scissor_pt, dpi, width_px, height_px)
                        else {
                            return;
                        };
                        rpass.set_scissor_rect(sx, sy, sw, sh);
                    } else {
                        rpass.set_scissor_rect(0, 0, width_px, height_px);
                    }
                    rpass.set_pipeline(&pipelines.pipeline_image);
                    rpass.set_bind_group(0, bg_img, &[]);
                    rpass.draw(0..6, 0..1);
                }
                SceneItem::BatchGlobe(bg_item) => {
                    let (Some(vb), Some(ib)) = (&vbuf_3d, &ibuf_3d) else {
                        return;
                    };
                    let (Some(bg_globe), Some(bg3)) = (
                        bg_globe_list[item_idx].as_ref(),
                        bg_3d_list[item_idx].as_ref(),
                    ) else {
                        return;
                    };
                    let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                        rect_to_viewport_and_scissor(bg_item.plot_box, dpi, width_px, height_px)
                    else {
                        return;
                    };

                    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);

                    if bg_item.globe_range.start < bg_item.globe_range.end {
                        rpass.set_pipeline(&pipelines.pipeline_globe);
                        rpass.set_bind_group(0, bg_globe, &[]);
                        rpass.draw_indexed(bg_item.globe_range.clone(), 0, 0..1);
                    }
                    if bg_item.solid_range.start < bg_item.solid_range.end {
                        rpass.set_pipeline(&pipelines.pipeline_3d_solid);
                        rpass.set_bind_group(0, bg3, &[]);
                        rpass.draw_indexed(bg_item.solid_range.clone(), 0, 0..1);
                    }
                    if bg_item.line_range.start < bg_item.line_range.end {
                        rpass.set_pipeline(&pipelines.pipeline_3d_line);
                        rpass.set_bind_group(0, bg3, &[]);
                        rpass.draw_indexed(bg_item.line_range.clone(), 0, 0..1);
                    }
                }
                SceneItem::Batch3D(_) => {}
            };

            let draw_b3_opaque = |rpass: &mut wgpu::RenderPass<'_>,
                                  item_idx: usize,
                                  s3d_cache_ref: Option<
                &crate::scene3d_gpu::retained::Scene3DLruCache,
            >| {
                let SceneItem::Batch3D(b3) = &self.items[item_idx] else {
                    return;
                };
                let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                    rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                else {
                    return;
                };
                rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                rpass.set_scissor_rect(sx, sy, sw, sh);
                if let (Some(vb), Some(ib), Some(bg3)) =
                    (&vbuf_3d, &ibuf_3d, bg_3d_list[item_idx].as_ref())
                {
                    rpass.set_bind_group(0, bg3, &[]);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    if b3.back_solid_range.start < b3.back_solid_range.end {
                        rpass.set_pipeline(&pipelines.pipeline_3d_back_solid);
                        rpass.draw_indexed(b3.back_solid_range.clone(), 0, 0..1);
                    }
                    if b3.back_line_range.start < b3.back_line_range.end {
                        rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
                        rpass.draw_indexed(b3.back_line_range.clone(), 0, 0..1);
                    }
                    if b3.solid_range.start < b3.solid_range.end {
                        rpass.set_pipeline(&pipelines.pipeline_3d_solid);
                        rpass.draw_indexed(b3.solid_range.clone(), 0, 0..1);
                    }
                    if b3.line_range.start < b3.line_range.end {
                        rpass.set_pipeline(&pipelines.pipeline_3d_line);
                        rpass.draw_indexed(b3.line_range.clone(), 0, 0..1);
                    }
                }
                if let (Some(prep), Some(cache), Some(bundle)) = (
                    prepared_s3d_list[item_idx].as_ref(),
                    s3d_cache_ref,
                    s3d_bundle,
                ) {
                    cache.draw_pass_a(rpass, bundle, prep, msaa);
                }
            };

            let draw_b3_overlay = |rpass: &mut wgpu::RenderPass<'_>,
                                   item_idx: usize,
                                   s3d_cache_ref: Option<
                &crate::scene3d_gpu::retained::Scene3DLruCache,
            >| {
                let SceneItem::Batch3D(b3) = &self.items[item_idx] else {
                    return;
                };
                let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                    rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                else {
                    return;
                };
                rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                rpass.set_scissor_rect(sx, sy, sw, sh);
                if let (Some(vb), Some(ib), Some(bg3)) =
                    (&vbuf_3d, &ibuf_3d, bg_3d_list[item_idx].as_ref())
                    && b3.translucent_solid_range.start < b3.translucent_solid_range.end
                {
                    rpass.set_bind_group(0, bg3, &[]);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.set_pipeline(&pipelines.pipeline_3d_translucent);
                    rpass.draw_indexed(b3.translucent_solid_range.clone(), 0, 0..1);
                }
                if let (Some(prep), Some(cache), Some(bundle)) = (
                    prepared_s3d_list[item_idx].as_ref(),
                    s3d_cache_ref,
                    s3d_bundle,
                ) {
                    cache.draw_pass_c_overlay(rpass, bundle, prep, msaa);
                }
                if let (Some(vb), Some(ib), Some(bg3)) =
                    (&vbuf_3d, &ibuf_3d, bg_3d_list[item_idx].as_ref())
                    && b3.front_line_range.start < b3.front_line_range.end
                {
                    rpass.set_bind_group(0, bg3, &[]);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
                    rpass.draw_indexed(b3.front_line_range.clone(), 0, 0..1);
                }
            };

            if let Some(v_idx) = vol_item_idx {
                let mid_color_view = msaa_view.unwrap_or(output_view);
                // Pass A: opaque geometry + depth stored for Pass B raymarching and Pass C overlay.
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-scene3d-pass-a"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: mid_color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: if is_first {
                                    wgpu::LoadOp::Clear(clear)
                                } else {
                                    wgpu::LoadOp::Load
                                },
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    for item_idx in range.start..v_idx {
                        draw_2d_or_globe(&mut rpass, item_idx);
                    }
                    draw_b3_opaque(&mut rpass, v_idx, s3d_cache.as_ref());
                }

                // Pass B: volume raymarching with depth bound as a read-only texture (not attached).
                if let (SceneItem::Batch3D(b3), Some(prep), Some(cache), Some(bundle)) = (
                    &self.items[v_idx],
                    prepared_s3d_list[v_idx].as_ref(),
                    s3d_cache.as_mut(),
                    s3d_bundle,
                ) && let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                    rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-scene3d-pass-b-volume"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: mid_color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                    cache.draw_pass_b_volumes(
                        &ctx.device,
                        &mut rpass,
                        bundle,
                        prep,
                        depth_view,
                        depth_gen,
                        msaa,
                    );
                }

                // Pass C: translucent overlay + front chrome + trailing 2D items over loaded depth.
                let (color_view, resolve_target, store_op) = if let Some(mv) = msaa_view {
                    (
                        mv,
                        if is_last { Some(output_view) } else { None },
                        if is_last {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    )
                } else {
                    (output_view, None, wgpu::StoreOp::Store)
                };
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-scene3d-pass-c-overlay"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: color_view,
                            depth_slice: None,
                            resolve_target,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: store_op,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    draw_b3_overlay(&mut rpass, v_idx, s3d_cache.as_ref());
                    for item_idx in (v_idx + 1)..range.end {
                        draw_2d_or_globe(&mut rpass, item_idx);
                    }
                }
            } else {
                let (color_view, resolve_target, store_op) = if let Some(mv) = msaa_view {
                    (
                        mv,
                        if is_last { Some(output_view) } else { None },
                        if is_last {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    )
                } else {
                    (output_view, None, wgpu::StoreOp::Store)
                };

                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("plotato-main-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        depth_slice: None,
                        resolve_target,
                        ops: wgpu::Operations {
                            load: if is_first {
                                wgpu::LoadOp::Clear(clear)
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: store_op,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                for item_idx in range {
                    if matches!(self.items[item_idx], SceneItem::Batch3D(_)) {
                        draw_b3_opaque(&mut rpass, item_idx, s3d_cache.as_ref());
                        draw_b3_overlay(&mut rpass, item_idx, s3d_cache.as_ref());
                    } else {
                        draw_2d_or_globe(&mut rpass, item_idx);
                    }
                }
            }
        }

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
            for px in pixels.chunks_exact_mut(4) {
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

pub(crate) fn rect_to_viewport_and_scissor(
    rect: Rect,
    dpi: f64,
    tex_w: u32,
    tex_h: u32,
) -> Option<(f32, f32, f32, f32, u32, u32, u32, u32)> {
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
            for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = s[3];
            }
        }
    }
}
