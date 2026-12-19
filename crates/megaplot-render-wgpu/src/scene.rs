//! Retained GPU display list (`SceneCache`) and `wgpu` render pass execution.

use std::ops::Range;

use glam::Vec3;
use megaplot_core::{Camera3D, FigureSpec, RenderOptions};
use megaplot_layout::{LayoutResult, Rect};
use megaplot_style::{Color, pt_to_px};
use wgpu::util::DeviceExt as _;

use crate::context::{
    COLOR_FORMAT, DEPTH_FORMAT, GpuContext, MSAA_SAMPLE_COUNT, MarkerInstance, Uniforms2D,
    Uniforms3D, UniformsGlobe, Vertex2D, Vertex3D,
};
use crate::tessellate;
use crate::text::{self, TextLabel};
use crate::{RgbaImage, WgpuError, encode_png};

#[derive(Debug, Clone)]
pub struct DrawBatch2D {
    pub scissor: Option<Rect>,
    pub index_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchMarkers {
    pub scissor: Option<Rect>,
    pub instance_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatch3D {
    pub plot_box: Rect,
    pub camera: Camera3D,
    pub back_solid_range: Range<u32>,
    pub back_line_range: Range<u32>,
    pub solid_range: Range<u32>,
    pub line_range: Range<u32>,
    pub front_line_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchGlobe {
    pub plot_box: Rect,
    pub camera: Camera3D,
    pub ocean_color: [f32; 4],
    pub land_color: [f32; 4],
    pub globe_range: Range<u32>,
    pub solid_range: Range<u32>,
    pub line_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub enum SceneItem {
    Batch2D(DrawBatch2D),
    BatchMarkers(DrawBatchMarkers),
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
        tessellate::build_scene(spec, layout, options)
    }

    /// Execute the retained display list on the cached GPU device at `dpi` and composite text.
    pub fn render_rgba(&self, dpi: f64) -> Result<RgbaImage, WgpuError> {
        self.render_rgba_with_msaa(dpi, self.default_msaa)
    }

    /// Execute the retained display list on the cached GPU device with explicit 1x vs 4x MSAA.
    pub fn render_rgba_with_msaa(&self, dpi: f64, msaa: bool) -> Result<RgbaImage, WgpuError> {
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

        let sample_count = if msaa { MSAA_SAMPLE_COUNT } else { 1 };

        let msaa_tex = if msaa {
            Some(ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("megaplot-msaa-color"),
                size: tex_extent,
                mip_level_count: 1,
                sample_count: MSAA_SAMPLE_COUNT,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }))
        } else {
            None
        };
        let msaa_view = msaa_tex
            .as_ref()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));

        let output_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if msaa {
                "megaplot-resolve-color"
            } else {
                "megaplot-1x-color"
            }),
            size: tex_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if msaa {
                "megaplot-depth-msaa"
            } else {
                "megaplot-depth-1x"
            }),
            size: tex_extent,
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let vbuf_2d = if !self.vertices_2d.is_empty() && !self.indices_2d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("megaplot-2d-vbuf"),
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
                        label: Some("megaplot-2d-ibuf"),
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
                        label: Some("megaplot-markers-inst"),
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
                        label: Some("megaplot-3d-vbuf"),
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
                        label: Some("megaplot-3d-ibuf"),
                        contents: bytemuck::cast_slice(&self.indices_3d),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
            )
        } else {
            None
        };

        let u2d = Uniforms2D {
            fig_size: [self.fig_width_pt as f32, self.fig_height_pt as f32],
            _pad: [0.0, 0.0],
        };
        let ubuf_2d = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("megaplot-2d-ubuf"),
                contents: bytemuck::bytes_of(&u2d),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg_2d = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("megaplot-2d-bg"),
            layout: &ctx.bind_group_layout_2d,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf_2d.as_entire_binding(),
            }],
        });

        let light_dir = Vec3::new(0.38, -0.52, 0.76).normalize().to_array();
        let mut bg_3d_list: Vec<Option<wgpu::BindGroup>> = Vec::with_capacity(self.items.len());
        let mut bg_globe_list: Vec<Option<wgpu::BindGroup>> = Vec::with_capacity(self.items.len());
        for item in &self.items {
            match item {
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
                                label: Some("megaplot-3d-ubuf"),
                                contents: bytemuck::bytes_of(&u3d),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("megaplot-3d-bg"),
                        layout: &ctx.bind_group_layout_3d,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf_3d.as_entire_binding(),
                        }],
                    });
                    bg_3d_list.push(Some(bg));
                    bg_globe_list.push(None);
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
                                label: Some("megaplot-globe-ubuf"),
                                contents: bytemuck::bytes_of(&ug),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg_globe = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("megaplot-globe-bg"),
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
                                label: Some("megaplot-globe-3d-ubuf"),
                                contents: bytemuck::bytes_of(&u3d),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg3 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("megaplot-globe-3d-bg"),
                        layout: &ctx.bind_group_layout_3d,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf_3d.as_entire_binding(),
                        }],
                    });
                    bg_3d_list.push(Some(bg3));
                    bg_globe_list.push(Some(bg_globe));
                }
                _ => {
                    bg_3d_list.push(None);
                    bg_globe_list.push(None);
                }
            }
        }

        let unpadded_bpr = width_px * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let readback_size = padded_bpr as u64 * height_px as u64;
        let staging_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("megaplot-readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("megaplot-encoder"),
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

        let clear = wgpu::Color {
            r: self.clear_color.r as f64,
            g: self.clear_color.g as f64,
            b: self.clear_color.b as f64,
            a: self.clear_color.a as f64,
        };
        let last_pass = pass_ranges.len() - 1;

        for (pass_idx, range) in pass_ranges.into_iter().enumerate() {
            let is_first = pass_idx == 0;
            let is_last = pass_idx == last_pass;

            let (color_view, resolve_target, store_op) = if let Some(ref mv) = msaa_view {
                (
                    mv,
                    if is_last { Some(&output_view) } else { None },
                    if is_last {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                )
            } else {
                (&output_view, None, wgpu::StoreOp::Store)
            };

            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("megaplot-main-pass"),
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
                    view: &depth_view,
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
                match &self.items[item_idx] {
                    SceneItem::Batch2D(b2) => {
                        if b2.index_range.start >= b2.index_range.end {
                            continue;
                        }
                        let (Some(vb), Some(ib)) = (&vbuf_2d, &ibuf_2d) else {
                            continue;
                        };
                        rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                        if let Some(scissor_pt) = b2.scissor {
                            let Some((sx, sy, sw, sh)) =
                                rect_to_scissor(scissor_pt, dpi, width_px, height_px)
                            else {
                                continue;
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
                            continue;
                        }
                        let Some(ibuf) = &inst_buf else {
                            continue;
                        };
                        rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                        if let Some(scissor_pt) = bm.scissor {
                            let Some((sx, sy, sw, sh)) =
                                rect_to_scissor(scissor_pt, dpi, width_px, height_px)
                            else {
                                continue;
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
                    SceneItem::Batch3D(b3) => {
                        let (Some(vb), Some(ib)) = (&vbuf_3d, &ibuf_3d) else {
                            continue;
                        };
                        let Some(bg3) = bg_3d_list[item_idx].as_ref() else {
                            continue;
                        };
                        let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                            rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                        else {
                            continue;
                        };

                        rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                        rpass.set_scissor_rect(sx, sy, sw, sh);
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
                        if b3.front_line_range.start < b3.front_line_range.end {
                            rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
                            rpass.draw_indexed(b3.front_line_range.clone(), 0, 0..1);
                        }
                    }
                    SceneItem::BatchGlobe(bg_item) => {
                        let (Some(vb), Some(ib)) = (&vbuf_3d, &ibuf_3d) else {
                            continue;
                        };
                        let (Some(bg_globe), Some(bg3)) = (
                            bg_globe_list[item_idx].as_ref(),
                            bg_3d_list[item_idx].as_ref(),
                        ) else {
                            continue;
                        };
                        let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                            rect_to_viewport_and_scissor(bg_item.plot_box, dpi, width_px, height_px)
                        else {
                            continue;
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
                }
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &output_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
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
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| WgpuError::Device(format!("device poll failed: {e:?}")))?;
        rx.recv()
            .map_err(|e| WgpuError::Device(format!("map channel failed: {e}")))?
            .map_err(|e| WgpuError::Device(format!("buffer map_async failed: {e:?}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| WgpuError::Device(format!("get_mapped_range failed: {e}")))?;
        let mut pixels = vec![0u8; (unpadded_bpr * height_px) as usize];
        for row in 0..height_px as usize {
            let src_start = row * padded_bpr as usize;
            let dst_start = row * unpadded_bpr as usize;
            pixels[dst_start..dst_start + unpadded_bpr as usize]
                .copy_from_slice(&mapped[src_start..src_start + unpadded_bpr as usize]);
        }
        drop(mapped);
        staging_buf.unmap();

        text::composite_labels(&mut pixels, width_px, height_px, &self.labels, dpi)?;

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
