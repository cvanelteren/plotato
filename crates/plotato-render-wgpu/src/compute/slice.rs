//! Interactive 2D image-cube slice engine backed by an `R32Float` `texture_2d_array` LRU ring
//! (up to 256 resident planes with +/-2 prefetch) and Linear/Log WGSL shader normalization.

use crate::compute::slice_cache::{
    MAX_SLICE_CACHE_LAYERS, SliceLruCache, SlicePlaneKey, cube_content_key,
    prefetch_neighbor_indices, render_slice_cpu_rgba, supports_shader_norm,
};
use crate::context::{
    BufferUnmapGuard, COLOR_FORMAT, DEPTH_FORMAT, GpuContext, compute_readback_layout,
};
use crate::{RgbaImage, WgpuError};
use plotato_core::cube::{cube_resolved_limits, extract_cube_slice_f32};
use plotato_core::{
    ColorNorm, FigureSpec, ImageCubeLayer, Interpolation, LayerSpec, SeriesSpec, SliceAxis,
    SliceView,
};
use plotato_layout::LayoutResult;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// WGSL source for the interactive `R32Float` image-cube slice shader.
pub const SLICE_WGSL: &str = include_str!("shaders/slice.wgsl");

const SLICE_LUT_LEN: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SliceUniform {
    fig_size: [f32; 2],
    dims: [f32; 2],
    rect_pt: [f32; 4],
    uv_rect: [f32; 4],
    vrange: [f32; 4],
    layer: u32,
    norm_kind: u32,
    bilinear: u32,
    alpha: f32,
}

const _: () = assert!(std::mem::size_of::<SliceUniform>() == 80);

/// Validate `slice.wgsl` through `wgpu::naga` without requiring a GPU adapter.
pub fn validate_slice_wgsl() -> Result<(), String> {
    let module = wgpu::naga::front::wgsl::parse_str(SLICE_WGSL)
        .map_err(|e| format!("slice.wgsl parse error: {}", e.emit_to_string(SLICE_WGSL)))?;
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("slice.wgsl validation error: {e}"))?;
    Ok(())
}

struct ArrayRing {
    dims: (u32, u32),
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    lru: SliceLruCache,
}

/// GPU image-cube slice renderer maintaining an `R32Float` `texture_2d_array` LRU ring (up to 256
/// planes) with `±2` slice prefetching and Linear/Log WGSL shader normalization.
pub struct GpuSliceRenderer {
    ctx: Arc<GpuContext>,
    bgl: wgpu::BindGroupLayout,
    pipeline_standalone: wgpu::RenderPipeline,
    pipeline_depth: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    ring: Option<ArrayRing>,
    lut_cache: HashMap<String, (wgpu::Texture, wgpu::TextureView)>,
    upload_count: u64,
}

impl GpuSliceRenderer {
    /// Create a [`GpuSliceRenderer`] backed by `ctx`.
    pub fn new(ctx: Arc<GpuContext>) -> Self {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("plotato_compute_slice_wgsl"),
                source: wgpu::ShaderSource::Wgsl(SLICE_WGSL.into()),
            });

        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("plotato_compute_slice_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(80),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });

        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("plotato_compute_slice_layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });

        let make_pipeline = |with_depth: bool| {
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if with_depth {
                        "plotato_compute_slice_depth_pipeline"
                    } else {
                        "plotato_compute_slice_pipeline"
                    }),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_slice"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_slice"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: COLOR_FORMAT,
                            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        unclipped_depth: false,
                        polygon_mode: wgpu::PolygonMode::Fill,
                        conservative: false,
                    },
                    depth_stencil: with_depth.then_some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: 1,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                    cache: None,
                })
        };

        let pipeline_standalone = make_pipeline(false);
        let pipeline_depth = make_pipeline(true);
        let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato_compute_slice_uniform"),
            size: std::mem::size_of::<SliceUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            ctx,
            bgl,
            pipeline_standalone,
            pipeline_depth,
            uniform_buf,
            ring: None,
            lut_cache: HashMap::new(),
            upload_count: 0,
        }
    }

    /// Create a [`GpuSliceRenderer`] on the shared process-wide [`GpuContext`].
    pub fn shared() -> Result<Self, WgpuError> {
        Ok(Self::new(GpuContext::shared()?))
    }

    /// Total number of `R32Float` plane uploads performed so far.
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }

    fn ensure_plane_and_prefetch(
        &mut self,
        layer: &ImageCubeLayer,
    ) -> Result<(u32, u32, u32), WgpuError> {
        let (vals, nrows, ncols, _ext) =
            extract_cube_slice_f32(layer).map_err(|e| WgpuError::Device(e.to_string()))?;
        let dims = (ncols as u32, nrows as u32);
        if self.ring.as_ref().is_none_or(|r| r.dims != dims) {
            let max_layers = self
                .ctx
                .device
                .limits()
                .max_texture_array_layers
                .clamp(1, MAX_SLICE_CACHE_LAYERS);
            let texture = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("plotato_slice_r32f_ring"),
                size: wgpu::Extent3d {
                    width: dims.0,
                    height: dims.1,
                    depth_or_array_layers: max_layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            self.ring = Some(ArrayRing {
                dims,
                texture,
                view,
                lru: SliceLruCache::new(max_layers),
            });
        }

        let cube_key = cube_content_key(layer);
        let active_key = SlicePlaneKey {
            cube_key,
            axis: layer.view.axis,
            index: layer.view.index,
            time: layer.view.time,
        };
        let Some(ring) = self.ring.as_mut() else {
            return Err(WgpuError::Device(
                "slice ring texture missing after initialization".to_string(),
            ));
        };
        let (active_slot, hit) = ring.lru.acquire(active_key);
        if !hit {
            upload_r32f_plane(
                &self.ctx.queue,
                &ring.texture,
                active_slot,
                dims.0,
                dims.1,
                &vals,
            );
            self.upload_count += 1;
        }

        let axis_len = match layer.view.axis {
            SliceAxis::X => layer.dims[3],
            SliceAxis::Y => layer.dims[2],
            SliceAxis::Z => layer.dims[1],
        };
        for nb_idx in prefetch_neighbor_indices(layer.view.index, axis_len) {
            let nb_key = SlicePlaneKey {
                cube_key,
                axis: layer.view.axis,
                index: nb_idx,
                time: layer.view.time,
            };
            if ring.lru.get_touch(nb_key).is_some() {
                continue;
            }
            let mut nb_layer = layer.clone();
            nb_layer.view = SliceView {
                axis: layer.view.axis,
                index: nb_idx,
                time: layer.view.time,
            };
            if let Ok((nb_vals, nb_rows, nb_cols, _)) = extract_cube_slice_f32(&nb_layer)
                && (nb_cols as u32, nb_rows as u32) == dims
            {
                let (slot, nb_hit) = ring.lru.acquire(nb_key);
                if !nb_hit {
                    upload_r32f_plane(
                        &self.ctx.queue,
                        &ring.texture,
                        slot,
                        dims.0,
                        dims.1,
                        &nb_vals,
                    );
                    self.upload_count += 1;
                }
            }
        }
        let final_slot = ring.lru.get_touch(active_key).unwrap_or(active_slot);
        Ok((final_slot, dims.0, dims.1))
    }

    fn ensure_lut(&mut self, spec: &FigureSpec, cmap_name: &str) -> Result<(), WgpuError> {
        if self.lut_cache.contains_key(cmap_name) {
            return Ok(());
        }
        let cmap = spec
            .resolve_colormap(cmap_name)
            .map_err(|e| WgpuError::Device(e.to_string()))?;
        let mut bytes = Vec::with_capacity(SLICE_LUT_LEN * 4);
        let denom = (SLICE_LUT_LEN - 1) as f64;
        for i in 0..SLICE_LUT_LEN {
            bytes.extend_from_slice(&cmap.sample(i as f64 / denom).to_rgba8());
        }
        let tex = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("plotato_slice_lut_4096"),
            size: wgpu::Extent3d {
                width: SLICE_LUT_LEN as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((SLICE_LUT_LEN * 4) as u32),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: SLICE_LUT_LEN as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.lut_cache.insert(cmap_name.to_string(), (tex, view));
        Ok(())
    }

    fn build_uniform(
        layer: &ImageCubeLayer,
        slot: u32,
        ncols: u32,
        nrows: u32,
        fig_size: [f32; 2],
        rect_pt: [f32; 4],
        uv_rect: [f32; 4],
    ) -> SliceUniform {
        let (vmin, vmax) = cube_resolved_limits(layer);
        let (norm_kind, vrange) = match layer.map.norm {
            ColorNorm::Log if vmin > 0.0 && vmax > vmin => {
                let ln_lo = vmin.ln();
                let ln_hi = vmax.ln();
                let inv = if ln_hi > ln_lo {
                    1.0 / (ln_hi - ln_lo)
                } else {
                    0.0
                };
                (1u32, [vmin as f32, vmax as f32, ln_lo as f32, inv as f32])
            }
            _ => {
                let inv = if vmax > vmin {
                    1.0 / (vmax - vmin)
                } else {
                    0.0
                };
                (0u32, [vmin as f32, vmax as f32, 0.0, inv as f32])
            }
        };
        SliceUniform {
            fig_size,
            dims: [ncols as f32, nrows as f32],
            rect_pt,
            uv_rect,
            vrange,
            layer: slot,
            norm_kind,
            bilinear: u32::from(layer.interpolation == Interpolation::Bilinear),
            alpha: layer.common.alpha.clamp(0.0, 1.0),
        }
    }

    fn create_bind_group(&self, cmap_name: &str) -> Result<wgpu::BindGroup, WgpuError> {
        let ring_view = &self
            .ring
            .as_ref()
            .ok_or_else(|| WgpuError::Device("slice ring texture not initialized".to_string()))?
            .view;
        let (_, lut_view) = self
            .lut_cache
            .get(cmap_name)
            .ok_or_else(|| WgpuError::Device(format!("slice LUT missing for {cmap_name}")))?;
        Ok(self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plotato_compute_slice_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(ring_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(lut_view),
                    },
                ],
            }))
    }

    /// Render the active slice of `layer` to a standalone straight-alpha RGBA8 image.
    pub fn render_slice_rgba(
        &mut self,
        spec: &FigureSpec,
        layer: &ImageCubeLayer,
        width: u32,
        height: u32,
    ) -> Result<RgbaImage, WgpuError> {
        let (vmin, vmax) = cube_resolved_limits(layer);
        if !supports_shader_norm(&layer.map.norm, vmin, vmax) {
            return render_slice_cpu_rgba(spec, layer, width, height);
        }
        let w = width.max(1);
        let h = height.max(1);
        let (slot, ncols, nrows) = self.ensure_plane_and_prefetch(layer)?;
        self.ensure_lut(spec, &layer.map.colormap)?;

        let uni = Self::build_uniform(
            layer,
            slot,
            ncols,
            nrows,
            [w as f32, h as f32],
            [0.0, 0.0, w as f32, h as f32],
            [0.0, 1.0, 1.0, 0.0],
        );
        self.ctx
            .queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uni));
        let bg = self.create_bind_group(&layer.map.colormap)?;

        let target_tex = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("plotato_slice_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let (padded_bpr, unpadded_bpr, staging_size, _pixel_bytes) = compute_readback_layout(w, h)?;
        let staging_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato_slice_readback"),
            size: staging_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plotato_slice_encoder"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("plotato_slice_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.pipeline_standalone);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..4, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let unmap_guard = BufferUnmapGuard::new(&staging_buf);
        self.ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| WgpuError::Device(format!("GPU poll failed: {e:?}")))?;
        rx.recv()
            .map_err(|e| WgpuError::Device(format!("readback recv failed: {e}")))?
            .map_err(|e| WgpuError::Device(format!("buffer map failed: {e:?}")))?;

        let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| WgpuError::Device(format!("mapped range failed: {e:?}")))?;
            for row in 0..(h as usize) {
                let src_row = &mapped
                    [row * (padded_bpr as usize)..row * (padded_bpr as usize) + unpadded_bpr];
                let dst_row = &mut pixels[row * unpadded_bpr..(row + 1) * unpadded_bpr];
                for px in 0..(w as usize) {
                    let o = px * 4;
                    let a = src_row[o + 3];
                    if a == 0 {
                        dst_row[o..o + 4].copy_from_slice(&[0, 0, 0, 0]);
                    } else if a == 255 {
                        dst_row[o..o + 4].copy_from_slice(&src_row[o..o + 4]);
                    } else {
                        let inv = 255.0 / f32::from(a);
                        dst_row[o] = (f32::from(src_row[o]) * inv).round().clamp(0.0, 255.0) as u8;
                        dst_row[o + 1] =
                            (f32::from(src_row[o + 1]) * inv).round().clamp(0.0, 255.0) as u8;
                        dst_row[o + 2] =
                            (f32::from(src_row[o + 2]) * inv).round().clamp(0.0, 255.0) as u8;
                        dst_row[o + 3] = a;
                    }
                }
            }
        }
        drop(unmap_guard);
        Ok(RgbaImage {
            width: w,
            height: h,
            pixels,
        })
    }

    pub(crate) fn draw_into_interactive_pass(
        &mut self,
        spec: &FigureSpec,
        layout: &LayoutResult,
        rpass: &mut wgpu::RenderPass<'_>,
    ) -> Result<(), WgpuError> {
        let fig_w = layout.figure_width_pt as f32;
        let fig_h = layout.figure_height_pt as f32;
        for (ax_idx, ax) in spec.axes.iter().enumerate() {
            let Some(ax_layout) = layout.axes.get(ax_idx) else {
                continue;
            };
            let pb = ax_layout.plot_box;
            for s in &ax.series {
                let SeriesSpec::Layer(l) = s else { continue };
                let LayerSpec::Cube(cube) = l.as_ref() else {
                    continue;
                };
                let (vmin, vmax) = cube_resolved_limits(cube);
                if !supports_shader_norm(&cube.map.norm, vmin, vmax) {
                    continue;
                }
                let (slot, ncols, nrows) = self.ensure_plane_and_prefetch(cube)?;
                self.ensure_lut(spec, &cube.map.colormap)?;
                let uv_rect = match (ax.config.invert_x, ax.config.invert_y) {
                    (false, false) => [0.0, 1.0, 1.0, 0.0],
                    (true, false) => [1.0, 1.0, 0.0, 0.0],
                    (false, true) => [0.0, 0.0, 1.0, 1.0],
                    (true, true) => [1.0, 0.0, 0.0, 1.0],
                };
                let uni = Self::build_uniform(
                    cube,
                    slot,
                    ncols,
                    nrows,
                    [fig_w, fig_h],
                    [pb.x as f32, pb.y as f32, pb.width as f32, pb.height as f32],
                    uv_rect,
                );
                self.ctx
                    .queue
                    .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uni));
                let bg = self.create_bind_group(&cube.map.colormap)?;
                rpass.set_pipeline(&self.pipeline_depth);
                rpass.set_bind_group(0, &bg, &[]);
                rpass.draw(0..4, 0..1);
            }
        }
        Ok(())
    }
}

fn upload_r32f_plane(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    layer: u32,
    width: u32,
    height: u32,
    vals: &[f32],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(vals),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

static SHARED_SLICE_RENDERER: OnceLock<Mutex<GpuSliceRenderer>> = OnceLock::new();

pub(crate) fn draw_slices_shared(
    spec: &FigureSpec,
    layout: &LayoutResult,
    rpass: &mut wgpu::RenderPass<'_>,
) -> Result<(), WgpuError> {
    let has_cube = spec.axes.iter().any(|ax| {
        ax.series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Layer(l) if matches!(l.as_ref(), LayerSpec::Cube(_))))
    });
    if !has_cube {
        return Ok(());
    }
    let ctx = GpuContext::shared()?;
    let mutex = SHARED_SLICE_RENDERER.get_or_init(|| Mutex::new(GpuSliceRenderer::new(ctx)));
    let mut guard = mutex
        .lock()
        .map_err(|_| WgpuError::Device("slice renderer lock poisoned".into()))?;
    guard.draw_into_interactive_pass(spec, layout, rpass)
}
