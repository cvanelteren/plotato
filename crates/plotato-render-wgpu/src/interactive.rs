//! Retained GPU scene for sub-millisecond uniform-only 2D pan/zoom & 3D/Globe orbit.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use glam::Vec3;
use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, RenderOptions, ScaleKind, SeriesSpec, Tick, TickResult,
    compute_ticks_with_spec, scale_forward,
};
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use plotato_style::pt_to_px;
use wgpu::util::DeviceExt as _;

use crate::context::{
    BufferUnmapGuard, CachedImageTexture, GpuContext, Uniforms2D, Uniforms3D, UniformsGlobe,
    UniformsImage, compute_readback_layout,
};
use crate::scene::{
    Batch2DKind, SceneCache, SceneItem, copy_readback_rows, rect_to_scissor,
    rect_to_viewport_and_scissor,
};
use crate::scene3d_gpu::retained::{PreparedAxes3D, Scene3DLruCache};
use crate::tessellate::{
    DataMapper2D, MeshBuilder2D, MeshBuilder3D, resolve_spine_x_span, resolve_spine_y_span,
    resolve_x_spine_y, resolve_y_spine_x, sort_translucent_triangles_3d,
    tessellate_axes_3d_back_chrome, tessellate_axes_3d_front_chrome,
    tessellate_axes_3d_ticks_and_labels, tessellate_cartesian_grid, tessellate_cartesian_ticks,
    tessellate_wcs_graticules,
};
use crate::text::{self, TextLabel};
use crate::{RgbaImage, WgpuError};

/// Resident GPU buffers built once from a [`FigureSpec`] + [`LayoutResult`], allowing
/// interactive 2D pan/zoom and 3D/Globe camera orbit via uniform-only updates without
/// re-tessellating or re-uploading data geometry.
pub struct RetainedGpuScene {
    pub scene: SceneCache,
    pub base_layout: LayoutResult,
    vbuf_2d: Option<wgpu::Buffer>,
    ibuf_2d: Option<wgpu::Buffer>,
    inst_buf: Option<wgpu::Buffer>,
    vbuf_3d: Option<wgpu::Buffer>,
    ibuf_3d: Option<wgpu::Buffer>,
    bg_2d_identity: wgpu::BindGroup,
    image_textures: Vec<Option<Arc<CachedImageTexture>>>,
    scene3d_cache: Mutex<Scene3DLruCache>,
}

impl RetainedGpuScene {
    /// Tessellate `spec` and upload all data geometry once into resident GPU buffers.
    pub fn build(
        spec: &FigureSpec,
        layout: &LayoutResult,
        options: &RenderOptions,
    ) -> Result<Self, WgpuError> {
        let scene = SceneCache::build_with_options(spec, layout, options)?;
        let ctx = GpuContext::shared()?;

        let vbuf_2d = if !scene.vertices_2d.is_empty() && !scene.indices_2d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-retained-2d-vbuf"),
                        contents: bytemuck::cast_slice(&scene.vertices_2d),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let ibuf_2d = if !scene.vertices_2d.is_empty() && !scene.indices_2d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-retained-2d-ibuf"),
                        contents: bytemuck::cast_slice(&scene.indices_2d),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
            )
        } else {
            None
        };
        let inst_buf = if !scene.marker_instances.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-retained-markers-inst"),
                        contents: bytemuck::cast_slice(&scene.marker_instances),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let vbuf_3d = if !scene.vertices_3d.is_empty() && !scene.indices_3d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-retained-3d-vbuf"),
                        contents: bytemuck::cast_slice(&scene.vertices_3d),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let ibuf_3d = if !scene.vertices_3d.is_empty() && !scene.indices_3d.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-retained-3d-ibuf"),
                        contents: bytemuck::cast_slice(&scene.indices_3d),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
            )
        } else {
            None
        };

        let u2d = Uniforms2D::identity(scene.fig_width_pt, scene.fig_height_pt);
        let ubuf_2d = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-retained-2d-ubuf"),
                contents: bytemuck::bytes_of(&u2d),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg_2d_identity = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("plotato-retained-2d-bg"),
            layout: &ctx.bind_group_layout_2d,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf_2d.as_entire_binding(),
            }],
        });

        let mut image_textures = Vec::with_capacity(scene.items.len());
        for item in &scene.items {
            if let SceneItem::BatchImage(bi) = item {
                let tex = ctx.get_or_upload_image(
                    bi.texture_key,
                    bi.width,
                    bi.height,
                    bi.rgba_pixels.as_deref().map(Vec::as_slice),
                );
                image_textures.push(tex);
            } else {
                image_textures.push(None);
            }
        }

        let mut scene3d_cache = Scene3DLruCache::new(ctx.device.limits().max_buffer_size);
        let has_s3d_layers = scene
            .items
            .iter()
            .any(|item| matches!(item, SceneItem::Batch3D(b3) if b3.layer_content.is_some()));
        if has_s3d_layers {
            let bundle = ctx.scene3d_pipelines();
            let build_dpi = if options.dpi.is_finite() && options.dpi > 0.0 {
                options.dpi
            } else {
                spec.dpi.max(72.0)
            };
            let width_px = pt_to_px(scene.fig_width_pt, build_dpi).round().max(1.0) as u32;
            let height_px = pt_to_px(scene.fig_height_pt, build_dpi).round().max(1.0) as u32;
            scene3d_cache.begin_frame();
            for item in &scene.items {
                if let SceneItem::Batch3D(b3) = item
                    && let Some(lc) = b3.layer_content.as_ref()
                    && let Some((_, _, vw, vh, _, _, _, _)) =
                        rect_to_viewport_and_scissor(b3.plot_box, build_dpi, width_px, height_px)
                {
                    let (u, vp) = crate::scene3d_gpu::build_scene3d_uniform(
                        &b3.camera,
                        vw,
                        vh,
                        build_dpi,
                        &lc.lighting,
                    );
                    let _ = scene3d_cache.prepare_axes(
                        &ctx.device,
                        &ctx.queue,
                        bundle,
                        ctx.float32_filterable,
                        b3.axes_id,
                        &lc.content,
                        &u,
                        vp,
                    )?;
                }
            }
        }

        Ok(Self {
            scene,
            base_layout: layout.clone(),
            vbuf_2d,
            ibuf_2d,
            inst_buf,
            vbuf_3d,
            ibuf_3d,
            bg_2d_identity,
            image_textures,
            scene3d_cache: Mutex::new(scene3d_cache),
        })
    }

    /// Return `(scene_uniform_bytes, layer_data_bytes)` uploaded by the Scene3D GPU engine
    /// during the most recent `build` or `render_interactive` call.
    pub fn last_scene3d_upload_bytes(&self) -> (u64, u64) {
        let Ok(cache) = self.scene3d_cache.lock() else {
            return (0, 0);
        };
        let stats = cache.last_frame_stats();
        (stats.scene_uniform_bytes, stats.layer_data_bytes())
    }

    /// Validate all Scene3D WGSL shader modules using `wgpu::naga` without requiring a GPU adapter.
    pub fn validate_scene3d_wgsl() -> Result<(), String> {
        crate::scene3d_gpu::pipelines::validate_all_wgsl()
    }

    /// Verify chunked GPU buffer upload of `total_bytes` split into `chunk_bytes` writes.
    ///
    /// Returns the number of chunks written via `queue.write_buffer`.
    pub fn verify_chunked_upload(
        total_bytes: usize,
        chunk_bytes: usize,
    ) -> Result<usize, WgpuError> {
        crate::scene3d_gpu::upload::probe_chunked_upload(total_bytes, chunk_bytes)
    }

    /// Execute only the Scene3D GPU render passes (excluding CPU readback and text compositing)
    /// and return the elapsed GPU execution time in milliseconds.
    pub fn benchmark_scene3d_gpu_pass_ms(
        &self,
        spec: &FigureSpec,
        dpi: f64,
        msaa: bool,
    ) -> Result<f64, WgpuError> {
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(WgpuError::Device(format!("invalid dpi: {dpi}")));
        }
        let ctx = GpuContext::shared()?;
        let bundle = ctx.scene3d_pipelines();
        let width_px = pt_to_px(self.scene.fig_width_pt, dpi).round().max(1.0) as u32;
        let height_px = pt_to_px(self.scene.fig_height_pt, dpi).round().max(1.0) as u32;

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
        let color_view = rt.msaa_view.as_ref().unwrap_or(&rt.output_view);
        let resolve_target = rt.msaa_view.as_ref().map(|_| &rt.output_view);
        let depth_view = &rt.depth_view;
        let depth_gen = rt.depth_gen;

        let mut s3d_guard = self
            .scene3d_cache
            .lock()
            .map_err(|e| WgpuError::Device(format!("scene3d cache poisoned: {e}")))?;
        s3d_guard.begin_frame();
        let mut prepared_items: Vec<(Rect, PreparedAxes3D)> = Vec::new();
        for item in &self.scene.items {
            if let SceneItem::Batch3D(b3) = item
                && let Some(lc) = b3.layer_content.as_ref()
                && let Some((_, _, vw, vh, _, _, _, _)) =
                    rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
            {
                let cam = live_camera_3d(spec, b3.axes_id, &b3.camera);
                let (u, vp) =
                    crate::scene3d_gpu::build_scene3d_uniform(&cam, vw, vh, dpi, &lc.lighting);
                let prep = s3d_guard.prepare_axes(
                    &ctx.device,
                    &ctx.queue,
                    bundle,
                    ctx.float32_filterable,
                    b3.axes_id,
                    &lc.content,
                    &u,
                    vp,
                )?;
                prepared_items.push((b3.plot_box, prep));
            }
        }

        let clear_a = self.scene.clear_color.a as f64;
        let clear = wgpu::Color {
            r: self.scene.clear_color.r as f64 * clear_a,
            g: self.scene.clear_color.g as f64 * clear_a,
            b: self.scene.clear_color.b as f64 * clear_a,
            a: clear_a,
        };

        let t0 = Instant::now();
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plotato-scene3d-bench-encoder"),
            });
        for (i, (plot_box, prep)) in prepared_items.iter().enumerate() {
            let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                rect_to_viewport_and_scissor(*plot_box, dpi, width_px, height_px)
            else {
                continue;
            };
            let is_first = i == 0;
            let is_last = i + 1 == prepared_items.len();
            if prep.has_volumes() {
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-bench-pass-a"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: color_view,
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
                    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                    s3d_guard.draw_pass_a(&mut rpass, bundle, prep, msaa);
                }
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-bench-pass-b"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: color_view,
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
                    s3d_guard.draw_pass_b_volumes(
                        &ctx.device,
                        &mut rpass,
                        bundle,
                        prep,
                        depth_view,
                        depth_gen,
                        msaa,
                    );
                }
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-bench-pass-c"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: color_view,
                            depth_slice: None,
                            resolve_target: if is_last { resolve_target } else { None },
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: if is_last && resolve_target.is_some() {
                                    wgpu::StoreOp::Discard
                                } else {
                                    wgpu::StoreOp::Store
                                },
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
                    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                    s3d_guard.draw_pass_c_overlay(&mut rpass, bundle, prep, msaa);
                }
            } else {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("plotato-bench-pass-combined"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        depth_slice: None,
                        resolve_target: if is_last { resolve_target } else { None },
                        ops: wgpu::Operations {
                            load: if is_first {
                                wgpu::LoadOp::Clear(clear)
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: if is_last && resolve_target.is_some() {
                                wgpu::StoreOp::Discard
                            } else {
                                wgpu::StoreOp::Store
                            },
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
                rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                rpass.set_scissor_rect(sx, sy, sw, sh);
                s3d_guard.draw_pass_a(&mut rpass, bundle, prep, msaa);
                s3d_guard.draw_pass_c_overlay(&mut rpass, bundle, prep, msaa);
            }
        }
        ctx.queue.submit(std::iter::once(encoder.finish()));
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| WgpuError::Device(format!("device poll failed: {e:?}")))?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn find_axes_layout(layout: &LayoutResult, axes_id: usize) -> Option<&AxesLayout> {
        fn search(al: &AxesLayout, target: usize) -> Option<&AxesLayout> {
            if al.axes_id == target {
                return Some(al);
            }
            for p in &al.panels {
                if let Some(found) = search(&p.axes, target) {
                    return Some(found);
                }
            }
            for ins in &al.insets {
                if let Some(found) = search(&ins.axes, target) {
                    return Some(found);
                }
            }
            None
        }
        for al in &layout.axes {
            if let Some(found) = search(al, axes_id) {
                return Some(found);
            }
        }
        None
    }

    /// Render the live `spec` (updated 2D `xlim`/`ylim` and/or 3D/Globe `Camera3D`) using
    /// resident GPU data buffers and uniform-only transforms.
    pub fn render_interactive(
        &self,
        spec: &FigureSpec,
        dpi: f64,
        msaa: bool,
        bgra: bool,
    ) -> Result<RgbaImage, WgpuError> {
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(WgpuError::Device(format!("invalid dpi: {dpi}")));
        }
        let ctx = GpuContext::shared()?;
        let pipelines = ctx.pipelines(msaa);

        let raw_w = pt_to_px(self.scene.fig_width_pt, dpi).round();
        let raw_h = pt_to_px(self.scene.fig_height_pt, dpi).round();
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

        // Compute per-axes 2D affine pan/zoom transforms and tiny dynamic grid/tick chrome
        // ONLY for 2D axes whose xlim/ylim changed relative to `self.base_layout`.
        let mut axes_bg_2d: HashMap<usize, wgpu::BindGroup> = HashMap::new();
        let mut axes_affine: HashMap<usize, ([f64; 2], [f64; 2])> = HashMap::new();
        let mut dyn_grid_ranges: HashMap<usize, (Rect, Range<u32>)> = HashMap::new();
        let mut dyn_ticks_ranges: HashMap<usize, Range<u32>> = HashMap::new();
        let mut moved_2d_axes: HashSet<usize> = HashSet::new();
        let mut dyn_b2 = MeshBuilder2D::new(self.scene.fig_width_pt, self.scene.fig_height_pt);
        let mut dyn_labels: Vec<TextLabel> = Vec::new();
        let eff_theme = spec.effective_theme();
        let theme = &eff_theme;
        let minor_alpha_ov = spec
            .theme_override
            .as_ref()
            .and_then(|o| o.grid_minor_alpha);
        let default_grid_minor = spec
            .theme_override
            .as_ref()
            .and_then(|o| o.axes_grid_minor)
            .unwrap_or(false);

        for al in &self.base_layout.axes {
            let Some(ax) = spec.axes_ref(al.axes_id) else {
                continue;
            };
            if !matches!(
                ax.projection,
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
            ) {
                continue;
            }
            let new_x = ax.config.xlim.unwrap_or(al.x_bounds);
            let new_y = ax.config.ylim.unwrap_or(al.y_bounds);
            let moved = (new_x.0 - al.x_bounds.0).abs() > 1e-12
                || (new_x.1 - al.x_bounds.1).abs() > 1e-12
                || (new_y.0 - al.y_bounds.0).abs() > 1e-12
                || (new_y.1 - al.y_bounds.1).abs() > 1e-12;
            if !moved {
                continue;
            }
            let Some((scale, offset)) = compute_2d_affine(
                al.plot_box,
                al.x_bounds,
                al.y_bounds,
                new_x,
                new_y,
                &ax.config.xscale,
                &ax.config.yscale,
                ax.config.invert_x,
                ax.config.invert_y,
            ) else {
                continue;
            };

            moved_2d_axes.insert(al.axes_id);
            axes_affine.insert(al.axes_id, (scale, offset));
            let u2d = Uniforms2D::with_affine(
                self.scene.fig_width_pt,
                self.scene.fig_height_pt,
                [scale[0] as f32, scale[1] as f32],
                [offset[0] as f32, offset[1] as f32],
            );
            let ubuf = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("plotato-axes-2d-ubuf"),
                    contents: bytemuck::bytes_of(&u2d),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plotato-axes-2d-bg"),
                layout: &ctx.bind_group_layout_2d,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                }],
            });
            axes_bg_2d.insert(al.axes_id, bg);

            // Rebuild ONLY this axes's lightweight grid + ticks + tick labels (< 0.05 ms).
            let pb = al.plot_box;
            let mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: new_x,
                y_bounds: new_y,
                xscale: &ax.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
            };

            let grid_start = dyn_b2.idx_pos();
            let (x_ticks, y_ticks) = if let AxesProjection::Wcs(wcs) = &ax.projection {
                let has_img = ax.series.iter().any(|s| {
                    matches!(
                        s,
                        SeriesSpec::Image { .. }
                            | SeriesSpec::GeoRaster { .. }
                            | SeriesSpec::QuadMesh { .. }
                            | SeriesSpec::GeoMesh { .. }
                    )
                });
                let wcs_grid = tessellate_wcs_graticules(
                    &mut dyn_b2,
                    wcs,
                    new_x,
                    new_y,
                    ax.config.invert_x,
                    ax.config.invert_y,
                    has_img,
                    theme,
                    &mapper,
                    true,
                )
                .unwrap_or_default();
                (
                    TickResult {
                        major: wcs_grid
                            .bottom_ticks
                            .into_iter()
                            .map(|t| Tick {
                                value: t.pixel_pos,
                                label: t.label,
                                is_major: true,
                            })
                            .collect(),
                        minor: Vec::new(),
                        step: 1.0,
                    },
                    TickResult {
                        major: wcs_grid
                            .left_ticks
                            .into_iter()
                            .map(|t| Tick {
                                value: t.pixel_pos,
                                label: t.label,
                                is_major: true,
                            })
                            .collect(),
                        minor: Vec::new(),
                        step: 1.0,
                    },
                )
            } else {
                let x_ticks = compute_ticks_with_spec(
                    new_x.0,
                    new_x.1,
                    &ax.config.xscale,
                    6,
                    ax.config.x_locator.as_ref(),
                    ax.config.x_formatter.as_ref(),
                );
                let y_ticks = compute_ticks_with_spec(
                    new_y.0,
                    new_y.1,
                    &ax.config.yscale,
                    6,
                    ax.config.y_locator.as_ref(),
                    ax.config.y_formatter.as_ref(),
                );
                let gmx = ax.config.grid_minor_x.unwrap_or(default_grid_minor);
                let gmy = ax.config.grid_minor_y.unwrap_or(default_grid_minor);
                tessellate_cartesian_grid(
                    &mut dyn_b2,
                    pb,
                    ax,
                    &x_ticks,
                    &y_ticks,
                    gmx,
                    gmy,
                    theme,
                    minor_alpha_ov,
                    &mapper,
                );
                (x_ticks, y_ticks)
            };
            let grid_end = dyn_b2.idx_pos();
            dyn_grid_ranges.insert(al.axes_id, (pb, grid_start..grid_end));

            let ticks_start = dyn_b2.idx_pos();
            let (sx0, sx1, _) = resolve_spine_x_span(pb, al.spine_x_bounds, &mapper);
            let (sy0, sy1, _) = resolve_spine_y_span(pb, al.spine_y_bounds, &mapper);
            let x_spine_y = resolve_x_spine_y(pb, al.x_spine_loc.as_deref(), &mapper);
            let y_spine_x = resolve_y_spine_x(pb, al.y_spine_loc.as_deref(), &mapper);
            tessellate_cartesian_ticks(
                &mut dyn_b2,
                &mut dyn_labels,
                pb,
                ax,
                &x_ticks,
                &y_ticks,
                al.show_x_ticklabels,
                al.show_y_ticklabels,
                al.tick_rotation_x,
                al.tick_rotation_y,
                (sx0, sx1),
                (sy0, sy1),
                x_spine_y,
                y_spine_x,
                al.x_tick_loc,
                al.y_tick_loc,
                al.tick_dir_x,
                al.tick_dir_y,
                al.tick_label_size_x,
                al.tick_label_size_y,
                theme,
                &mapper,
            );
            let ticks_end = dyn_b2.idx_pos();
            dyn_ticks_ranges.insert(al.axes_id, ticks_start..ticks_end);
        }

        // Dynamic 3D chrome (back panes, grid, back/front cube edges, ticks/labels) and
        // live translucent triangle re-sorting for any orbited 3D axes.
        type ChromeRanges3D = (Range<u32>, Range<u32>, Range<u32>);
        let mut dyn_b3 = MeshBuilder3D::new();
        let mut dyn_3d_chrome: HashMap<usize, ChromeRanges3D> = HashMap::new();
        let mut dyn_translucent_ibufs: HashMap<usize, (wgpu::Buffer, u32)> = HashMap::new();
        for item in &self.scene.items {
            let SceneItem::Batch3D(b3) = item else {
                continue;
            };
            let live_cam = live_camera_3d(spec, b3.axes_id, &b3.camera);
            if live_cam == b3.camera {
                continue;
            }
            if let (Some(ax), Some(al)) = (
                spec.axes_ref(b3.axes_id),
                Self::find_axes_layout(&self.base_layout, b3.axes_id),
            ) {
                let (bs, bl) =
                    tessellate_axes_3d_back_chrome(&mut dyn_b3, ax, al, &live_cam, theme);
                let fl = tessellate_axes_3d_front_chrome(&mut dyn_b3, &live_cam, theme);
                dyn_3d_chrome.insert(b3.axes_id, (bs, bl, fl));

                moved_2d_axes.insert(b3.axes_id);
                let ticks_start = dyn_b2.idx_pos();
                tessellate_axes_3d_ticks_and_labels(
                    &mut dyn_b2,
                    &mut dyn_labels,
                    ax,
                    al,
                    &live_cam,
                    theme,
                );
                let ticks_end = dyn_b2.idx_pos();
                dyn_ticks_ranges.insert(b3.axes_id, ticks_start..ticks_end);
            }
            if !b3.translucent_base_indices.is_empty() {
                let sorted = sort_translucent_triangles_3d(
                    &self.scene.vertices_3d,
                    &b3.translucent_base_indices,
                    &live_cam,
                    b3.plot_box,
                );
                let count = sorted.len() as u32;
                let buf = ctx
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-dyn-3d-trans-ibuf"),
                        contents: bytemuck::cast_slice(&sorted),
                        usage: wgpu::BufferUsages::INDEX,
                    });
                dyn_translucent_ibufs.insert(b3.axes_id, (buf, count));
            }
        }
        let dyn_vbuf_3d = if !dyn_b3.verts.is_empty() && !dyn_b3.indices.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-dyn-3d-chrome-vbuf"),
                        contents: bytemuck::cast_slice(&dyn_b3.verts),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let dyn_ibuf_3d = if !dyn_b3.verts.is_empty() && !dyn_b3.indices.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-dyn-3d-chrome-ibuf"),
                        contents: bytemuck::cast_slice(&dyn_b3.indices),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
            )
        } else {
            None
        };

        let dyn_vbuf = if !dyn_b2.verts.is_empty() && !dyn_b2.indices.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-dyn-chrome-vbuf"),
                        contents: bytemuck::cast_slice(&dyn_b2.verts),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let dyn_ibuf = if !dyn_b2.verts.is_empty() && !dyn_b2.indices.is_empty() {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-dyn-chrome-ibuf"),
                        contents: bytemuck::cast_slice(&dyn_b2.indices),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
            )
        } else {
            None
        };

        // Build lightweight per-item uniforms (transformed Image quads, live 3D/Globe cameras).
        let light_dir = Vec3::new(0.38, -0.52, 0.76).normalize().to_array();
        let mut bg_image_list: Vec<Option<wgpu::BindGroup>> =
            Vec::with_capacity(self.scene.items.len());
        let mut bg_3d_list: Vec<Option<wgpu::BindGroup>> =
            Vec::with_capacity(self.scene.items.len());
        let mut bg_globe_list: Vec<Option<wgpu::BindGroup>> =
            Vec::with_capacity(self.scene.items.len());
        let mut prepared_s3d_list: Vec<Option<PreparedAxes3D>> = vec![None; self.scene.items.len()];
        let has_s3d_layers = self
            .scene
            .items
            .iter()
            .any(|item| matches!(item, SceneItem::Batch3D(b3) if b3.layer_content.is_some()));
        let s3d_bundle = has_s3d_layers.then(|| ctx.scene3d_pipelines());
        let mut s3d_guard = self
            .scene3d_cache
            .lock()
            .map_err(|e| WgpuError::Device(format!("scene3d cache poisoned: {e}")))?;
        s3d_guard.begin_frame();

        for (idx, item) in self.scene.items.iter().enumerate() {
            match item {
                SceneItem::BatchImage(bi) => {
                    if let Some(tex) = self.image_textures[idx].as_ref() {
                        let (rx, ry, rw, rh) = if let Some(aid) = bi.data_axes_id
                            && let Some(&(sc, off)) = axes_affine.get(&aid)
                        {
                            let x0 = bi.rect_pt.x * sc[0] + off[0];
                            let y0 = bi.rect_pt.y * sc[1] + off[1];
                            let x1 = bi.rect_pt.right() * sc[0] + off[0];
                            let y1 = bi.rect_pt.bottom() * sc[1] + off[1];
                            (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs())
                        } else {
                            (
                                bi.rect_pt.x,
                                bi.rect_pt.y,
                                bi.rect_pt.width,
                                bi.rect_pt.height,
                            )
                        };
                        let ui = UniformsImage {
                            fig_size: [
                                self.scene.fig_width_pt as f32,
                                self.scene.fig_height_pt as f32,
                            ],
                            _pad0: [0.0, 0.0],
                            rect_pt: [rx as f32, ry as f32, rw as f32, rh as f32],
                            uv_rect: bi.uv_rect,
                        };
                        let ubuf_img =
                            ctx.device
                                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                    label: Some("plotato-retained-img-ubuf"),
                                    contents: bytemuck::bytes_of(&ui),
                                    usage: wgpu::BufferUsages::UNIFORM,
                                });
                        let sampler = if bi.nearest {
                            &ctx.sampler_nearest
                        } else {
                            &ctx.sampler_linear
                        };
                        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("plotato-retained-img-bg"),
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
                        bg_image_list.push(Some(bg));
                    } else {
                        bg_image_list.push(None);
                    }
                    bg_3d_list.push(None);
                    bg_globe_list.push(None);
                }
                SceneItem::Batch3D(b3) => {
                    let cam = live_camera_3d(spec, b3.axes_id, &b3.camera);
                    let aspect = if b3.plot_box.width.is_finite()
                        && b3.plot_box.height.is_finite()
                        && b3.plot_box.width > 0.0
                    {
                        (b3.plot_box.width / b3.plot_box.height.max(1.0)) as f32
                    } else {
                        1.0
                    };
                    let u3d = Uniforms3D {
                        view_proj: cam.view_proj(aspect).to_cols_array_2d(),
                        light_dir,
                        _pad: 0.0,
                    };
                    let ubuf_3d =
                        ctx.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("plotato-retained-3d-ubuf"),
                                contents: bytemuck::bytes_of(&u3d),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("plotato-retained-3d-bg"),
                        layout: &ctx.bind_group_layout_3d,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf_3d.as_entire_binding(),
                        }],
                    });
                    bg_image_list.push(None);
                    bg_3d_list.push(Some(bg));
                    bg_globe_list.push(None);
                    if let (Some(lc), Some(bundle)) = (b3.layer_content.as_ref(), s3d_bundle)
                        && let Some((_, _, vw, vh, _, _, _, _)) =
                            rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                    {
                        let (u, vp) = crate::scene3d_gpu::build_scene3d_uniform(
                            &cam,
                            vw,
                            vh,
                            dpi,
                            &lc.lighting,
                        );
                        let prep = s3d_guard.prepare_axes(
                            &ctx.device,
                            &ctx.queue,
                            bundle,
                            ctx.float32_filterable,
                            b3.axes_id,
                            &lc.content,
                            &u,
                            vp,
                        )?;
                        prepared_s3d_list[idx] = Some(prep);
                    }
                }
                SceneItem::BatchGlobe(bg_item) => {
                    let cam = live_camera_3d(spec, bg_item.axes_id, &bg_item.camera);
                    let aspect = if bg_item.plot_box.width.is_finite()
                        && bg_item.plot_box.height.is_finite()
                        && bg_item.plot_box.width > 0.0
                    {
                        (bg_item.plot_box.width / bg_item.plot_box.height.max(1.0)) as f32
                    } else {
                        1.0
                    };
                    let vp = cam.view_proj(aspect).to_cols_array_2d();
                    let ug = UniformsGlobe {
                        view_proj: vp,
                        light_dir: [light_dir[0], light_dir[1], light_dir[2], 0.0],
                        ocean_color: bg_item.ocean_color,
                        land_color: bg_item.land_color,
                    };
                    let ubuf_globe =
                        ctx.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("plotato-retained-globe-ubuf"),
                                contents: bytemuck::bytes_of(&ug),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg_globe = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("plotato-retained-globe-bg"),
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
                                label: Some("plotato-retained-globe-3d-ubuf"),
                                contents: bytemuck::bytes_of(&u3d),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg3 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("plotato-retained-globe-3d-bg"),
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
                label: Some("plotato-retained-encoder"),
            });

        let mut pass_ranges: Vec<Range<usize>> = Vec::new();
        let mut pass_start = 0usize;
        let mut seen_3d_in_pass = false;
        for (idx, item) in self.scene.items.iter().enumerate() {
            if matches!(item, SceneItem::Batch3D(_) | SceneItem::BatchGlobe(_)) {
                if seen_3d_in_pass {
                    pass_ranges.push(pass_start..idx);
                    pass_start = idx;
                }
                seen_3d_in_pass = true;
            }
        }
        pass_ranges.push(pass_start..self.scene.items.len());

        let clear_a = self.scene.clear_color.a as f64;
        let clear = wgpu::Color {
            r: self.scene.clear_color.r as f64 * clear_a,
            g: self.scene.clear_color.g as f64 * clear_a,
            b: self.scene.clear_color.b as f64 * clear_a,
            a: clear_a,
        };
        let last_pass = pass_ranges.len() - 1;
        let mut emitted_dyn_grid: HashSet<usize> = HashSet::new();
        let mut emitted_dyn_ticks: HashSet<usize> = HashSet::new();

        for (pass_idx, range) in pass_ranges.into_iter().enumerate() {
            let is_first = pass_idx == 0;
            let is_last = pass_idx == last_pass;
            let vol_item_idx = range.clone().find(|&idx| {
                prepared_s3d_list[idx]
                    .as_ref()
                    .is_some_and(|p| p.has_volumes())
            });

            let mut draw_non_b3 = |rpass: &mut wgpu::RenderPass<'_>, item_idx: usize| match &self
                .scene
                .items[item_idx]
            {
                SceneItem::Batch2D(b2) => {
                    match b2.kind {
                        Batch2DKind::Grid(aid) if moved_2d_axes.contains(&aid) => {
                            if emitted_dyn_grid.insert(aid)
                                && let Some((pb, dr)) = dyn_grid_ranges.get(&aid)
                                && dr.start < dr.end
                                && let (Some(dvb), Some(dib)) = (&dyn_vbuf, &dyn_ibuf)
                                && let Some((sx, sy, sw, sh)) =
                                    rect_to_scissor(*pb, dpi, width_px, height_px)
                            {
                                rpass.set_viewport(
                                    0.0,
                                    0.0,
                                    width_px as f32,
                                    height_px as f32,
                                    0.0,
                                    1.0,
                                );
                                rpass.set_scissor_rect(sx, sy, sw, sh);
                                rpass.set_pipeline(&pipelines.pipeline_2d);
                                rpass.set_bind_group(0, &self.bg_2d_identity, &[]);
                                rpass.set_vertex_buffer(0, dvb.slice(..));
                                rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                                rpass.draw_indexed(dr.clone(), 0, 0..1);
                            }
                            return;
                        }
                        Batch2DKind::Ticks(aid) if moved_2d_axes.contains(&aid) => {
                            if emitted_dyn_ticks.insert(aid)
                                && let Some(dr) = dyn_ticks_ranges.get(&aid)
                                && dr.start < dr.end
                                && let (Some(dvb), Some(dib)) = (&dyn_vbuf, &dyn_ibuf)
                            {
                                rpass.set_viewport(
                                    0.0,
                                    0.0,
                                    width_px as f32,
                                    height_px as f32,
                                    0.0,
                                    1.0,
                                );
                                rpass.set_scissor_rect(0, 0, width_px, height_px);
                                rpass.set_pipeline(&pipelines.pipeline_2d);
                                rpass.set_bind_group(0, &self.bg_2d_identity, &[]);
                                rpass.set_vertex_buffer(0, dvb.slice(..));
                                rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                                rpass.draw_indexed(dr.clone(), 0, 0..1);
                            }
                            return;
                        }
                        _ => {}
                    }
                    if b2.index_range.start >= b2.index_range.end {
                        return;
                    }
                    let (Some(vb), Some(ib)) = (&self.vbuf_2d, &self.ibuf_2d) else {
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
                    let bg = match b2.kind {
                        Batch2DKind::Data(aid) => {
                            axes_bg_2d.get(&aid).unwrap_or(&self.bg_2d_identity)
                        }
                        _ => &self.bg_2d_identity,
                    };
                    rpass.set_pipeline(&pipelines.pipeline_2d);
                    rpass.set_bind_group(0, bg, &[]);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(b2.index_range.clone(), 0, 0..1);
                }
                SceneItem::BatchMarkers(bm) => {
                    if bm.instance_range.start >= bm.instance_range.end {
                        return;
                    }
                    let Some(ibuf) = &self.inst_buf else {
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
                    let bg = bm
                        .data_axes_id
                        .and_then(|aid| axes_bg_2d.get(&aid))
                        .unwrap_or(&self.bg_2d_identity);
                    rpass.set_pipeline(&pipelines.pipeline_markers);
                    rpass.set_bind_group(0, bg, &[]);
                    rpass.set_vertex_buffer(0, ctx.quad_vbuf.slice(..));
                    rpass.set_vertex_buffer(1, ibuf.slice(..));
                    rpass.draw(0..6, bm.instance_range.clone());
                }
                SceneItem::BatchImage(bi) => {
                    let Some(bg_img) = bg_image_list[item_idx].as_ref() else {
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
                    let (Some(vb), Some(ib)) = (&self.vbuf_3d, &self.ibuf_3d) else {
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

            let draw_b3_opaque =
                |rpass: &mut wgpu::RenderPass<'_>, item_idx: usize, cache_ref: &Scene3DLruCache| {
                    let SceneItem::Batch3D(b3) = &self.scene.items[item_idx] else {
                        return;
                    };
                    let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                        rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                    else {
                        return;
                    };
                    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                    if let Some(bg3) = bg_3d_list[item_idx].as_ref() {
                        rpass.set_bind_group(0, bg3, &[]);
                        if let (Some((bs, bl, _)), Some(dvb), Some(dib)) =
                            (dyn_3d_chrome.get(&b3.axes_id), &dyn_vbuf_3d, &dyn_ibuf_3d)
                        {
                            rpass.set_vertex_buffer(0, dvb.slice(..));
                            rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                            if bs.start < bs.end {
                                rpass.set_pipeline(&pipelines.pipeline_3d_back_solid);
                                rpass.draw_indexed(bs.clone(), 0, 0..1);
                            }
                            if bl.start < bl.end {
                                rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
                                rpass.draw_indexed(bl.clone(), 0, 0..1);
                            }
                        } else if let (Some(vb), Some(ib)) = (&self.vbuf_3d, &self.ibuf_3d) {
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
                        }
                        if let (Some(vb), Some(ib)) = (&self.vbuf_3d, &self.ibuf_3d) {
                            rpass.set_vertex_buffer(0, vb.slice(..));
                            rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                            if b3.solid_range.start < b3.solid_range.end {
                                rpass.set_pipeline(&pipelines.pipeline_3d_solid);
                                rpass.draw_indexed(b3.solid_range.clone(), 0, 0..1);
                            }
                            if b3.line_range.start < b3.line_range.end {
                                rpass.set_pipeline(&pipelines.pipeline_3d_line);
                                rpass.draw_indexed(b3.line_range.clone(), 0, 0..1);
                            }
                        }
                    }
                    if let (Some(prep), Some(bundle)) =
                        (prepared_s3d_list[item_idx].as_ref(), s3d_bundle)
                    {
                        cache_ref.draw_pass_a(rpass, bundle, prep, msaa);
                    }
                };

            let draw_b3_overlay =
                |rpass: &mut wgpu::RenderPass<'_>, item_idx: usize, cache_ref: &Scene3DLruCache| {
                    let SceneItem::Batch3D(b3) = &self.scene.items[item_idx] else {
                        return;
                    };
                    let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                        rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                    else {
                        return;
                    };
                    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                    if let Some(bg3) = bg_3d_list[item_idx].as_ref() {
                        if let Some((tib, count)) = dyn_translucent_ibufs.get(&b3.axes_id)
                            && *count > 0
                            && let Some(vb) = &self.vbuf_3d
                        {
                            rpass.set_bind_group(0, bg3, &[]);
                            rpass.set_vertex_buffer(0, vb.slice(..));
                            rpass.set_index_buffer(tib.slice(..), wgpu::IndexFormat::Uint32);
                            rpass.set_pipeline(&pipelines.pipeline_3d_translucent);
                            rpass.draw_indexed(0..*count, 0, 0..1);
                        } else if b3.translucent_solid_range.start < b3.translucent_solid_range.end
                            && let (Some(vb), Some(ib)) = (&self.vbuf_3d, &self.ibuf_3d)
                        {
                            rpass.set_bind_group(0, bg3, &[]);
                            rpass.set_vertex_buffer(0, vb.slice(..));
                            rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                            rpass.set_pipeline(&pipelines.pipeline_3d_translucent);
                            rpass.draw_indexed(b3.translucent_solid_range.clone(), 0, 0..1);
                        }
                    }
                    if let (Some(prep), Some(bundle)) =
                        (prepared_s3d_list[item_idx].as_ref(), s3d_bundle)
                    {
                        cache_ref.draw_pass_c_overlay(rpass, bundle, prep, msaa);
                    }
                    if let Some(bg3) = bg_3d_list[item_idx].as_ref() {
                        rpass.set_bind_group(0, bg3, &[]);
                        if let (Some((_, _, fl)), Some(dvb), Some(dib)) =
                            (dyn_3d_chrome.get(&b3.axes_id), &dyn_vbuf_3d, &dyn_ibuf_3d)
                        {
                            if fl.start < fl.end {
                                rpass.set_vertex_buffer(0, dvb.slice(..));
                                rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                                rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
                                rpass.draw_indexed(fl.clone(), 0, 0..1);
                            }
                        } else if b3.front_line_range.start < b3.front_line_range.end
                            && let (Some(vb), Some(ib)) = (&self.vbuf_3d, &self.ibuf_3d)
                        {
                            rpass.set_vertex_buffer(0, vb.slice(..));
                            rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                            rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
                            rpass.draw_indexed(b3.front_line_range.clone(), 0, 0..1);
                        }
                    }
                };

            if let Some(v_idx) = vol_item_idx {
                let mid_color_view = msaa_view.unwrap_or(output_view);
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-retained-pass-a"),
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
                        draw_non_b3(&mut rpass, item_idx);
                    }
                    draw_b3_opaque(&mut rpass, v_idx, &s3d_guard);
                }

                if let (SceneItem::Batch3D(b3), Some(prep), Some(bundle)) = (
                    &self.scene.items[v_idx],
                    prepared_s3d_list[v_idx].as_ref(),
                    s3d_bundle,
                ) && let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                    rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("plotato-retained-pass-b-volume"),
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
                    s3d_guard.draw_pass_b_volumes(
                        &ctx.device,
                        &mut rpass,
                        bundle,
                        prep,
                        depth_view,
                        depth_gen,
                        msaa,
                    );
                }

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
                    label: Some("plotato-retained-pass-c-overlay"),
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
                draw_b3_overlay(&mut rpass, v_idx, &s3d_guard);
                for item_idx in (v_idx + 1)..range.end {
                    draw_non_b3(&mut rpass, item_idx);
                }
                if is_last && let (Some(dvb), Some(dib)) = (&dyn_vbuf, &dyn_ibuf) {
                    for (&aid, dr) in &dyn_ticks_ranges {
                        if !emitted_dyn_ticks.contains(&aid) && dr.start < dr.end {
                            rpass.set_viewport(
                                0.0,
                                0.0,
                                width_px as f32,
                                height_px as f32,
                                0.0,
                                1.0,
                            );
                            rpass.set_scissor_rect(0, 0, width_px, height_px);
                            rpass.set_pipeline(&pipelines.pipeline_2d);
                            rpass.set_bind_group(0, &self.bg_2d_identity, &[]);
                            rpass.set_vertex_buffer(0, dvb.slice(..));
                            rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                            rpass.draw_indexed(dr.clone(), 0, 0..1);
                        }
                    }
                }
                if is_last {
                    crate::scene3d_gpu::draw(spec, &self.base_layout, &mut rpass)?;
                    crate::compute::draw_slices(spec, &self.base_layout, &mut rpass)?;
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
                    label: Some("plotato-retained-pass"),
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
                    if matches!(self.scene.items[item_idx], SceneItem::Batch3D(_)) {
                        draw_b3_opaque(&mut rpass, item_idx, &s3d_guard);
                        draw_b3_overlay(&mut rpass, item_idx, &s3d_guard);
                    } else {
                        draw_non_b3(&mut rpass, item_idx);
                    }
                }

                // Emit any dynamic ticks for moved axes that didn't have a static Ticks batch (e.g. initially empty)
                if is_last && let (Some(dvb), Some(dib)) = (&dyn_vbuf, &dyn_ibuf) {
                    for (&aid, dr) in &dyn_ticks_ranges {
                        if !emitted_dyn_ticks.contains(&aid) && dr.start < dr.end {
                            rpass.set_viewport(
                                0.0,
                                0.0,
                                width_px as f32,
                                height_px as f32,
                                0.0,
                                1.0,
                            );
                            rpass.set_scissor_rect(0, 0, width_px, height_px);
                            rpass.set_pipeline(&pipelines.pipeline_2d);
                            rpass.set_bind_group(0, &self.bg_2d_identity, &[]);
                            rpass.set_vertex_buffer(0, dvb.slice(..));
                            rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                            rpass.draw_indexed(dr.clone(), 0, 0..1);
                        }
                    }
                }
                if is_last {
                    crate::scene3d_gpu::draw(spec, &self.base_layout, &mut rpass)?;
                    crate::compute::draw_slices(spec, &self.base_layout, &mut rpass)?;
                }
            }
        }
        drop(s3d_guard);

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

        // Premultiplied framebuffer readback over a transparent clear target must be
        // unpremultiplied back to straight RGBA/BGRA before text compositing, matching `scene.rs`.
        if self.scene.clear_color.a < 0.999 {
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

        // Composite static labels (skipping replaced tick label ranges) + fresh dynamic tick labels.
        let _text_mode_guard = text::ActiveWgpuTextModeGuard::set(self.scene.text_mode);
        if moved_2d_axes.is_empty() {
            if bgra {
                text::composite_labels_bgra_with_family(
                    &mut pixels,
                    width_px,
                    height_px,
                    &self.scene.labels,
                    dpi,
                    &self.scene.font_family,
                )?;
            } else {
                text::composite_labels_with_family(
                    &mut pixels,
                    width_px,
                    height_px,
                    &self.scene.labels,
                    dpi,
                    &self.scene.font_family,
                )?;
            }
        } else {
            let merged_skips = merge_skip_ranges(
                self.scene
                    .tick_label_ranges
                    .iter()
                    .filter(|(aid, _)| moved_2d_axes.contains(aid))
                    .map(|(_, r)| r.clone()),
            );
            let chained =
                filter_unskipped_labels(&self.scene.labels, &merged_skips).chain(dyn_labels.iter());
            if bgra {
                text::composite_labels_bgra_iter_with_family(
                    &mut pixels,
                    width_px,
                    height_px,
                    chained,
                    dpi,
                    &self.scene.font_family,
                )?;
            } else {
                text::composite_labels_iter_with_family(
                    &mut pixels,
                    width_px,
                    height_px,
                    chained,
                    dpi,
                    &self.scene.font_family,
                )?;
            }
        }

        Ok(RgbaImage {
            width: width_px,
            height: height_px,
            pixels,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_2d_affine(
    pb: Rect,
    old_x: (f64, f64),
    old_y: (f64, f64),
    new_x: (f64, f64),
    new_y: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
    invert_x: bool,
    invert_y: bool,
) -> Option<([f64; 2], [f64; 2])> {
    if pb.width <= 0.0 || pb.height <= 0.0 {
        return None;
    }
    let ox0 = scale_forward(old_x.0, xscale);
    let ox1 = scale_forward(old_x.1, xscale);
    let nx0 = scale_forward(new_x.0, xscale);
    let nx1 = scale_forward(new_x.1, xscale);
    let oy0 = scale_forward(old_y.0, yscale);
    let oy1 = scale_forward(old_y.1, yscale);
    let ny0 = scale_forward(new_y.0, yscale);
    let ny1 = scale_forward(new_y.1, yscale);

    let (u_old_0, u_old_1) = if invert_x { (ox1, ox0) } else { (ox0, ox1) };
    let (u_new_0, u_new_1) = if invert_x { (nx1, nx0) } else { (nx0, nx1) };
    let du_new = u_new_1 - u_new_0;
    if !du_new.is_finite() || du_new.abs() < 1e-18 {
        return None;
    }
    let sx = (u_old_1 - u_old_0) / du_new;
    let tx = pb.x + ((u_old_0 - u_new_0) / du_new) * pb.width - sx * pb.x;

    // Screen Y runs top (pb.y = max data y) to bottom (pb.bottom = min data y) when !invert_y.
    let (v_old_0, v_old_1) = if invert_y { (oy0, oy1) } else { (oy1, oy0) };
    let (v_new_0, v_new_1) = if invert_y { (ny0, ny1) } else { (ny1, ny0) };
    let dv_new = v_new_1 - v_new_0;
    if !dv_new.is_finite() || dv_new.abs() < 1e-18 {
        return None;
    }
    let sy = (v_old_1 - v_old_0) / dv_new;
    let ty = pb.y + ((v_old_0 - v_new_0) / dv_new) * pb.height - sy * pb.y;

    if sx.is_finite() && sy.is_finite() && tx.is_finite() && ty.is_finite() {
        Some(([sx, sy], [tx, ty]))
    } else {
        None
    }
}

fn live_camera_3d(spec: &FigureSpec, axes_id: usize, fallback: &Camera3D) -> Camera3D {
    if let Some(ax) = spec.axes_ref(axes_id) {
        match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                return cam.clone();
            }
            _ => {}
        }
    }
    fallback.clone()
}

/// Sort and coalesce half-open index ranges in `O(R log R)` so label filtering runs in `O(L)`.
fn merge_skip_ranges(ranges: impl Iterator<Item = Range<usize>>) -> Vec<Range<usize>> {
    let mut valid: Vec<Range<usize>> = ranges.filter(|r| r.start < r.end).collect();
    if valid.len() <= 1 {
        return valid;
    }
    valid.sort_unstable_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(valid.len());
    for r in valid {
        if let Some(last) = merged.last_mut()
            && r.start <= last.end
        {
            if r.end > last.end {
                last.end = r.end;
            }
            continue;
        }
        merged.push(r);
    }
    merged
}

/// Zero-clone `O(L)` cursor iterator yielding static labels whose indices fall outside
/// pre-merged sorted `merged_skips` ranges.
fn filter_unskipped_labels<'a>(
    labels: &'a [TextLabel],
    merged_skips: &'a [Range<usize>],
) -> impl Iterator<Item = &'a TextLabel> {
    let mut skip_pos = 0usize;
    labels.iter().enumerate().filter_map(move |(idx, lbl)| {
        while skip_pos < merged_skips.len() && merged_skips[skip_pos].end <= idx {
            skip_pos += 1;
        }
        if skip_pos < merged_skips.len() && idx >= merged_skips[skip_pos].start {
            None
        } else {
            Some(lbl)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_layout::solve_layout;
    use plotato_style::{Color, FontWeight, TextAlign};

    #[test]
    fn merge_skip_ranges_handles_empty_unsorted_overlapping_and_adjacent() {
        assert!(merge_skip_ranges(std::iter::empty()).is_empty());
        assert!(merge_skip_ranges([3..3, Range { start: 5, end: 2 }].into_iter()).is_empty());
        assert_eq!(merge_skip_ranges(std::iter::once(4..7)), vec![4..7]);

        let merged = merge_skip_ranges(
            [
                10..15,
                2..5,
                4..8,
                8..10,
                20..25,
                21..22,
                0..0,
                Range { start: 12, end: 11 },
            ]
            .into_iter(),
        );
        assert_eq!(merged, vec![2..15, 20..25]);
    }

    #[test]
    fn filter_unskipped_labels_matches_legacy_linear_scan_and_pixel_parity() {
        let make_label = |idx: usize, x: f64, y: f64| TextLabel {
            text: format!("L{idx}"),
            x_pt: x,
            y_pt: y,
            font_size_pt: 10.0,
            weight: FontWeight::Normal,
            italic: false,
            color: Color::from_hex("#1E293B").unwrap(),
            align: TextAlign::Left,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
        };

        let static_labels: Vec<TextLabel> = (0..18)
            .map(|i| make_label(i, 6.0 + (i % 6) as f64 * 22.0, 14.0 + (i / 6) as f64 * 20.0))
            .collect();
        let dyn_labels = [make_label(100, 12.0, 82.0), make_label(101, 64.0, 82.0)];
        let raw_ranges = [12..15, 2..5, 4..7, 7..9, 14..16, 1..1];
        let merged = merge_skip_ranges(raw_ranges.iter().cloned());

        // Legacy O(L * R) clone path
        let mut legacy: Vec<TextLabel> = Vec::new();
        for (idx, lbl) in static_labels.iter().enumerate() {
            if !raw_ranges.iter().any(|r| r.contains(&idx)) {
                legacy.push(lbl.clone());
            }
        }
        legacy.extend(dyn_labels.iter().cloned());

        // New O(R log R + L) zero-clone cursor path
        let cursor_texts: Vec<&str> = filter_unskipped_labels(&static_labels, &merged)
            .chain(dyn_labels.iter())
            .map(|l| l.text.as_str())
            .collect();
        let legacy_texts: Vec<&str> = legacy.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(cursor_texts, legacy_texts);

        // Pixel-exact RGBA and BGRA compositing parity
        let (w, h, dpi) = (160u32, 100u32, 96.0);
        for bgra in [false, true] {
            let mut px_legacy = vec![255u8; (w * h * 4) as usize];
            let mut px_cursor = vec![255u8; (w * h * 4) as usize];
            let iter = filter_unskipped_labels(&static_labels, &merged).chain(dyn_labels.iter());
            if bgra {
                text::composite_labels_bgra_with_family(&mut px_legacy, w, h, &legacy, dpi, "")
                    .unwrap();
                text::composite_labels_bgra_iter_with_family(&mut px_cursor, w, h, iter, dpi, "")
                    .unwrap();
            } else {
                text::composite_labels_with_family(&mut px_legacy, w, h, &legacy, dpi, "").unwrap();
                text::composite_labels_iter_with_family(&mut px_cursor, w, h, iter, dpi, "")
                    .unwrap();
            }
            assert_eq!(
                px_cursor, px_legacy,
                "zero-clone cursor compositing must match legacy slice path pixel-for-pixel (bgra={bgra})"
            );
        }
    }

    #[test]
    fn globe3d_interactive_distance_does_not_snap_in_2_5_to_2_7_range() {
        if GpuContext::shared().is_err() {
            return;
        }
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 20.0,
                azim_deg: 0.0,
                distance: 2.50,
                fov_deg: 35.0,
                orthographic: false,
            },
            show_coastlines: true,
            show_graticules: false,
            ocean_color: Color::from_hex("#2563EB").unwrap(),
            land_color: Color::from_hex("#16A34A").unwrap(),
            show_borders: false,
            show_rivers: false,
        };
        let layout = solve_layout(&fig).expect("layout");
        let opts = RenderOptions::fast(72.0);
        let retained = RetainedGpuScene::build(&fig, &layout, &opts).expect("retained scene");

        let img_250 = retained
            .render_interactive(&fig, 72.0, false, false)
            .expect("render at 2.50");

        if let AxesProjection::Globe3D { camera, .. } = &mut fig.axes[0].projection {
            camera.distance = 2.68;
        }
        let img_268 = retained
            .render_interactive(&fig, 72.0, false, false)
            .expect("render at 2.68");

        assert_eq!(img_250.pixels.len(), img_268.pixels.len());
        assert_ne!(
            img_250.pixels, img_268.pixels,
            "Globe3D interactive zoom should not snap distances in 2.5..=2.7 to 2.50"
        );
    }
}
