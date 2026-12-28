//! Render pass encoding for [`SceneCache`], including multi-3D depth isolation and volume passes.

use std::ops::Range;

use crate::context::{CachedRenderTargets, GpuContext, PipelineSet};
use crate::scene3d_gpu::retained::Scene3DLruCache;

use super::prepare::PreparedSceneResources;
use super::types::{SceneCache, SceneItem};
use super::{rect_to_scissor, rect_to_viewport_and_scissor};

pub(super) struct PassEncodeParams<'a> {
    pub scene: &'a SceneCache,
    pub ctx: &'a GpuContext,
    pub pipelines: &'a PipelineSet,
    pub rt: &'a CachedRenderTargets,
    pub dpi: f64,
    pub msaa: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum BoundPipeline2D {
    #[default]
    None,
    Mesh2D,
    Markers,
}

#[derive(Default)]
struct Pass2DState {
    pipeline: BoundPipeline2D,
    full_viewport: bool,
    scissor: Option<(u32, u32, u32, u32)>,
    bg_2d_bound: bool,
    vb_ib_2d_bound: bool,
    marker_buffers_bound: bool,
}

impl Pass2DState {
    #[inline]
    fn reset(&mut self) {
        *self = Self::default();
    }
}

pub(super) fn encode_scene_passes(
    encoder: &mut wgpu::CommandEncoder,
    params: &PassEncodeParams<'_>,
    res: &mut PreparedSceneResources<'_>,
) {
    let scene = params.scene;

    // Premultiply clear RGB by alpha so ALPHA_BLENDING and the final straight-RGBA
    // unpremultiplication recover exact straight channels for partial-alpha backgrounds.
    let clear_a = scene.clear_color.a as f64;
    let clear = wgpu::Color {
        r: scene.clear_color.r as f64 * clear_a,
        g: scene.clear_color.g as f64 * clear_a,
        b: scene.clear_color.b as f64 * clear_a,
        a: clear_a,
    };

    // Fast path: 0 or 1 3D/Globe items require only a single render pass with zero allocation.
    let count_3d = scene
        .items
        .iter()
        .filter(|item| matches!(item, SceneItem::Batch3D(_) | SceneItem::BatchGlobe(_)))
        .count();
    if count_3d <= 1 {
        encode_pass_range(
            encoder,
            params,
            res,
            0..scene.items.len(),
            clear,
            true,
            true,
        );
        return;
    }

    // Split into sub-passes whenever a 2nd+ 3D subplot begins so every 3D subplot
    // gets a pristine cleared hardware depth buffer (1.0) without cross-subplot leakage.
    let mut pass_ranges: Vec<Range<usize>> = Vec::with_capacity(count_3d);
    let mut pass_start = 0usize;
    let mut seen_3d_in_pass = false;
    for (idx, item) in scene.items.iter().enumerate() {
        if matches!(item, SceneItem::Batch3D(_) | SceneItem::BatchGlobe(_)) {
            if seen_3d_in_pass {
                pass_ranges.push(pass_start..idx);
                pass_start = idx;
            }
            seen_3d_in_pass = true;
        }
    }
    pass_ranges.push(pass_start..scene.items.len());

    let last_pass = pass_ranges.len() - 1;
    for (pass_idx, range) in pass_ranges.into_iter().enumerate() {
        encode_pass_range(
            encoder,
            params,
            res,
            range,
            clear,
            pass_idx == 0,
            pass_idx == last_pass,
        );
    }
}

fn encode_pass_range(
    encoder: &mut wgpu::CommandEncoder,
    params: &PassEncodeParams<'_>,
    res: &mut PreparedSceneResources<'_>,
    range: Range<usize>,
    clear: wgpu::Color,
    is_first: bool,
    is_last: bool,
) {
    let scene = params.scene;
    let width_px = params.rt.width_px;
    let height_px = params.rt.height_px;
    let msaa_view = params.rt.msaa_view.as_ref();
    let output_view = &params.rt.output_view;
    let depth_view = &params.rt.depth_view;
    let depth_gen = params.rt.depth_gen;

    let vol_item_idx = if res.prepared_s3d_list.is_empty() {
        None
    } else {
        range.clone().find(|&idx| {
            res.prepared_s3d_list
                .get(idx)
                .and_then(Option::as_ref)
                .is_some_and(|p| p.has_volumes())
        })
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
            let mut state = Pass2DState::default();
            for item_idx in range.start..v_idx {
                draw_2d_or_globe(&mut rpass, params, res, item_idx, &mut state);
            }
            draw_b3_opaque(&mut rpass, params, res, v_idx, res.s3d_cache.as_ref());
        }

        // Pass B: volume raymarching with depth bound as a read-only texture (not attached).
        if let (SceneItem::Batch3D(b3), Some(prep), Some(cache), Some(bundle)) = (
            &scene.items[v_idx],
            res.prepared_s3d_list.get(v_idx).and_then(Option::as_ref),
            res.s3d_cache.as_mut(),
            res.s3d_bundle,
        ) && let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
            rect_to_viewport_and_scissor(b3.plot_box, params.dpi, width_px, height_px)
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
                &params.ctx.device,
                &mut rpass,
                bundle,
                prep,
                (depth_view, depth_gen),
                params.msaa,
            );
        }

        // Pass C: translucent overlay + front chrome + trailing 2D items over loaded depth.
        let (color_view, resolve_target, store_op) =
            resolve_pass_target(msaa_view, output_view, is_last);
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
            draw_b3_overlay(&mut rpass, params, res, v_idx, res.s3d_cache.as_ref());
            let mut state = Pass2DState::default();
            for item_idx in (v_idx + 1)..range.end {
                draw_2d_or_globe(&mut rpass, params, res, item_idx, &mut state);
            }
        }
    } else {
        let (color_view, resolve_target, store_op) =
            resolve_pass_target(msaa_view, output_view, is_last);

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

        let mut state = Pass2DState::default();
        for item_idx in range {
            if matches!(scene.items[item_idx], SceneItem::Batch3D(_)) {
                draw_b3_opaque(&mut rpass, params, res, item_idx, res.s3d_cache.as_ref());
                draw_b3_overlay(&mut rpass, params, res, item_idx, res.s3d_cache.as_ref());
                state.reset();
            } else {
                draw_2d_or_globe(&mut rpass, params, res, item_idx, &mut state);
            }
        }
    }
}

#[inline]
pub(crate) fn resolve_pass_target<'a>(
    msaa_view: Option<&'a wgpu::TextureView>,
    output_view: &'a wgpu::TextureView,
    is_last: bool,
) -> (
    &'a wgpu::TextureView,
    Option<&'a wgpu::TextureView>,
    wgpu::StoreOp,
) {
    if let Some(mv) = msaa_view {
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
    }
}

#[inline]
fn apply_full_viewport_and_scissor(
    rpass: &mut wgpu::RenderPass<'_>,
    scissor_pt: Option<plotato_layout::Rect>,
    dpi: f64,
    width_px: u32,
    height_px: u32,
    state: &mut Pass2DState,
) -> bool {
    let sc = if let Some(rect) = scissor_pt {
        let Some(s) = rect_to_scissor(rect, dpi, width_px, height_px) else {
            return false;
        };
        s
    } else {
        (0, 0, width_px, height_px)
    };
    if !state.full_viewport {
        rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
        state.full_viewport = true;
    }
    if state.scissor != Some(sc) {
        rpass.set_scissor_rect(sc.0, sc.1, sc.2, sc.3);
        state.scissor = Some(sc);
    }
    true
}

fn draw_2d_or_globe(
    rpass: &mut wgpu::RenderPass<'_>,
    params: &PassEncodeParams<'_>,
    res: &PreparedSceneResources<'_>,
    item_idx: usize,
    state: &mut Pass2DState,
) {
    let width_px = params.rt.width_px;
    let height_px = params.rt.height_px;
    let pipelines = params.pipelines;

    match &params.scene.items[item_idx] {
        SceneItem::Batch2D(b2) => {
            if b2.index_range.start >= b2.index_range.end {
                return;
            }
            let (Some(vb), Some(ib)) = (&res.vbuf_2d, &res.ibuf_2d) else {
                return;
            };
            if !apply_full_viewport_and_scissor(
                rpass, b2.scissor, params.dpi, width_px, height_px, state,
            ) {
                return;
            }
            if state.pipeline != BoundPipeline2D::Mesh2D {
                rpass.set_pipeline(&pipelines.pipeline_2d);
                state.pipeline = BoundPipeline2D::Mesh2D;
            }
            if !state.bg_2d_bound {
                rpass.set_bind_group(0, res.bg_2d, &[]);
                state.bg_2d_bound = true;
            }
            if !state.vb_ib_2d_bound {
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                state.vb_ib_2d_bound = true;
                state.marker_buffers_bound = false;
            }
            rpass.draw_indexed(b2.index_range.clone(), 0, 0..1);
        }
        SceneItem::BatchMarkers(bm) => {
            if bm.instance_range.start >= bm.instance_range.end {
                return;
            }
            let Some(ibuf) = &res.inst_buf else {
                return;
            };
            if !apply_full_viewport_and_scissor(
                rpass, bm.scissor, params.dpi, width_px, height_px, state,
            ) {
                return;
            }
            if state.pipeline != BoundPipeline2D::Markers {
                rpass.set_pipeline(&pipelines.pipeline_markers);
                state.pipeline = BoundPipeline2D::Markers;
            }
            if !state.bg_2d_bound {
                rpass.set_bind_group(0, res.bg_2d, &[]);
                state.bg_2d_bound = true;
            }
            if !state.marker_buffers_bound {
                rpass.set_vertex_buffer(0, params.ctx.quad_vbuf.slice(..));
                rpass.set_vertex_buffer(1, ibuf.slice(..));
                state.marker_buffers_bound = true;
                state.vb_ib_2d_bound = false;
            }
            rpass.draw(0..6, bm.instance_range.clone());
        }
        SceneItem::BatchImage(bi) => {
            let Some((_, bg_img)) = res.bg_image_list.get(item_idx).and_then(Option::as_ref) else {
                return;
            };
            if !apply_full_viewport_and_scissor(
                rpass, bi.scissor, params.dpi, width_px, height_px, state,
            ) {
                return;
            }
            rpass.set_pipeline(&pipelines.pipeline_image);
            rpass.set_bind_group(0, bg_img, &[]);
            rpass.draw(0..6, 0..1);
            state.pipeline = BoundPipeline2D::None;
            state.bg_2d_bound = false;
        }
        SceneItem::BatchGlobe(bg_item) => {
            let (Some(vb), Some(ib)) = (&res.vbuf_3d, &res.ibuf_3d) else {
                return;
            };
            let (Some(bg_globe), Some(bg3)) = (
                res.bg_globe_list.get(item_idx).and_then(Option::as_ref),
                res.bg_3d_list.get(item_idx).and_then(Option::as_ref),
            ) else {
                return;
            };
            let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                rect_to_viewport_and_scissor(bg_item.plot_box, params.dpi, width_px, height_px)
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
            state.reset();
        }
        SceneItem::Batch3D(_) => {}
    }
}

fn draw_b3_opaque(
    rpass: &mut wgpu::RenderPass<'_>,
    params: &PassEncodeParams<'_>,
    res: &PreparedSceneResources<'_>,
    item_idx: usize,
    s3d_cache_ref: Option<&Scene3DLruCache>,
) {
    let SceneItem::Batch3D(b3) = &params.scene.items[item_idx] else {
        return;
    };
    let Some((vx, vy, vw, vh, sx, sy, sw, sh)) = rect_to_viewport_and_scissor(
        b3.plot_box,
        params.dpi,
        params.rt.width_px,
        params.rt.height_px,
    ) else {
        return;
    };
    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
    rpass.set_scissor_rect(sx, sy, sw, sh);
    if let (Some(vb), Some(ib), Some(bg3)) = (
        &res.vbuf_3d,
        &res.ibuf_3d,
        res.bg_3d_list.get(item_idx).and_then(Option::as_ref),
    ) {
        rpass.set_bind_group(0, bg3, &[]);
        rpass.set_vertex_buffer(0, vb.slice(..));
        rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        if b3.back_solid_range.start < b3.back_solid_range.end {
            rpass.set_pipeline(&params.pipelines.pipeline_3d_back_solid);
            rpass.draw_indexed(b3.back_solid_range.clone(), 0, 0..1);
        }
        if b3.back_line_range.start < b3.back_line_range.end {
            rpass.set_pipeline(&params.pipelines.pipeline_3d_back_line);
            rpass.draw_indexed(b3.back_line_range.clone(), 0, 0..1);
        }
        if b3.solid_range.start < b3.solid_range.end {
            rpass.set_pipeline(&params.pipelines.pipeline_3d_solid);
            rpass.draw_indexed(b3.solid_range.clone(), 0, 0..1);
        }
        if b3.line_range.start < b3.line_range.end {
            rpass.set_pipeline(&params.pipelines.pipeline_3d_line);
            rpass.draw_indexed(b3.line_range.clone(), 0, 0..1);
        }
    }
    if let (Some(prep), Some(cache), Some(bundle)) = (
        res.prepared_s3d_list.get(item_idx).and_then(Option::as_ref),
        s3d_cache_ref,
        res.s3d_bundle,
    ) {
        cache.draw_pass_a(rpass, bundle, prep, params.msaa);
    }
}

fn draw_b3_overlay(
    rpass: &mut wgpu::RenderPass<'_>,
    params: &PassEncodeParams<'_>,
    res: &PreparedSceneResources<'_>,
    item_idx: usize,
    s3d_cache_ref: Option<&Scene3DLruCache>,
) {
    let SceneItem::Batch3D(b3) = &params.scene.items[item_idx] else {
        return;
    };
    let Some((vx, vy, vw, vh, sx, sy, sw, sh)) = rect_to_viewport_and_scissor(
        b3.plot_box,
        params.dpi,
        params.rt.width_px,
        params.rt.height_px,
    ) else {
        return;
    };
    rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
    rpass.set_scissor_rect(sx, sy, sw, sh);
    if let (Some(vb), Some(ib), Some(bg3)) = (
        &res.vbuf_3d,
        &res.ibuf_3d,
        res.bg_3d_list.get(item_idx).and_then(Option::as_ref),
    ) && b3.translucent_solid_range.start < b3.translucent_solid_range.end
    {
        rpass.set_bind_group(0, bg3, &[]);
        rpass.set_vertex_buffer(0, vb.slice(..));
        rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        rpass.set_pipeline(&params.pipelines.pipeline_3d_translucent);
        rpass.draw_indexed(b3.translucent_solid_range.clone(), 0, 0..1);
    }
    if let (Some(prep), Some(cache), Some(bundle)) = (
        res.prepared_s3d_list.get(item_idx).and_then(Option::as_ref),
        s3d_cache_ref,
        res.s3d_bundle,
    ) {
        cache.draw_pass_c_overlay(rpass, bundle, prep, params.msaa);
    }
    if let (Some(vb), Some(ib), Some(bg3)) = (
        &res.vbuf_3d,
        &res.ibuf_3d,
        res.bg_3d_list.get(item_idx).and_then(Option::as_ref),
    ) && b3.front_line_range.start < b3.front_line_range.end
    {
        rpass.set_bind_group(0, bg3, &[]);
        rpass.set_vertex_buffer(0, vb.slice(..));
        rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        rpass.set_pipeline(&params.pipelines.pipeline_3d_back_line);
        rpass.draw_indexed(b3.front_line_range.clone(), 0, 0..1);
    }
}
