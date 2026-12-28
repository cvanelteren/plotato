//! Render pass encoding for interactive retained-scene frames.

use std::collections::HashSet;
use std::ops::Range;

use plotato_core::FigureSpec;

use crate::WgpuError;
use crate::context::{CachedRenderTargets, GpuContext, PipelineSet};
use crate::scene::{Batch2DKind, SceneItem, rect_to_scissor, rect_to_viewport_and_scissor};
use crate::scene3d_gpu::retained::Scene3DLruCache;

use super::RetainedGpuScene;
use super::dynamic::{DynamicInteractiveChrome, InteractiveItemBindGroups};

pub(super) struct InteractivePassParams<'a> {
    pub retained: &'a RetainedGpuScene,
    pub spec: &'a FigureSpec,
    pub ctx: &'a GpuContext,
    pub pipelines: &'a PipelineSet,
    pub rt: &'a CachedRenderTargets,
    pub chrome: &'a DynamicInteractiveChrome,
    pub bgs: &'a InteractiveItemBindGroups<'a>,
    pub dpi: f64,
    pub msaa: bool,
}

pub(super) fn encode_interactive_passes(
    encoder: &mut wgpu::CommandEncoder,
    params: &InteractivePassParams<'_>,
    s3d_guard: &mut Scene3DLruCache,
) -> Result<(), WgpuError> {
    let retained = params.retained;
    let width_px = params.rt.width_px;
    let height_px = params.rt.height_px;
    let msaa_view = params.rt.msaa_view.as_ref();
    let output_view = &params.rt.output_view;
    let depth_view = &params.rt.depth_view;
    let depth_gen = params.rt.depth_gen;

    let mut pass_ranges: Vec<Range<usize>> = Vec::new();
    let mut pass_start = 0usize;
    let mut seen_3d_in_pass = false;
    for (idx, item) in retained.scene.items.iter().enumerate() {
        if matches!(item, SceneItem::Batch3D(_) | SceneItem::BatchGlobe(_)) {
            if seen_3d_in_pass {
                pass_ranges.push(pass_start..idx);
                pass_start = idx;
            }
            seen_3d_in_pass = true;
        }
    }
    pass_ranges.push(pass_start..retained.scene.items.len());

    let clear_a = retained.scene.clear_color.a as f64;
    let clear = wgpu::Color {
        r: retained.scene.clear_color.r as f64 * clear_a,
        g: retained.scene.clear_color.g as f64 * clear_a,
        b: retained.scene.clear_color.b as f64 * clear_a,
        a: clear_a,
    };
    let last_pass = pass_ranges.len() - 1;
    let mut emitted_dyn_grid: HashSet<usize> = HashSet::new();
    let mut emitted_dyn_ticks: HashSet<usize> = HashSet::new();

    for (pass_idx, range) in pass_ranges.into_iter().enumerate() {
        let is_first = pass_idx == 0;
        let is_last = pass_idx == last_pass;
        let vol_item_idx = range.clone().find(|&idx| {
            params.bgs.prepared_s3d_list[idx]
                .as_ref()
                .is_some_and(|p| p.has_volumes())
        });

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
                    draw_non_b3(
                        &mut rpass,
                        params,
                        item_idx,
                        &mut emitted_dyn_grid,
                        &mut emitted_dyn_ticks,
                    );
                }
                draw_b3_opaque(&mut rpass, params, v_idx, s3d_guard);
            }

            if let (SceneItem::Batch3D(b3), Some(prep), Some(bundle)) = (
                &retained.scene.items[v_idx],
                params.bgs.prepared_s3d_list[v_idx].as_ref(),
                params.bgs.s3d_bundle,
            ) && let Some((vx, vy, vw, vh, sx, sy, sw, sh)) =
                rect_to_viewport_and_scissor(b3.plot_box, params.dpi, width_px, height_px)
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
                    &params.ctx.device,
                    &mut rpass,
                    bundle,
                    prep,
                    (depth_view, depth_gen),
                    params.msaa,
                );
            }

            let (color_view, resolve_target, store_op) =
                resolve_pass_target(msaa_view, output_view, is_last);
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
            draw_b3_overlay(&mut rpass, params, v_idx, s3d_guard);
            for item_idx in (v_idx + 1)..range.end {
                draw_non_b3(
                    &mut rpass,
                    params,
                    item_idx,
                    &mut emitted_dyn_grid,
                    &mut emitted_dyn_ticks,
                );
            }
            if is_last {
                finish_last_pass(&mut rpass, params, &emitted_dyn_ticks)?;
            }
        } else {
            let (color_view, resolve_target, store_op) =
                resolve_pass_target(msaa_view, output_view, is_last);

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
                if matches!(retained.scene.items[item_idx], SceneItem::Batch3D(_)) {
                    draw_b3_opaque(&mut rpass, params, item_idx, s3d_guard);
                    draw_b3_overlay(&mut rpass, params, item_idx, s3d_guard);
                } else {
                    draw_non_b3(
                        &mut rpass,
                        params,
                        item_idx,
                        &mut emitted_dyn_grid,
                        &mut emitted_dyn_ticks,
                    );
                }
            }

            if is_last {
                finish_last_pass(&mut rpass, params, &emitted_dyn_ticks)?;
            }
        }
    }

    Ok(())
}

#[inline]
fn resolve_pass_target<'a>(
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

fn finish_last_pass(
    rpass: &mut wgpu::RenderPass<'_>,
    params: &InteractivePassParams<'_>,
    emitted_dyn_ticks: &HashSet<usize>,
) -> Result<(), WgpuError> {
    let width_px = params.rt.width_px;
    let height_px = params.rt.height_px;
    if let (Some(dvb), Some(dib)) = (&params.chrome.dyn_vbuf, &params.chrome.dyn_ibuf) {
        for (&aid, dr) in &params.chrome.dyn_ticks_ranges {
            if !emitted_dyn_ticks.contains(&aid) && dr.start < dr.end {
                rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                rpass.set_scissor_rect(0, 0, width_px, height_px);
                rpass.set_pipeline(&params.pipelines.pipeline_2d);
                rpass.set_bind_group(0, &params.retained.bg_2d_identity, &[]);
                rpass.set_vertex_buffer(0, dvb.slice(..));
                rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(dr.clone(), 0, 0..1);
            }
        }
    }
    crate::scene3d_gpu::draw(params.spec, &params.retained.base_layout, rpass)?;
    crate::compute::draw_slices(params.spec, &params.retained.base_layout, rpass)?;
    Ok(())
}

fn draw_non_b3(
    rpass: &mut wgpu::RenderPass<'_>,
    params: &InteractivePassParams<'_>,
    item_idx: usize,
    emitted_dyn_grid: &mut HashSet<usize>,
    emitted_dyn_ticks: &mut HashSet<usize>,
) {
    let retained = params.retained;
    let chrome = params.chrome;
    let pipelines = params.pipelines;
    let width_px = params.rt.width_px;
    let height_px = params.rt.height_px;

    match &retained.scene.items[item_idx] {
        SceneItem::Batch2D(b2) => {
            match b2.kind {
                Batch2DKind::Grid(aid) if chrome.moved_2d_axes.contains(&aid) => {
                    if emitted_dyn_grid.insert(aid)
                        && let Some((pb, dr)) = chrome.dyn_grid_ranges.get(&aid)
                        && dr.start < dr.end
                        && let (Some(dvb), Some(dib)) = (&chrome.dyn_vbuf, &chrome.dyn_ibuf)
                        && let Some((sx, sy, sw, sh)) =
                            rect_to_scissor(*pb, params.dpi, width_px, height_px)
                    {
                        rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                        rpass.set_scissor_rect(sx, sy, sw, sh);
                        rpass.set_pipeline(&pipelines.pipeline_2d);
                        rpass.set_bind_group(0, &retained.bg_2d_identity, &[]);
                        rpass.set_vertex_buffer(0, dvb.slice(..));
                        rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(dr.clone(), 0, 0..1);
                    }
                    return;
                }
                Batch2DKind::Ticks(aid) if chrome.moved_2d_axes.contains(&aid) => {
                    if emitted_dyn_ticks.insert(aid)
                        && let Some(dr) = chrome.dyn_ticks_ranges.get(&aid)
                        && dr.start < dr.end
                        && let (Some(dvb), Some(dib)) = (&chrome.dyn_vbuf, &chrome.dyn_ibuf)
                    {
                        rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
                        rpass.set_scissor_rect(0, 0, width_px, height_px);
                        rpass.set_pipeline(&pipelines.pipeline_2d);
                        rpass.set_bind_group(0, &retained.bg_2d_identity, &[]);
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
            let (Some(vb), Some(ib)) = (&retained.vbuf_2d, &retained.ibuf_2d) else {
                return;
            };
            rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
            if let Some(scissor_pt) = b2.scissor {
                let Some((sx, sy, sw, sh)) =
                    rect_to_scissor(scissor_pt, params.dpi, width_px, height_px)
                else {
                    return;
                };
                rpass.set_scissor_rect(sx, sy, sw, sh);
            } else {
                rpass.set_scissor_rect(0, 0, width_px, height_px);
            }
            let bg = match b2.kind {
                Batch2DKind::Data(aid) => chrome
                    .axes_bg_2d
                    .get(&aid)
                    .unwrap_or(&retained.bg_2d_identity),
                _ => &retained.bg_2d_identity,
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
            let Some(ibuf) = &retained.inst_buf else {
                return;
            };
            rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
            if let Some(scissor_pt) = bm.scissor {
                let Some((sx, sy, sw, sh)) =
                    rect_to_scissor(scissor_pt, params.dpi, width_px, height_px)
                else {
                    return;
                };
                rpass.set_scissor_rect(sx, sy, sw, sh);
            } else {
                rpass.set_scissor_rect(0, 0, width_px, height_px);
            }
            let bg = bm
                .data_axes_id
                .and_then(|aid| chrome.axes_bg_2d.get(&aid))
                .unwrap_or(&retained.bg_2d_identity);
            rpass.set_pipeline(&pipelines.pipeline_markers);
            rpass.set_bind_group(0, bg, &[]);
            rpass.set_vertex_buffer(0, params.ctx.quad_vbuf.slice(..));
            rpass.set_vertex_buffer(1, ibuf.slice(..));
            rpass.draw(0..6, bm.instance_range.clone());
        }
        SceneItem::BatchImage(bi) => {
            let Some(bg_img) = params.bgs.bg_image_list[item_idx].as_ref() else {
                return;
            };
            rpass.set_viewport(0.0, 0.0, width_px as f32, height_px as f32, 0.0, 1.0);
            if let Some(scissor_pt) = bi.scissor {
                let Some((sx, sy, sw, sh)) =
                    rect_to_scissor(scissor_pt, params.dpi, width_px, height_px)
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
            let (Some(vb), Some(ib)) = (&retained.vbuf_3d, &retained.ibuf_3d) else {
                return;
            };
            let (Some(bg_globe), Some(bg3)) = (
                params.bgs.bg_globe_list[item_idx].as_ref(),
                params.bgs.bg_3d_list[item_idx].as_ref(),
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
        }
        SceneItem::Batch3D(_) => {}
    }
}

fn draw_b3_opaque(
    rpass: &mut wgpu::RenderPass<'_>,
    params: &InteractivePassParams<'_>,
    item_idx: usize,
    cache_ref: &Scene3DLruCache,
) {
    let retained = params.retained;
    let pipelines = params.pipelines;
    let SceneItem::Batch3D(b3) = &retained.scene.items[item_idx] else {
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
    if let Some(bg3) = params.bgs.bg_3d_list[item_idx].as_ref() {
        rpass.set_bind_group(0, bg3, &[]);
        if let (Some((bs, bl, _)), Some(dvb), Some(dib)) = (
            params.chrome.dyn_3d_chrome.get(&b3.axes_id),
            &params.chrome.dyn_vbuf_3d,
            &params.chrome.dyn_ibuf_3d,
        ) {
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
        } else if let (Some(vb), Some(ib)) = (&retained.vbuf_3d, &retained.ibuf_3d) {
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
        if let (Some(vb), Some(ib)) = (&retained.vbuf_3d, &retained.ibuf_3d) {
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
    if let (Some(prep), Some(bundle)) = (
        params.bgs.prepared_s3d_list[item_idx].as_ref(),
        params.bgs.s3d_bundle,
    ) {
        cache_ref.draw_pass_a(rpass, bundle, prep, params.msaa);
    }
}

fn draw_b3_overlay(
    rpass: &mut wgpu::RenderPass<'_>,
    params: &InteractivePassParams<'_>,
    item_idx: usize,
    cache_ref: &Scene3DLruCache,
) {
    let retained = params.retained;
    let pipelines = params.pipelines;
    let SceneItem::Batch3D(b3) = &retained.scene.items[item_idx] else {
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
    if let Some(bg3) = params.bgs.bg_3d_list[item_idx].as_ref() {
        if let Some((tib, count)) = params.chrome.dyn_translucent_ibufs.get(&b3.axes_id)
            && *count > 0
            && let Some(vb) = &retained.vbuf_3d
        {
            rpass.set_bind_group(0, bg3, &[]);
            rpass.set_vertex_buffer(0, vb.slice(..));
            rpass.set_index_buffer(tib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.set_pipeline(&pipelines.pipeline_3d_translucent);
            rpass.draw_indexed(0..*count, 0, 0..1);
        } else if b3.translucent_solid_range.start < b3.translucent_solid_range.end
            && let (Some(vb), Some(ib)) = (&retained.vbuf_3d, &retained.ibuf_3d)
        {
            rpass.set_bind_group(0, bg3, &[]);
            rpass.set_vertex_buffer(0, vb.slice(..));
            rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.set_pipeline(&pipelines.pipeline_3d_translucent);
            rpass.draw_indexed(b3.translucent_solid_range.clone(), 0, 0..1);
        }
    }
    if let (Some(prep), Some(bundle)) = (
        params.bgs.prepared_s3d_list[item_idx].as_ref(),
        params.bgs.s3d_bundle,
    ) {
        cache_ref.draw_pass_c_overlay(rpass, bundle, prep, params.msaa);
    }
    if let Some(bg3) = params.bgs.bg_3d_list[item_idx].as_ref() {
        rpass.set_bind_group(0, bg3, &[]);
        if let (Some((_, _, fl)), Some(dvb), Some(dib)) = (
            params.chrome.dyn_3d_chrome.get(&b3.axes_id),
            &params.chrome.dyn_vbuf_3d,
            &params.chrome.dyn_ibuf_3d,
        ) {
            if fl.start < fl.end {
                rpass.set_vertex_buffer(0, dvb.slice(..));
                rpass.set_index_buffer(dib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
                rpass.draw_indexed(fl.clone(), 0, 0..1);
            }
        } else if b3.front_line_range.start < b3.front_line_range.end
            && let (Some(vb), Some(ib)) = (&retained.vbuf_3d, &retained.ibuf_3d)
        {
            rpass.set_vertex_buffer(0, vb.slice(..));
            rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.set_pipeline(&pipelines.pipeline_3d_back_line);
            rpass.draw_indexed(b3.front_line_range.clone(), 0, 0..1);
        }
    }
}
