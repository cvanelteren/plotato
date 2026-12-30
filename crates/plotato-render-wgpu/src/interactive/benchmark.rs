//! GPU-only Scene3D pass benchmarking helper on [`RetainedGpuScene`].

use std::time::Instant;

use plotato_core::FigureSpec;
use plotato_layout::Rect;
use plotato_style::pt_to_px;

use crate::WgpuError;
use crate::context::GpuContext;
use crate::scene::{SceneItem, rect_to_viewport_and_scissor};
use crate::scene3d_gpu::retained::PreparedAxes3D;

use super::RetainedGpuScene;
use super::dynamic::live_camera_3d;

impl RetainedGpuScene {
    #[doc(hidden)]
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

        // Lock ordering & submission invariant: acquire `scene3d_cache` before
        // `render_target_pool` and hold it through `queue.submit` (matching
        // `render_frame_rgba` in `interactive/mod.rs`) so concurrent calls on a
        // shared `RetainedGpuScene` cannot deadlock or race uniform writes.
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
                let prep = s3d_guard.prepare_axes(&ctx, bundle, b3.axes_id, &lc.content, &u, vp)?;
                prepared_items.push((b3.plot_box, prep));
            }
        }

        ctx.with_render_target(width_px, height_px, msaa, |rt| {
            let color_view = rt.msaa_view.as_ref().unwrap_or(&rt.output_view);
            let resolve_target = rt.msaa_view.as_ref().map(|_| &rt.output_view);
            let depth_view = &rt.depth_view;
            let depth_gen = rt.depth_gen;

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
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: depth_view,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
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
                            (depth_view, depth_gen),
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
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: depth_view,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Discard,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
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
            // Release after `queue.submit` so no concurrent `prepare_axes` can queue
            // a uniform-buffer write ahead of this pass, while unlocking before poll.
            drop(s3d_guard);
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| WgpuError::Device(format!("device poll failed: {e:?}")))?;
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        })
    }
}
