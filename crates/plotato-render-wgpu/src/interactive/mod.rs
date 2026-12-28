//! Retained GPU scene for sub-millisecond uniform-only 2D pan/zoom & 3D/Globe orbit.

mod benchmark;
mod dynamic;
mod passes;

use std::ops::Range;
use std::sync::{Arc, Mutex};

use plotato_core::{FigureSpec, RenderOptions};
use plotato_layout::LayoutResult;
use plotato_style::pt_to_px;
use wgpu::util::DeviceExt as _;

use crate::context::{
    BufferUnmapGuard, CachedImageTexture, GpuContext, Uniforms2D, compute_readback_layout,
};
use crate::scene::{SceneCache, SceneItem, copy_readback_rows, rect_to_viewport_and_scissor};
use crate::scene3d_gpu::retained::Scene3DLruCache;
use crate::text::{self, TextLabel};
use crate::{RgbaImage, WgpuError};

use dynamic::{build_dynamic_chrome, prepare_interactive_item_bgs};
use passes::{InteractivePassParams, encode_interactive_passes};

/// Resident GPU buffers built once from a [`FigureSpec`] + [`LayoutResult`], allowing
/// interactive 2D pan/zoom and 3D/Globe camera orbit via uniform-only updates without
/// re-tessellating or re-uploading data geometry.
pub struct RetainedGpuScene {
    pub scene: SceneCache,
    pub base_layout: LayoutResult,
    pub(super) vbuf_2d: Option<wgpu::Buffer>,
    pub(super) ibuf_2d: Option<wgpu::Buffer>,
    pub(super) inst_buf: Option<wgpu::Buffer>,
    pub(super) vbuf_3d: Option<wgpu::Buffer>,
    pub(super) ibuf_3d: Option<wgpu::Buffer>,
    pub(super) bg_2d_identity: wgpu::BindGroup,
    pub(super) image_textures: Vec<Option<Arc<CachedImageTexture>>>,
    pub(super) scene3d_cache: Mutex<Scene3DLruCache>,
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

        let has_2d = !scene.vertices_2d.is_empty() && !scene.indices_2d.is_empty();
        let vbuf_2d = has_2d.then(|| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("plotato-retained-2d-vbuf"),
                    contents: bytemuck::cast_slice(&scene.vertices_2d),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let ibuf_2d = has_2d.then(|| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("plotato-retained-2d-ibuf"),
                    contents: bytemuck::cast_slice(&scene.indices_2d),
                    usage: wgpu::BufferUsages::INDEX,
                })
        });
        let inst_buf = (!scene.marker_instances.is_empty()).then(|| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("plotato-retained-markers-inst"),
                    contents: bytemuck::cast_slice(&scene.marker_instances),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let has_3d = !scene.vertices_3d.is_empty() && !scene.indices_3d.is_empty();
        let vbuf_3d = has_3d.then(|| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("plotato-retained-3d-vbuf"),
                    contents: bytemuck::cast_slice(&scene.vertices_3d),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let ibuf_3d = has_3d.then(|| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("plotato-retained-3d-ibuf"),
                    contents: bytemuck::cast_slice(&scene.indices_3d),
                    usage: wgpu::BufferUsages::INDEX,
                })
        });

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
                        &ctx,
                        bundle,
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

        let chrome = build_dynamic_chrome(self, spec, &ctx);

        let mut s3d_guard = self
            .scene3d_cache
            .lock()
            .map_err(|e| WgpuError::Device(format!("scene3d cache poisoned: {e}")))?;
        let bgs = prepare_interactive_item_bgs(
            self,
            spec,
            &ctx,
            &chrome.axes_affine,
            &mut s3d_guard,
            dpi,
            (width_px, height_px),
        )?;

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
                label: Some("plotato-retained-encoder"),
            });

        let pass_params = InteractivePassParams {
            retained: self,
            spec,
            ctx: &ctx,
            pipelines,
            rt,
            chrome: &chrome,
            bgs: &bgs,
            dpi,
            msaa,
        };
        encode_interactive_passes(&mut encoder, &pass_params, &mut s3d_guard)?;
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
        // unpremultiplied back to straight RGBA/BGRA before text compositing, matching `scene`.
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
        if chrome.moved_2d_axes.is_empty() {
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
                    .filter(|(aid, _)| chrome.moved_2d_axes.contains(aid))
                    .map(|(_, r)| r.clone()),
            );
            let chained = filter_unskipped_labels(&self.scene.labels, &merged_skips)
                .chain(chrome.dyn_labels.iter());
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
    use plotato_core::{AxesProjection, Camera3D};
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

        let mut legacy: Vec<TextLabel> = Vec::new();
        for (idx, lbl) in static_labels.iter().enumerate() {
            if !raw_ranges.iter().any(|r| r.contains(&idx)) {
                legacy.push(lbl.clone());
            }
        }
        legacy.extend(dyn_labels.iter().cloned());

        let cursor_texts: Vec<&str> = filter_unskipped_labels(&static_labels, &merged)
            .chain(dyn_labels.iter())
            .map(|l| l.text.as_str())
            .collect();
        let legacy_texts: Vec<&str> = legacy.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(cursor_texts, legacy_texts);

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
