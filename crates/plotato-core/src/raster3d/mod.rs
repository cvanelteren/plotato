//! Deterministic 64px tiled 2x2-SSAA straight-alpha RGBA8 CPU software 3D rasterizer
//! with trilinear 8^3 brick-accelerated volume raymarching.

mod line;
mod point;
mod tri;
mod volume;

use crate::CoreError;
use crate::scene3d::{Frame3D, SceneContent};
use crate::spec::Lighting;
use glam::{Mat4, Vec4};
use line::{PreparedLines, prepare_lines, rasterize_line_in_tile};
use point::{PreparedPoints, prepare_points, rasterize_point_in_tile};
use tri::{PreparedTris, prepare_triangles, rasterize_tri_in_tile};
use volume::PreparedVolume;

/// Output tile edge length in resolved pixels (128x128 SSAA subsamples per tile).
pub const TILE_PX: usize = 64;
const TILE_SS: usize = TILE_PX * 2;

/// Straight-alpha RGBA8 raster output produced by the CPU software 3D rasterizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raster3DOutput {
    /// Raster width in pixels.
    pub width: u32,
    /// Raster height in pixels.
    pub height: u32,
    /// Row-major top-to-bottom straight-alpha RGBA8 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

struct TileScratch {
    color: Vec<[f32; 4]>,
    depth: Vec<f32>,
}

impl TileScratch {
    fn new() -> Self {
        Self {
            color: vec![[0.0; 4]; TILE_SS * TILE_SS],
            depth: vec![1.0; TILE_SS * TILE_SS],
        }
    }

    fn reset(&mut self, len: usize) {
        self.color[..len].fill([0.0; 4]);
        self.depth[..len].fill(1.0);
    }
}

struct RenderContext<'a> {
    width: u32,
    height: u32,
    tiles_x: usize,
    view_proj: Mat4,
    inv_view_proj: Mat4,
    eye_h: Vec4,
    lighting: &'a Lighting,
    tris: PreparedTris,
    points: PreparedPoints,
    lines: PreparedLines,
    volumes: Vec<PreparedVolume<'a>>,
}

#[inline]
fn premul_over(src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
    let inv_a = 1.0 - src[3];
    [
        src[0] + dst[0] * inv_a,
        src[1] + dst[1] * inv_a,
        src[2] + dst[2] * inv_a,
        src[3] + dst[3] * inv_a,
    ]
}

fn render_tile_band(
    ctx: &RenderContext<'_>,
    ty: usize,
    band_rgba: &mut [u8],
    scratch: &mut TileScratch,
) {
    let out_w = ctx.width as usize;
    let out_h = ctx.height as usize;
    let py0 = ty * TILE_PX;
    let py1 = (py0 + TILE_PX).min(out_h);
    let band_h = py1 - py0;
    let ss_h = band_h * 2;
    let inv_w = 1.0 / ctx.width as f32;
    let inv_h = 1.0 / ctx.height as f32;

    for tx in 0..ctx.tiles_x {
        let px0 = tx * TILE_PX;
        let px1 = (px0 + TILE_PX).min(out_w);
        let tile_out_w = px1 - px0;
        let ss_w = tile_out_w * 2;
        let ss_len = ss_w * ss_h;
        let tile_idx = ty * ctx.tiles_x + tx;

        let op_t_start = ctx.tris.opaque_offsets[tile_idx] as usize;
        let op_t_end = ctx.tris.opaque_offsets[tile_idx + 1] as usize;
        let op_p_start = ctx.points.opaque_offsets[tile_idx] as usize;
        let op_p_end = ctx.points.opaque_offsets[tile_idx + 1] as usize;
        let op_l_start = ctx.lines.opaque_offsets[tile_idx] as usize;
        let op_l_end = ctx.lines.opaque_offsets[tile_idx + 1] as usize;

        let tr_t_start = ctx.tris.translucent_offsets[tile_idx] as usize;
        let tr_t_end = ctx.tris.translucent_offsets[tile_idx + 1] as usize;
        let tr_p_start = ctx.points.translucent_offsets[tile_idx] as usize;
        let tr_p_end = ctx.points.translucent_offsets[tile_idx + 1] as usize;
        let tr_l_start = ctx.lines.translucent_offsets[tile_idx] as usize;
        let tr_l_end = ctx.lines.translucent_offsets[tile_idx + 1] as usize;

        let has_vol = ctx.volumes.iter().any(|v| v.overlaps_tile(tx, ty));
        let has_any = op_t_start != op_t_end
            || op_p_start != op_p_end
            || op_l_start != op_l_end
            || tr_t_start != tr_t_end
            || tr_p_start != tr_p_end
            || tr_l_start != tr_l_end
            || has_vol;
        if !has_any {
            continue;
        }

        scratch.reset(ss_len);
        let color_buf = &mut scratch.color[..ss_len];
        let depth_buf = &mut scratch.depth[..ss_len];
        let ss_x0 = px0 * 2;
        let ss_y0 = py0 * 2;

        // Pass A: Opaque meshes, points, lines (depth test + depth write).
        for &tri_id in &ctx.tris.opaque_bins[op_t_start..op_t_end] {
            rasterize_tri_in_tile(
                &ctx.tris.opaque[tri_id as usize],
                ss_x0,
                ss_y0,
                ss_w,
                ss_h,
                color_buf,
                depth_buf,
                true,
                ctx.eye_h,
                ctx.lighting,
            );
        }
        for &pt_id in &ctx.points.opaque_bins[op_p_start..op_p_end] {
            rasterize_point_in_tile(
                &ctx.points.opaque[pt_id as usize],
                ss_x0,
                ss_y0,
                ss_w,
                ss_h,
                color_buf,
                depth_buf,
                true,
                ctx.lighting,
            );
        }
        for &line_id in &ctx.lines.opaque_bins[op_l_start..op_l_end] {
            rasterize_line_in_tile(
                &ctx.lines.opaque[line_id as usize],
                ss_x0,
                ss_y0,
                ss_w,
                ss_h,
                color_buf,
                depth_buf,
                true,
            );
        }

        // Pass B: Volumes (read opaque depth buffer, composite premultiplied OVER Pass A).
        if has_vol {
            for vol in &ctx.volumes {
                if !vol.overlaps_tile(tx, ty) {
                    continue;
                }
                for ly in 0..band_h {
                    let py = py0 + ly;
                    let sy0 = ly * 2;
                    let sy1 = sy0 + 1;
                    for lx in 0..tile_out_w {
                        let px = px0 + lx;
                        let sx0 = lx * 2;
                        let sx1 = sx0 + 1;
                        let i00 = sy0 * ss_w + sx0;
                        let i10 = sy0 * ss_w + sx1;
                        let i01 = sy1 * ss_w + sx0;
                        let i11 = sy1 * ss_w + sx1;
                        let z00 = depth_buf[i00];
                        let z10 = depth_buf[i10];
                        let z01 = depth_buf[i01];
                        let z11 = depth_buf[i11];
                        let z_min = z00.min(z10).min(z01).min(z11);
                        let z_max = z00.max(z10).max(z01).max(z11);

                        if z_max - z_min < 1e-4 {
                            let vcol = vol.raymarch_sample(
                                px as f32 + 0.5,
                                py as f32 + 0.5,
                                inv_w,
                                inv_h,
                                ctx.view_proj,
                                ctx.inv_view_proj,
                                ctx.eye_h,
                                z_min,
                                ctx.lighting,
                            );
                            if vcol[3] > 0.0 {
                                color_buf[i00] = premul_over(vcol, color_buf[i00]);
                                color_buf[i10] = premul_over(vcol, color_buf[i10]);
                                color_buf[i01] = premul_over(vcol, color_buf[i01]);
                                color_buf[i11] = premul_over(vcol, color_buf[i11]);
                            }
                        } else {
                            // Opaque silhouette edge inside pixel: trace all 4 SSAA subsamples.
                            for (sub_idx, ox, oy, z_sub) in [
                                (i00, 0.25_f32, 0.25_f32, z00),
                                (i10, 0.75, 0.25, z10),
                                (i01, 0.25, 0.75, z01),
                                (i11, 0.75, 0.75, z11),
                            ] {
                                let vcol = vol.raymarch_sample(
                                    px as f32 + ox,
                                    py as f32 + oy,
                                    inv_w,
                                    inv_h,
                                    ctx.view_proj,
                                    ctx.inv_view_proj,
                                    ctx.eye_h,
                                    z_sub,
                                    ctx.lighting,
                                );
                                if vcol[3] > 0.0 {
                                    color_buf[sub_idx] = premul_over(vcol, color_buf[sub_idx]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pass C: Translucent overlay (depth test read-only, back-to-front premultiplied blend).
        for &tri_id in &ctx.tris.translucent_bins[tr_t_start..tr_t_end] {
            rasterize_tri_in_tile(
                &ctx.tris.translucent[tri_id as usize],
                ss_x0,
                ss_y0,
                ss_w,
                ss_h,
                color_buf,
                depth_buf,
                false,
                ctx.eye_h,
                ctx.lighting,
            );
        }
        for &pt_id in &ctx.points.translucent_bins[tr_p_start..tr_p_end] {
            rasterize_point_in_tile(
                &ctx.points.translucent[pt_id as usize],
                ss_x0,
                ss_y0,
                ss_w,
                ss_h,
                color_buf,
                depth_buf,
                false,
                ctx.lighting,
            );
        }
        for &line_id in &ctx.lines.translucent_bins[tr_l_start..tr_l_end] {
            rasterize_line_in_tile(
                &ctx.lines.translucent[line_id as usize],
                ss_x0,
                ss_y0,
                ss_w,
                ss_h,
                color_buf,
                depth_buf,
                false,
            );
        }

        // Resolve 2x2 premultiplied SSAA into straight-alpha RGBA8 output band.
        for ly in 0..band_h {
            let sy0 = ly * 2;
            let sy1 = sy0 + 1;
            let row_base = ly * out_w * 4;
            for lx in 0..tile_out_w {
                let sx0 = lx * 2;
                let sx1 = sx0 + 1;
                let c00 = color_buf[sy0 * ss_w + sx0];
                let c10 = color_buf[sy0 * ss_w + sx1];
                let c01 = color_buf[sy1 * ss_w + sx0];
                let c11 = color_buf[sy1 * ss_w + sx1];

                let a = 0.25 * (c00[3] + c10[3] + c01[3] + c11[3]);
                if a <= 1e-6 {
                    continue;
                }
                let pr = 0.25 * (c00[0] + c10[0] + c01[0] + c11[0]);
                let pg = 0.25 * (c00[1] + c10[1] + c01[1] + c11[1]);
                let pb = 0.25 * (c00[2] + c10[2] + c01[2] + c11[2]);
                let inv_a = 1.0 / a;
                let r8 = ((pr * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let g8 = ((pg * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let b8 = ((pb * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let a8 = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

                let dst = row_base + (px0 + lx) * 4;
                band_rgba[dst] = r8;
                band_rgba[dst + 1] = g8;
                band_rgba[dst + 2] = b8;
                band_rgba[dst + 3] = a8;
            }
        }
    }
}

/// Rasterize `content` into a `width x height` straight-alpha RGBA8 plot-rect inset on the CPU.
///
/// Uses deterministic 64px tiling with 2x2 supersampling and parallel tile execution on native
/// targets (compiled out cleanly on `wasm32`). Output is guaranteed byte-identical regardless
/// of worker thread count.
pub fn rasterize_scene(
    content: &SceneContent,
    frame: &Frame3D,
    width: u32,
    height: u32,
    lighting: &Lighting,
) -> Result<Raster3DOutput, CoreError> {
    #[cfg(not(target_arch = "wasm32"))]
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    #[cfg(target_arch = "wasm32")]
    let threads = 1usize;

    rasterize_scene_with_threads(content, frame, width, height, lighting, threads)
}

/// Rasterize `content` with an explicit worker thread count (clamped to `>= 1`; ignored on
/// `wasm32`, which always runs single-threaded).
pub fn rasterize_scene_with_threads(
    content: &SceneContent,
    frame: &Frame3D,
    width: u32,
    height: u32,
    lighting: &Lighting,
    threads: usize,
) -> Result<Raster3DOutput, CoreError> {
    if width == 0 || height == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "rasterize_scene: dimensions {width}x{height} must be positive"
        )));
    }
    let total_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "rasterize_scene: dimensions {width}x{height} overflow RGBA buffer size"
            ))
        })?;
    let mut rgba = vec![0u8; total_bytes];
    if content.is_empty() {
        return Ok(Raster3DOutput {
            width,
            height,
            rgba,
        });
    }

    let tiles_x = (width as usize).div_ceil(TILE_PX);
    let tiles_y = (height as usize).div_ceil(TILE_PX);
    let view_proj = frame.view_proj();
    let inv_view_proj = view_proj.inverse();
    let eye_h = frame.eye_h();
    let px_per_pt = 0.5
        * (width as f32 / frame.plot_rect_pt.width.max(1e-6) as f32
            + height as f32 / frame.plot_rect_pt.height.max(1e-6) as f32);

    let tris = prepare_triangles(
        &content.meshes,
        view_proj,
        width,
        height,
        tiles_x,
        tiles_y,
        TILE_SS,
    );
    let points = prepare_points(
        &content.points,
        view_proj,
        width,
        height,
        px_per_pt,
        tiles_x,
        tiles_y,
        TILE_SS,
    );
    let lines = prepare_lines(
        &content.lines,
        view_proj,
        width,
        height,
        px_per_pt,
        tiles_x,
        tiles_y,
        TILE_SS,
    );
    let volumes: Vec<PreparedVolume<'_>> = content
        .volumes
        .iter()
        .filter_map(|v| {
            PreparedVolume::prepare(
                v, view_proj, eye_h, width, height, TILE_PX, tiles_x, tiles_y,
            )
        })
        .collect();

    let ctx = RenderContext {
        width,
        height,
        tiles_x,
        view_proj,
        inv_view_proj,
        eye_h,
        lighting,
        tris,
        points,
        lines,
        volumes,
    };

    let band_bytes = (width as usize) * TILE_PX * 4;
    let eff_threads = {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = threads;
            1usize
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            threads.clamp(1, tiles_y)
        }
    };

    if eff_threads <= 1 {
        let mut scratch = TileScratch::new();
        for (ty, band) in rgba.chunks_mut(band_bytes).enumerate() {
            render_tile_band(&ctx, ty, band, &mut scratch);
        }
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let work = std::sync::Mutex::new(rgba.chunks_mut(band_bytes).enumerate());
            let ctx_ref = &ctx;
            let work_ref = &work;
            std::thread::scope(|scope| {
                for _ in 0..eff_threads {
                    scope.spawn(move || {
                        let mut scratch = TileScratch::new();
                        loop {
                            let next = {
                                let mut guard = work_ref.lock().unwrap_or_else(|e| e.into_inner());
                                guard.next()
                            };
                            let Some((ty, band)) = next else {
                                break;
                            };
                            render_tile_band(ctx_ref, ty, band, &mut scratch);
                        }
                    });
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut scratch = TileScratch::new();
            for (ty, band) in rgba.chunks_mut(band_bytes).enumerate() {
                render_tile_band(&ctx, ty, band, &mut scratch);
            }
        }
    }

    Ok(Raster3DOutput {
        width,
        height,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera3D;
    use crate::display_list::DisplayRect;
    use crate::scale::ScaleKind;
    use crate::scene3d::lower_layer;
    use crate::spec::{
        FigureSpec, LayerColor, LayerCommon, LayerSpec, MeshLayer, PointsLayer, ScalarGrid3,
        ScalarMap, Shading, VolumeLayer, VolumeMode, WireStyle,
    };
    use plotato_style::Color;
    use std::sync::Arc;

    fn test_frame() -> Frame3D {
        Frame3D {
            camera: Camera3D::default(),
            plot_rect_pt: DisplayRect::new(0.0, 0.0, 240.0, 180.0),
            limits: [(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)],
            scales: [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
        }
    }

    fn build_mixed_scene() -> (Frame3D, SceneContent) {
        let spec = FigureSpec::subplots(1, 1);
        let frame = test_frame();

        let mesh = LayerSpec::Mesh(MeshLayer {
            positions: Arc::from([
                [-0.6, -0.6, -0.2],
                [0.6, -0.6, -0.2],
                [0.6, 0.6, 0.3],
                [-0.6, 0.6, 0.3],
            ]),
            indices: Arc::from([[0, 1, 2], [0, 2, 3]]),
            normals: None,
            color: LayerColor::Solid {
                color: Color::from_rgba8(60, 130, 220, 255),
            },
            shading: Shading::Smooth,
            wireframe: Some(WireStyle {
                color: Color::BLACK,
                width_pt: 0.8,
                alpha: 1.0,
            }),
            common: LayerCommon::default(),
        });

        let translucent_mesh = LayerSpec::Mesh(MeshLayer {
            positions: Arc::from([[-0.5, -0.5, 0.4], [0.5, -0.5, 0.4], [0.0, 0.5, 0.4]]),
            indices: Arc::from([[0, 1, 2]]),
            normals: None,
            color: LayerColor::Solid {
                color: Color::from_rgba8(230, 80, 60, 140),
            },
            shading: Shading::Flat,
            wireframe: None,
            common: LayerCommon::default(),
        });

        let pts = LayerSpec::Points(PointsLayer {
            positions: Arc::from([[-0.4, 0.0, 0.6], [0.4, 0.0, 0.6], [0.0, 0.4, -0.5]]),
            color: LayerColor::Solid {
                color: Color::from_rgba8(240, 190, 40, 255),
            },
            radius_pt: 4.5,
            radii_pt: None,
            common: LayerCommon::default(),
        });

        let n = 10usize;
        let mut vals = Vec::with_capacity(n * n * n);
        for iz in 0..n {
            for iy in 0..n {
                for ix in 0..n {
                    let dx = ix as f32 / (n - 1) as f32 - 0.5;
                    let dy = iy as f32 / (n - 1) as f32 - 0.5;
                    let dz = iz as f32 / (n - 1) as f32 - 0.5;
                    let r2 = dx * dx + dy * dy + dz * dz;
                    vals.push((0.25 - r2).max(0.0));
                }
            }
        }
        let vol = LayerSpec::Volume(VolumeLayer {
            data: ScalarGrid3::from_vec(vals, [n as u32; 3], [-0.8, 0.8, -0.8, 0.8, -0.8, 0.8]),
            map: ScalarMap::default(),
            opacity: vec![[0.0, 0.0], [0.2, 0.0], [1.0, 0.7]],
            mode: VolumeMode::Shaded,
            quality: 1.5,
            common: LayerCommon::default(),
        });

        let mut content = SceneContent::default();
        for l in [&mesh, &translucent_mesh, &pts, &vol] {
            content.extend(lower_layer(&spec, l, &frame).unwrap());
        }
        (frame, content)
    }

    #[test]
    fn raster3d_is_byte_identical_across_1_2_and_8_threads() {
        let (frame, content) = build_mixed_scene();
        let lighting = Lighting::default();

        let r1 = rasterize_scene_with_threads(&content, &frame, 192, 144, &lighting, 1).unwrap();
        let r2 = rasterize_scene_with_threads(&content, &frame, 192, 144, &lighting, 2).unwrap();
        let r8 = rasterize_scene_with_threads(&content, &frame, 192, 144, &lighting, 8).unwrap();

        assert_eq!(r1.rgba.len(), 192 * 144 * 4);
        assert!(
            r1.rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 0),
            "expected non-empty rendered pixels"
        );
        assert_eq!(r1.rgba, r2.rgba, "1-thread vs 2-thread mismatch");
        assert_eq!(r1.rgba, r8.rgba, "1-thread vs 8-thread mismatch");
    }

    #[test]
    fn volume_modes_mip_alpha_shaded_all_produce_visible_output() {
        let spec = FigureSpec::subplots(1, 1);
        let frame = test_frame();
        let lighting = Lighting::default();
        let n = 8usize;
        let mut vals = Vec::with_capacity(n * n * n);
        for iz in 0..n {
            for iy in 0..n {
                for ix in 0..n {
                    let d = ((ix as f32 - 3.5).powi(2)
                        + (iy as f32 - 3.5).powi(2)
                        + (iz as f32 - 3.5).powi(2))
                    .sqrt();
                    vals.push((3.0 - d).max(0.0));
                }
            }
        }
        // Include a NaN voxel to verify NaN-safe trilinear filtering.
        vals[0] = f32::NAN;
        let grid = ScalarGrid3::from_vec(vals, [n as u32; 3], [-0.8, 0.8, -0.8, 0.8, -0.8, 0.8]);

        for mode in [VolumeMode::Mip, VolumeMode::Alpha, VolumeMode::Shaded] {
            let vol = LayerSpec::Volume(VolumeLayer {
                data: grid.clone(),
                map: ScalarMap::default(),
                opacity: vec![[0.0, 0.0], [1.0, 0.8]],
                mode,
                quality: 2.0,
                common: LayerCommon::default(),
            });
            let content = lower_layer(&spec, &vol, &frame).unwrap();
            let out = rasterize_scene(&content, &frame, 96, 72, &lighting).unwrap();
            let non_zero = out
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] > 10)
                .count();
            assert!(
                non_zero > 50,
                "mode {mode:?} produced too few visible pixels ({non_zero})"
            );
        }
    }
}
