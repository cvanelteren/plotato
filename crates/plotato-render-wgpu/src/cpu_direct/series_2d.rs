//! Direct CPU rasterization of 2D raster/field series: images, geo rasters, quadmesh.

use plotato_core::{ColorNorm, FigureSpec, Interpolation};
use plotato_style::Color;
use resvg::tiny_skia::{
    BlendMode, ColorU8, FilterQuality, Mask, PathBuilder, Pixmap, PixmapPaint, Rect as SkiaRect,
    Stroke, Transform,
};

use crate::WgpuError;

use super::primitives::{DirectMapper, fill_and_stroke_rect_px, resolve_vmin_vmax, solid_paint};

#[allow(clippy::too_many_arguments)]
pub(super) fn render_image_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    extent: Option<[f64; 4]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    origin_lower: bool,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 || data.len() != nrows * ncols {
        return Ok(());
    }
    let cmap = spec
        .resolve_colormap(colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
    let (lo, hi) = resolve_vmin_vmax(data, vmin, vmax);
    let [xmin, xmax, ymin, ymax] =
        extent.unwrap_or([-0.5, ncols as f64 - 0.5, -0.5, nrows as f64 - 0.5]);

    let Some((cx0, cy0)) = mapper.map_point_px(xmin, ymin) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point_px(xmax, ymax) else {
        return Ok(());
    };

    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    let flip_y = origin_lower ^ (cy0 < cy1);
    let eff_alpha = alpha.clamp(0.0, 1.0);

    // Precompute a 256-entry premultiplied RGBA8 lookup table once per image.
    let mut premul_lut = [[0u8; 4]; 256];
    for (idx, entry) in premul_lut.iter_mut().enumerate() {
        let t = idx as f64 / 255.0;
        let rgba = cmap.sample(t).to_rgba8();
        let a = ((rgba[3] as f32) * eff_alpha).round().clamp(0.0, 255.0) as u8;
        let pm = ColorU8::from_rgba(rgba[0], rgba[1], rgba[2], a).premultiply();
        *entry = [pm.red(), pm.green(), pm.blue(), pm.alpha()];
    }

    let Some(mut img_pm) = Pixmap::new(ncols as u32, nrows as u32) else {
        return Ok(());
    };
    let dst = img_pm.data_mut();

    // Tight, auto-vectorizable branchless normalization path for Linear ColorNorm.
    let linear_span = if matches!(mapper.color_norm, ColorNorm::Linear) {
        let span = hi - lo;
        if span.is_finite() && span.abs() >= 1e-30 {
            Some(255.0 / span)
        } else {
            Some(0.0)
        }
    } else {
        None
    };

    let mut norm_row = vec![0.0_f32; ncols];
    for py_r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
        let src_slice = &data[src_r * ncols..(src_r + 1) * ncols];
        let dst_row = &mut dst[py_r * ncols * 4..(py_r + 1) * ncols * 4];

        if let Some(scale255) = linear_span {
            // Auto-vectorizable slice normalization loop (SoA)
            if scale255 == 0.0 {
                for (t_out, &v) in norm_row.iter_mut().zip(src_slice.iter()) {
                    *t_out = if v.is_finite() { 127.5 } else { f32::NAN };
                }
            } else {
                for (t_out, &v) in norm_row.iter_mut().zip(src_slice.iter()) {
                    *t_out = ((v - lo) * scale255) as f32;
                }
            }
            if !flip_x {
                for (px_out, &scaled) in dst_row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(norm_row.iter())
                {
                    if scaled.is_finite() {
                        let lut_idx = (scaled.clamp(0.0, 255.0).round() as usize).min(255);
                        *px_out = premul_lut[lut_idx];
                    } else {
                        *px_out = [0, 0, 0, 0];
                    }
                }
            } else {
                for (px_out, &scaled) in dst_row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(norm_row.iter().rev())
                {
                    if scaled.is_finite() {
                        let lut_idx = (scaled.clamp(0.0, 255.0).round() as usize).min(255);
                        *px_out = premul_lut[lut_idx];
                    } else {
                        *px_out = [0, 0, 0, 0];
                    }
                }
            }
        } else {
            for px_c in 0..ncols {
                let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
                let val = src_slice[src_c];
                let out_px = &mut dst_row[px_c * 4..(px_c + 1) * 4];
                if !val.is_finite() {
                    out_px.copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let t = mapper.color_norm.normalize(val, lo, hi).clamp(0.0, 1.0);
                    let lut_idx = ((t * 255.0).round() as usize).min(255);
                    out_px.copy_from_slice(&premul_lut[lut_idx]);
                }
            }
        }
    }

    let paint = PixmapPaint {
        opacity: 1.0,
        blend_mode: BlendMode::SourceOver,
        quality: match interpolation {
            Interpolation::Nearest => FilterQuality::Nearest,
            Interpolation::Bilinear => FilterQuality::Bilinear,
        },
    };
    let ts = Transform::from_scale(rw / (ncols as f32), rh / (nrows as f32)).post_translate(rx, ry);
    pixmap.draw_pixmap(0, 0, img_pm.as_ref(), &paint, ts, Some(clip_mask));
    Ok(())
}

/// Coverage- and max-alpha-preserving box downsampler for straight RGBA8 rasters.
///
/// Averages RGB weighted by source alpha over each destination pixel footprint `[r0..r1) × [c0..c1)`
/// and preserves `max_alpha` so sparse single-pixel hot spots and thin stripes never vanish.
pub(crate) fn downsample_rgba_coverage(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 || src.len() != src_w * src_h * 4 {
        return vec![0u8; dst_w * dst_h * 4];
    }
    if dst_w == src_w && dst_h == src_h {
        return src.to_vec();
    }
    let mut out = vec![0u8; dst_w * dst_h * 4];
    for dr in 0..dst_h {
        let r0 = (dr * src_h) / dst_h;
        let r1 = (((dr + 1) * src_h) / dst_h).max(r0 + 1).min(src_h);
        for dc in 0..dst_w {
            let c0 = (dc * src_w) / dst_w;
            let c1 = (((dc + 1) * src_w) / dst_w).max(c0 + 1).min(src_w);
            let mut sum_r = 0u64;
            let mut sum_g = 0u64;
            let mut sum_b = 0u64;
            let mut sum_w = 0u64;
            let mut max_a = 0u8;
            for sr in r0..r1 {
                let row_off = sr * src_w;
                for sc in c0..c1 {
                    let idx = (row_off + sc) * 4;
                    let a = src[idx + 3];
                    if a > 0 {
                        let w = a as u64;
                        sum_r += (src[idx] as u64) * w;
                        sum_g += (src[idx + 1] as u64) * w;
                        sum_b += (src[idx + 2] as u64) * w;
                        sum_w += w;
                        if a > max_a {
                            max_a = a;
                        }
                    }
                }
            }
            if max_a > 0 && sum_w > 0 {
                let o = (dr * dst_w + dc) * 4;
                out[o] = ((sum_r + sum_w / 2) / sum_w).min(255) as u8;
                out[o + 1] = ((sum_g + sum_w / 2) / sum_w).min(255) as u8;
                out[o + 2] = ((sum_b + sum_w / 2) / sum_w).min(255) as u8;
                out[o + 3] = max_a;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_raster_rgba_direct(
    pixmap: &mut Pixmap,
    buf: &[u8],
    nrows: usize,
    ncols: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 || buf.len() != nrows * ncols * 4 {
        return Ok(());
    }
    let Some((cx0, cy0)) = mapper.map_point_px(x_bounds.0, y_bounds.0) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point_px(x_bounds.1, y_bounds.1) else {
        return Ok(());
    };
    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    // GeoRaster row 0 is at y_bounds.1 (top / origin_lower = false).
    let flip_y = cy0 < cy1;

    // When downsampling onto fewer screen pixels, use a coverage/max-alpha box reducer so
    // sparse single-pixel hot spots and odd-column stripes are never erased by nearest sampling.
    let target_w = (rw.ceil() as usize).max(1);
    let target_h = (rh.ceil() as usize).max(1);
    let reduced_storage: Vec<u8>;
    let (eff_buf, eff_cols, eff_rows): (&[u8], usize, usize) =
        if ncols > target_w || nrows > target_h {
            let dw = ncols.min(target_w);
            let dh = nrows.min(target_h);
            reduced_storage = downsample_rgba_coverage(buf, ncols, nrows, dw, dh);
            (&reduced_storage, dw, dh)
        } else {
            (buf, ncols, nrows)
        };

    let Some(mut img_pm) = Pixmap::new(eff_cols as u32, eff_rows as u32) else {
        return Ok(());
    };
    let dst = img_pm.data_mut();
    let unit_alpha = eff_alpha >= 0.9999;

    if !flip_x && !flip_y && unit_alpha {
        for (src_px, dst_px) in eff_buf
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            let a = src_px[3];
            if a == 0 {
                *dst_px = [0, 0, 0, 0];
            } else if a == 255 {
                *dst_px = *src_px;
            } else {
                let pm = ColorU8::from_rgba(src_px[0], src_px[1], src_px[2], a).premultiply();
                *dst_px = [pm.red(), pm.green(), pm.blue(), pm.alpha()];
            }
        }
    } else {
        for py_r in 0..eff_rows {
            let src_r = if flip_y { eff_rows - 1 - py_r } else { py_r };
            let dst_row = &mut dst[py_r * eff_cols * 4..(py_r + 1) * eff_cols * 4];
            for px_c in 0..eff_cols {
                let src_c = if flip_x { eff_cols - 1 - px_c } else { px_c };
                let s_idx = (src_r * eff_cols + src_c) * 4;
                let a = if unit_alpha {
                    eff_buf[s_idx + 3]
                } else {
                    ((eff_buf[s_idx + 3] as f32) * eff_alpha)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                let d_px = &mut dst_row[px_c * 4..(px_c + 1) * 4];
                if a == 0 {
                    d_px.copy_from_slice(&[0, 0, 0, 0]);
                } else if a == 255 {
                    d_px.copy_from_slice(&[
                        eff_buf[s_idx],
                        eff_buf[s_idx + 1],
                        eff_buf[s_idx + 2],
                        255,
                    ]);
                } else {
                    let pm = ColorU8::from_rgba(
                        eff_buf[s_idx],
                        eff_buf[s_idx + 1],
                        eff_buf[s_idx + 2],
                        a,
                    )
                    .premultiply();
                    d_px.copy_from_slice(&[pm.red(), pm.green(), pm.blue(), pm.alpha()]);
                }
            }
        }
    }

    let paint = PixmapPaint {
        opacity: 1.0,
        blend_mode: BlendMode::SourceOver,
        quality: match interpolation {
            Interpolation::Nearest => FilterQuality::Nearest,
            Interpolation::Bilinear => FilterQuality::Bilinear,
        },
    };
    let ts = Transform::from_scale(rw / (eff_cols as f32), rh / (eff_rows as f32))
        .post_translate(rx, ry);
    pixmap.draw_pixmap(0, 0, img_pm.as_ref(), &paint, ts, Some(clip_mask));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_quadmesh_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    scale: f32,
    mapper: &DirectMapper<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if nrows == 0
        || ncols == 0
        || x_edges.len() != ncols + 1
        || y_edges.len() != nrows + 1
        || z.len() != nrows * ncols
    {
        return Ok(());
    }
    let cmap = spec
        .resolve_colormap(colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    let x_px: Vec<f32> = x_edges.iter().map(|&v| mapper.map_x_px(v)).collect();
    let y_px: Vec<f32> = y_edges.iter().map(|&v| mapper.map_y_px(v)).collect();

    for r in 0..nrows {
        let cy0 = y_px[r];
        let cy1 = y_px[r + 1];
        if !cy0.is_finite() || !cy1.is_finite() {
            continue;
        }
        let ry = cy0.min(cy1);
        let rh = (cy1 - cy0).abs();
        if rh <= 0.0 {
            continue;
        }
        for c in 0..ncols {
            let val = z[r * ncols + c];
            if !val.is_finite() {
                continue;
            }
            let cx0 = x_px[c];
            let cx1 = x_px[c + 1];
            if !cx0.is_finite() || !cx1.is_finite() {
                continue;
            }
            let rx = cx0.min(cx1);
            let rw = (cx1 - cx0).abs();
            if rw <= 0.0 {
                continue;
            }
            let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
            let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
            if fill_alpha > 0.0 {
                fill_and_stroke_rect_px(
                    pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    col,
                    fill_alpha,
                    None,
                    0.0,
                    eff_alpha,
                    false,
                    Some(clip_mask),
                );
            }
        }
    }

    if let Some(ec) = active_ec {
        let stroke_a = (ec.a * eff_alpha).clamp(0.0, 1.0);
        let lw_px = (eff_lw as f32) * scale;
        if stroke_a > 0.0 && lw_px > 0.0 {
            let paint = solid_paint(ec, eff_alpha, true);
            let stroke = Stroke {
                width: lw_px,
                ..Stroke::default()
            };
            let mut pb = PathBuilder::new();
            for r in 0..nrows {
                let cy0 = y_px[r];
                let cy1 = y_px[r + 1];
                if !cy0.is_finite() || !cy1.is_finite() {
                    continue;
                }
                let ry = cy0.min(cy1);
                let rh = (cy1 - cy0).abs();
                if rh <= 0.0 {
                    continue;
                }
                for c in 0..ncols {
                    let val = z[r * ncols + c];
                    if !val.is_finite() {
                        continue;
                    }
                    let cx0 = x_px[c];
                    let cx1 = x_px[c + 1];
                    if !cx0.is_finite() || !cx1.is_finite() {
                        continue;
                    }
                    let rx = cx0.min(cx1);
                    let rw = (cx1 - cx0).abs();
                    if rw <= 0.0 {
                        continue;
                    }
                    if let Some(rect) = SkiaRect::from_xywh(rx, ry, rw, rh) {
                        pb.push_rect(rect);
                    }
                }
            }
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }
    Ok(())
}
