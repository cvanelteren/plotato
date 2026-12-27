//! 2D raster/field series tessellation: images, geo rasters, quadmesh, contours, quiver.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use plotato_core::{
    ColorNorm, ColorbarExtend, FigureSpec, Interpolation, ScaleKind, compute_contours,
};
use plotato_geo::InputCrs;
use plotato_layout::Rect;
use plotato_style::{Color, Colormap, LineStyle};

use crate::WgpuError;
use crate::context::GpuContext;
use crate::scene::DrawBatchImage;

use super::{
    DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax,
};

#[allow(clippy::too_many_arguments)]
fn image_texture_fingerprint(
    data: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    cmap: &Colormap,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    eff_alpha: f32,
    extra_salt: u64,
) -> u64 {
    let mut h = DefaultHasher::new();
    nrows.hash(&mut h);
    ncols.hash(&mut h);
    data.len().hash(&mut h);
    colormap.hash(&mut h);
    cmap.lut.hash(&mut h);
    vmin.map(f64::to_bits).hash(&mut h);
    vmax.map(f64::to_bits).hash(&mut h);
    format!("{color_norm:?}").hash(&mut h);
    eff_alpha.to_bits().hash(&mut h);
    extra_salt.hash(&mut h);
    for &v in data {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

fn geo_raster_metadata_salt(source_crs: Option<InputCrs>, affine: Option<[f64; 6]>) -> u64 {
    let mut h = DefaultHasher::new();
    match source_crs {
        None => 0u8.hash(&mut h),
        Some(crs) => {
            1u8.hash(&mut h);
            crs.hash_into(&mut h);
        }
    }
    match affine {
        None => 0u8.hash(&mut h),
        Some(gt) => {
            1u8.hash(&mut h);
            for v in gt {
                let bits = if v.is_nan() {
                    0x7ff8_0000_0000_0000
                } else if v == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    v.to_bits()
                };
                bits.hash(&mut h);
            }
        }
    }
    h.finish()
}

fn build_colormapped_rgba(
    data: &[f64],
    nrows: usize,
    ncols: usize,
    tex_w: u32,
    tex_h: u32,
    cmap: &Colormap,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    eff_alpha: f32,
) -> Vec<u8> {
    let (lo, hi) = resolve_vmin_vmax(data, vmin, vmax);
    let tw = tex_w as usize;
    let th = tex_h as usize;
    let mut rgba = vec![0u8; tw * th * 4];
    for r in 0..th {
        let src_r = if th == nrows {
            r
        } else {
            ((r * nrows) / th).min(nrows - 1)
        };
        let row_base = src_r * ncols;
        let out_row = r * tw * 4;
        for c in 0..tw {
            let src_c = if tw == ncols {
                c
            } else {
                ((c * ncols) / tw).min(ncols - 1)
            };
            let val = data[row_base + src_c];
            if val.is_finite() {
                let col = cmap.sample(color_norm.normalize(val, lo, hi));
                let a = (col.a * eff_alpha).clamp(0.0, 1.0);
                let idx = out_row + c * 4;
                rgba[idx] = (col.r.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 1] = (col.g.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 2] = (col.b.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 3] = (a * 255.0).round() as u8;
            }
        }
    }
    rgba
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_external_png_overlay(
    sb: &mut SceneBuilder<'_>,
    png_base64: &str,
    target_rect: Rect,
    alpha: f32,
) {
    if png_base64.is_empty() || target_rect.width <= 0.0 || target_rect.height <= 0.0 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let mut h = DefaultHasher::new();
    "ext-png-v1".hash(&mut h);
    png_base64.len().hash(&mut h);
    png_base64.as_bytes().hash(&mut h);
    eff_alpha.to_bits().hash(&mut h);
    let key = h.finish();

    let Some(png_bytes) = decode_base64_std(png_base64) else {
        return;
    };
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let Ok(mut reader) = decoder.read_info() else {
        return;
    };
    let Some(buf_size) = reader.output_buffer_size() else {
        return;
    };
    let mut raw = vec![0u8; buf_size];
    let Ok(info) = reader.next_frame(&mut raw) else {
        return;
    };
    let width = info.width;
    let height = info.height;
    if width == 0 || height == 0 {
        return;
    }
    let is_cached = GpuContext::shared()
        .map(|ctx| ctx.has_cached_image(key, width, height))
        .unwrap_or(false);
    let rgba_pixels = if is_cached {
        None
    } else {
        let pixels = &raw[..info.buffer_size()];
        let npix = (width as usize).saturating_mul(height as usize);
        let mut rgba = vec![0u8; npix * 4];
        match info.color_type {
            png::ColorType::Rgba => {
                rgba.copy_from_slice(&pixels[..npix * 4]);
            }
            png::ColorType::Rgb => {
                for i in 0..npix {
                    rgba[i * 4] = pixels[i * 3];
                    rgba[i * 4 + 1] = pixels[i * 3 + 1];
                    rgba[i * 4 + 2] = pixels[i * 3 + 2];
                    rgba[i * 4 + 3] = 255;
                }
            }
            png::ColorType::GrayscaleAlpha => {
                for i in 0..npix {
                    let g = pixels[i * 2];
                    rgba[i * 4] = g;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = g;
                    rgba[i * 4 + 3] = pixels[i * 2 + 1];
                }
            }
            png::ColorType::Grayscale => {
                for i in 0..npix {
                    let g = pixels[i];
                    rgba[i * 4] = g;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = g;
                    rgba[i * 4 + 3] = 255;
                }
            }
            _ => return,
        }
        if eff_alpha < 0.9999 {
            for px in rgba.chunks_exact_mut(4) {
                px[3] = ((px[3] as f32) * eff_alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
        Some(Arc::new(rgba))
    };

    sb.push_image(DrawBatchImage {
        scissor: Some(target_rect),
        data_axes_id: None,
        rect_pt: target_rect,
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        nearest: false,
        preserve_coverage: false,
        texture_key: key,
        width,
        height,
        rgba_pixels,
    });
}

fn decode_base64_std(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for &b in bytes {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_gpu_image_quad(
    sb: &mut SceneBuilder<'_>,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    flip_x: bool,
    flip_y: bool,
    nearest: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    eff_alpha: f32,
    extra_salt: u64,
    plot_box: Rect,
) -> Result<(), WgpuError> {
    let max_tex_dim = GpuContext::shared()
        .map(|ctx| ctx.device.limits().max_texture_dimension_2d as usize)
        .unwrap_or(4096)
        .min(4096);
    let tex_w = ncols.min(max_tex_dim).max(1) as u32;
    let tex_h = nrows.min(max_tex_dim).max(1) as u32;
    let cmap = resolve_cmap(sb.spec, colormap);
    let key = image_texture_fingerprint(
        data, nrows, ncols, colormap, &cmap, vmin, vmax, color_norm, eff_alpha, extra_salt,
    );
    let is_cached = GpuContext::shared()
        .map(|ctx| ctx.has_cached_image(key, tex_w, tex_h))
        .unwrap_or(false);
    let rgba_pixels = if is_cached {
        None
    } else {
        Some(Arc::new(build_colormapped_rgba(
            data, nrows, ncols, tex_w, tex_h, &cmap, vmin, vmax, color_norm, eff_alpha,
        )))
    };
    let (u0, u1) = if flip_x {
        (1.0_f32, 0.0_f32)
    } else {
        (0.0_f32, 1.0_f32)
    };
    let (v0, v1) = if flip_y {
        (1.0_f32, 0.0_f32)
    } else {
        (0.0_f32, 1.0_f32)
    };
    sb.push_image(DrawBatchImage {
        scissor: Some(plot_box),
        data_axes_id: None,
        rect_pt: Rect::new(rx, ry, rw, rh),
        uv_rect: [u0, v0, u1, v1],
        nearest,
        preserve_coverage: false,
        texture_key: key,
        width: tex_w,
        height: tex_h,
        rgba_pixels,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_image(
    sb: &mut SceneBuilder<'_>,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    extent: Option<[f64; 4]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    origin_lower: bool,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 || nrows.checked_mul(ncols) != Some(data.len()) {
        return Ok(());
    }
    let [xmin, xmax, ymin, ymax] =
        extent.unwrap_or([-0.5, ncols as f64 - 0.5, -0.5, nrows as f64 - 0.5]);

    let Some((cx0, cy0)) = mapper.map_point(xmin, ymin) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(xmax, ymax) else {
        return Ok(());
    };
    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }
    let pb = mapper.plot_box;
    if rx + rw < pb.x || rx > pb.right() || ry + rh < pb.y || ry > pb.bottom() {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    let flip_y = origin_lower ^ (cy0 < cy1);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    emit_gpu_image_quad(
        sb,
        data,
        nrows,
        ncols,
        rx,
        ry,
        rw,
        rh,
        flip_x,
        flip_y,
        matches!(interpolation, Interpolation::Nearest),
        colormap,
        vmin,
        vmax,
        color_norm,
        eff_alpha,
        0,
        pb,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_geo_raster(
    sb: &mut SceneBuilder<'_>,
    values: &[f64],
    src_rgba: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    interpolation: Interpolation,
    alpha: f32,
    source_crs: Option<InputCrs>,
    affine: Option<[f64; 6]>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let Some((cx0, cy0)) = mapper.map_point(x_bounds.0, y_bounds.0) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(x_bounds.1, y_bounds.1) else {
        return Ok(());
    };
    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }
    let pb = mapper.plot_box;
    if rx + rw < pb.x || rx > pb.right() || ry + rh < pb.y || ry > pb.bottom() {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    // GeoRaster row 0 is at y_bounds.1 (top / origin_lower = false).
    let flip_y = cy0 < cy1;
    let nearest = matches!(interpolation, Interpolation::Nearest);
    let meta_salt = geo_raster_metadata_salt(source_crs, affine);

    if let Some(buf) = src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        let max_tex_dim = GpuContext::shared()
            .map(|ctx| ctx.device.limits().max_texture_dimension_2d as usize)
            .unwrap_or(4096)
            .min(4096);
        let tex_w = ncols.min(max_tex_dim).max(1) as u32;
        let tex_h = nrows.min(max_tex_dim).max(1) as u32;

        let mut h = DefaultHasher::new();
        "geo-rgba-v3".hash(&mut h);
        nrows.hash(&mut h);
        ncols.hash(&mut h);
        eff_alpha.to_bits().hash(&mut h);
        meta_salt.hash(&mut h);
        buf.hash(&mut h);
        let key = h.finish();
        let tw = tex_w as usize;
        let th = tex_h as usize;
        let mut out = if tw == ncols && th == nrows {
            buf.to_vec()
        } else {
            crate::cpu_direct::downsample_rgba_coverage(buf, ncols, nrows, tw, th)
        };
        if eff_alpha < 0.9999 {
            for px in out.chunks_exact_mut(4) {
                px[3] = ((px[3] as f32) * eff_alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
        let rgba_pixels = Some(Arc::new(out));
        let (u0, u1) = if flip_x {
            (1.0_f32, 0.0_f32)
        } else {
            (0.0_f32, 1.0_f32)
        };
        let (v0, v1) = if flip_y {
            (1.0_f32, 0.0_f32)
        } else {
            (0.0_f32, 1.0_f32)
        };
        sb.push_image(DrawBatchImage {
            scissor: Some(pb),
            data_axes_id: None,
            rect_pt: Rect::new(rx, ry, rw, rh),
            uv_rect: [u0, v0, u1, v1],
            nearest,
            preserve_coverage: true,
            texture_key: key,
            width: tex_w,
            height: tex_h,
            rgba_pixels,
        });
        return Ok(());
    }

    if nrows.checked_mul(ncols) != Some(values.len()) {
        return Ok(());
    }
    emit_gpu_image_quad(
        sb, values, nrows, ncols, rx, ry, rw, rh, flip_x, flip_y, nearest, colormap, vmin, vmax,
        color_norm, eff_alpha, meta_salt, pb,
    )
}

fn is_uniform_monotonic_edges(edges: &[f64]) -> bool {
    if edges.len() < 2 {
        return false;
    }
    let first = edges[0];
    let last = edges[edges.len() - 1];
    if !first.is_finite() || !last.is_finite() {
        return false;
    }
    let total = last - first;
    if total.abs() <= 1e-12 {
        return false;
    }
    let step = total / (edges.len() - 1) as f64;
    let tol = step.abs() * 1e-3 + 1e-9;
    for (i, &v) in edges.iter().enumerate() {
        let expected = first + (i as f64) * step;
        if !v.is_finite() || (v - expected).abs() > tol {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_quadmesh(
    sb: &mut SceneBuilder<'_>,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 || nrows.checked_mul(ncols) != Some(z.len()) {
        return Ok(());
    }
    let nc1 = ncols + 1;
    let nr1 = nrows + 1;
    let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
    let is_2d = x_edges.len() == nr1 * nc1 && y_edges.len() == nr1 * nc1;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    if is_2d {
        let cmap = resolve_cmap(sb.spec, colormap);
        let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
        for r in 0..nrows {
            let r0 = r * nc1;
            let r1 = (r + 1) * nc1;
            for c in 0..ncols {
                let val = z[r * ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                    mapper.map_point(x_edges[r0 + c], y_edges[r0 + c]),
                    mapper.map_point(x_edges[r0 + c + 1], y_edges[r0 + c + 1]),
                    mapper.map_point(x_edges[r1 + c + 1], y_edges[r1 + c + 1]),
                    mapper.map_point(x_edges[r1 + c], y_edges[r1 + c]),
                ) else {
                    continue;
                };
                let col = color_to_arr(cmap.sample(color_norm.normalize(val, lo, hi)), eff_alpha);
                sb.b2.push_quad(s0, s1, s2, s3, col);
                if let Some(ec) = active_ec {
                    let ecol = color_to_arr(ec, eff_alpha);
                    sb.b2
                        .push_solid_polyline(&[s0, s1, s2, s3, s0], eff_lw, ecol);
                }
            }
        }
        return Ok(());
    }

    // GPU textured-quad fast path for regular linear grids (99% of pcolormesh calls):
    // renders 1000x1000+ grids as 2 triangles with cached RGBA8 GPU texture (~1 ms/frame).
    // `sb.push_image` flushes prior 2D geometry and preserves sequential batch order, so
    // optional cell edges pushed to `sb.b2` right afterward always render strictly on top
    // of the textured quad for ANY grid size (including > 10,000 cells).
    if matches!(mapper.xscale, ScaleKind::Linear)
        && matches!(mapper.yscale, ScaleKind::Linear)
        && is_uniform_monotonic_edges(x_edges)
        && is_uniform_monotonic_edges(y_edges)
        && let (Some((cx0, cy0)), Some((cx1, cy1))) = (
            mapper.map_point(x_edges[0], y_edges[0]),
            mapper.map_point(x_edges[ncols], y_edges[nrows]),
        )
    {
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        let pb = mapper.plot_box;
        if rw > 0.0
            && rh > 0.0
            && rx + rw >= pb.x
            && rx <= pb.right()
            && ry + rh >= pb.y
            && ry <= pb.bottom()
        {
            let flip_x = cx0 > cx1;
            let flip_y = cy0 > cy1;
            emit_gpu_image_quad(
                sb, z, nrows, ncols, rx, ry, rw, rh, flip_x, flip_y, true, colormap, vmin, vmax,
                color_norm, eff_alpha, 0, pb,
            )?;
            if let Some(ec) = active_ec {
                let edge_col = color_to_arr(ec, eff_alpha);
                let xs: Vec<f64> = x_edges.iter().map(|&x| mapper.map_x(x)).collect();
                let ys: Vec<f64> = y_edges.iter().map(|&y| mapper.map_y(y)).collect();
                let b2 = &mut sb.b2;
                if z.iter().all(|v| v.is_finite()) {
                    // O(nrows + ncols) crisp grid lines covering all cells cleanly.
                    for &y in &ys {
                        if y.is_finite() && y >= pb.y - eff_lw && y <= pb.bottom() + eff_lw {
                            b2.push_line_segment(rx, y, rx + rw, y, eff_lw, edge_col);
                        }
                    }
                    for &x in &xs {
                        if x.is_finite() && x >= pb.x - eff_lw && x <= pb.right() + eff_lw {
                            b2.push_line_segment(x, ry, x, ry + rh, eff_lw, edge_col);
                        }
                    }
                } else {
                    for r in 0..nrows {
                        let (cy0, cy1) = (ys[r], ys[r + 1]);
                        if !cy0.is_finite() || !cy1.is_finite() {
                            continue;
                        }
                        let cell_y = cy0.min(cy1);
                        let cell_h = (cy1 - cy0).abs();
                        if cell_h <= 0.0 || cell_y + cell_h < pb.y || cell_y > pb.bottom() {
                            continue;
                        }
                        for c in 0..ncols {
                            if !z[r * ncols + c].is_finite() {
                                continue;
                            }
                            let (cx0, cx1) = (xs[c], xs[c + 1]);
                            if !cx0.is_finite() || !cx1.is_finite() {
                                continue;
                            }
                            let cell_x = cx0.min(cx1);
                            let cell_w = (cx1 - cx0).abs();
                            if cell_w <= 0.0 || cell_x + cell_w < pb.x || cell_x > pb.right() {
                                continue;
                            }
                            b2.push_line_segment(
                                cell_x,
                                cell_y,
                                cell_x + cell_w,
                                cell_y,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x + cell_w,
                                cell_y,
                                cell_x + cell_w,
                                cell_y + cell_h,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x + cell_w,
                                cell_y + cell_h,
                                cell_x,
                                cell_y + cell_h,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x,
                                cell_y + cell_h,
                                cell_x,
                                cell_y,
                                eff_lw,
                                edge_col,
                            );
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    let cmap = resolve_cmap(sb.spec, colormap);
    let b2 = &mut sb.b2;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    // Precompute mapped edge coordinates once (O(nrows + ncols) instead of O(nrows * ncols)),
    // cull to visible rows/cols, and stride oversized grids to screen resolution.
    let xs: Vec<f64> = x_edges.iter().map(|&x| mapper.map_x(x)).collect();
    let ys: Vec<f64> = y_edges.iter().map(|&y| mapper.map_y(y)).collect();
    let pb = mapper.plot_box;

    let mut vis_rows: Vec<usize> = Vec::new();
    for r in 0..nrows {
        let (cy0, cy1) = (ys[r], ys[r + 1]);
        if cy0.is_finite() && cy1.is_finite() {
            let ry = cy0.min(cy1);
            let rh = (cy1 - cy0).abs();
            if ry + rh >= pb.y && ry <= pb.bottom() {
                vis_rows.push(r);
            }
        }
    }
    let mut vis_cols: Vec<usize> = Vec::new();
    for c in 0..ncols {
        let (cx0, cx1) = (xs[c], xs[c + 1]);
        if cx0.is_finite() && cx1.is_finite() {
            let rx = cx0.min(cx1);
            let rw = (cx1 - cx0).abs();
            if rx + rw >= pb.x && rx <= pb.right() {
                vis_cols.push(c);
            }
        }
    }
    if vis_rows.is_empty() || vis_cols.is_empty() {
        return Ok(());
    }

    let max_cols = ((pb.width * 2.0).ceil() as usize).clamp(64, 384);
    let max_rows = ((pb.height * 2.0).ceil() as usize).clamp(64, 384);
    let step_r = (vis_rows.len() / max_rows).max(1);
    let step_c = (vis_cols.len() / max_cols).max(1);

    let mut ri = 0usize;
    while ri < vis_rows.len() {
        let ri_next = (ri + step_r).min(vis_rows.len());
        let r0 = vis_rows[ri];
        let r1 = vis_rows[ri_next - 1] + 1;
        let r_mid = vis_rows[ri + (ri_next - ri) / 2];
        let (cy0, cy1) = (ys[r0], ys[r1]);
        if cy0.is_finite() && cy1.is_finite() {
            let ry = cy0.min(cy1);
            let rh = (cy1 - cy0).abs();
            let mut ci = 0usize;
            while ci < vis_cols.len() {
                let ci_next = (ci + step_c).min(vis_cols.len());
                let c0 = vis_cols[ci];
                let c1 = vis_cols[ci_next - 1] + 1;
                let c_mid = vis_cols[ci + (ci_next - ci) / 2];
                let (cx0, cx1) = (xs[c0], xs[c1]);
                if cx0.is_finite() && cx1.is_finite() {
                    let rx = cx0.min(cx1);
                    let rw = (cx1 - cx0).abs();
                    let val = z[r_mid * ncols + c_mid];
                    if val.is_finite() {
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        b2.push_rect(rx, ry, rw, rh, color_to_arr(col, eff_alpha));
                    }
                }
                ci = ci_next;
            }
        }
        ri = ri_next;
    }

    if let Some(ec) = active_ec {
        let edge_col = color_to_arr(ec, eff_alpha);
        let mut ri = 0usize;
        while ri < vis_rows.len() {
            let ri_next = (ri + step_r).min(vis_rows.len());
            let r0 = vis_rows[ri];
            let r1 = vis_rows[ri_next - 1] + 1;
            let r_mid = vis_rows[ri + (ri_next - ri) / 2];
            let (cy0, cy1) = (ys[r0], ys[r1]);
            if cy0.is_finite() && cy1.is_finite() {
                let ry = cy0.min(cy1);
                let rh = (cy1 - cy0).abs();
                let mut ci = 0usize;
                while ci < vis_cols.len() {
                    let ci_next = (ci + step_c).min(vis_cols.len());
                    let c0 = vis_cols[ci];
                    let c1 = vis_cols[ci_next - 1] + 1;
                    let c_mid = vis_cols[ci + (ci_next - ci) / 2];
                    let (cx0, cx1) = (xs[c0], xs[c1]);
                    if cx0.is_finite() && cx1.is_finite() {
                        let rx = cx0.min(cx1);
                        let rw = (cx1 - cx0).abs();
                        let val = z[r_mid * ncols + c_mid];
                        if val.is_finite() && rw > 0.0 && rh > 0.0 {
                            b2.push_line_segment(rx, ry, rx + rw, ry, eff_lw, edge_col);
                            b2.push_line_segment(rx + rw, ry, rx + rw, ry + rh, eff_lw, edge_col);
                            b2.push_line_segment(rx + rw, ry + rh, rx, ry + rh, eff_lw, edge_col);
                            b2.push_line_segment(rx, ry + rh, rx, ry, eff_lw, edge_col);
                        }
                    }
                    ci = ci_next;
                }
            }
            ri = ri_next;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_mesh_2d(
    sb: &mut SceneBuilder<'_>,
    lons: &[f64],
    lats: &[f64],
    cell_offsets: &[usize],
    values: &[f64],
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if values.is_empty() || cell_offsets.len() != values.len() + 1 || lons.len() != lats.len() {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let cmap = resolve_cmap(sb.spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(values, vmin, vmax);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    for (ci, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let start = cell_offsets[ci];
        let end = cell_offsets[ci + 1];
        if end < start + 3 || end > lons.len() {
            continue;
        }
        let pts: Vec<(f64, f64)> = (start..end)
            .filter_map(|i| mapper.map_point(lons[i], lats[i]))
            .collect();
        if pts.len() < 3 {
            continue;
        }
        let col = color_to_arr(cmap.sample(color_norm.normalize(val, lo, hi)), eff_alpha);
        crate::tessellate_v2::push_polygon_ear_clip(&mut sb.b2, &pts, col);
        if let Some(ec) = active_ec {
            let ecol = color_to_arr(ec, eff_alpha);
            let mut closed = Vec::with_capacity(pts.len() + 1);
            closed.extend_from_slice(&pts);
            closed.push(pts[0]);
            sb.b2.push_solid_polyline(&closed, eff_lw, ecol);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_contour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    linewidth: f64,
    linestyles: Option<&[LineStyle]>,
    alpha: f32,
    fast_lod: bool,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return Ok(());
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> = plotato_core::compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved_levels = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved_levels = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    let pb = mapper.plot_box;
    let max_contour_dim = if fast_lod { 120usize } else { 220usize };
    let step_r = (nrows / max_contour_dim).max(1);
    let step_c = (ncols / max_contour_dim).max(1);
    let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    if *row_idx.last().unwrap_or(&0) != nrows - 1 {
        row_idx.push(nrows - 1);
    }
    let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    if *col_idx.last().unwrap_or(&0) != ncols - 1 {
        col_idx.push(ncols - 1);
    }

    if filled {
        let n_bands = resolved_levels.len().saturating_sub(1);
        if n_bands == 0 {
            return Ok(());
        }
        let first_level = resolved_levels[0];
        let last_level = resolved_levels[n_bands];
        let span_pad = (zmax - zmin)
            .abs()
            .max((last_level - first_level).abs())
            .max(1.0)
            * 1e3
            + 1e6;
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let lo_sentinel = zmin.min(first_level) - span_pad;
        let hi_sentinel = zmax.max(last_level) + span_pad;
        let under_col = color_to_arr(cmap.sample(0.0), alpha);
        let over_col = color_to_arr(cmap.sample(1.0), alpha);
        let has_under = extend_min && zmin < first_level && under_col[3] > 0.0;
        let has_over = extend_max && zmax > last_level && over_col[3] > 0.0;

        let band_colors: Vec<[f32; 4]> = (0..n_bands)
            .map(|b| {
                let mid = 0.5 * (resolved_levels[b] + resolved_levels[b + 1]);
                color_to_arr(cmap.sample(color_norm.normalize(mid, lo, hi)), alpha)
            })
            .collect();

        // Pre-map strided grid points once so inner band-clipping does zero map_point calls
        // and rejects off-screen cells immediately.
        let sr = row_idx.len();
        let sc = col_idx.len();
        let mut mapped_grid: Vec<Option<([f64; 2], f64)>> = Vec::with_capacity(sr * sc);
        for &r in &row_idx {
            for &c in &col_idx {
                let idx = r * ncols + c;
                let v = z[idx];
                let (xv, yv) = if is_1d {
                    (x[c], y[r])
                } else {
                    (x[idx], y[idx])
                };
                if v.is_finite()
                    && let Some((mx, my)) = mapper.map_point(xv, yv)
                {
                    mapped_grid.push(Some(([mx, my], v)));
                } else {
                    mapped_grid.push(None);
                }
            }
        }

        let mut poly_pts = [(0.0_f64, 0.0_f64); 8];
        for r in 0..(sr - 1) {
            for c in 0..(sc - 1) {
                let (Some((p0, v0)), Some((p1, v1)), Some((p2, v2)), Some((p3, v3))) = (
                    mapped_grid[r * sc + c],
                    mapped_grid[r * sc + (c + 1)],
                    mapped_grid[(r + 1) * sc + (c + 1)],
                    mapped_grid[(r + 1) * sc + c],
                ) else {
                    continue;
                };
                // Viewport cull entire cell
                let cmin_x = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
                let cmax_x = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
                let cmin_y = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
                let cmax_y = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
                if cmax_x < pb.x || cmin_x > pb.right() || cmax_y < pb.y || cmin_y > pb.bottom() {
                    continue;
                }
                let tris = [
                    [(p0, v0), (p1, v1), (p2, v2)],
                    [(p0, v0), (p2, v2), (p3, v3)],
                ];
                for tri in &tris {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    if has_under && tmin < first_level {
                        let count =
                            clip_tri_to_band_stack(tri, lo_sentinel, first_level, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], under_col);
                        }
                    }
                    for (b, &col) in band_colors.iter().enumerate() {
                        if col[3] <= 0.0 {
                            continue;
                        }
                        let blo = resolved_levels[b];
                        let bhi = resolved_levels[b + 1];
                        if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let count = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], col);
                        }
                    }
                    if has_over && tmax > last_level {
                        let count =
                            clip_tri_to_band_stack(tri, last_level, hi_sentinel, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], over_col);
                        }
                    }
                }
            }
        }
    } else {
        let contour_levels = if step_r == 1 && step_c == 1 {
            compute_contours(x, y, z, nrows, ncols, &resolved_levels)
        } else {
            let sr = row_idx.len();
            let sc = col_idx.len();
            let mut sz = Vec::with_capacity(sr * sc);
            let (sx, sy) = if is_1d {
                let sx: Vec<f64> = col_idx.iter().map(|&c| x[c]).collect();
                let sy: Vec<f64> = row_idx.iter().map(|&r| y[r]).collect();
                for &r in &row_idx {
                    for &c in &col_idx {
                        sz.push(z[r * ncols + c]);
                    }
                }
                (sx, sy)
            } else {
                let mut sx = Vec::with_capacity(sr * sc);
                let mut sy = Vec::with_capacity(sr * sc);
                for &r in &row_idx {
                    for &c in &col_idx {
                        let idx = r * ncols + c;
                        sx.push(x[idx]);
                        sy.push(y[idx]);
                        sz.push(z[idx]);
                    }
                }
                (sx, sy)
            };
            compute_contours(&sx, &sy, &sz, sr, sc, &resolved_levels)
        };
        let lw = linewidth.max(0.5);
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let custom_ls = linestyles.filter(|v| !v.is_empty());
        let mut run = Vec::new();
        for (level_idx, cl) in contour_levels.into_iter().enumerate() {
            let ls = if let Some(lss) = custom_ls {
                lss[level_idx % lss.len()]
            } else if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            if ls == LineStyle::None {
                continue;
            }
            let col = color_to_arr(cmap.sample(color_norm.normalize(cl.level, lo, hi)), alpha);
            if col[3] <= 0.0 {
                continue;
            }
            for poly in &cl.polylines {
                run.clear();
                for &[px, py] in poly {
                    if let Some(mp) = mapper.map_point(px, py) {
                        run.push(mp);
                    } else if run.len() >= 2 {
                        b2.push_polyline(&run, lw, ls, col);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    b2.push_polyline(&run, lw, ls, col);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn clip_tri_to_band_stack(
    tri: &[([f64; 2], f64); 3],
    blo: f64,
    bhi: f64,
    out: &mut [(f64, f64); 8],
) -> usize {
    let mut tmp1 = [([0.0; 2], 0.0); 8];
    let n1 = clip_poly_halfplane_stack(tri, blo, true, &mut tmp1);
    if n1 < 3 {
        return 0;
    }
    let mut tmp2 = [([0.0; 2], 0.0); 8];
    let n2 = clip_poly_halfplane_stack(&tmp1[..n1], bhi, false, &mut tmp2);
    if n2 < 3 {
        return 0;
    }
    for i in 0..n2 {
        out[i] = (tmp2[i].0[0], tmp2[i].0[1]);
    }
    n2
}

fn clip_poly_halfplane_stack(
    poly: &[([f64; 2], f64)],
    thresh: f64,
    keep_ge: bool,
    out: &mut [([f64; 2], f64); 8],
) -> usize {
    let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
    let intersect = |a: ([f64; 2], f64), b: ([f64; 2], f64)| -> ([f64; 2], f64) {
        let dv = b.1 - a.1;
        let t = if dv.abs() < 1e-18 {
            0.5
        } else {
            ((thresh - a.1) / dv).clamp(0.0, 1.0)
        };
        (
            [
                a.0[0] + t * (b.0[0] - a.0[0]),
                a.0[1] + t * (b.0[1] - a.0[1]),
            ],
            thresh,
        )
    };

    if poly.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev.1);
    for &curr in poly {
        let curr_in = inside(curr.1);
        if curr_in {
            if !prev_in && count < out.len() {
                out[count] = intersect(prev, curr);
                count += 1;
            }
            if count < out.len() {
                out[count] = curr;
                count += 1;
            }
        } else if prev_in && count < out.len() {
            out[count] = intersect(prev, curr);
            count += 1;
        }
        prev = curr;
        prev_in = curr_in;
    }
    count
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_quiver(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    if col[3] <= 0.0 {
        return;
    }

    let mut max_mag = 0.0_f64;
    for i in 0..n {
        if u[i].is_finite() && v[i].is_finite() {
            max_mag = max_mag.max(u[i].hypot(v[i]));
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt = (mapper.plot_box.width.min(mapper.plot_box.height)
        / ((n as f64).sqrt().max(2.0) * 0.90))
        .clamp(14.0, 34.0);
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };
    let lw = if linewidth.is_finite() {
        (linewidth * 0.72).clamp(0.55, 2.2)
    } else {
        0.75
    };
    let eff_hl = if head_length.is_finite() {
        (head_length * 1.12).clamp(2.5, 8.0)
    } else {
        4.5
    };
    let eff_hw = if head_width.is_finite() {
        (head_width * 0.95).clamp(1.8, 6.0)
    } else {
        2.8
    };

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some((ex, ey)) = mapper.map_point(x[i] + u[i] * s, y[i] + v[i] * s) {
                (ex, ey)
            } else {
                continue;
            }
        } else {
            let factor = target_max_pt / max_mag;
            (px + u[i] * factor * sx_dir, py + v[i] * factor * sy_dir)
        };

        let dx = tx - px;
        let dy = ty - py;
        let len = dx.hypot(dy);
        if len < 1e-3 || !len.is_finite() {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let perp_x = -uy;
        let perp_y = ux;

        let hl = eff_hl.min(len * 0.65);
        let hw = 0.5 * eff_hw;
        let sx_end = tx - ux * hl;
        let sy_end = ty - uy * hl;

        b2.push_line_segment(px, py, sx_end, sy_end, lw, col);
        let head = [
            (tx, ty),
            (sx_end + perp_x * hw, sy_end + perp_y * hw),
            (sx_end - perp_x * hw, sy_end - perp_y * hw),
        ];
        b2.push_convex_poly(&head, col);
    }
}
