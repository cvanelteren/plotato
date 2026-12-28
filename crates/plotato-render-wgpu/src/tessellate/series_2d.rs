//! 2D raster/field series tessellation: images, geo rasters, quadmesh, contours, quiver.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use plotato_core::{ColorNorm, Interpolation, ScaleKind};
use plotato_geo::InputCrs;
use plotato_layout::Rect;
use plotato_style::{Color, Colormap};

use crate::WgpuError;
use crate::context::GpuContext;
use crate::scene::DrawBatchImage;

use super::{DataMapper2D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax};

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

struct ColormapGridParams<'a> {
    data: &'a [f64],
    nrows: usize,
    ncols: usize,
    tex_w: u32,
    tex_h: u32,
    cmap: &'a Colormap,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &'a ColorNorm,
    eff_alpha: f32,
}

fn build_colormapped_rgba(p: ColormapGridParams<'_>) -> Vec<u8> {
    let (lo, hi) = resolve_vmin_vmax(p.data, p.vmin, p.vmax);
    let tw = p.tex_w as usize;
    let th = p.tex_h as usize;
    let mut rgba = vec![0u8; tw * th * 4];
    for r in 0..th {
        let src_r = if th == p.nrows {
            r
        } else {
            ((r * p.nrows) / th).min(p.nrows - 1)
        };
        let row_base = src_r * p.ncols;
        let out_row = r * tw * 4;
        for c in 0..tw {
            let src_c = if tw == p.ncols {
                c
            } else {
                ((c * p.ncols) / tw).min(p.ncols - 1)
            };
            let val = p.data[row_base + src_c];
            if val.is_finite() {
                let col = p.cmap.sample(p.color_norm.normalize(val, lo, hi));
                let a = (col.a * p.eff_alpha).clamp(0.0, 1.0);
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
            for px in rgba.as_chunks_mut::<4>().0 {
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
        Some(Arc::new(build_colormapped_rgba(ColormapGridParams {
            data,
            nrows,
            ncols,
            tex_w,
            tex_h,
            cmap: &cmap,
            vmin,
            vmax,
            color_norm,
            eff_alpha,
        })))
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
            for px in out.as_chunks_mut::<4>().0 {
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

pub(crate) use plotato_core::render_math::clip_tri_to_band_stack;
