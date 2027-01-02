//! 2D raster/field series tessellation: images, geo rasters, and quadmesh.

mod quadmesh;

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use plotato_core::{ColorNorm, Interpolation};
use plotato_geo::InputCrs;
use plotato_layout::Rect;
use plotato_style::Colormap;

use crate::WgpuError;
use crate::context::GpuContext;
use crate::scene::DrawBatchImage;

use super::{DataMapper2D, SceneBuilder, resolve_cmap, resolve_vmin_vmax};

pub(super) use quadmesh::tessellate_quadmesh;

fn image_texture_fingerprint(
    data: &[f64],
    dims: (usize, usize),
    colormap: &str,
    cmap: &Colormap,
    range: (Option<f64>, Option<f64>),
    color_norm: &ColorNorm,
    alpha_salt: (f32, u64),
) -> u64 {
    let (nrows, ncols) = dims;
    let (vmin, vmax) = range;
    let (eff_alpha, extra_salt) = alpha_salt;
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
        rotation_deg: 0.0,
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

pub(super) struct GpuImageQuad<'a> {
    pub(super) data: &'a [f64],
    pub(super) nrows: usize,
    pub(super) ncols: usize,
    pub(super) rect: Rect,
    pub(super) flip_x: bool,
    pub(super) flip_y: bool,
    pub(super) nearest: bool,
    pub(super) colormap: &'a str,
    pub(super) vmin: Option<f64>,
    pub(super) vmax: Option<f64>,
    pub(super) color_norm: &'a ColorNorm,
    pub(super) eff_alpha: f32,
    pub(super) extra_salt: u64,
    pub(super) plot_box: Rect,
}

pub(super) fn emit_gpu_image_quad(
    sb: &mut SceneBuilder<'_>,
    quad: &GpuImageQuad<'_>,
) -> Result<(), WgpuError> {
    let GpuImageQuad {
        data,
        nrows,
        ncols,
        rect,
        flip_x,
        flip_y,
        nearest,
        colormap,
        vmin,
        vmax,
        color_norm,
        eff_alpha,
        extra_salt,
        plot_box,
    } = *quad;
    let max_tex_dim = GpuContext::shared()
        .map(|ctx| ctx.device.limits().max_texture_dimension_2d as usize)
        .unwrap_or(4096)
        .min(4096);
    let tex_w = ncols.min(max_tex_dim).max(1) as u32;
    let tex_h = nrows.min(max_tex_dim).max(1) as u32;
    let cmap = resolve_cmap(sb.spec, colormap);
    let key = image_texture_fingerprint(
        data,
        (nrows, ncols),
        colormap,
        &cmap,
        (vmin, vmax),
        color_norm,
        (eff_alpha, extra_salt),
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
        rect_pt: rect,
        uv_rect: [u0, v0, u1, v1],
        nearest,
        preserve_coverage: false,
        texture_key: key,
        width: tex_w,
        height: tex_h,
        rgba_pixels,
        rotation_deg: 0.0,
    });
    Ok(())
}

pub(super) fn tessellate_image(
    sb: &mut SceneBuilder<'_>,
    mark: &plotato_core::marks::ImageMark<'_>,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let plotato_core::marks::ImageMark {
        data,
        nrows,
        ncols,
        extent,
        colormap,
        vmin,
        vmax,
        origin_lower,
        interpolation,
        alpha,
    } = *mark;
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
        &GpuImageQuad {
            data,
            nrows,
            ncols,
            rect: Rect::new(rx, ry, rw, rh),
            flip_x,
            flip_y,
            nearest: matches!(interpolation, Interpolation::Nearest),
            colormap,
            vmin,
            vmax,
            color_norm,
            eff_alpha,
            extra_salt: 0,
            plot_box: pb,
        },
    )
}

pub(crate) struct GeoRasterInput<'a> {
    pub(crate) values: &'a [f64],
    pub(crate) src_rgba: Option<&'a [u8]>,
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    pub(crate) x_bounds: (f64, f64),
    pub(crate) y_bounds: (f64, f64),
    pub(crate) colormap: &'a str,
    pub(crate) vmin: Option<f64>,
    pub(crate) vmax: Option<f64>,
    pub(crate) color_norm: &'a ColorNorm,
    pub(crate) interpolation: Interpolation,
    pub(crate) alpha: f32,
    pub(crate) source_crs: Option<InputCrs>,
    pub(crate) affine: Option<[f64; 6]>,
}

pub(crate) fn tessellate_geo_raster(
    sb: &mut SceneBuilder<'_>,
    input: &GeoRasterInput<'_>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let GeoRasterInput {
        values,
        src_rgba,
        nrows,
        ncols,
        x_bounds,
        y_bounds,
        colormap,
        vmin,
        vmax,
        color_norm,
        interpolation,
        alpha,
        source_crs,
        affine,
    } = *input;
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
            rotation_deg: 0.0,
        });
        return Ok(());
    }

    if nrows.checked_mul(ncols) != Some(values.len()) {
        return Ok(());
    }
    emit_gpu_image_quad(
        sb,
        &GpuImageQuad {
            data: values,
            nrows,
            ncols,
            rect: Rect::new(rx, ry, rw, rh),
            flip_x,
            flip_y,
            nearest,
            colormap,
            vmin,
            vmax,
            color_norm,
            eff_alpha,
            extra_salt: meta_salt,
            plot_box: pb,
        },
    )
}
