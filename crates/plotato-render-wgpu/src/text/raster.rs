//! Mask rasterization, dilation, rotation, rounded bbox drawing, and alpha blending.

use plotato_style::{Color, MathPrimitive};

#[derive(Clone, Copy)]
pub(super) struct BlendTarget<'a> {
    pub premul: bool,
    pub clip_mask: Option<&'a [u8]>,
}

pub(super) struct PixelSurface<'a> {
    pub pixels: &'a mut [u8],
    pub width: u32,
    pub height: u32,
    pub bgra: bool,
    pub target: BlendTarget<'a>,
}

#[derive(Clone, Copy)]
pub(super) struct InkColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub alpha: f32,
}

impl InkColor {
    pub(super) fn from_color(c: Color, bgra: bool) -> Self {
        let [raw_r, g, raw_b, a8] = c.to_rgba8();
        let (r, b) = if bgra { (raw_b, raw_r) } else { (raw_r, raw_b) };
        Self {
            r,
            g,
            b,
            alpha: a8 as f32 / 255.0,
        }
    }
}

pub(super) struct MaskView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
}

pub(super) struct RoundedBoxGeom {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub radius: f32,
    pub linewidth: f32,
}

pub(super) fn rasterize_math_primitive_into_mask(
    mask: &mut [u8],
    mask_w: usize,
    mask_h: usize,
    ox: i32,
    oy: i32,
    prim: &MathPrimitive,
) {
    let mut plot_cov = |mx: i32, my: i32, cov: f32| {
        if mx < 0 || my < 0 || (mx as usize) >= mask_w || (my as usize) >= mask_h {
            return;
        }
        let v = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
        let idx = (my as usize) * mask_w + (mx as usize);
        if v > mask[idx] {
            mask[idx] = v;
        }
    };

    match prim {
        MathPrimitive::Rule {
            x0,
            y,
            x1,
            thickness,
        } => {
            let lx0 = x0.min(*x1) as f32 - ox as f32;
            let lx1 = x0.max(*x1) as f32 - ox as f32;
            let half_t = (*thickness as f32 * 0.5).max(0.5);
            let ly0 = (*y as f32 - oy as f32) - half_t;
            let ly1 = (*y as f32 - oy as f32) + half_t;
            let ix0 = (lx0.floor() as i32).max(0);
            let ix1 = (lx1.ceil() as i32).min(mask_w as i32 - 1);
            let iy0 = (ly0.floor() as i32).max(0);
            let iy1 = (ly1.ceil() as i32).min(mask_h as i32 - 1);
            for my in iy0..=iy1 {
                let cy0 = (my as f32).max(ly0);
                let cy1 = (my as f32 + 1.0).min(ly1);
                let cov_y = (cy1 - cy0).clamp(0.0, 1.0);
                if cov_y <= 0.0 {
                    continue;
                }
                for mx in ix0..=ix1 {
                    let cx0 = (mx as f32).max(lx0);
                    let cx1 = (mx as f32 + 1.0).min(lx1);
                    let cov_x = (cx1 - cx0).clamp(0.0, 1.0);
                    plot_cov(mx, my, cov_x * cov_y);
                }
            }
        }
        MathPrimitive::Polyline {
            points,
            stroke_width,
        } => {
            let half_w = (*stroke_width as f32 * 0.5).max(0.5);
            let r_pad = half_w + 1.0;
            for seg in points.windows(2) {
                let ax = seg[0].0 as f32 - ox as f32;
                let ay = seg[0].1 as f32 - oy as f32;
                let bx = seg[1].0 as f32 - ox as f32;
                let by = seg[1].1 as f32 - oy as f32;
                let abx = bx - ax;
                let aby = by - ay;
                let ab_len2 = abx * abx + aby * aby;
                let ix0 = (ax.min(bx) - r_pad).floor() as i32;
                let ix1 = (ax.max(bx) + r_pad).ceil() as i32;
                let iy0 = (ay.min(by) - r_pad).floor() as i32;
                let iy1 = (ay.max(by) + r_pad).ceil() as i32;
                for my in iy0.max(0)..=iy1.min(mask_h as i32 - 1) {
                    let py = my as f32 + 0.5;
                    for mx in ix0.max(0)..=ix1.min(mask_w as i32 - 1) {
                        let px = mx as f32 + 0.5;
                        let t = if ab_len2 > 1e-8 {
                            (((px - ax) * abx + (py - ay) * aby) / ab_len2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let dx = px - (ax + t * abx);
                        let dy = py - (ay + t * aby);
                        let dist = (dx * dx + dy * dy).sqrt();
                        let cov = (half_w + 0.5 - dist).clamp(0.0, 1.0);
                        if cov > 0.0 {
                            plot_cov(mx, my, cov);
                        }
                    }
                }
            }
        }
        MathPrimitive::Dot { cx, cy, radius } => {
            let lcx = *cx as f32 - ox as f32;
            let lcy = *cy as f32 - oy as f32;
            let r = (*radius as f32).max(0.6);
            let ix0 = (lcx - r - 1.0).floor() as i32;
            let ix1 = (lcx + r + 1.0).ceil() as i32;
            let iy0 = (lcy - r - 1.0).floor() as i32;
            let iy1 = (lcy + r + 1.0).ceil() as i32;
            for my in iy0.max(0)..=iy1.min(mask_h as i32 - 1) {
                let py = my as f32 + 0.5;
                for mx in ix0.max(0)..=ix1.min(mask_w as i32 - 1) {
                    let px = mx as f32 + 0.5;
                    let dist = ((px - lcx).powi(2) + (py - lcy).powi(2)).sqrt();
                    let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        plot_cov(mx, my, cov);
                    }
                }
            }
        }
    }
}

pub(super) fn dilate_mask(src: &[u8], w: usize, h: usize, radius_px: f32) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    let r_ceil = radius_px.ceil() as i32;
    let r_edge = radius_px + 0.5;
    let mut offsets: Vec<(i32, i32, f32)> = Vec::new();
    for dy in -r_ceil..=r_ceil {
        for dx in -r_ceil..=r_ceil {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if d <= r_edge {
                let weight = (r_edge - d).clamp(0.0, 1.0);
                offsets.push((dx, dy, weight));
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let sc = src[y * w + x];
            if sc == 0 {
                continue;
            }
            let sc_f = sc as f32;
            for &(dx, dy, weight) in &offsets {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let val = (sc_f * weight).round().clamp(0.0, 255.0) as u8;
                    let idx = (ny as usize) * w + (nx as usize);
                    if val > dst[idx] {
                        dst[idx] = val;
                    }
                }
            }
        }
    }
    dst
}

pub(super) fn blit_mask_rot_neg90(
    surface: &mut PixelSurface<'_>,
    mask: MaskView<'_>,
    origin: (i32, i32),
    anchor: (i32, i32),
    ink: InkColor,
) {
    let (ox, oy) = origin;
    let (ax, ay) = anchor;
    for my in 0..mask.height {
        let ly = oy + my as i32;
        let px = ax + ly;
        if px < 0 || px >= surface.width as i32 {
            continue;
        }
        for mx in 0..mask.width {
            let cov = mask.data[my * mask.width + mx];
            if cov == 0 {
                continue;
            }
            let lx = ox + mx as i32;
            let py = ay - lx;
            if py < 0 || py >= surface.height as i32 {
                continue;
            }
            blend_pixel(
                surface,
                px as u32,
                py as u32,
                InkColor {
                    alpha: (cov as f32 / 255.0) * ink.alpha,
                    ..ink
                },
            );
        }
    }
}

pub(super) fn blit_glyph_unrotated(
    surface: &mut PixelSurface<'_>,
    mask: MaskView<'_>,
    dst: (i32, i32),
    ink: InkColor,
) {
    let (dst_x, dst_y) = dst;
    let x_start = (-dst_x).max(0) as usize;
    let y_start = (-dst_y).max(0) as usize;
    let x_end = ((surface.width as i32 - dst_x).max(0) as usize).min(mask.width);
    let y_end = ((surface.height as i32 - dst_y).max(0) as usize).min(mask.height);
    if x_start >= x_end || y_start >= y_end || ink.alpha <= 0.0 {
        return;
    }
    if surface.target.clip_mask.is_none() {
        let buf_w = surface.width as usize;
        let pixels = &mut *surface.pixels;
        let ir = ink.r as f32;
        let ig = ink.g as f32;
        let ib = ink.b as f32;
        let ink_alpha = ink.alpha;
        let opaque_ink = ink_alpha == 1.0;
        let solid_px = [ink.r, ink.g, ink.b, 255];
        let span = x_end - x_start;
        if surface.target.premul {
            for row in y_start..y_end {
                let py = (dst_y + row as i32) as usize;
                let src_slice = &mask.data[row * mask.width + x_start..row * mask.width + x_end];
                let dst_row_base = (py * buf_w + (dst_x + x_start as i32) as usize) * 4;
                let dst_slice = &mut pixels[dst_row_base..dst_row_base + span * 4];
                for (&cov, dst_px) in src_slice.iter().zip(dst_slice.as_chunks_mut::<4>().0) {
                    if cov == 0 {
                        continue;
                    }
                    if cov == 255 && opaque_ink {
                        *dst_px = solid_px;
                        continue;
                    }
                    let sa = ((cov as f32 / 255.0) * ink_alpha).clamp(0.0, 1.0);
                    let inv = 1.0 - sa;
                    let out_r = (ir * sa) + (dst_px[0] as f32 * inv);
                    let out_g = (ig * sa) + (dst_px[1] as f32 * inv);
                    let out_b = (ib * sa) + (dst_px[2] as f32 * inv);
                    let out_a = 255.0 * sa + (dst_px[3] as f32 * inv);
                    let a_u8 = out_a.round().clamp(0.0, 255.0) as u8;
                    dst_px[0] = (out_r.round().clamp(0.0, 255.0) as u8).min(a_u8);
                    dst_px[1] = (out_g.round().clamp(0.0, 255.0) as u8).min(a_u8);
                    dst_px[2] = (out_b.round().clamp(0.0, 255.0) as u8).min(a_u8);
                    dst_px[3] = a_u8;
                }
            }
        } else {
            for row in y_start..y_end {
                let py = (dst_y + row as i32) as usize;
                let src_slice = &mask.data[row * mask.width + x_start..row * mask.width + x_end];
                let dst_row_base = (py * buf_w + (dst_x + x_start as i32) as usize) * 4;
                let dst_slice = &mut pixels[dst_row_base..dst_row_base + span * 4];
                for (&cov, dst_px) in src_slice.iter().zip(dst_slice.as_chunks_mut::<4>().0) {
                    if cov == 0 {
                        continue;
                    }
                    if cov == 255 && opaque_ink {
                        *dst_px = solid_px;
                        continue;
                    }
                    let sa = ((cov as f32 / 255.0) * ink_alpha).clamp(0.0, 1.0);
                    let inv = 1.0 - sa;
                    let da_u8 = dst_px[3];
                    if da_u8 == 255 {
                        let out_a = sa + inv;
                        let out_r = ((ir * sa) + (dst_px[0] as f32 * inv)) / out_a;
                        let out_g = ((ig * sa) + (dst_px[1] as f32 * inv)) / out_a;
                        let out_b = ((ib * sa) + (dst_px[2] as f32 * inv)) / out_a;
                        dst_px[0] = out_r.round().clamp(0.0, 255.0) as u8;
                        dst_px[1] = out_g.round().clamp(0.0, 255.0) as u8;
                        dst_px[2] = out_b.round().clamp(0.0, 255.0) as u8;
                        dst_px[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
                    } else {
                        let da = da_u8 as f32 / 255.0;
                        let out_a = sa + da * inv;
                        if out_a <= 1e-6 {
                            continue;
                        }
                        let out_r = ((ir * sa) + (dst_px[0] as f32 * da * inv)) / out_a;
                        let out_g = ((ig * sa) + (dst_px[1] as f32 * da * inv)) / out_a;
                        let out_b = ((ib * sa) + (dst_px[2] as f32 * da * inv)) / out_a;
                        dst_px[0] = out_r.round().clamp(0.0, 255.0) as u8;
                        dst_px[1] = out_g.round().clamp(0.0, 255.0) as u8;
                        dst_px[2] = out_b.round().clamp(0.0, 255.0) as u8;
                        dst_px[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        return;
    }
    for row in y_start..y_end {
        let py = (dst_y + row as i32) as u32;
        let src_off = row * mask.width;
        for col in x_start..x_end {
            let cov = mask.data[src_off + col];
            if cov == 0 {
                continue;
            }
            let px = (dst_x + col as i32) as u32;
            blend_pixel(
                surface,
                px,
                py,
                InkColor {
                    alpha: (cov as f32 / 255.0) * ink.alpha,
                    ..ink
                },
            );
        }
    }
}

pub(super) fn blit_rotated_mask(
    surface: &mut PixelSurface<'_>,
    mask: MaskView<'_>,
    origin: (f32, f32),
    anchor: (f32, f32),
    theta: f32,
    ink: InkColor,
) {
    let (ox, oy) = origin;
    let (anchor_x, anchor_y) = anchor;
    let (sin_t, cos_t) = theta.sin_cos();
    let corners = [
        (ox, oy),
        (ox + mask.width as f32, oy),
        (ox, oy + mask.height as f32),
        (ox + mask.width as f32, oy + mask.height as f32),
    ];
    let mut dmin_x = f32::INFINITY;
    let mut dmin_y = f32::INFINITY;
    let mut dmax_x = f32::NEG_INFINITY;
    let mut dmax_y = f32::NEG_INFINITY;
    for (lx, ly) in corners {
        let px = anchor_x + lx * cos_t - ly * sin_t;
        let py = anchor_y + lx * sin_t + ly * cos_t;
        dmin_x = dmin_x.min(px);
        dmin_y = dmin_y.min(py);
        dmax_x = dmax_x.max(px);
        dmax_y = dmax_y.max(py);
    }

    let x0 = (dmin_x.floor() as i32).max(0);
    let y0 = (dmin_y.floor() as i32).max(0);
    let x1 = (dmax_x.ceil() as i32).min(surface.width as i32 - 1);
    let y1 = (dmax_y.ceil() as i32).min(surface.height as i32 - 1);
    if x0 > x1 || y0 > y1 {
        return;
    }

    for py in y0..=y1 {
        let vy = py as f32 - anchor_y;
        for px in x0..=x1 {
            let vx = px as f32 - anchor_x;
            let lx = vx * cos_t + vy * sin_t - ox;
            let ly = -vx * sin_t + vy * cos_t - oy;
            if lx < -0.5
                || ly < -0.5
                || lx > mask.width as f32 - 0.5
                || ly > mask.height as f32 - 0.5
            {
                continue;
            }
            let cov = sample_mask_bilinear(mask.data, mask.width, mask.height, lx, ly);
            if cov > 0.002 {
                blend_pixel(
                    surface,
                    px as u32,
                    py as u32,
                    InkColor {
                        alpha: cov * ink.alpha,
                        ..ink
                    },
                );
            }
        }
    }
}

#[inline]
fn sample_mask_bilinear(mask: &[u8], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let get = |ix: i32, iy: i32| -> f32 {
        if ix < 0 || iy < 0 || ix >= w as i32 || iy >= h as i32 {
            0.0
        } else {
            mask[iy as usize * w + ix as usize] as f32 / 255.0
        }
    };

    let v00 = get(x0, y0);
    let v10 = get(x0 + 1, y0);
    let v01 = get(x0, y0 + 1);
    let v11 = get(x0 + 1, y0 + 1);

    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

pub(super) fn blit_rounded_bbox(
    surface: &mut PixelSurface<'_>,
    geom: &RoundedBoxGeom,
    facecolor: Color,
    edgecolor: Color,
) {
    let w = geom.x1 - geom.x0;
    let h = geom.y1 - geom.y0;
    if w <= 0.0 || h <= 0.0 || surface.width == 0 || surface.height == 0 {
        return;
    }
    let cx = 0.5 * (geom.x0 + geom.x1);
    let cy = 0.5 * (geom.y0 + geom.y1);
    let hx = 0.5 * w;
    let hy = 0.5 * h;
    let rad = geom.radius.min(hx).min(hy).max(0.0);
    let half_lw = 0.5 * geom.linewidth.max(0.0);
    let margin = half_lw + 1.5;

    let px_min = ((geom.x0 - margin).floor() as i32).max(0) as u32;
    let py_min = ((geom.y0 - margin).floor() as i32).max(0) as u32;
    let px_max = ((geom.x1 + margin).ceil() as i32).min(surface.width as i32 - 1);
    let py_max = ((geom.y1 + margin).ceil() as i32).min(surface.height as i32 - 1);
    if px_max < px_min as i32 || py_max < py_min as i32 {
        return;
    }

    let fill_ink = InkColor::from_color(facecolor, surface.bgra);
    let edge_base = InkColor::from_color(edgecolor, surface.bgra);
    let edge_ink = InkColor {
        alpha: if geom.linewidth > 0.0 {
            edge_base.alpha
        } else {
            0.0
        },
        ..edge_base
    };

    for py in py_min..=(py_max as u32) {
        let dy = (py as f32 + 0.5 - cy).abs() - (hy - rad);
        for px in px_min..=(px_max as u32) {
            let dx = (px as f32 + 0.5 - cx).abs() - (hx - rad);
            let ox = dx.max(0.0);
            let oy = dy.max(0.0);
            let sd = ox.hypot(oy) + dx.max(dy).min(0.0) - rad;

            if fill_ink.alpha > 0.0 {
                let fill_cov = (0.5 - sd).clamp(0.0, 1.0);
                if fill_cov > 0.0 {
                    blend_pixel(
                        surface,
                        px,
                        py,
                        InkColor {
                            alpha: fill_cov * fill_ink.alpha,
                            ..fill_ink
                        },
                    );
                }
            }
            if edge_ink.alpha > 0.0 {
                let edge_dist = sd.abs() - half_lw;
                let edge_cov = (0.5 - edge_dist).clamp(0.0, 1.0);
                if edge_cov > 0.0 {
                    blend_pixel(
                        surface,
                        px,
                        py,
                        InkColor {
                            alpha: edge_cov * edge_ink.alpha,
                            ..edge_ink
                        },
                    );
                }
            }
        }
    }
}

#[inline]
fn blend_pixel(surface: &mut PixelSurface<'_>, px: u32, py: u32, ink: InkColor) {
    let mut sa = ink.alpha.clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    let buf_w = surface.width;
    if let Some(cm) = surface.target.clip_mask {
        let m = cm[(py * buf_w + px) as usize];
        if m == 0 {
            return;
        }
        if m < 255 {
            sa *= m as f32 / 255.0;
        }
    }
    let idx = ((py * buf_w + px) * 4) as usize;
    let pixels = &mut surface.pixels;
    if surface.target.premul {
        let inv = 1.0 - sa;
        let out_r = (ink.r as f32 * sa) + (pixels[idx] as f32 * inv);
        let out_g = (ink.g as f32 * sa) + (pixels[idx + 1] as f32 * inv);
        let out_b = (ink.b as f32 * sa) + (pixels[idx + 2] as f32 * inv);
        let out_a = 255.0 * sa + (pixels[idx + 3] as f32 * inv);
        let a_u8 = out_a.round().clamp(0.0, 255.0) as u8;
        pixels[idx] = (out_r.round().clamp(0.0, 255.0) as u8).min(a_u8);
        pixels[idx + 1] = (out_g.round().clamp(0.0, 255.0) as u8).min(a_u8);
        pixels[idx + 2] = (out_b.round().clamp(0.0, 255.0) as u8).min(a_u8);
        pixels[idx + 3] = a_u8;
        return;
    }
    let dr = pixels[idx] as f32;
    let dg = pixels[idx + 1] as f32;
    let db = pixels[idx + 2] as f32;
    let da = pixels[idx + 3] as f32 / 255.0;

    let inv = 1.0 - sa;
    let out_a = sa + da * inv;
    if out_a <= 1e-6 {
        return;
    }
    let out_r = ((ink.r as f32 * sa) + (dr * da * inv)) / out_a;
    let out_g = ((ink.g as f32 * sa) + (dg * da * inv)) / out_a;
    let out_b = ((ink.b as f32 * sa) + (db * da * inv)) / out_a;

    pixels[idx] = out_r.round().clamp(0.0, 255.0) as u8;
    pixels[idx + 1] = out_g.round().clamp(0.0, 255.0) as u8;
    pixels[idx + 2] = out_b.round().clamp(0.0, 255.0) as u8;
    pixels[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}
