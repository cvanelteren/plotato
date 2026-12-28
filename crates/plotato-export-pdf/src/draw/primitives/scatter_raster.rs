//! Dense scatter rasterizer for high-point-count PDF scatter layers.

use super::super::prelude::*;
use crate::fast_pack::{PdfImagePlacement, draw_rgb_alpha_image_fast};

/// Above this point count, scatter layers are rasterized at high DPI inside the PDF while all
/// axes, spines, ticks, labels, legends, and colorbars stay 100% lossless vector — eliminating
/// multi-megabyte PDF path streams and keeping 50k+ scatter export in line with SVG/WGPU.
pub(in super::super) const PDF_SCATTER_RASTER_THRESHOLD: usize = 3_000;

/// Exact fast rounding division by 255 (`(x + 127) / 255`) for all `x <= 65_025`.
#[inline(always)]
fn div255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

#[inline(always)]
pub(super) fn pack_rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_ne_bytes([r, g, b, a])
}

#[inline(always)]
pub(super) fn blend_premul_pixel(dst: &mut u32, sr: u32, sg: u32, sb: u32, sa: u32, cov: u32) {
    let a = div255_round(sa * cov);
    if a == 0 {
        return;
    }
    if a >= 255 {
        *dst = pack_rgba(sr as u8, sg as u8, sb as u8, 255);
        return;
    }
    let [dr, dg, db, da] = dst.to_ne_bytes();
    let inv = 255 - a;
    let or = div255_round(sr * a + dr as u32 * inv) as u8;
    let og = div255_round(sg * a + dg as u32 * inv) as u8;
    let ob = div255_round(sb * a + db as u32 * inv) as u8;
    let oa = (a + div255_round(da as u32 * inv)).min(255) as u8;
    *dst = pack_rgba(or, og, ob, oa);
}

#[inline]
fn rasterize_opaque_circle_spans(
    buf: &mut [u32],
    w: usize,
    bounds: [usize; 4],
    center: [f32; 2],
    radii: [f32; 3],
    rgb: [u32; 3],
) {
    let [x0, x1, y0, y1] = bounds;
    let [px, py] = center;
    let [r_out, r_in_sq, r_out_sq] = radii;
    let [fr, fg, fb] = rgb;
    let solid = pack_rgba(fr as u8, fg as u8, fb as u8, 255);
    for iy in y0..=y1 {
        let dy = (iy as f32 + 0.5) - py;
        let dy2 = dy * dy;
        if dy2 > r_out_sq {
            continue;
        }
        let dx_out = (r_out_sq - dy2).sqrt();
        let row_x0 = ((px - dx_out - 0.5).floor() as isize).max(x0 as isize) as usize;
        let row_x1 = ((px + dx_out - 0.5).ceil() as isize).min(x1 as isize);
        if row_x1 < row_x0 as isize {
            continue;
        }
        let row_x1 = row_x1 as usize;
        let row_slice = &mut buf[iy * w..(iy + 1) * w];
        if dy2 < r_in_sq {
            let dx_in = (r_in_sq - dy2).sqrt();
            let in_x0 = ((px - dx_in - 0.5).ceil() as isize)
                .clamp(row_x0 as isize, row_x1 as isize + 1) as usize;
            let in_x1 =
                ((px + dx_in - 0.5).floor() as isize).clamp(row_x0 as isize - 1, row_x1 as isize);
            let paint_fringe = |row: &mut [u32], start: usize, end: usize| {
                for (ix, cell) in row[start..end].iter_mut().enumerate() {
                    let dx = ((start + ix) as f32 + 0.5) - px;
                    let d2 = dx * dx + dy2;
                    if d2 <= r_out_sq {
                        if d2 <= r_in_sq {
                            *cell = solid;
                        } else {
                            let cov = ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                            blend_premul_pixel(cell, fr, fg, fb, 255, cov);
                        }
                    }
                }
            };
            paint_fringe(row_slice, row_x0, in_x0);
            if in_x1 >= in_x0 as isize {
                let in_x1_u = in_x1 as usize;
                row_slice[in_x0..=in_x1_u].fill(solid);
                paint_fringe(row_slice, in_x1_u + 1, row_x1 + 1);
            } else {
                paint_fringe(row_slice, in_x0, row_x1 + 1);
            }
        } else {
            for (ix, cell) in row_slice[row_x0..=row_x1].iter_mut().enumerate() {
                let dx = ((row_x0 + ix) as f32 + 0.5) - px;
                let d2 = dx * dx + dy2;
                if d2 <= r_out_sq {
                    let cov = ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                    blend_premul_pixel(cell, fr, fg, fb, 255, cov);
                }
            }
        }
    }
}

/// Rasterize dense scatter markers into a crisp 240 DPI RGBA layer and embed inside `plot_box`.
pub(in super::super) fn rasterize_dense_scatter_to_pdf<I>(
    surface: &mut Surface<'_>,
    plot_box: Rect,
    shape: MarkerShape,
    edge: Option<(Color, f64)>,
    points: I,
) where
    I: IntoIterator<Item = (f64, f64, f64, [u8; 4])>,
{
    if shape == MarkerShape::None || plot_box.width <= 0.0 || plot_box.height <= 0.0 {
        return;
    }
    let scale = (240.0 / 72.0_f64).min(1536.0 / plot_box.width.max(plot_box.height).max(1.0));
    let w = (plot_box.width * scale).ceil().clamp(1.0, 2048.0) as usize;
    let h = (plot_box.height * scale).ceil().clamp(1.0, 2048.0) as usize;
    let sx = w as f64 / plot_box.width;
    let sy = h as f64 / plot_box.height;
    let s_avg = 0.5 * (sx + sy);

    let mut buf = vec![0_u32; w * h];
    let edge_rgba = edge.map(|(ec, ew)| {
        let [er, eg, eb, ea] = ec.to_rgba8();
        let ew_px = if ew > 0.0 {
            (ew * s_avg).max(0.75) as f32
        } else {
            0.0
        };
        (er as u32, eg as u32, eb as u32, ea as u32, ew_px)
    });
    let edge_pad = edge_rgba.map(|e| e.4).unwrap_or(0.0);

    let mut any_drawn = false;

    for (cx, cy, r_pt, [fr8, fg8, fb8, fa8]) in points {
        if fa8 == 0 && edge_rgba.is_none() {
            continue;
        }
        let px = ((cx - plot_box.x) * sx) as f32;
        let py = ((cy - plot_box.y) * sy) as f32;
        let rp = (r_pt * s_avg).max(0.5) as f32;
        let min_stroke_half = 0.5 * (rp * 0.45).max((0.8 * s_avg) as f32);
        let pad = rp.max(min_stroke_half) + edge_pad + 1.5;

        let x0 = ((px - pad).floor() as isize).max(0) as usize;
        let x1 = ((px + pad).ceil() as isize).min((w - 1) as isize);
        let y0 = ((py - pad).floor() as isize).max(0) as usize;
        let y1 = ((py + pad).ceil() as isize).min((h - 1) as isize);
        if x1 < x0 as isize || y1 < y0 as isize {
            continue;
        }
        let x1 = x1 as usize;
        let y1 = y1 as usize;
        any_drawn = true;

        let fr = fr8 as u32;
        let fg = fg8 as u32;
        let fb = fb8 as u32;
        let fa = fa8 as u32;

        match shape {
            MarkerShape::Circle
            | MarkerShape::Hexagon
            | MarkerShape::Star
            | MarkerShape::Pentagon
            | MarkerShape::Octagon => {
                let r_in = (rp - 0.5).max(0.0);
                let r_out = rp + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                if edge_rgba.is_none() && fa == 255 {
                    rasterize_opaque_circle_spans(
                        &mut buf,
                        w,
                        [x0, x1, y0, y1],
                        [px, py],
                        [r_out, r_in_sq, r_out_sq],
                        [fr, fg, fb],
                    );
                } else {
                    let edge_in_sq = edge_rgba.map(|e| {
                        let ein = (rp - e.4).max(0.0);
                        ein * ein
                    });
                    for iy in y0..=y1 {
                        let dy = (iy as f32 + 0.5) - py;
                        let dy2 = dy * dy;
                        if dy2 > r_out_sq {
                            continue;
                        }
                        let row = &mut buf[iy * w + x0..=iy * w + x1];
                        for (off, cell) in row.iter_mut().enumerate() {
                            let dx = ((x0 + off) as f32 + 0.5) - px;
                            let d2 = dx * dx + dy2;
                            if d2 > r_out_sq {
                                continue;
                            }
                            let cov = if d2 <= r_in_sq {
                                255
                            } else {
                                ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                            };
                            if let (Some((er, eg, eb, ea, _)), Some(ein_sq)) =
                                (edge_rgba, edge_in_sq)
                                && d2 >= ein_sq
                            {
                                blend_premul_pixel(cell, er, eg, eb, ea, cov);
                            } else {
                                blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                            }
                        }
                    }
                }
            }
            MarkerShape::Square => {
                let r_out = rp + 0.5;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    if dy > r_out {
                        continue;
                    }
                    let cov_y = (r_out - dy).clamp(0.0, 1.0);
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = (((x0 + off) as f32 + 0.5) - px).abs();
                        if dx > r_out {
                            continue;
                        }
                        let cov = (cov_y.min((r_out - dx).clamp(0.0, 1.0)) * 255.0 + 0.5) as u32;
                        blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Diamond => {
                let r_out = rp + 0.7;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = (((x0 + off) as f32 + 0.5) - px).abs();
                        let d = dx + dy;
                        if d > r_out {
                            continue;
                        }
                        let cov = ((r_out - d).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::TriangleUp | MarkerShape::TriangleDown => {
                let flip = if shape == MarkerShape::TriangleDown {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py) * flip;
                    if dy < -rp || dy > 0.5 * rp {
                        continue;
                    }
                    let half_w = (dy + rp) * 0.577_350_3;
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = (((x0 + off) as f32 + 0.5) - px).abs();
                        if dx > half_w + 0.5 {
                            continue;
                        }
                        let cov = ((half_w + 0.5 - dx).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Plus | MarkerShape::Cross => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let half_t = edge_rgba
                    .map(|e| 0.5 * e.4)
                    .unwrap_or((0.55 * s_avg) as f32)
                    .max(0.6);
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = ((x0 + off) as f32 + 0.5) - px;
                        let hit = if shape == MarkerShape::Plus {
                            (dx.abs() <= rp && dy.abs() <= half_t)
                                || (dy.abs() <= rp && dx.abs() <= half_t)
                        } else {
                            let u = (dx + dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let v = (dx - dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let d = rp * 0.95;
                            (u.abs() <= d && v.abs() <= half_t)
                                || (v.abs() <= d && u.abs() <= half_t)
                        };
                        if hit {
                            blend_premul_pixel(cell, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::HLine | MarkerShape::VLine => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let edge_w_px = edge_rgba.map(|e| e.4).unwrap_or(0.0);
                let stroke_w_px = (rp * 0.45).max(edge_w_px).max((0.8 * s_avg) as f32);
                let half_t = 0.5 * stroke_w_px;
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = ((x0 + off) as f32 + 0.5) - px;
                        let hit = if shape == MarkerShape::HLine {
                            dx.abs() <= rp && dy.abs() <= half_t
                        } else {
                            dy.abs() <= rp && dx.abs() <= half_t
                        };
                        if hit {
                            blend_premul_pixel(cell, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::HalfCircleLeft => {
                let r_in = (rp - 0.5).max(0.0);
                let r_out = rp + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                let edge_in = edge_rgba.map(|e| (rp - e.4).max(0.0));
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = ((x0 + off) as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        if let (Some((er, eg, eb, ea, _)), Some(ein)) = (edge_rgba, edge_in)
                            && d2 >= ein * ein
                        {
                            blend_premul_pixel(cell, er, eg, eb, ea, cov);
                        } else if dx <= 0.0 {
                            blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                        }
                    }
                }
            }
            MarkerShape::TriangleLeft | MarkerShape::TriangleRight => {
                let flip = if shape == MarkerShape::TriangleLeft {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = (((x0 + off) as f32 + 0.5) - px) * flip;
                        if dx < -0.5 * rp || dx > rp {
                            continue;
                        }
                        let half_h = (rp - dx) * 0.577_350_3;
                        if dy > half_h + 0.5 {
                            continue;
                        }
                        let cov = ((half_h + 0.5 - dy).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::XFilled | MarkerShape::PlusFilled => {
                let half_t = if shape == MarkerShape::PlusFilled {
                    rp / 3.0
                } else {
                    rp * 0.353_553_4
                };
                let ew = edge_rgba.map(|e| e.4).unwrap_or(0.0);
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = ((x0 + off) as f32 + 0.5) - px;
                        let (ax, ay) = if shape == MarkerShape::PlusFilled {
                            (dx.abs(), dy.abs())
                        } else {
                            let u = (dx + dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let v = (dx - dy) * std::f32::consts::FRAC_1_SQRT_2;
                            (u.abs(), v.abs())
                        };
                        let in_shape = (ax <= rp && ay <= half_t) || (ay <= rp && ax <= half_t);
                        if !in_shape {
                            continue;
                        }
                        let on_edge = ew > 0.0
                            && !((ax <= (rp - ew).max(0.0) && ay <= (half_t - ew).max(0.0))
                                || (ay <= (rp - ew).max(0.0) && ax <= (half_t - ew).max(0.0)));
                        if let Some((er, eg, eb, ea, _)) = edge_rgba
                            && on_edge
                        {
                            blend_premul_pixel(cell, er, eg, eb, ea, 255);
                        } else {
                            blend_premul_pixel(cell, fr, fg, fb, fa, 255);
                        }
                    }
                }
            }
            MarkerShape::Point => {
                let rp_sm = (rp * 0.45).max(0.5);
                let r_in = (rp_sm - 0.5).max(0.0);
                let r_out = rp_sm + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = ((x0 + off) as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Pixel => {
                let r_out = (rp * 0.35).max(0.5) + 0.5;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    if dy > r_out {
                        continue;
                    }
                    let cov_y = (r_out - dy).clamp(0.0, 1.0);
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = (((x0 + off) as f32 + 0.5) - px).abs();
                        if dx > r_out {
                            continue;
                        }
                        let cov = (cov_y.min((r_out - dx).clamp(0.0, 1.0)) * 255.0 + 0.5) as u32;
                        blend_premul_pixel(cell, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::TriDown
            | MarkerShape::TriUp
            | MarkerShape::TriLeft
            | MarkerShape::TriRight => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let half_t = edge_rgba
                    .map(|e| 0.5 * e.4)
                    .unwrap_or((0.55 * s_avg) as f32)
                    .max(0.6);
                let s = rp * 0.866_025_4;
                let h_tri = rp * 0.5;
                let prongs: [(f32, f32); 3] = match shape {
                    MarkerShape::TriDown => [(0.0, rp), (s, -h_tri), (-s, -h_tri)],
                    MarkerShape::TriUp => [(0.0, -rp), (s, h_tri), (-s, h_tri)],
                    MarkerShape::TriLeft => [(-rp, 0.0), (h_tri, -s), (h_tri, s)],
                    MarkerShape::TriRight => [(rp, 0.0), (-h_tri, -s), (-h_tri, s)],
                    _ => unreachable!(),
                };
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = &mut buf[iy * w + x0..=iy * w + x1];
                    for (off, cell) in row.iter_mut().enumerate() {
                        let dx = ((x0 + off) as f32 + 0.5) - px;
                        let hit = prongs.iter().any(|&(vx, vy)| {
                            let len2 = (vx * vx + vy * vy).max(1e-6);
                            let t = ((dx * vx + dy * vy) / len2).clamp(0.0, 1.0);
                            let ex = dx - t * vx;
                            let ey = dy - t * vy;
                            ex * ex + ey * ey <= half_t * half_t
                        });
                        if hit {
                            blend_premul_pixel(cell, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::None => {}
        }
    }

    if !any_drawn {
        return;
    }

    // Un-premultiply fringe pixels and split into straight RGB8 + Alpha8 on the exact full
    // `w x h` grid aligned to `plot_box` for zero-drift PDF image resampling.
    let n_full = w * h;
    let mut rgb = Vec::with_capacity(n_full * 3);
    let mut alpha = Vec::with_capacity(n_full);
    let mut has_transparency = false;

    for &px in &buf {
        if px == 0 {
            rgb.extend_from_slice(&[0, 0, 0]);
            alpha.push(0);
            has_transparency = true;
            continue;
        }
        let [r, g, b, a] = px.to_ne_bytes();
        if a == 255 {
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
            alpha.push(255);
        } else if a == 0 {
            rgb.extend_from_slice(&[0, 0, 0]);
            alpha.push(0);
            has_transparency = true;
        } else {
            let a32 = a as u32;
            let half = a32 >> 1;
            rgb.push(((r as u32 * 255 + half) / a32).min(255) as u8);
            rgb.push(((g as u32 * 255 + half) / a32).min(255) as u8);
            rgb.push(((b as u32 * 255 + half) / a32).min(255) as u8);
            alpha.push(a);
            has_transparency = true;
        }
    }

    if let Some(dest_size) = Size::from_wh(plot_box.width as f32, plot_box.height as f32) {
        let _ = draw_rgb_alpha_image_fast(
            surface,
            rgb,
            has_transparency.then_some(alpha),
            PdfImagePlacement {
                width: w as u32,
                height: h as u32,
                interpolate: false,
                dest_xy: [plot_box.x as f32, plot_box.y as f32],
                dest_size,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::div255_round;

    #[test]
    fn div255_round_matches_exact_division_over_full_u8_product_domain() {
        for x in 0..=65_025_u32 {
            assert_eq!(div255_round(x), (x + 127) / 255, "mismatch at x={x}");
        }
    }
}
