//! L2-cache-friendly horizontal strip + 8x8 subpixel circle stamp rasterizer for dense PDF scatter.
//!
//! For high-point-count constant-radius circle scatter (`n > 3,000`, `rp <= 16 px`, no edge stroke),
//! precomputing an 8x8 subpixel coverage stamp table eliminates all per-circle `sqrt()` and
//! floating-point span calculations, while horizontal 64-row strip bucketing keeps the active
//! pixel buffer resident in L2 cache and preserves exact forward painter's order.

use super::super::prelude::*;
use super::scatter_raster::{blend_premul_pixel, pack_rgba};
use crate::fast_pack::{PdfImagePlacement, draw_rgb_alpha_image_fast};

const SUB_GRID: usize = 16;
const STRIP_H: usize = 64;
pub(in super::super) const MAX_STAMP_RADIUS_PX: f32 = 16.0;

#[derive(Clone, Copy)]
struct StampRow {
    y_off: u8,
    x_start: u8,
    solid_start: u8,
    solid_end: u8,
    x_end: u8,
    cov_offset: u32,
}

struct StampSlice {
    row_start: usize,
    row_end: usize,
}

struct CircleStampTable {
    pad_i: usize,
    side: usize,
    stamps: Vec<StampSlice>,
    rows: Vec<StampRow>,
    covs: Vec<u8>,
}

impl CircleStampTable {
    fn build(rp: f32) -> Self {
        let r_in = (rp - 0.5).max(0.0);
        let r_out = rp + 0.5;
        let r_in_sq = r_in * r_in;
        let r_out_sq = r_out * r_out;
        let pad_i = (r_out + 1.0).ceil() as usize;
        let side = 2 * pad_i + 2;

        let mut stamps = Vec::with_capacity(SUB_GRID * SUB_GRID);
        let mut rows = Vec::with_capacity(SUB_GRID * SUB_GRID * side);
        let mut covs = Vec::with_capacity(SUB_GRID * SUB_GRID * side * side);

        let mut row_cov = vec![0_u8; side];
        for sy in 0..SUB_GRID {
            let fy = (sy as f32 + 0.5) / (SUB_GRID as f32);
            let cy = pad_i as f32 + fy;
            for sx in 0..SUB_GRID {
                let fx = (sx as f32 + 0.5) / (SUB_GRID as f32);
                let cx = pad_i as f32 + fx;
                let row_start = rows.len();

                for ry in 0..side {
                    let dy = (ry as f32 + 0.5) - cy;
                    let dy2 = dy * dy;
                    if dy2 > r_out_sq {
                        continue;
                    }
                    let mut x_start = side;
                    let mut x_end = 0usize;
                    let mut solid_start = side;
                    let mut solid_end = 0usize;
                    for (rx, slot) in row_cov.iter_mut().enumerate() {
                        let dx = (rx as f32 + 0.5) - cx;
                        let d2 = dx * dx + dy2;
                        let cov = if d2 > r_out_sq {
                            0
                        } else if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                        };
                        *slot = cov;
                        if cov > 0 {
                            if rx < x_start {
                                x_start = rx;
                            }
                            x_end = rx + 1;
                            if cov == 255 {
                                if rx < solid_start {
                                    solid_start = rx;
                                }
                                solid_end = rx + 1;
                            }
                        }
                    }
                    if x_start >= x_end {
                        continue;
                    }
                    if solid_start >= solid_end {
                        solid_start = x_end;
                        solid_end = x_end;
                    }
                    let cov_offset = covs.len() as u32;
                    covs.extend_from_slice(&row_cov[x_start..x_end]);
                    rows.push(StampRow {
                        y_off: ry as u8,
                        x_start: x_start as u8,
                        solid_start: solid_start as u8,
                        solid_end: solid_end as u8,
                        x_end: x_end as u8,
                        cov_offset,
                    });
                }

                stamps.push(StampSlice {
                    row_start,
                    row_end: rows.len(),
                });
            }
        }

        Self {
            pad_i,
            side,
            stamps,
            rows,
            covs,
        }
    }
}

#[derive(Clone, Copy)]
struct ProjectedDot {
    ix: i32,
    iy: i32,
    stamp_idx: u16,
    rgba: [u8; 4],
}

#[inline]
fn blit_stamp_unclipped(
    strip_buf: &mut [u32],
    crop_w: usize,
    ox: usize,
    oy_rel: usize,
    table: &CircleStampTable,
    slice: &StampSlice,
    rgba: [u8; 4],
) {
    let [fr8, fg8, fb8, fa8] = rgba;
    let fr = fr8 as u32;
    let fg = fg8 as u32;
    let fb = fb8 as u32;
    let fa = fa8 as u32;
    if fa == 255 {
        let solid = pack_rgba(fr8, fg8, fb8, 255);
        for row in &table.rows[slice.row_start..slice.row_end] {
            let dst_base = (oy_rel + row.y_off as usize) * crop_w + ox;
            let xs = row.x_start as usize;
            let ss = row.solid_start as usize;
            let se = row.solid_end as usize;
            let xe = row.x_end as usize;
            let covs = &table.covs[row.cov_offset as usize..row.cov_offset as usize + (xe - xs)];
            let dst = &mut strip_buf[dst_base..dst_base + xe];
            for rx in xs..ss {
                blend_premul_pixel(&mut dst[rx], fr, fg, fb, 255, covs[rx - xs] as u32);
            }
            if se > ss {
                dst[ss..se].fill(solid);
            }
            for rx in se..xe {
                blend_premul_pixel(&mut dst[rx], fr, fg, fb, 255, covs[rx - xs] as u32);
            }
        }
    } else {
        for row in &table.rows[slice.row_start..slice.row_end] {
            let dst_base = (oy_rel + row.y_off as usize) * crop_w + ox;
            let xs = row.x_start as usize;
            let xe = row.x_end as usize;
            let covs = &table.covs[row.cov_offset as usize..row.cov_offset as usize + (xe - xs)];
            let dst = &mut strip_buf[dst_base..dst_base + xe];
            for rx in xs..xe {
                blend_premul_pixel(&mut dst[rx], fr, fg, fb, fa, covs[rx - xs] as u32);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ClippedBlitRect {
    crop_w: usize,
    strip_h: usize,
    ox: isize,
    oy_rel: isize,
}

#[inline]
fn blit_stamp_clipped(
    strip_buf: &mut [u32],
    rect: ClippedBlitRect,
    table: &CircleStampTable,
    slice: &StampSlice,
    rgba: [u8; 4],
) {
    let ClippedBlitRect {
        crop_w,
        strip_h,
        ox,
        oy_rel,
    } = rect;
    let [fr8, fg8, fb8, fa8] = rgba;
    let fr = fr8 as u32;
    let fg = fg8 as u32;
    let fb = fb8 as u32;
    let fa = fa8 as u32;
    let solid = pack_rgba(fr8, fg8, fb8, 255);
    for row in &table.rows[slice.row_start..slice.row_end] {
        let dy = oy_rel + row.y_off as isize;
        if dy < 0 || dy >= strip_h as isize {
            continue;
        }
        let dst_row = &mut strip_buf[(dy as usize) * crop_w..(dy as usize + 1) * crop_w];
        let xs = row.x_start as usize;
        let xe = row.x_end as usize;
        let covs = &table.covs[row.cov_offset as usize..row.cov_offset as usize + (xe - xs)];
        let rx_lo = (-ox).max(xs as isize) as usize;
        let rx_hi = ((crop_w as isize) - ox).min(xe as isize);
        if rx_hi <= rx_lo as isize {
            continue;
        }
        let rx_hi = rx_hi as usize;
        for rx in rx_lo..rx_hi {
            let cov = covs[rx - xs] as u32;
            let dx = (ox + rx as isize) as usize;
            if fa == 255 && cov == 255 {
                dst_row[dx] = solid;
            } else {
                blend_premul_pixel(&mut dst_row[dx], fr, fg, fb, fa, cov);
            }
        }
    }
}

/// Fast-path rasterizer for constant-radius edgeless dense circle scatter.
pub(in super::super) fn rasterize_const_circle_scatter_fast<I>(
    surface: &mut Surface<'_>,
    plot_box: Rect,
    const_r_pt: f64,
    points: I,
) where
    I: IntoIterator<Item = (f64, f64, [u8; 4])>,
{
    let scale = (240.0 / 72.0_f64).min(1536.0 / plot_box.width.max(plot_box.height).max(1.0));
    let w = (plot_box.width * scale).ceil().clamp(1.0, 2048.0) as usize;
    let h = (plot_box.height * scale).ceil().clamp(1.0, 2048.0) as usize;
    let sx = w as f64 / plot_box.width;
    let sy = h as f64 / plot_box.height;
    let s_avg = 0.5 * (sx + sy);
    let rp = (const_r_pt * s_avg).max(0.5) as f32;

    let table = CircleStampTable::build(rp);
    let pad_i = table.pad_i as isize;
    let side = table.side;
    let pad_f = (rp + 1.5).ceil();

    let iter = points.into_iter();
    let (lower_hint, _) = iter.size_hint();
    let mut dots: Vec<ProjectedDot> = Vec::with_capacity(lower_hint);

    for (cx, cy, rgba) in iter {
        if rgba[3] == 0 {
            continue;
        }
        let px = ((cx - plot_box.x) * sx) as f32;
        let py = ((cy - plot_box.y) * sy) as f32;
        let x0 = ((px - pad_f).floor() as isize).max(0);
        let x1 = ((px + pad_f).ceil() as isize).min((w - 1) as isize);
        let y0 = ((py - pad_f).floor() as isize).max(0);
        let y1 = ((py + pad_f).ceil() as isize).min((h - 1) as isize);
        if x1 < x0 || y1 < y0 {
            continue;
        }

        let ix_f = px.floor();
        let iy_f = py.floor();
        let sub_x = (((px - ix_f) * SUB_GRID as f32) as usize).min(SUB_GRID - 1);
        let sub_y = (((py - iy_f) * SUB_GRID as f32) as usize).min(SUB_GRID - 1);
        dots.push(ProjectedDot {
            ix: ix_f as i32,
            iy: iy_f as i32,
            stamp_idx: (sub_y * SUB_GRID + sub_x) as u16,
            rgba,
        });
    }

    if dots.is_empty() {
        return;
    }

    // Preserve exact full `w x h` image grid aligned to `plot_box` so nearest-neighbor PDF
    // resampling matches `origin/main` pixel-for-pixel, while only rasterizing active strips.
    let n_strips = h.div_ceil(STRIP_H);

    // Bucket dots into 64-row horizontal strips while preserving exact forward painter's order.
    let mut strip_lists: Vec<Vec<u32>> = (0..n_strips)
        .map(|_| Vec::with_capacity((dots.len() / n_strips).max(64)))
        .collect();
    let max_y_full = (h - 1) as isize;
    for (idx, d) in dots.iter().enumerate() {
        let oy = d.iy as isize - pad_i;
        let y_lo = oy.max(0) as usize;
        let y_hi = (oy + side as isize - 1).min(max_y_full) as usize;
        let s0 = y_lo / STRIP_H;
        let s1 = (y_hi / STRIP_H).min(n_strips - 1);
        let idx32 = idx as u32;
        for strip in &mut strip_lists[s0..=s1] {
            strip.push(idx32);
        }
    }

    let n_full = w * h;
    let mut rgb = Vec::with_capacity(n_full * 3);
    let mut alpha = Vec::with_capacity(n_full);
    let mut has_transparency = false;
    let mut strip_buf = vec![0_u32; w * STRIP_H];

    for (s_idx, indices) in strip_lists.iter().enumerate() {
        let strip_y0 = s_idx * STRIP_H;
        let cur_h = (h - strip_y0).min(STRIP_H);
        let active_len = w * cur_h;
        if indices.is_empty() {
            rgb.resize(rgb.len() + active_len * 3, 0);
            alpha.resize(alpha.len() + active_len, 0);
            has_transparency = true;
            continue;
        }
        let active_buf = &mut strip_buf[..active_len];
        active_buf.fill(0);

        let strip_y0_i = strip_y0 as isize;
        let cur_h_i = cur_h as isize;
        let w_i = w as isize;
        let side_i = side as isize;

        for &idx32 in indices {
            let d = dots[idx32 as usize];
            let ox = d.ix as isize - pad_i;
            let oy_rel = d.iy as isize - pad_i - strip_y0_i;
            let slice = &table.stamps[d.stamp_idx as usize];
            if ox >= 0 && ox + side_i <= w_i && oy_rel >= 0 && oy_rel + side_i <= cur_h_i {
                blit_stamp_unclipped(
                    active_buf,
                    w,
                    ox as usize,
                    oy_rel as usize,
                    &table,
                    slice,
                    d.rgba,
                );
            } else {
                blit_stamp_clipped(
                    active_buf,
                    ClippedBlitRect {
                        crop_w: w,
                        strip_h: cur_h,
                        ox,
                        oy_rel,
                    },
                    &table,
                    slice,
                    d.rgba,
                );
            }
        }

        // Un-premultiply and split while the strip buffer is still hot in L2 cache.
        for &px in active_buf.iter() {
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
