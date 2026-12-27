//! 3D line segment near-plane clipping, 64px tile binning, and 2x2-SSAA thick capsule
//! z-buffer rasterization.

use crate::scene3d::content::SceneLines;
use glam::{Mat4, Vec3, Vec4};

const LINE_DEPTH_BIAS: f32 = 1e-4;

/// Projected screen-space line segment in 2x2-SSAA coordinates.
pub(crate) struct ProjLine {
    pub(crate) p0: [f32; 3],
    pub(crate) p1: [f32; 3],
    pub(crate) half_width_ss: f32,
    pub(crate) color: [f32; 4],
    pub(crate) mid_z: f32,
    pub(crate) submission_idx: usize,
}

/// Prepared opaque and translucent line segments with CSR tile bins.
pub(crate) struct PreparedLines {
    pub(crate) opaque: Vec<ProjLine>,
    pub(crate) opaque_offsets: Vec<u32>,
    pub(crate) opaque_bins: Vec<u32>,
    pub(crate) translucent: Vec<ProjLine>,
    pub(crate) translucent_offsets: Vec<u32>,
    pub(crate) translucent_bins: Vec<u32>,
}

fn clip_seg_near(mut a: Vec4, mut b: Vec4) -> Option<(Vec4, Vec4)> {
    let da = a.z.min(a.w - 1e-4);
    let db = b.z.min(b.w - 1e-4);
    if da < 0.0 && db < 0.0 {
        return None;
    }
    if da < 0.0 {
        let t = (da / (da - db)).clamp(0.0, 1.0);
        a = a.lerp(b, t);
    } else if db < 0.0 {
        let t = (da / (da - db)).clamp(0.0, 1.0);
        b = a.lerp(b, t);
    }
    Some((a, b))
}

fn build_line_bins(
    lines: &[ProjLine],
    tiles_x: usize,
    tiles_y: usize,
    tile_ss: usize,
) -> (Vec<u32>, Vec<u32>) {
    let n_tiles = tiles_x * tiles_y;
    if lines.is_empty() || n_tiles == 0 {
        return (vec![0u32; n_tiles + 1], Vec::new());
    }
    let inv_tile = 1.0 / tile_ss as f32;
    let max_tx = tiles_x as isize - 1;
    let max_ty = tiles_y as isize - 1;

    let seg_range = |l: &ProjLine| -> Option<(usize, usize, usize, usize)> {
        let pad = l.half_width_ss + 1.0;
        let min_x = l.p0[0].min(l.p1[0]) - pad;
        let max_x = l.p0[0].max(l.p1[0]) + pad;
        let min_y = l.p0[1].min(l.p1[1]) - pad;
        let max_y = l.p0[1].max(l.p1[1]) + pad;
        let tx0 = (min_x * inv_tile).floor() as isize;
        let tx1 = (max_x * inv_tile).floor() as isize;
        let ty0 = (min_y * inv_tile).floor() as isize;
        let ty1 = (max_y * inv_tile).floor() as isize;
        if tx1 < 0 || ty1 < 0 || tx0 > max_tx || ty0 > max_ty {
            return None;
        }
        Some((
            tx0.clamp(0, max_tx) as usize,
            tx1.clamp(0, max_tx) as usize,
            ty0.clamp(0, max_ty) as usize,
            ty1.clamp(0, max_ty) as usize,
        ))
    };

    let mut counts = vec![0u32; n_tiles];
    for l in lines {
        if let Some((tx0, tx1, ty0, ty1)) = seg_range(l) {
            for ty in ty0..=ty1 {
                let row = ty * tiles_x;
                for tx in tx0..=tx1 {
                    counts[row + tx] = counts[row + tx].saturating_add(1);
                }
            }
        }
    }

    let mut offsets = Vec::with_capacity(n_tiles + 1);
    let mut total = 0u32;
    offsets.push(0);
    for &c in &counts {
        total = total.saturating_add(c);
        offsets.push(total);
    }

    let mut cursor = offsets[..n_tiles].to_vec();
    let mut bins = vec![0u32; total as usize];
    for (idx, l) in lines.iter().enumerate() {
        if let Some((tx0, tx1, ty0, ty1)) = seg_range(l) {
            for ty in ty0..=ty1 {
                let row = ty * tiles_x;
                for tx in tx0..=tx1 {
                    let cell = row + tx;
                    let pos = cursor[cell] as usize;
                    if pos < bins.len() {
                        bins[pos] = idx as u32;
                        cursor[cell] = cursor[cell].saturating_add(1);
                    }
                }
            }
        }
    }

    (offsets, bins)
}

/// Project all 3D line segments into 2x2-SSAA space and bin into 64px tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_lines(
    line_sets: &[SceneLines],
    view_proj: Mat4,
    width: u32,
    height: u32,
    px_per_pt: f32,
    tiles_x: usize,
    tiles_y: usize,
    tile_ss: usize,
) -> PreparedLines {
    let ss_w = (width as f32) * 2.0;
    let ss_h = (height as f32) * 2.0;
    let mut opaque = Vec::new();
    let mut translucent = Vec::new();
    let mut submission_idx = 0usize;

    for set in line_sets {
        if set.color[3] == 0 || !set.width_pt.is_finite() || set.width_pt <= 0.0 {
            continue;
        }
        let color = [
            f32::from(set.color[0]) * (1.0 / 255.0),
            f32::from(set.color[1]) * (1.0 / 255.0),
            f32::from(set.color[2]) * (1.0 / 255.0),
            f32::from(set.color[3]) * (1.0 / 255.0),
        ];
        let is_opaque = set.color[3] == 255;
        let half_width_ss = (set.width_pt * px_per_pt * 0.5).max(0.5) * 2.0;

        for &[a_arr, b_arr] in &set.segments {
            let ca = view_proj * Vec3::from_array(a_arr).extend(1.0);
            let cb = view_proj * Vec3::from_array(b_arr).extend(1.0);
            let Some((ca, cb)) = clip_seg_near(ca, cb) else {
                continue;
            };
            let iwa = 1.0 / ca.w;
            let iwb = 1.0 / cb.w;
            let p0 = [
                (ca.x * iwa * 0.5 + 0.5) * ss_w,
                (0.5 - ca.y * iwa * 0.5) * ss_h,
                ca.z * iwa,
            ];
            let p1 = [
                (cb.x * iwb * 0.5 + 0.5) * ss_w,
                (0.5 - cb.y * iwb * 0.5) * ss_h,
                cb.z * iwb,
            ];
            if !p0.iter().all(|v| v.is_finite()) || !p1.iter().all(|v| v.is_finite()) {
                continue;
            }
            let seg = ProjLine {
                p0,
                p1,
                half_width_ss,
                color,
                mid_z: 0.5 * (p0[2] + p1[2]),
                submission_idx,
            };
            submission_idx += 1;
            if is_opaque {
                opaque.push(seg);
            } else {
                translucent.push(seg);
            }
        }
    }

    translucent.sort_by(|a, b| {
        b.mid_z
            .total_cmp(&a.mid_z)
            .then_with(|| a.submission_idx.cmp(&b.submission_idx))
    });

    let (opaque_offsets, opaque_bins) = build_line_bins(&opaque, tiles_x, tiles_y, tile_ss);
    let (translucent_offsets, translucent_bins) =
        build_line_bins(&translucent, tiles_x, tiles_y, tile_ss);

    PreparedLines {
        opaque,
        opaque_offsets,
        opaque_bins,
        translucent,
        translucent_offsets,
        translucent_bins,
    }
}

/// Rasterize one thick 3D line segment capsule into a tile's 2x2-SSAA buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rasterize_line_in_tile(
    seg: &ProjLine,
    tile_x0: usize,
    tile_y0: usize,
    tile_w: usize,
    tile_h: usize,
    color_buf: &mut [[f32; 4]],
    depth_buf: &mut [f32],
    write_depth: bool,
) {
    let hw = seg.half_width_ss;
    let hw2 = hw * hw;
    let pad = hw + 1.0;

    let min_x =
        ((seg.p0[0].min(seg.p1[0]) - pad).floor() as isize - tile_x0 as isize).max(0) as usize;
    let max_x = ((seg.p0[0].max(seg.p1[0]) + pad).ceil() as isize - tile_x0 as isize)
        .min(tile_w as isize - 1);
    let min_y =
        ((seg.p0[1].min(seg.p1[1]) - pad).floor() as isize - tile_y0 as isize).max(0) as usize;
    let max_y = ((seg.p0[1].max(seg.p1[1]) + pad).ceil() as isize - tile_y0 as isize)
        .min(tile_h as isize - 1);
    if max_x < min_x as isize || max_y < min_y as isize {
        return;
    }
    let max_x = max_x as usize;
    let max_y = max_y as usize;

    let dx = seg.p1[0] - seg.p0[0];
    let dy = seg.p1[1] - seg.p0[1];
    let len2 = dx * dx + dy * dy;
    let inv_len2 = if len2 > 1e-8 { 1.0 / len2 } else { 0.0 };
    let alpha = seg.color[3];

    for ly in min_y..=max_y {
        let sy = (tile_y0 + ly) as f32 + 0.5;
        let row_off = ly * tile_w;
        for lx in min_x..=max_x {
            let sx = (tile_x0 + lx) as f32 + 0.5;
            let t = if inv_len2 > 0.0 {
                ((sx - seg.p0[0]) * dx + (sy - seg.p0[1]) * dy) * inv_len2
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let px = seg.p0[0] + t * dx;
            let py = seg.p0[1] + t * dy;
            let dist2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
            if dist2 > hw2 {
                continue;
            }
            let z = (seg.p0[2] + t * (seg.p1[2] - seg.p0[2]) - LINE_DEPTH_BIAS).max(0.0);
            if z > 1.0 {
                continue;
            }
            let idx = row_off + lx;
            if z > depth_buf[idx] {
                continue;
            }
            if write_depth {
                depth_buf[idx] = z;
                color_buf[idx] = [seg.color[0], seg.color[1], seg.color[2], 1.0];
            } else if alpha > 0.0 {
                let inv_a = 1.0 - alpha;
                let dst = color_buf[idx];
                color_buf[idx] = [
                    seg.color[0] * alpha + dst[0] * inv_a,
                    seg.color[1] * alpha + dst[1] * inv_a,
                    seg.color[2] * alpha + dst[2] * inv_a,
                    alpha + dst[3] * inv_a,
                ];
            }
        }
    }
}
