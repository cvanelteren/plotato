//! Point-cloud projection, 64px tile binning, and 2x2-SSAA disc rasterization matching WGSL
//! `vs_point` / `disc_shade`.

use crate::scene3d::content::ScenePoints;
use crate::spec::Lighting;
use glam::{Mat4, Vec3};

/// Projected screen-space point disc in 2x2-SSAA pixel coordinates.
pub(crate) struct ProjPoint {
    pub(crate) cx: f32,
    pub(crate) cy: f32,
    pub(crate) z: f32,
    pub(crate) radius_ss: f32,
    pub(crate) color: [f32; 4],
    pub(crate) submission_idx: usize,
}

/// Prepared opaque and translucent point lists with CSR tile bins.
pub(crate) struct PreparedPoints {
    pub(crate) opaque: Vec<ProjPoint>,
    pub(crate) opaque_offsets: Vec<u32>,
    pub(crate) opaque_bins: Vec<u32>,
    pub(crate) translucent: Vec<ProjPoint>,
    pub(crate) translucent_offsets: Vec<u32>,
    pub(crate) translucent_bins: Vec<u32>,
}

fn build_point_bins(
    pts: &[ProjPoint],
    tiles_x: usize,
    tiles_y: usize,
    tile_ss: usize,
) -> (Vec<u32>, Vec<u32>) {
    let n_tiles = tiles_x * tiles_y;
    if pts.is_empty() || n_tiles == 0 {
        return (vec![0u32; n_tiles + 1], Vec::new());
    }
    let inv_tile = 1.0 / tile_ss as f32;
    let max_tx = tiles_x as isize - 1;
    let max_ty = tiles_y as isize - 1;

    let pt_range = |p: &ProjPoint| -> Option<(usize, usize, usize, usize)> {
        let r = p.radius_ss + 1.0;
        let tx0 = ((p.cx - r) * inv_tile).floor() as isize;
        let tx1 = ((p.cx + r) * inv_tile).floor() as isize;
        let ty0 = ((p.cy - r) * inv_tile).floor() as isize;
        let ty1 = ((p.cy + r) * inv_tile).floor() as isize;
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
    for p in pts {
        if let Some((tx0, tx1, ty0, ty1)) = pt_range(p) {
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
    for (idx, p) in pts.iter().enumerate() {
        if let Some((tx0, tx1, ty0, ty1)) = pt_range(p) {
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

/// Project all point layers into 2x2-SSAA space and bin into 64px tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_points(
    point_sets: &[ScenePoints],
    view_proj: Mat4,
    width: u32,
    height: u32,
    px_per_pt: f32,
    tiles_x: usize,
    tiles_y: usize,
    tile_ss: usize,
) -> PreparedPoints {
    let ss_w = (width as f32) * 2.0;
    let ss_h = (height as f32) * 2.0;
    let mut opaque = Vec::new();
    let mut translucent = Vec::new();
    let mut submission_idx = 0usize;

    for set in point_sets {
        for i in 0..set.positions.len() {
            let col_u8 = set.colors[i];
            if col_u8[3] == 0 {
                continue;
            }
            let pos = Vec3::from_array(set.positions[i]);
            let clip = view_proj * pos.extend(1.0);
            if !clip.w.is_finite() || clip.w <= 1e-4 {
                continue;
            }
            let iw = 1.0 / clip.w;
            let z = clip.z * iw;
            if !z.is_finite() || !(0.0..=1.0).contains(&z) {
                continue;
            }
            let cx = (clip.x * iw * 0.5 + 0.5) * ss_w;
            let cy = (0.5 - clip.y * iw * 0.5) * ss_h;
            if !cx.is_finite() || !cy.is_finite() {
                continue;
            }
            let radius_px = (set.radii_pt[i] * px_per_pt).max(0.5);
            let radius_ss = radius_px * 2.0;
            let color = [
                f32::from(col_u8[0]) * (1.0 / 255.0),
                f32::from(col_u8[1]) * (1.0 / 255.0),
                f32::from(col_u8[2]) * (1.0 / 255.0),
                f32::from(col_u8[3]) * (1.0 / 255.0),
            ];
            let pt = ProjPoint {
                cx,
                cy,
                z,
                radius_ss,
                color,
                submission_idx,
            };
            submission_idx += 1;
            if col_u8[3] == 255 {
                opaque.push(pt);
            } else {
                translucent.push(pt);
            }
        }
    }

    translucent.sort_by(|a, b| {
        b.z.total_cmp(&a.z)
            .then_with(|| a.submission_idx.cmp(&b.submission_idx))
    });

    let (opaque_offsets, opaque_bins) = build_point_bins(&opaque, tiles_x, tiles_y, tile_ss);
    let (translucent_offsets, translucent_bins) =
        build_point_bins(&translucent, tiles_x, tiles_y, tile_ss);

    PreparedPoints {
        opaque,
        opaque_offsets,
        opaque_bins,
        translucent,
        translucent_offsets,
        translucent_bins,
    }
}

/// Rasterize one shaded spherical-impostor disc into a tile's 2x2-SSAA buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rasterize_point_in_tile(
    pt: &ProjPoint,
    tile_x0: usize,
    tile_y0: usize,
    tile_w: usize,
    tile_h: usize,
    color_buf: &mut [[f32; 4]],
    depth_buf: &mut [f32],
    write_depth: bool,
    lighting: &Lighting,
) {
    let r = pt.radius_ss;
    if r <= 0.0 {
        return;
    }
    let inv_r = 1.0 / r;
    let r2 = r * r;
    let l = Vec3::from_array(lighting.direction).normalize_or_zero();

    let min_x = ((pt.cx - r).floor() as isize - tile_x0 as isize).max(0) as usize;
    let max_x = ((pt.cx + r).ceil() as isize - tile_x0 as isize).min(tile_w as isize - 1);
    let min_y = ((pt.cy - r).floor() as isize - tile_y0 as isize).max(0) as usize;
    let max_y = ((pt.cy + r).ceil() as isize - tile_y0 as isize).min(tile_h as isize - 1);
    if max_x < min_x as isize || max_y < min_y as isize {
        return;
    }
    let max_x = max_x as usize;
    let max_y = max_y as usize;

    let alpha = pt.color[3];
    for ly in min_y..=max_y {
        let sy = (tile_y0 + ly) as f32 + 0.5;
        let dy = sy - pt.cy;
        let dy2 = dy * dy;
        let row_off = ly * tile_w;
        for lx in min_x..=max_x {
            let sx = (tile_x0 + lx) as f32 + 0.5;
            let dx = sx - pt.cx;
            let dist2 = dx * dx + dy2;
            if dist2 > r2 {
                continue;
            }
            let idx = row_off + lx;
            if pt.z > depth_buf[idx] {
                continue;
            }
            let qx = dx * inv_r;
            let qy = dy * inv_r;
            let nz = (1.0 - (qx * qx + qy * qy)).max(0.0).sqrt();
            let nl = (qx * l.x - qy * l.y + nz * l.z).abs();
            let k = 0.55 + 0.45 * nl;
            let cr = (pt.color[0] * k).clamp(0.0, 1.0);
            let cg = (pt.color[1] * k).clamp(0.0, 1.0);
            let cb = (pt.color[2] * k).clamp(0.0, 1.0);

            if write_depth {
                depth_buf[idx] = pt.z;
                color_buf[idx] = [cr, cg, cb, 1.0];
            } else if alpha > 0.0 {
                let inv_a = 1.0 - alpha;
                let dst = color_buf[idx];
                color_buf[idx] = [
                    cr * alpha + dst[0] * inv_a,
                    cg * alpha + dst[1] * inv_a,
                    cb * alpha + dst[2] * inv_a,
                    alpha + dst[3] * inv_a,
                ];
            }
        }
    }
}
