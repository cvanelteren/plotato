//! Triangle projection, near-plane clipping, 64px tile binning, and 2x2-SSAA z-buffer
//! rasterization matching WGSL `shade_studio`.

use crate::scene3d::content::SceneMesh;
use crate::scene3d::material::shade_studio;
use crate::spec::{Lighting, Shading};
use glam::{Mat4, Vec3, Vec4};

/// Projected screen-space triangle ready for tiled 2x2-SSAA rasterization.
pub(crate) struct ProjTri {
    pub(crate) p: [[f32; 3]; 3],
    pub(crate) inv_w: [f32; 3],
    pub(crate) world: [Vec3; 3],
    pub(crate) normal: [Vec3; 3],
    pub(crate) color: [[f32; 4]; 3],
    pub(crate) face_normal: Vec3,
    pub(crate) shading: Shading,
    pub(crate) centroid_z: f32,
    pub(crate) submission_idx: usize,
}

/// Prepared opaque and translucent triangle lists with CSR tile bins.
pub(crate) struct PreparedTris {
    pub(crate) opaque: Vec<ProjTri>,
    pub(crate) opaque_offsets: Vec<u32>,
    pub(crate) opaque_bins: Vec<u32>,
    pub(crate) translucent: Vec<ProjTri>,
    pub(crate) translucent_offsets: Vec<u32>,
    pub(crate) translucent_bins: Vec<u32>,
}

#[derive(Clone, Copy)]
struct ClipVert {
    clip: Vec4,
    world: Vec3,
    normal: Vec3,
    color: [f32; 4],
}

impl ClipVert {
    #[inline]
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            clip: self.clip.lerp(other.clip, t),
            world: self.world.lerp(other.world, t),
            normal: self.normal.lerp(other.normal, t),
            color: [
                self.color[0] + t * (other.color[0] - self.color[0]),
                self.color[1] + t * (other.color[1] - self.color[1]),
                self.color[2] + t * (other.color[2] - self.color[2]),
                self.color[3] + t * (other.color[3] - self.color[3]),
            ],
        }
    }
}

/// Clip a triangle against the WebGPU near plane `clip.z >= 0 && clip.w >= 1e-4`.
fn clip_near(tri: [ClipVert; 3]) -> ([ClipVert; 4], usize) {
    let inside = |v: &ClipVert| v.clip.z >= 0.0 && v.clip.w >= 1e-4;
    if inside(&tri[0]) && inside(&tri[1]) && inside(&tri[2]) {
        return ([tri[0], tri[1], tri[2], tri[2]], 3);
    }
    let mut out = [tri[0]; 4];
    let mut count = 0usize;
    let dist = |v: &ClipVert| v.clip.z.min(v.clip.w - 1e-4);
    for i in 0..3 {
        let a = tri[i];
        let b = tri[(i + 1) % 3];
        let da = dist(&a);
        let db = dist(&b);
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;
        if a_in && count < 4 {
            out[count] = a;
            count += 1;
        }
        if a_in != b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-12 {
                (da / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            if count < 4 {
                out[count] = a.lerp(b, t);
                count += 1;
            }
        }
    }
    (out, count)
}

#[inline]
fn rgba8_to_f32(c: [u8; 4]) -> [f32; 4] {
    [
        f32::from(c[0]) * (1.0 / 255.0),
        f32::from(c[1]) * (1.0 / 255.0),
        f32::from(c[2]) * (1.0 / 255.0),
        f32::from(c[3]) * (1.0 / 255.0),
    ]
}

fn build_tile_bins(
    tris: &[ProjTri],
    tiles_x: usize,
    tiles_y: usize,
    tile_ss: usize,
) -> (Vec<u32>, Vec<u32>) {
    let n_tiles = tiles_x * tiles_y;
    if tris.is_empty() || n_tiles == 0 {
        return (vec![0u32; n_tiles + 1], Vec::new());
    }
    let inv_tile = 1.0 / tile_ss as f32;
    let max_tx = tiles_x as isize - 1;
    let max_ty = tiles_y as isize - 1;

    let tri_range = |t: &ProjTri| -> Option<(usize, usize, usize, usize)> {
        let min_x = t.p[0][0].min(t.p[1][0]).min(t.p[2][0]);
        let max_x = t.p[0][0].max(t.p[1][0]).max(t.p[2][0]);
        let min_y = t.p[0][1].min(t.p[1][1]).min(t.p[2][1]);
        let max_y = t.p[0][1].max(t.p[1][1]).max(t.p[2][1]);
        if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
            return None;
        }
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
    for t in tris {
        if let Some((tx0, tx1, ty0, ty1)) = tri_range(t) {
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
    for (idx, t) in tris.iter().enumerate() {
        if let Some((tx0, tx1, ty0, ty1)) = tri_range(t) {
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

/// Project all mesh triangles into 2x2-SSAA space, split opaque vs translucent, sort translucent
/// triangles back-to-front deterministically, and bin into 64px tiles.
pub(crate) fn prepare_triangles(
    meshes: &[SceneMesh],
    view_proj: Mat4,
    width: u32,
    height: u32,
    tiles_x: usize,
    tiles_y: usize,
    tile_ss: usize,
) -> PreparedTris {
    let ss_w = (width as f32) * 2.0;
    let ss_h = (height as f32) * 2.0;
    let mut opaque = Vec::new();
    let mut translucent = Vec::new();
    let mut submission_idx = 0usize;

    let mut push_tri =
        |v0: ClipVert, v1: ClipVert, v2: ClipVert, shading: Shading, is_opaque: bool| {
            let iw0 = 1.0 / v0.clip.w;
            let iw1 = 1.0 / v1.clip.w;
            let iw2 = 1.0 / v2.clip.w;
            let p0 = [
                (v0.clip.x * iw0 * 0.5 + 0.5) * ss_w,
                (0.5 - v0.clip.y * iw0 * 0.5) * ss_h,
                v0.clip.z * iw0,
            ];
            let p1 = [
                (v1.clip.x * iw1 * 0.5 + 0.5) * ss_w,
                (0.5 - v1.clip.y * iw1 * 0.5) * ss_h,
                v1.clip.z * iw1,
            ];
            let p2 = [
                (v2.clip.x * iw2 * 0.5 + 0.5) * ss_w,
                (0.5 - v2.clip.y * iw2 * 0.5) * ss_h,
                v2.clip.z * iw2,
            ];
            if !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
            {
                return;
            }
            let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if !area.is_finite() || area.abs() < 1e-6 {
                return;
            }
            let face_normal = (v1.world - v0.world).cross(v2.world - v0.world);
            let centroid_z = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
            let sub = submission_idx;
            submission_idx += 1;

            // Normalize screen winding so area > 0 for uniform edge-function tests.
            let tri = if area > 0.0 {
                ProjTri {
                    p: [p0, p1, p2],
                    inv_w: [iw0, iw1, iw2],
                    world: [v0.world, v1.world, v2.world],
                    normal: [v0.normal, v1.normal, v2.normal],
                    color: [v0.color, v1.color, v2.color],
                    face_normal,
                    shading,
                    centroid_z,
                    submission_idx: sub,
                }
            } else {
                ProjTri {
                    p: [p0, p2, p1],
                    inv_w: [iw0, iw2, iw1],
                    world: [v0.world, v2.world, v1.world],
                    normal: [v0.normal, v2.normal, v1.normal],
                    color: [v0.color, v2.color, v1.color],
                    face_normal,
                    shading,
                    centroid_z,
                    submission_idx: sub,
                }
            };

            if is_opaque {
                opaque.push(tri);
            } else {
                translucent.push(tri);
            }
        };

    for mesh in meshes {
        if mesh.indices.is_empty() || mesh.positions.is_empty() {
            continue;
        }
        let clip_pos: Vec<Vec4> = mesh
            .positions
            .iter()
            .map(|&p| view_proj * Vec3::from_array(p).extend(1.0))
            .collect();

        for &[ia, ib, ic] in &mesh.indices {
            let (i0, i1, i2) = (ia as usize, ib as usize, ic as usize);
            if i0 >= mesh.positions.len()
                || i1 >= mesh.positions.len()
                || i2 >= mesh.positions.len()
            {
                continue;
            }
            let c0 = rgba8_to_f32(mesh.colors[i0]);
            let c1 = rgba8_to_f32(mesh.colors[i1]);
            let c2 = rgba8_to_f32(mesh.colors[i2]);
            if c0[3] <= 0.0 && c1[3] <= 0.0 && c2[3] <= 0.0 {
                continue;
            }
            let is_opaque = c0[3] >= 0.999 && c1[3] >= 0.999 && c2[3] >= 0.999;

            let cv0 = ClipVert {
                clip: clip_pos[i0],
                world: Vec3::from_array(mesh.positions[i0]),
                normal: Vec3::from_array(mesh.normals[i0]),
                color: c0,
            };
            let cv1 = ClipVert {
                clip: clip_pos[i1],
                world: Vec3::from_array(mesh.positions[i1]),
                normal: Vec3::from_array(mesh.normals[i1]),
                color: c1,
            };
            let cv2 = ClipVert {
                clip: clip_pos[i2],
                world: Vec3::from_array(mesh.positions[i2]),
                normal: Vec3::from_array(mesh.normals[i2]),
                color: c2,
            };
            let (clipped, n_verts) = clip_near([cv0, cv1, cv2]);
            if n_verts == 3 {
                push_tri(clipped[0], clipped[1], clipped[2], mesh.shading, is_opaque);
            } else if n_verts == 4 {
                push_tri(clipped[0], clipped[1], clipped[2], mesh.shading, is_opaque);
                push_tri(clipped[0], clipped[2], clipped[3], mesh.shading, is_opaque);
            }
        }
    }

    // Back-to-front deterministic sort for translucent triangles.
    translucent.sort_by(|a, b| {
        b.centroid_z
            .total_cmp(&a.centroid_z)
            .then_with(|| a.submission_idx.cmp(&b.submission_idx))
    });

    let (opaque_offsets, opaque_bins) = build_tile_bins(&opaque, tiles_x, tiles_y, tile_ss);
    let (translucent_offsets, translucent_bins) =
        build_tile_bins(&translucent, tiles_x, tiles_y, tile_ss);

    PreparedTris {
        opaque,
        opaque_offsets,
        opaque_bins,
        translucent,
        translucent_offsets,
        translucent_bins,
    }
}

#[inline]
fn is_top_left_edge(a: [f32; 3], b: [f32; 3]) -> bool {
    (b[1] > a[1]) || (b[1] == a[1] && b[0] < a[0])
}

/// Rasterize one projected triangle into a tile's 2x2-SSAA color/depth buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rasterize_tri_in_tile(
    tri: &ProjTri,
    tile_x0: usize,
    tile_y0: usize,
    tile_w: usize,
    tile_h: usize,
    color_buf: &mut [[f32; 4]],
    depth_buf: &mut [f32],
    write_depth: bool,
    eye_h: Vec4,
    lighting: &Lighting,
) {
    let [p0, p1, p2] = tri.p;
    let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
    if area <= 1e-6 {
        return;
    }
    let inv_area = 1.0 / area;

    let tx0_f = tile_x0 as f32;
    let ty0_f = tile_y0 as f32;
    let min_x = (p0[0].min(p1[0]).min(p2[0]).floor() as isize - tile_x0 as isize).max(0) as usize;
    let max_x =
        (p0[0].max(p1[0]).max(p2[0]).ceil() as isize - tile_x0 as isize).min(tile_w as isize - 1);
    let min_y = (p0[1].min(p1[1]).min(p2[1]).floor() as isize - tile_y0 as isize).max(0) as usize;
    let max_y =
        (p0[1].max(p1[1]).max(p2[1]).ceil() as isize - tile_y0 as isize).min(tile_h as isize - 1);
    if max_x < min_x as isize || max_y < min_y as isize {
        return;
    }
    let max_x = max_x as usize;
    let max_y = max_y as usize;

    let tl0 = is_top_left_edge(p1, p2);
    let tl1 = is_top_left_edge(p2, p0);
    let tl2 = is_top_left_edge(p0, p1);

    // Edge coefficients for e_k(x, y) = (b.x - a.x)*(y - a.y) - (b.y - a.y)*(x - a.x)
    let e0_dx = -(p2[1] - p1[1]);
    let e0_dy = p2[0] - p1[0];
    let e1_dx = -(p0[1] - p2[1]);
    let e1_dy = p0[0] - p2[0];
    let e2_dx = -(p1[1] - p0[1]);
    let e2_dy = p1[0] - p0[0];

    let x_start = tx0_f + min_x as f32 + 0.5;
    let y_start = ty0_f + min_y as f32 + 0.5;
    let mut row_e0 = (p2[0] - p1[0]) * (y_start - p1[1]) - (p2[1] - p1[1]) * (x_start - p1[0]);
    let mut row_e1 = (p0[0] - p2[0]) * (y_start - p2[1]) - (p0[1] - p2[1]) * (x_start - p2[0]);
    let mut row_e2 = (p1[0] - p0[0]) * (y_start - p0[1]) - (p1[1] - p0[1]) * (x_start - p0[0]);

    for ly in min_y..=max_y {
        let mut e0 = row_e0;
        let mut e1 = row_e1;
        let mut e2 = row_e2;
        let row_off = ly * tile_w;

        for lx in min_x..=max_x {
            let inside = (e0 > 0.0 || (e0 == 0.0 && tl0))
                && (e1 > 0.0 || (e1 == 0.0 && tl1))
                && (e2 > 0.0 || (e2 == 0.0 && tl2));
            if inside {
                let w0 = e0 * inv_area;
                let w1 = e1 * inv_area;
                let w2 = 1.0 - w0 - w1;
                let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let idx = row_off + lx;
                if (0.0..=1.0).contains(&z) && z <= depth_buf[idx] {
                    let pw0 = w0 * tri.inv_w[0];
                    let pw1 = w1 * tri.inv_w[1];
                    let pw2 = w2 * tri.inv_w[2];
                    let pw_sum = pw0 + pw1 + pw2;
                    let (b0, b1, b2) = if pw_sum > 1e-12 {
                        let inv_pw = 1.0 / pw_sum;
                        (pw0 * inv_pw, pw1 * inv_pw, pw2 * inv_pw)
                    } else {
                        (w0, w1, w2)
                    };

                    let rgb = Vec3::new(
                        b0 * tri.color[0][0] + b1 * tri.color[1][0] + b2 * tri.color[2][0],
                        b0 * tri.color[0][1] + b1 * tri.color[1][1] + b2 * tri.color[2][1],
                        b0 * tri.color[0][2] + b1 * tri.color[1][2] + b2 * tri.color[2][2],
                    );
                    let alpha =
                        (b0 * tri.color[0][3] + b1 * tri.color[1][3] + b2 * tri.color[2][3])
                            .clamp(0.0, 1.0);
                    let world_p = tri.world[0] * b0 + tri.world[1] * b1 + tri.world[2] * b2;

                    let shaded = match tri.shading {
                        Shading::Unlit => rgb.clamp(Vec3::ZERO, Vec3::ONE),
                        Shading::Flat => {
                            shade_studio(rgb, tri.face_normal, world_p, eye_h, lighting)
                        }
                        Shading::Smooth => {
                            let n = tri.normal[0] * b0 + tri.normal[1] * b1 + tri.normal[2] * b2;
                            shade_studio(rgb, n, world_p, eye_h, lighting)
                        }
                    };

                    if write_depth {
                        depth_buf[idx] = z;
                        color_buf[idx] = [shaded.x, shaded.y, shaded.z, 1.0];
                    } else if alpha > 0.0 {
                        let inv_a = 1.0 - alpha;
                        let dst = color_buf[idx];
                        color_buf[idx] = [
                            shaded.x * alpha + dst[0] * inv_a,
                            shaded.y * alpha + dst[1] * inv_a,
                            shaded.z * alpha + dst[2] * inv_a,
                            alpha + dst[3] * inv_a,
                        ];
                    }
                }
            }
            e0 += e0_dx;
            e1 += e1_dx;
            e2 += e2_dx;
        }
        row_e0 += e0_dy;
        row_e1 += e1_dy;
        row_e2 += e2_dy;
    }
}
