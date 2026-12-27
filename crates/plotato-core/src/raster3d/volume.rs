//! Trilinear 8x8x8 brick-accelerated CPU software volume raymarcher matching WGSL
//! `fs_volume_dvr`, `fs_volume_shaded`, and `fs_volume_mip`.

use crate::scene3d::content::SceneVolume;
use crate::scene3d::material::shade_studio;
use crate::scene3d::transfer::TRANSFER_TABLE_LEN;
use crate::spec::{Lighting, VolumeMode};
use glam::{Mat4, Vec3, Vec4};

const BRICK_SIZE: usize = 8;

/// Coarse 8^3-voxel brick acceleration grid for empty-space skipping.
struct BrickGrid {
    bx: usize,
    by: usize,
    bz: usize,
    active: Vec<bool>,
}

impl BrickGrid {
    fn build(vol: &SceneVolume) -> Self {
        let nx = vol.data.dims[0] as usize;
        let ny = vol.data.dims[1] as usize;
        let nz = vol.data.dims[2] as usize;
        let cx = nx.saturating_sub(1).max(1);
        let cy = ny.saturating_sub(1).max(1);
        let cz = nz.saturating_sub(1).max(1);
        let bx = cx.div_ceil(BRICK_SIZE);
        let by = cy.div_ceil(BRICK_SIZE);
        let bz = cz.div_ceil(BRICK_SIZE);

        let (vmin, vmax) = vol.window;
        let span = vmax - vmin;
        let inv_span = if span.is_finite() && span.abs() > 1e-30 {
            1.0 / span
        } else {
            0.0
        };
        let entries = vol.transfer.entries();
        let values = vol.data.values.as_ref();
        let alpha_thresh = match vol.mode {
            VolumeMode::Shaded => 0.002_f32,
            VolumeMode::Alpha | VolumeMode::Mip => 0.0_f32,
        };

        let mut active = vec![false; bx * by * bz];
        for k in 0..bz {
            let z0 = k * BRICK_SIZE;
            let z1 = ((k + 1) * BRICK_SIZE).min(nz - 1);
            for j in 0..by {
                let y0 = j * BRICK_SIZE;
                let y1 = ((j + 1) * BRICK_SIZE).min(ny - 1);
                for i in 0..bx {
                    let x0 = i * BRICK_SIZE;
                    let x1 = ((i + 1) * BRICK_SIZE).min(nx - 1);
                    let mut min_u = f32::INFINITY;
                    let mut max_u = f32::NEG_INFINITY;
                    for iz in z0..=z1 {
                        let z_off = iz * ny;
                        for iy in y0..=y1 {
                            let row = (z_off + iy) * nx;
                            for ix in x0..=x1 {
                                let v = values[row + ix];
                                if v.is_finite() {
                                    let u = if inv_span > 0.0 {
                                        ((f64::from(v) - vmin) * inv_span).clamp(0.0, 1.0) as f32
                                    } else {
                                        0.5
                                    };
                                    min_u = min_u.min(u);
                                    max_u = max_u.max(u);
                                }
                            }
                        }
                    }
                    if !min_u.is_finite() || !max_u.is_finite() {
                        continue;
                    }
                    let lo_i = ((min_u * (TRANSFER_TABLE_LEN - 1) as f32).floor() as usize)
                        .min(TRANSFER_TABLE_LEN - 1);
                    let hi_i = ((max_u * (TRANSFER_TABLE_LEN - 1) as f32).ceil() as usize)
                        .min(TRANSFER_TABLE_LEN - 1);
                    let is_visible = match vol.mode {
                        VolumeMode::Mip => true,
                        VolumeMode::Alpha | VolumeMode::Shaded => {
                            entries[lo_i..=hi_i].iter().any(|c| c[3] > alpha_thresh)
                        }
                    };
                    active[(k * by + j) * bx + i] = is_visible;
                }
            }
        }

        Self { bx, by, bz, active }
    }

    #[inline]
    fn is_active(&self, ix: usize, iy: usize, iz: usize) -> bool {
        self.active[(iz * self.by + iy) * self.bx + ix]
    }
}

/// Precomputed volume raymarching state shared immutably across tile workers.
pub(crate) struct PreparedVolume<'a> {
    vol: &'a SceneVolume,
    bricks: BrickGrid,
    box_min: Vec3,
    box_max: Vec3,
    ext: Vec3,
    inv_ext: Vec3,
    dims: [usize; 3],
    step_ds: f32,
    vmin: f64,
    inv_vspan: f64,
    tile_bounds: Option<(usize, usize, usize, usize)>,
}

impl<'a> PreparedVolume<'a> {
    /// Prepare a [`SceneVolume`] with its 8^3 brick acceleration grid and screen-tile bounds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        vol: &'a SceneVolume,
        view_proj: Mat4,
        eye_h: Vec4,
        width: u32,
        height: u32,
        tile_px: usize,
        tiles_x: usize,
        tiles_y: usize,
    ) -> Option<Self> {
        let nx = vol.data.dims[0] as usize;
        let ny = vol.data.dims[1] as usize;
        let nz = vol.data.dims[2] as usize;
        if nx < 2 || ny < 2 || nz < 2 {
            return None;
        }
        let box_min = Vec3::from_array(vol.box_min);
        let box_max = Vec3::from_array(vol.box_max);
        let ext = box_max - box_min;
        if ext.x <= 1e-6 || ext.y <= 1e-6 || ext.z <= 1e-6 {
            return None;
        }
        let inv_ext = Vec3::new(1.0 / ext.x, 1.0 / ext.y, 1.0 / ext.z);
        let voxel_size = (ext.x / (nx - 1) as f32)
            .min(ext.y / (ny - 1) as f32)
            .min(ext.z / (nz - 1) as f32);
        let step_ds = (voxel_size / vol.quality.max(0.1)).max(1e-4);

        let (vmin, vmax) = vol.window;
        let span = vmax - vmin;
        let inv_vspan = if span.is_finite() && span.abs() > 1e-30 {
            1.0 / span
        } else {
            0.0
        };

        let bricks = BrickGrid::build(vol);

        // Compute conservative screen-tile bounds of the volume AABB.
        let eye_inside = eye_h.w > 0.5
            && eye_h.x >= box_min.x
            && eye_h.x <= box_max.x
            && eye_h.y >= box_min.y
            && eye_h.y <= box_max.y
            && eye_h.z >= box_min.z
            && eye_h.z <= box_max.z;

        let tile_bounds = if eye_inside {
            Some((0, tiles_x.saturating_sub(1), 0, tiles_y.saturating_sub(1)))
        } else {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut any_behind = false;
            for c in 0..8usize {
                let corner = Vec3::new(
                    if c & 1 != 0 { box_max.x } else { box_min.x },
                    if c & 2 != 0 { box_max.y } else { box_min.y },
                    if c & 4 != 0 { box_max.z } else { box_min.z },
                );
                let clip = view_proj * corner.extend(1.0);
                if clip.w <= 1e-4 {
                    any_behind = true;
                    break;
                }
                let sx = (clip.x / clip.w * 0.5 + 0.5) * width as f32;
                let sy = (0.5 - clip.y / clip.w * 0.5) * height as f32;
                min_x = min_x.min(sx);
                max_x = max_x.max(sx);
                min_y = min_y.min(sy);
                max_y = max_y.max(sy);
            }
            if any_behind {
                Some((0, tiles_x.saturating_sub(1), 0, tiles_y.saturating_sub(1)))
            } else {
                let inv_t = 1.0 / tile_px as f32;
                let max_tx = tiles_x as isize - 1;
                let max_ty = tiles_y as isize - 1;
                let tx0 = (min_x * inv_t).floor() as isize;
                let tx1 = (max_x * inv_t).floor() as isize;
                let ty0 = (min_y * inv_t).floor() as isize;
                let ty1 = (max_y * inv_t).floor() as isize;
                if tx1 < 0 || ty1 < 0 || tx0 > max_tx || ty0 > max_ty {
                    None
                } else {
                    Some((
                        tx0.clamp(0, max_tx) as usize,
                        tx1.clamp(0, max_tx) as usize,
                        ty0.clamp(0, max_ty) as usize,
                        ty1.clamp(0, max_ty) as usize,
                    ))
                }
            }
        };

        Some(Self {
            vol,
            bricks,
            box_min,
            box_max,
            ext,
            inv_ext,
            dims: [nx, ny, nz],
            step_ds,
            vmin,
            inv_vspan,
            tile_bounds,
        })
    }

    #[inline]
    pub(crate) fn overlaps_tile(&self, tx: usize, ty: usize) -> bool {
        self.tile_bounds
            .is_some_and(|(x0, x1, y0, y1)| tx >= x0 && tx <= x1 && ty >= y0 && ty <= y1)
    }

    /// NaN-safe trilinear normalized scalar lookup in `[0, 1]`.
    #[inline]
    fn sample_u(&self, uvw: Vec3) -> Option<f32> {
        let [nx, ny, nz] = self.dims;
        let fx = (uvw.x.clamp(0.0, 1.0)) * (nx - 1) as f32;
        let fy = (uvw.y.clamp(0.0, 1.0)) * (ny - 1) as f32;
        let fz = (uvw.z.clamp(0.0, 1.0)) * (nz - 1) as f32;

        let x0 = (fx.floor() as usize).min(nx - 1);
        let y0 = (fy.floor() as usize).min(ny - 1);
        let z0 = (fz.floor() as usize).min(nz - 1);
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);

        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;
        let wx0 = 1.0 - tx;
        let wy0 = 1.0 - ty;
        let wz0 = 1.0 - tz;

        let vals = self.vol.data.values.as_ref();
        let stride_z = ny * nx;
        let r00 = z0 * stride_z + y0 * nx;
        let r01 = z0 * stride_z + y1 * nx;
        let r10 = z1 * stride_z + y0 * nx;
        let r11 = z1 * stride_z + y1 * nx;

        let v000 = vals[r00 + x0];
        let v100 = vals[r00 + x1];
        let v010 = vals[r01 + x0];
        let v110 = vals[r01 + x1];
        let v001 = vals[r10 + x0];
        let v101 = vals[r10 + x1];
        let v011 = vals[r11 + x0];
        let v111 = vals[r11 + x1];

        let raw = if !self.vol.has_nan {
            let c00 = v000 * wx0 + v100 * tx;
            let c10 = v010 * wx0 + v110 * tx;
            let c01 = v001 * wx0 + v101 * tx;
            let c11 = v011 * wx0 + v111 * tx;
            let c0 = c00 * wy0 + c10 * ty;
            let c1 = c01 * wy0 + c11 * ty;
            c0 * wz0 + c1 * tz
        } else {
            let corners = [
                (v000, wx0 * wy0 * wz0),
                (v100, tx * wy0 * wz0),
                (v010, wx0 * ty * wz0),
                (v110, tx * ty * wz0),
                (v001, wx0 * wy0 * tz),
                (v101, tx * wy0 * tz),
                (v011, wx0 * ty * tz),
                (v111, tx * ty * tz),
            ];
            let mut sum = 0.0_f32;
            let mut w_sum = 0.0_f32;
            for (v, w) in corners {
                if v.is_finite() {
                    sum += v * w;
                    w_sum += w;
                }
            }
            if w_sum < 0.5 {
                return None;
            }
            sum / w_sum
        };

        if !raw.is_finite() {
            return None;
        }
        let u = if self.inv_vspan > 0.0 {
            ((f64::from(raw) - self.vmin) * self.inv_vspan).clamp(0.0, 1.0) as f32
        } else {
            0.5
        };
        Some(u)
    }

    /// Raymarch one screen sample `(x_px, y_px)` against opaque depth `z_opaque` and return
    /// premultiplied RGBA `[r*a, g*a, b*a, a]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn raymarch_sample(
        &self,
        x_px: f32,
        y_px: f32,
        inv_w: f32,
        inv_h: f32,
        view_proj: Mat4,
        inv_view_proj: Mat4,
        eye_h: Vec4,
        z_opaque: f32,
        lighting: &Lighting,
    ) -> [f32; 4] {
        let ndc_x = x_px * inv_w * 2.0 - 1.0;
        let ndc_y = 1.0 - y_px * inv_h * 2.0;
        let p_near_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let p_far_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        if p_near_h.w.abs() < 1e-8 || p_far_h.w.abs() < 1e-8 {
            return [0.0; 4];
        }
        let p_near = p_near_h.truncate() / p_near_h.w;
        let p_far = p_far_h.truncate() / p_far_h.w;

        let (o, d) = if eye_h.w > 0.5 {
            let eye = eye_h.truncate();
            let dir = (p_far - eye).normalize_or_zero();
            (eye, dir)
        } else {
            let dir = (p_far - p_near).normalize_or_zero();
            (p_near, dir)
        };
        if d.length_squared() < 1e-12 {
            return [0.0; 4];
        }

        // Ray-box intersection with volume bounds.
        let mut t0 = 0.0_f32;
        let mut t1 = f32::INFINITY;
        for axis in 0..3 {
            let di = d[axis];
            if di.abs() < 1e-12 {
                if o[axis] < self.box_min[axis] || o[axis] > self.box_max[axis] {
                    return [0.0; 4];
                }
            } else {
                let inv_d = 1.0 / di;
                let ta = (self.box_min[axis] - o[axis]) * inv_d;
                let tb = (self.box_max[axis] - o[axis]) * inv_d;
                t0 = t0.max(ta.min(tb));
                t1 = t1.min(ta.max(tb));
            }
        }
        if t1 <= t0 {
            return [0.0; 4];
        }

        // Clip ray against Pass A opaque depth (matching WGSL `ray_span`).
        if z_opaque < 1.0 {
            let ca = view_proj * o.extend(1.0);
            let cb = view_proj * d.extend(0.0);
            let denom = z_opaque * cb.w - cb.z;
            if denom.abs() > 1e-12 {
                let t_depth = (ca.z - z_opaque * ca.w) / denom;
                t1 = t1.min(t_depth);
            }
        }
        if t1 <= t0 {
            return [0.0; 4];
        }

        let ds = self.step_ds;
        let inv_ds = 1.0 / ds;
        let n_steps = ((t1 - t0) * inv_ds).ceil().min(8192.0) as usize;
        if n_steps == 0 {
            return [0.0; 4];
        }

        let bx_f = self.bricks.bx as f32;
        let by_f = self.bricks.by as f32;
        let bz_f = self.bricks.bz as f32;
        let brick_ext = Vec3::new(self.ext.x / bx_f, self.ext.y / by_f, self.ext.z / bz_f);
        let inv_d = Vec3::new(
            if d.x.abs() > 1e-12 {
                1.0 / d.x
            } else {
                f32::INFINITY
            },
            if d.y.abs() > 1e-12 {
                1.0 / d.y
            } else {
                f32::INFINITY
            },
            if d.z.abs() > 1e-12 {
                1.0 / d.z
            } else {
                f32::INFINITY
            },
        );

        let h_uvw = Vec3::new(
            1.0 / self.dims[0] as f32,
            1.0 / self.dims[1] as f32,
            1.0 / self.dims[2] as f32,
        );
        let inv_ext_h = Vec3::new(
            self.dims[0] as f32 * self.inv_ext.x,
            self.dims[1] as f32 * self.inv_ext.y,
            self.dims[2] as f32 * self.inv_ext.z,
        );

        let mut acc = [0.0_f32; 4];
        let mut mip_max = f32::NEG_INFINITY;
        let mut i = 0usize;

        while i < n_steps {
            let t = t0 + (i as f32 + 0.5) * ds;
            if t >= t1 {
                break;
            }
            let p = o + d * t;
            let uvw = (p - self.box_min) * self.inv_ext;
            let bi =
                ((uvw.x * bx_f).floor() as isize).clamp(0, self.bricks.bx as isize - 1) as usize;
            let bj =
                ((uvw.y * by_f).floor() as isize).clamp(0, self.bricks.by as isize - 1) as usize;
            let bk =
                ((uvw.z * bz_f).floor() as isize).clamp(0, self.bricks.bz as isize - 1) as usize;

            if !self.bricks.is_active(bi, bj, bk) {
                // Compute ray exit distance of this empty 8^3 brick and jump directly past it.
                let bmin = self.box_min
                    + Vec3::new(
                        bi as f32 * brick_ext.x,
                        bj as f32 * brick_ext.y,
                        bk as f32 * brick_ext.z,
                    );
                let bmax = bmin + brick_ext;
                let mut t_exit = t1;
                for axis in 0..3 {
                    if d[axis] > 1e-12 {
                        t_exit = t_exit.min((bmax[axis] - o[axis]) * inv_d[axis]);
                    } else if d[axis] < -1e-12 {
                        t_exit = t_exit.min((bmin[axis] - o[axis]) * inv_d[axis]);
                    }
                }
                let next_i = (((t_exit - t0) * inv_ds - 0.5).ceil() as isize).max(i as isize + 1);
                i = next_i as usize;
                continue;
            }

            if let Some(u) = self.sample_u(uvw) {
                match self.vol.mode {
                    VolumeMode::Mip => {
                        mip_max = mip_max.max(u);
                    }
                    VolumeMode::Alpha => {
                        let c = self.vol.transfer.sample(u);
                        if c[3] > 0.0 {
                            let one_minus = 1.0 - acc[3];
                            acc[0] += one_minus * c[0] * c[3];
                            acc[1] += one_minus * c[1] * c[3];
                            acc[2] += one_minus * c[2] * c[3];
                            acc[3] += one_minus * c[3];
                            if acc[3] > 0.99 {
                                break;
                            }
                        }
                    }
                    VolumeMode::Shaded => {
                        let c = self.vol.transfer.sample(u);
                        if c[3] > 0.002 {
                            let ux_p = self
                                .sample_u(uvw + Vec3::new(h_uvw.x, 0.0, 0.0))
                                .unwrap_or(u);
                            let ux_m = self
                                .sample_u(uvw - Vec3::new(h_uvw.x, 0.0, 0.0))
                                .unwrap_or(u);
                            let uy_p = self
                                .sample_u(uvw + Vec3::new(0.0, h_uvw.y, 0.0))
                                .unwrap_or(u);
                            let uy_m = self
                                .sample_u(uvw - Vec3::new(0.0, h_uvw.y, 0.0))
                                .unwrap_or(u);
                            let uz_p = self
                                .sample_u(uvw + Vec3::new(0.0, 0.0, h_uvw.z))
                                .unwrap_or(u);
                            let uz_m = self
                                .sample_u(uvw - Vec3::new(0.0, 0.0, h_uvw.z))
                                .unwrap_or(u);
                            let g = Vec3::new(ux_p - ux_m, uy_p - uy_m, uz_p - uz_m) * inv_ext_h;
                            let rgb =
                                shade_studio(Vec3::new(c[0], c[1], c[2]), g, p, eye_h, lighting);
                            let one_minus = 1.0 - acc[3];
                            acc[0] += one_minus * rgb.x * c[3];
                            acc[1] += one_minus * rgb.y * c[3];
                            acc[2] += one_minus * rgb.z * c[3];
                            acc[3] += one_minus * c[3];
                            if acc[3] > 0.99 {
                                break;
                            }
                        }
                    }
                }
            }
            i += 1;
        }

        if self.vol.mode == VolumeMode::Mip {
            if mip_max.is_finite() {
                let c = self.vol.transfer.sample(mip_max);
                [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
            } else {
                [0.0; 4]
            }
        } else {
            acc
        }
    }
}
