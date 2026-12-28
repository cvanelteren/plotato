use super::barbs_arrows::{
    dot3, find_cell_1d, normalize3, unit_vec_to_lonlat_deg, uv_to_sphere_vel3d,
};

/// Pre-validated spherical `(u, v)` velocity field with cyclic longitude wrapping and
/// singularity-free cross-polar velocity continuation on the unit sphere `S^2`.
pub(super) struct SphereVelocityField<'a> {
    pub(super) lons: Vec<f64>,
    pub(super) lats: Vec<f64>,
    u: &'a [f64],
    v: &'a [f64],
    pub(super) lw_field: Option<&'a [f64]>,
    pub(super) nrows: usize,
    pub(super) ncols: usize,
    lon_asc: bool,
    lat_asc: bool,
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
    pub(super) lat_span: f64,
    pub(super) is_cyclic_lon: bool,
    has_north_pole: bool,
    has_south_pole: bool,
    pub(super) stagnation: f64,
    north_pole_vel: Option<([f64; 3], Option<f64>)>,
    south_pole_vel: Option<([f64; 3], Option<f64>)>,
}

impl<'a> SphereVelocityField<'a> {
    pub(super) fn new(
        lon_grid: &[f64],
        lat_grid: &[f64],
        u: &'a [f64],
        v: &'a [f64],
        linewidth_field: Option<&'a [f64]>,
        nrows: usize,
        ncols: usize,
    ) -> Option<Self> {
        if nrows < 2 || ncols < 2 || u.len() != nrows * ncols || v.len() != nrows * ncols {
            return None;
        }
        let lw_field = linewidth_field.filter(|f| f.len() == nrows * ncols);

        let (lons, lats): (Vec<f64>, Vec<f64>) =
            if lon_grid.len() == ncols && lat_grid.len() == nrows {
                (lon_grid.to_vec(), lat_grid.to_vec())
            } else if lon_grid.len() == nrows * ncols && lat_grid.len() == nrows * ncols {
                (
                    (0..ncols).map(|c| lon_grid[c]).collect(),
                    (0..nrows).map(|r| lat_grid[r * ncols]).collect(),
                )
            } else {
                return None;
            };

        if lons.iter().any(|x| !x.is_finite()) || lats.iter().any(|y| !y.is_finite()) {
            return None;
        }
        let lon_asc = lons.windows(2).all(|w| w[1] > w[0]);
        let lon_desc = lons.windows(2).all(|w| w[1] < w[0]);
        let lat_asc = lats.windows(2).all(|w| w[1] > w[0]);
        let lat_desc = lats.windows(2).all(|w| w[1] < w[0]);
        if (!lon_asc && !lon_desc) || (!lat_asc && !lat_desc) {
            return None;
        }

        let lon_min = lons[0].min(lons[ncols - 1]);
        let lon_max = lons[0].max(lons[ncols - 1]);
        let lat_min = lats[0].min(lats[nrows - 1]);
        let lat_max = lats[0].max(lats[nrows - 1]);
        let lon_span = lon_max - lon_min;
        let lat_span = lat_max - lat_min;
        if lon_span <= 0.0 || lat_span <= 0.0 {
            return None;
        }

        let avg_dlon = lon_span / (ncols - 1) as f64;
        let avg_dlat = lat_span / (nrows - 1) as f64;
        let is_cyclic_lon = lon_span >= 360.0 - 1.5 * avg_dlon;
        let has_north_pole = lat_max >= 90.0 - 1.5 * avg_dlat;
        let has_south_pole = lat_min <= -90.0 + 1.5 * avg_dlat;

        let mut max_speed = 0.0_f64;
        for (&ui, &vi) in u.iter().zip(v.iter()) {
            if ui.is_finite() && vi.is_finite() {
                max_speed = max_speed.max(ui.hypot(vi));
            }
        }
        if !max_speed.is_finite() || max_speed <= 0.0 {
            return None;
        }
        let stagnation = max_speed * 1e-6;

        let mut field = Self {
            lons,
            lats,
            u,
            v,
            lw_field,
            nrows,
            ncols,
            lon_asc,
            lat_asc,
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            lat_span,
            is_cyclic_lon,
            has_north_pole,
            has_south_pole,
            stagnation,
            north_pole_vel: None,
            south_pole_vel: None,
        };

        // Precompute smooth 3D cross-polar tangent vectors at North/South poles when cyclic & pole-covered.
        field.north_pole_vel = if is_cyclic_lon && has_north_pole {
            field.compute_pole_vec3d((lat_max - 0.8).clamp(85.0, 89.2))
        } else {
            None
        };
        field.south_pole_vel = if is_cyclic_lon && has_south_pole {
            field.compute_pole_vec3d((lat_min + 0.8).clamp(-89.2, -85.0))
        } else {
            None
        };

        Some(field)
    }

    /// Sample `(u, v, optional_lw)` at geographic `(lon_deg, lat_deg)` with cyclic lon wrap.
    fn sample_uv_lonlat(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64, Option<f64>)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let eff_lat = if lat_deg > self.lat_max && self.has_north_pole {
            self.lat_max
        } else if lat_deg < self.lat_min && self.has_south_pole {
            self.lat_min
        } else if lat_deg < self.lat_min - 1e-6 || lat_deg > self.lat_max + 1e-6 {
            return None;
        } else {
            lat_deg.clamp(self.lat_min, self.lat_max)
        };
        let (r, ty) = find_cell_1d(&self.lats, self.lat_asc, eff_lat)?;

        let (c0, c1, tx) = if self.is_cyclic_lon {
            let wrapped = self.lon_min + (lon_deg - self.lon_min).rem_euclid(360.0);
            if wrapped <= self.lon_max + 1e-9 {
                let (c, t) = find_cell_1d(
                    &self.lons,
                    self.lon_asc,
                    wrapped.clamp(self.lon_min, self.lon_max),
                )?;
                (c, c + 1, t)
            } else {
                // Seam gap between lon_max and lon_min + 360.0 (e.g. 350..360 for 0..350 grids).
                let gap = (self.lon_min + 360.0 - self.lon_max).max(1e-9);
                let t = ((wrapped - self.lon_max) / gap).clamp(0.0, 1.0);
                if self.lon_asc {
                    (self.ncols - 1, 0, t)
                } else {
                    (0, self.ncols - 1, t)
                }
            }
        } else {
            // Support grids specified in [0, 360] or [-180, 180] seamlessly.
            let cand_lon = if lon_deg >= self.lon_min - 1e-6 && lon_deg <= self.lon_max + 1e-6 {
                lon_deg
            } else if lon_deg + 360.0 >= self.lon_min - 1e-6
                && lon_deg + 360.0 <= self.lon_max + 1e-6
            {
                lon_deg + 360.0
            } else if lon_deg - 360.0 >= self.lon_min - 1e-6
                && lon_deg - 360.0 <= self.lon_max + 1e-6
            {
                lon_deg - 360.0
            } else {
                return None;
            };
            let (c, t) = find_cell_1d(&self.lons, self.lon_asc, cand_lon)?;
            (c, c + 1, t)
        };

        let i00 = r * self.ncols + c0;
        let i10 = r * self.ncols + c1;
        let i01 = (r + 1) * self.ncols + c0;
        let i11 = (r + 1) * self.ncols + c1;
        let u00 = self.u[i00];
        let u10 = self.u[i10];
        let u01 = self.u[i01];
        let u11 = self.u[i11];
        let v00 = self.v[i00];
        let v10 = self.v[i10];
        let v01 = self.v[i01];
        let v11 = self.v[i11];
        if !u00.is_finite()
            || !u10.is_finite()
            || !u01.is_finite()
            || !u11.is_finite()
            || !v00.is_finite()
            || !v10.is_finite()
            || !v01.is_finite()
            || !v11.is_finite()
        {
            return None;
        }
        let wx0 = 1.0 - tx;
        let wy0 = 1.0 - ty;
        let uu = wy0 * (wx0 * u00 + tx * u10) + ty * (wx0 * u01 + tx * u11);
        let vv = wy0 * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11);
        let lw_val = self.lw_field.and_then(|f| {
            let l00 = f[i00];
            let l10 = f[i10];
            let l01 = f[i01];
            let l11 = f[i11];
            if l00.is_finite() && l10.is_finite() && l01.is_finite() && l11.is_finite() {
                Some(wy0 * (wx0 * l00 + tx * l10) + ty * (wx0 * l01 + tx * l11))
            } else {
                None
            }
        });
        Some((uu, vv, lw_val))
    }

    fn compute_pole_vec3d(&self, pole_lat: f64) -> Option<([f64; 3], Option<f64>)> {
        let mut sum = [0.0_f64; 3];
        let mut lw_sum = 0.0_f64;
        let mut lw_cnt = 0usize;
        let mut cnt = 0usize;
        for k in 0..8 {
            let lon_k = -180.0 + 45.0 * k as f64;
            if let Some((uk, vk, lwk)) = self.sample_uv_lonlat(lon_k, pole_lat) {
                let v3 = uv_to_sphere_vel3d(lon_k, pole_lat, uk, vk);
                sum[0] += v3[0];
                sum[1] += v3[1];
                sum[2] += v3[2];
                cnt += 1;
                if let Some(lw) = lwk {
                    lw_sum += lw;
                    lw_cnt += 1;
                }
            }
        }
        if cnt == 0 {
            return None;
        }
        let inv = 1.0 / cnt as f64;
        let avg_lw = (lw_cnt > 0).then_some(lw_sum / lw_cnt as f64);
        Some(([sum[0] * inv, sum[1] * inv, sum[2] * inv], avg_lw))
    }

    fn blend_pole_cap(
        &self,
        p: [f64; 3],
        lon_deg: f64,
        lat_deg: f64,
        w: f64,
        pv: [f64; 3],
        plw: Option<f64>,
    ) -> ([f64; 3], f64, Option<f64>) {
        let s = w * w * (3.0 - 2.0 * w);
        let direct = self
            .sample_uv_lonlat(lon_deg, lat_deg)
            .map(|(uu, vv, lw)| (uv_to_sphere_vel3d(lon_deg, lat_deg, uu, vv), lw));
        let (raw_v, raw_lw) = if let Some((dv, dlw)) = direct {
            let blended = [
                (1.0 - s) * dv[0] + s * pv[0],
                (1.0 - s) * dv[1] + s * pv[1],
                (1.0 - s) * dv[2] + s * pv[2],
            ];
            let blw = match (dlw, plw) {
                (Some(a), Some(b)) => Some((1.0 - s) * a + s * b),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            (blended, blw)
        } else {
            (pv, plw)
        };
        // Project onto tangent plane of S^2 at p
        let radial = dot3(raw_v, p);
        let vt = [
            raw_v[0] - radial * p[0],
            raw_v[1] - radial * p[1],
            raw_v[2] - radial * p[2],
        ];
        let spd = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
        (vt, spd, raw_lw)
    }

    /// Sample singularity-free 3D tangent velocity on `S^2` at unit vector `p`.
    pub(super) fn sample_vel3d(&self, p: [f64; 3]) -> Option<([f64; 3], f64, Option<f64>)> {
        let (lon_deg, lat_deg) = unit_vec_to_lonlat_deg(p);

        // Smooth pole cap transition for |lat| > 88.5 deg so streamlines cross poles cleanly.
        if lat_deg > 88.5
            && let Some((pv, plw)) = self.north_pole_vel
        {
            let w = ((lat_deg - 88.5) / 1.0).clamp(0.0, 1.0);
            return Some(self.blend_pole_cap(p, lon_deg, lat_deg, w, pv, plw));
        }
        if lat_deg < -88.5
            && let Some((pv, plw)) = self.south_pole_vel
        {
            let w = ((-lat_deg - 88.5) / 1.0).clamp(0.0, 1.0);
            return Some(self.blend_pole_cap(p, lon_deg, lat_deg, w, pv, plw));
        }

        let (uu, vv, lw) = self.sample_uv_lonlat(lon_deg, lat_deg)?;
        let vt = uv_to_sphere_vel3d(lon_deg, lat_deg, uu, vv);
        let spd = uu.hypot(vv);
        Some((vt, spd, lw))
    }

    pub(super) fn unit_dir_3d(
        &self,
        p: [f64; 3],
        dir_sign: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        let (vt, spd, lw) = self.sample_vel3d(p)?;
        if spd <= self.stagnation || !spd.is_finite() {
            return None;
        }
        let uvec = normalize3(vt)?;
        Some((
            [dir_sign * uvec[0], dir_sign * uvec[1], dir_sign * uvec[2]],
            spd,
            lw,
        ))
    }
}
