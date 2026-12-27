use plotato_geo::{
    GeoProjection, inverse_project_lonlat_shifted, lonlat_to_sphere3d, project_lonlat_shifted,
    projection_bounds, projection_extent_bounds,
};

use super::GeoStreamline;
use super::barbs_arrows::{normalize3, unit_vec_to_lonlat_deg};
use super::stream_field::SphereVelocityField;
use super::stream_project::{project_geo_stream_segments, spiral_mask_order};

type TraceHalf = (Vec<[f64; 2]>, Vec<f64>, Vec<f64>, Vec<(usize, usize)>);

struct StreamMaskBox {
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    is_north_polar: bool,
    is_south_polar: bool,
    mask_xmin: f64,
    mask_xmax: f64,
    mask_ymin: f64,
    mask_ymax: f64,
    mdx: f64,
    mdy: f64,
    mask_w: usize,
    mask_h: usize,
    cell_size_map: f64,
    jump_x: f64,
    jump_y: f64,
    base_ds_rad: f64,
    max_steps: usize,
}

impl StreamMaskBox {
    fn new(
        field: &SphereVelocityField<'_>,
        density: f64,
        projection: GeoProjection,
        center_lon: f64,
        lonlim: Option<(f64, f64)>,
        latlim: Option<(f64, f64)>,
        boundinglat: Option<f64>,
    ) -> Option<Self> {
        let (vp_xmin, vp_xmax, vp_ymin, vp_ymax) =
            projection_extent_bounds(projection, center_lon, lonlim, latlim, boundinglat);
        let vp_dx = (vp_xmax - vp_xmin).abs();
        let vp_dy = (vp_ymax - vp_ymin).abs();
        if !vp_dx.is_finite() || !vp_dy.is_finite() || vp_dx <= 1e-12 || vp_dy <= 1e-12 {
            return None;
        }

        let (mut mask_xmin, mut mask_xmax, mut mask_ymin, mut mask_ymax) =
            (vp_xmin, vp_xmax, vp_ymin, vp_ymax);
        if !field.is_cyclic_lon || field.lat_span < 140.0 {
            let mut dxmin = f64::INFINITY;
            let mut dxmax = f64::NEG_INFINITY;
            let mut dymin = f64::INFINITY;
            let mut dymax = f64::NEG_INFINITY;
            let r_step = (field.nrows / 16).max(1);
            let c_step = (field.ncols / 16).max(1);
            for r in (0..field.nrows)
                .step_by(r_step)
                .chain(std::iter::once(field.nrows - 1))
            {
                for c in (0..field.ncols)
                    .step_by(c_step)
                    .chain(std::iter::once(field.ncols - 1))
                {
                    if let Some([px, py]) =
                        project_lonlat_shifted(field.lons[c], field.lats[r], projection, center_lon)
                    {
                        dxmin = dxmin.min(px);
                        dxmax = dxmax.max(px);
                        dymin = dymin.min(py);
                        dymax = dymax.max(py);
                    }
                }
            }
            if dxmin.is_finite() && dxmax > dxmin && dymin.is_finite() && dymax > dymin {
                let ix0 = vp_xmin.max(dxmin);
                let ix1 = vp_xmax.min(dxmax);
                let iy0 = vp_ymin.max(dymin);
                let iy1 = vp_ymax.min(dymax);
                if ix1 > ix0 + 1e-9 && iy1 > iy0 + 1e-9 {
                    mask_xmin = ix0;
                    mask_xmax = ix1;
                    mask_ymin = iy0;
                    mask_ymax = iy1;
                }
            }
        }

        let mdx = (mask_xmax - mask_xmin).abs();
        let mdy = (mask_ymax - mask_ymin).abs();
        if mdx <= 1e-12 || mdy <= 1e-12 {
            return None;
        }

        let d = if density.is_finite() && density > 0.0 {
            density.clamp(0.1, 10.0)
        } else {
            1.0
        };
        let mask_base = ((30.0 * d).round() as usize).clamp(4, 240);
        let aspect = (mdx / mdy).clamp(0.25, 4.0);
        let (mask_w, mask_h) = if aspect >= 1.0 {
            (
                mask_base,
                ((mask_base as f64 / aspect).round() as usize).clamp(4, 240),
            )
        } else {
            (
                ((mask_base as f64 * aspect).round() as usize).clamp(4, 240),
                mask_base,
            )
        };

        let is_north_polar = matches!(
            projection,
            GeoProjection::NorthPolarStereo { .. }
                | GeoProjection::NorthPolarAeqd { .. }
                | GeoProjection::NorthPolarLaea { .. }
                | GeoProjection::NorthPolarGnomonic { .. }
        );
        let is_south_polar = matches!(
            projection,
            GeoProjection::SouthPolarStereo { .. }
                | GeoProjection::SouthPolarAeqd { .. }
                | GeoProjection::SouthPolarLaea { .. }
                | GeoProjection::SouthPolarGnomonic { .. }
        );

        let cell_size_map = (mdx / mask_w as f64).min(mdy / mask_h as f64);
        let (full_xmin, full_xmax, full_ymin, full_ymax) = projection_bounds(projection);
        let full_span = (full_xmax - full_xmin)
            .abs()
            .max((full_ymax - full_ymin).abs())
            .max(1e-9);
        // Estimate typical angular step in radians corresponding to ~0.35 of a mask cell.
        let base_ds_rad =
            ((0.35 * cell_size_map / full_span) * std::f64::consts::PI * 2.0).clamp(0.0025, 0.045);
        let max_steps = (mask_w.max(mask_h) * 10).clamp(500, 2400);
        let jump_x = 0.35 * (full_xmax - full_xmin).abs().max(1e-9);
        let jump_y = 0.35 * (full_ymax - full_ymin).abs().max(1e-9);

        Some(Self {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            is_north_polar,
            is_south_polar,
            mask_xmin,
            mask_xmax,
            mask_ymin,
            mask_ymax,
            mdx,
            mdy,
            mask_w,
            mask_h,
            cell_size_map,
            jump_x,
            jump_y,
            base_ds_rad,
            max_steps,
        })
    }

    fn to_mask_cell(&self, px: f64, py: f64) -> Option<(usize, usize)> {
        if !px.is_finite()
            || !py.is_finite()
            || px < self.mask_xmin
            || px > self.mask_xmax
            || py < self.mask_ymin
            || py > self.mask_ymax
        {
            return None;
        }
        let mx = (((px - self.mask_xmin) / self.mdx) * self.mask_w as f64)
            .floor()
            .clamp(0.0, (self.mask_w - 1) as f64) as usize;
        let my = (((py - self.mask_ymin) / self.mdy) * self.mask_h as f64)
            .floor()
            .clamp(0.0, (self.mask_h - 1) as f64) as usize;
        Some((mx, my))
    }

    fn in_viewport_domain(&self, lon_deg: f64, lat_deg: f64) -> bool {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return false;
        }
        if let Some(blat) = self.boundinglat.filter(|b| b.is_finite()) {
            if self.is_north_polar && lat_deg < blat {
                return false;
            }
            if self.is_south_polar && lat_deg > blat {
                return false;
            }
        }
        if let Some((la, lb)) = self.latlim
            && la.is_finite()
            && lb.is_finite()
        {
            let lo = la.min(lb);
            let hi = la.max(lb);
            if lat_deg < lo || lat_deg > hi {
                return false;
            }
        }
        if let Some((la, lb)) = self.lonlim
            && la.is_finite()
            && lb.is_finite()
        {
            let lo = la.min(lb);
            let hi = la.max(lb);
            if (hi - lo) < 359.5 {
                let mut l = lon_deg;
                while l < lo - 180.0 {
                    l += 360.0;
                }
                while l > hi + 180.0 {
                    l -= 360.0;
                }
                if l < lo || l > hi {
                    return false;
                }
            }
        }
        true
    }

    fn trace_rk4(
        &self,
        field: &SphereVelocityField<'_>,
        start_p: [f64; 3],
        start_cell: (usize, usize),
        dir_sign: f64,
        mask: &[bool],
        other_trail: &[(usize, usize)],
    ) -> TraceHalf {
        let mut pts_ll = Vec::new();
        let mut spds = Vec::new();
        let mut wds = Vec::new();
        let mut trail = vec![start_cell];

        let mut cur_p = start_p;
        let mut cur_cell = start_cell;
        let mut cur_proj = {
            let (lo, la) = unit_vec_to_lonlat_deg(start_p);
            project_lonlat_shifted(lo, la, self.projection, self.center_lon)
        };
        let mut ds = self.base_ds_rad;

        for _ in 0..self.max_steps {
            // Classic 4th-order Runge-Kutta on the unit sphere S^2.
            let Some((k1, _, _)) = field.unit_dir_3d(cur_p, dir_sign) else {
                break;
            };
            let Some(p2) = normalize3([
                cur_p[0] + 0.5 * ds * k1[0],
                cur_p[1] + 0.5 * ds * k1[1],
                cur_p[2] + 0.5 * ds * k1[2],
            ]) else {
                break;
            };
            let Some((k2, _, _)) = field.unit_dir_3d(p2, dir_sign) else {
                break;
            };
            let Some(p3) = normalize3([
                cur_p[0] + 0.5 * ds * k2[0],
                cur_p[1] + 0.5 * ds * k2[1],
                cur_p[2] + 0.5 * ds * k2[2],
            ]) else {
                break;
            };
            let Some((k3, _, _)) = field.unit_dir_3d(p3, dir_sign) else {
                break;
            };
            let Some(p4) = normalize3([
                cur_p[0] + ds * k3[0],
                cur_p[1] + ds * k3[1],
                cur_p[2] + ds * k3[2],
            ]) else {
                break;
            };
            let Some((k4, _, _)) = field.unit_dir_3d(p4, dir_sign) else {
                break;
            };

            let Some(next_p) = normalize3([
                cur_p[0] + (ds / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
                cur_p[1] + (ds / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
                cur_p[2] + (ds / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
            ]) else {
                break;
            };

            let Some((_, next_spd, next_lw)) = field.sample_vel3d(next_p) else {
                break;
            };
            if !next_spd.is_finite() || next_spd <= field.stagnation {
                break;
            }
            let (next_lon, next_lat) = unit_vec_to_lonlat_deg(next_p);
            if !self.in_viewport_domain(next_lon, next_lat) {
                // Clip cleanly to polar boundinglat boundary when crossing out of the disc.
                if let Some(blat) = self.boundinglat.filter(|b| b.is_finite())
                    && (self.is_north_polar || self.is_south_polar)
                {
                    let (cur_lon, cur_lat) = unit_vec_to_lonlat_deg(cur_p);
                    let denom = next_lat - cur_lat;
                    if denom.abs() > 1e-12 {
                        let t = ((blat - cur_lat) / denom).clamp(0.0, 1.0);
                        let mut dlon = next_lon - cur_lon;
                        while dlon > 180.0 {
                            dlon -= 360.0;
                        }
                        while dlon < -180.0 {
                            dlon += 360.0;
                        }
                        pts_ll.push([cur_lon + t * dlon, blat]);
                        spds.push(next_spd);
                        if let Some(lw) = next_lw {
                            wds.push(lw);
                        }
                    }
                }
                break;
            }
            let Some(next_proj) =
                project_lonlat_shifted(next_lon, next_lat, self.projection, self.center_lon)
            else {
                // Exited visible projection domain (e.g. behind orthographic horizon).
                pts_ll.push([next_lon, next_lat]);
                spds.push(next_spd);
                if let Some(lw) = next_lw {
                    wds.push(lw);
                }
                break;
            };
            let Some(next_cell) = self.to_mask_cell(next_proj[0], next_proj[1]) else {
                break;
            };

            // Adapt angular step ds to keep projected step near ~0.35 mask cells (ignoring seam jumps).
            if let Some(prev_proj) = cur_proj {
                let dpx = next_proj[0] - prev_proj[0];
                let dpy = next_proj[1] - prev_proj[1];
                if dpx.abs() <= self.jump_x && dpy.abs() <= self.jump_y {
                    let map_step = dpx.hypot(dpy);
                    if map_step > 1e-12 {
                        let target_step = 0.35 * self.cell_size_map;
                        let ratio = (target_step / map_step).clamp(0.5, 2.0);
                        ds = (ds * ratio).clamp(0.0015, 0.055);
                    }
                }
            }

            if next_cell != cur_cell {
                if mask[next_cell.1 * self.mask_w + next_cell.0] {
                    break;
                }
                let self_prefix = trail.len().saturating_sub(4);
                if trail[..self_prefix].contains(&next_cell) {
                    break;
                }
                if other_trail.len() > 4 && other_trail[4..].contains(&next_cell) {
                    break;
                }
                trail.push(next_cell);
                cur_cell = next_cell;
            }

            pts_ll.push([next_lon, next_lat]);
            spds.push(next_spd);
            if let Some(lw) = next_lw {
                wds.push(lw);
            }
            cur_p = next_p;
            cur_proj = Some(next_proj);
        }

        (pts_ll, spds, wds, trail)
    }

    fn integrate_all(&self, field: &SphereVelocityField<'_>) -> Vec<GeoStreamline> {
        let mut mask = vec![false; self.mask_w * self.mask_h];
        let seed_order = spiral_mask_order(self.mask_w, self.mask_h);
        let mut out = Vec::new();

        for (mx, my) in seed_order {
            if mask[my * self.mask_w + mx] {
                continue;
            }
            let cx = self.mask_xmin + ((mx as f64) + 0.5) / (self.mask_w as f64) * self.mdx;
            let cy = self.mask_ymin + ((my as f64) + 0.5) / (self.mask_h as f64) * self.mdy;
            let Some((seed_lon, seed_lat)) =
                inverse_project_lonlat_shifted(cx, cy, self.projection, self.center_lon)
            else {
                mask[my * self.mask_w + mx] = true;
                continue;
            };
            if !self.in_viewport_domain(seed_lon, seed_lat) {
                mask[my * self.mask_w + mx] = true;
                continue;
            }
            let seed_p = lonlat_to_sphere3d(seed_lon, seed_lat, 1.0);
            let Some((_, seed_spd, seed_lw)) = field.sample_vel3d(seed_p) else {
                continue;
            };
            if !seed_spd.is_finite() || seed_spd <= field.stagnation {
                continue;
            }

            let (fwd_pts, fwd_spds, fwd_wds, fwd_trail) =
                self.trace_rk4(field, seed_p, (mx, my), 1.0, &mask, &[]);
            let (mut bwd_pts, mut bwd_spds, mut bwd_wds, bwd_trail) =
                self.trace_rk4(field, seed_p, (mx, my), -1.0, &mask, &fwd_trail);

            bwd_pts.reverse();
            bwd_spds.reverse();
            bwd_wds.reverse();

            let total_len = bwd_pts.len() + 1 + fwd_pts.len();
            if total_len < 2 {
                mask[my * self.mask_w + mx] = true;
                continue;
            }

            let mut merged_ll = Vec::with_capacity(total_len);
            let mut merged_sp = Vec::with_capacity(total_len);
            let mut merged_wd = Vec::with_capacity(if field.lw_field.is_some() {
                total_len
            } else {
                0
            });

            merged_ll.extend(bwd_pts);
            merged_sp.extend(bwd_spds);
            merged_ll.push([seed_lon, seed_lat]);
            merged_sp.push(seed_spd);
            merged_ll.extend(fwd_pts);
            merged_sp.extend(fwd_spds);

            if field.lw_field.is_some() {
                merged_wd.extend(bwd_wds);
                merged_wd.push(seed_lw.unwrap_or(1.0));
                merged_wd.extend(fwd_wds);
            }

            for &(tx, ty) in fwd_trail.iter().chain(bwd_trail.iter()) {
                mask[ty * self.mask_w + tx] = true;
            }

            let sl = project_geo_stream_segments(
                &merged_ll,
                &merged_sp,
                &merged_wd,
                self.projection,
                self.center_lon,
            );
            if !sl.segments.is_empty() {
                out.push(sl);
            }
        }

        out
    }
}

/// Integrate pole-safe spherical streamlines via 4th-order Runge-Kutta (RK4) on the unit
/// sphere `S^2` with projected-space occupancy-mask spacing, cyclic antimeridian wrapping,
/// and singularity-free cross-polar velocity continuation.
#[allow(clippy::too_many_arguments)]
pub fn compute_geo_streamlines(
    lon_grid: &[f64],
    lat_grid: &[f64],
    u: &[f64],
    v: &[f64],
    linewidth_field: Option<&[f64]>,
    nrows: usize,
    ncols: usize,
    density: f64,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Vec<GeoStreamline> {
    let Some(field) =
        SphereVelocityField::new(lon_grid, lat_grid, u, v, linewidth_field, nrows, ncols)
    else {
        return Vec::new();
    };
    let Some(viewport) = StreamMaskBox::new(
        &field,
        density,
        projection,
        center_lon,
        lonlim,
        latlim,
        boundinglat,
    ) else {
        return Vec::new();
    };
    viewport.integrate_all(&field)
}
