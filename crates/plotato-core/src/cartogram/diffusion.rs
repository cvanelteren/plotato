use std::f64::consts::PI;

use super::feature_area_centroid;

// ---------------------------------------------------------------------------
// Gastner-Newman 2004 Diffusion-Based Contiguous Area Cartogram (2D DCT-II)
// ---------------------------------------------------------------------------

fn point_in_ring(px: f64, py: f64, ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = ring[i][0];
        let yi = ring[i][1];
        let xj = ring[j][0];
        let yj = ring[j][1];
        let intersect =
            ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-30) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn subdivide_ring(ring: &[[f64; 2]], max_edge: f64) -> Vec<[f64; 2]> {
    if ring.len() < 3 || max_edge <= 0.0 {
        return ring.to_vec();
    }
    let mut out = Vec::with_capacity(ring.len() * 2);
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        out.push(a);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        if len > max_edge {
            let steps = (len / max_edge).ceil().min(24.0) as usize;
            for k in 1..steps {
                let t = (k as f64) / (steps as f64);
                out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            }
        }
    }
    out
}

/// Precomputed 1D cosine/sine tables for fast O(N^3) 2D DCT-II / IDCT / IDST on `N <= 96`.
struct DctTables {
    n: usize,
    cos_fwd: Vec<f64>, // [k * n + i] = cos(pi * k * (i + 0.5) / n)
    sin_inv: Vec<f64>, // [k * n + i] = sin(pi * k * (i + 0.5) / n)
}

impl DctTables {
    fn new(n: usize) -> Self {
        let mut cos_fwd = vec![0.0; n * n];
        let mut sin_inv = vec![0.0; n * n];
        let nf = n as f64;
        for k in 0..n {
            for i in 0..n {
                let ang = PI * (k as f64) * ((i as f64) + 0.5) / nf;
                cos_fwd[k * n + i] = ang.cos();
                sin_inv[k * n + i] = ang.sin();
            }
        }
        Self {
            n,
            cos_fwd,
            sin_inv,
        }
    }

    /// 2D forward DCT-II (unnormalized: `F(kx, ky) = sum_{x,y} f(x,y) cos_x cos_y`).
    fn dct2(&self, grid: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut tmp = vec![0.0; n * n];
        // Transform along x (columns)
        for y in 0..n {
            let row = &grid[y * n..(y + 1) * n];
            for kx in 0..n {
                let c_row = &self.cos_fwd[kx * n..(kx + 1) * n];
                let mut sum = 0.0;
                for x in 0..n {
                    sum += row[x] * c_row[x];
                }
                tmp[y * n + kx] = sum;
            }
        }
        // Transform along y (rows)
        let mut out = vec![0.0; n * n];
        let scale = 4.0 / ((n * n) as f64);
        for ky in 0..n {
            let c_row = &self.cos_fwd[ky * n..(ky + 1) * n];
            let wy = if ky == 0 { 0.5 } else { 1.0 };
            for kx in 0..n {
                let wx = if kx == 0 { 0.5 } else { 1.0 };
                let mut sum = 0.0;
                for y in 0..n {
                    sum += tmp[y * n + kx] * c_row[y];
                }
                out[ky * n + kx] = sum * scale * wx * wy;
            }
        }
        out
    }

    /// Evaluate diffused `rho(x, y, t)` and gradient `(drho_dx, drho_dy)` on the cell-center grid.
    fn eval_diffused_fields(
        &self,
        spec: &[f64],
        t: f64,
        lx: f64,
        ly: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let mut r_hat = vec![0.0; n * n];
        let mut gx_hat = vec![0.0; n * n];
        let mut gy_hat = vec![0.0; n * n];
        for ky in 0..n {
            let wy = PI * (ky as f64) / ly;
            let wy2 = wy * wy;
            for kx in 0..n {
                let wx = PI * (kx as f64) / lx;
                let decay = (-(wx * wx + wy2) * t).exp();
                let c = spec[ky * n + kx] * decay;
                r_hat[ky * n + kx] = c;
                gx_hat[ky * n + kx] = -wx * c;
                gy_hat[ky * n + kx] = -wy * c;
            }
        }

        // Inverse separable transforms:
        // rho  : cos(kx) * cos(ky)
        // dr/dx: sin(kx) * cos(ky)
        // dr/dy: cos(kx) * sin(ky)
        let mut tmp_r = vec![0.0; n * n];
        let mut tmp_gx = vec![0.0; n * n];
        let mut tmp_gy = vec![0.0; n * n];

        for ky in 0..n {
            for x in 0..n {
                let mut sr = 0.0;
                let mut sgx = 0.0;
                let mut sgy = 0.0;
                for kx in 0..n {
                    let cx = self.cos_fwd[kx * n + x];
                    let sx = self.sin_inv[kx * n + x];
                    let idx = ky * n + kx;
                    sr += r_hat[idx] * cx;
                    sgx += gx_hat[idx] * sx;
                    sgy += gy_hat[idx] * cx;
                }
                tmp_r[ky * n + x] = sr;
                tmp_gx[ky * n + x] = sgx;
                tmp_gy[ky * n + x] = sgy;
            }
        }

        let mut rho = vec![0.0; n * n];
        let mut drx = vec![0.0; n * n];
        let mut dry = vec![0.0; n * n];
        for y in 0..n {
            for x in 0..n {
                let mut sr = 0.0;
                let mut sgx = 0.0;
                let mut sgy = 0.0;
                for ky in 0..n {
                    let cy = self.cos_fwd[ky * n + y];
                    let sy = self.sin_inv[ky * n + y];
                    let idx = ky * n + x;
                    sr += tmp_r[idx] * cy;
                    sgx += tmp_gx[idx] * cy;
                    sgy += tmp_gy[idx] * sy;
                }
                rho[y * n + x] = sr;
                drx[y * n + x] = sgx;
                dry[y * n + x] = sgy;
            }
        }
        (rho, drx, dry)
    }
}

#[allow(clippy::too_many_arguments)]
fn bilinear_velocity(
    x: f64,
    y: f64,
    x0: f64,
    y0: f64,
    lx: f64,
    ly: f64,
    n: usize,
    rho: &[f64],
    drx: &[f64],
    dry: &[f64],
) -> [f64; 2] {
    let nf = n as f64;
    let gx = ((x - x0) / lx * nf - 0.5).clamp(0.0, nf - 1.000_001);
    let gy = ((y - y0) / ly * nf - 0.5).clamp(0.0, nf - 1.000_001);
    let ix = gx.floor() as usize;
    let iy = gy.floor() as usize;
    let ix1 = (ix + 1).min(n - 1);
    let iy1 = (iy + 1).min(n - 1);
    let tx = gx - (ix as f64);
    let ty = gy - (iy as f64);

    let interp = |field: &[f64]| {
        let v00 = field[iy * n + ix];
        let v10 = field[iy * n + ix1];
        let v01 = field[iy1 * n + ix];
        let v11 = field[iy1 * n + ix1];
        (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
    };

    let r = interp(rho).max(1e-4);
    let gx_v = interp(drx);
    let gy_v = interp(dry);
    [-gx_v / r, -gy_v / r]
}

fn mean_relative_area_error(areas: &[f64], values: &[f64]) -> (f64, Vec<f64>) {
    let sum_a: f64 = areas.iter().copied().filter(|a| *a > 0.0).sum();
    let sum_v: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if sum_a <= 1e-12 || sum_v <= 1e-12 {
        return (0.0, vec![0.0; areas.len()]);
    }
    let mut target_areas = Vec::with_capacity(areas.len());
    let mut err_sum = 0.0;
    let mut count = 0usize;
    for (&a, &v) in areas.iter().zip(values.iter()) {
        let ta = if v.is_finite() && v > 0.0 {
            sum_a * (v / sum_v)
        } else {
            a
        };
        target_areas.push(ta);
        if ta > 1e-12 && v.is_finite() && v > 0.0 {
            err_sum += (a - ta).abs() / ta;
            count += 1;
        }
    }
    let mean_err = if count > 0 {
        err_sum / (count as f64)
    } else {
        0.0
    };
    (mean_err, target_areas)
}

/// Rings belonging to a single cartogram feature.
pub(super) type FeatureRings = Vec<Vec<[f64; 2]>>;

/// Output tuple from [`solve_contiguous_cartogram`].
pub(super) type CartogramSolution = (Vec<FeatureRings>, f64, f64, Vec<f64>, Vec<f64>);

/// Run iterative Gastner-Newman 2D diffusion deformation over projected polygon rings.
pub fn solve_contiguous_cartogram(
    feature_rings: &[FeatureRings],
    values: &[f64],
    grid_size: usize,
    passes: usize,
) -> CartogramSolution {
    let n_grid = grid_size.clamp(24, 96);
    let n_passes = passes.clamp(1, 6);

    // Compute initial bounding box & edge subdivision scale
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for rings in feature_rings {
        for r in rings {
            for p in r {
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_y = min_y.min(p[1]);
                max_y = max_y.max(p[1]);
            }
        }
    }
    if !min_x.is_finite() || max_x <= min_x || max_y <= min_y {
        let zeros = vec![0.0; feature_rings.len()];
        return (feature_rings.to_vec(), 0.0, 0.0, zeros.clone(), zeros);
    }

    let max_edge = (max_x - min_x).max(max_y - min_y) / 28.0;
    let mut deformed: Vec<Vec<Vec<[f64; 2]>>> = feature_rings
        .iter()
        .map(|rings| rings.iter().map(|r| subdivide_ring(r, max_edge)).collect())
        .collect();

    let init_areas: Vec<f64> = deformed
        .iter()
        .map(|r| feature_area_centroid(r).0)
        .collect();
    let (initial_err, target_areas) = mean_relative_area_error(&init_areas, values);

    let tables = DctTables::new(n_grid);

    for _pass in 0..n_passes {
        let cur_areas: Vec<f64> = deformed
            .iter()
            .map(|r| feature_area_centroid(r).0)
            .collect();
        let sum_a: f64 = cur_areas.iter().copied().filter(|a| *a > 0.0).sum();
        let sum_v: f64 = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if sum_a <= 1e-12 || sum_v <= 1e-12 {
            break;
        }

        // Bounding box with generous 35% sea padding (Neumann boundary cushion)
        let mut bx0 = f64::INFINITY;
        let mut bx1 = f64::NEG_INFINITY;
        let mut by0 = f64::INFINITY;
        let mut by1 = f64::NEG_INFINITY;
        let mut feat_bboxes: Vec<[f64; 4]> = Vec::with_capacity(deformed.len());
        for rings in &deformed {
            let mut fx0 = f64::INFINITY;
            let mut fx1 = f64::NEG_INFINITY;
            let mut fy0 = f64::INFINITY;
            let mut fy1 = f64::NEG_INFINITY;
            for r in rings {
                for p in r {
                    fx0 = fx0.min(p[0]);
                    fx1 = fx1.max(p[0]);
                    fy0 = fy0.min(p[1]);
                    fy1 = fy1.max(p[1]);
                }
            }
            bx0 = bx0.min(fx0);
            bx1 = bx1.max(fx1);
            by0 = by0.min(fy0);
            by1 = by1.max(fy1);
            feat_bboxes.push([fx0, fy0, fx1, fy1]);
        }
        let span_x = (bx1 - bx0).max(1e-6);
        let span_y = (by1 - by0).max(1e-6);
        let pad_x = 0.35 * span_x;
        let pad_y = 0.35 * span_y;
        let x0 = bx0 - pad_x;
        let y0 = by0 - pad_y;
        let lx = span_x + 2.0 * pad_x;
        let ly = span_y + 2.0 * pad_y;

        // Per-feature target density relative to current area (mean density = 1.0)
        let densities: Vec<f64> = cur_areas
            .iter()
            .zip(values.iter())
            .map(|(&a, &v)| {
                if a > 1e-12 && v.is_finite() && v > 0.0 {
                    ((v / sum_v) / (a / sum_a)).clamp(0.08, 12.0)
                } else {
                    1.0
                }
            })
            .collect();

        // Rasterize density field onto n_grid x n_grid cell centers (sea = 1.0)
        let mut rho0 = vec![1.0_f64; n_grid * n_grid];
        let dx = lx / (n_grid as f64);
        let dy = ly / (n_grid as f64);
        for iy in 0..n_grid {
            let py = y0 + ((iy as f64) + 0.5) * dy;
            for ix in 0..n_grid {
                let px = x0 + ((ix as f64) + 0.5) * dx;
                for (f_idx, rings) in deformed.iter().enumerate() {
                    let bb = feat_bboxes[f_idx];
                    if px < bb[0] || px > bb[2] || py < bb[1] || py > bb[3] {
                        continue;
                    }
                    if rings.iter().any(|r| point_in_ring(px, py, r)) {
                        rho0[iy * n_grid + ix] = densities[f_idx];
                        break;
                    }
                }
            }
        }

        // Precompute 2D DCT-II spectrum once per pass
        let spec = tables.dct2(&rho0);

        // Adaptive exponential time schedule from t = 0 to t_max where diffusion relaxes
        let l_scale = lx.max(ly);
        let t_max = 0.08 * l_scale * l_scale;
        let n_steps = 18usize;
        let mut times = Vec::with_capacity(n_steps + 1);
        times.push(0.0);
        for s in 1..=n_steps {
            let frac = (s as f64) / (n_steps as f64);
            times.push(t_max * frac * frac * frac);
        }

        // Advect all polygon vertices simultaneously through the smooth velocity field (RK2 midpoint)
        for s in 0..n_steps {
            let t0 = times[s];
            let t1 = times[s + 1];
            let dt = t1 - t0;
            let tm = 0.5 * (t0 + t1);
            let (rho_a, gx_a, gy_a) = tables.eval_diffused_fields(&spec, t0, lx, ly);
            let (rho_m, gx_m, gy_m) = tables.eval_diffused_fields(&spec, tm, lx, ly);

            for rings in &mut deformed {
                for ring in rings {
                    for p in ring.iter_mut() {
                        let v0 = bilinear_velocity(
                            p[0], p[1], x0, y0, lx, ly, n_grid, &rho_a, &gx_a, &gy_a,
                        );
                        let mx = p[0] + 0.5 * dt * v0[0];
                        let my = p[1] + 0.5 * dt * v0[1];
                        let vm =
                            bilinear_velocity(mx, my, x0, y0, lx, ly, n_grid, &rho_m, &gx_m, &gy_m);
                        p[0] = (p[0] + dt * vm[0]).clamp(x0 + 1e-6, x0 + lx - 1e-6);
                        p[1] = (p[1] + dt * vm[1]).clamp(y0 + 1e-6, y0 + ly - 1e-6);
                    }
                }
            }
        }
    }

    let final_areas: Vec<f64> = deformed
        .iter()
        .map(|r| feature_area_centroid(r).0)
        .collect();
    let (final_err, _) = mean_relative_area_error(&final_areas, values);

    (deformed, initial_err, final_err, final_areas, target_areas)
}
