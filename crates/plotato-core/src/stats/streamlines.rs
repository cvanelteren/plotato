use super::Streamline;

/// RK2 bidirectional streamline integration on a bilinearly interpolated `(u, v)` vector field
/// with an isotropic occupancy mask grid of `(30 * density) x (30 * density)`.
pub fn compute_streamlines(
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density: f64,
) -> Vec<Streamline> {
    compute_streamlines_xy(x, y, u, v, nrows, ncols, density, density)
}

/// RK2 bidirectional streamline integration on a bilinearly interpolated `(u, v)` vector field
/// with an anisotropic occupancy mask grid of `(30 * density_x) x (30 * density_y)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_streamlines_xy(
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density_x: f64,
    density_y: f64,
) -> Vec<Streamline> {
    let Some(n_cells) = nrows.checked_mul(ncols) else {
        return Vec::new();
    };
    if nrows < 2 || ncols < 2 || u.len() != n_cells || v.len() != n_cells {
        return Vec::new();
    }

    let yg_owned: Vec<f64>;
    let (xg, yg): (&[f64], &[f64]) = if x.len() == ncols && y.len() == nrows {
        (x, y)
    } else if x.len() == n_cells && y.len() == n_cells {
        yg_owned = (0..nrows).map(|r| y[r * ncols]).collect();
        (&x[..ncols], &yg_owned)
    } else {
        return Vec::new();
    };

    if xg.iter().any(|v| !v.is_finite()) || yg.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let x_asc = xg.windows(2).all(|w| w[1] > w[0]);
    let x_desc = xg.windows(2).all(|w| w[1] < w[0]);
    let y_asc = yg.windows(2).all(|w| w[1] > w[0]);
    let y_desc = yg.windows(2).all(|w| w[1] < w[0]);
    if (!x_asc && !x_desc) || (!y_asc && !y_desc) {
        return Vec::new();
    }

    let xmin = xg[0].min(xg[ncols - 1]);
    let xmax = xg[0].max(xg[ncols - 1]);
    let ymin = yg[0].min(yg[nrows - 1]);
    let ymax = yg[0].max(yg[nrows - 1]);
    let dx = xmax - xmin;
    let dy = ymax - ymin;
    if dx <= 0.0 || dy <= 0.0 {
        return Vec::new();
    }

    let mut max_speed = 0.0_f64;
    for (&ui, &vi) in u.iter().zip(v.iter()) {
        if ui.is_finite() && vi.is_finite() {
            max_speed = max_speed.max(ui.hypot(vi));
        }
    }
    if max_speed <= 0.0 || !max_speed.is_finite() {
        return Vec::new();
    }
    let stagnation = max_speed * 1e-6;

    let find_cell = |coords: &[f64], asc: bool, val: f64| -> (usize, f64) {
        let len = coords.len();
        if asc {
            if val <= coords[0] {
                return (0, 0.0);
            }
            if val >= coords[len - 1] {
                return (len - 2, 1.0);
            }
            let idx = coords
                .partition_point(|&c| c <= val)
                .saturating_sub(1)
                .min(len - 2);
            let t = ((val - coords[idx]) / (coords[idx + 1] - coords[idx])).clamp(0.0, 1.0);
            (idx, t)
        } else {
            if val >= coords[0] {
                return (0, 0.0);
            }
            if val <= coords[len - 1] {
                return (len - 2, 1.0);
            }
            let idx = coords
                .partition_point(|&c| c >= val)
                .saturating_sub(1)
                .min(len - 2);
            let t = ((val - coords[idx]) / (coords[idx + 1] - coords[idx])).clamp(0.0, 1.0);
            (idx, t)
        }
    };

    let sample_uv = |px: f64, py: f64| -> Option<(f64, f64)> {
        if !px.is_finite() || !py.is_finite() || px < xmin || px > xmax || py < ymin || py > ymax {
            return None;
        }
        let (c, tx) = find_cell(xg, x_asc, px);
        let (r, ty) = find_cell(yg, y_asc, py);
        let i00 = r * ncols + c;
        let i10 = r * ncols + c + 1;
        let i01 = (r + 1) * ncols + c;
        let i11 = (r + 1) * ncols + c + 1;

        let u00 = u[i00];
        let u10 = u[i10];
        let u01 = u[i01];
        let u11 = u[i11];
        let v00 = v[i00];
        let v10 = v[i10];
        let v01 = v[i01];
        let v11 = v[i11];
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
        Some((uu, vv))
    };

    let dx_d = if density_x.is_finite() && density_x > 0.0 {
        density_x.clamp(0.1, 10.0)
    } else {
        1.0
    };
    let dy_d = if density_y.is_finite() && density_y > 0.0 {
        density_y.clamp(0.1, 10.0)
    } else {
        dx_d
    };
    let mask_nx = ((30.0 * dx_d).round() as usize).clamp(3, 300);
    let mask_ny = ((30.0 * dy_d).round() as usize).clamp(3, 300);
    let mut mask = vec![false; mask_nx * mask_ny];

    let to_mask_cell = |px: f64, py: f64| -> Option<(usize, usize)> {
        if px < xmin || px > xmax || py < ymin || py > ymax {
            return None;
        }
        let mx = (((px - xmin) / dx) * mask_nx as f64)
            .floor()
            .clamp(0.0, (mask_nx - 1) as f64) as usize;
        let my = (((py - ymin) / dy) * mask_ny as f64)
            .floor()
            .clamp(0.0, (mask_ny - 1) as f64) as usize;
        Some((mx, my))
    };

    let clip_to_domain = |x0: f64, y0: f64, x1: f64, y1: f64| -> [f64; 2] {
        let mut t = 1.0_f64;
        let sdx = x1 - x0;
        let sdy = y1 - y0;
        if x1 < xmin && sdx.abs() > 1e-30 {
            t = t.min((xmin - x0) / sdx);
        } else if x1 > xmax && sdx.abs() > 1e-30 {
            t = t.min((xmax - x0) / sdx);
        }
        if y1 < ymin && sdy.abs() > 1e-30 {
            t = t.min((ymin - y0) / sdy);
        } else if y1 > ymax && sdy.abs() > 1e-30 {
            t = t.min((ymax - y0) / sdy);
        }
        t = t.clamp(0.0, 1.0);
        [
            (x0 + t * sdx).clamp(xmin, xmax),
            (y0 + t * sdy).clamp(ymin, ymax),
        ]
    };

    let mask_max = mask_nx.max(mask_ny);
    let ds_n = 0.25 / mask_max as f64;
    let max_steps = (mask_max * 8).max(500);

    type TraceResult = (Vec<[f64; 2]>, Vec<f64>, Vec<(usize, usize)>);
    let trace_dir = |start_x: f64,
                     start_y: f64,
                     dir: f64,
                     mask: &[bool],
                     other_trail: &[(usize, usize)]|
     -> TraceResult {
        let mut pts = Vec::new();
        let mut spds = Vec::new();
        let Some(start_cell) = to_mask_cell(start_x, start_y) else {
            return (pts, spds, Vec::new());
        };
        let mut trail = vec![start_cell];
        let mut cur_x = start_x;
        let mut cur_y = start_y;
        let mut cur_cell = start_cell;

        for _ in 0..max_steps {
            let Some((u1, v1)) = sample_uv(cur_x, cur_y) else {
                break;
            };
            let sp1 = u1.hypot(v1);
            let spn1 = (u1 / dx).hypot(v1 / dy);
            if sp1 <= stagnation || spn1 <= 1e-30 {
                break;
            }
            let dt1 = dir * ds_n / spn1;
            let xm = cur_x + 0.5 * dt1 * u1;
            let ym = cur_y + 0.5 * dt1 * v1;
            let Some((u2, v2)) = sample_uv(xm, ym) else {
                // Midpoint crossed domain boundary: step to boundary along (u1, v1) and stop.
                let next_x = cur_x + dt1 * u1;
                let next_y = cur_y + dt1 * v1;
                let clipped = clip_to_domain(cur_x, cur_y, next_x, next_y);
                if (clipped[0] - cur_x).hypot(clipped[1] - cur_y) > 1e-15 {
                    let end_sp = sample_uv(clipped[0], clipped[1])
                        .map(|(uu, vv)| uu.hypot(vv))
                        .unwrap_or(sp1);
                    pts.push(clipped);
                    spds.push(end_sp);
                }
                break;
            };
            let sp2 = u2.hypot(v2);
            let spn2 = (u2 / dx).hypot(v2 / dy);
            if sp2 <= stagnation || spn2 <= 1e-30 {
                break;
            }
            let dt2 = dir * ds_n / spn2;
            let next_x = cur_x + dt2 * u2;
            let next_y = cur_y + dt2 * v2;

            if next_x < xmin || next_x > xmax || next_y < ymin || next_y > ymax {
                let clipped = clip_to_domain(cur_x, cur_y, next_x, next_y);
                if (clipped[0] - cur_x).hypot(clipped[1] - cur_y) > 1e-15 {
                    let end_sp = sample_uv(clipped[0], clipped[1])
                        .map(|(uu, vv)| uu.hypot(vv))
                        .unwrap_or(sp2);
                    pts.push(clipped);
                    spds.push(end_sp);
                }
                break;
            }

            let Some(next_cell) = to_mask_cell(next_x, next_y) else {
                break;
            };

            if next_cell != cur_cell {
                if mask[next_cell.1 * mask_nx + next_cell.0] {
                    break;
                }
                let self_prefix = trail.len().saturating_sub(3);
                if trail[..self_prefix].contains(&next_cell) {
                    break;
                }
                if other_trail.len() > 3 && other_trail[3..].contains(&next_cell) {
                    break;
                }
                trail.push(next_cell);
                cur_cell = next_cell;
            }

            let next_sp = sample_uv(next_x, next_y)
                .map(|(uu, vv)| uu.hypot(vv))
                .unwrap_or(sp2);
            pts.push([next_x, next_y]);
            spds.push(next_sp);
            cur_x = next_x;
            cur_y = next_y;
        }

        (pts, spds, trail)
    };

    // Spiral seed order from boundary inward so streamlines fill the domain evenly.
    let mut seeds = Vec::with_capacity(mask_nx * mask_ny);
    let mut top = 0usize;
    let mut bottom = mask_ny;
    let mut left = 0usize;
    let mut right = mask_nx;
    while left < right && top < bottom {
        for c in left..right {
            seeds.push((c, top));
        }
        top += 1;
        for r in top..bottom {
            seeds.push((right - 1, r));
        }
        right -= 1;
        if top < bottom {
            for c in (left..right).rev() {
                seeds.push((c, bottom - 1));
            }
            bottom -= 1;
        }
        if left < right {
            for r in (top..bottom).rev() {
                seeds.push((left, r));
            }
            left += 1;
        }
    }

    let mut out = Vec::new();
    for (mx, my) in seeds {
        if mask[my * mask_nx + mx] {
            continue;
        }
        let seed_x = xmin + (mx as f64 + 0.5) * dx / mask_nx as f64;
        let seed_y = ymin + (my as f64 + 0.5) * dy / mask_ny as f64;
        let Some((su, sv)) = sample_uv(seed_x, seed_y) else {
            continue;
        };
        let seed_sp = su.hypot(sv);
        if seed_sp <= stagnation {
            continue;
        }

        let (fwd_pts, fwd_spds, fwd_trail) = trace_dir(seed_x, seed_y, 1.0, &mask, &[]);
        let (mut back_pts, mut back_spds, back_trail) =
            trace_dir(seed_x, seed_y, -1.0, &mask, &fwd_trail);

        back_pts.reverse();
        back_spds.reverse();
        back_pts.push([seed_x, seed_y]);
        back_spds.push(seed_sp);
        back_pts.extend(fwd_pts);
        back_spds.extend(fwd_spds);

        if back_pts.len() < 2 {
            continue;
        }
        // Skip very short stub streamlines (matching Matplotlib/UltraPlot `minlength` behavior)
        let norm_len: f64 = back_pts
            .windows(2)
            .map(|w| ((w[1][0] - w[0][0]) / dx).hypot((w[1][1] - w[0][1]) / dy))
            .sum();
        if norm_len < 0.08 {
            continue;
        }

        for &(cx, cy) in fwd_trail.iter().chain(back_trail.iter()) {
            mask[cy * mask_nx + cx] = true;
        }

        out.push(Streamline {
            points: back_pts,
            speeds: back_spds,
        });
    }

    out
}
