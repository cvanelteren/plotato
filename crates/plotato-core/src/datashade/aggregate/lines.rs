use super::super::*;
use super::points::{finalize_grid, resolve_bounds};

/// Liang-Barsky parametric segment clipping against `[xmin, xmax] × [ymin, ymax]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn liang_barsky_clip(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let checks = [
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ];

    for (p, q) in checks {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }

    let cx0 = (x0 + t0 * dx).clamp(xmin, xmax);
    let cy0 = (y0 + t0 * dy).clamp(ymin, ymax);
    let cx1 = (x0 + t1 * dx).clamp(xmin, xmax);
    let cy1 = (y0 + t1 * dy).clamp(ymin, ymax);
    Some((cx0, cy0, cx1, cy1, t0, t1))
}

/// Mutable pixel accumulator supporting all [`DatashadeAgg`] modes for line rasterization.
struct GridAccumulator {
    agg: DatashadeAgg,
    counts: Vec<u64>,
    primary: Vec<f64>,
    m2: Vec<f64>,
    total_binned: u64,
}

impl GridAccumulator {
    fn new(agg: DatashadeAgg, n_cells: usize) -> Self {
        let primary = match agg {
            DatashadeAgg::Count | DatashadeAgg::Any => Vec::new(),
            DatashadeAgg::Sum | DatashadeAgg::Mean | DatashadeAgg::Std => vec![0.0; n_cells],
            DatashadeAgg::Min => vec![f64::INFINITY; n_cells],
            DatashadeAgg::Max => vec![f64::NEG_INFINITY; n_cells],
        };
        let m2 = if agg == DatashadeAgg::Std {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        Self {
            agg,
            counts: vec![0u64; n_cells],
            primary,
            m2,
            total_binned: 0,
        }
    }

    #[inline]
    fn push(&mut self, idx: usize, val: f64) {
        self.total_binned += 1;
        match self.agg {
            DatashadeAgg::Count | DatashadeAgg::Any => {
                self.counts[idx] += 1;
            }
            DatashadeAgg::Sum => {
                self.counts[idx] += 1;
                self.primary[idx] += val;
            }
            DatashadeAgg::Mean => {
                let c = self.counts[idx] + 1;
                self.counts[idx] = c;
                self.primary[idx] += (val - self.primary[idx]) / (c as f64);
            }
            DatashadeAgg::Min => {
                self.counts[idx] += 1;
                if val < self.primary[idx] {
                    self.primary[idx] = val;
                }
            }
            DatashadeAgg::Max => {
                self.counts[idx] += 1;
                if val > self.primary[idx] {
                    self.primary[idx] = val;
                }
            }
            DatashadeAgg::Std => {
                let c = self.counts[idx] + 1;
                self.counts[idx] = c;
                let delta = val - self.primary[idx];
                let new_mean = self.primary[idx] + delta / (c as f64);
                let delta2 = val - new_mean;
                self.primary[idx] = new_mean;
                self.m2[idx] += delta * delta2;
            }
        }
    }

    fn finish(self, n_cells: usize) -> (Vec<f64>, Vec<u64>, u64) {
        let counts = self.counts;
        let total = self.total_binned;
        let values = match self.agg {
            DatashadeAgg::Count => counts
                .iter()
                .map(|&c| if c > 0 { c as f64 } else { f64::NAN })
                .collect(),
            DatashadeAgg::Any => counts
                .iter()
                .map(|&c| if c > 0 { 1.0 } else { f64::NAN })
                .collect(),
            DatashadeAgg::Sum | DatashadeAgg::Mean | DatashadeAgg::Min | DatashadeAgg::Max => {
                let mut out = self.primary;
                for i in 0..n_cells {
                    if counts[i] == 0 {
                        out[i] = f64::NAN;
                    }
                }
                out
            }
            DatashadeAgg::Std => {
                let mut out = vec![f64::NAN; n_cells];
                for i in 0..n_cells {
                    if counts[i] > 0 {
                        out[i] = (self.m2[i] / (counts[i] as f64)).max(0.0).sqrt();
                    }
                }
                out
            }
        };
        (values, counts, total)
    }
}

/// Rasterize polylines `(x, y)` (splitting cleanly on `NaN`/`Inf`) onto a `ny × nx` grid.
///
/// Segments are clipped against the grid bounds via Liang-Barsky before integer Bresenham
/// stepping, and shared interior vertices between consecutive segments in the same polyline
/// are deduplicated so vertices are never double-counted.
pub fn aggregate_lines(
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
) -> Result<DatashadeGrid, CoreError> {
    validate_config(cfg)?;
    let vals_opt = validate_point_inputs(x, y, values, cfg.agg)?;
    let bounds = resolve_bounds(x, y, vals_opt, cfg.agg.requires_values(), cfg)?;

    let nx = cfg.nx;
    let ny = cfg.ny;
    let n_cells = nx * ny;

    if !bounds.has_data || x.is_empty() {
        return Ok(DatashadeGrid {
            values: vec![f64::NAN; n_cells],
            counts: vec![0u64; n_cells],
            nx,
            ny,
            x_bounds: bounds.x_bounds,
            y_bounds: bounds.y_bounds,
            vmin: cfg.vmin.unwrap_or(0.0),
            vmax: cfg.vmax.unwrap_or(1.0),
            total_binned: 0,
            agg: cfg.agg,
        });
    }

    let tx0 = bounds.tx0;
    let tx1 = bounds.tx1;
    let ty0 = bounds.ty0;
    let ty1 = bounds.ty1;
    let inv_dx = (nx as f64) / (tx1 - tx0);
    let inv_dy = (ny as f64) / (ty1 - ty0);
    let nx_max = nx - 1;
    let ny_max = ny - 1;
    let linear_both =
        matches!(cfg.xscale, ScaleKind::Linear) && matches!(cfg.yscale, ScaleKind::Linear);
    let need_vals = cfg.agg.requires_values();

    let to_pixel = |tx: f64, ty: f64| -> (isize, isize) {
        let col = (((tx - tx0) * inv_dx) as usize).min(nx_max) as isize;
        let iy = (((ty - ty0) * inv_dy) as usize).min(ny_max);
        let row = (ny_max - iy) as isize;
        (col, row)
    };

    let mut acc = GridAccumulator::new(cfg.agg, n_cells);

    if x.len() == 1 {
        let valid_domain = linear_both
            || (in_scale_domain(x[0], &cfg.xscale) && in_scale_domain(y[0], &cfg.yscale));
        if valid_domain {
            let tx = if linear_both {
                x[0]
            } else {
                scale_forward(x[0], &cfg.xscale)
            };
            let ty = if linear_both {
                y[0]
            } else {
                scale_forward(y[0], &cfg.yscale)
            };
            let v = vals_opt.map_or(1.0, |vs| vs[0]);
            if tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1 && (!need_vals || v.is_finite()) {
                let (c, r) = to_pixel(tx, ty);
                acc.push((r as usize) * nx + (c as usize), v);
            }
        }
        let (values, counts, total_binned) = acc.finish(n_cells);
        return Ok(finalize_grid(
            values,
            counts,
            nx,
            ny,
            bounds.x_bounds,
            bounds.y_bounds,
            total_binned,
            cfg.agg,
            cfg.vmin,
            cfg.vmax,
        ));
    }

    let mut prev_end_pixel: Option<(isize, isize)> = None;

    for i in 0..(x.len() - 1) {
        let ax_raw = x[i];
        let ay_raw = y[i];
        let bx_raw = x[i + 1];
        let by_raw = y[i + 1];

        let (ax, ay, bx, by) = if linear_both {
            (ax_raw, ay_raw, bx_raw, by_raw)
        } else {
            if !in_scale_domain(ax_raw, &cfg.xscale)
                || !in_scale_domain(ay_raw, &cfg.yscale)
                || !in_scale_domain(bx_raw, &cfg.xscale)
                || !in_scale_domain(by_raw, &cfg.yscale)
            {
                prev_end_pixel = None;
                continue;
            }
            (
                scale_forward(ax_raw, &cfg.xscale),
                scale_forward(ay_raw, &cfg.yscale),
                scale_forward(bx_raw, &cfg.xscale),
                scale_forward(by_raw, &cfg.yscale),
            )
        };

        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            prev_end_pixel = None;
            continue;
        }

        let (va, vb) = if let Some(vs) = vals_opt {
            let a = vs[i];
            let b = vs[i + 1];
            if need_vals && (!a.is_finite() || !b.is_finite()) {
                prev_end_pixel = None;
                continue;
            }
            (a, b)
        } else {
            (1.0, 1.0)
        };

        let Some((cx0, cy0, cx1, cy1, t0, t1)) =
            liang_barsky_clip(ax, ay, bx, by, tx0, tx1, ty0, ty1)
        else {
            prev_end_pixel = None;
            continue;
        };

        let (mut c0, mut r0) = to_pixel(cx0, cy0);
        let (c1, r1) = to_pixel(cx1, cy1);
        let skip_first = t0 == 0.0 && prev_end_pixel == Some((c0, r0));

        let dc = (c1 - c0).abs();
        let dr = (r1 - r0).abs();
        let sc: isize = if c0 < c1 { 1 } else { -1 };
        let sr: isize = if r0 < r1 { 1 } else { -1 };
        let steps = dc.max(dr);
        let mut err = dc - dr;

        let v_start = va + t0 * (vb - va);
        let v_end = va + t1 * (vb - va);

        for step in 0..=steps {
            if !(step == 0 && skip_first) {
                let frac = if steps == 0 {
                    0.0
                } else {
                    (step as f64) / (steps as f64)
                };
                let val = if need_vals {
                    v_start + frac * (v_end - v_start)
                } else {
                    1.0
                };
                acc.push((r0 as usize) * nx + (c0 as usize), val);
            }
            if c0 == c1 && r0 == r1 {
                break;
            }
            let e2 = 2 * err;
            if e2 > -dr {
                err -= dr;
                c0 += sc;
            }
            if e2 < dc {
                err += dc;
                r0 += sr;
            }
        }

        prev_end_pixel = if t1 == 1.0 { Some((c1, r1)) } else { None };
    }

    let (values, counts, total_binned) = acc.finish(n_cells);
    Ok(finalize_grid(
        values,
        counts,
        nx,
        ny,
        bounds.x_bounds,
        bounds.y_bounds,
        total_binned,
        cfg.agg,
        cfg.vmin,
        cfg.vmax,
    ))
}
