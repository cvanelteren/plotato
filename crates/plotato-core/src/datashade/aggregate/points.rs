use super::super::*;

pub(in super::super) fn resolve_bounds(
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    require_finite_values: bool,
    cfg: &DatashadeConfig,
) -> Result<ResolvedBounds, CoreError> {
    let linear_x = matches!(cfg.xscale, ScaleKind::Linear);
    let linear_y = matches!(cfg.yscale, ScaleKind::Linear);

    let (x_bounds, y_bounds, has_data) = match (cfg.x_range, cfg.y_range) {
        (Some(xr), Some(yr)) => (xr, yr, !x.is_empty()),
        (xr_opt, yr_opt) => {
            let mut xmin = f64::INFINITY;
            let mut xmax = f64::NEG_INFINITY;
            let mut ymin = f64::INFINITY;
            let mut ymax = f64::NEG_INFINITY;
            let mut any_valid = false;

            if linear_x && linear_y {
                if require_finite_values {
                    let vals = values.unwrap_or(&[]);
                    for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                        if xi.is_finite() && yi.is_finite() && vi.is_finite() {
                            if xi < xmin {
                                xmin = xi;
                            }
                            if xi > xmax {
                                xmax = xi;
                            }
                            if yi < ymin {
                                ymin = yi;
                            }
                            if yi > ymax {
                                ymax = yi;
                            }
                            any_valid = true;
                        }
                    }
                } else {
                    for (&xi, &yi) in x.iter().zip(y.iter()) {
                        if xi.is_finite() && yi.is_finite() {
                            if xi < xmin {
                                xmin = xi;
                            }
                            if xi > xmax {
                                xmax = xi;
                            }
                            if yi < ymin {
                                ymin = yi;
                            }
                            if yi > ymax {
                                ymax = yi;
                            }
                            any_valid = true;
                        }
                    }
                }
            } else {
                for i in 0..x.len() {
                    let xi = x[i];
                    let yi = y[i];
                    if require_finite_values && !values.is_some_and(|v| v[i].is_finite()) {
                        continue;
                    }
                    if !in_scale_domain(xi, &cfg.xscale) || !in_scale_domain(yi, &cfg.yscale) {
                        continue;
                    }
                    let tx = scale_forward(xi, &cfg.xscale);
                    let ty = scale_forward(yi, &cfg.yscale);
                    if tx.is_finite() && ty.is_finite() {
                        if xi < xmin {
                            xmin = xi;
                        }
                        if xi > xmax {
                            xmax = xi;
                        }
                        if yi < ymin {
                            ymin = yi;
                        }
                        if yi > ymax {
                            ymax = yi;
                        }
                        any_valid = true;
                    }
                }
            }

            let xr = match xr_opt {
                Some(r) => r,
                None if any_valid => {
                    if xmin == xmax {
                        expand_degenerate_range(xmin, &cfg.xscale)
                    } else {
                        (xmin, xmax)
                    }
                }
                None => default_empty_range(&cfg.xscale),
            };
            let yr = match yr_opt {
                Some(r) => r,
                None if any_valid => {
                    if ymin == ymax {
                        expand_degenerate_range(ymin, &cfg.yscale)
                    } else {
                        (ymin, ymax)
                    }
                }
                None => default_empty_range(&cfg.yscale),
            };
            (xr, yr, any_valid)
        }
    };

    if !in_scale_domain(x_bounds.0, &cfg.xscale) || !in_scale_domain(x_bounds.1, &cfg.xscale) {
        return Err(CoreError::InvalidSpec(format!(
            "datashade x_bounds {:?} are outside the domain of xscale {:?}",
            x_bounds, cfg.xscale
        )));
    }
    if !in_scale_domain(y_bounds.0, &cfg.yscale) || !in_scale_domain(y_bounds.1, &cfg.yscale) {
        return Err(CoreError::InvalidSpec(format!(
            "datashade y_bounds {:?} are outside the domain of yscale {:?}",
            y_bounds, cfg.yscale
        )));
    }

    let tx0 = scale_forward(x_bounds.0, &cfg.xscale);
    let tx1 = scale_forward(x_bounds.1, &cfg.xscale);
    let ty0 = scale_forward(y_bounds.0, &cfg.yscale);
    let ty1 = scale_forward(y_bounds.1, &cfg.yscale);

    if !tx0.is_finite() || !tx1.is_finite() || tx0 >= tx1 {
        return Err(CoreError::InvalidSpec(format!(
            "datashade x_bounds {:?} are invalid under xscale {:?}",
            x_bounds, cfg.xscale
        )));
    }
    if !ty0.is_finite() || !ty1.is_finite() || ty0 >= ty1 {
        return Err(CoreError::InvalidSpec(format!(
            "datashade y_bounds {:?} are invalid under yscale {:?}",
            y_bounds, cfg.yscale
        )));
    }

    Ok(ResolvedBounds {
        x_bounds,
        y_bounds,
        tx0,
        tx1,
        ty0,
        ty1,
        has_data,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_grid(
    values: Vec<f64>,
    counts: Vec<u64>,
    nx: usize,
    ny: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    total_binned: u64,
    agg: DatashadeAgg,
    cfg_vmin: Option<f64>,
    cfg_vmax: Option<f64>,
) -> DatashadeGrid {
    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for (&v, &c) in values.iter().zip(counts.iter()) {
        if c > 0 && v.is_finite() {
            if v < data_min {
                data_min = v;
            }
            if v > data_max {
                data_max = v;
            }
        }
    }
    if !data_min.is_finite() || !data_max.is_finite() {
        data_min = 0.0;
        data_max = 1.0;
    }
    let mut vmin = cfg_vmin.unwrap_or(data_min);
    let mut vmax = cfg_vmax.unwrap_or(data_max);
    if vmin > vmax {
        std::mem::swap(&mut vmin, &mut vmax);
    }
    DatashadeGrid {
        values,
        counts,
        nx,
        ny,
        x_bounds,
        y_bounds,
        vmin,
        vmax,
        total_binned,
        agg,
    }
}

/// Aggregate 2D point cloud `(x, y)` (with optional `values`) onto a `ny × nx` raster grid.
///
/// Row `0` corresponds to `y_bounds.1` (top / north) and row `ny - 1` corresponds to
/// `y_bounds.0` (bottom / south), matching Plotato's [`SeriesSpec::GeoRaster`] orientation.
pub fn aggregate_points(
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

    let mut counts = vec![0u64; n_cells];
    let mut total_binned = 0u64;

    macro_rules! map_coords {
        ($xi:expr, $yi:expr) => {{
            if linear_both {
                if $xi >= tx0 && $xi <= tx1 && $yi >= ty0 && $yi <= ty1 {
                    let col = ((($xi - tx0) * inv_dx) as usize).min(nx_max);
                    let iy = ((($yi - ty0) * inv_dy) as usize).min(ny_max);
                    Some((ny_max - iy) * nx + col)
                } else {
                    None
                }
            } else if in_scale_domain($xi, &cfg.xscale) && in_scale_domain($yi, &cfg.yscale) {
                let tx = scale_forward($xi, &cfg.xscale);
                let ty = scale_forward($yi, &cfg.yscale);
                if tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1 {
                    let col = (((tx - tx0) * inv_dx) as usize).min(nx_max);
                    let iy = (((ty - ty0) * inv_dy) as usize).min(ny_max);
                    Some((ny_max - iy) * nx + col)
                } else {
                    None
                }
            } else {
                None
            }
        }};
    }

    let out_values = match cfg.agg {
        DatashadeAgg::Count => {
            if linear_both {
                // Ultra-tight branchless hot loop for 10M+ point linear count aggregation.
                for (&xi, &yi) in x.iter().zip(y.iter()) {
                    if xi >= tx0 && xi <= tx1 && yi >= ty0 && yi <= ty1 {
                        let col = (((xi - tx0) * inv_dx) as usize).min(nx_max);
                        let iy = (((yi - ty0) * inv_dy) as usize).min(ny_max);
                        let idx = (ny_max - iy) * nx + col;
                        counts[idx] += 1;
                        total_binned += 1;
                    }
                }
            } else {
                for (&xi, &yi) in x.iter().zip(y.iter()) {
                    if let Some(idx) = map_coords!(xi, yi) {
                        counts[idx] += 1;
                        total_binned += 1;
                    }
                }
            }
            counts
                .iter()
                .map(|&c| if c > 0 { c as f64 } else { f64::NAN })
                .collect()
        }
        DatashadeAgg::Any => {
            for (&xi, &yi) in x.iter().zip(y.iter()) {
                if let Some(idx) = map_coords!(xi, yi) {
                    counts[idx] += 1;
                    total_binned += 1;
                }
            }
            counts
                .iter()
                .map(|&c| if c > 0 { 1.0 } else { f64::NAN })
                .collect()
        }
        DatashadeAgg::Sum => {
            let vals = vals_opt.ok_or_else(|| CoreError::InvalidSpec("Sum needs values".into()))?;
            let mut sums = vec![0.0_f64; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    counts[idx] += 1;
                    sums[idx] += vi;
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    sums[i] = f64::NAN;
                }
            }
            sums
        }
        DatashadeAgg::Mean => {
            let vals =
                vals_opt.ok_or_else(|| CoreError::InvalidSpec("Mean needs values".into()))?;
            let mut mean = vec![0.0_f64; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    let c = counts[idx] + 1;
                    counts[idx] = c;
                    mean[idx] += (vi - mean[idx]) / (c as f64);
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    mean[i] = f64::NAN;
                }
            }
            mean
        }
        DatashadeAgg::Min => {
            let vals = vals_opt.ok_or_else(|| CoreError::InvalidSpec("Min needs values".into()))?;
            let mut mins = vec![f64::INFINITY; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    counts[idx] += 1;
                    if vi < mins[idx] {
                        mins[idx] = vi;
                    }
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    mins[i] = f64::NAN;
                }
            }
            mins
        }
        DatashadeAgg::Max => {
            let vals = vals_opt.ok_or_else(|| CoreError::InvalidSpec("Max needs values".into()))?;
            let mut maxs = vec![f64::NEG_INFINITY; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    counts[idx] += 1;
                    if vi > maxs[idx] {
                        maxs[idx] = vi;
                    }
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    maxs[i] = f64::NAN;
                }
            }
            maxs
        }
        DatashadeAgg::Std => {
            let vals = vals_opt.ok_or_else(|| CoreError::InvalidSpec("Std needs values".into()))?;
            // Welford online variance algorithm (numerically stable for 1e9 + tiny).
            let mut mean = vec![0.0_f64; n_cells];
            let mut m2 = vec![0.0_f64; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    let c = counts[idx] + 1;
                    counts[idx] = c;
                    let delta = vi - mean[idx];
                    let new_mean = mean[idx] + delta / (c as f64);
                    let delta2 = vi - new_mean;
                    mean[idx] = new_mean;
                    m2[idx] += delta * delta2;
                    total_binned += 1;
                }
            }
            let mut stds = vec![f64::NAN; n_cells];
            for i in 0..n_cells {
                let c = counts[i];
                if c > 0 {
                    stds[i] = (m2[i] / (c as f64)).max(0.0).sqrt();
                }
            }
            stds
        }
    };

    Ok(finalize_grid(
        out_values,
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
