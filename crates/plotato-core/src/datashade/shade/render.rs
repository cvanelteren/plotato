use super::super::*;
use super::transfer::compute_transfer;

/// Choose an automatic circular dilation radius `0..=max_spread_px` based on 8-neighbor
/// occupancy sparsity (matching Datashader's `tf.dynspread`).
fn compute_dynspread_radius(rgba: &[u8], nx: usize, ny: usize, max_spread_px: usize) -> usize {
    if max_spread_px == 0 || nx == 0 || ny == 0 {
        return 0;
    }
    let mut populated = 0u64;
    let mut connected = 0u64;
    for r in 0..ny {
        let r_lo = r.saturating_sub(1);
        let r_hi = (r + 1).min(ny - 1);
        for c in 0..nx {
            if rgba[(r * nx + c) * 4 + 3] == 0 {
                continue;
            }
            populated += 1;
            let c_lo = c.saturating_sub(1);
            let c_hi = (c + 1).min(nx - 1);
            let mut has_neighbor = false;
            'nbr: for nr in r_lo..=r_hi {
                for nc in c_lo..=c_hi {
                    if (nr != r || nc != c) && rgba[(nr * nx + nc) * 4 + 3] > 0 {
                        has_neighbor = true;
                        break 'nbr;
                    }
                }
            }
            if has_neighbor {
                connected += 1;
            }
        }
    }
    if populated == 0 {
        return 0;
    }
    let frac = (connected as f64) / (populated as f64);
    if frac >= 0.5 {
        0
    } else if frac < 0.05 {
        max_spread_px
    } else if frac < 0.20 {
        2usize.min(max_spread_px)
    } else {
        1usize.min(max_spread_px)
    }
}

/// Circular morphological dilation that preserves original peaks and smoothly composites
/// neighbor colors onto surrounding transparent cells without dark-halo artifacts.
fn apply_circular_spread(rgba: &[u8], nx: usize, ny: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || nx == 0 || ny == 0 {
        return rgba.to_vec();
    }
    let r_i = radius as isize;
    let r2 = r_i * r_i;
    let mut offsets: Vec<(isize, isize)> = Vec::new();
    for dr in -r_i..=r_i {
        for dc in -r_i..=r_i {
            if dr * dr + dc * dc <= r2 && (dr != 0 || dc != 0) {
                offsets.push((dr, dc));
            }
        }
    }

    let n_cells = nx * ny;
    let mut sum_r = vec![0.0_f32; n_cells];
    let mut sum_g = vec![0.0_f32; n_cells];
    let mut sum_b = vec![0.0_f32; n_cells];
    let mut sum_w = vec![0.0_f32; n_cells];
    let mut max_a = vec![0u8; n_cells];

    for r in 0..ny {
        let row_off = r * nx;
        for c in 0..nx {
            let src_idx = (row_off + c) * 4;
            let sa = rgba[src_idx + 3];
            if sa == 0 {
                continue;
            }
            let sr = rgba[src_idx] as f32;
            let sg = rgba[src_idx + 1] as f32;
            let sb = rgba[src_idx + 2] as f32;
            let w = sa as f32;

            for &(dr, dc) in &offsets {
                let nr = (r as isize) + dr;
                let nc = (c as isize) + dc;
                if nr >= 0 && nr < (ny as isize) && nc >= 0 && nc < (nx as isize) {
                    let dst = (nr as usize) * nx + (nc as usize);
                    sum_r[dst] += sr * w;
                    sum_g[dst] += sg * w;
                    sum_b[dst] += sb * w;
                    sum_w[dst] += w;
                    if sa > max_a[dst] {
                        max_a[dst] = sa;
                    }
                }
            }
        }
    }

    let mut out = rgba.to_vec();
    for i in 0..n_cells {
        let base = i * 4;
        if out[base + 3] == 0 && max_a[i] > 0 && sum_w[i] > 0.0 {
            let inv_w = 1.0 / sum_w[i];
            out[base] = (sum_r[i] * inv_w).round().clamp(0.0, 255.0) as u8;
            out[base + 1] = (sum_g[i] * inv_w).round().clamp(0.0, 255.0) as u8;
            out[base + 2] = (sum_b[i] * inv_w).round().clamp(0.0, 255.0) as u8;
            out[base + 3] = max_a[i];
        }
    }
    out
}

/// Shade a [`DatashadeGrid`] into a straight RGBA8 raster buffer with transparent empty pixels.
pub fn shade_grid(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    how: DatashadeHow,
    spread_px: usize,
    dynspread: bool,
    alpha: f32,
) -> DatashadeRgba {
    shade_grid_inner(grid, cmap, how, spread_px, dynspread, 3, alpha, 0.15)
}

/// Shade a [`DatashadeGrid`] using all shading parameters from [`DatashadeConfig`].
pub fn shade_grid_with_options(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    cfg: &DatashadeConfig,
) -> DatashadeRgba {
    shade_grid_inner(
        grid,
        cmap,
        cfg.how,
        cfg.spread_px,
        cfg.dynspread,
        cfg.max_spread_px,
        cfg.alpha,
        cfg.min_alpha,
    )
}

/// Validated shading helper returning `Err` on invalid `gamma`, `alpha`, or `min_alpha`.
pub fn try_shade_grid(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    cfg: &DatashadeConfig,
) -> Result<DatashadeRgba, CoreError> {
    if !cfg.alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "datashade alpha must be finite, got {}",
            cfg.alpha
        )));
    }
    if !cfg.min_alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "datashade min_alpha must be finite, got {}",
            cfg.min_alpha
        )));
    }
    if let DatashadeHow::Power(gamma) = cfg.how
        && (!gamma.is_finite() || gamma <= 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade power gamma must be finite and > 0, got {gamma}"
        )));
    }
    Ok(shade_grid_with_options(grid, cmap, cfg))
}

#[allow(clippy::too_many_arguments)]
fn shade_grid_inner(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    how: DatashadeHow,
    spread_px: usize,
    dynspread: bool,
    max_spread_px: usize,
    alpha: f32,
    min_alpha: f32,
) -> DatashadeRgba {
    let nx = grid.nx;
    let ny = grid.ny;
    let n_cells = nx * ny;
    let eff_alpha = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let eff_min_alpha = if min_alpha.is_finite() {
        min_alpha.clamp(0.0, 1.0)
    } else {
        0.15
    };

    let mut rgba = vec![0u8; n_cells * 4];
    if grid.total_binned == 0 || eff_alpha <= 0.0 {
        return DatashadeRgba {
            rgba,
            nx,
            ny,
            x_bounds: grid.x_bounds,
            y_bounds: grid.y_bounds,
            vmin: grid.vmin,
            vmax: grid.vmax,
            total_binned: grid.total_binned,
            cmap: cmap.name.clone(),
            colorbar_lut: None,
            colorbar_log_scale: false,
        };
    }

    let transfer = compute_transfer(&grid.values, &grid.counts, grid.vmin, grid.vmax, how);
    let norm = transfer.norm;
    let colorbar_log_scale = transfer.cbar_log_scale;

    // Precompute a 256-entry colormap LUT once.
    let mut lut = [[0u8; 4]; 256];
    for (idx, slot) in lut.iter_mut().enumerate() {
        *slot = cmap.sample(idx as f64 / 255.0).to_rgba8();
    }

    let colorbar_lut = transfer.cbar_curve.map(|curve| {
        let mut out = Vec::with_capacity(256);
        for &t in &curve {
            let idx = ((t.clamp(0.0, 1.0) * 255.0).round() as usize).min(255);
            let [r, g, b, _] = lut[idx];
            out.push([r, g, b, 255]);
        }
        out
    });

    let alpha_span = 1.0 - eff_min_alpha;
    for (i, &t) in norm.iter().enumerate().take(n_cells) {
        if t.is_finite() {
            let lut_idx = ((t * 255.0).round() as usize).min(255);
            let [r, g, b, ca] = lut[lut_idx];
            let a_f = (eff_min_alpha + alpha_span * t) * eff_alpha * ((ca as f32) / 255.0);
            let mut a8 = (a_f.clamp(0.0, 1.0) * 255.0).round() as u8;
            if eff_alpha > 0.0 && eff_min_alpha > 0.0 && ca > 0 {
                a8 = a8.max(1);
            }
            let base = i * 4;
            rgba[base] = r;
            rgba[base + 1] = g;
            rgba[base + 2] = b;
            rgba[base + 3] = a8;
        }
    }

    let radius = if spread_px > 0 {
        spread_px
    } else if dynspread {
        compute_dynspread_radius(&rgba, nx, ny, max_spread_px)
    } else {
        0
    };
    if radius > 0 {
        rgba = apply_circular_spread(&rgba, nx, ny, radius);
    }

    DatashadeRgba {
        rgba,
        nx,
        ny,
        x_bounds: grid.x_bounds,
        y_bounds: grid.y_bounds,
        vmin: grid.vmin,
        vmax: grid.vmax,
        total_binned: grid.total_binned,
        cmap: cmap.name.clone(),
        colorbar_lut,
        colorbar_log_scale,
    }
}

/// Build a discrete RGBA LUT representing `colors` for categorical colorbars.
///
/// Preserves the exact per-category colors 1:1 so discrete colorbar rendering indexes
/// each category band without interpolating across adjacent categories.
pub(in super::super) fn build_categorical_colorbar_lut(colors: &[[u8; 4]]) -> Option<Vec<[u8; 4]>> {
    if colors.is_empty() {
        return None;
    }
    Some(
        colors
            .iter()
            .map(|&[r, g, b, a]| [r, g, b, if a == 0 { 0 } else { 255 }])
            .collect(),
    )
}

/// Aggregate and shade categorical 2D points `(x, y, categories)` with per-category RGBA colors.
///
/// Accumulates alpha-weighted RGB sums and total pixel density in a single O(N) pass,
/// maps total density through `cfg.how` to determine pixel opacity, and composites distinct
/// category colors cleanly with transparent empty cells.
pub fn aggregate_categorical_points(
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
) -> Result<DatashadeRgba, CoreError> {
    validate_config(cfg)?;
    if x.len() != y.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "datashade x.len() ({}) != y.len() ({})",
            x.len(),
            y.len()
        )));
    }
    if categories.len() != x.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "datashade categories.len() ({}) != x.len() ({})",
            categories.len(),
            x.len()
        )));
    }
    if colors.is_empty() && !x.is_empty() {
        return Err(CoreError::InvalidSpec(
            "datashade categorical colors must be non-empty".to_string(),
        ));
    }

    // Validate all category indices upfront (including out-of-view points).
    let n_colors = colors.len();
    for &cat in categories {
        if (cat as usize) >= n_colors {
            return Err(CoreError::InvalidSpec(format!(
                "datashade category index {cat} out of bounds for {n_colors} colors"
            )));
        }
    }

    let bounds = resolve_bounds(x, y, None, false, cfg)?;
    let nx = cfg.nx;
    let ny = cfg.ny;
    let n_cells = nx * ny;
    let cbar_lut = build_categorical_colorbar_lut(colors);

    if !bounds.has_data || x.is_empty() {
        return Ok(DatashadeRgba {
            rgba: vec![0u8; n_cells * 4],
            nx,
            ny,
            x_bounds: bounds.x_bounds,
            y_bounds: bounds.y_bounds,
            vmin: 0.0,
            vmax: n_colors.max(1) as f64,
            total_binned: 0,
            cmap: "categorical".to_string(),
            colorbar_lut: cbar_lut,
            colorbar_log_scale: false,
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

    let color_rgbw: Vec<[f64; 4]> = colors
        .iter()
        .map(|&[r, g, b, a]| {
            let w = (a as f64) / 255.0;
            [(r as f64) * w, (g as f64) * w, (b as f64) * w, w]
        })
        .collect();

    let mut counts = vec![0u64; n_cells];
    let mut sum_r = vec![0.0_f64; n_cells];
    let mut sum_g = vec![0.0_f64; n_cells];
    let mut sum_b = vec![0.0_f64; n_cells];
    let mut sum_w = vec![0.0_f64; n_cells];
    let mut total_binned = 0u64;

    if linear_both {
        for ((&xi, &yi), &cat) in x.iter().zip(y.iter()).zip(categories.iter()) {
            if xi >= tx0 && xi <= tx1 && yi >= ty0 && yi <= ty1 {
                let [rw, gw, bw, w] = color_rgbw[cat as usize];
                let col = (((xi - tx0) * inv_dx) as usize).min(nx_max);
                let iy = (((yi - ty0) * inv_dy) as usize).min(ny_max);
                let idx = (ny_max - iy) * nx + col;
                counts[idx] += 1;
                sum_r[idx] += rw;
                sum_g[idx] += gw;
                sum_b[idx] += bw;
                sum_w[idx] += w;
                total_binned += 1;
            }
        }
    } else {
        for ((&xi, &yi), &cat) in x.iter().zip(y.iter()).zip(categories.iter()) {
            if !in_scale_domain(xi, &cfg.xscale) || !in_scale_domain(yi, &cfg.yscale) {
                continue;
            }
            let tx = scale_forward(xi, &cfg.xscale);
            let ty = scale_forward(yi, &cfg.yscale);
            if tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1 {
                let [rw, gw, bw, w] = color_rgbw[cat as usize];
                let col = (((tx - tx0) * inv_dx) as usize).min(nx_max);
                let iy = (((ty - ty0) * inv_dy) as usize).min(ny_max);
                let idx = (ny_max - iy) * nx + col;
                counts[idx] += 1;
                sum_r[idx] += rw;
                sum_g[idx] += gw;
                sum_b[idx] += bw;
                sum_w[idx] += w;
                total_binned += 1;
            }
        }
    }

    let count_vals: Vec<f64> = counts
        .iter()
        .map(|&c| if c > 0 { c as f64 } else { f64::NAN })
        .collect();
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &c in &counts {
        if c > 0 {
            let cf = c as f64;
            if cf < vmin {
                vmin = cf;
            }
            if cf > vmax {
                vmax = cf;
            }
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        vmin = 0.0;
        vmax = 1.0;
    }

    let eff_alpha = cfg.alpha.clamp(0.0, 1.0);
    let eff_min_alpha = cfg.min_alpha.clamp(0.0, 1.0);
    let alpha_span = 1.0 - eff_min_alpha;
    let mut rgba = vec![0u8; n_cells * 4];

    if total_binned > 0 && eff_alpha > 0.0 {
        let norm = compute_transfer(&count_vals, &counts, vmin, vmax, cfg.how).norm;
        for i in 0..n_cells {
            let c = counts[i];
            if c > 0 && norm[i].is_finite() && sum_w[i] > 0.0 {
                let inv_w = 1.0 / sum_w[i];
                let r = (sum_r[i] * inv_w).round().clamp(0.0, 255.0) as u8;
                let g = (sum_g[i] * inv_w).round().clamp(0.0, 255.0) as u8;
                let b = (sum_b[i] * inv_w).round().clamp(0.0, 255.0) as u8;
                let mean_cat_a = (sum_w[i] / (c as f64)) as f32;
                let a_f = (eff_min_alpha + alpha_span * norm[i]) * eff_alpha * mean_cat_a;
                let mut a8 = (a_f.clamp(0.0, 1.0) * 255.0).round() as u8;
                if eff_alpha > 0.0 && eff_min_alpha > 0.0 && mean_cat_a > 0.0 {
                    a8 = a8.max(1);
                }
                let base = i * 4;
                rgba[base] = r;
                rgba[base + 1] = g;
                rgba[base + 2] = b;
                rgba[base + 3] = a8;
            }
        }

        let radius = if cfg.spread_px > 0 {
            cfg.spread_px
        } else if cfg.dynspread {
            compute_dynspread_radius(&rgba, nx, ny, cfg.max_spread_px)
        } else {
            0
        };
        if radius > 0 {
            rgba = apply_circular_spread(&rgba, nx, ny, radius);
        }
    }

    Ok(DatashadeRgba {
        rgba,
        nx,
        ny,
        x_bounds: bounds.x_bounds,
        y_bounds: bounds.y_bounds,
        vmin,
        vmax,
        total_binned,
        cmap: "categorical".to_string(),
        colorbar_lut: cbar_lut,
        colorbar_log_scale: false,
    })
}
