//! Transfer functions, spreading, shading, and categorical aggregation.

use super::*;

/// Evaluate a scalar transfer function for a single value `v` over `[vmin, vmax]` (used for
/// both pixel shading and exact colorbar LUT generation).
#[inline]
fn eval_analytic_transfer(v: f64, vmin: f64, vmax: f64, how: DatashadeHow) -> f64 {
    let span = vmax - vmin;
    if !span.is_finite() || span <= 0.0 {
        return 1.0;
    }
    match how {
        DatashadeHow::Linear | DatashadeHow::EqHist => ((v - vmin) / span).clamp(0.0, 1.0),
        DatashadeHow::Log => {
            if vmin > 0.0 {
                let lo_ln = vmin.ln();
                let hi_ln = vmax.ln();
                let ln_span = hi_ln - lo_ln;
                if ln_span > 0.0 && ln_span.is_finite() {
                    ((v.max(vmin).ln() - lo_ln) / ln_span).clamp(0.0, 1.0)
                } else {
                    ((v - vmin) / span).clamp(0.0, 1.0)
                }
            } else if vmin == 0.0 {
                let denom = span.ln_1p();
                if denom > 0.0 && denom.is_finite() {
                    ((v - vmin).max(0.0).ln_1p() / denom).clamp(0.0, 1.0)
                } else {
                    ((v - vmin) / span).clamp(0.0, 1.0)
                }
            } else {
                let scale = (span * 0.05).max(f64::MIN_POSITIVE);
                let a_lo = (vmin / scale).asinh();
                let a_hi = (vmax / scale).asinh();
                let a_span = a_hi - a_lo;
                if a_span > 0.0 && a_span.is_finite() {
                    (((v / scale).asinh() - a_lo) / a_span).clamp(0.0, 1.0)
                } else {
                    ((v - vmin) / span).clamp(0.0, 1.0)
                }
            }
        }
        DatashadeHow::Cbrt => {
            let c_lo = vmin.cbrt();
            let c_hi = vmax.cbrt();
            let c_span = c_hi - c_lo;
            if c_span > 0.0 && c_span.is_finite() {
                ((v.cbrt() - c_lo) / c_span).clamp(0.0, 1.0)
            } else {
                ((v - vmin) / span).clamp(0.0, 1.0)
            }
        }
        DatashadeHow::Power(gamma) => {
            let u = ((v - vmin) / span).clamp(0.0, 1.0);
            if gamma.is_finite() && gamma > 0.0 {
                u.powf(gamma).clamp(0.0, 1.0)
            } else {
                u
            }
        }
    }
}

pub(super) fn compute_eqhist_counting(
    valid_indices: &[usize],
    counts: &[u64],
    min_c: u64,
    max_c: u64,
    norm: &mut [f32],
) -> Vec<(f64, f64)> {
    let n_valid = valid_indices.len();
    let table_len = (max_c - min_c + 1) as usize;
    let mut hist = vec![0usize; table_len];
    for &i in valid_indices {
        hist[(counts[i] - min_c) as usize] += 1;
    }
    let first_end = hist[0];
    let last_start = n_valid - hist[table_len - 1];
    let lo_rank = 0.5 * ((first_end - 1) as f64);
    let hi_rank = 0.5 * ((last_start + n_valid - 1) as f64);
    let rank_span = hi_rank - lo_rank;

    let mut rank_lut = vec![0.0_f32; table_len];
    let mut knots = Vec::new();
    let mut start = 0usize;
    for (offset, &freq) in hist.iter().enumerate() {
        if freq == 0 {
            continue;
        }
        let end = start + freq;
        let mid = 0.5 * ((start + end - 1) as f64);
        let t = if rank_span > 0.0 {
            ((mid - lo_rank) / rank_span).clamp(0.0, 1.0)
        } else {
            1.0
        };
        knots.push(((min_c + offset as u64) as f64, t));
        rank_lut[offset] = t as f32;
        start = end;
    }
    for &i in valid_indices {
        norm[i] = rank_lut[(counts[i] - min_c) as usize];
    }
    knots
}

pub(super) fn compute_eqhist_sort(
    valid_indices: &[usize],
    values: &[f64],
    norm: &mut [f32],
) -> Vec<(f64, f64)> {
    let n_valid = valid_indices.len();
    let mut pairs: Vec<(f64, usize)> = valid_indices.iter().map(|&i| (values[i], i)).collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let first_val = pairs[0].0;
    let mut first_end = 1usize;
    while first_end < n_valid && pairs[first_end].0 == first_val {
        first_end += 1;
    }
    let last_val = pairs[n_valid - 1].0;
    let mut last_start = n_valid - 1;
    while last_start > 0 && pairs[last_start - 1].0 == last_val {
        last_start -= 1;
    }
    let lo_rank = 0.5 * ((first_end - 1) as f64);
    let hi_rank = 0.5 * ((last_start + n_valid - 1) as f64);
    let rank_span = hi_rank - lo_rank;

    let mut knots = Vec::new();
    let mut start = 0usize;
    while start < n_valid {
        let v = pairs[start].0;
        let mut end = start + 1;
        while end < n_valid && pairs[end].0 == v {
            end += 1;
        }
        let mid = 0.5 * ((start + end - 1) as f64);
        let t = if rank_span > 0.0 {
            ((mid - lo_rank) / rank_span).clamp(0.0, 1.0)
        } else {
            1.0
        };
        knots.push((v, t));
        for &(_, idx) in &pairs[start..end] {
            norm[idx] = t as f32;
        }
        start = end;
    }
    knots
}

fn build_eqhist_cbar_curve(knots: &[(f64, f64)], cbar_val_at: impl Fn(usize) -> f64) -> [f64; 256] {
    let mut curve = [0.0_f64; 256];
    for (k, slot) in curve.iter_mut().enumerate() {
        let vk = cbar_val_at(k);
        let pos = knots.partition_point(|&(kv, _)| kv < vk);
        *slot = if pos == 0 {
            knots[0].1
        } else if pos >= knots.len() {
            knots[knots.len() - 1].1
        } else {
            let (v0, t0) = knots[pos - 1];
            let (v1, t1) = knots[pos];
            let dv = v1 - v0;
            if dv > 0.0 {
                (t0 + ((vk - v0) / dv) * (t1 - t0)).clamp(0.0, 1.0)
            } else {
                t1
            }
        };
    }
    curve
}

/// Result of transfer computation: per-pixel normalized `[0, 1]` intensities (`f32::NAN` for
/// empty cells) plus an optional 256-entry warped colorbar transfer curve `t_bar[k] ∈ [0, 1]`
/// for linearly spaced colorbar positions `k = 0..256`.
pub(super) struct TransferOutput {
    pub(super) norm: Vec<f32>,
    cbar_curve: Option<[f64; 256]>,
    cbar_log_scale: bool,
}

/// Compute normalized intensities `t ∈ [0, 1]` for every populated pixel (`counts[i] > 0`).
/// Empty pixels receive `f32::NAN`.
pub(super) fn compute_transfer(
    values: &[f64],
    counts: &[u64],
    vmin: f64,
    vmax: f64,
    how: DatashadeHow,
) -> TransferOutput {
    let n = values.len();
    let mut norm = vec![f32::NAN; n];

    let mut valid_indices = Vec::new();
    for i in 0..n {
        if counts[i] > 0 && values[i].is_finite() {
            valid_indices.push(i);
        }
    }
    let n_valid = valid_indices.len();
    if n_valid == 0 {
        return TransferOutput {
            norm,
            cbar_curve: None,
            cbar_log_scale: false,
        };
    }

    let span = vmax - vmin;
    if !span.is_finite() || span <= 0.0 {
        // Uniform single-value grid (e.g. `Any` or equal counts): shade at full intensity,
        // and return a uniform colorbar curve at 1.0 so the colorbar matches the pixel hue.
        for &i in &valid_indices {
            norm[i] = 1.0;
        }
        return TransferOutput {
            norm,
            cbar_curve: Some([1.0; 256]),
            cbar_log_scale: false,
        };
    }

    match how {
        DatashadeHow::EqHist => {
            // For positive skewed distributions (`vmax / vmin >= 20`), sample the EqHist
            // colorbar LUT along a logarithmic guide coordinate so small counts (e.g. count=2
            // when vmax=10000) resolve cleanly on the colorbar rather than collapsing into bin 0.
            let use_log_cbar = vmin > 0.0 && (vmax / vmin) >= 20.0;
            let log_lo = if use_log_cbar { vmin.ln() } else { 0.0 };
            let log_span = if use_log_cbar {
                vmax.ln() - log_lo
            } else {
                0.0
            };
            let cbar_val_at = |k: usize| -> f64 {
                let u = k as f64 / 255.0;
                if use_log_cbar {
                    (log_lo + u * log_span).exp()
                } else {
                    vmin + u * span
                }
            };

            if n_valid <= 1_000_000 {
                // Fast O(n + max_count) counting-table EqHist path for Count grids with
                // max count <= 2^20; produces bit-identical ranks and colorbar knots to sorting.
                const MAX_COUNT_TABLE: u64 = 1 << 20;
                let mut is_small_count_grid = true;
                let mut min_c = u64::MAX;
                let mut max_c = 0u64;
                for &i in &valid_indices {
                    let c = counts[i];
                    if c == 0 || c > MAX_COUNT_TABLE || values[i] != (c as f64) {
                        is_small_count_grid = false;
                        break;
                    }
                    if c < min_c {
                        min_c = c;
                    }
                    if c > max_c {
                        max_c = c;
                    }
                }

                let knots = if is_small_count_grid && min_c <= max_c {
                    compute_eqhist_counting(&valid_indices, counts, min_c, max_c, &mut norm)
                } else {
                    compute_eqhist_sort(&valid_indices, values, &mut norm)
                };

                let curve = build_eqhist_cbar_curve(&knots, cbar_val_at);
                TransferOutput {
                    norm,
                    cbar_curve: Some(curve),
                    cbar_log_scale: use_log_cbar,
                }
            } else {
                // Fast 4096-bin fine CDF histogram for gigantic rasters (> 1M valid pixels).
                const NBINS: usize = 4096;
                let mut hist = vec![0u64; NBINS];
                let inv_span = ((NBINS - 1) as f64) / span;
                for &i in &valid_indices {
                    let b = (((values[i] - vmin) * inv_span).clamp(0.0, (NBINS - 1) as f64)
                        as usize)
                        .min(NBINS - 1);
                    hist[b] += 1;
                }
                let mut cdf = vec![0.0_f64; NBINS];
                let mut acc = 0u64;
                for b in 0..NBINS {
                    acc += hist[b];
                    cdf[b] = acc as f64;
                }
                let c_lo = cdf.iter().copied().find(|&c| c > 0.0).unwrap_or(0.0);
                let c_hi = (n_valid as f64).max(c_lo + 1.0);
                let c_span = c_hi - c_lo;
                for &i in &valid_indices {
                    let b = (((values[i] - vmin) * inv_span).clamp(0.0, (NBINS - 1) as f64)
                        as usize)
                        .min(NBINS - 1);
                    norm[i] = ((cdf[b] - c_lo) / c_span).clamp(0.0, 1.0) as f32;
                }
                let mut curve = [0.0_f64; 256];
                for (k, slot) in curve.iter_mut().enumerate() {
                    let vk = cbar_val_at(k);
                    let b = (((vk - vmin) * inv_span).clamp(0.0, (NBINS - 1) as f64) as usize)
                        .min(NBINS - 1);
                    *slot = ((cdf[b] - c_lo) / c_span).clamp(0.0, 1.0);
                }
                TransferOutput {
                    norm,
                    cbar_curve: Some(curve),
                    cbar_log_scale: use_log_cbar,
                }
            }
        }
        DatashadeHow::Linear => {
            let inv_span = 1.0 / span;
            for &i in &valid_indices {
                norm[i] = ((values[i] - vmin) * inv_span).clamp(0.0, 1.0) as f32;
            }
            TransferOutput {
                norm,
                cbar_curve: None,
                cbar_log_scale: false,
            }
        }
        DatashadeHow::Log => {
            for &i in &valid_indices {
                norm[i] = eval_analytic_transfer(values[i], vmin, vmax, how) as f32;
            }
            if vmin > 0.0 {
                // Multiplicative log matches `ColorNorm::Log` exactly — no warped LUT needed.
                TransferOutput {
                    norm,
                    cbar_curve: None,
                    cbar_log_scale: true,
                }
            } else {
                let mut curve = [0.0_f64; 256];
                for (k, slot) in curve.iter_mut().enumerate() {
                    let vk = vmin + (k as f64 / 255.0) * span;
                    *slot = eval_analytic_transfer(vk, vmin, vmax, how);
                }
                TransferOutput {
                    norm,
                    cbar_curve: Some(curve),
                    cbar_log_scale: false,
                }
            }
        }
        DatashadeHow::Cbrt | DatashadeHow::Power(_) => {
            for &i in &valid_indices {
                norm[i] = eval_analytic_transfer(values[i], vmin, vmax, how) as f32;
            }
            let mut curve = [0.0_f64; 256];
            for (k, slot) in curve.iter_mut().enumerate() {
                let vk = vmin + (k as f64 / 255.0) * span;
                *slot = eval_analytic_transfer(vk, vmin, vmax, how);
            }
            TransferOutput {
                norm,
                cbar_curve: Some(curve),
                cbar_log_scale: false,
            }
        }
    }
}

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
pub(super) fn build_categorical_colorbar_lut(colors: &[[u8; 4]]) -> Option<Vec<[u8; 4]>> {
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

    let mut counts = vec![0u64; n_cells];
    let mut sum_r = vec![0.0_f64; n_cells];
    let mut sum_g = vec![0.0_f64; n_cells];
    let mut sum_b = vec![0.0_f64; n_cells];
    let mut sum_w = vec![0.0_f64; n_cells];
    let mut total_binned = 0u64;

    for i in 0..x.len() {
        let xi = x[i];
        let yi = y[i];
        let (tx, ty) = if linear_both {
            (xi, yi)
        } else {
            if !in_scale_domain(xi, &cfg.xscale) || !in_scale_domain(yi, &cfg.yscale) {
                continue;
            }
            (
                scale_forward(xi, &cfg.xscale),
                scale_forward(yi, &cfg.yscale),
            )
        };
        if tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1 {
            let cat = categories[i] as usize;
            let [r, g, b, a] = colors[cat];
            let w = (a as f64) / 255.0;
            let col = (((tx - tx0) * inv_dx) as usize).min(nx_max);
            let iy = (((ty - ty0) * inv_dy) as usize).min(ny_max);
            let idx = (ny_max - iy) * nx + col;
            counts[idx] += 1;
            sum_r[idx] += (r as f64) * w;
            sum_g[idx] += (g as f64) * w;
            sum_b[idx] += (b as f64) * w;
            sum_w[idx] += w;
            total_binned += 1;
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
