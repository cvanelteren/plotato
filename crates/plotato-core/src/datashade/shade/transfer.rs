use super::super::*;

/// Evaluate a scalar transfer function for a single value `v` over `[vmin, vmax]` (used for
/// both pixel shading and exact colorbar LUT generation).
#[inline]
pub(super) fn eval_analytic_transfer(v: f64, vmin: f64, vmax: f64, how: DatashadeHow) -> f64 {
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

pub(in super::super) fn compute_eqhist_counting(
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

pub(in super::super) fn compute_eqhist_sort(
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
pub(in super::super) struct TransferOutput {
    pub(in super::super) norm: Vec<f32>,
    pub(super) cbar_curve: Option<[f64; 256]>,
    pub(super) cbar_log_scale: bool,
}

/// Compute normalized intensities `t ∈ [0, 1]` for every populated pixel (`counts[i] > 0`).
/// Empty pixels receive `f32::NAN`.
pub(in super::super) fn compute_transfer(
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
