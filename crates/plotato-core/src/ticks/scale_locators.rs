//! Tick locators for logit, inverse, latitude, exp, cutoff, asinh, logicle, and discrete scales.

use super::*;

pub(super) fn compute_logit_ticks(min: f64, max: f64, target_count: usize) -> TickResult {
    let scale = ScaleKind::Logit;
    let Some((raw_lo, raw_hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 0.1,
        };
    };

    let lo = raw_lo.clamp(1e-7, 1.0 - 1e-7);
    let hi = raw_hi.clamp(1e-7, 1.0 - 1e-7);
    if (hi - lo).abs() < 1e-12 {
        return TickResult {
            major: vec![Tick {
                value: lo,
                label: format_tick(lo, &scale, 0.01),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 0.01,
        };
    }

    const CORE: &[f64] = &[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99];
    const EXTENDED: &[f64] = &[
        1e-6, 1e-5, 1e-4, 1e-3, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995,
        0.999, 0.9999, 0.99999, 0.999999,
    ];
    const COARSE: &[f64] = &[
        1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999,
    ];

    let tol = 1e-12;
    let in_range = |list: &[f64]| -> Vec<f64> {
        list.iter()
            .copied()
            .filter(|&v| v >= lo - tol && v <= hi + tol)
            .collect()
    };

    let chosen = if lo >= 0.005 - 1e-9 && hi <= 0.995 + 1e-9 {
        in_range(CORE)
    } else {
        let ext = in_range(EXTENDED);
        if ext.len() > target_count + 5 {
            in_range(COARSE)
        } else {
            ext
        }
    };

    if chosen.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, &scale);
    }

    let min_diff = chosen
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(f64::INFINITY, f64::min)
        .min(0.01);
    let step = if min_diff.is_finite() && min_diff > 0.0 {
        min_diff
    } else {
        0.01
    };

    let major = chosen
        .into_iter()
        .map(|v| Tick {
            value: v,
            label: format_tick(v, &scale, step),
            is_major: true,
        })
        .collect();

    TickResult {
        major,
        minor: Vec::new(),
        step,
    }
}

pub(super) fn compute_inverse_ticks(min: f64, max: f64, target_count: usize) -> TickResult {
    let scale = ScaleKind::Inverse;
    let Some((raw_lo, raw_hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };

    if raw_hi <= 0.0 {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let lo = if raw_lo > 0.0 { raw_lo } else { raw_hi * 1e-3 };
    let hi = raw_hi;

    if (hi - lo).abs() <= 1e-14 * hi {
        return TickResult {
            major: vec![Tick {
                value: lo,
                label: format_tick(lo, &scale, lo),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let exp_lo = lo.log10().floor() as i32 - 1;
    let exp_hi = (hi.log10().ceil() as i32).min(exp_lo + 100);
    const MULTS: &[f64] = &[1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0];

    let lo_tol = lo * (1.0 - 1e-9);
    let hi_tol = hi * (1.0 + 1e-9);

    let mut candidates = Vec::new();
    for exp in exp_lo..=exp_hi {
        let dec = 10_f64.powi(exp);
        for &m in MULTS {
            let v = m * dec;
            if v >= lo_tol && v <= hi_tol && v.is_finite() {
                candidates.push(v);
            }
        }
    }

    let min_sep = 0.7 / (target_count.max(2) as f64);
    let mut selected: Vec<f64> = Vec::new();
    let mut last_t = -1.0_f64;

    for &v in &candidates {
        let t = scale_normalize(v, lo, hi, &scale);
        if selected.is_empty() || (t - last_t) >= min_sep {
            selected.push(v);
            last_t = t;
        }
    }

    if let Some(&last_cand) = candidates.last()
        && let Some(&last_sel) = selected.last()
        && (last_cand - last_sel).abs() > last_cand * 1e-9
    {
        let t_cand = scale_normalize(last_cand, lo, hi, &scale);
        if t_cand - last_t >= 0.5 * min_sep {
            selected.push(last_cand);
        }
    }

    if selected.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, &scale);
    }

    let major = selected
        .iter()
        .enumerate()
        .map(|(idx, &v)| {
            let local_step = if idx + 1 < selected.len() {
                (selected[idx + 1] - v).abs()
            } else if idx > 0 {
                (v - selected[idx - 1]).abs()
            } else {
                v
            };
            Tick {
                value: v,
                label: format_tick(v, &scale, local_step),
                is_major: true,
            }
        })
        .collect();

    let step = selected
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(f64::INFINITY, f64::min);

    TickResult {
        major,
        minor: Vec::new(),
        step: if step.is_finite() { step } else { 1.0 },
    }
}

pub(super) fn compute_lat_ticks(
    min: f64,
    max: f64,
    target_count: usize,
    scale: &ScaleKind,
) -> TickResult {
    let Some((raw_lo, raw_hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 30.0,
        };
    };

    let bound = match scale {
        ScaleKind::MercatorLat { thresh } => {
            if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            }
        }
        _ => 90.0,
    };
    let lo = raw_lo.clamp(-bound, bound);
    let hi = raw_hi.clamp(-bound, bound);

    if (hi - lo).abs() < 1e-9 {
        let v = clean_zero(lo);
        return TickResult {
            major: vec![Tick {
                value: v,
                label: format_tick(v, scale, 1.0),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    const LAT_STEPS: &[f64] = &[30.0, 20.0, 15.0, 10.0, 5.0, 2.0, 1.0];
    let tol = 1e-9;

    let mut best_step: Option<f64> = None;
    let mut best_score = f64::INFINITY;
    let mut best_vals: Vec<f64> = Vec::new();

    for &step in LAT_STEPS {
        let k_start = ((lo - tol) / step).ceil() as i64;
        let k_end = ((hi + tol) / step).floor() as i64;
        let mut vals = Vec::new();
        for k in k_start..=k_end {
            let v = clean_zero((k as f64) * step);
            if v >= lo - tol && v <= hi + tol {
                vals.push(v);
            }
        }
        if vals.len() < 2 {
            continue;
        }
        let err = (vals.len() as f64 - target_count as f64).abs();
        // Slight preference for canonical 30° / 15° steps on wide ranges
        let penalty = if (step - 20.0).abs() < 1e-9 {
            0.25
        } else {
            0.0
        };
        let score = err + penalty;
        if score < best_score {
            best_score = score;
            best_step = Some(step);
            best_vals = vals;
        }
    }

    let Some(step) = best_step else {
        return compute_linear_ticks(lo, hi, target_count, scale);
    };

    let major = best_vals
        .into_iter()
        .map(|v| Tick {
            value: v,
            label: format_tick(v, scale, step),
            is_major: true,
        })
        .collect();

    TickResult {
        major,
        minor: Vec::new(),
        step,
    }
}

pub(super) fn compute_exp_ticks(
    min: f64,
    max: f64,
    a: f64,
    inverse: bool,
    target_count: usize,
    scale: &ScaleKind,
) -> TickResult {
    if inverse && a.is_finite() && a > 1.0 + 1e-9 {
        let Some((lo, hi)) = normalize_range(min, max) else {
            return TickResult {
                major: Vec::new(),
                minor: Vec::new(),
                step: 1.0,
            };
        };
        if hi > 0.0 && lo > 0.0 {
            return compute_log_ticks(lo, hi, a, target_count);
        }
    }
    compute_linear_ticks(min, max, target_count, scale)
}

pub(super) fn compute_cutoff_ticks(
    min: f64,
    max: f64,
    thresholds: &[f64],
    scales: &[f64],
    target_count: usize,
    scale: &ScaleKind,
) -> TickResult {
    let Some((lo, hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };
    let mut ts: Vec<f64> = thresholds
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if ts.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }
    if !ts.windows(2).all(|w| w[0] <= w[1]) {
        ts.sort_by(|a, b| a.total_cmp(b));
    }

    // Build visible intervals (skipping f64::INFINITY jump segments)
    let m = ts.len();
    let has_outer_slopes = scales.len() == m + 1;
    let mut segments: Vec<(f64, f64, f64)> = Vec::new();
    if lo < ts[0] {
        let s = if has_outer_slopes { scales[0] } else { 1.0 };
        if s.is_finite() && s > 0.0 {
            segments.push((lo, hi.min(ts[0]), s));
        }
    }
    for i in 0..m - 1 {
        let s = if has_outer_slopes {
            scales[i + 1]
        } else {
            scales.get(i).copied().unwrap_or(1.0)
        };
        if !s.is_finite() || s <= 0.0 {
            continue;
        }
        let seg_lo = lo.max(ts[i]);
        let seg_hi = hi.min(ts[i + 1]);
        if seg_hi > seg_lo + 1e-12 {
            segments.push((seg_lo, seg_hi, s));
        }
    }
    if hi > ts[m - 1] {
        let s = if has_outer_slopes {
            scales[m]
        } else {
            scales.get(m - 1).copied().unwrap_or(1.0)
        };
        if s.is_finite() && s > 0.0 {
            segments.push((lo.max(ts[m - 1]), hi, s));
        }
    }

    if segments.is_empty() {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }

    let total_transformed: f64 = segments.iter().map(|&(a, b, s)| (b - a) * s).sum();
    if !total_transformed.is_finite() || total_transformed <= 1e-15 {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }

    let mut all_major: Vec<Tick> = Vec::new();
    let mut all_minor: Vec<f64> = Vec::new();
    let mut min_step = f64::INFINITY;
    for &(seg_lo, seg_hi, s) in &segments {
        let frac = ((seg_hi - seg_lo) * s) / total_transformed;
        let seg_target = ((target_count as f64 * frac).round() as usize).max(2);
        let sub = compute_linear_ticks(seg_lo, seg_hi, seg_target, scale);
        min_step = min_step.min(sub.step);
        all_major.extend(sub.major);
        all_minor.extend(sub.minor);
    }

    all_major.sort_by(|a, b| a.value.total_cmp(&b.value));
    let dedup_tol = (hi - lo) * 1e-9;
    all_major.dedup_by(|a, b| (a.value - b.value).abs() <= dedup_tol);
    all_minor.sort_by(|a, b| a.total_cmp(b));
    all_minor.dedup_by(|a, b| (*a - *b).abs() <= dedup_tol);

    if all_major.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }

    TickResult {
        major: all_major,
        minor: all_minor,
        step: if min_step.is_finite() { min_step } else { 1.0 },
    }
}

pub(super) fn compute_asinh_ticks(
    min: f64,
    max: f64,
    linear_width: f64,
    target_count: usize,
) -> TickResult {
    let w = if linear_width.is_finite() && linear_width > 0.0 {
        linear_width
    } else {
        1.0
    };
    let mut res = compute_symlog_ticks(min, max, w, 1.0, 10.0, target_count);
    let scale = ScaleKind::Asinh { linear_width: w };
    for t in &mut res.major {
        let step_hint = if t.value.abs() <= w { w } else { t.value.abs() };
        t.label = format_tick(t.value, &scale, step_hint);
    }
    res
}

pub(super) fn compute_logicle_ticks(
    min: f64,
    max: f64,
    t: f64,
    w: f64,
    m: f64,
    a: f64,
    target_count: usize,
) -> TickResult {
    let t_val = if t.is_finite() && t > 0.0 {
        t
    } else {
        262_144.0
    };
    let w_val = if w.is_finite() && w >= 0.0 { w } else { 0.5 };
    let m_val = if m.is_finite() && m > 0.0 { m } else { 4.5 };
    let a_val = if a.is_finite() { a } else { 0.0 };
    let scale = ScaleKind::Logicle {
        t: t_val,
        w: w_val,
        m: m_val,
        a: a_val,
    };

    // Approximate linear-to-log transition value, snapped to a clean power of 10
    // so symlog-style decade ticks land on clean powers of 10 (e.g. -100, 0, 100, 1e3, 1e4, 1e5).
    let raw_lt = {
        let m_plus_a = m_val + a_val;
        let y_edge = if m_plus_a > 0.0 {
            (2.0 * w_val + a_val) / m_plus_a
        } else {
            f64::NAN
        };
        let inv = if y_edge.is_finite() {
            crate::scale::scale_inverse(y_edge, &scale).abs()
        } else {
            f64::NAN
        };
        if inv.is_finite() && inv > 0.0 {
            inv
        } else {
            let exp = -(m_val - 2.0 * w_val).clamp(-12.0, 12.0);
            (t_val * 10_f64.powf(exp)).abs()
        }
    };
    let lt = if raw_lt.is_finite() && raw_lt > 0.0 {
        10_f64.powi(raw_lt.log10().round().clamp(-12.0, 12.0) as i32)
    } else {
        100.0
    };

    let mut res = compute_symlog_ticks(min, max, lt, 1.0, 10.0, target_count);
    for tick in &mut res.major {
        let step_hint = if tick.value.abs() <= lt {
            lt
        } else {
            tick.value.abs()
        };
        tick.label = format_tick(tick.value, &scale, step_hint);
    }
    res
}

/// UltraPlot `DiscreteLocator` tick selection for discrete/stepped colorbars and axes:
/// selects a zero-aligned subset of `locs` using nice integer index strides
/// `[1, 2, 3, 4, 5, 6, 8, 10] * 10^k`, plus matching minor ticks on intermediate boundaries.
pub fn compute_discrete_ticks(locs: &[f64], target_bins: usize, scale: &ScaleKind) -> TickResult {
    let clean: Vec<f64> = locs.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    }
    if clean.len() == 1 {
        let v = clean_zero(clean[0]);
        return TickResult {
            major: vec![Tick {
                value: v,
                label: format_tick(v, scale, 1.0),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    const NICE_STEPS: &[usize] = &[1, 2, 3, 4, 5, 6, 8, 10];
    let nbins = target_bins.max(2);
    let raw_stride = ((clean.len() as f64) / (nbins as f64)).ceil().max(1.0) as usize;
    let dec_exp = if raw_stride >= 10 {
        (raw_stride as f64).log10().floor() as u32
    } else {
        0
    };
    let fact = 10_usize.pow(dec_exp);
    let scaled = (raw_stride as f64) / (fact as f64);
    let nice_base = NICE_STEPS
        .iter()
        .copied()
        .find(|&s| (s as f64) >= scaled - 1e-9)
        .unwrap_or(10);
    let stride = (nice_base * fact).max(1);

    let step_val = if stride < clean.len() {
        (clean[stride] - clean[0]).abs()
    } else {
        (clean[clean.len() - 1] - clean[0]).abs()
    }
    .max(1e-12);

    // Zero-aligned offset: prefer indices that are exact multiples of `step_val` (always
    // hits 0.0 when present in `clean`), otherwise fall back to the element closest to 0.
    let offset = clean
        .iter()
        .position(|&v| {
            let q = v / step_val;
            (q - q.round()).abs() < 1e-6
        })
        .unwrap_or_else(|| {
            clean
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

    let start = offset % stride;
    let mut major_indices: Vec<usize> = (start..clean.len()).step_by(stride).collect();
    if major_indices.len() < 2 {
        major_indices.clear();
        major_indices.push(0);
        major_indices.push(clean.len() - 1);
    }

    let major: Vec<Tick> = major_indices
        .iter()
        .map(|&idx| {
            let v = clean_zero(clean[idx]);
            Tick {
                value: v,
                label: format_tick(v, scale, step_val),
                is_major: true,
            }
        })
        .collect();

    // Minor ticks: pick largest clean divisor of `stride` for intermediate boundaries.
    let minor = if stride > 1 {
        let mut minor_stride = 1usize;
        for div in [4usize, 3, 2] {
            if stride.is_multiple_of(div) && stride / div < stride {
                minor_stride = stride / div;
                break;
            }
        }
        let m_start = offset % minor_stride;
        (m_start..clean.len())
            .step_by(minor_stride)
            .filter(|idx| !major_indices.contains(idx))
            .map(|idx| clean_zero(clean[idx]))
            .collect()
    } else {
        Vec::new()
    };

    TickResult {
        major,
        minor,
        step: step_val,
    }
}
