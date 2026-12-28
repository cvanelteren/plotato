use super::DownsampleMethod;

#[inline]
pub(super) fn ring_get(slices: (&[f64], &[f64]), idx: usize) -> f64 {
    if idx < slices.0.len() {
        slices.0[idx]
    } else {
        slices.1[idx - slices.0.len()]
    }
}

/// Find the smallest logical index `i` in `slices` with `x[i] >= threshold` when `slices`
/// is monotonically non-decreasing and contains no NaNs.
pub(super) fn ring_lower_bound_monotonic(slices: (&[f64], &[f64]), threshold: f64) -> usize {
    let (a, b) = slices;
    if a.is_empty() {
        return 0;
    }
    if b.is_empty() || a[a.len() - 1] >= threshold {
        a.partition_point(|&v| v < threshold)
    } else {
        a.len() + b.partition_point(|&v| v < threshold)
    }
}

/// Downsample a logical window `[start .. start + len)` directly from ring-buffer slices into
/// pre-allocated `out_x` and `out_y` scratch vectors.
///
/// Preserves NaN/non-finite gaps as pen-up `(NaN, NaN)` breaks and performs zero heap
/// allocations once `out_x` and `out_y` have capacity `>= target_points.min(len)`.
#[allow(clippy::too_many_arguments)]
pub fn downsample_ring_into(
    x_slices: (&[f64], &[f64]),
    y_slices: (&[f64], &[f64]),
    start: usize,
    len: usize,
    target_points: usize,
    method: DownsampleMethod,
    out_x: &mut Vec<f64>,
    out_y: &mut Vec<f64>,
) {
    out_x.clear();
    out_y.clear();
    if len == 0 {
        return;
    }

    if method == DownsampleMethod::None || len <= target_points || target_points < 4 {
        copy_ring_range_into(x_slices, start, len, out_x);
        copy_ring_range_into(y_slices, start, len, out_y);
        return;
    }

    // Count finite points and number of finite runs in one pass (zero allocations).
    let end = start + len;
    let mut total_finite = 0usize;
    let mut run_count = 0usize;
    let mut in_run = false;
    for i in start..end {
        let finite = ring_get(x_slices, i).is_finite() && ring_get(y_slices, i).is_finite();
        if finite {
            total_finite += 1;
            if !in_run {
                run_count += 1;
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }

    if total_finite == 0 {
        return;
    }

    // Fast path: single contiguous finite run across the entire window.
    if run_count == 1 && total_finite == len {
        match method {
            DownsampleMethod::MinMax => {
                downsample_run_minmax(x_slices, y_slices, start, len, target_points, out_x, out_y);
            }
            DownsampleMethod::Lttb => {
                downsample_run_lttb(x_slices, y_slices, start, len, target_points, out_x, out_y);
            }
            DownsampleMethod::None => unreachable!(),
        }
        return;
    }

    // Multi-run path (with NaN pen-up separators preserved between runs).
    let sep_budget = run_count.saturating_sub(1);
    let avail_budget = target_points.saturating_sub(sep_budget).max(run_count * 2);
    let mut i = start;
    let mut emitted_runs = 0usize;
    while i < end {
        while i < end && !(ring_get(x_slices, i).is_finite() && ring_get(y_slices, i).is_finite()) {
            i += 1;
        }
        if i >= end {
            break;
        }
        let run_start = i;
        while i < end && ring_get(x_slices, i).is_finite() && ring_get(y_slices, i).is_finite() {
            i += 1;
        }
        let run_len = i - run_start;
        if emitted_runs > 0 {
            out_x.push(f64::NAN);
            out_y.push(f64::NAN);
        }
        emitted_runs += 1;

        let share = ((run_len as u128 * avail_budget as u128) / (total_finite as u128)) as usize;
        let run_budget = share.max(4).min(run_len);
        if run_len <= run_budget {
            copy_ring_range_into(x_slices, run_start, run_len, out_x);
            copy_ring_range_into(y_slices, run_start, run_len, out_y);
        } else {
            match method {
                DownsampleMethod::MinMax => {
                    downsample_run_minmax(
                        x_slices, y_slices, run_start, run_len, run_budget, out_x, out_y,
                    );
                }
                DownsampleMethod::Lttb => {
                    downsample_run_lttb(
                        x_slices, y_slices, run_start, run_len, run_budget, out_x, out_y,
                    );
                }
                DownsampleMethod::None => unreachable!(),
            }
        }
    }
}

fn copy_ring_range_into(slices: (&[f64], &[f64]), start: usize, len: usize, out: &mut Vec<f64>) {
    if len == 0 {
        return;
    }
    let a_len = slices.0.len();
    if start >= a_len {
        let b_start = start - a_len;
        out.extend_from_slice(&slices.1[b_start..b_start + len]);
    } else if start + len <= a_len {
        out.extend_from_slice(&slices.0[start..start + len]);
    } else {
        let n_a = a_len - start;
        out.extend_from_slice(&slices.0[start..]);
        out.extend_from_slice(&slices.1[..len - n_a]);
    }
}

fn downsample_run_minmax(
    x_slices: (&[f64], &[f64]),
    y_slices: (&[f64], &[f64]),
    start: usize,
    len: usize,
    target_points: usize,
    out_x: &mut Vec<f64>,
    out_y: &mut Vec<f64>,
) {
    if len <= target_points || target_points < 4 {
        copy_ring_range_into(x_slices, start, len, out_x);
        copy_ring_range_into(y_slices, start, len, out_y);
        return;
    }

    // Emit first point.
    out_x.push(ring_get(x_slices, start));
    out_y.push(ring_get(y_slices, start));

    let interior = len - 2;
    let buckets = ((target_points - 2) / 2).max(1);
    let step = interior as f64 / buckets as f64;

    for b in 0..buckets {
        let b_start = start + 1 + (b as f64 * step).floor() as usize;
        let b_end = if b + 1 == buckets {
            start + len - 1
        } else {
            (start + 1 + ((b + 1) as f64 * step).floor() as usize).min(start + len - 1)
        };
        if b_start >= b_end {
            continue;
        }
        let mut min_idx = b_start;
        let mut max_idx = b_start;
        let mut min_y = ring_get(y_slices, b_start);
        let mut max_y = min_y;
        for idx in (b_start + 1)..b_end {
            let yv = ring_get(y_slices, idx);
            if yv < min_y {
                min_y = yv;
                min_idx = idx;
            }
            if yv > max_y {
                max_y = yv;
                max_idx = idx;
            }
        }
        if min_idx < max_idx {
            out_x.push(ring_get(x_slices, min_idx));
            out_y.push(min_y);
            out_x.push(ring_get(x_slices, max_idx));
            out_y.push(max_y);
        } else if max_idx < min_idx {
            out_x.push(ring_get(x_slices, max_idx));
            out_y.push(max_y);
            out_x.push(ring_get(x_slices, min_idx));
            out_y.push(min_y);
        } else {
            out_x.push(ring_get(x_slices, min_idx));
            out_y.push(min_y);
        }
    }

    // Emit last point.
    let last = start + len - 1;
    out_x.push(ring_get(x_slices, last));
    out_y.push(ring_get(y_slices, last));
}

fn downsample_run_lttb(
    x_slices: (&[f64], &[f64]),
    y_slices: (&[f64], &[f64]),
    start: usize,
    len: usize,
    target_points: usize,
    out_x: &mut Vec<f64>,
    out_y: &mut Vec<f64>,
) {
    if len <= target_points || target_points < 3 {
        copy_ring_range_into(x_slices, start, len, out_x);
        copy_ring_range_into(y_slices, start, len, out_y);
        return;
    }

    let bucket_count = target_points - 2;
    let bucket_size = (len - 2) as f64 / bucket_count as f64;

    let mut a_idx = start;
    out_x.push(ring_get(x_slices, a_idx));
    out_y.push(ring_get(y_slices, a_idx));

    for i in 0..bucket_count {
        // Compute average of next bucket (C).
        let avg_start = start + 1 + ((i + 1) as f64 * bucket_size).floor() as usize;
        let avg_end = if i + 1 == bucket_count {
            start + len
        } else {
            (start + 1 + ((i + 2) as f64 * bucket_size).floor() as usize).min(start + len)
        };
        let mut avg_x = 0.0;
        let mut avg_y = 0.0;
        let avg_len = avg_end.saturating_sub(avg_start);
        if avg_len > 0 {
            for idx in avg_start..avg_end {
                avg_x += ring_get(x_slices, idx);
                avg_y += ring_get(y_slices, idx);
            }
            avg_x /= avg_len as f64;
            avg_y /= avg_len as f64;
        } else {
            let last = start + len - 1;
            avg_x = ring_get(x_slices, last);
            avg_y = ring_get(y_slices, last);
        }

        // Current bucket range [range_start .. range_end).
        let range_start = start + 1 + (i as f64 * bucket_size).floor() as usize;
        let range_end = avg_start.min(start + len - 1);
        let ax = ring_get(x_slices, a_idx);
        let ay = ring_get(y_slices, a_idx);

        let mut best_idx = range_start;
        let mut best_area = -1.0_f64;
        for idx in range_start..range_end {
            let bx = ring_get(x_slices, idx);
            let by = ring_get(y_slices, idx);
            let area = ((ax - avg_x) * (by - ay) - (ax - bx) * (avg_y - ay)).abs();
            if area > best_area {
                best_area = area;
                best_idx = idx;
            }
        }

        out_x.push(ring_get(x_slices, best_idx));
        out_y.push(ring_get(y_slices, best_idx));
        a_idx = best_idx;
    }

    let last = start + len - 1;
    out_x.push(ring_get(x_slices, last));
    out_y.push(ring_get(y_slices, last));
}
