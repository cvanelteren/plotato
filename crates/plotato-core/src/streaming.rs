//! Zero-allocation ring-buffer streaming telemetry core for Plotato.
//!
//! Provides fixed-capacity circular buffers ([`RingBuffer`]), single- and multi-channel
//! streaming series ([`StreamSeries`]), sliding-window auto-ranging with hysteresis
//! ([`AutoscaleY`]), automatic Min-Max and LTTB downsampling ([`DownsampleMethod`]),
//! generation-tracked dirty flags ([`StreamRegistry`]), and compact incremental frame
//! delta payloads ([`StreamDeltaBatch`]) for 60-120 FPS live plotting.

use std::collections::BTreeMap;

use plotato_style::{Color, LineStyle, MarkerShape, parse_color_with_cycle};
use serde::{Deserialize, Serialize};

use crate::CoreError;
use crate::spec::{FigureSpec, SeriesSpec, StepMode};

/// Default relative Y-axis padding added above and below visible telemetry data.
pub const DEFAULT_Y_PAD_FRAC: f64 = 0.08;
/// Default hysteresis factor in `[0.0, 0.99]` preventing Y-axis jitter on small oscillations.
pub const DEFAULT_Y_HYSTERESIS: f64 = 0.2;
/// Default maximum rendered points per stream channel before automatic downsampling triggers.
pub const DEFAULT_STREAM_MAX_POINTS: usize = 2048;

/// Fixed-capacity circular buffer with zero steady-state heap allocations.
///
/// The backing `Vec<T>` is allocated once with exact capacity `capacity` in
/// [`RingBuffer::try_new`] / [`RingBuffer::new`]. Subsequent [`push`](Self::push),
/// [`push_batch`](Self::push_batch), [`clear`](Self::clear), and
/// [`as_contiguous_slices`](Self::as_contiguous_slices) operations never allocate
/// or reallocate heap memory.
#[derive(Debug, Clone, PartialEq)]
pub struct RingBuffer<T> {
    buf: Vec<T>,
    capacity: usize,
    head: usize,
    len: usize,
}

impl<T> RingBuffer<T> {
    /// Construct a new fixed-capacity ring buffer, returning an error if `capacity == 0`.
    pub fn try_new(capacity: usize) -> Result<Self, CoreError> {
        if capacity == 0 {
            return Err(CoreError::InvalidSpec(
                "ring buffer capacity must be at least 1".to_string(),
            ));
        }
        Ok(Self {
            buf: Vec::with_capacity(capacity),
            capacity,
            head: 0,
            len: 0,
        })
    }

    /// Construct a new fixed-capacity ring buffer.
    ///
    /// # Panics
    /// Panics if `capacity == 0`.
    pub fn new(capacity: usize) -> Self {
        Self::try_new(capacity).expect("ring buffer capacity must be >= 1")
    }

    /// Maximum number of elements retained before oldest samples are overwritten.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Allocated backing vector capacity (constant across the lifetime of the ring buffer).
    #[inline]
    pub fn backing_capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Current number of elements stored (`0..=self.capacity()`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no elements are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` if the ring buffer has reached capacity and wraps on subsequent pushes.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len == self.capacity
    }

    /// Physical index of the oldest element in the backing buffer.
    #[inline]
    pub fn head(&self) -> usize {
        self.head
    }

    /// Push a single element into the ring buffer, overwriting the oldest element if full.
    ///
    /// Performs zero heap allocations.
    #[inline]
    pub fn push(&mut self, value: T) {
        if self.len < self.capacity {
            // Backing buffer has pre-allocated capacity >= self.capacity.
            self.buf.push(value);
            self.len += 1;
        } else {
            self.buf[self.head] = value;
            self.head += 1;
            if self.head == self.capacity {
                self.head = 0;
            }
        }
    }

    /// Clear all stored elements while retaining the pre-allocated backing buffer.
    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
        self.len = 0;
    }

    /// Return the logical elements as up to two contiguous slices `(oldest_part, wrapped_part)`
    /// in chronological (oldest-to-newest) order without allocating.
    #[inline]
    pub fn as_contiguous_slices(&self) -> (&[T], &[T]) {
        if self.len == 0 {
            (&[], &[])
        } else if self.len < self.capacity || self.head == 0 {
            (&self.buf[..self.len], &[])
        } else {
            (&self.buf[self.head..], &self.buf[..self.head])
        }
    }

    /// Return a reference to the element at logical index `index` (`0` = oldest, `len - 1` = newest).
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index >= self.len {
            return None;
        }
        let phys = if self.len < self.capacity {
            index
        } else {
            let p = self.head + index;
            if p >= self.capacity {
                p - self.capacity
            } else {
                p
            }
        };
        self.buf.get(phys)
    }

    /// Return a reference to the oldest stored element, if any.
    #[inline]
    pub fn first(&self) -> Option<&T> {
        self.get(0)
    }

    /// Return a reference to the newest stored element, if any.
    #[inline]
    pub fn last(&self) -> Option<&T> {
        self.len.checked_sub(1).and_then(|idx| self.get(idx))
    }

    /// Iterate over all stored elements in chronological (oldest-to-newest) order.
    #[inline]
    pub fn iter(&self) -> std::iter::Chain<std::slice::Iter<'_, T>, std::slice::Iter<'_, T>> {
        let (a, b) = self.as_contiguous_slices();
        a.iter().chain(b.iter())
    }
}

impl<T: Copy> RingBuffer<T> {
    /// Push a slice of elements into the ring buffer using bulk `memcpy` operations.
    ///
    /// If `values.len() >= self.capacity()`, only the newest `self.capacity()` elements are
    /// retained. Performs zero heap allocations.
    pub fn push_batch(&mut self, values: &[T]) {
        let n = values.len();
        if n == 0 {
            return;
        }
        let cap = self.capacity;
        if n >= cap {
            let tail = &values[n - cap..];
            self.buf.clear();
            self.buf.extend_from_slice(tail);
            self.head = 0;
            self.len = cap;
            return;
        }

        if self.len < cap {
            let free = cap - self.len;
            if n <= free {
                self.buf.extend_from_slice(values);
                self.len += n;
            } else {
                self.buf.extend_from_slice(&values[..free]);
                let wrap = n - free;
                self.buf[..wrap].copy_from_slice(&values[free..]);
                self.head = wrap;
                if self.head == cap {
                    self.head = 0;
                }
                self.len = cap;
            }
        } else {
            let first = (cap - self.head).min(n);
            self.buf[self.head..self.head + first].copy_from_slice(&values[..first]);
            let rem = n - first;
            if rem > 0 {
                self.buf[..rem].copy_from_slice(&values[first..]);
                self.head = rem;
            } else {
                self.head += first;
                if self.head == cap {
                    self.head = 0;
                }
            }
        }
    }

    /// Copy chronological elements into caller-provided `dst`, returning the number copied.
    ///
    /// Copies `min(self.len(), dst.len())` elements from oldest to newest.
    pub fn copy_to_slice(&self, dst: &mut [T]) -> usize {
        let to_copy = self.len.min(dst.len());
        if to_copy == 0 {
            return 0;
        }
        let (a, b) = self.as_contiguous_slices();
        let n_a = a.len().min(to_copy);
        dst[..n_a].copy_from_slice(&a[..n_a]);
        let rem = to_copy - n_a;
        if rem > 0 {
            dst[n_a..n_a + rem].copy_from_slice(&b[..rem]);
        }
        to_copy
    }

    /// Clear `out` and append all chronological elements without reallocating if
    /// `out.capacity() >= self.len()`.
    pub fn copy_into_vec(&self, out: &mut Vec<T>) {
        out.clear();
        let (a, b) = self.as_contiguous_slices();
        out.extend_from_slice(a);
        out.extend_from_slice(b);
    }
}

/// Automatic downsampling strategy when visible ring-buffer points exceed pixel budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DownsampleMethod {
    /// Pass all visible samples through without downsampling.
    None,
    /// Peak-preserving Min-Max envelope bucketing (O(N), ideal for 120 FPS oscilloscopes).
    #[default]
    MinMax,
    /// Largest-Triangle-Three-Buckets perceptual waveform downsampling (O(N)).
    Lttb,
}

impl DownsampleMethod {
    /// Parse a case-insensitive downsampling method name (`"none"`, `"minmax"`, `"lttb"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "raw" => Ok(Self::None),
            "minmax" | "min-max" | "min_max" | "m4" => Ok(Self::MinMax),
            "lttb" => Ok(Self::Lttb),
            other => Err(CoreError::InvalidSpec(format!(
                "unknown downsample method {other:?}; expected 'minmax', 'lttb', or 'none'"
            ))),
        }
    }
}

/// Y-axis auto-ranging policy for streaming telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AutoscaleY {
    /// Lock the Y-axis to fixed bounds `(ymin, ymax)` so layout never recomputes for Y changes.
    Fixed(f64, f64),
    /// Dynamically track visible Y data bounds with relative padding and hysteresis.
    ///
    /// Bounds expand immediately when incoming telemetry exceeds the current range,
    /// while shrinking only when data contracts past the hysteresis deadband.
    Auto {
        /// Fractional padding added above and below the visible data span (e.g. `0.08`).
        pad_frac: f64,
        /// Hysteresis factor in `[0.0, 0.99]`. `0.0` snaps immediately; higher values
        /// resist shrinking to avoid axis jitter and unnecessary layout recalculations.
        hysteresis: f64,
    },
}

impl Default for AutoscaleY {
    fn default() -> Self {
        Self::Auto {
            pad_frac: DEFAULT_Y_PAD_FRAC,
            hysteresis: DEFAULT_Y_HYSTERESIS,
        }
    }
}

/// Stateful Y-axis range tracker implementing immediate peak expansion and hysteresis shrink.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YRangeTracker {
    current: Option<(f64, f64)>,
}

impl Default for YRangeTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl YRangeTracker {
    #[inline]
    pub const fn new() -> Self {
        Self { current: None }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.current = None;
    }

    #[inline]
    pub fn current(&self) -> Option<(f64, f64)> {
        self.current
    }

    /// Update tracked bounds given finite data extremes `(data_min, data_max)` and `mode`.
    ///
    /// Returns `(bounds, changed)`.
    pub fn update(&mut self, data_min: f64, data_max: f64, mode: AutoscaleY) -> ((f64, f64), bool) {
        match mode {
            AutoscaleY::Fixed(lo, hi) => {
                let (lo, hi) = normalize_bounds_pair(lo, hi);
                let changed = self
                    .current
                    .map(|c| !bounds_close(c, (lo, hi)))
                    .unwrap_or(true);
                self.current = Some((lo, hi));
                ((lo, hi), changed)
            }
            AutoscaleY::Auto {
                pad_frac,
                hysteresis,
            } => {
                if !data_min.is_finite() || !data_max.is_finite() {
                    let fallback = self.current.unwrap_or((-1.0, 1.0));
                    let changed = self.current.is_none();
                    self.current = Some(fallback);
                    return (fallback, changed);
                }

                let (d_lo, d_hi) = if data_min <= data_max {
                    (data_min, data_max)
                } else {
                    (data_max, data_min)
                };

                let pad_f = if pad_frac.is_finite() {
                    pad_frac.max(0.0)
                } else {
                    DEFAULT_Y_PAD_FRAC
                };
                let span = d_hi - d_lo;
                let (target_lo, target_hi) = if span <= 1e-12 {
                    let half = (d_lo.abs() * 0.05).max(0.5);
                    (d_lo - half, d_hi + half)
                } else {
                    let pad = span * pad_f;
                    (d_lo - pad, d_hi + pad)
                };

                let Some((cur_lo, cur_hi)) = self.current else {
                    self.current = Some((target_lo, target_hi));
                    return ((target_lo, target_hi), true);
                };

                let h = if hysteresis.is_finite() {
                    hysteresis.clamp(0.0, 0.99)
                } else {
                    DEFAULT_Y_HYSTERESIS
                };

                if h <= 0.0 {
                    let next = (target_lo, target_hi);
                    let changed = !bounds_close((cur_lo, cur_hi), next);
                    if changed {
                        self.current = Some(next);
                    }
                    return (self.current.unwrap_or(next), changed);
                }

                let cur_span = (cur_hi - cur_lo).max(1e-12);
                let deadband = h * cur_span * 0.5;
                let shrink_step = 1.0 - h;

                let new_lo = if d_lo < cur_lo {
                    target_lo
                } else if target_lo > cur_lo + deadband {
                    cur_lo + shrink_step * (target_lo - cur_lo)
                } else {
                    cur_lo
                };

                let new_hi = if d_hi > cur_hi {
                    target_hi
                } else if target_hi < cur_hi - deadband {
                    cur_hi + shrink_step * (target_hi - cur_hi)
                } else {
                    cur_hi
                };

                let next = normalize_bounds_pair(new_lo, new_hi);
                let changed = !bounds_close((cur_lo, cur_hi), next);
                if changed {
                    self.current = Some(next);
                }
                (self.current.unwrap_or(next), changed)
            }
        }
    }
}

#[inline]
fn normalize_bounds_pair(lo: f64, hi: f64) -> (f64, f64) {
    if !lo.is_finite() || !hi.is_finite() {
        return (-1.0, 1.0);
    }
    if (hi - lo).abs() <= 1e-12 {
        let half = (lo.abs() * 0.05).max(0.5);
        (lo - half, hi + half)
    } else if lo < hi {
        (lo, hi)
    } else {
        (hi, lo)
    }
}

#[inline]
fn bounds_close(a: (f64, f64), b: (f64, f64)) -> bool {
    let span = (a.1 - a.0).abs().max((b.1 - b.0).abs()).max(1.0);
    let tol = span * 1e-9;
    (a.0 - b.0).abs() <= tol && (a.1 - b.1).abs() <= tol
}

#[inline]
fn ring_get(slices: (&[f64], &[f64]), idx: usize) -> f64 {
    if idx < slices.0.len() {
        slices.0[idx]
    } else {
        slices.1[idx - slices.0.len()]
    }
}

/// Find the smallest logical index `i` in `slices` with `x[i] >= threshold` when `slices`
/// is monotonically non-decreasing and contains no NaNs.
fn ring_lower_bound_monotonic(slices: (&[f64], &[f64]), threshold: f64) -> usize {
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

/// Computed sliding-window bounds and visible logical slice range for a [`StreamSeries`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StreamWindowBounds {
    pub xlim: (f64, f64),
    pub ylim: (f64, f64),
    pub visible_start: usize,
    pub visible_len: usize,
}

/// Per-channel styling configuration when creating a [`StreamSeries`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamChannelConfig {
    pub label: Option<String>,
    pub color: Option<Color>,
    pub linewidth: Option<f64>,
    pub linestyle: LineStyle,
    pub alpha: f32,
}

impl Default for StreamChannelConfig {
    fn default() -> Self {
        Self {
            label: None,
            color: None,
            linewidth: None,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
        }
    }
}

/// Configuration for registering a single- or multi-channel [`StreamSeries`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamConfig {
    pub capacity: usize,
    pub window_width: Option<f64>,
    pub autoscale_y: AutoscaleY,
    pub downsample: DownsampleMethod,
    pub max_points: usize,
    pub channels: Vec<StreamChannelConfig>,
}

impl StreamConfig {
    /// Create a single-channel stream configuration.
    pub fn single(capacity: usize, window_width: Option<f64>) -> Self {
        Self {
            capacity,
            window_width,
            autoscale_y: AutoscaleY::default(),
            downsample: DownsampleMethod::default(),
            max_points: DEFAULT_STREAM_MAX_POINTS,
            channels: vec![StreamChannelConfig::default()],
        }
    }

    /// Create a multi-channel stream configuration with `channel_count` channels.
    pub fn multi(capacity: usize, window_width: Option<f64>, channel_count: usize) -> Self {
        Self {
            capacity,
            window_width,
            autoscale_y: AutoscaleY::default(),
            downsample: DownsampleMethod::default(),
            max_points: DEFAULT_STREAM_MAX_POINTS,
            channels: (0..channel_count.max(1))
                .map(|_| StreamChannelConfig::default())
                .collect(),
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        if let Some(ch) = self.channels.first_mut() {
            ch.label = Some(label.into());
        }
        self
    }

    pub fn with_color(mut self, color: Color) -> Self {
        if let Some(ch) = self.channels.first_mut() {
            ch.color = Some(color);
        }
        self
    }

    pub fn with_linewidth(mut self, linewidth: f64) -> Self {
        for ch in &mut self.channels {
            ch.linewidth = Some(linewidth);
        }
        self
    }

    pub fn with_autoscale_y(mut self, autoscale_y: AutoscaleY) -> Self {
        self.autoscale_y = autoscale_y;
        self
    }

    pub fn with_downsample(mut self, downsample: DownsampleMethod, max_points: usize) -> Self {
        self.downsample = downsample;
        self.max_points = max_points.max(4);
        self
    }
}

/// Single Y channel inside a [`StreamSeries`], with pre-allocated ring and frame scratch buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamChannel {
    pub label: Option<String>,
    pub color: Option<Color>,
    pub linewidth: Option<f64>,
    pub linestyle: LineStyle,
    pub alpha: f32,
    pub series_idx: Option<usize>,
    y: RingBuffer<f64>,
    scratch_x: Vec<f64>,
    scratch_y: Vec<f64>,
}

impl StreamChannel {
    fn try_new(
        cfg: StreamChannelConfig,
        capacity: usize,
        scratch_cap: usize,
    ) -> Result<Self, CoreError> {
        Ok(Self {
            label: cfg.label,
            color: cfg.color,
            linewidth: cfg.linewidth,
            linestyle: cfg.linestyle,
            alpha: cfg.alpha,
            series_idx: None,
            y: RingBuffer::try_new(capacity)?,
            scratch_x: Vec::with_capacity(scratch_cap),
            scratch_y: Vec::with_capacity(scratch_cap),
        })
    }

    /// Contiguous chronological slices of this channel's Y ring buffer.
    #[inline]
    pub fn y_slices(&self) -> (&[f64], &[f64]) {
        self.y.as_contiguous_slices()
    }

    /// Prepared frame X coordinates from the last [`StreamSeries::prepare_frame`] or sync.
    #[inline]
    pub fn prepared_x(&self) -> &[f64] {
        &self.scratch_x
    }

    /// Prepared frame Y coordinates from the last [`StreamSeries::prepare_frame`] or sync.
    #[inline]
    pub fn prepared_y(&self) -> &[f64] {
        &self.scratch_y
    }

    /// Allocated capacity of the underlying Y ring buffer.
    #[inline]
    pub fn y_backing_capacity(&self) -> usize {
        self.y.backing_capacity()
    }

    /// Allocated capacities `(x_cap, y_cap)` of the pre-allocated frame scratch vectors.
    #[inline]
    pub fn scratch_capacities(&self) -> (usize, usize) {
        (self.scratch_x.capacity(), self.scratch_y.capacity())
    }
}

/// Summary returned when syncing a single [`StreamSeries`] into a [`FigureSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamSyncReport {
    pub updated: bool,
    pub layout_dirty: bool,
    pub generation: u64,
    pub layout_generation: u64,
    pub bounds: Option<StreamWindowBounds>,
    pub points_per_channel: usize,
}

/// Incremental channel payload in a [`StreamFrameDelta`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamChannelDelta {
    pub channel_index: usize,
    pub series_idx: Option<usize>,
    pub label: Option<String>,
    pub color: Option<String>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

/// Compact incremental frame update for a single [`StreamSeries`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamFrameDelta {
    pub stream_id: u64,
    pub axes_id: usize,
    pub generation: u64,
    pub layout_dirty: bool,
    pub total_pushed: u64,
    pub len: usize,
    pub capacity: usize,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub channels: Vec<StreamChannelDelta>,
}

/// Batch of incremental frame deltas emitted by [`StreamRegistry::take_frame_deltas`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamDeltaBatch {
    pub protocol_version: u32,
    pub generation: u64,
    pub layout_dirty: bool,
    pub streams: Vec<StreamFrameDelta>,
}

impl StreamDeltaBatch {
    /// Serialize this delta batch to a compact JSON payload.
    pub fn to_json(&self) -> Result<String, CoreError> {
        Ok(serde_json::to_string(self)?)
    }
}

/// Fixed-capacity ring-buffer telemetry stream supporting single or multiple synchronized channels.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamSeries {
    id: u64,
    axes_id: usize,
    x: RingBuffer<f64>,
    channels: Vec<StreamChannel>,
    window_width: Option<f64>,
    autoscale_y: AutoscaleY,
    y_tracker: YRangeTracker,
    downsample: DownsampleMethod,
    max_points: usize,
    generation: u64,
    rendered_generation: u64,
    layout_generation: u64,
    bounds_dirty: bool,
    last_bounds: Option<StreamWindowBounds>,
    is_monotonic_x: bool,
    has_nan_x: bool,
    last_finite_x: Option<f64>,
    total_pushed: u64,
}

impl StreamSeries {
    /// Create a new [`StreamSeries`] from explicit [`StreamConfig`].
    pub fn try_new(id: u64, axes_id: usize, config: StreamConfig) -> Result<Self, CoreError> {
        if config.capacity == 0 {
            return Err(CoreError::InvalidSpec(
                "stream capacity must be at least 1".to_string(),
            ));
        }
        if config.channels.is_empty() {
            return Err(CoreError::InvalidSpec(
                "stream must define at least 1 channel".to_string(),
            ));
        }
        if let Some(w) = config.window_width
            && (!w.is_finite() || w <= 0.0)
        {
            return Err(CoreError::InvalidSpec(format!(
                "stream window_width must be positive and finite, got {w}"
            )));
        }
        if let AutoscaleY::Fixed(lo, hi) = config.autoscale_y
            && (!lo.is_finite() || !hi.is_finite() || lo == hi)
        {
            return Err(CoreError::InvalidSpec(format!(
                "fixed ylim bounds must be finite and distinct, got ({lo}, {hi})"
            )));
        }

        let max_points = config.max_points.max(4);
        let scratch_cap = match config.downsample {
            DownsampleMethod::None => config.capacity,
            DownsampleMethod::MinMax | DownsampleMethod::Lttb => {
                // Allow a small cushion for NaN run separators without reallocating.
                config.capacity.min(max_points.saturating_add(64))
            }
        };

        let x = RingBuffer::try_new(config.capacity)?;
        let mut channels = Vec::with_capacity(config.channels.len());
        for ch_cfg in config.channels {
            channels.push(StreamChannel::try_new(
                ch_cfg,
                config.capacity,
                scratch_cap,
            )?);
        }

        Ok(Self {
            id,
            axes_id,
            x,
            channels,
            window_width: config.window_width,
            autoscale_y: config.autoscale_y,
            y_tracker: YRangeTracker::new(),
            downsample: config.downsample,
            max_points,
            generation: 0,
            rendered_generation: 0,
            layout_generation: 0,
            bounds_dirty: false,
            last_bounds: None,
            is_monotonic_x: true,
            has_nan_x: false,
            last_finite_x: None,
            total_pushed: 0,
        })
    }

    /// Convenience constructor for a single-channel stream.
    pub fn single(
        id: u64,
        axes_id: usize,
        capacity: usize,
        window_width: Option<f64>,
    ) -> Result<Self, CoreError> {
        Self::try_new(id, axes_id, StreamConfig::single(capacity, window_width))
    }

    /// Attach pre-allocated `SeriesSpec::Line` entries to `spec` for every channel of this stream.
    pub fn attach_to_spec(&mut self, spec: &mut FigureSpec) -> Result<(), CoreError> {
        let theme = spec.effective_theme_cow().into_owned();
        let ax = spec
            .axes_mut(self.axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {}", self.axes_id)))?;
        let prealloc = self.prealloc_series_len();
        for ch in &mut self.channels {
            let resolved_color = ch.color.unwrap_or_else(|| ax.next_cycle_color(&theme));
            ch.color = Some(resolved_color);
            let linewidth = ch.linewidth.unwrap_or(theme.line_width);
            ch.linewidth = Some(linewidth);
            let series_idx = ax.series.len();
            let zorder = series_idx as i32;
            ax.series.push(SeriesSpec::Line {
                x: Vec::with_capacity(prealloc),
                y: Vec::with_capacity(prealloc),
                label: ch.label.clone(),
                color: resolved_color,
                linewidth,
                linestyle: ch.linestyle,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                marker: MarkerShape::None,
                markersize: theme.marker_size,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                alpha: ch.alpha,
                step: StepMode::None,
                zorder,
                bounds_override: None,
                exclude_from_bounds: false,
            });
            ch.series_idx = Some(series_idx);
        }
        if let AutoscaleY::Fixed(lo, hi) = self.autoscale_y {
            let (lo, hi) = normalize_bounds_pair(lo, hi);
            ax.config.ylim = Some((lo, hi));
        }
        Ok(())
    }

    #[inline]
    fn prealloc_series_len(&self) -> usize {
        match self.downsample {
            DownsampleMethod::None => self.x.capacity(),
            DownsampleMethod::MinMax | DownsampleMethod::Lttb => {
                self.x.capacity().min(self.max_points.saturating_add(64))
            }
        }
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn axes_id(&self) -> usize {
        self.axes_id
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.x.capacity()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    #[inline]
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    #[inline]
    pub fn channels(&self) -> &[StreamChannel] {
        &self.channels
    }

    #[inline]
    pub fn window_width(&self) -> Option<f64> {
        self.window_width
    }

    #[inline]
    pub fn set_window_width(&mut self, window_width: Option<f64>) -> Result<(), CoreError> {
        if let Some(w) = window_width
            && (!w.is_finite() || w <= 0.0)
        {
            return Err(CoreError::InvalidSpec(format!(
                "stream window_width must be positive and finite, got {w}"
            )));
        }
        self.window_width = window_width;
        self.generation = self.generation.wrapping_add(1);
        self.bounds_dirty = true;
        Ok(())
    }

    #[inline]
    pub fn autoscale_y(&self) -> AutoscaleY {
        self.autoscale_y
    }

    #[inline]
    pub fn set_autoscale_y(&mut self, mode: AutoscaleY) -> Result<(), CoreError> {
        if let AutoscaleY::Fixed(lo, hi) = mode
            && (!lo.is_finite() || !hi.is_finite() || lo == hi)
        {
            return Err(CoreError::InvalidSpec(format!(
                "fixed ylim bounds must be finite and distinct, got ({lo}, {hi})"
            )));
        }
        self.autoscale_y = mode;
        self.y_tracker.reset();
        self.generation = self.generation.wrapping_add(1);
        self.bounds_dirty = true;
        Ok(())
    }

    #[inline]
    pub fn downsample(&self) -> DownsampleMethod {
        self.downsample
    }

    #[inline]
    pub fn max_points(&self) -> usize {
        self.max_points
    }

    #[inline]
    pub fn set_downsample(&mut self, method: DownsampleMethod, max_points: usize) {
        self.downsample = method;
        self.max_points = max_points.max(4);
        let needed = self.prealloc_series_len();
        for ch in &mut self.channels {
            if ch.scratch_x.capacity() < needed {
                ch.scratch_x.reserve(needed - ch.scratch_x.capacity());
            }
            if ch.scratch_y.capacity() < needed {
                ch.scratch_y.reserve(needed - ch.scratch_y.capacity());
            }
        }
        self.generation = self.generation.wrapping_add(1);
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn rendered_generation(&self) -> u64 {
        self.rendered_generation
    }

    #[inline]
    pub fn layout_generation(&self) -> u64 {
        self.layout_generation
    }

    #[inline]
    pub fn total_pushed(&self) -> u64 {
        self.total_pushed
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.generation != self.rendered_generation
    }

    #[inline]
    pub fn is_bounds_dirty(&self) -> bool {
        self.bounds_dirty
    }

    #[inline]
    pub fn x_backing_capacity(&self) -> usize {
        self.x.backing_capacity()
    }

    /// Contiguous chronological slices of the X ring buffer without allocation.
    #[inline]
    pub fn x_slices(&self) -> (&[f64], &[f64]) {
        self.x.as_contiguous_slices()
    }

    /// Contiguous chronological slices of channel `channel_idx`'s Y ring buffer without allocation.
    #[inline]
    pub fn y_slices(&self, channel_idx: usize) -> Option<(&[f64], &[f64])> {
        self.channels.get(channel_idx).map(StreamChannel::y_slices)
    }

    #[inline]
    fn track_x_sample(&mut self, x: f64) {
        if x.is_finite() {
            if let Some(prev) = self.last_finite_x
                && x < prev
            {
                self.is_monotonic_x = false;
            }
            self.last_finite_x = Some(x);
        } else {
            self.has_nan_x = true;
        }
    }

    /// Push a single `(x, y)` sample into a single-channel stream with zero heap allocation.
    #[inline]
    pub fn push(&mut self, x: f64, y: f64) -> Result<(), CoreError> {
        if self.channels.len() != 1 {
            return Err(CoreError::DataLengthMismatch(format!(
                "stream has {} channels; use push_multi instead of push",
                self.channels.len()
            )));
        }
        self.track_x_sample(x);
        self.x.push(x);
        self.channels[0].y.push(y);
        self.total_pushed = self.total_pushed.wrapping_add(1);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Push one timestamp `x` with one sample per channel (`ys.len() == self.channel_count()`).
    ///
    /// Performs zero heap allocations.
    #[inline]
    pub fn push_multi(&mut self, x: f64, ys: &[f64]) -> Result<(), CoreError> {
        if ys.len() != self.channels.len() {
            return Err(CoreError::DataLengthMismatch(format!(
                "expected {} channel values, got {}",
                self.channels.len(),
                ys.len()
            )));
        }
        self.track_x_sample(x);
        self.x.push(x);
        for (ch, &yv) in self.channels.iter_mut().zip(ys.iter()) {
            ch.y.push(yv);
        }
        self.total_pushed = self.total_pushed.wrapping_add(1);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Push a batch of `(xs, ys)` samples into a single-channel stream using bulk ring copies.
    ///
    /// Performs zero heap allocations.
    pub fn push_batch(&mut self, xs: &[f64], ys: &[f64]) -> Result<(), CoreError> {
        if self.channels.len() != 1 {
            return Err(CoreError::DataLengthMismatch(format!(
                "stream has {} channels; use push_batch_multi instead of push_batch",
                self.channels.len()
            )));
        }
        if xs.len() != ys.len() {
            return Err(CoreError::DataLengthMismatch(format!(
                "xs length ({}) must match ys length ({})",
                xs.len(),
                ys.len()
            )));
        }
        if xs.is_empty() {
            return Ok(());
        }
        let scan = if xs.len() >= self.x.capacity() {
            // Ring buffer will be completely overwritten by the tail; reset monotonicity state.
            self.is_monotonic_x = true;
            self.has_nan_x = false;
            self.last_finite_x = None;
            &xs[xs.len() - self.x.capacity()..]
        } else {
            xs
        };
        for &xv in scan {
            self.track_x_sample(xv);
        }
        self.x.push_batch(xs);
        self.channels[0].y.push_batch(ys);
        self.total_pushed = self.total_pushed.wrapping_add(xs.len() as u64);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Push synchronized batches for all channels (`channels_ys.len() == self.channel_count()`).
    ///
    /// Performs zero heap allocations.
    pub fn push_batch_multi(
        &mut self,
        xs: &[f64],
        channels_ys: &[&[f64]],
    ) -> Result<(), CoreError> {
        if channels_ys.len() != self.channels.len() {
            return Err(CoreError::DataLengthMismatch(format!(
                "expected {} channel slices, got {}",
                self.channels.len(),
                channels_ys.len()
            )));
        }
        for (idx, ch_ys) in channels_ys.iter().enumerate() {
            if ch_ys.len() != xs.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "channel {idx} length ({}) must match xs length ({})",
                    ch_ys.len(),
                    xs.len()
                )));
            }
        }
        if xs.is_empty() {
            return Ok(());
        }
        let scan = if xs.len() >= self.x.capacity() {
            self.is_monotonic_x = true;
            self.has_nan_x = false;
            self.last_finite_x = None;
            &xs[xs.len() - self.x.capacity()..]
        } else {
            xs
        };
        for &xv in scan {
            self.track_x_sample(xv);
        }
        self.x.push_batch(xs);
        for (ch, ys) in self.channels.iter_mut().zip(channels_ys.iter()) {
            ch.y.push_batch(ys);
        }
        self.total_pushed = self.total_pushed.wrapping_add(xs.len() as u64);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Clear all samples across X and every channel while keeping all pre-allocated buffers.
    pub fn clear(&mut self) {
        self.x.clear();
        for ch in &mut self.channels {
            ch.y.clear();
            ch.scratch_x.clear();
            ch.scratch_y.clear();
        }
        self.y_tracker.reset();
        self.last_bounds = None;
        self.is_monotonic_x = true;
        self.has_nan_x = false;
        self.last_finite_x = None;
        self.bounds_dirty = true;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Compute the current sliding-window bounds `(xlim, ylim)` and visible logical slice range.
    ///
    /// Updates internal hysteresis tracker and bumps `layout_generation` when bounds change.
    pub fn window_bounds(&mut self) -> Option<StreamWindowBounds> {
        let n = self.x.len();
        if n == 0 {
            return None;
        }
        let x_slices = self.x.as_contiguous_slices();

        // Determine visible slice [visible_start .. n) and X bounds.
        let (visible_start, xlim) = if let Some(w) = self.window_width {
            if self.is_monotonic_x && !self.has_nan_x {
                let x_first = ring_get(x_slices, 0);
                let x_last = ring_get(x_slices, n - 1);
                if x_last - x_first <= w {
                    (0, (x_first, x_first + w))
                } else {
                    let x_min = x_last - w;
                    let start = ring_lower_bound_monotonic(x_slices, x_min);
                    // Include one sample just before the window left edge so line enters smoothly.
                    let start_with_guard = start.saturating_sub(1);
                    (start_with_guard, (x_min, x_last))
                }
            } else {
                // Find first and latest finite X values safely when NaNs or non-monotonic X exist.
                let mut first_finite = None;
                let mut last_finite = None;
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                for i in 0..n {
                    let xv = ring_get(x_slices, i);
                    if xv.is_finite() {
                        if first_finite.is_none() {
                            first_finite = Some(xv);
                        }
                        last_finite = Some(xv);
                        if xv < min_x {
                            min_x = xv;
                        }
                        if xv > max_x {
                            max_x = xv;
                        }
                    }
                }
                let (Some(x_first), Some(x_last)) = (first_finite, last_finite) else {
                    return None;
                };
                if self.is_monotonic_x {
                    if x_last - x_first <= w {
                        (0, (x_first, x_first + w))
                    } else {
                        let x_min = x_last - w;
                        let mut start = n - 1;
                        for i in (0..n).rev() {
                            let xv = ring_get(x_slices, i);
                            if xv.is_finite() && xv < x_min {
                                start = i;
                                break;
                            }
                            start = i;
                        }
                        (start, (x_min, x_last))
                    }
                } else {
                    let x_hi = max_x;
                    let x_lo = if x_hi - min_x <= w { min_x } else { x_hi - w };
                    let xlim = if x_hi - min_x <= w {
                        (min_x, min_x + w)
                    } else {
                        (x_lo, x_hi)
                    };
                    (0, xlim)
                }
            }
        } else {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            if self.is_monotonic_x && !self.has_nan_x {
                min_x = ring_get(x_slices, 0);
                max_x = ring_get(x_slices, n - 1);
            } else {
                for i in 0..n {
                    let xv = ring_get(x_slices, i);
                    if xv.is_finite() {
                        if xv < min_x {
                            min_x = xv;
                        }
                        if xv > max_x {
                            max_x = xv;
                        }
                    }
                }
            }
            if !min_x.is_finite() || !max_x.is_finite() {
                return None;
            }
            (0, normalize_bounds_pair(min_x, max_x))
        };

        let visible_len = n - visible_start;

        // Compute finite Y extrema over the visible window across all channels.
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for ch in &self.channels {
            let y_slices = ch.y.as_contiguous_slices();
            for i in visible_start..n {
                let xv = ring_get(x_slices, i);
                let yv = ring_get(y_slices, i);
                if xv.is_finite() && yv.is_finite() {
                    if yv < y_min {
                        y_min = yv;
                    }
                    if yv > y_max {
                        y_max = yv;
                    }
                }
            }
        }

        let (ylim, y_changed) = self.y_tracker.update(y_min, y_max, self.autoscale_y);
        let x_changed = self
            .last_bounds
            .map(|prev| !bounds_close(prev.xlim, xlim))
            .unwrap_or(true);

        if x_changed || y_changed {
            self.bounds_dirty = true;
            self.layout_generation = self.layout_generation.wrapping_add(1);
        }

        let bounds = StreamWindowBounds {
            xlim,
            ylim,
            visible_start,
            visible_len,
        };
        self.last_bounds = Some(bounds);
        Some(bounds)
    }

    /// Populate each channel's pre-allocated scratch buffers with visible (and downsampled if
    /// needed) frame vertices without allocating in steady state.
    pub fn prepare_frame(&mut self, target_points: Option<usize>) -> Option<StreamWindowBounds> {
        let bounds = self.window_bounds()?;
        let budget = target_points.unwrap_or(self.max_points).max(4);
        let x_slices = self.x.as_contiguous_slices();
        let method = self.downsample;

        for ch in &mut self.channels {
            let y_slices = ch.y.as_contiguous_slices();
            downsample_ring_into(
                x_slices,
                y_slices,
                bounds.visible_start,
                bounds.visible_len,
                budget,
                method,
                &mut ch.scratch_x,
                &mut ch.scratch_y,
            );
        }
        Some(bounds)
    }

    /// Sync prepared frame data and window bounds into the bound [`FigureSpec`] in-place.
    ///
    /// Reuses existing `SeriesSpec::Line` vector capacities for zero steady-state allocations.
    pub fn sync_into_spec(
        &mut self,
        spec: &mut FigureSpec,
        target_points: Option<usize>,
    ) -> Result<StreamSyncReport, CoreError> {
        if !self.is_dirty() {
            return Ok(StreamSyncReport {
                updated: false,
                layout_dirty: false,
                generation: self.generation,
                layout_generation: self.layout_generation,
                bounds: self.last_bounds,
                points_per_channel: self
                    .channels
                    .first()
                    .map(|c| c.scratch_x.len())
                    .unwrap_or(0),
            });
        }

        let prev_layout_gen = self.layout_generation;
        let bounds = self.prepare_frame(target_points);

        let ax = spec
            .axes_mut(self.axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {}", self.axes_id)))?;

        for ch in &self.channels {
            if let Some(s_idx) = ch.series_idx
                && let Some(SeriesSpec::Line { x, y, .. }) = ax.series.get_mut(s_idx)
            {
                x.clear();
                x.extend_from_slice(&ch.scratch_x);
                y.clear();
                y.extend_from_slice(&ch.scratch_y);
            }
        }

        if let Some(b) = bounds {
            ax.config.xlim = Some(b.xlim);
            ax.config.ylim = Some(b.ylim);
        } else if let AutoscaleY::Fixed(lo, hi) = self.autoscale_y {
            ax.config.ylim = Some(normalize_bounds_pair(lo, hi));
        }

        let layout_dirty = self.bounds_dirty || self.layout_generation != prev_layout_gen;
        self.rendered_generation = self.generation;
        self.bounds_dirty = false;

        Ok(StreamSyncReport {
            updated: true,
            layout_dirty,
            generation: self.generation,
            layout_generation: self.layout_generation,
            bounds,
            points_per_channel: self
                .channels
                .first()
                .map(|c| c.scratch_x.len())
                .unwrap_or(0),
        })
    }

    /// Build a serializable [`StreamFrameDelta`] from the current prepared scratch buffers.
    pub fn build_frame_delta(&self, layout_dirty: bool) -> StreamFrameDelta {
        let channels = self
            .channels
            .iter()
            .enumerate()
            .map(|(idx, ch)| StreamChannelDelta {
                channel_index: idx,
                series_idx: ch.series_idx,
                label: ch.label.clone(),
                color: ch.color.map(|c| c.to_hex()),
                x: ch.scratch_x.clone(),
                y: ch.scratch_y.clone(),
            })
            .collect();
        StreamFrameDelta {
            stream_id: self.id,
            axes_id: self.axes_id,
            generation: self.generation,
            layout_dirty,
            total_pushed: self.total_pushed,
            len: self.x.len(),
            capacity: self.x.capacity(),
            xlim: self.last_bounds.map(|b| b.xlim),
            ylim: self.last_bounds.map(|b| b.ylim),
            channels,
        }
    }
}

/// Per-axes dirty and generation tracking inside a [`StreamRegistry`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AxesStreamState {
    pub data_generation: u64,
    pub layout_generation: u64,
    pub dirty: bool,
    pub layout_dirty: bool,
}

/// Summary returned by [`StreamRegistry::sync_into_spec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistrySyncReport {
    pub any_updated: bool,
    pub layout_dirty: bool,
    pub updated_axes: Vec<usize>,
    pub layout_dirty_axes: Vec<usize>,
    pub generation: u64,
}

/// Registry managing all active [`StreamSeries`] bound to a figure with per-axes dirty tracking.
#[derive(Debug, Clone, Default, PartialEq)]
#[allow(clippy::type_complexity)]
pub struct StreamRegistry {
    streams: Vec<StreamSeries>,
    next_stream_id: u64,
    global_generation: u64,
    axes_state: BTreeMap<usize, AxesStreamState>,
    applied_axes_bounds: BTreeMap<usize, ((f64, f64), (f64, f64))>,
}
impl StreamRegistry {
    /// Create an empty [`StreamRegistry`].
    pub fn new() -> Self {
        Self {
            streams: Vec::new(),
            next_stream_id: 1,
            global_generation: 0,
            axes_state: BTreeMap::new(),
            applied_axes_bounds: BTreeMap::new(),
        }
    }

    /// Number of registered streams.
    #[inline]
    pub fn len(&self) -> usize {
        self.streams.len()
    }

    /// Returns `true` if no streams are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.streams.is_empty()
    }

    /// Monotonic global mutation counter across all registered streams.
    #[inline]
    pub fn global_generation(&self) -> u64 {
        self.global_generation
    }

    /// Returns `true` if any registered stream has un-synced mutations.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.streams.iter().any(StreamSeries::is_dirty)
    }

    /// Return the sorted list of axes IDs that currently have dirty streams.
    pub fn dirty_axes(&self) -> Vec<usize> {
        self.axes_state
            .iter()
            .filter_map(|(&aid, st)| st.dirty.then_some(aid))
            .collect()
    }

    /// Return per-axes generation/dirty state, if any streams are attached to `axes_id`.
    #[inline]
    pub fn axes_state(&self, axes_id: usize) -> Option<AxesStreamState> {
        self.axes_state.get(&axes_id).copied()
    }

    /// Register a new stream on `axes_id`, attaching pre-allocated `SeriesSpec::Line` entries
    /// to `spec` and returning its unique `stream_id`.
    pub fn register_stream(
        &mut self,
        spec: &mut FigureSpec,
        axes_id: usize,
        config: StreamConfig,
    ) -> Result<u64, CoreError> {
        let id = self.next_stream_id;
        let mut stream = StreamSeries::try_new(id, axes_id, config)?;
        stream.attach_to_spec(spec)?;
        self.next_stream_id = self.next_stream_id.wrapping_add(1).max(1);
        self.streams.push(stream);
        let st = self.axes_state.entry(axes_id).or_default();
        st.layout_dirty = true;
        st.layout_generation = st.layout_generation.wrapping_add(1);
        self.global_generation = self.global_generation.wrapping_add(1);
        Ok(id)
    }

    /// Borrow a registered stream by `stream_id`.
    #[inline]
    pub fn get(&self, stream_id: u64) -> Option<&StreamSeries> {
        self.streams.iter().find(|s| s.id == stream_id)
    }

    /// Mutably borrow a registered stream by `stream_id`.
    #[inline]
    pub fn get_mut(&mut self, stream_id: u64) -> Option<&mut StreamSeries> {
        self.streams.iter_mut().find(|s| s.id == stream_id)
    }

    fn mark_axes_dirty(&mut self, axes_id: usize) {
        self.global_generation = self.global_generation.wrapping_add(1);
        let st = self.axes_state.entry(axes_id).or_default();
        st.data_generation = st.data_generation.wrapping_add(1);
        st.dirty = true;
    }

    /// Push a single `(x, y)` sample to a single-channel stream.
    #[inline]
    pub fn push(&mut self, stream_id: u64, x: f64, y: f64) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push(x, y)?;
            s.axes_id
        };
        self.mark_axes_dirty(axes_id);
        Ok(())
    }

    /// Push one multi-channel sample `(x, ys)` to a stream.
    #[inline]
    pub fn push_multi(&mut self, stream_id: u64, x: f64, ys: &[f64]) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push_multi(x, ys)?;
            s.axes_id
        };
        self.mark_axes_dirty(axes_id);
        Ok(())
    }

    /// Push a batch of `(xs, ys)` samples to a single-channel stream.
    #[inline]
    pub fn push_batch(&mut self, stream_id: u64, xs: &[f64], ys: &[f64]) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push_batch(xs, ys)?;
            s.axes_id
        };
        if !xs.is_empty() {
            self.mark_axes_dirty(axes_id);
        }
        Ok(())
    }

    /// Push synchronized channel batches to a multi-channel stream.
    #[inline]
    pub fn push_batch_multi(
        &mut self,
        stream_id: u64,
        xs: &[f64],
        channels_ys: &[&[f64]],
    ) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push_batch_multi(xs, channels_ys)?;
            s.axes_id
        };
        if !xs.is_empty() {
            self.mark_axes_dirty(axes_id);
        }
        Ok(())
    }

    /// Clear a registered stream.
    pub fn clear_stream(&mut self, stream_id: u64) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.clear();
            s.axes_id
        };
        self.mark_axes_dirty(axes_id);
        if let Some(st) = self.axes_state.get_mut(&axes_id) {
            st.layout_dirty = true;
            st.layout_generation = st.layout_generation.wrapping_add(1);
        }
        self.applied_axes_bounds.remove(&axes_id);
        Ok(())
    }

    /// Sync all dirty streams into `spec` in-place, skipping untouched streams and untouched axes.
    ///
    /// When multiple streams share an axes, their bounds are merged cleanly so every stream
    /// remains visible.
    pub fn sync_into_spec(
        &mut self,
        spec: &mut FigureSpec,
        target_points: Option<usize>,
    ) -> Result<RegistrySyncReport, CoreError> {
        let mut updated_axes: Vec<usize> = Vec::new();
        let mut layout_dirty_axes: Vec<usize> = Vec::new();

        for s in &mut self.streams {
            if !s.is_dirty() {
                continue;
            }
            let _ = s.prepare_frame(target_points);
            let ax = spec
                .axes_mut(s.axes_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {}", s.axes_id)))?;
            for ch in &s.channels {
                if let Some(s_idx) = ch.series_idx
                    && let Some(SeriesSpec::Line { x, y, .. }) = ax.series.get_mut(s_idx)
                {
                    x.clear();
                    x.extend_from_slice(&ch.scratch_x);
                    y.clear();
                    y.extend_from_slice(&ch.scratch_y);
                }
            }
            s.rendered_generation = s.generation;
            s.bounds_dirty = false;
            if !updated_axes.contains(&s.axes_id) {
                updated_axes.push(s.axes_id);
            }
        }

        // Merge window bounds per updated axes across all streams on that axes.
        for &aid in &updated_axes {
            let mut merged_x: Option<(f64, f64)> = None;
            let mut merged_y: Option<(f64, f64)> = None;
            for s in self.streams.iter().filter(|s| s.axes_id == aid) {
                if let Some(b) = s.last_bounds {
                    merged_x = Some(match merged_x {
                        Some((a, c)) => (a.min(b.xlim.0), c.max(b.xlim.1)),
                        None => b.xlim,
                    });
                    merged_y = Some(match merged_y {
                        Some((a, c)) => (a.min(b.ylim.0), c.max(b.ylim.1)),
                        None => b.ylim,
                    });
                }
            }

            let mut axes_layout_changed = self
                .axes_state
                .get(&aid)
                .map(|st| st.layout_dirty)
                .unwrap_or(false);

            if let (Some(xlim), Some(ylim)) = (merged_x, merged_y) {
                let prev = self.applied_axes_bounds.get(&aid).copied();
                let changed = match prev {
                    Some((px, py)) => !bounds_close(px, xlim) || !bounds_close(py, ylim),
                    None => true,
                };
                if changed {
                    axes_layout_changed = true;
                    self.applied_axes_bounds.insert(aid, (xlim, ylim));
                }
                if let Some(ax) = spec.axes_mut(aid) {
                    ax.config.xlim = Some(xlim);
                    ax.config.ylim = Some(ylim);
                }
            }

            if let Some(st) = self.axes_state.get_mut(&aid) {
                st.dirty = false;
                st.layout_dirty = false;
                if axes_layout_changed {
                    st.layout_generation = st.layout_generation.wrapping_add(1);
                }
            }
            if axes_layout_changed {
                layout_dirty_axes.push(aid);
            }
        }

        updated_axes.sort_unstable();
        layout_dirty_axes.sort_unstable();

        Ok(RegistrySyncReport {
            any_updated: !updated_axes.is_empty(),
            layout_dirty: !layout_dirty_axes.is_empty(),
            updated_axes,
            layout_dirty_axes,
            generation: self.global_generation,
        })
    }

    /// Sync dirty streams into `spec` and return a compact incremental [`StreamDeltaBatch`]
    /// containing only the streams whose data changed since the previous sync.
    pub fn take_frame_deltas(
        &mut self,
        spec: &mut FigureSpec,
        target_points: Option<usize>,
    ) -> Result<StreamDeltaBatch, CoreError> {
        let dirty_ids: Vec<u64> = self
            .streams
            .iter()
            .filter(|s| s.is_dirty())
            .map(|s| s.id)
            .collect();
        let report = self.sync_into_spec(spec, target_points)?;
        let mut deltas = Vec::with_capacity(dirty_ids.len());
        for sid in dirty_ids {
            if let Some(s) = self.get(sid) {
                let ax_layout_dirty = report.layout_dirty_axes.contains(&s.axes_id);
                let mut delta = s.build_frame_delta(ax_layout_dirty);
                if let Some(&(xlim, ylim)) = self.applied_axes_bounds.get(&s.axes_id) {
                    delta.xlim = Some(xlim);
                    delta.ylim = Some(ylim);
                }
                deltas.push(delta);
            }
        }
        Ok(StreamDeltaBatch {
            protocol_version: 1,
            generation: report.generation,
            layout_dirty: report.layout_dirty,
            streams: deltas,
        })
    }
}

/// Parse an optional color string against a figure's theme/axes color cycle.
pub fn parse_stream_color(
    spec: &FigureSpec,
    axes_id: usize,
    color_str: Option<&str>,
) -> Result<Option<Color>, CoreError> {
    let Some(s) = color_str else {
        return Ok(None);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let theme = spec.effective_theme_cow();
    let cycle = spec
        .axes_ref(axes_id)
        .and_then(|ax| ax.config.cycle.as_ref())
        .unwrap_or(&theme.cycle);
    let color = parse_color_with_cycle(trimmed, cycle)?;
    Ok(Some(color))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn ring_buffer_wrap_around_and_contiguous_slices() {
        let mut rb = RingBuffer::new(4);
        assert!(rb.is_empty());
        assert_eq!(rb.capacity(), 4);
        assert_eq!(rb.as_contiguous_slices(), (&[][..], &[][..]));

        rb.push(1.0);
        rb.push(2.0);
        assert_eq!(rb.len(), 2);
        assert_eq!(rb.as_contiguous_slices(), (&[1.0, 2.0][..], &[][..]));

        rb.push(3.0);
        rb.push(4.0);
        assert!(rb.is_full());
        assert_eq!(
            rb.as_contiguous_slices(),
            (&[1.0, 2.0, 3.0, 4.0][..], &[][..])
        );

        // Wrap around
        rb.push(5.0);
        assert_eq!(rb.len(), 4);
        assert_eq!(
            rb.as_contiguous_slices(),
            (&[2.0, 3.0, 4.0][..], &[5.0][..])
        );
        assert_eq!(rb.first(), Some(&2.0));
        assert_eq!(rb.last(), Some(&5.0));
        assert_eq!(rb.get(0), Some(&2.0));
        assert_eq!(rb.get(3), Some(&5.0));
        assert_eq!(rb.get(4), None);

        // Batch push wrapping across boundary
        rb.push_batch(&[6.0, 7.0, 8.0]);
        let collected: Vec<f64> = rb.iter().copied().collect();
        assert_eq!(collected, vec![5.0, 6.0, 7.0, 8.0]);

        // Batch larger than capacity keeps only the newest `capacity` samples
        rb.push_batch(&[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        assert_eq!(
            rb.as_contiguous_slices(),
            (&[12.0, 13.0, 14.0, 15.0][..], &[][..])
        );

        // Clear preserves backing capacity
        let backing_before = rb.backing_capacity();
        rb.clear();
        assert!(rb.is_empty());
        assert_eq!(rb.backing_capacity(), backing_before);
    }

    #[test]
    fn ring_buffer_zero_heap_growth_steady_state() {
        let cap = 4096;
        let mut rb = RingBuffer::new(cap);
        let initial_backing = rb.backing_capacity();
        let batch_x: Vec<f64> = (0..256).map(|i| i as f64).collect();

        // Warm up past capacity and continue for 200 wraps.
        for _ in 0..200 {
            rb.push_batch(&batch_x);
            assert_eq!(rb.backing_capacity(), initial_backing);
        }
        assert_eq!(rb.len(), cap);
        assert_eq!(rb.backing_capacity(), initial_backing);
    }

    #[test]
    fn sliding_window_monotonic_bounds_and_hysteresis() {
        let mut stream = StreamSeries::single(1, 0, 1024, Some(10.0)).unwrap();
        let mut prev_xlim = (f64::NEG_INFINITY, f64::NEG_INFINITY);

        for i in 0..50 {
            let x = i as f64 * 0.5;
            let y = (x * 0.5).sin();
            stream.push(x, y).unwrap();
            let b = stream.window_bounds().unwrap();
            assert!(
                b.xlim.0 >= prev_xlim.0 - 1e-12,
                "xlim.0 must be monotonic: {:?} vs {:?}",
                b.xlim,
                prev_xlim
            );
            assert!(
                b.xlim.1 >= prev_xlim.1 - 1e-12,
                "xlim.1 must be monotonic: {:?} vs {:?}",
                b.xlim,
                prev_xlim
            );
            assert!(((b.xlim.1 - b.xlim.0) - 10.0).abs() < 1e-9);
            prev_xlim = b.xlim;
        }

        // Now test hysteresis: small oscillation inside bounds should NOT change ylim.
        let mut fig = FigureSpec::subplots(1, 1);
        let mut reg = StreamRegistry::new();
        let cfg = StreamConfig::single(512, Some(10.0)).with_autoscale_y(AutoscaleY::Auto {
            pad_frac: 0.1,
            hysteresis: 0.3,
        });
        let sid = reg.register_stream(&mut fig, 0, cfg).unwrap();

        // Establish range [-10, 10]
        reg.push_batch(sid, &[0.0, 1.0, 2.0], &[-10.0, 0.0, 10.0])
            .unwrap();
        let rep1 = reg.sync_into_spec(&mut fig, None).unwrap();
        assert!(rep1.layout_dirty);
        let ylim1 = fig.axes_ref(0).unwrap().config.ylim.unwrap();

        // Push points well inside [-10, 10] while still inside the initial 10s window
        reg.push_batch(sid, &[3.0, 4.0], &[-8.0, 8.0]).unwrap();
        let rep2 = reg.sync_into_spec(&mut fig, None).unwrap();
        assert!(rep2.any_updated);
        assert!(
            !rep2.layout_dirty,
            "unchanged x/y bounds within hysteresis deadband should skip layout"
        );
        assert_eq!(fig.axes_ref(0).unwrap().config.ylim.unwrap(), ylim1);

        // Spike outside current range expands immediately without clipping.
        reg.push(sid, 5.0, 25.0).unwrap();
        let rep3 = reg.sync_into_spec(&mut fig, None).unwrap();
        assert!(rep3.layout_dirty);
        let ylim3 = fig.axes_ref(0).unwrap().config.ylim.unwrap();
        assert!(ylim3.1 >= 25.0);
    }

    #[test]
    fn nan_handling_and_downsampling_minmax_and_lttb() {
        let n = 10_000;
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for i in 0..n {
            let x = i as f64 * 0.001;
            let mut y = (x * 15.0).sin() + 0.25 * (x * 73.0).cos();
            if i == 2500 {
                y = 99.5; // Sharp peak that MinMax MUST preserve
            }
            if (5000..5010).contains(&i) {
                y = f64::NAN; // Telemetry dropout gap
            }
            xs.push(x);
            ys.push(y);
        }

        // MinMax preserves sharp peak and NaN break
        let cfg_mm = StreamConfig::single(n, None).with_downsample(DownsampleMethod::MinMax, 400);
        let mut s_mm = StreamSeries::try_new(1, 0, cfg_mm).unwrap();
        s_mm.push_batch(&xs, &ys).unwrap();
        s_mm.prepare_frame(None).unwrap();
        let px = s_mm.channels()[0].prepared_x();
        let py = s_mm.channels()[0].prepared_y();
        assert!(px.len() <= 405 && px.len() >= 100, "got {} pts", px.len());
        assert!(
            py.iter().copied().any(|v| (v - 99.5).abs() < 1e-9),
            "MinMax must preserve extreme spike"
        );
        assert!(
            py.iter().any(|v| v.is_nan()),
            "MinMax must preserve NaN pen-up break"
        );

        // LTTB respects budget and preserves NaN break
        let cfg_lttb = StreamConfig::single(n, None).with_downsample(DownsampleMethod::Lttb, 400);
        let mut s_lttb = StreamSeries::try_new(2, 0, cfg_lttb).unwrap();
        s_lttb.push_batch(&xs, &ys).unwrap();
        s_lttb.prepare_frame(None).unwrap();
        let lpx = s_lttb.channels()[0].prepared_x();
        let lpy = s_lttb.channels()[0].prepared_y();
        assert!(
            lpx.len() <= 405 && lpx.len() >= 100,
            "got {} pts",
            lpx.len()
        );
        assert!(
            lpy.iter().any(|v| v.is_nan()),
            "LTTB must preserve NaN pen-up break"
        );
    }

    #[test]
    fn unchanged_axes_skip_re_layout_and_zero_steady_state_heap_growth() {
        let mut fig = FigureSpec::subplots(1, 2);
        let mut reg = StreamRegistry::new();

        let cfg0 = StreamConfig::single(16_384, Some(100.0))
            .with_autoscale_y(AutoscaleY::Fixed(-2.0, 2.0))
            .with_downsample(DownsampleMethod::MinMax, 1024);
        let cfg1 = StreamConfig::single(16_384, Some(100.0))
            .with_autoscale_y(AutoscaleY::Fixed(-2.0, 2.0));

        let s0 = reg.register_stream(&mut fig, 0, cfg0).unwrap();
        let s1 = reg.register_stream(&mut fig, 1, cfg1).unwrap();

        // Warm up both streams
        let warm_x: Vec<f64> = (0..1000).map(|i| i as f64 * 0.05).collect();
        let warm_y: Vec<f64> = warm_x.iter().map(|x| x.sin()).collect();
        reg.push_batch(s0, &warm_x, &warm_y).unwrap();
        reg.push_batch(s1, &warm_x, &warm_y).unwrap();
        let _ = reg.sync_into_spec(&mut fig, None).unwrap();

        // Snapshot heap capacities after warmup
        let (x_ring_cap, y_ring_cap, scratch_caps) = {
            let st = reg.get(s0).unwrap();
            (
                st.x_backing_capacity(),
                st.channels()[0].y_backing_capacity(),
                st.channels()[0].scratch_capacities(),
            )
        };
        let (spec_x_cap, spec_y_cap) = match &fig.axes_ref(0).unwrap().series[0] {
            SeriesSpec::Line { x, y, .. } => (x.capacity(), y.capacity()),
            _ => panic!("expected line series"),
        };

        // Push ONLY to stream 0 within the initial 100s window -> axes 1 stays untouched,
        // axes 0 layout stays clean, and ZERO vector capacities grow!
        let mut t = 50.0_f64;
        let batch_len = 64;
        let mut bx = vec![0.0; batch_len];
        let mut by = vec![0.0; batch_len];
        let start = Instant::now();
        let ticks = 120;
        for _ in 0..ticks {
            for j in 0..batch_len {
                t += 0.005;
                bx[j] = t;
                by[j] = (t * 2.0).sin();
            }
            reg.push_batch(s0, &bx, &by).unwrap();
            assert_eq!(reg.dirty_axes(), vec![0]);
            let rep = reg.sync_into_spec(&mut fig, None).unwrap();
            assert_eq!(rep.updated_axes, vec![0]);
            assert!(
                !rep.layout_dirty,
                "fixed Y and stationary X window must skip layout"
            );
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let per_tick_ms = elapsed_ms / ticks as f64;
        assert!(
            per_tick_ms < 8.3,
            "steady-state push_batch + sync exceeded 120 FPS budget: {per_tick_ms:.3} ms/tick"
        );

        // Verify zero heap growth across ring buffer, scratch buffers, and FigureSpec Line vecs.
        let st = reg.get(s0).unwrap();
        assert_eq!(st.x_backing_capacity(), x_ring_cap);
        assert_eq!(st.channels()[0].y_backing_capacity(), y_ring_cap);
        assert_eq!(st.channels()[0].scratch_capacities(), scratch_caps);
        match &fig.axes_ref(0).unwrap().series[0] {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.capacity(), spec_x_cap);
                assert_eq!(y.capacity(), spec_y_cap);
            }
            _ => panic!("expected line series"),
        }
    }

    #[test]
    fn multi_channel_and_delta_payload_roundtrip() {
        let mut fig = FigureSpec::subplots(1, 1);
        let mut reg = StreamRegistry::new();
        let mut cfg = StreamConfig::multi(64, Some(5.0), 3);
        cfg.channels[0].label = Some("Ch A".to_string());
        cfg.channels[1].label = Some("Ch B".to_string());
        cfg.channels[2].label = Some("Ch C".to_string());

        let sid = reg.register_stream(&mut fig, 0, cfg).unwrap();
        assert_eq!(fig.axes_ref(0).unwrap().series.len(), 3);

        reg.push_multi(sid, 0.0, &[1.0, 2.0, 3.0]).unwrap();
        reg.push_batch_multi(
            sid,
            &[1.0, 2.0, 3.0],
            &[&[1.5, 2.0, 2.5], &[2.5, 3.0, 3.5], &[3.5, 4.0, 4.5]],
        )
        .unwrap();

        let batch = reg.take_frame_deltas(&mut fig, None).unwrap();
        assert_eq!(batch.protocol_version, 1);
        assert_eq!(batch.streams.len(), 1);
        assert_eq!(batch.streams[0].channels.len(), 3);
        assert_eq!(batch.streams[0].channels[2].y, vec![3.0, 3.5, 4.0, 4.5]);

        let json = serde_json::to_string(&batch).unwrap();
        let parsed: StreamDeltaBatch = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, batch);

        // Subsequent take_frame_deltas without new pushes emits zero dirty streams
        let empty = reg.take_frame_deltas(&mut fig, None).unwrap();
        assert!(empty.streams.is_empty());
        assert!(!empty.layout_dirty);
    }
}
