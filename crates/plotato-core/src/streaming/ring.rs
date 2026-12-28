use serde::{Deserialize, Serialize};

use crate::CoreError;

use super::{DEFAULT_Y_HYSTERESIS, DEFAULT_Y_PAD_FRAC};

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
        Self::try_new(capacity)
            .unwrap_or_else(|err| panic!("ring buffer capacity must be >= 1: {err}"))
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
pub(super) fn normalize_bounds_pair(lo: f64, hi: f64) -> (f64, f64) {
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
pub(super) fn bounds_close(a: (f64, f64), b: (f64, f64)) -> bool {
    let span = (a.1 - a.0).abs().max((b.1 - b.0).abs()).max(1.0);
    let tol = span * 1e-9;
    (a.0 - b.0).abs() <= tol && (a.1 - b.1).abs() <= tol
}
