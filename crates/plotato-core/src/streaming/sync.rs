use crate::CoreError;
use crate::spec::{FigureSpec, SeriesSpec};

use super::downsample::{downsample_ring_into, ring_get, ring_lower_bound_monotonic};
use super::ring::{bounds_close, normalize_bounds_pair};
use super::{
    AutoscaleY, StreamChannelDelta, StreamFrameDelta, StreamSeries, StreamSyncReport,
    StreamWindowBounds,
};

impl StreamSeries {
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
