use plotato_style::MarkerShape;

use crate::CoreError;
use crate::spec::{FigureSpec, SeriesSpec, StepMode};

use super::ring::normalize_bounds_pair;
use super::types::StreamChannel;
use super::{
    AutoscaleY, DownsampleMethod, RingBuffer, StreamConfig, StreamWindowBounds, YRangeTracker,
};

/// Fixed-capacity ring-buffer telemetry stream supporting single or multiple synchronized channels.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamSeries {
    pub(super) id: u64,
    pub(super) axes_id: usize,
    pub(super) x: RingBuffer<f64>,
    pub(super) channels: Vec<StreamChannel>,
    pub(super) window_width: Option<f64>,
    pub(super) autoscale_y: AutoscaleY,
    pub(super) y_tracker: YRangeTracker,
    pub(super) downsample: DownsampleMethod,
    pub(super) max_points: usize,
    pub(super) generation: u64,
    pub(super) rendered_generation: u64,
    pub(super) layout_generation: u64,
    pub(super) bounds_dirty: bool,
    pub(super) last_bounds: Option<StreamWindowBounds>,
    pub(super) is_monotonic_x: bool,
    pub(super) has_nan_x: bool,
    pub(super) last_finite_x: Option<f64>,
    pub(super) total_pushed: u64,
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
}
