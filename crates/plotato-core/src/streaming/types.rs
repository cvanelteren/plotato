use plotato_style::{Color, LineStyle};
use serde::{Deserialize, Serialize};

use crate::CoreError;

use super::{AutoscaleY, DEFAULT_STREAM_MAX_POINTS, DownsampleMethod, RingBuffer};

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
    pub(super) y: RingBuffer<f64>,
    pub(super) scratch_x: Vec<f64>,
    pub(super) scratch_y: Vec<f64>,
}

impl StreamChannel {
    pub(super) fn try_new(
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
