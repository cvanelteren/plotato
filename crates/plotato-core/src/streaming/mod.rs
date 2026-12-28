//! Zero-allocation ring-buffer streaming telemetry core for Plotato.
//!
//! Provides fixed-capacity circular buffers ([`RingBuffer`]), single- and multi-channel
//! streaming series ([`StreamSeries`]), sliding-window auto-ranging with hysteresis
//! ([`AutoscaleY`]), automatic Min-Max and LTTB downsampling ([`DownsampleMethod`]),
//! generation-tracked dirty flags ([`StreamRegistry`]), and compact incremental frame
//! delta payloads ([`StreamDeltaBatch`]) for 60-120 FPS live plotting.

mod downsample;
mod registry;
mod ring;
mod stream;
mod sync;
#[cfg(test)]
mod tests;
mod types;

pub use downsample::downsample_ring_into;
pub use registry::{AxesStreamState, RegistrySyncReport, StreamRegistry, parse_stream_color};
pub use ring::{AutoscaleY, DownsampleMethod, RingBuffer, YRangeTracker};
pub use stream::StreamSeries;
pub use types::{
    StreamChannel, StreamChannelConfig, StreamChannelDelta, StreamConfig, StreamDeltaBatch,
    StreamFrameDelta, StreamSyncReport, StreamWindowBounds,
};

/// Default relative Y-axis padding added above and below visible telemetry data.
pub const DEFAULT_Y_PAD_FRAC: f64 = 0.08;
/// Default hysteresis factor in `[0.0, 0.99]` preventing Y-axis jitter on small oscillations.
pub const DEFAULT_Y_HYSTERESIS: f64 = 0.2;
/// Default maximum rendered points per stream channel before automatic downsampling triggers.
pub const DEFAULT_STREAM_MAX_POINTS: usize = 2048;
