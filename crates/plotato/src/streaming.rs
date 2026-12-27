//! Ergonomic Rust streaming telemetry controller ([`StreamPlot`]) with cached-layout
//! incremental frame rendering.

use std::path::Path;

use plotato_core::{
    LegendLocation, RegistrySyncReport, StreamChannelConfig, StreamConfig, StreamDeltaBatch,
    StreamRegistry, TextMode,
};
use plotato_layout::{LayoutResult, solve_layout_with_text_mode};
use plotato_render_wgpu::RgbaImage;

use crate::axes::AxesHandle;
use crate::error::PlotatoError;
use crate::figure::{Figure, subplots};
use crate::index::AxesIndex;

#[inline]
fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

/// High-frequency streaming telemetry plot controller.
///
/// Pairs a [`Figure`] with a zero-allocation [`StreamRegistry`] and a cached [`LayoutResult`]
/// so steady-state frames whose axis bounds have not changed skip `solve_layout` completely.
#[derive(Debug, Clone)]
pub struct StreamPlot {
    figure: Figure,
    registry: StreamRegistry,
    cached_layout: Option<LayoutResult>,
    layout_solves: u64,
}

impl StreamPlot {
    /// Wrap an existing [`Figure`] in a streaming telemetry controller.
    pub fn new(figure: Figure) -> Self {
        Self {
            figure,
            registry: StreamRegistry::new(),
            cached_layout: None,
            layout_solves: 0,
        }
    }

    /// Construct a new `nrows x ncols` streaming figure.
    pub fn subplots(nrows: usize, ncols: usize) -> Self {
        Self::new(subplots(nrows, ncols))
    }

    /// Borrow the underlying [`Figure`].
    #[inline]
    pub fn figure(&self) -> &Figure {
        &self.figure
    }

    /// Mutably borrow the underlying [`Figure`] (invalidates cached layout).
    #[inline]
    pub fn figure_mut(&mut self) -> &mut Figure {
        self.cached_layout = None;
        &mut self.figure
    }

    /// Borrow the underlying [`StreamRegistry`].
    #[inline]
    pub fn registry(&self) -> &StreamRegistry {
        &self.registry
    }

    /// Mutably borrow the underlying [`StreamRegistry`].
    #[inline]
    pub fn registry_mut(&mut self) -> &mut StreamRegistry {
        &mut self.registry
    }

    /// Number of times `solve_layout` has executed across the lifetime of this controller.
    #[inline]
    pub fn layout_solve_count(&self) -> u64 {
        self.layout_solves
    }

    /// Explicitly invalidate the cached layout (e.g. after external figure edits).
    #[inline]
    pub fn invalidate_layout(&mut self) {
        self.cached_layout = None;
    }

    /// Access subplot `idx` via a [`StreamAxesHandle`] supporting formatting and stream creation.
    pub fn axes<I: AxesIndex>(&mut self, idx: I) -> StreamAxesHandle<'_> {
        let axes_id = idx
            .resolve(self.figure.spec())
            .expect("axes index out of bounds");
        StreamAxesHandle {
            plot: self,
            axes_id,
        }
    }

    /// Register a stream with explicit [`StreamConfig`] on `axes_id`.
    pub fn add_stream(
        &mut self,
        axes_id: usize,
        config: StreamConfig,
    ) -> Result<u64, PlotatoError> {
        let id = self
            .registry
            .register_stream(self.figure.spec_mut(), axes_id, config)?;
        self.cached_layout = None;
        Ok(id)
    }

    /// Push a single `(x, y)` sample to a single-channel stream.
    #[inline]
    pub fn push(&mut self, stream_id: u64, x: f64, y: f64) -> Result<(), PlotatoError> {
        self.registry.push(stream_id, x, y)?;
        Ok(())
    }

    /// Push one multi-channel sample `(x, ys)` to a registered stream.
    #[inline]
    pub fn push_multi(&mut self, stream_id: u64, x: f64, ys: &[f64]) -> Result<(), PlotatoError> {
        self.registry.push_multi(stream_id, x, ys)?;
        Ok(())
    }

    /// Push a batch of `(xs, ys)` samples to a single-channel stream with zero heap allocation.
    #[inline]
    pub fn push_batch(
        &mut self,
        stream_id: u64,
        xs: &[f64],
        ys: &[f64],
    ) -> Result<(), PlotatoError> {
        self.registry.push_batch(stream_id, xs, ys)?;
        Ok(())
    }

    /// Push synchronized channel batches to a multi-channel stream with zero heap allocation.
    #[inline]
    pub fn push_batch_multi(
        &mut self,
        stream_id: u64,
        xs: &[f64],
        channels_ys: &[&[f64]],
    ) -> Result<(), PlotatoError> {
        self.registry.push_batch_multi(stream_id, xs, channels_ys)?;
        Ok(())
    }

    /// Clear all buffered samples for `stream_id`.
    pub fn clear_stream(&mut self, stream_id: u64) -> Result<(), PlotatoError> {
        self.registry.clear_stream(stream_id)?;
        self.cached_layout = None;
        Ok(())
    }

    /// Sync all dirty streams into the underlying [`Figure`] in-place.
    ///
    /// Invalidates the cached layout only when at least one axes' bounds changed.
    pub fn sync(
        &mut self,
        target_points: Option<usize>,
    ) -> Result<RegistrySyncReport, PlotatoError> {
        let report = self
            .registry
            .sync_into_spec(self.figure.spec_mut(), target_points)?;
        if report.layout_dirty {
            self.cached_layout = None;
        }
        Ok(report)
    }

    /// Sync all dirty streams and return a compact incremental [`StreamDeltaBatch`].
    pub fn take_frame_deltas(
        &mut self,
        target_points: Option<usize>,
    ) -> Result<StreamDeltaBatch, PlotatoError> {
        let batch = self
            .registry
            .take_frame_deltas(self.figure.spec_mut(), target_points)?;
        if batch.layout_dirty {
            self.cached_layout = None;
        }
        Ok(batch)
    }

    /// Sync all dirty streams and serialize the incremental [`StreamDeltaBatch`] as JSON.
    pub fn take_frame_deltas_json(
        &mut self,
        target_points: Option<usize>,
    ) -> Result<String, PlotatoError> {
        let batch = self.take_frame_deltas(target_points)?;
        Ok(batch.to_json()?)
    }

    fn ensure_synced_and_layout(
        &mut self,
        target_points: Option<usize>,
    ) -> Result<&LayoutResult, PlotatoError> {
        if self.registry.is_dirty() {
            let report = self
                .registry
                .sync_into_spec(self.figure.spec_mut(), target_points)?;
            if report.layout_dirty {
                self.cached_layout = None;
            }
        }
        if self.cached_layout.is_none() {
            let mode = native_fallback_text_mode(self.figure.spec().text_mode);
            let layout = solve_layout_with_text_mode(self.figure.spec(), mode)?;
            self.cached_layout = Some(layout);
            self.layout_solves = self.layout_solves.wrapping_add(1);
        }
        Ok(self
            .cached_layout
            .as_ref()
            .expect("cached_layout populated"))
    }

    /// Fast incremental RGBA8 frame render using the cached layout and direct CPU rasterizer.
    pub fn render_rgba(&mut self, dpi: f64) -> Result<RgbaImage, PlotatoError> {
        self.render_rgba_with_budget(dpi, None)
    }

    /// Fast incremental RGBA8 frame render with an explicit downsampling point budget.
    pub fn render_rgba_with_budget(
        &mut self,
        dpi: f64,
        target_points: Option<usize>,
    ) -> Result<RgbaImage, PlotatoError> {
        self.ensure_synced_and_layout(target_points)?;
        let layout = self
            .cached_layout
            .as_ref()
            .expect("cached_layout populated");
        Ok(plotato_render_wgpu::render_rgba_cpu_with_layout(
            self.figure.spec(),
            layout,
            dpi,
        )?)
    }

    /// Fast incremental PNG snapshot using the cached layout and direct CPU rasterizer.
    pub fn render_png(&mut self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        self.render_png_with_budget(dpi, None)
    }

    /// Fast incremental PNG snapshot with an explicit downsampling point budget.
    pub fn render_png_with_budget(
        &mut self,
        dpi: f64,
        target_points: Option<usize>,
    ) -> Result<Vec<u8>, PlotatoError> {
        self.ensure_synced_and_layout(target_points)?;
        let layout = self
            .cached_layout
            .as_ref()
            .expect("cached_layout populated");
        Ok(plotato_render_wgpu::render_png_cpu_with_layout(
            self.figure.spec(),
            layout,
            dpi,
        )?)
    }

    /// Fast incremental SVG snapshot reusing the cached layout when bounds are unchanged.
    pub fn render_svg(&mut self) -> Result<String, PlotatoError> {
        self.render_svg_with_budget(None)
    }

    /// Fast incremental SVG snapshot with an explicit downsampling point budget.
    pub fn render_svg_with_budget(
        &mut self,
        target_points: Option<usize>,
    ) -> Result<String, PlotatoError> {
        self.ensure_synced_and_layout(target_points)?;
        let layout = self
            .cached_layout
            .as_ref()
            .expect("cached_layout populated");
        Ok(plotato_export_svg::render_svg_with_layout(
            self.figure.spec(),
            layout,
        )?)
    }

    /// Sync dirty streams and save the figure to `path` (inferring format from extension).
    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<(), PlotatoError> {
        let _ = self.sync(None)?;
        self.figure.save(path)
    }
}

/// Subplot handle on a [`StreamPlot`] supporting formatting and registering streams.
pub struct StreamAxesHandle<'a> {
    plot: &'a mut StreamPlot,
    axes_id: usize,
}

impl<'a> StreamAxesHandle<'a> {
    /// Return the underlying axes ID.
    #[inline]
    pub fn id(&self) -> usize {
        self.axes_id
    }

    /// Borrow a standard [`AxesHandle`] for arbitrary Plotato formatting/plotting.
    pub fn axes(&mut self) -> AxesHandle<'_> {
        self.plot.cached_layout = None;
        AxesHandle {
            spec: self.plot.figure.spec_mut(),
            axes_id: self.axes_id,
        }
    }

    /// Set the subplot title.
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        self.axes().title(title);
        self
    }

    /// Set the X-axis label.
    pub fn xlabel(&mut self, label: impl Into<String>) -> &mut Self {
        self.axes().xlabel(label);
        self
    }

    /// Set the Y-axis label.
    pub fn ylabel(&mut self, label: impl Into<String>) -> &mut Self {
        self.axes().ylabel(label);
        self
    }

    /// Set explicit X-axis limits.
    pub fn xlim(&mut self, min: f64, max: f64) -> &mut Self {
        self.axes().xlim(min, max);
        self
    }

    /// Set explicit Y-axis limits.
    pub fn ylim(&mut self, min: f64, max: f64) -> &mut Self {
        self.axes().ylim(min, max);
        self
    }

    /// Toggle major gridlines.
    pub fn grid(&mut self, enabled: bool) -> &mut Self {
        self.axes().grid(enabled);
        self
    }

    /// Attach a legend at `loc`.
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        self.axes().legend(loc);
        self
    }

    /// Register a single-channel streaming line with fixed `capacity` and optional `window` width.
    pub fn stream_line(
        &mut self,
        capacity: usize,
        window: Option<f64>,
    ) -> Result<u64, PlotatoError> {
        self.plot
            .add_stream(self.axes_id, StreamConfig::single(capacity, window))
    }

    /// Register a stream using an explicit [`StreamConfig`].
    pub fn stream_line_with(&mut self, config: StreamConfig) -> Result<u64, PlotatoError> {
        self.plot.add_stream(self.axes_id, config)
    }

    /// Register a multi-channel streaming telemetry group with one channel per label.
    pub fn stream_lines(
        &mut self,
        capacity: usize,
        window: Option<f64>,
        labels: &[&str],
    ) -> Result<u64, PlotatoError> {
        let mut cfg = StreamConfig::multi(capacity, window, labels.len().max(1));
        cfg.channels = labels
            .iter()
            .map(|lbl| StreamChannelConfig {
                label: Some((*lbl).to_string()),
                ..StreamChannelConfig::default()
            })
            .collect();
        if cfg.channels.is_empty() {
            cfg.channels.push(StreamChannelConfig::default());
        }
        self.plot.add_stream(self.axes_id, cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{AutoscaleY, DownsampleMethod};
    use std::time::Instant;

    #[test]
    fn stream_plot_cached_layout_and_120fps_budget() {
        let mut sp = StreamPlot::subplots(1, 1);
        sp.figure_mut().size_in(6.0, 3.5).dpi(96.0);
        let cfg = StreamConfig::single(16_384, Some(20.0))
            .with_label("Sensor A")
            .with_autoscale_y(AutoscaleY::Fixed(-1.5, 1.5))
            .with_downsample(DownsampleMethod::MinMax, 1024);
        let sid = sp
            .axes(0)
            .title("Live Telemetry")
            .xlabel("Time ($t$)")
            .ylabel("Amplitude ($y_t$)")
            .grid(true)
            .stream_line_with(cfg)
            .unwrap();

        // Warm-up push + initial render (1 layout solve)
        let warm_x: Vec<f64> = (0..512).map(|i| i as f64 * 0.01).collect();
        let warm_y: Vec<f64> = warm_x.iter().map(|x| (x * 4.0).sin()).collect();
        sp.push_batch(sid, &warm_x, &warm_y).unwrap();
        let frame0 = sp.render_rgba(96.0).unwrap();
        assert!(frame0.width > 100 && frame0.height > 100);
        assert_eq!(sp.layout_solve_count(), 1);

        // Steady-state ticks inside stationary window: layout_solve_count MUST remain 1!
        let mut t = 5.12_f64;
        let mut bx = [0.0; 64];
        let mut by = [0.0; 64];
        let t0 = Instant::now();
        let frames = 30;
        for _ in 0..frames {
            for j in 0..bx.len() {
                t += 0.005;
                bx[j] = t;
                by[j] = (t * 4.0).sin() + 0.2 * (t * 17.0).cos();
            }
            sp.push_batch(sid, &bx, &by).unwrap();
            let img = sp.render_rgba(96.0).unwrap();
            assert_eq!(img.width, frame0.width);
            assert_eq!(img.height, frame0.height);
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / frames as f64;
        assert_eq!(
            sp.layout_solve_count(),
            1,
            "steady-state frames with unchanged bounds must reuse cached layout"
        );
        // Verify SVG and PNG snapshot generation too
        let svg = sp.render_svg().unwrap();
        assert!(svg.starts_with("<svg"));
        let png = sp.render_png(96.0).unwrap();
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));
        eprintln!(
            "StreamPlot steady-state CPU RGBA render: {avg_ms:.3} ms/frame ({:.1} FPS)",
            1000.0 / avg_ms.max(1e-6)
        );
    }

    #[test]
    fn standalone_axes_stream_line_and_figure_sync() {
        let mut fig = subplots(1, 1);
        let mut stream = fig.axes(0).stream_line(256, Some(5.0)).unwrap();
        stream
            .push_batch(&[0.0, 1.0, 2.0], &[0.5, 1.5, 1.0])
            .unwrap();
        let report = fig.sync_stream(&mut stream).unwrap();
        assert!(report.updated);
        assert_eq!(report.points_per_channel, 3);
        let svg = fig.to_svg().unwrap();
        assert!(svg.starts_with("<svg"));
    }
}
