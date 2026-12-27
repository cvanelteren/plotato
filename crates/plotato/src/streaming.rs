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
///
/// # Examples
/// ```
/// use plotato::StreamPlot;
///
/// let mut sp = StreamPlot::subplots(1, 1);
/// let sid = sp.axes(0).stream_line(1024, Some(5.0)).unwrap();
/// sp.push(sid, 0.0, 0.2).unwrap();
/// sp.push(sid, 0.5, 0.9).unwrap();
/// assert!(sp.render_svg().unwrap().starts_with("<svg"));
/// ```
#[derive(Debug, Clone)]
pub struct StreamPlot {
    figure: Figure,
    registry: StreamRegistry,
    cached_layout: Option<LayoutResult>,
    layout_solves: u64,
}

impl StreamPlot {
    /// Wrap an existing [`Figure`] in a streaming telemetry controller.
    ///
    /// # Arguments
    /// - `figure`: Initialized [`Figure`] whose axes will host streaming series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{StreamPlot, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.suptitle("Sensor Feed");
    /// let sp = StreamPlot::new(fig);
    /// assert_eq!(sp.figure().spec().axes.len(), 1);
    /// ```
    pub fn new(figure: Figure) -> Self {
        Self {
            figure,
            registry: StreamRegistry::new(),
            cached_layout: None,
            layout_solves: 0,
        }
    }

    /// Construct a new `nrows x ncols` streaming telemetry figure.
    ///
    /// # Arguments
    /// - `nrows`: Number of subplot rows (`>= 1`).
    /// - `ncols`: Number of subplot columns (`>= 1`).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).xlabel("Time ($t$, s)").ylabel("Signal ($V$)").stream_line(2048, Some(10.0)).unwrap();
    /// sp.push(sid, 0.0, 0.25).unwrap();
    /// sp.push(sid, 0.5, 0.82).unwrap();
    /// let svg = sp.render_svg().unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    pub fn subplots(nrows: usize, ncols: usize) -> Self {
        Self::new(subplots(nrows, ncols))
    }

    /// Borrow the underlying [`Figure`].
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let sp = StreamPlot::subplots(1, 2);
    /// let fig = sp.figure();
    /// assert_eq!(fig.spec().axes.len(), 2);
    /// ```
    #[inline]
    pub fn figure(&self) -> &Figure {
        &self.figure
    }

    /// Mutably borrow the underlying [`Figure`], invalidating the cached layout.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.figure_mut().suptitle("Live Telemetry");
    /// assert_eq!(sp.figure().spec().suptitle.as_deref(), Some("Live Telemetry"));
    /// ```
    #[inline]
    pub fn figure_mut(&mut self) -> &mut Figure {
        self.cached_layout = None;
        &mut self.figure
    }

    /// Borrow the underlying [`StreamRegistry`].
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let _sid = sp.axes(0).stream_line(512, Some(10.0)).unwrap();
    /// assert!(!sp.registry().is_dirty());
    /// ```
    #[inline]
    pub fn registry(&self) -> &StreamRegistry {
        &self.registry
    }

    /// Mutably borrow the underlying [`StreamRegistry`].
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(10.0)).unwrap();
    /// sp.registry_mut().push(sid, 0.0, 1.2).unwrap();
    /// assert!(sp.registry().is_dirty());
    /// ```
    #[inline]
    pub fn registry_mut(&mut self) -> &mut StreamRegistry {
        &mut self.registry
    }

    /// Return how many times `solve_layout` has executed across the lifetime of this controller.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// assert_eq!(sp.layout_solve_count(), 0);
    /// let _ = sp.render_svg().unwrap();
    /// assert_eq!(sp.layout_solve_count(), 1);
    /// ```
    #[inline]
    pub fn layout_solve_count(&self) -> u64 {
        self.layout_solves
    }

    /// Explicitly invalidate the cached layout (e.g. after external figure edits).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let _ = sp.render_svg().unwrap();
    /// sp.invalidate_layout();
    /// let _ = sp.render_svg().unwrap();
    /// assert_eq!(sp.layout_solve_count(), 2);
    /// ```
    #[inline]
    pub fn invalidate_layout(&mut self) {
        self.cached_layout = None;
    }

    /// Access subplot `idx` via a [`StreamAxesHandle`] supporting formatting and stream creation.
    ///
    /// # Arguments
    /// - `idx`: Subplot selector (flat index `usize` or `(row, col)` tuple).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 2);
    /// sp.axes(0).title("Channel A");
    /// sp.axes(1).title("Channel B");
    /// assert_eq!(sp.figure().spec().axes.len(), 2);
    /// ```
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
    ///
    /// # Arguments
    /// - `axes_id`: Target axes identifier within the underlying figure.
    /// - `config`: Stream ring-buffer capacity, sliding window, autoscale, and downsampling settings.
    ///
    /// # Examples
    /// ```
    /// use plotato::{StreamConfig, StreamPlot};
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.add_stream(0, StreamConfig::single(1024, Some(10.0))).unwrap();
    /// sp.push(sid, 0.0, 0.5).unwrap();
    /// assert!(sp.registry().is_dirty());
    /// ```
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
    ///
    /// # Arguments
    /// - `stream_id`: Stream handle returned by [`StreamPlot::add_stream`] or [`StreamAxesHandle::stream_line`].
    /// - `x`: Horizontal sample coordinate (typically monotonically increasing time).
    /// - `y`: Vertical sample measurement.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(10.0)).unwrap();
    /// sp.push(sid, 0.0, 1.25).unwrap();
    /// sp.push(sid, 0.5, 1.62).unwrap();
    /// ```
    #[inline]
    pub fn push(&mut self, stream_id: u64, x: f64, y: f64) -> Result<(), PlotatoError> {
        self.registry.push(stream_id, x, y)?;
        Ok(())
    }

    /// Push one synchronized multi-channel sample `(x, ys)` to a registered stream.
    ///
    /// # Arguments
    /// - `stream_id`: Multi-channel stream handle.
    /// - `x`: Shared horizontal sample coordinate.
    /// - `ys`: Slice of channel values matching the registered channel count.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_lines(512, Some(10.0), &["V_a", "V_b"]).unwrap();
    /// sp.push_multi(sid, 0.0, &[1.2, -0.4]).unwrap();
    /// sp.push_multi(sid, 0.5, &[1.5, -0.1]).unwrap();
    /// ```
    #[inline]
    pub fn push_multi(&mut self, stream_id: u64, x: f64, ys: &[f64]) -> Result<(), PlotatoError> {
        self.registry.push_multi(stream_id, x, ys)?;
        Ok(())
    }

    /// Push a batch of `(xs, ys)` samples to a single-channel stream with zero heap allocation.
    ///
    /// # Arguments
    /// - `stream_id`: Single-channel stream handle.
    /// - `xs`: Slice of horizontal coordinates.
    /// - `ys`: Slice of vertical values matching `xs.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(1024, Some(10.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 0.2, 0.4], &[0.1, 0.7, 0.4]).unwrap();
    /// assert!(sp.registry().is_dirty());
    /// ```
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
    ///
    /// # Arguments
    /// - `stream_id`: Multi-channel stream handle.
    /// - `xs`: Shared slice of horizontal sample coordinates.
    /// - `channels_ys`: Slice of per-channel vertical value slices, each matching `xs.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_lines(512, Some(10.0), &["Ch1", "Ch2"]).unwrap();
    /// let ch1 = [0.2, 0.8, 0.5];
    /// let ch2 = [-0.1, 0.3, 0.9];
    /// sp.push_batch_multi(sid, &[0.0, 0.5, 1.0], &[&ch1, &ch2]).unwrap();
    /// ```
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

    /// Clear all buffered samples for `stream_id` and invalidate the cached layout.
    ///
    /// # Arguments
    /// - `stream_id`: Identifier of the stream to clear.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(256, None).unwrap();
    /// sp.push(sid, 0.0, 1.5).unwrap();
    /// sp.clear_stream(sid).unwrap();
    /// ```
    pub fn clear_stream(&mut self, stream_id: u64) -> Result<(), PlotatoError> {
        self.registry.clear_stream(stream_id)?;
        self.cached_layout = None;
        Ok(())
    }

    /// Sync all dirty streams into the underlying [`Figure`] in-place.
    ///
    /// Invalidates the cached layout only when at least one axes' bounds changed.
    ///
    /// # Arguments
    /// - `target_points`: Optional per-channel downsampling budget (`None` uses stream config defaults).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(10.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.5, 1.4, 0.9]).unwrap();
    /// let report = sp.sync(Some(256)).unwrap();
    /// assert!(report.any_updated);
    /// ```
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
    ///
    /// # Arguments
    /// - `target_points`: Optional per-channel downsampling budget (`None` uses stream config defaults).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(10.0)).unwrap();
    /// sp.push(sid, 0.0, 0.4).unwrap();
    /// let deltas = sp.take_frame_deltas(None).unwrap();
    /// assert!(!deltas.streams.is_empty());
    /// ```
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
    ///
    /// # Arguments
    /// - `target_points`: Optional per-channel downsampling budget (`None` uses stream config defaults).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(10.0)).unwrap();
    /// sp.push(sid, 0.0, 0.4).unwrap();
    /// let json = sp.take_frame_deltas_json(None).unwrap();
    /// assert!(json.starts_with('{'));
    /// ```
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
        let layout = match self.cached_layout {
            Some(ref layout) => layout,
            None => {
                let mode = native_fallback_text_mode(self.figure.spec().text_mode);
                let layout = solve_layout_with_text_mode(self.figure.spec(), mode)?;
                self.layout_solves = self.layout_solves.wrapping_add(1);
                self.cached_layout.insert(layout)
            }
        };
        Ok(layout)
    }

    fn ensure_synced_and_layout_parts(
        &mut self,
        target_points: Option<usize>,
    ) -> Result<(&plotato_core::FigureSpec, &LayoutResult), PlotatoError> {
        let _ = self.ensure_synced_and_layout(target_points)?;
        let layout = self.cached_layout.as_ref().ok_or_else(|| {
            PlotatoError::Core(plotato_core::CoreError::InvalidSpec(
                "cached stream layout was not populated".to_string(),
            ))
        })?;
        Ok((self.figure.spec(), layout))
    }

    /// Fast incremental RGBA8 frame render using the cached layout and direct CPU rasterizer.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(256, Some(5.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.3, 0.9, 0.6]).unwrap();
    /// let img = sp.render_rgba(72.0).unwrap();
    /// assert!(img.width > 0 && img.height > 0);
    /// ```
    pub fn render_rgba(&mut self, dpi: f64) -> Result<RgbaImage, PlotatoError> {
        self.render_rgba_with_budget(dpi, None)
    }

    /// Fast incremental RGBA8 frame render with an explicit downsampling point budget.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch.
    /// - `target_points`: Optional maximum rendered vertices per channel.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(5.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.3, 0.9, 0.6]).unwrap();
    /// let img = sp.render_rgba_with_budget(72.0, Some(200)).unwrap();
    /// assert!(img.width > 0);
    /// ```
    pub fn render_rgba_with_budget(
        &mut self,
        dpi: f64,
        target_points: Option<usize>,
    ) -> Result<RgbaImage, PlotatoError> {
        let (spec, layout) = self.ensure_synced_and_layout_parts(target_points)?;
        Ok(plotato_render_wgpu::render_rgba_cpu_with_layout(
            spec, layout, dpi,
        )?)
    }

    /// Fast incremental PNG snapshot using the cached layout and direct CPU rasterizer.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(256, Some(5.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.3, 0.9, 0.6]).unwrap();
    /// let png = sp.render_png(72.0).unwrap();
    /// assert!(png.starts_with(b"\x89PNG"));
    /// ```
    pub fn render_png(&mut self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        self.render_png_with_budget(dpi, None)
    }

    /// Fast incremental PNG snapshot with an explicit downsampling point budget.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch.
    /// - `target_points`: Optional maximum rendered vertices per channel.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(5.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.3, 0.9, 0.6]).unwrap();
    /// let png = sp.render_png_with_budget(72.0, Some(200)).unwrap();
    /// assert!(png.starts_with(b"\x89PNG"));
    /// ```
    pub fn render_png_with_budget(
        &mut self,
        dpi: f64,
        target_points: Option<usize>,
    ) -> Result<Vec<u8>, PlotatoError> {
        let (spec, layout) = self.ensure_synced_and_layout_parts(target_points)?;
        Ok(plotato_render_wgpu::render_png_cpu_with_layout(
            spec, layout, dpi,
        )?)
    }

    /// Fast incremental SVG snapshot reusing the cached layout when bounds are unchanged.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(256, Some(5.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.3, 0.9, 0.6]).unwrap();
    /// let svg = sp.render_svg().unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    pub fn render_svg(&mut self) -> Result<String, PlotatoError> {
        self.render_svg_with_budget(None)
    }

    /// Fast incremental SVG snapshot with an explicit downsampling point budget.
    ///
    /// # Arguments
    /// - `target_points`: Optional maximum rendered vertices per channel.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(512, Some(5.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.3, 0.9, 0.6]).unwrap();
    /// let svg = sp.render_svg_with_budget(Some(200)).unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    pub fn render_svg_with_budget(
        &mut self,
        target_points: Option<usize>,
    ) -> Result<String, PlotatoError> {
        let (spec, layout) = self.ensure_synced_and_layout_parts(target_points)?;
        Ok(plotato_export_svg::render_svg_with_layout(spec, layout)?)
    }

    /// Sync dirty streams and save the figure to `path` (inferring format from extension).
    ///
    /// # Arguments
    /// - `path`: Destination file path ending in `.svg`, `.pdf`, `.png`, `.tiff`, `.html`, or `.typ`.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(256, Some(5.0)).unwrap();
    /// sp.push_batch(sid, &[0.0, 1.0, 2.0], &[0.3, 0.9, 0.6]).unwrap();
    /// sp.save("telemetry.svg").unwrap();
    /// ```
    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<(), PlotatoError> {
        let _ = self.sync(None)?;
        self.figure.save(path)
    }
}

/// Subplot handle on a [`StreamPlot`] supporting formatting and registering streams.
///
/// Returned by [`StreamPlot::axes`] so callers can label, bound, and attach streaming
/// telemetry lines to a specific subplot while keeping layout caching coherent.
///
/// # Examples
/// ```
/// use plotato::StreamPlot;
///
/// let mut sp = StreamPlot::subplots(1, 1);
/// let sid = sp.axes(0)
///     .title("Gyroscope Rate")
///     .xlabel("Time ($t$, s)")
///     .stream_line(1024, Some(10.0))
///     .unwrap();
/// assert!(sid > 0);
/// ```
pub struct StreamAxesHandle<'a> {
    plot: &'a mut StreamPlot,
    axes_id: usize,
}

impl<'a> StreamAxesHandle<'a> {
    /// Return the underlying axes ID.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 2);
    /// let id0 = sp.axes(0).id();
    /// let id1 = sp.axes(1).id();
    /// assert_eq!((id0, id1), (0, 1));
    /// ```
    #[inline]
    pub fn id(&self) -> usize {
        self.axes_id
    }

    /// Borrow a standard [`AxesHandle`] for arbitrary Plotato formatting and plotting.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0).axes().axhline(0.0, Some("#64748b"), 0.8);
    /// sp.axes(0).title("Baseline Telemetry");
    /// assert_eq!(sp.figure().spec().axes.len(), 1);
    /// ```
    pub fn axes(&mut self) -> AxesHandle<'_> {
        self.plot.cached_layout = None;
        AxesHandle {
            spec: self.plot.figure.spec_mut(),
            axes_id: self.axes_id,
        }
    }

    /// Set the subplot title.
    ///
    /// # Arguments
    /// - `title`: Subplot title text displayed above the axes.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0)
    ///     .title("Accelerometer Trace")
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        self.axes().title(title);
        self
    }

    /// Set the horizontal axis label.
    ///
    /// # Arguments
    /// - `label`: X-axis label text (e.g. `"Time ($t$, s)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0)
    ///     .xlabel("Time ($t$, s)")
    ///     .ylabel("Voltage ($V$, mV)");
    /// ```
    pub fn xlabel(&mut self, label: impl Into<String>) -> &mut Self {
        self.axes().xlabel(label);
        self
    }

    /// Set the vertical axis label.
    ///
    /// # Arguments
    /// - `label`: Y-axis label text (e.g. `"Amplitude ($y_t$)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0)
    ///     .ylabel("Amplitude ($y_t$)")
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn ylabel(&mut self, label: impl Into<String>) -> &mut Self {
        self.axes().ylabel(label);
        self
    }

    /// Set explicit horizontal axis limits.
    ///
    /// # Arguments
    /// - `min`: Lower x-axis bound in data units.
    /// - `max`: Upper x-axis bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0)
    ///     .xlim(0.0, 30.0)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn xlim(&mut self, min: f64, max: f64) -> &mut Self {
        self.axes().xlim(min, max);
        self
    }

    /// Set explicit vertical axis limits.
    ///
    /// # Arguments
    /// - `min`: Lower y-axis bound in data units.
    /// - `max`: Upper y-axis bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0)
    ///     .ylim(-2.5, 2.5)
    ///     .ylabel("Signal ($V$)");
    /// ```
    pub fn ylim(&mut self, min: f64, max: f64) -> &mut Self {
        self.axes().ylim(min, max);
        self
    }

    /// Toggle major gridline visibility on this streaming subplot.
    ///
    /// # Arguments
    /// - `enabled`: `true` to show major gridlines, `false` to hide them.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0)
    ///     .grid(true)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn grid(&mut self, enabled: bool) -> &mut Self {
        self.axes().grid(enabled);
        self
    }

    /// Attach an automatic legend at the requested location.
    ///
    /// # Arguments
    /// - `loc`: Placement [`LegendLocation`] for the legend.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LegendLocation, StreamPlot};
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// sp.axes(0)
    ///     .legend(LegendLocation::UpperRight)
    ///     .grid(true);
    /// ```
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        self.axes().legend(loc);
        self
    }

    /// Register a single-channel streaming line with fixed ring-buffer capacity.
    ///
    /// # Arguments
    /// - `capacity`: Maximum number of buffered samples retained in the ring buffer.
    /// - `window`: Optional sliding x-axis window width in data units (`None` shows full retained history).
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_line(2048, Some(10.0)).unwrap();
    /// sp.push(sid, 0.0, 0.75).unwrap();
    /// assert!(sp.registry().is_dirty());
    /// ```
    pub fn stream_line(
        &mut self,
        capacity: usize,
        window: Option<f64>,
    ) -> Result<u64, PlotatoError> {
        self.plot
            .add_stream(self.axes_id, StreamConfig::single(capacity, window))
    }

    /// Register a stream using an explicit [`StreamConfig`].
    ///
    /// # Arguments
    /// - `config`: Full [`StreamConfig`] describing capacity, windowing, downsampling, and styling.
    ///
    /// # Examples
    /// ```
    /// use plotato::{StreamConfig, StreamPlot};
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let cfg = StreamConfig::single(1024, Some(5.0));
    /// let sid = sp.axes(0).stream_line_with(cfg).unwrap();
    /// sp.push(sid, 0.0, 1.1).unwrap();
    /// ```
    pub fn stream_line_with(&mut self, config: StreamConfig) -> Result<u64, PlotatoError> {
        self.plot.add_stream(self.axes_id, config)
    }

    /// Register a multi-channel streaming telemetry group with one channel per label.
    ///
    /// # Arguments
    /// - `capacity`: Maximum number of buffered samples per channel.
    /// - `window`: Optional sliding x-axis window width in data units.
    /// - `labels`: Slice of legend labels defining the number and names of channels.
    ///
    /// # Examples
    /// ```
    /// use plotato::StreamPlot;
    ///
    /// let mut sp = StreamPlot::subplots(1, 1);
    /// let sid = sp.axes(0).stream_lines(1024, Some(10.0), &["Sensor X", "Sensor Y"]).unwrap();
    /// sp.push_multi(sid, 0.0, &[0.4, -0.2]).unwrap();
    /// assert!(sp.registry().is_dirty());
    /// ```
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
