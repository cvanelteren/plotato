use plotato_core::{LegendLocation, StreamChannelConfig, StreamConfig};

use crate::axes::AxesHandle;
use crate::error::PlotatoError;

use super::StreamPlot;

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
    pub(super) plot: &'a mut StreamPlot,
    pub(super) axes_id: usize,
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
