//! Ergonomic declarative interactivity builders for [`Figure`].

use std::ops::RangeInclusive;

use plotato_core::{
    AxisLinkSpec, CameraLinkSpec, ControlBinding, ControlDock, ControlSpec, DropdownOption,
    InteractiveSpec, KeyframeTrackSpec, LoopMode, PlaybackSpec, SelectionBrushSpec,
};

use crate::error::PlotatoError;
use crate::figure::Figure;

/// Ergonomic builder for a declarative [`ControlSpec::Slider`].
///
/// Configures range, step size, readout units/formatting, optional playback
/// transport, and declarative bindings for interactive HTML/WASM figures.
///
/// # Examples
/// ```
/// use plotato::SliderBuilder;
///
/// let slider = SliderBuilder::new("freq_hz", 10.0..=500.0)
///     .label("Carrier Frequency ($f_0$, Hz)")
///     .step(5.0)
///     .value(120.0)
///     .build();
/// assert_eq!(slider.id(), "freq_hz");
/// ```
#[derive(Debug, Clone)]
pub struct SliderBuilder {
    id: String,
    label: String,
    min: f64,
    max: f64,
    step: f64,
    value: f64,
    unit: Option<String>,
    format: Option<String>,
    play: Option<PlaybackSpec>,
    bindings: Vec<ControlBinding>,
    throttle_ms: u32,
    host_callback: bool,
}

impl SliderBuilder {
    /// Create a slider builder with `id` and inclusive `[min, max]` range.
    ///
    /// # Arguments
    /// - `id`: Unique identifier referenced by reactive callbacks and serialization.
    /// - `range`: Inclusive numeric bounds `min..=max` for the slider track.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("temp_k", 250.0..=350.0)
    ///     .label("Temperature ($T$, K)")
    ///     .step(2.5)
    ///     .value(298.0)
    ///     .unit("K")
    ///     .build();
    /// assert_eq!(slider.id(), "temp_k");
    /// ```
    pub fn new(id: impl Into<String>, range: RangeInclusive<f64>) -> Self {
        let id = id.into();
        let min = *range.start();
        let max = *range.end();
        let span = (max - min).abs();
        let default_step = if span > 0.0 && span.is_finite() {
            span / 100.0
        } else {
            1.0
        };
        Self {
            label: id.clone(),
            id,
            min,
            max,
            step: default_step,
            value: min,
            unit: None,
            format: None,
            play: None,
            bindings: Vec::new(),
            throttle_ms: 33,
            host_callback: false,
        }
    }

    /// Set the human-readable slider label.
    ///
    /// # Arguments
    /// - `label`: Display label shown beside the slider track.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("temp", 250.0..=350.0)
    ///     .label("Temperature ($T$, K)")
    ///     .value(298.15)
    ///     .build();
    /// assert_eq!(slider.id(), "temp");
    /// ```
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Set the numeric step increment.
    ///
    /// # Arguments
    /// - `step`: Discrete increment between consecutive slider positions.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("pressure", 1.0..=10.0)
    ///     .step(0.5)
    ///     .value(2.5)
    ///     .build();
    /// assert_eq!(slider.id(), "pressure");
    /// ```
    pub fn step(mut self, step: f64) -> Self {
        self.step = step;
        self
    }

    /// Set the initial numeric value.
    ///
    /// # Arguments
    /// - `value`: Starting slider position within the configured range.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("damping", 0.0..=2.0)
    ///     .label("Damping Ratio ($\\zeta$)")
    ///     .value(0.35)
    ///     .build();
    /// assert_eq!(slider.id(), "damping");
    /// ```
    pub fn value(mut self, value: f64) -> Self {
        self.value = value;
        self
    }

    /// Set an optional display unit suffix (e.g. `"s"`, `"Hz"`).
    ///
    /// # Arguments
    /// - `unit`: Physical unit appended to the formatted readout.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("wavelength", 400.0..=700.0)
    ///     .value(532.0)
    ///     .unit("nm")
    ///     .build();
    /// assert_eq!(slider.id(), "wavelength");
    /// ```
    pub fn unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = Some(unit.into());
        self
    }

    /// Set an optional display format hint (e.g. `"{:.2}"`).
    ///
    /// # Arguments
    /// - `fmt`: Format string controlling numeric precision in the UI readout.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("ph", 0.0..=14.0)
    ///     .value(7.4)
    ///     .format("{:.2}")
    ///     .build();
    /// assert_eq!(slider.id(), "ph");
    /// ```
    pub fn format(mut self, fmt: impl Into<String>) -> Self {
        self.format = Some(fmt.into());
        self
    }

    /// Attach a looping playback transport at `fps` frames per second.
    ///
    /// # Arguments
    /// - `fps`: Target animation playback speed in frames per second.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("time_s", 0.0..=60.0)
    ///     .step(0.5)
    ///     .play(24.0)
    ///     .build();
    /// assert_eq!(slider.id(), "time_s");
    /// ```
    pub fn play(mut self, fps: f64) -> Self {
        self.play = Some(PlaybackSpec {
            fps,
            loop_mode: LoopMode::Loop,
            autoplay: false,
        });
        self
    }

    /// Attach a custom [`PlaybackSpec`] transport configuration.
    ///
    /// # Arguments
    /// - `spec`: Full playback configuration (FPS, loop mode, and autoplay flag).
    ///
    /// # Examples
    /// ```
    /// use plotato::{LoopMode, PlaybackSpec, SliderBuilder};
    ///
    /// let spec = PlaybackSpec { fps: 30.0, loop_mode: LoopMode::PingPong, autoplay: false };
    /// let slider = SliderBuilder::new("phase", 0.0..=6.28)
    ///     .playback(spec)
    ///     .build();
    /// assert_eq!(slider.id(), "phase");
    /// ```
    pub fn playback(mut self, spec: PlaybackSpec) -> Self {
        self.play = Some(spec);
        self
    }

    /// Append a single declarative [`ControlBinding`].
    ///
    /// # Arguments
    /// - `binding`: Declarative target updated when the slider moves.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ControlBinding, SliderBuilder};
    ///
    /// let slider = SliderBuilder::new("t_idx", 0.0..=10.0)
    ///     .binding(ControlBinding::KeyframeTrack { track_id: "evolution".into(), interpolate: true })
    ///     .value(0.0)
    ///     .build();
    /// assert_eq!(slider.id(), "t_idx");
    /// ```
    pub fn binding(mut self, binding: ControlBinding) -> Self {
        self.bindings.push(binding);
        self
    }

    /// Append multiple declarative [`ControlBinding`] entries.
    ///
    /// # Arguments
    /// - `bindings`: Iterator of declarative bindings driven by this slider.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ControlBinding, SliderBuilder};
    ///
    /// let binds = vec![ControlBinding::KeyframeTrack { track_id: "evolution".into(), interpolate: true }];
    /// let slider = SliderBuilder::new("t_idx", 0.0..=10.0)
    ///     .bindings(binds)
    ///     .build();
    /// assert_eq!(slider.id(), "t_idx");
    /// ```
    pub fn bindings(mut self, bindings: impl IntoIterator<Item = ControlBinding>) -> Self {
        self.bindings.extend(bindings);
        self
    }

    /// Set the host-callback throttle interval in milliseconds (`0` = release only).
    ///
    /// # Arguments
    /// - `throttle_ms`: Minimum interval in milliseconds between host callback events.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("gain", 0.1..=5.0)
    ///     .throttle_ms(50)
    ///     .host_callback(true)
    ///     .build();
    /// assert_eq!(slider.id(), "gain");
    /// ```
    pub fn throttle_ms(mut self, throttle_ms: u32) -> Self {
        self.throttle_ms = throttle_ms;
        self
    }

    /// Enable or disable host-callback event emission for this slider.
    ///
    /// # Arguments
    /// - `enabled`: `true` to forward slider updates to the host runtime.
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let slider = SliderBuilder::new("cutoff", 10.0..=1000.0)
    ///     .host_callback(true)
    ///     .value(250.0)
    ///     .build();
    /// assert_eq!(slider.id(), "cutoff");
    /// ```
    pub fn host_callback(mut self, enabled: bool) -> Self {
        self.host_callback = enabled;
        self
    }

    /// Finalize into a [`ControlSpec::Slider`].
    ///
    /// # Examples
    /// ```
    /// use plotato::SliderBuilder;
    ///
    /// let spec = SliderBuilder::new("voltage", -5.0..=5.0)
    ///     .label("Bias ($V_b$, V)")
    ///     .value(0.0)
    ///     .build();
    /// assert_eq!(spec.id(), "voltage");
    /// ```
    pub fn build(self) -> ControlSpec {
        ControlSpec::Slider {
            id: self.id,
            label: self.label,
            min: self.min,
            max: self.max,
            step: self.step,
            value: self.value,
            unit: self.unit,
            format: self.format,
            play: self.play,
            bindings: self.bindings,
            throttle_ms: self.throttle_ms,
            host_callback: self.host_callback,
        }
    }
}

impl From<SliderBuilder> for ControlSpec {
    fn from(builder: SliderBuilder) -> Self {
        builder.build()
    }
}

impl Figure {
    /// Borrow the figure's optional [`InteractiveSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// assert!(fig.interactive().is_none());
    /// fig.link_axes(&[0, 1], true, false).unwrap();
    /// assert!(fig.interactive().is_some());
    /// ```
    pub fn interactive(&self) -> Option<&InteractiveSpec> {
        self.spec().interactive.as_ref()
    }

    /// Return a cloned [`Figure`] with its [`InteractiveSpec`] stripped (clean publication spec).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.link_axes(&[0, 1], true, false).unwrap();
    /// assert!(fig.without_interactive().interactive().is_none());
    /// ```
    pub fn without_interactive(&self) -> Self {
        Self::from_spec(self.spec().without_interactive())
    }

    /// Set the preferred dock placement for reactive controls.
    ///
    /// # Arguments
    /// - `dock`: Preferred [`ControlDock`] edge (`Auto`, `Bottom`, `Top`, `Right`, or `Left`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{ControlDock, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.set_control_dock(ControlDock::Right);
    /// assert_eq!(fig.interactive().unwrap().layout.dock, ControlDock::Right);
    /// ```
    pub fn set_control_dock(&mut self, dock: ControlDock) -> &mut Self {
        self.spec_mut().interactive_mut().layout.dock = dock;
        self
    }

    /// Add a declarative slider control and validate the figure specification atomically.
    ///
    /// # Arguments
    /// - `slider`: Configured [`SliderBuilder`] defining bounds, label, and declarative bindings.
    ///
    /// # Examples
    /// ```
    /// use plotato::{SliderBuilder, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.add_slider(SliderBuilder::new("gain", 0.5..=4.0).label("Gain ($G$)").value(1.5))
    ///     .unwrap();
    /// ```
    pub fn add_slider(&mut self, slider: SliderBuilder) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        candidate.interactive_mut().controls.push(slider.build());
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Add a declarative boolean toggle control and validate atomically.
    ///
    /// # Arguments
    /// - `id`: Unique control identifier.
    /// - `label`: Human-readable checkbox/switch label.
    /// - `value`: Initial boolean state.
    /// - `bindings`: Declarative [`ControlBinding`] entries driven by this toggle.
    ///
    /// # Examples
    /// ```
    /// use plotato::{AxisChannel, ControlBinding, ScaleKind, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.add_toggle(
    ///     "log_y",
    ///     "Log Y",
    ///     false,
    ///     vec![ControlBinding::AxisScale {
    ///         axes_id: 0,
    ///         axis: AxisChannel::Y,
    ///         when_true: ScaleKind::Log { base: 10.0 },
    ///         when_false: ScaleKind::Linear,
    ///     }],
    /// )
    /// .unwrap();
    /// ```
    pub fn add_toggle(
        &mut self,
        id: impl Into<String>,
        label: impl Into<String>,
        value: bool,
        bindings: Vec<ControlBinding>,
    ) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Toggle {
                id: id.into(),
                label: label.into(),
                value,
                bindings,
                host_callback: false,
            });
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Add a declarative dropdown selector control and validate atomically.
    ///
    /// # Arguments
    /// - `id`: Unique control identifier.
    /// - `label`: Human-readable selector label.
    /// - `options`: Non-empty list of selectable [`DropdownOption`] entries.
    /// - `selected`: Initially selected option value (must match one entry in `options`).
    /// - `bindings`: Declarative [`ControlBinding`] entries driven by selection changes.
    ///
    /// # Examples
    /// ```
    /// use plotato::{DropdownOption, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.add_dropdown(
    ///     "band",
    ///     "Spectral Band",
    ///     vec![
    ///         DropdownOption { value: "vis".into(), label: "Visible".into() },
    ///         DropdownOption { value: "nir".into(), label: "Near-IR".into() },
    ///     ],
    ///     "vis",
    ///     Vec::new(),
    /// )
    /// .unwrap();
    /// ```
    pub fn add_dropdown(
        &mut self,
        id: impl Into<String>,
        label: impl Into<String>,
        options: Vec<DropdownOption>,
        selected: impl Into<String>,
        bindings: Vec<ControlBinding>,
    ) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Dropdown {
                id: id.into(),
                label: label.into(),
                options,
                selected: selected.into(),
                bindings,
                host_callback: false,
            });
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Register a precomputed [`KeyframeTrackSpec`] and validate atomically.
    ///
    /// # Arguments
    /// - `track`: Ordered keyframe animation track referenced by slider or dropdown bindings.
    ///
    /// # Examples
    /// ```
    /// use plotato::{KeyframeEasing, KeyframeStop, KeyframeTrackSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.add_keyframes(KeyframeTrackSpec {
    ///     id: "evolution".into(),
    ///     frames: vec![
    ///         KeyframeStop { at: 0.0, key: None, label: Some("t = 0 s".into()), series_deltas: vec![], axes_deltas: vec![], patch: vec![] },
    ///         KeyframeStop { at: 10.0, key: None, label: Some("t = 10 s".into()), series_deltas: vec![], axes_deltas: vec![], patch: vec![] },
    ///     ],
    ///     easing: KeyframeEasing::Linear,
    ///     lock_bounds: true,
    /// })
    /// .unwrap();
    /// ```
    pub fn add_keyframes(&mut self, track: KeyframeTrackSpec) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        candidate.interactive_mut().keyframes.push(track);
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Link interactive 2D pan/zoom across `axes_ids` on X and/or Y channels.
    ///
    /// # Arguments
    /// - `axes_ids`: Slice of axes IDs whose pan/zoom viewports should stay synchronized.
    /// - `link_x`: Whether horizontal (x-axis) zoom and pan stay synchronized.
    /// - `link_y`: Whether vertical (y-axis) zoom and pan stay synchronized.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.link_axes(&[0, 1], true, false).unwrap();
    /// assert_eq!(fig.interactive().unwrap().axis_links.len(), 1);
    /// ```
    pub fn link_axes(
        &mut self,
        axes_ids: &[usize],
        link_x: bool,
        link_y: bool,
    ) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        let next_idx = candidate
            .interactive
            .as_ref()
            .map_or(0, |i| i.axis_links.len());
        candidate.interactive_mut().axis_links.push(AxisLinkSpec {
            id: format!("axis_link_{next_idx}"),
            axes_ids: axes_ids.to_vec(),
            link_x,
            link_y,
        });
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Link interactive 3D / Globe3D camera orbits across `axes_ids`.
    ///
    /// # Arguments
    /// - `axes_ids`: Slice of 3D or Globe3D axes IDs sharing orbit orientation.
    /// - `sync_distance`: Whether camera zoom distance is synchronized in addition to angles.
    /// - `sync_fov`: Whether camera field-of-view is synchronized across linked axes.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Camera3D, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.axes(0).projection_3d(Camera3D::default());
    /// fig.axes(1).projection_3d(Camera3D::default());
    /// fig.link_cameras(&[0, 1], true, false).unwrap();
    /// ```
    pub fn link_cameras(
        &mut self,
        axes_ids: &[usize],
        sync_distance: bool,
        sync_fov: bool,
    ) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        let next_idx = candidate
            .interactive
            .as_ref()
            .map_or(0, |i| i.camera_links.len());
        candidate
            .interactive_mut()
            .camera_links
            .push(CameraLinkSpec {
                id: format!("camera_link_{next_idx}"),
                axes_ids: axes_ids.to_vec(),
                sync_distance,
                sync_fov,
            });
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Attach a declarative box/lasso [`SelectionBrushSpec`] and validate atomically.
    ///
    /// # Arguments
    /// - `brush`: Brush geometry, linked axes list, and highlight styling specification.
    ///
    /// # Examples
    /// ```
    /// use plotato::{SelectionBrushSpec, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.enable_brush(SelectionBrushSpec::default()).unwrap();
    /// assert_eq!(fig.interactive().unwrap().brushes.len(), 1);
    /// ```
    pub fn enable_brush(&mut self, brush: SelectionBrushSpec) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        candidate.interactive_mut().brushes.push(brush);
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LegendLocation, subplots};
    use plotato_core::{
        AxisChannel, BrushMode, KeyframeEasing, KeyframeSeriesDelta, KeyframeStop, ScaleKind,
        TiffCompression, TiffEncodeOptions, encode_rgba_tiff_bytes,
    };

    #[test]
    fn static_publication_exports_are_byte_identical_with_interactive_spec() {
        let mut base = subplots(1, 2);
        base.suptitle("Publication Parity Check");
        base.axes(0)
            .plot([0.0, 1.0, 2.0, 3.0], [0.5, 1.4, 1.1, 2.6], Some("Signal"))
            .scatter([0.5, 1.5, 2.5], [0.9, 1.3, 2.1], Some("Samples"))
            .title("Panel A")
            .xlabel("Time ($t$)")
            .ylabel("Amplitude ($y$)")
            .legend(LegendLocation::UpperLeft);
        base.axes(1)
            .bar([0.0, 1.0, 2.0], [1.2, 2.4, 1.8], Some("Counts"))
            .title("Panel B")
            .xlabel("Bin ($k$)")
            .ylabel("Value ($v$)");

        // Baseline FigureSpec 1.0 JSON must omit `"interactive"` when None.
        let base_json = base.to_json().expect("base json");
        assert!(!base_json.contains("\"interactive\""));

        let mut reactive = base.clone();
        reactive
            .add_keyframes(KeyframeTrackSpec {
                id: "sweep".to_string(),
                frames: vec![
                    KeyframeStop {
                        at: 0.0,
                        key: None,
                        label: None,
                        series_deltas: vec![KeyframeSeriesDelta {
                            axes_id: 0,
                            series_index: 0,
                            x: None,
                            y: Some(vec![0.5, 1.4, 1.1, 2.6]),
                            z: None,
                            sizes: None,
                            c_values: None,
                            heights: None,
                            alpha: None,
                        }],
                        axes_deltas: Vec::new(),
                        patch: Vec::new(),
                    },
                    KeyframeStop {
                        at: 1.0,
                        key: None,
                        label: None,
                        series_deltas: vec![KeyframeSeriesDelta {
                            axes_id: 0,
                            series_index: 0,
                            x: None,
                            y: Some(vec![1.0, 2.0, 1.8, 3.2]),
                            z: None,
                            sizes: None,
                            c_values: None,
                            heights: None,
                            alpha: None,
                        }],
                        axes_deltas: Vec::new(),
                        patch: Vec::new(),
                    },
                ],
                easing: KeyframeEasing::Linear,
                lock_bounds: true,
            })
            .expect("keyframes");
        reactive
            .add_slider(
                SliderBuilder::new("t", 0.0..=1.0)
                    .label("Phase")
                    .step(0.05)
                    .value(0.0)
                    .play(24.0)
                    .binding(ControlBinding::KeyframeTrack {
                        track_id: "sweep".to_string(),
                        interpolate: true,
                    }),
            )
            .expect("slider");
        reactive
            .add_toggle(
                "log_y",
                "Log Y",
                false,
                vec![ControlBinding::AxisScale {
                    axes_id: 0,
                    axis: AxisChannel::Y,
                    when_true: ScaleKind::Log { base: 10.0 },
                    when_false: ScaleKind::Linear,
                }],
            )
            .expect("toggle");
        reactive
            .add_dropdown(
                "show_samples",
                "Samples",
                vec![
                    DropdownOption {
                        value: "true".to_string(),
                        label: "Visible".to_string(),
                    },
                    DropdownOption {
                        value: "false".to_string(),
                        label: "Hidden".to_string(),
                    },
                ],
                "true",
                vec![ControlBinding::SeriesVisibility {
                    axes_id: 0,
                    series_indices: vec![1],
                    invert: false,
                }],
            )
            .expect("dropdown");
        reactive.link_axes(&[0, 1], true, false).expect("link_axes");
        reactive
            .enable_brush(SelectionBrushSpec {
                id: "main".to_string(),
                axes_ids: vec![0, 1],
                modes: vec![BrushMode::Box, BrushMode::Lasso],
                default_mode: BrushMode::Lasso,
                linked: true,
                unselected_alpha: 0.2,
                highlight_color: None,
                host_callback: false,
            })
            .expect("brush");

        // Stripping interactive must produce byte-identical JSON to baseline.
        assert_eq!(
            reactive.without_interactive().to_json().expect("stripped"),
            base_json
        );

        // 1. SVG byte equality
        assert_eq!(
            reactive.to_svg().expect("reactive svg"),
            base.to_svg().expect("base svg"),
            "SVG export must be byte-for-byte identical with InteractiveSpec attached"
        );

        // 2. PDF byte equality
        assert_eq!(
            reactive.to_pdf().expect("reactive pdf"),
            base.to_pdf().expect("base pdf"),
            "PDF export must be byte-for-byte identical with InteractiveSpec attached"
        );

        // 3. Typst byte equality
        assert_eq!(
            reactive.to_typst().expect("reactive typst"),
            base.to_typst().expect("base typst"),
            "Typst export must be byte-for-byte identical with InteractiveSpec attached"
        );

        // 4. CPU PNG byte equality
        assert_eq!(
            reactive.to_png_cpu(96.0).expect("reactive png"),
            base.to_png_cpu(96.0).expect("base png"),
            "CPU PNG export must be byte-for-byte identical with InteractiveSpec attached"
        );

        // 5. Lossless TIFF byte equality
        let tiff_opts = TiffEncodeOptions {
            compression: TiffCompression::Lzw,
            dpi: 96.0,
            include_alpha: false,
        };
        let base_rgba = base.to_rgba_cpu(96.0).expect("base rgba");
        let reactive_rgba = reactive.to_rgba_cpu(96.0).expect("reactive rgba");
        let base_tiff = encode_rgba_tiff_bytes(
            &base_rgba.pixels,
            base_rgba.width as usize,
            base_rgba.height as usize,
            tiff_opts,
        )
        .expect("base tiff");
        let reactive_tiff = encode_rgba_tiff_bytes(
            &reactive_rgba.pixels,
            reactive_rgba.width as usize,
            reactive_rgba.height as usize,
            tiff_opts,
        )
        .expect("reactive tiff");
        assert_eq!(
            reactive_tiff, base_tiff,
            "TIFF export must be byte-for-byte identical with InteractiveSpec attached"
        );
    }
}
