//! Ergonomic declarative interactivity builders for [`Figure`].

use std::ops::RangeInclusive;

use plotato_core::{
    AxisLinkSpec, CameraLinkSpec, ControlBinding, ControlDock, ControlSpec, DropdownOption,
    InteractiveSpec, KeyframeTrackSpec, LoopMode, PlaybackSpec, SelectionBrushSpec,
};

use crate::error::PlotatoError;
use crate::figure::Figure;

/// Ergonomic builder for a declarative [`ControlSpec::Slider`].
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
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Set the numeric step increment.
    pub fn step(mut self, step: f64) -> Self {
        self.step = step;
        self
    }

    /// Set the initial numeric value.
    pub fn value(mut self, value: f64) -> Self {
        self.value = value;
        self
    }

    /// Set an optional display unit suffix (e.g. `"s"`, `"Hz"`).
    pub fn unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = Some(unit.into());
        self
    }

    /// Set an optional display format hint (e.g. `"{:.2}"`).
    pub fn format(mut self, fmt: impl Into<String>) -> Self {
        self.format = Some(fmt.into());
        self
    }

    /// Attach a looping playback transport at `fps` frames per second.
    pub fn play(mut self, fps: f64) -> Self {
        self.play = Some(PlaybackSpec {
            fps,
            loop_mode: LoopMode::Loop,
            autoplay: false,
        });
        self
    }

    /// Attach a custom [`PlaybackSpec`] transport configuration.
    pub fn playback(mut self, spec: PlaybackSpec) -> Self {
        self.play = Some(spec);
        self
    }

    /// Append a single declarative [`ControlBinding`].
    pub fn binding(mut self, binding: ControlBinding) -> Self {
        self.bindings.push(binding);
        self
    }

    /// Append multiple declarative [`ControlBinding`] entries.
    pub fn bindings(mut self, bindings: impl IntoIterator<Item = ControlBinding>) -> Self {
        self.bindings.extend(bindings);
        self
    }

    /// Set the host-callback throttle interval in milliseconds (`0` = release only).
    pub fn throttle_ms(mut self, throttle_ms: u32) -> Self {
        self.throttle_ms = throttle_ms;
        self
    }

    /// Enable or disable host-callback event emission for this slider.
    pub fn host_callback(mut self, enabled: bool) -> Self {
        self.host_callback = enabled;
        self
    }

    /// Finalize into a [`ControlSpec::Slider`].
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
    pub fn interactive(&self) -> Option<&InteractiveSpec> {
        self.spec().interactive.as_ref()
    }

    /// Return a cloned [`Figure`] with its [`InteractiveSpec`] stripped (clean publication spec).
    pub fn without_interactive(&self) -> Self {
        Self::from_spec(self.spec().without_interactive())
    }

    /// Set the preferred dock placement for reactive controls.
    pub fn set_control_dock(&mut self, dock: ControlDock) -> &mut Self {
        self.spec_mut().interactive_mut().layout.dock = dock;
        self
    }

    /// Add a declarative slider control and validate the figure specification atomically.
    pub fn add_slider(&mut self, slider: SliderBuilder) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        candidate.interactive_mut().controls.push(slider.build());
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Add a declarative boolean toggle control and validate atomically.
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
    pub fn add_keyframes(&mut self, track: KeyframeTrackSpec) -> Result<&mut Self, PlotatoError> {
        let mut candidate = self.spec().clone();
        candidate.interactive_mut().keyframes.push(track);
        candidate.validate()?;
        *self.spec_mut() = candidate;
        Ok(self)
    }

    /// Link interactive 2D pan/zoom across `axes_ids` on X and/or Y channels.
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
