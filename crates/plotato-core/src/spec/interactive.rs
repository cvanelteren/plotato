//! Declarative, serializable interactive controls, axis/camera links, selection brushes,
//! and precomputed keyframe tracks for Plotato figures.

use std::collections::{BTreeMap, HashSet};

use plotato_style::Color;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::CoreError;
use crate::camera::Camera3D;
use crate::scale::ScaleKind;
use crate::spec::AxesSpec;

fn default_true() -> bool {
    true
}

fn default_throttle_ms() -> u32 {
    33
}

fn default_playback_fps() -> f64 {
    24.0
}

fn default_brush_modes() -> Vec<BrushMode> {
    vec![BrushMode::Box, BrushMode::Lasso]
}

fn default_unselected_alpha() -> f32 {
    0.20
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Top-level declarative interactivity layer attached optionally to a [`crate::FigureSpec`].
///
/// Static publication exporters (SVG, PDF, Typst, PNG, TIFF) ignore this section so
/// publication output remains byte-for-byte identical whether interactive controls are
/// attached or not.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct InteractiveSpec {
    /// Declarative UI controls (sliders, toggles, dropdowns, custom plugins) rendered in dock order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub controls: Vec<ControlSpec>,
    /// Synchronized 2D zoom/pan axis link groups across subplots.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub axis_links: Vec<AxisLinkSpec>,
    /// Synchronized 3D / Globe3D camera link groups across 3D subplots.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub camera_links: Vec<CameraLinkSpec>,
    /// Declarative box/lasso data-space selection brushes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub brushes: Vec<SelectionBrushSpec>,
    /// Precomputed multi-state keyframe tracks for zero-server scrubbing and animation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyframes: Vec<KeyframeTrackSpec>,
    /// Preferred dock placement and interactive chrome defaults.
    #[serde(default)]
    pub layout: InteractiveLayoutSpec,
}

impl InteractiveSpec {
    /// Returns `true` when no controls, links, brushes, or keyframes are configured.
    pub fn is_empty(&self) -> bool {
        self.controls.is_empty()
            && self.axis_links.is_empty()
            && self.camera_links.is_empty()
            && self.brushes.is_empty()
            && self.keyframes.is_empty()
    }

    /// Look up a control specification by its unique `id`.
    pub fn control(&self, id: &str) -> Option<&ControlSpec> {
        self.controls.iter().find(|c| c.id() == id)
    }

    /// Look up a mutable control specification by its unique `id`.
    pub fn control_mut(&mut self, id: &str) -> Option<&mut ControlSpec> {
        self.controls.iter_mut().find(|c| c.id() == id)
    }

    /// Look up a keyframe track by its unique `id`.
    pub fn keyframe_track(&self, id: &str) -> Option<&KeyframeTrackSpec> {
        self.keyframes.iter().find(|t| t.id == id)
    }

    /// Deserialize an [`InteractiveSpec`] from JSON.
    pub fn from_json(json: &str) -> Result<Self, CoreError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Serialize an optional [`InteractiveSpec`] to JSON (`"null"` when `None`).
    pub fn option_to_json(opt: &Option<Self>) -> Result<String, CoreError> {
        Ok(serde_json::to_string(opt)?)
    }

    /// Parse a JSON array of [`ControlBinding`] objects.
    pub fn bindings_from_json(json: &str) -> Result<Vec<ControlBinding>, CoreError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Parse dropdown options from a JSON array of strings or `{"value", "label"}` objects.
    pub fn dropdown_options_from_json(json: &str) -> Result<Vec<DropdownOption>, CoreError> {
        let val: Value = serde_json::from_str(json)?;
        let arr = val.as_array().ok_or_else(|| {
            CoreError::InvalidSpec("options_json must be a JSON array".to_string())
        })?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push(DropdownOption {
                    value: s.to_string(),
                    label: s.to_string(),
                });
            } else if let Some(obj) = item.as_object() {
                let value = obj.get("value").and_then(|v| v.as_str()).ok_or_else(|| {
                    CoreError::InvalidSpec(
                        "dropdown option object missing string 'value'".to_string(),
                    )
                })?;
                let label = obj.get("label").and_then(|v| v.as_str()).unwrap_or(value);
                out.push(DropdownOption {
                    value: value.to_string(),
                    label: label.to_string(),
                });
            } else {
                return Err(CoreError::InvalidSpec(
                    "dropdown option must be a string or {\"value\", \"label\"} object".to_string(),
                ));
            }
        }
        Ok(out)
    }

    /// Parse a [`KeyframeTrackSpec`] from JSON.
    pub fn keyframe_track_from_json(json: &str) -> Result<KeyframeTrackSpec, CoreError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Validate all control definitions, bindings, links, brushes, and keyframe tracks
    /// against the parent figure's axes set.
    pub fn validate(
        &self,
        valid_axes_ids: &HashSet<usize>,
        axes: &[AxesSpec],
    ) -> Result<(), CoreError> {
        crate::reactive::validate::validate_interactive_spec(self, valid_axes_ids, axes)
    }
}

/// Dock placement and interactive chrome preferences shared across native and web renderers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractiveLayoutSpec {
    /// Preferred edge where the interactive control dock is placed.
    #[serde(default)]
    pub dock: ControlDock,
    /// Whether to display the interactive pan/zoom/reset toolbar.
    #[serde(default = "default_true")]
    pub show_toolbar: bool,
    /// Whether to display live data coordinate readouts on pointer hover.
    #[serde(default = "default_true")]
    pub hover_inspector: bool,
    /// When `true`, automatically link interactive pan/zoom for axes sharing x/y via `GridSpec`.
    #[serde(default = "default_true")]
    pub link_shared_grid_axes: bool,
}

impl Default for InteractiveLayoutSpec {
    fn default() -> Self {
        Self {
            dock: ControlDock::Auto,
            show_toolbar: true,
            hover_inspector: true,
            link_shared_grid_axes: true,
        }
    }
}

/// Preferred dock location for the reactive widget bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlDock {
    /// Bottom bar for `<= 3` controls, right sidebar for `> 3` controls.
    #[default]
    Auto,
    Bottom,
    Top,
    Right,
    Left,
}

/// Declarative reactive UI control specification.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlSpec {
    Slider {
        id: String,
        label: String,
        min: f64,
        max: f64,
        step: f64,
        value: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        /// Optional display format hint (e.g. `"{:.2}"`, `"{:.0} Hz"`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        format: Option<String>,
        /// Optional Play/Pause/Loop transport attached to the slider.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        play: Option<PlaybackSpec>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        bindings: Vec<ControlBinding>,
        /// Throttle interval in ms for host callbacks (default 33 ms; 0 = on release only).
        #[serde(default = "default_throttle_ms")]
        throttle_ms: u32,
        /// Emit control-change events to host Python/Rust/Julia/R runtime.
        #[serde(default, skip_serializing_if = "is_false")]
        host_callback: bool,
    },
    Toggle {
        id: String,
        label: String,
        value: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        bindings: Vec<ControlBinding>,
        #[serde(default, skip_serializing_if = "is_false")]
        host_callback: bool,
    },
    Dropdown {
        id: String,
        label: String,
        options: Vec<DropdownOption>,
        selected: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        bindings: Vec<ControlBinding>,
        #[serde(default, skip_serializing_if = "is_false")]
        host_callback: bool,
    },
    /// Forward-compatible v1.0 plugin extension control (ignored safely by unknown renderers).
    Custom {
        id: String,
        label: String,
        plugin_kind: String,
        #[serde(default)]
        value: Value,
        #[serde(default)]
        config: Value,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        bindings: Vec<ControlBinding>,
        #[serde(default, skip_serializing_if = "is_false")]
        host_callback: bool,
    },
}

impl ControlSpec {
    /// Unique identifier for this control.
    pub fn id(&self) -> &str {
        match self {
            Self::Slider { id, .. }
            | Self::Toggle { id, .. }
            | Self::Dropdown { id, .. }
            | Self::Custom { id, .. } => id,
        }
    }

    /// Display label for this control.
    pub fn label(&self) -> &str {
        match self {
            Self::Slider { label, .. }
            | Self::Toggle { label, .. }
            | Self::Dropdown { label, .. }
            | Self::Custom { label, .. } => label,
        }
    }

    /// Declarative bindings driven by this control.
    pub fn bindings(&self) -> &[ControlBinding] {
        match self {
            Self::Slider { bindings, .. }
            | Self::Toggle { bindings, .. }
            | Self::Dropdown { bindings, .. }
            | Self::Custom { bindings, .. } => bindings,
        }
    }

    /// Mutable reference to declarative bindings driven by this control.
    pub fn bindings_mut(&mut self) -> &mut Vec<ControlBinding> {
        match self {
            Self::Slider { bindings, .. }
            | Self::Toggle { bindings, .. }
            | Self::Dropdown { bindings, .. }
            | Self::Custom { bindings, .. } => bindings,
        }
    }

    /// Whether this control dispatches live host callbacks.
    pub fn host_callback(&self) -> bool {
        match self {
            Self::Slider { host_callback, .. }
            | Self::Toggle { host_callback, .. }
            | Self::Dropdown { host_callback, .. }
            | Self::Custom { host_callback, .. } => *host_callback,
        }
    }
}

/// Option entry inside a [`ControlSpec::Dropdown`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropdownOption {
    /// Machine-readable option value passed to bindings and callbacks.
    pub value: String,
    /// Human-readable text shown in the dropdown menu.
    pub label: String,
}

/// Optional playback transport settings for a [`ControlSpec::Slider`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlaybackSpec {
    /// Target playback rate in frames per second.
    #[serde(default = "default_playback_fps")]
    pub fps: f64,
    /// Boundary behavior when playback reaches the end of the slider range.
    #[serde(default)]
    pub loop_mode: LoopMode,
    /// Whether playback begins automatically when the interactive viewer opens.
    #[serde(default)]
    pub autoplay: bool,
}

impl Default for PlaybackSpec {
    fn default() -> Self {
        Self {
            fps: default_playback_fps(),
            loop_mode: LoopMode::Loop,
            autoplay: false,
        }
    }
}

/// Loop mode for slider playback animation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopMode {
    Once,
    #[default]
    Loop,
    PingPong,
}

/// Synchronized 2D pan/zoom axis link group across subplots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisLinkSpec {
    /// Unique identifier for this axis-link group.
    pub id: String,
    /// Axes IDs participating in synchronized pan and zoom.
    pub axes_ids: Vec<usize>,
    /// Whether to synchronize horizontal (x-axis) pan and zoom across the group.
    #[serde(default = "default_true")]
    pub link_x: bool,
    /// Whether to synchronize vertical (y-axis) pan and zoom across the group.
    #[serde(default = "default_true")]
    pub link_y: bool,
}

/// Synchronized 3D / Globe3D camera orbit link group across subplots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraLinkSpec {
    /// Unique identifier for this camera-link group.
    pub id: String,
    /// 3D or Globe3D axes IDs sharing synchronized camera orientation.
    pub axes_ids: Vec<usize>,
    /// Whether to synchronize camera orbit distance in addition to azimuth and elevation.
    #[serde(default = "default_true")]
    pub sync_distance: bool,
    /// Whether to synchronize camera field-of-view across linked 3D subplots.
    #[serde(default)]
    pub sync_fov: bool,
}

/// Interactive selection brush geometry mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrushMode {
    #[default]
    Box,
    Lasso,
}

/// Declarative box/lasso data-space selection brush specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionBrushSpec {
    /// Unique identifier for this selection brush.
    pub id: String,
    /// Empty means all Cartesian2D / Geo / WCS subplots participate.
    #[serde(default)]
    pub axes_ids: Vec<usize>,
    /// Allowed selection geometry modes exposed in the brush toolbar.
    #[serde(default = "default_brush_modes")]
    pub modes: Vec<BrushMode>,
    /// Initial selection geometry mode activated when brushing starts.
    #[serde(default)]
    pub default_mode: BrushMode,
    /// Whether point selections propagate across all participating linked axes.
    #[serde(default = "default_true")]
    pub linked: bool,
    /// Opacity applied to unselected points (default `0.20`).
    #[serde(default = "default_unselected_alpha")]
    pub unselected_alpha: f32,
    /// Optional highlight tint applied to currently selected points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highlight_color: Option<Color>,
    /// Emit selection-change events with selected point indices back to host code.
    #[serde(default, skip_serializing_if = "is_false")]
    pub host_callback: bool,
}

impl Default for SelectionBrushSpec {
    fn default() -> Self {
        Self {
            id: "brush".to_string(),
            axes_ids: Vec::new(),
            modes: default_brush_modes(),
            default_mode: BrushMode::Box,
            linked: true,
            unselected_alpha: default_unselected_alpha(),
            highlight_color: None,
            host_callback: false,
        }
    }
}

/// Axis coordinate channel targeted by [`ControlBinding::AxisScale`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisChannel {
    X,
    Y,
    Z,
}

/// Pure-declarative, deterministic binding connecting a control to figure state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlBinding {
    /// RFC 6902 JSON Patch template with typed value substitution.
    JsonPatchTemplate {
        ops: Vec<PatchTemplateOp>,
        /// Hint that this patch does not alter subplot grid geometry or tick margins.
        #[serde(default)]
        layout_invariant: bool,
    },
    /// Drive a precomputed [`KeyframeTrackSpec`] by slider value or dropdown selection.
    KeyframeTrack {
        track_id: String,
        /// Smoothly interpolate numeric arrays/limits/cameras between adjacent keyframes.
        #[serde(default = "default_true")]
        interpolate: bool,
    },
    /// O(1) series visibility toggle without altering `SeriesSpec` schema.
    SeriesVisibility {
        axes_id: usize,
        series_indices: Vec<usize>,
        #[serde(default)]
        invert: bool,
    },
    /// Instant axis scale toggle (e.g. Linear <-> Log) driven by a Toggle or Dropdown.
    AxisScale {
        axes_id: usize,
        axis: AxisChannel,
        when_true: ScaleKind,
        when_false: ScaleKind,
    },
    /// Toggle major/minor gridlines on target axes.
    GridVisibility { axes_ids: Vec<usize> },
    /// Switch 3D camera presets from a Dropdown value or Toggle (`"true"`/`"false"`).
    CameraPreset {
        axes_id: usize,
        presets: BTreeMap<String, Camera3D>,
    },
    /// Direct slice index binding for 3D/4D image cubes (RFC 6901 pointer relative to series).
    SliceIndex {
        axes_id: usize,
        series_index: usize,
        /// RFC 6901 pointer relative to the series object (e.g. `"/slice_index"`).
        pointer: String,
    },
}

/// Single RFC 6902 patch operation template evaluated deterministically by `ReactiveRuntime`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchTemplateOp {
    /// RFC 6902 operation name (`"replace"`, `"add"`, or `"remove"`).
    pub op: String,
    /// RFC 6901 JSON Pointer targeting the destination field in `FigureSpec`.
    pub path: String,
    /// Optional typed value expression evaluated from the active control value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<PatchTemplateValue>,
}

/// Typed, script-free value expression used inside [`PatchTemplateOp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum PatchTemplateValue {
    Literal {
        value: Value,
    },
    /// Current control value directly (number for Slider, bool for Toggle, string for Dropdown).
    ControlValue,
    /// Safe affine transform `scale * value + offset` optionally clamped to `[clamp_min, clamp_max]`.
    Affine {
        scale: f64,
        offset: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clamp_min: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clamp_max: Option<f64>,
    },
    /// Lookup table mapping discrete string/integer control value -> JSON `Value`.
    Map {
        cases: BTreeMap<String, Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default: Option<Value>,
    },
    /// Format string substituting `{value}` (e.g. `"t = {value} s"`).
    FormatString {
        template: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        precision: Option<usize>,
    },
}

/// Precomputed multi-state keyframe track for zero-server scrubbing and animation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyframeTrackSpec {
    /// Unique identifier referenced by [`ControlBinding::KeyframeTrack`].
    pub id: String,
    /// Ordered keyframe stops (strictly ascending by `at` for numeric sliders, or indexed by `key`).
    pub frames: Vec<KeyframeStop>,
    /// Interpolation easing curve applied between consecutive stops.
    #[serde(default)]
    pub easing: KeyframeEasing,
    /// When `true`, keyframe updates preserve axes limits and skip layout re-solve where safe.
    #[serde(default)]
    pub lock_bounds: bool,
}

/// Interpolation easing curve between adjacent keyframe stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyframeEasing {
    #[default]
    Linear,
    QuadOut,
    CubicInOut,
    ExpOut,
    Spring,
}

/// Single keyframe stop inside a [`KeyframeTrackSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyframeStop {
    /// Numeric parameter position (for Slider scrubbing).
    pub at: f64,
    /// Optional discrete key (for Dropdown selection).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Optional human-readable label displayed for this keyframe stop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Typed fast-path series coordinate/scalar deltas.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series_deltas: Vec<KeyframeSeriesDelta>,
    /// Optional per-axes limit/title/camera updates at this keyframe.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub axes_deltas: Vec<KeyframeAxesDelta>,
    /// General RFC 6902 JSON Patch ops for arbitrary spec changes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch: Vec<Value>,
}

/// Typed series coordinate/scalar delta for fast numeric interpolation across keyframes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyframeSeriesDelta {
    /// Target axes ID containing the series to update.
    pub axes_id: usize,
    /// Zero-based index into the target axes' `series` vector.
    pub series_index: usize,
    /// Optional updated x-coordinates for interpolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<Vec<f64>>,
    /// Optional updated y-coordinates for interpolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<Vec<f64>>,
    /// Optional updated z-coordinates or 2D grid values for interpolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z: Option<Vec<f64>>,
    /// Optional updated per-point marker areas for scatter series.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sizes: Option<Vec<f64>>,
    /// Optional updated per-point scalar color values for scatter or barb series.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_values: Option<Vec<f64>>,
    /// Optional updated bar heights for bar series.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heights: Option<Vec<f64>>,
    /// Optional updated series opacity in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f32>,
}

/// Per-axes viewport/title/camera delta at a keyframe stop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyframeAxesDelta {
    /// Target axes ID to update at this keyframe stop.
    pub axes_id: usize,
    /// Optional updated horizontal data limits `(xmin, xmax)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xlim: Option<(f64, f64)>,
    /// Optional updated vertical data limits `(ymin, ymax)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ylim: Option<(f64, f64)>,
    /// Optional updated axes title string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Optional updated 3D or Globe3D camera state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<Camera3D>,
}
