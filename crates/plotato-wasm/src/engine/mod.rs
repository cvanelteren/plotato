//! Stateful client-side interactive figure engine for Plotato.
//!
//! Backs `@plotato/wasm` (`PlotatoFigure`) and native tests using Plotato's pure-Rust
//! layout, SVG, Geo, and Datashader engines with zero `wgpu` requirement.

mod geometry;
mod hit_brush;
mod types;
mod viewport;

pub use types::{
    BrushSelection, CameraState3D, ControlUpdate, DEFAULT_HIT_RADIUS_PT, DataBounds, GeoBounds,
    GeoCoord, HitTestResult, Orbit3DEvent, PatchUpdate, PolarReadout, SelectedPoint, TaylorReadout,
    TransitionFrame, ViewportEvent,
};

use crate::WasmError;
use crate::html::{
    EmbedHtmlOptions, render_embed_html_with_options_and_layout_impl,
    render_interactive_html_with_layout_impl,
};
use crate::patch::{JsonPatchOp, apply_json_patch};
use crate::transition::{Easing, interpolate_specs};
use geometry::{capture_initial_limits, capture_missing_initial_limits, update_tier_name};
use plotato_core::reactive::{ParamValue, ReactiveRuntime};
use plotato_core::{Camera3D, CoreError, FigureSpec};
use plotato_export_svg::render_svg_with_layout;
use plotato_layout::{LayoutResult, solve_layout};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone)]
pub(super) struct ActiveTransition {
    pub(super) from_spec: FigureSpec,
    pub(super) to_spec: FigureSpec,
    pub(super) duration_ms: f64,
    pub(super) easing: Easing,
}

#[derive(Debug, Clone)]
pub(super) struct InitialAxisLimits {
    pub(super) xlim: Option<(f64, f64)>,
    pub(super) ylim: Option<(f64, f64)>,
    pub(super) lonlim: Option<(f64, f64)>,
    pub(super) latlim: Option<(f64, f64)>,
    pub(super) camera_3d: Option<Camera3D>,
}

/// Stateful pure-Rust interactive figure engine supporting RFC 6902 incremental patches,
/// client-side Datashader aggregation, hit-testing, bidirectional brushing, viewport updates,
/// and Geo/Taylor/3D interactive queries.
#[derive(Debug, Clone)]
pub struct PlotatoEngine {
    pub(super) spec: FigureSpec,
    /// Lazily materialized `serde_json::Value` mirror of `spec` (only built for RFC 6902 patches).
    pub(super) spec_value: Option<Value>,
    pub(super) layout: LayoutResult,
    pub(super) initial_limits: HashMap<usize, InitialAxisLimits>,
    pub(super) linked_brush: bool,
    pub(super) selection: Option<BrushSelection>,
    pub(super) active_transition: Option<ActiveTransition>,
    pub(super) reactive: Option<ReactiveRuntime>,
}

impl PlotatoEngine {
    /// Construct a new interactive figure engine from a JSON-serialized [`FigureSpec`].
    pub fn from_json(spec_json: &str) -> Result<Self, WasmError> {
        let spec = FigureSpec::from_json(spec_json)?;
        spec.validate()?;
        Self::from_spec(spec)
    }

    /// Construct a new interactive figure engine directly from a [`FigureSpec`].
    pub fn from_spec(spec: FigureSpec) -> Result<Self, WasmError> {
        spec.validate()?;
        let layout = solve_layout(&spec)?;
        let mut initial_limits = HashMap::new();
        capture_initial_limits(&spec, &mut initial_limits);
        let linked_brush = spec
            .interactive
            .as_ref()
            .is_some_and(|i| i.brushes.iter().any(|b| b.linked));
        let reactive = if spec.interactive.is_some() {
            Some(ReactiveRuntime::new(spec.clone())?)
        } else {
            None
        };
        Ok(Self {
            spec,
            spec_value: None,
            layout,
            initial_limits,
            linked_brush,
            selection: None,
            active_transition: None,
            reactive,
        })
    }

    fn ensure_spec_value(&mut self) -> Result<&Value, WasmError> {
        if self.spec_value.is_none() {
            self.spec_value = Some(serde_json::to_value(&self.spec)?);
        }
        self.spec_value
            .as_ref()
            .ok_or_else(|| WasmError::InvalidViewport("missing spec json value".to_string()))
    }

    /// Borrow the active [`FigureSpec`].
    pub fn spec(&self) -> &FigureSpec {
        &self.spec
    }

    /// Borrow the cached [`LayoutResult`].
    pub fn layout(&self) -> &LayoutResult {
        &self.layout
    }

    /// Enable or disable linked cross-panel brushing for rectangular selections.
    pub fn set_linked_brush(&mut self, enabled: bool) {
        self.linked_brush = enabled;
    }

    /// Return whether linked cross-panel brushing is enabled.
    pub fn linked_brush(&self) -> bool {
        self.linked_brush
    }

    /// Return the active brush selection, if any.
    pub fn selection(&self) -> Option<&BrushSelection> {
        self.selection.as_ref()
    }

    /// Serialize the current [`FigureSpec`] as JSON.
    pub fn to_json(&self) -> Result<String, WasmError> {
        Ok(serde_json::to_string(&self.spec)?)
    }

    /// Serialize the current solved [`LayoutResult`] as JSON.
    pub fn layout_json(&self) -> Result<String, WasmError> {
        Ok(serde_json::to_string(&self.layout)?)
    }

    /// Render the current figure state to crisp publication SVG.
    pub fn render_svg(&self) -> Result<String, WasmError> {
        Ok(render_svg_with_layout(&self.spec, &self.layout)?)
    }

    /// Render the current figure state to an embeddable interactive HTML fragment.
    pub fn render_embed_html(&self) -> Result<String, WasmError> {
        self.render_embed_html_with_options(&EmbedHtmlOptions {
            linked_brush: self.linked_brush,
            ..EmbedHtmlOptions::default()
        })
    }

    /// Render the current figure state to an embeddable HTML fragment with explicit options.
    pub fn render_embed_html_with_options(
        &self,
        options: &EmbedHtmlOptions,
    ) -> Result<String, WasmError> {
        render_embed_html_with_options_and_layout_impl(&self.spec, &self.layout, options)
    }

    /// Render the current figure state to a standalone interactive HTML5 document.
    pub fn render_interactive_html(&self) -> Result<String, WasmError> {
        render_interactive_html_with_layout_impl(&self.spec, &self.layout)
    }

    /// Atomically apply an RFC 6902 JSON Patch document to the figure state and re-render SVG.
    ///
    /// If parsing, patching, validation, layout, or rendering fails, the previous figure state
    /// remains completely intact.
    pub fn apply_patch(&mut self, patch_json: &str) -> Result<PatchUpdate, WasmError> {
        let ops: Vec<JsonPatchOp> = serde_json::from_str(patch_json)?;
        let patch_count = ops.len();
        let next_value = apply_json_patch(self.ensure_spec_value()?, &ops)?;
        let next_spec: FigureSpec = serde_json::from_value(next_value.clone())?;
        next_spec.validate()?;
        let next_layout = solve_layout(&next_spec)?;
        let svg = render_svg_with_layout(&next_spec, &next_layout)?;
        let figure_width_pt = next_layout.figure_width_pt;
        let figure_height_pt = next_layout.figure_height_pt;

        // Capture initial limits for any newly added axes without overwriting existing baselines.
        capture_missing_initial_limits(&next_spec, &mut self.initial_limits);
        let next_reactive = if next_spec.interactive.is_some() {
            Some(ReactiveRuntime::new(next_spec.clone())?)
        } else {
            None
        };
        self.spec = next_spec;
        self.spec_value = Some(next_value);
        self.layout = next_layout;
        self.active_transition = None;
        self.reactive = next_reactive;

        Ok(PatchUpdate {
            svg,
            patch_count,
            figure_width_pt,
            figure_height_pt,
        })
    }

    /// Update a declarative interactive control via [`ReactiveRuntime`].
    ///
    /// When `transition_ms` is `Some(ms)` with `ms > 0.0`, chains smoothly into
    /// [`PlotatoEngine::begin_transition_spec`] so callers can step interpolated frames
    /// using [`PlotatoEngine::step_transition`]. Otherwise commits and re-renders SVG immediately.
    pub fn set_control_value(
        &mut self,
        control_id: &str,
        value_json: &str,
        transition_ms: Option<f64>,
        easing: Option<&str>,
    ) -> Result<ControlUpdate, WasmError> {
        let param_val: ParamValue = serde_json::from_str(value_json)?;
        let (effect, applied_val, state) = {
            let runtime = self.reactive.as_mut().ok_or_else(|| {
                WasmError::Core(CoreError::InvalidSpec(
                    "figure has no interactive specification".to_string(),
                ))
            })?;
            let effect = runtime.set_param(control_id, param_val)?;
            let applied_val = runtime
                .get_param(control_id)
                .map(ParamValue::to_json_value)
                .unwrap_or(Value::Null);
            let state = runtime
                .values()
                .iter()
                .map(|(k, v)| (k.clone(), v.to_json_value()))
                .collect::<BTreeMap<_, _>>();
            (effect, applied_val, state)
        };

        let tier = update_tier_name(effect.tier).to_string();
        if let Some(ms) = transition_ms
            && ms.is_finite()
            && ms > 0.0
        {
            let easing_name = easing.unwrap_or("cubicInOut");
            self.begin_transition_to_spec(effect.spec, ms, easing_name)?;
            let svg = self.render_svg()?;
            return Ok(ControlUpdate {
                control_id: control_id.to_string(),
                value: applied_val,
                state,
                tier,
                touched_axes: effect.touched_axes,
                transitioning: true,
                svg,
                figure_width_pt: self.layout.figure_width_pt,
                figure_height_pt: self.layout.figure_height_pt,
            });
        }

        effect.spec.validate()?;
        let next_layout = solve_layout(&effect.spec)?;
        let svg = render_svg_with_layout(&effect.spec, &next_layout)?;
        let figure_width_pt = next_layout.figure_width_pt;
        let figure_height_pt = next_layout.figure_height_pt;

        self.spec = effect.spec;
        self.spec_value = None;
        self.layout = next_layout;
        self.active_transition = None;

        Ok(ControlUpdate {
            control_id: control_id.to_string(),
            value: applied_val,
            state,
            tier,
            touched_axes: effect.touched_axes,
            transitioning: false,
            svg,
            figure_width_pt,
            figure_height_pt,
        })
    }

    /// Return the current declarative interactive control values keyed by control ID.
    pub fn get_control_state(&self) -> BTreeMap<String, Value> {
        let Some(runtime) = self.reactive.as_ref() else {
            return BTreeMap::new();
        };
        runtime
            .values()
            .iter()
            .map(|(k, v)| (k.clone(), v.to_json_value()))
            .collect()
    }

    fn begin_transition_to_spec(
        &mut self,
        target_spec: FigureSpec,
        duration_ms: f64,
        easing: &str,
    ) -> Result<(), WasmError> {
        if !duration_ms.is_finite() || duration_ms < 0.0 {
            return Err(WasmError::InvalidTransition(format!(
                "duration_ms must be finite and >= 0, got {duration_ms}"
            )));
        }
        let parsed_easing = Easing::from_name(easing)
            .ok_or_else(|| WasmError::InvalidTransition(format!("unknown easing {easing:?}")))?;
        target_spec.validate()?;
        self.active_transition = Some(ActiveTransition {
            from_spec: self.spec.clone(),
            to_spec: target_spec,
            duration_ms,
            easing: parsed_easing,
        });
        Ok(())
    }

    /// Start a smooth keyframe transition from the current figure state to `target_spec_json`.
    pub fn begin_transition_spec(
        &mut self,
        target_spec_json: &str,
        duration_ms: f64,
        easing: &str,
    ) -> Result<(), WasmError> {
        let target_spec = FigureSpec::from_json(target_spec_json)?;
        self.begin_transition_to_spec(target_spec, duration_ms, easing)
    }

    /// Start a smooth keyframe transition to the target spec obtained by applying an RFC 6902
    /// JSON Patch document to a clone of the current figure spec.
    pub fn begin_transition_patch(
        &mut self,
        patch_json: &str,
        duration_ms: f64,
        easing: &str,
    ) -> Result<(), WasmError> {
        if !duration_ms.is_finite() || duration_ms < 0.0 {
            return Err(WasmError::InvalidTransition(format!(
                "duration_ms must be finite and >= 0, got {duration_ms}"
            )));
        }
        let parsed_easing = Easing::from_name(easing)
            .ok_or_else(|| WasmError::InvalidTransition(format!("unknown easing {easing:?}")))?;
        let ops: Vec<JsonPatchOp> = serde_json::from_str(patch_json)?;
        let next_value = apply_json_patch(self.ensure_spec_value()?, &ops)?;
        let target_spec: FigureSpec = serde_json::from_value(next_value)?;
        target_spec.validate()?;
        self.active_transition = Some(ActiveTransition {
            from_spec: self.spec.clone(),
            to_spec: target_spec,
            duration_ms,
            easing: parsed_easing,
        });
        Ok(())
    }

    /// Advance the active keyframe transition to `elapsed_ms`, rendering the interpolated frame.
    ///
    /// When `progress >= 1.0`, the active figure spec is committed cleanly to the target spec,
    /// any exiting series are dropped, and `done` is `true`.
    pub fn step_transition(&mut self, elapsed_ms: f64) -> Result<TransitionFrame, WasmError> {
        let Some(tr) = self.active_transition.clone() else {
            let svg = self.render_svg()?;
            return Ok(TransitionFrame {
                svg,
                progress: 1.0,
                eased_progress: 1.0,
                done: true,
                state: "idle".to_string(),
                figure_width_pt: self.layout.figure_width_pt,
                figure_height_pt: self.layout.figure_height_pt,
            });
        };

        let progress = if tr.duration_ms <= 0.0 {
            1.0
        } else if !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            0.0
        } else {
            (elapsed_ms / tr.duration_ms).clamp(0.0, 1.0)
        };
        let done = progress >= 1.0;
        let eased_progress = tr.easing.eval(progress);

        let frame_spec = if done {
            tr.to_spec.clone()
        } else {
            interpolate_specs(&tr.from_spec, &tr.to_spec, progress, tr.easing)
        };
        let frame_layout = solve_layout(&frame_spec)?;
        let svg = render_svg_with_layout(&frame_spec, &frame_layout)?;
        let figure_width_pt = frame_layout.figure_width_pt;
        let figure_height_pt = frame_layout.figure_height_pt;

        if done {
            capture_missing_initial_limits(&frame_spec, &mut self.initial_limits);
            self.active_transition = None;
        }
        self.spec = frame_spec;
        self.spec_value = None;
        self.layout = frame_layout;

        Ok(TransitionFrame {
            svg,
            progress,
            eased_progress,
            done,
            state: if done { "completed" } else { "running" }.to_string(),
            figure_width_pt,
            figure_height_pt,
        })
    }

    /// Cancel any active transition, keeping the figure at its currently rendered state.
    pub fn cancel_transition(&mut self) {
        self.active_transition = None;
    }

    /// Return `true` while a keyframe transition is currently active.
    pub fn is_transitioning(&self) -> bool {
        self.active_transition.is_some()
    }
}
