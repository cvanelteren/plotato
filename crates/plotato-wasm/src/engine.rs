//! Stateful client-side interactive figure engine for Plotato.
//!
//! Backs `@plotato/wasm` (`PlotatoFigure`) and native tests using Plotato's pure-Rust
//! layout, SVG, Geo, and Datashader engines with zero `wgpu` requirement.

use crate::WasmError;
use crate::datashade::{DatashadeBufferOutput, datashade_scatter_with_options_json};
use crate::hit_test::{
    MarkHit, data_to_screen as hit_data_to_screen, hit_test as hit_test_marks,
    screen_to_data as hit_screen_to_data,
};
use crate::html::{
    EmbedHtmlOptions, render_embed_html_with_options_and_layout_impl,
    render_interactive_html_with_layout_impl,
};
use crate::patch::{JsonPatchOp, apply_json_patch};
use crate::transition::{Easing, interpolate_specs};
use plotato_core::reactive::{
    ParamValue, ReactiveRuntime, UpdateTier, resolve_axis_link_peers, resolve_camera_link_peers,
};
use plotato_core::{
    AxesProjection, AxesSpec, Camera3D, CoreError, FigureSpec, ScaleKind, SeriesSpec,
    scale_forward, scale_inverse, scale_normalize,
};
use plotato_export_svg::{render_svg_with_layout, taylor_diagram_rect};
use plotato_geo::{GeoProjection, inverse_project_lonlat_shifted, project_lonlat_shifted};
use plotato_layout::{AxesLayout, LayoutResult, Rect, solve_layout};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Default hit-testing snap radius in SVG points.
pub const DEFAULT_HIT_RADIUS_PT: f64 = 26.0;

/// Geographic coordinate readout in degrees (`longitude`, `latitude`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoCoord {
    pub lon: f64,
    pub lat: f64,
}

/// Geographic bounding box in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoBounds {
    pub lon_min: f64,
    pub lon_max: f64,
    pub lat_min: f64,
    pub lat_max: f64,
}

/// Taylor diagram statistical readout at a cursor or snapped point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TaylorReadout {
    /// Radial standard deviation (`sqrt(x^2 + y^2)`).
    pub std: f64,
    /// Pearson correlation coefficient (`x / std` clamped to `[-1, 1]`).
    pub corr: f64,
    /// Polar angle in degrees (`acos(corr)` in `[0, 180]`).
    pub theta_deg: f64,
    /// Centered root-mean-square difference relative to `ref_std`, when configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rmsd: Option<f64>,
}

/// Polar coordinate readout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PolarReadout {
    pub theta_rad: f64,
    pub theta_deg: f64,
    pub r: f64,
}

/// 3D camera state snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraState3D {
    pub elev_deg: f64,
    pub azim_deg: f64,
    pub distance: f64,
    pub fov_deg: f64,
    pub orthographic: bool,
}

impl From<&Camera3D> for CameraState3D {
    fn from(cam: &Camera3D) -> Self {
        Self {
            elev_deg: cam.elev_deg,
            azim_deg: cam.azim_deg,
            distance: cam.distance,
            fov_deg: cam.fov_deg,
            orthographic: cam.orthographic,
        }
    }
}

/// Result of a pointer hit-test against a figure in SVG point coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitTestResult {
    pub axes_id: usize,
    pub projection: String,
    pub svg_x: f64,
    pub svg_y: f64,
    pub data_x: f64,
    pub data_y: f64,
    pub snapped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub series_idx: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point_idx: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_pt: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo: Option<GeoCoord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taylor: Option<TaylorReadout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polar: Option<PolarReadout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_3d: Option<CameraState3D>,
}

/// A single data point matched by a brush selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedPoint {
    pub axes_id: usize,
    pub series_idx: usize,
    pub point_idx: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub x: f64,
    pub y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo: Option<GeoCoord>,
}

/// Axis-aligned data-space bounds of a brush selection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DataBounds {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
}

/// Result of a rectangular brush selection or selection clear.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrushSelection {
    pub axes_id: Option<usize>,
    pub mode: String,
    pub indices: Vec<usize>,
    pub points: Vec<SelectedPoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_bounds: Option<DataBounds>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo_bounds: Option<GeoBounds>,
    pub linked_axes: Vec<usize>,
}

/// Result of an RFC 6902 incremental JSON patch update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchUpdate {
    pub svg: String,
    pub patch_count: usize,
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
}

/// Event payload emitted on 2D/Geo viewport zoom, pan, or reset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportEvent {
    pub axes_id: usize,
    pub xlim: [f64; 2],
    pub ylim: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lonlim: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latlim: Option<[f64; 2]>,
    pub reset: bool,
    pub svg: String,
}

/// Event payload emitted on 3D or Globe3D camera orbit updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Orbit3DEvent {
    pub axes_id: usize,
    pub camera: CameraState3D,
    pub reset: bool,
    pub svg: String,
}

/// Frame payload returned by [`PlotatoEngine::step_transition`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionFrame {
    pub svg: String,
    pub progress: f64,
    pub eased_progress: f64,
    pub done: bool,
    pub state: String,
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
}

/// Result returned by [`PlotatoEngine::set_control_value`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlUpdate {
    pub control_id: String,
    pub value: Value,
    pub state: BTreeMap<String, Value>,
    pub tier: String,
    pub touched_axes: Vec<usize>,
    pub transitioning: bool,
    pub svg: String,
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
}

#[derive(Debug, Clone)]
struct ActiveTransition {
    from_spec: FigureSpec,
    to_spec: FigureSpec,
    duration_ms: f64,
    easing: Easing,
}

#[derive(Debug, Clone)]
struct InitialAxisLimits {
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    camera_3d: Option<Camera3D>,
}

/// Stateful pure-Rust interactive figure engine supporting RFC 6902 incremental patches,
/// client-side Datashader aggregation, hit-testing, bidirectional brushing, viewport updates,
/// and Geo/Taylor/3D interactive queries.
#[derive(Debug, Clone)]
pub struct PlotatoEngine {
    spec: FigureSpec,
    spec_value: Value,
    layout: LayoutResult,
    initial_limits: HashMap<usize, InitialAxisLimits>,
    linked_brush: bool,
    selection: Option<BrushSelection>,
    active_transition: Option<ActiveTransition>,
    reactive: Option<ReactiveRuntime>,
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
        let spec_value = serde_json::to_value(&spec)?;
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
            spec_value,
            layout,
            initial_limits,
            linked_brush,
            selection: None,
            active_transition: None,
            reactive,
        })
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
        Ok(serde_json::to_string(&self.spec_value)?)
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
        let next_value = apply_json_patch(&self.spec_value, &ops)?;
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
        self.spec_value = next_value;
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
            let target_json = effect.spec.to_json()?;
            let easing_name = easing.unwrap_or("cubicInOut");
            self.begin_transition_spec(&target_json, ms, easing_name)?;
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
        let next_value = serde_json::to_value(&effect.spec)?;
        let figure_width_pt = next_layout.figure_width_pt;
        let figure_height_pt = next_layout.figure_height_pt;

        self.spec = effect.spec;
        self.spec_value = next_value;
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

    /// Start a smooth keyframe transition from the current figure state to `target_spec_json`.
    pub fn begin_transition_spec(
        &mut self,
        target_spec_json: &str,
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
        let target_spec = FigureSpec::from_json(target_spec_json)?;
        target_spec.validate()?;
        self.active_transition = Some(ActiveTransition {
            from_spec: self.spec.clone(),
            to_spec: target_spec,
            duration_ms,
            easing: parsed_easing,
        });
        Ok(())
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
        let next_value = apply_json_patch(&self.spec_value, &ops)?;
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
        let frame_value = serde_json::to_value(&frame_spec)?;
        let figure_width_pt = frame_layout.figure_width_pt;
        let figure_height_pt = frame_layout.figure_height_pt;

        if done {
            capture_missing_initial_limits(&frame_spec, &mut self.initial_limits);
            self.active_transition = None;
        }
        self.spec = frame_spec;
        self.spec_value = frame_value;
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

    /// Map SVG screen coordinates `(px, py)` on `axes_id` back into data space `(x, y)`.
    pub fn screen_to_data(&self, axes_id: usize, px: f64, py: f64) -> Option<(f64, f64)> {
        hit_screen_to_data(&self.spec, &self.layout, axes_id, px, py)
    }

    /// Map data coordinates `(x, y)` on `axes_id` into SVG screen coordinates `(px, py)`.
    pub fn data_to_screen(&self, axes_id: usize, x: f64, y: f64) -> Option<(f64, f64)> {
        hit_data_to_screen(&self.spec, &self.layout, axes_id, x, y)
    }

    /// Perform nearest-mark geometric hit-testing at SVG coordinates `(px, py)` within `radius_px`.
    pub fn hit_test_mark(&self, px: f64, py: f64, radius_px: Option<f64>) -> Option<MarkHit> {
        let radius = radius_px
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_HIT_RADIUS_PT);
        hit_test_marks(&self.spec, &self.layout, px, py, radius)
    }

    /// Hit-test a point `(x_pt, y_pt)` in figure SVG coordinates against all axes and series.
    pub fn hit_test(
        &self,
        x_pt: f64,
        y_pt: f64,
        max_dist_pt: Option<f64>,
    ) -> Option<HitTestResult> {
        if !x_pt.is_finite() || !y_pt.is_finite() {
            return None;
        }
        let (ax, al) = self.find_axes_at(x_pt, y_pt)?;
        let radius = max_dist_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_HIT_RADIUS_PT);

        match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                let pb = al.plot_box;
                let nx = if pb.width > 0.0 {
                    (x_pt - pb.x) / pb.width
                } else {
                    0.5
                };
                let ny = if pb.height > 0.0 {
                    1.0 - (y_pt - pb.y) / pb.height
                } else {
                    0.5
                };
                return Some(HitTestResult {
                    axes_id: ax.id,
                    projection: projection_label(&ax.projection).to_string(),
                    svg_x: x_pt,
                    svg_y: y_pt,
                    data_x: nx,
                    data_y: ny,
                    snapped: false,
                    series_idx: None,
                    point_idx: None,
                    label: None,
                    distance_pt: None,
                    geo: None,
                    taylor: None,
                    polar: None,
                    camera_3d: Some(CameraState3D::from(cam)),
                });
            }
            _ => {}
        }

        let (cursor_x, cursor_y) = svg_to_data(ax, al, x_pt, y_pt);
        #[allow(clippy::type_complexity)]
        let mut best: Option<(
            f64,
            usize,
            usize,
            Option<String>,
            f64,
            f64,
            Option<GeoCoord>,
        )> = None;

        for (series_idx, series) in ax.series.iter().enumerate() {
            let pts = extract_series_points(series);
            let label = series.label().map(str::to_string);
            for (pt_idx, raw_x, raw_y) in pts {
                let (data_x, data_y, geo_pt) = match &ax.projection {
                    AxesProjection::Geo {
                        projection,
                        center_lon,
                        ..
                    } => {
                        let Some([px, py]) =
                            project_lonlat_shifted(raw_x, raw_y, *projection, *center_lon)
                        else {
                            continue;
                        };
                        (
                            px,
                            py,
                            Some(GeoCoord {
                                lon: raw_x,
                                lat: raw_y,
                            }),
                        )
                    }
                    _ => (raw_x, raw_y, None),
                };
                let Some((sx, sy)) = data_to_svg(ax, al, data_x, data_y) else {
                    continue;
                };
                let dist = (sx - x_pt).hypot(sy - y_pt);
                if dist <= radius && best.as_ref().is_none_or(|b| dist < b.0) {
                    best = Some((
                        dist,
                        series_idx,
                        pt_idx,
                        label.clone(),
                        data_x,
                        data_y,
                        geo_pt,
                    ));
                }
            }
        }

        let (snapped, series_idx, point_idx, label, distance_pt, out_x, out_y, snapped_geo) =
            if let Some((dist, s_idx, p_idx, lbl, px, py, g)) = best {
                (true, Some(s_idx), Some(p_idx), lbl, Some(dist), px, py, g)
            } else {
                (false, None, None, None, None, cursor_x, cursor_y, None)
            };

        let geo = match &ax.projection {
            AxesProjection::Geo {
                projection,
                center_lon,
                ..
            } => snapped_geo.or_else(|| {
                inverse_project_lonlat_shifted(cursor_x, cursor_y, *projection, *center_lon)
                    .map(|(lon, lat)| GeoCoord { lon, lat })
            }),
            _ => None,
        };

        let taylor = match &ax.projection {
            AxesProjection::Taylor { ref_std, .. } => {
                compute_taylor_readout(out_x, out_y, *ref_std)
            }
            _ => None,
        };

        let polar = match &ax.projection {
            AxesProjection::Polar => Some(PolarReadout {
                theta_rad: out_x,
                theta_deg: out_x.to_degrees(),
                r: out_y,
            }),
            _ => None,
        };

        Some(HitTestResult {
            axes_id: ax.id,
            projection: projection_label(&ax.projection).to_string(),
            svg_x: x_pt,
            svg_y: y_pt,
            data_x: out_x,
            data_y: out_y,
            snapped,
            series_idx,
            point_idx,
            label,
            distance_pt,
            geo,
            taylor,
            polar,
            camera_3d: None,
        })
    }

    /// Perform rectangular brush selection in SVG point coordinates `[x0, x1] x [y0, y1]`.
    pub fn select_box(&mut self, x0_pt: f64, y0_pt: f64, x1_pt: f64, y1_pt: f64) -> BrushSelection {
        if !x0_pt.is_finite() || !y0_pt.is_finite() || !x1_pt.is_finite() || !y1_pt.is_finite() {
            return self.clear_selection();
        }
        let xmin_svg = x0_pt.min(x1_pt);
        let xmax_svg = x0_pt.max(x1_pt);
        let ymin_svg = y0_pt.min(y1_pt);
        let ymax_svg = y0_pt.max(y1_pt);
        let cx = 0.5 * (xmin_svg + xmax_svg);
        let cy = 0.5 * (ymin_svg + ymax_svg);

        let target = self
            .find_axes_at(cx, cy)
            .or_else(|| self.find_axes_at(xmin_svg, ymin_svg))
            .or_else(|| self.find_axes_at(xmax_svg, ymax_svg));

        let Some((ax, al)) = target else {
            return self.clear_selection();
        };

        let ax_id = ax.id;
        let p_bl = svg_to_data(ax, al, xmin_svg, ymax_svg);
        let p_tr = svg_to_data(ax, al, xmax_svg, ymin_svg);
        let data_bounds =
            if p_bl.0.is_finite() && p_bl.1.is_finite() && p_tr.0.is_finite() && p_tr.1.is_finite()
            {
                Some(DataBounds {
                    xmin: p_bl.0.min(p_tr.0),
                    xmax: p_bl.0.max(p_tr.0),
                    ymin: p_bl.1.min(p_tr.1),
                    ymax: p_bl.1.max(p_tr.1),
                })
            } else {
                None
            };

        let mut points = Vec::new();
        let mut idx_set = BTreeSet::new();
        let mut matched_orig_lens = BTreeSet::new();
        let mut lon_min = f64::INFINITY;
        let mut lon_max = f64::NEG_INFINITY;
        let mut lat_min = f64::INFINITY;
        let mut lat_max = f64::NEG_INFINITY;

        for (series_idx, series) in ax.series.iter().enumerate() {
            let orig_len = series_orig_len(series);
            let pts = extract_series_points(series);
            let label = series.label().map(str::to_string);
            let mut series_matched = false;
            for (pt_idx, raw_x, raw_y) in pts {
                let (dx, dy, geo_pt) = match &ax.projection {
                    AxesProjection::Geo {
                        projection,
                        center_lon,
                        ..
                    } => {
                        let Some([px, py]) =
                            project_lonlat_shifted(raw_x, raw_y, *projection, *center_lon)
                        else {
                            continue;
                        };
                        (
                            px,
                            py,
                            Some(GeoCoord {
                                lon: raw_x,
                                lat: raw_y,
                            }),
                        )
                    }
                    _ => (raw_x, raw_y, None),
                };
                let Some((sx, sy)) = data_to_svg(ax, al, dx, dy) else {
                    continue;
                };
                if sx >= xmin_svg && sx <= xmax_svg && sy >= ymin_svg && sy <= ymax_svg {
                    series_matched = true;
                    idx_set.insert(pt_idx);
                    if let Some(g) = geo_pt {
                        lon_min = lon_min.min(g.lon);
                        lon_max = lon_max.max(g.lon);
                        lat_min = lat_min.min(g.lat);
                        lat_max = lat_max.max(g.lat);
                    }
                    points.push(SelectedPoint {
                        axes_id: ax_id,
                        series_idx,
                        point_idx: pt_idx,
                        label: label.clone(),
                        x: dx,
                        y: dy,
                        geo: geo_pt,
                    });
                }
            }
            if series_matched && orig_len > 0 {
                matched_orig_lens.insert(orig_len);
            }
        }

        let geo_bounds = if lon_min.is_finite() && lat_min.is_finite() {
            Some(GeoBounds {
                lon_min,
                lon_max,
                lat_min,
                lat_max,
            })
        } else if let AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } = &ax.projection
        {
            geo_bounds_from_rect(*projection, *center_lon, p_bl, p_tr)
        } else {
            None
        };

        let mut linked_axes = Vec::new();
        if !idx_set.is_empty() {
            linked_axes.push(ax_id);
            if self.linked_brush {
                let mut all_axes = Vec::new();
                collect_all_axes(&self.spec, &mut all_axes);
                for other in all_axes {
                    if other.id == ax_id {
                        continue;
                    }
                    let has_matching = other.series.iter().any(|s| {
                        let n = series_orig_len(s);
                        n > 0 && matched_orig_lens.contains(&n)
                    });
                    if has_matching {
                        linked_axes.push(other.id);
                    }
                }
            }
        }

        let sel = BrushSelection {
            axes_id: Some(ax_id),
            mode: "box".to_string(),
            indices: idx_set.into_iter().collect(),
            points,
            data_bounds,
            geo_bounds,
            linked_axes,
        };
        self.selection = if sel.indices.is_empty() {
            None
        } else {
            Some(sel.clone())
        };
        sel
    }

    /// Perform rectangular brush selection directly in data coordinates on `axes_id`.
    pub fn select_box_data(
        &mut self,
        axes_id: usize,
        xmin: f64,
        xmax: f64,
        ymin: f64,
        ymax: f64,
    ) -> Result<BrushSelection, WasmError> {
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let lo_x = xmin.min(xmax);
        let hi_x = xmin.max(xmax);
        let lo_y = ymin.min(ymax);
        let hi_y = ymin.max(ymax);
        let (sx0, sy0) = data_to_svg(ax, al, lo_x, lo_y)
            .ok_or_else(|| WasmError::InvalidViewport("non-finite brush lower corner".into()))?;
        let (sx1, sy1) = data_to_svg(ax, al, hi_x, hi_y)
            .ok_or_else(|| WasmError::InvalidViewport("non-finite brush upper corner".into()))?;
        Ok(self.select_box(sx0, sy0, sx1, sy1))
    }

    /// Clear the active brush selection.
    pub fn clear_selection(&mut self) -> BrushSelection {
        let prev = self.selection.take().and_then(|s| s.axes_id);
        BrushSelection {
            axes_id: prev,
            mode: "clear".to_string(),
            indices: Vec::new(),
            points: Vec::new(),
            data_bounds: None,
            geo_bounds: None,
            linked_axes: Vec::new(),
        }
    }

    /// Set the data viewport `(x_min, x_max, y_min, y_max)` for `axes_id` and re-render SVG.
    ///
    /// For `Geo` axes, updates `lonlim` / `latlim` (clamped to `[-180, 180]` and `[-90, 90]`).
    pub fn set_viewport(
        &mut self,
        axes_id: usize,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    ) -> Result<ViewportEvent, WasmError> {
        if !x_min.is_finite() || !x_max.is_finite() || !y_min.is_finite() || !y_max.is_finite() {
            return Err(WasmError::InvalidViewport(
                "viewport bounds must be finite".to_string(),
            ));
        }
        if (x_max - x_min).abs() < 1e-15 || (y_max - y_min).abs() < 1e-15 {
            return Err(WasmError::InvalidViewport(
                "viewport span must be non-zero".to_string(),
            ));
        }
        let lo_x = x_min.min(x_max);
        let hi_x = x_min.max(x_max);
        let lo_y = y_min.min(y_max);
        let hi_y = y_min.max(y_max);

        let mut next_spec = self.spec.clone();
        let ax = next_spec
            .axes_mut(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;

        let (lonlim_out, latlim_out) = match &mut ax.projection {
            AxesProjection::Geo { lonlim, latlim, .. } => {
                let lon_lo = lo_x.clamp(-180.0, 180.0);
                let lon_hi = hi_x.clamp(-180.0, 180.0);
                let lat_lo = lo_y.clamp(-90.0, 90.0);
                let lat_hi = hi_y.clamp(-90.0, 90.0);
                if (lon_hi - lon_lo).abs() < 1e-9 || (lat_hi - lat_lo).abs() < 1e-9 {
                    return Err(WasmError::InvalidViewport(
                        "geo viewport lon/lat bounds must have non-zero extent".to_string(),
                    ));
                }
                *lonlim = Some((lon_lo, lon_hi));
                *latlim = Some((lat_lo, lat_hi));
                (Some([lon_lo, lon_hi]), Some([lat_lo, lat_hi]))
            }
            AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => {
                ax.config.xlim = Some((lo_x, hi_x));
                ax.config.ylim = Some((lo_y, hi_y));
                (None, None)
            }
            _ => {
                ax.config.xlim = Some((lo_x, hi_x));
                ax.config.ylim = Some((lo_y, hi_y));
                (None, None)
            }
        };

        if next_spec.interactive.is_some() {
            let peers = resolve_axis_link_peers(&next_spec, axes_id);
            for (peer_id, link_x, link_y) in peers {
                if let Some(peer_ax) = next_spec.axes_mut(peer_id) {
                    if link_x {
                        peer_ax.config.xlim = Some((lo_x, hi_x));
                    }
                    if link_y {
                        peer_ax.config.ylim = Some((lo_y, hi_y));
                    }
                }
            }
        }

        next_spec.validate()?;
        let next_layout = solve_layout(&next_spec)?;
        let svg = render_svg_with_layout(&next_spec, &next_layout)?;
        let next_value = serde_json::to_value(&next_spec)?;

        let al = find_layout_axes(&next_layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let xlim = [al.x_bounds.0, al.x_bounds.1];
        let ylim = [al.y_bounds.0, al.y_bounds.1];

        self.spec = next_spec;
        self.spec_value = next_value;
        self.layout = next_layout;
        self.active_transition = None;

        Ok(ViewportEvent {
            axes_id,
            xlim,
            ylim,
            lonlim: lonlim_out,
            latlim: latlim_out,
            reset: false,
            svg,
        })
    }

    /// Zoom the viewport of `axes_id` by `factor` (`> 1` zooms in, `< 1` zooms out) around
    /// SVG point `(center_x_pt, center_y_pt)`.
    pub fn zoom_viewport(
        &mut self,
        axes_id: usize,
        factor: f64,
        center_x_pt: f64,
        center_y_pt: f64,
    ) -> Result<ViewportEvent, WasmError> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(WasmError::InvalidViewport(format!(
                "zoom factor must be finite and > 0, got {factor}"
            )));
        }
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;

        if let AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            ..
        } = &ax.projection
        {
            let (lon0, lon1) = lonlim.unwrap_or((-180.0, 180.0));
            let (lat0, lat1) = latlim.unwrap_or((-90.0, 90.0));
            let (dx, dy) = svg_to_data(ax, al, center_x_pt, center_y_pt);
            let (clon, clat) = inverse_project_lonlat_shifted(dx, dy, *projection, *center_lon)
                .unwrap_or((0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)));
            let inv = 1.0 / factor;
            let new_lon0 = (clon - (clon - lon0) * inv).clamp(-180.0, 180.0);
            let new_lon1 = (clon + (lon1 - clon) * inv).clamp(-180.0, 180.0);
            let new_lat0 = (clat - (clat - lat0) * inv).clamp(-90.0, 90.0);
            let new_lat1 = (clat + (lat1 - clat) * inv).clamp(-90.0, 90.0);
            return self.set_viewport(axes_id, new_lon0, new_lon1, new_lat0, new_lat1);
        }

        let (cx_data, cy_data) = svg_to_data(ax, al, center_x_pt, center_y_pt);
        let inv = 1.0 / factor;
        let fx0 = scale_forward(al.x_bounds.0, &ax.config.xscale);
        let fx1 = scale_forward(al.x_bounds.1, &ax.config.xscale);
        let fcx = scale_forward(cx_data, &ax.config.xscale);
        let fy0 = scale_forward(al.y_bounds.0, &ax.config.yscale);
        let fy1 = scale_forward(al.y_bounds.1, &ax.config.yscale);
        let fcy = scale_forward(cy_data, &ax.config.yscale);

        let nx0 = scale_inverse(fcx - (fcx - fx0) * inv, &ax.config.xscale);
        let nx1 = scale_inverse(fcx + (fx1 - fcx) * inv, &ax.config.xscale);
        let ny0 = scale_inverse(fcy - (fcy - fy0) * inv, &ax.config.yscale);
        let ny1 = scale_inverse(fcy + (fy1 - fcy) * inv, &ax.config.yscale);

        self.set_viewport(axes_id, nx0, nx1, ny0, ny1)
    }

    /// Pan the viewport of `axes_id` by `(dx_pt, dy_pt)` in SVG points.
    pub fn pan_viewport(
        &mut self,
        axes_id: usize,
        dx_pt: f64,
        dy_pt: f64,
    ) -> Result<ViewportEvent, WasmError> {
        if !dx_pt.is_finite() || !dy_pt.is_finite() {
            return Err(WasmError::InvalidViewport(
                "pan deltas must be finite".to_string(),
            ));
        }
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let pb = al.plot_box;

        if let AxesProjection::Geo { lonlim, latlim, .. } = &ax.projection {
            let (lon0, lon1) = lonlim.unwrap_or((-180.0, 180.0));
            let (lat0, lat1) = latlim.unwrap_or((-90.0, 90.0));
            let dlon = -(dx_pt / pb.width.max(1.0)) * (lon1 - lon0);
            let dlat = (dy_pt / pb.height.max(1.0)) * (lat1 - lat0);
            let span_lon = lon1 - lon0;
            let span_lat = lat1 - lat0;
            let new_lon0 = (lon0 + dlon).clamp(-180.0, 180.0 - span_lon.min(360.0));
            let new_lat0 = (lat0 + dlat).clamp(-90.0, 90.0 - span_lat.min(180.0));
            return self.set_viewport(
                axes_id,
                new_lon0,
                (new_lon0 + span_lon).min(180.0),
                new_lat0,
                (new_lat0 + span_lat).min(90.0),
            );
        }

        let frac_x = -dx_pt / pb.width.max(1.0);
        let frac_y = dy_pt / pb.height.max(1.0);
        let fx0 = scale_forward(al.x_bounds.0, &ax.config.xscale);
        let fx1 = scale_forward(al.x_bounds.1, &ax.config.xscale);
        let fy0 = scale_forward(al.y_bounds.0, &ax.config.yscale);
        let fy1 = scale_forward(al.y_bounds.1, &ax.config.yscale);
        let sign_x = if ax.config.invert_x { -1.0 } else { 1.0 };
        let sign_y = if ax.config.invert_y { -1.0 } else { 1.0 };
        let dfx = sign_x * frac_x * (fx1 - fx0);
        let dfy = sign_y * frac_y * (fy1 - fy0);

        let nx0 = scale_inverse(fx0 + dfx, &ax.config.xscale);
        let nx1 = scale_inverse(fx1 + dfx, &ax.config.xscale);
        let ny0 = scale_inverse(fy0 + dfy, &ax.config.yscale);
        let ny1 = scale_inverse(fy1 + dfy, &ax.config.yscale);

        self.set_viewport(axes_id, nx0, nx1, ny0, ny1)
    }

    /// Reset viewport (and 3D camera) for `axes_id` (or all axes when `None`) to initial limits.
    pub fn reset_viewport(
        &mut self,
        axes_id: Option<usize>,
    ) -> Result<Vec<ViewportEvent>, WasmError> {
        let mut next_spec = self.spec.clone();
        let target_ids: Vec<usize> = match axes_id {
            Some(id) => {
                if next_spec.axes_ref(id).is_none() {
                    return Err(WasmError::InvalidAxes(id));
                }
                vec![id]
            }
            None => {
                let mut ids = Vec::new();
                collect_all_axes_ids(&next_spec, &mut ids);
                ids
            }
        };

        for &id in &target_ids {
            if let (Some(ax), Some(init)) = (next_spec.axes_mut(id), self.initial_limits.get(&id)) {
                ax.config.xlim = init.xlim;
                ax.config.ylim = init.ylim;
                match &mut ax.projection {
                    AxesProjection::Geo { lonlim, latlim, .. } => {
                        *lonlim = init.lonlim;
                        *latlim = init.latlim;
                    }
                    AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                        if let Some(init_cam) = init.camera_3d.as_ref() {
                            *cam = init_cam.clone();
                        }
                    }
                    _ => {}
                }
            }
        }

        next_spec.validate()?;
        let next_layout = solve_layout(&next_spec)?;
        let svg = render_svg_with_layout(&next_spec, &next_layout)?;
        let next_value = serde_json::to_value(&next_spec)?;

        self.spec = next_spec;
        self.spec_value = next_value;
        self.layout = next_layout;
        self.active_transition = None;

        let mut events = Vec::with_capacity(target_ids.len());
        for &id in &target_ids {
            if let (Some(ax), Some(al)) =
                (self.spec.axes_ref(id), find_layout_axes(&self.layout, id))
            {
                let (lonlim, latlim) = match &ax.projection {
                    AxesProjection::Geo { lonlim, latlim, .. } => {
                        (lonlim.map(|(a, b)| [a, b]), latlim.map(|(a, b)| [a, b]))
                    }
                    _ => (None, None),
                };
                events.push(ViewportEvent {
                    axes_id: id,
                    xlim: [al.x_bounds.0, al.x_bounds.1],
                    ylim: [al.y_bounds.0, al.y_bounds.1],
                    lonlim,
                    latlim,
                    reset: true,
                    svg: svg.clone(),
                });
            }
        }
        Ok(events)
    }

    /// Update 3D or Globe3D camera elevation, azimuth, and optional distance on `axes_id`,
    /// re-rendering crisp vector SVG.
    pub fn orbit_3d(
        &mut self,
        axes_id: usize,
        elev_deg: f64,
        azim_deg: f64,
        distance: Option<f64>,
    ) -> Result<Orbit3DEvent, WasmError> {
        if !elev_deg.is_finite() || !azim_deg.is_finite() {
            return Err(WasmError::InvalidCameraAngle { elev_deg, azim_deg });
        }
        if let Some(d) = distance
            && (!d.is_finite() || d <= 0.1)
        {
            return Err(WasmError::InvalidViewport(format!(
                "3D camera distance must be finite and > 0.1, got {d}"
            )));
        }

        let mut next_spec = self.spec.clone();
        let ax = next_spec
            .axes_mut(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let camera_state = match &mut ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                cam.elev_deg = elev_deg.clamp(-90.0, 90.0);
                cam.azim_deg = azim_deg;
                if let Some(d) = distance {
                    cam.distance = d.clamp(0.5, 20.0);
                }
                CameraState3D::from(&*cam)
            }
            _ => return Err(WasmError::NotThreeD(axes_id)),
        };

        if next_spec.interactive.is_some() {
            let peers = resolve_camera_link_peers(&next_spec, axes_id);
            for (peer_id, sync_dist, sync_fov) in peers {
                if let Some(peer_ax) = next_spec.axes_mut(peer_id) {
                    match &mut peer_ax.projection {
                        AxesProjection::ThreeD(cam)
                        | AxesProjection::Globe3D { camera: cam, .. } => {
                            cam.elev_deg = camera_state.elev_deg;
                            cam.azim_deg = camera_state.azim_deg;
                            if sync_dist {
                                cam.distance = camera_state.distance;
                            }
                            if sync_fov {
                                cam.fov_deg = camera_state.fov_deg;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        next_spec.validate()?;
        let next_layout = solve_layout(&next_spec)?;
        let svg = render_svg_with_layout(&next_spec, &next_layout)?;
        let next_value = serde_json::to_value(&next_spec)?;

        self.spec = next_spec;
        self.spec_value = next_value;
        self.layout = next_layout;
        self.active_transition = None;

        Ok(Orbit3DEvent {
            axes_id,
            camera: camera_state,
            reset: false,
            svg,
        })
    }

    /// Inverse-project a figure SVG point `(x_pt, y_pt)` on a `Geo` axes to `(lon, lat)` degrees.
    pub fn unproject_geo(
        &self,
        axes_id: usize,
        x_pt: f64,
        y_pt: f64,
    ) -> Result<Option<GeoCoord>, WasmError> {
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } = &ax.projection
        else {
            return Err(WasmError::InvalidProjection {
                axes_id,
                expected: "Geo",
            });
        };
        let (dx, dy) = svg_to_data(ax, al, x_pt, y_pt);
        Ok(
            inverse_project_lonlat_shifted(dx, dy, *projection, *center_lon)
                .map(|(lon, lat)| GeoCoord { lon, lat }),
        )
    }

    /// Compute Taylor diagram correlation, standard deviation, and optional RMSD readout
    /// at a figure SVG point `(x_pt, y_pt)` on a `Taylor` axes.
    pub fn taylor_readout(
        &self,
        axes_id: usize,
        x_pt: f64,
        y_pt: f64,
    ) -> Result<Option<TaylorReadout>, WasmError> {
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let AxesProjection::Taylor { ref_std, .. } = &ax.projection else {
            return Err(WasmError::InvalidProjection {
                axes_id,
                expected: "Taylor",
            });
        };
        let (dx, dy) = svg_to_data(ax, al, x_pt, y_pt);
        Ok(compute_taylor_readout(dx, dy, *ref_std))
    }

    /// Aggregate a point cloud into an RGBA8 Datashader pixel buffer using the axes' current
    /// viewport bounds unless explicit `x_range` / `y_range` are supplied in `options_json`.
    #[allow(clippy::too_many_arguments)]
    pub fn datashade_on_axes(
        &self,
        axes_id: usize,
        xs: &[f64],
        ys: &[f64],
        width: usize,
        height: usize,
        colormap: &str,
        options_json: Option<&str>,
    ) -> Result<DatashadeBufferOutput, WasmError> {
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let mut opts = match options_json.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => serde_json::from_str::<crate::datashade::ClientDatashadeOptions>(raw)?,
            None => crate::datashade::ClientDatashadeOptions::default(),
        };
        if opts.x_range.is_none() {
            opts.x_range = Some([al.x_bounds.0, al.x_bounds.1]);
        }
        if opts.y_range.is_none() {
            opts.y_range = Some([al.y_bounds.0, al.y_bounds.1]);
        }
        let merged = serde_json::to_string(&opts)?;
        datashade_scatter_with_options_json(xs, ys, width, height, colormap, Some(&merged))
    }

    fn find_axes_at(&self, x_pt: f64, y_pt: f64) -> Option<(&AxesSpec, &AxesLayout)> {
        let mut flat = Vec::new();
        for al in &self.layout.axes {
            collect_layout_axes_order(al, &mut flat);
        }
        for al in flat.into_iter().rev() {
            let Some(ax) = self.spec.axes_ref(al.axes_id) else {
                continue;
            };
            let hit_rect = effective_hit_rect(ax, al);
            if x_pt >= hit_rect.x
                && x_pt <= hit_rect.right()
                && y_pt >= hit_rect.y
                && y_pt <= hit_rect.bottom()
            {
                return Some((ax, al));
            }
        }
        None
    }
}

fn capture_axis_initial_limits(
    ax: &AxesSpec,
    out: &mut HashMap<usize, InitialAxisLimits>,
    overwrite: bool,
) {
    if overwrite || !out.contains_key(&ax.id) {
        let (lonlim, latlim, camera_3d) = match &ax.projection {
            AxesProjection::Geo { lonlim, latlim, .. } => (*lonlim, *latlim, None),
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                (None, None, Some(cam.clone()))
            }
            _ => (None, None, None),
        };
        out.insert(
            ax.id,
            InitialAxisLimits {
                xlim: ax.config.xlim,
                ylim: ax.config.ylim,
                lonlim,
                latlim,
                camera_3d,
            },
        );
    }
    for p in &ax.panels {
        capture_axis_initial_limits(&p.axes, out, overwrite);
    }
    for ins in &ax.insets {
        capture_axis_initial_limits(&ins.axes, out, overwrite);
    }
}

fn capture_initial_limits(spec: &FigureSpec, out: &mut HashMap<usize, InitialAxisLimits>) {
    for ax in &spec.axes {
        capture_axis_initial_limits(ax, out, true);
    }
}

fn capture_missing_initial_limits(spec: &FigureSpec, out: &mut HashMap<usize, InitialAxisLimits>) {
    for ax in &spec.axes {
        capture_axis_initial_limits(ax, out, false);
    }
}

fn collect_all_axes<'a>(spec: &'a FigureSpec, out: &mut Vec<&'a AxesSpec>) {
    fn rec<'a>(ax: &'a AxesSpec, out: &mut Vec<&'a AxesSpec>) {
        out.push(ax);
        for p in &ax.panels {
            rec(&p.axes, out);
        }
        for ins in &ax.insets {
            rec(&ins.axes, out);
        }
    }
    for ax in &spec.axes {
        rec(ax, out);
    }
}

fn collect_all_axes_ids(spec: &FigureSpec, out: &mut Vec<usize>) {
    let mut axes = Vec::new();
    collect_all_axes(spec, &mut axes);
    for ax in axes {
        out.push(ax.id);
    }
}

fn collect_layout_axes_order<'a>(al: &'a AxesLayout, out: &mut Vec<&'a AxesLayout>) {
    out.push(al);
    for p in &al.panels {
        collect_layout_axes_order(&p.axes, out);
    }
    for ins in &al.insets {
        collect_layout_axes_order(&ins.axes, out);
    }
}

fn find_layout_axes(layout: &LayoutResult, axes_id: usize) -> Option<&AxesLayout> {
    fn rec(al: &AxesLayout, axes_id: usize) -> Option<&AxesLayout> {
        if al.axes_id == axes_id {
            return Some(al);
        }
        for p in &al.panels {
            if let Some(found) = rec(&p.axes, axes_id) {
                return Some(found);
            }
        }
        for ins in &al.insets {
            if let Some(found) = rec(&ins.axes, axes_id) {
                return Some(found);
            }
        }
        None
    }
    for al in &layout.axes {
        if let Some(found) = rec(al, axes_id) {
            return Some(found);
        }
    }
    None
}

fn projection_label(proj: &AxesProjection) -> &'static str {
    match proj {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => "cartesian",
        AxesProjection::Polar => "polar",
        AxesProjection::Geo { .. } => "geo",
        AxesProjection::Taylor { .. } => "taylor",
        AxesProjection::ThreeD(_) => "three_d",
        AxesProjection::Globe3D { .. } => "globe3d",
    }
}

fn effective_hit_rect(ax: &AxesSpec, al: &AxesLayout) -> Rect {
    match &ax.projection {
        AxesProjection::Taylor { quadrant, .. } => taylor_diagram_rect(al.plot_box, *quadrant),
        _ => al.plot_box,
    }
}

fn taylor_bounds(ax: &AxesSpec, al: &AxesLayout) -> ((f64, f64), (f64, f64)) {
    let (q, std_max) = match &ax.projection {
        AxesProjection::Taylor {
            quadrant, std_max, ..
        } => ((*quadrant).clamp(1, 4), *std_max),
        _ => (1, None),
    };
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| al.y_bounds.1.abs().max(al.x_bounds.1.abs()).max(1e-9));
    let x_bounds = if q == 1 { (0.0, smax) } else { (-smax, smax) };
    let y_bounds = if q >= 3 { (-smax, smax) } else { (0.0, smax) };
    (x_bounds, y_bounds)
}

fn data_to_svg(ax: &AxesSpec, al: &AxesLayout, dx: f64, dy: f64) -> Option<(f64, f64)> {
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    match &ax.projection {
        AxesProjection::Polar => {
            let pb = al.plot_box;
            let cx = pb.x + 0.5 * pb.width;
            let cy = pb.y + 0.5 * pb.height;
            let min_dim = pb.width.min(pb.height);
            let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
            let max_r = (0.5 * min_dim - label_margin).max(8.0);
            let r0 = al.y_bounds.0;
            let r1 = al.y_bounds.1;
            let span = if (r1 - r0).abs() < 1e-30 {
                1.0
            } else {
                r1 - r0
            };
            let frac = (dy - r0) / span;
            Some((cx + frac * max_r * dx.cos(), cy - frac * max_r * dx.sin()))
        }
        AxesProjection::Taylor { quadrant, .. } => {
            let rect = taylor_diagram_rect(al.plot_box, *quadrant);
            let (xb, yb) = taylor_bounds(ax, al);
            let tx = scale_normalize(dx, xb.0, xb.1, &ScaleKind::Linear);
            let ty = scale_normalize(dy, yb.0, yb.1, &ScaleKind::Linear);
            if !tx.is_finite() || !ty.is_finite() {
                return None;
            }
            Some((rect.x + tx * rect.width, rect.y + (1.0 - ty) * rect.height))
        }
        AxesProjection::Geo { .. } => {
            let pb = al.plot_box;
            let mut tx = scale_normalize(dx, al.x_bounds.0, al.x_bounds.1, &ScaleKind::Linear);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = scale_normalize(dy, al.y_bounds.0, al.y_bounds.1, &ScaleKind::Linear);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            if !tx.is_finite() || !ty.is_finite() {
                return None;
            }
            Some((pb.x + tx * pb.width, pb.y + (1.0 - ty) * pb.height))
        }
        _ => {
            let pb = al.plot_box;
            let mut tx = scale_normalize(dx, al.x_bounds.0, al.x_bounds.1, &ax.config.xscale);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = scale_normalize(dy, al.y_bounds.0, al.y_bounds.1, &ax.config.yscale);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            if !tx.is_finite() || !ty.is_finite() {
                return None;
            }
            Some((pb.x + tx * pb.width, pb.y + (1.0 - ty) * pb.height))
        }
    }
}

fn svg_to_data(ax: &AxesSpec, al: &AxesLayout, sx: f64, sy: f64) -> (f64, f64) {
    match &ax.projection {
        AxesProjection::Polar => {
            let pb = al.plot_box;
            let cx = pb.x + 0.5 * pb.width;
            let cy = pb.y + 0.5 * pb.height;
            let min_dim = pb.width.min(pb.height);
            let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
            let max_r = (0.5 * min_dim - label_margin).max(8.0);
            let dx = sx - cx;
            let dy = cy - sy;
            let mut theta = dy.atan2(dx);
            if theta < 0.0 {
                theta += std::f64::consts::TAU;
            }
            let r = al.y_bounds.0 + (dx.hypot(dy) / max_r) * (al.y_bounds.1 - al.y_bounds.0);
            (theta, r)
        }
        AxesProjection::Taylor { quadrant, .. } => {
            let rect = taylor_diagram_rect(al.plot_box, *quadrant);
            let (xb, yb) = taylor_bounds(ax, al);
            let tx = (sx - rect.x) / rect.width.max(1e-9);
            let ty = 1.0 - (sy - rect.y) / rect.height.max(1e-9);
            (xb.0 + tx * (xb.1 - xb.0), yb.0 + ty * (yb.1 - yb.0))
        }
        AxesProjection::Geo { .. } => {
            let pb = al.plot_box;
            let mut tx = (sx - pb.x) / pb.width.max(1e-9);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = 1.0 - (sy - pb.y) / pb.height.max(1e-9);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            (
                al.x_bounds.0 + tx * (al.x_bounds.1 - al.x_bounds.0),
                al.y_bounds.0 + ty * (al.y_bounds.1 - al.y_bounds.0),
            )
        }
        _ => {
            let pb = al.plot_box;
            let mut tx = (sx - pb.x) / pb.width.max(1e-9);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let fx0 = scale_forward(al.x_bounds.0, &ax.config.xscale);
            let fx1 = scale_forward(al.x_bounds.1, &ax.config.xscale);
            let dx = scale_inverse(fx0 + tx * (fx1 - fx0), &ax.config.xscale);

            let mut ty = 1.0 - (sy - pb.y) / pb.height.max(1e-9);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            let fy0 = scale_forward(al.y_bounds.0, &ax.config.yscale);
            let fy1 = scale_forward(al.y_bounds.1, &ax.config.yscale);
            let dy = scale_inverse(fy0 + ty * (fy1 - fy0), &ax.config.yscale);
            (dx, dy)
        }
    }
}

fn compute_taylor_readout(x: f64, y: f64, ref_std: Option<f64>) -> Option<TaylorReadout> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let std = x.hypot(y);
    let corr = if std > 1e-12 {
        (x / std).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let theta_deg = corr.acos().to_degrees();
    let rmsd = ref_std
        .filter(|r| r.is_finite() && *r > 0.0)
        .map(|r| (std * std + r * r - 2.0 * std * r * corr).max(0.0).sqrt());
    Some(TaylorReadout {
        std,
        corr,
        theta_deg,
        rmsd,
    })
}

fn geo_bounds_from_rect(
    proj: GeoProjection,
    center_lon: f64,
    p_bl: (f64, f64),
    p_tr: (f64, f64),
) -> Option<GeoBounds> {
    let corners = [
        (p_bl.0, p_bl.1),
        (p_tr.0, p_bl.1),
        (p_bl.0, p_tr.1),
        (p_tr.0, p_tr.1),
        (0.5 * (p_bl.0 + p_tr.0), 0.5 * (p_bl.1 + p_tr.1)),
    ];
    let mut lon_min = f64::INFINITY;
    let mut lon_max = f64::NEG_INFINITY;
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;
    for (px, py) in corners {
        if let Some((lon, lat)) = inverse_project_lonlat_shifted(px, py, proj, center_lon) {
            lon_min = lon_min.min(lon);
            lon_max = lon_max.max(lon);
            lat_min = lat_min.min(lat);
            lat_max = lat_max.max(lat);
        }
    }
    if lon_min.is_finite() && lat_min.is_finite() {
        Some(GeoBounds {
            lon_min,
            lon_max,
            lat_min,
            lat_max,
        })
    } else {
        None
    }
}

fn series_orig_len(series: &SeriesSpec) -> usize {
    match series {
        SeriesSpec::Scatter {
            x, y, source_len, ..
        } => source_len.unwrap_or_else(|| x.len().min(y.len())),
        SeriesSpec::Line { x, y, .. }
        | SeriesSpec::Stem { x, y, .. }
        | SeriesSpec::ErrorBar { x, y, .. }
        | SeriesSpec::Quiver { x, y, .. }
        | SeriesSpec::Barbs { x, y, .. }
        | SeriesSpec::TriColor { x, y, .. }
        | SeriesSpec::TriContour { x, y, .. } => x.len().min(y.len()),
        SeriesSpec::FillBetween { x, y1, y2, .. } => x.len().min(y1.len()).min(y2.len()),
        SeriesSpec::Bar {
            positions, heights, ..
        } => positions.len().min(heights.len()),
        _ => 0,
    }
}

fn extract_series_points(series: &SeriesSpec) -> Vec<(usize, f64, f64)> {
    match series {
        SeriesSpec::Scatter {
            x,
            y,
            source_indices,
            ..
        } => {
            let n = x.len().min(y.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if x[i].is_finite() && y[i].is_finite() {
                    let idx = source_indices
                        .as_ref()
                        .and_then(|v| v.get(i).copied())
                        .unwrap_or(i);
                    out.push((idx, x[i], y[i]));
                }
            }
            out
        }
        SeriesSpec::Line { x, y, .. }
        | SeriesSpec::Stem { x, y, .. }
        | SeriesSpec::ErrorBar { x, y, .. }
        | SeriesSpec::Quiver { x, y, .. }
        | SeriesSpec::Barbs { x, y, .. }
        | SeriesSpec::TriColor { x, y, .. }
        | SeriesSpec::TriContour { x, y, .. } => {
            let n = x.len().min(y.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if x[i].is_finite() && y[i].is_finite() {
                    out.push((i, x[i], y[i]));
                }
            }
            out
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let ym = 0.5 * (y1[i] + y2[i]);
                if x[i].is_finite() && ym.is_finite() {
                    out.push((i, x[i], ym));
                }
            }
            out
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            horizontal,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + heights[i];
                let p = positions[i];
                if p.is_finite() && top.is_finite() {
                    if *horizontal {
                        out.push((i, top, p));
                    } else {
                        out.push((i, p, top));
                    }
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

fn update_tier_name(tier: UpdateTier) -> &'static str {
    match tier {
        UpdateTier::UniformViewOnly => "uniform_view_only",
        UpdateTier::VisibilityOnly => "visibility_only",
        UpdateTier::DataOnlyLayoutInvariant => "data_only_layout_invariant",
        UpdateTier::FullLayoutAndRebuild => "full_layout_and_rebuild",
    }
}
