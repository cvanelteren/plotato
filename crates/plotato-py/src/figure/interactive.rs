//! PyO3 declarative interactivity bindings on [`FigureHandle`].

use plotato_core::{
    AxisLinkSpec, BrushMode, CameraLinkSpec, ControlBinding, ControlDock, ControlSpec,
    DropdownOption, InteractiveSpec, KeyframeTrackSpec, LoopMode, ParamValue, PlaybackSpec,
    ReactiveRuntime, SelectionBrushSpec, UpdateTier,
};

use super::FigureHandle;
use super::helpers::prelude::*;

fn parse_bindings_json(bindings_json: Option<&str>) -> PyResult<Vec<ControlBinding>> {
    let Some(raw) = bindings_json else {
        return Ok(Vec::new());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_str::<Vec<ControlBinding>>(trimmed)
        .map_err(|e| PyValueError::new_err(format!("invalid bindings_json: {e}")))
}

fn parse_loop_mode(mode: &str) -> PyResult<LoopMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "once" => Ok(LoopMode::Once),
        "loop" => Ok(LoopMode::Loop),
        "ping_pong" | "pingpong" | "ping-pong" => Ok(LoopMode::PingPong),
        other => Err(PyValueError::new_err(format!(
            "unknown loop_mode {other:?}; expected 'once', 'loop', or 'ping_pong'"
        ))),
    }
}

fn parse_brush_mode(mode: &str) -> PyResult<BrushMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "box" => Ok(BrushMode::Box),
        "lasso" => Ok(BrushMode::Lasso),
        other => Err(PyValueError::new_err(format!(
            "unknown brush mode {other:?}; expected 'box' or 'lasso'"
        ))),
    }
}

fn parse_dock(dock: &str) -> PyResult<ControlDock> {
    match dock.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ControlDock::Auto),
        "bottom" => Ok(ControlDock::Bottom),
        "top" => Ok(ControlDock::Top),
        "right" => Ok(ControlDock::Right),
        "left" => Ok(ControlDock::Left),
        other => Err(PyValueError::new_err(format!(
            "unknown dock {other:?}; expected 'auto', 'bottom', 'top', 'right', or 'left'"
        ))),
    }
}

fn parse_dropdown_options(options_json: &str) -> PyResult<Vec<DropdownOption>> {
    let val: serde_json::Value = serde_json::from_str(options_json)
        .map_err(|e| PyValueError::new_err(format!("invalid options_json: {e}")))?;
    let arr = val
        .as_array()
        .ok_or_else(|| PyValueError::new_err("options_json must be a JSON array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(s) = item.as_str() {
            out.push(DropdownOption {
                value: s.to_string(),
                label: s.to_string(),
            });
        } else if let Some(obj) = item.as_object() {
            let value = obj.get("value").and_then(|v| v.as_str()).ok_or_else(|| {
                PyValueError::new_err("dropdown option object missing string 'value'")
            })?;
            let label = obj.get("label").and_then(|v| v.as_str()).unwrap_or(value);
            out.push(DropdownOption {
                value: value.to_string(),
                label: label.to_string(),
            });
        } else {
            return Err(PyValueError::new_err(
                "dropdown option must be a string or {'value', 'label'} object",
            ));
        }
    }
    Ok(out)
}

fn tier_name(tier: UpdateTier) -> &'static str {
    match tier {
        UpdateTier::UniformViewOnly => "uniform_view_only",
        UpdateTier::VisibilityOnly => "visibility_only",
        UpdateTier::DataOnlyLayoutInvariant => "data_only_layout_invariant",
        UpdateTier::FullLayoutAndRebuild => "full_layout_and_rebuild",
    }
}

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        id,
        label,
        min,
        max,
        step,
        value,
        unit = None,
        format = None,
        play_fps = None,
        loop_mode = "loop",
        autoplay = false,
        bindings_json = None,
        throttle_ms = 33,
        host_callback = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_slider(
        &mut self,
        id: String,
        label: String,
        min: f64,
        max: f64,
        step: f64,
        value: f64,
        unit: Option<String>,
        format: Option<String>,
        play_fps: Option<f64>,
        loop_mode: &str,
        autoplay: bool,
        bindings_json: Option<&str>,
        throttle_ms: u32,
        host_callback: bool,
    ) -> PyResult<()> {
        let play = match play_fps {
            Some(fps) => Some(PlaybackSpec {
                fps,
                loop_mode: parse_loop_mode(loop_mode)?,
                autoplay,
            }),
            None => None,
        };
        let bindings = parse_bindings_json(bindings_json)?;
        let mut candidate = self.spec.clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Slider {
                id,
                label,
                min,
                max,
                step,
                value,
                unit,
                format,
                play,
                bindings,
                throttle_ms,
                host_callback,
            });
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    #[pyo3(signature = (id, label, value = false, bindings_json = None, host_callback = false))]
    pub fn add_toggle(
        &mut self,
        id: String,
        label: String,
        value: bool,
        bindings_json: Option<&str>,
        host_callback: bool,
    ) -> PyResult<()> {
        let bindings = parse_bindings_json(bindings_json)?;
        let mut candidate = self.spec.clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Toggle {
                id,
                label,
                value,
                bindings,
                host_callback,
            });
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    #[pyo3(signature = (id, label, options_json, selected = None, bindings_json = None, host_callback = false))]
    pub fn add_dropdown(
        &mut self,
        id: String,
        label: String,
        options_json: &str,
        selected: Option<String>,
        bindings_json: Option<&str>,
        host_callback: bool,
    ) -> PyResult<()> {
        let options = parse_dropdown_options(options_json)?;
        let selected = selected
            .unwrap_or_else(|| options.first().map(|o| o.value.clone()).unwrap_or_default());
        let bindings = parse_bindings_json(bindings_json)?;
        let mut candidate = self.spec.clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Dropdown {
                id,
                label,
                options,
                selected,
                bindings,
                host_callback,
            });
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    #[pyo3(signature = (
        id,
        label,
        plugin_kind,
        value_json = "null",
        config_json = "{}",
        bindings_json = None,
        host_callback = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_custom_control(
        &mut self,
        id: String,
        label: String,
        plugin_kind: String,
        value_json: &str,
        config_json: &str,
        bindings_json: Option<&str>,
        host_callback: bool,
    ) -> PyResult<()> {
        if plugin_kind.trim().is_empty() {
            return Err(PyValueError::new_err("plugin_kind must not be empty"));
        }
        let value: serde_json::Value = serde_json::from_str(value_json)
            .map_err(|e| PyValueError::new_err(format!("invalid value_json: {e}")))?;
        let config: serde_json::Value = serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid config_json: {e}")))?;
        let bindings = parse_bindings_json(bindings_json)?;
        let mut candidate = self.spec.clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Custom {
                id,
                label,
                plugin_kind,
                value,
                config,
                bindings,
                host_callback,
            });
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    pub fn add_keyframes(&mut self, track_json: &str) -> PyResult<()> {
        let track: KeyframeTrackSpec = serde_json::from_str(track_json)
            .map_err(|e| PyValueError::new_err(format!("invalid track_json: {e}")))?;
        let mut candidate = self.spec.clone();
        candidate.interactive_mut().keyframes.push(track);
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    #[pyo3(signature = (axes_ids, link_x = true, link_y = true, id = None))]
    pub fn link_axes(
        &mut self,
        axes_ids: Vec<usize>,
        link_x: bool,
        link_y: bool,
        id: Option<String>,
    ) -> PyResult<()> {
        let mut candidate = self.spec.clone();
        let link_id = id.unwrap_or_else(|| {
            format!(
                "axis_link_{}",
                candidate
                    .interactive
                    .as_ref()
                    .map_or(0, |i| i.axis_links.len())
            )
        });
        candidate.interactive_mut().axis_links.push(AxisLinkSpec {
            id: link_id,
            axes_ids,
            link_x,
            link_y,
        });
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    #[pyo3(signature = (axes_ids, sync_distance = true, sync_fov = false, id = None))]
    pub fn link_cameras(
        &mut self,
        axes_ids: Vec<usize>,
        sync_distance: bool,
        sync_fov: bool,
        id: Option<String>,
    ) -> PyResult<()> {
        let mut candidate = self.spec.clone();
        let link_id = id.unwrap_or_else(|| {
            format!(
                "camera_link_{}",
                candidate
                    .interactive
                    .as_ref()
                    .map_or(0, |i| i.camera_links.len())
            )
        });
        candidate
            .interactive_mut()
            .camera_links
            .push(CameraLinkSpec {
                id: link_id,
                axes_ids,
                sync_distance,
                sync_fov,
            });
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    #[pyo3(signature = (
        axes_ids = None,
        modes = None,
        default_mode = "box",
        linked = true,
        unselected_alpha = 0.20,
        highlight_color = None,
        host_callback = false,
        id = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn enable_brush(
        &mut self,
        axes_ids: Option<Vec<usize>>,
        modes: Option<Vec<String>>,
        default_mode: &str,
        linked: bool,
        unselected_alpha: f32,
        highlight_color: Option<String>,
        host_callback: bool,
        id: Option<String>,
    ) -> PyResult<()> {
        let parsed_default = parse_brush_mode(default_mode)?;
        let parsed_modes = match modes {
            Some(list) => list
                .iter()
                .map(|m| parse_brush_mode(m))
                .collect::<PyResult<Vec<_>>>()?,
            None => vec![BrushMode::Box, BrushMode::Lasso],
        };
        let parsed_color = match highlight_color {
            Some(c) => Some(parse_color_spec(&c, None)?),
            None => None,
        };
        let mut candidate = self.spec.clone();
        let brush_id = id.unwrap_or_else(|| {
            format!(
                "brush_{}",
                candidate
                    .interactive
                    .as_ref()
                    .map_or(0, |i| i.brushes.len())
            )
        });
        candidate
            .interactive_mut()
            .brushes
            .push(SelectionBrushSpec {
                id: brush_id,
                axes_ids: axes_ids.unwrap_or_default(),
                modes: parsed_modes,
                default_mode: parsed_default,
                linked,
                unselected_alpha,
                highlight_color: parsed_color,
                host_callback,
            });
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    pub fn set_control_dock(&mut self, dock: &str) -> PyResult<()> {
        let parsed = parse_dock(dock)?;
        self.spec.interactive_mut().layout.dock = parsed;
        Ok(())
    }

    #[pyo3(signature = (interactive_json = None))]
    pub fn set_interactive_json(&mut self, interactive_json: Option<&str>) -> PyResult<()> {
        let mut candidate = self.spec.clone();
        match interactive_json.map(str::trim) {
            None | Some("") | Some("null") => {
                candidate.interactive = None;
            }
            Some(raw) => {
                let parsed: InteractiveSpec = serde_json::from_str(raw)
                    .map_err(|e| PyValueError::new_err(format!("invalid interactive_json: {e}")))?;
                candidate.interactive = Some(parsed);
            }
        }
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.spec = candidate;
        Ok(())
    }

    pub fn get_interactive_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.spec.interactive)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub fn evaluate_reactive_param(
        &self,
        control_id: &str,
        value_json: &str,
    ) -> PyResult<(String, String, Vec<usize>)> {
        let val: ParamValue = serde_json::from_str(value_json)
            .map_err(|e| PyValueError::new_err(format!("invalid value_json: {e}")))?;
        let mut rt = ReactiveRuntime::new(self.spec.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let eff = rt
            .set_param(control_id, val)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let spec_json = eff
            .spec
            .to_json()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((tier_name(eff.tier).to_string(), spec_json, eff.touched_axes))
    }
}
