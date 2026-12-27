//! Pure-Rust reactive evaluation engine shared across native desktop viewers and WebAssembly.

mod eval;
mod links;
#[cfg(test)]
mod tests;
pub(crate) mod validate;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::CoreError;
use crate::spec::{AxesSpec, ControlSpec, FigureSpec};

pub use eval::{eval_easing, series_alpha, set_series_alpha};
pub use links::{resolve_axis_link_peers, resolve_camera_link_peers};

/// Typed control parameter value evaluated by [`ReactiveRuntime`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Bool(bool),
    Number(f64),
    Text(String),
    Custom(Value),
}

impl ParamValue {
    /// Extract as `f64` when numeric, or convert booleans (`1.0`/`0.0`).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::Text(s) => s.trim().parse::<f64>().ok(),
            Self::Custom(v) => v.as_f64(),
        }
    }

    /// Extract as `bool` when boolean, or interpret nonzero numbers / `"true"`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Number(v) => Some(*v != 0.0),
            Self::Text(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => Some(true),
                "false" | "0" | "no" | "off" => Some(false),
                _ => None,
            },
            Self::Custom(v) => v.as_bool(),
        }
    }

    /// Extract as string key (formatting numbers and booleans deterministically).
    pub fn to_key_string(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Bool(b) => b.to_string(),
            Self::Number(v) => {
                if v.fract() == 0.0 && v.abs() < (i64::MAX as f64) {
                    format!("{}", *v as i64)
                } else {
                    format!("{v}")
                }
            }
            Self::Custom(v) => v
                .as_str()
                .map(ToString::to_string)
                .unwrap_or_else(|| v.to_string()),
        }
    }

    /// Convert to a `serde_json::Value`.
    pub fn to_json_value(&self) -> Value {
        match self {
            Self::Bool(b) => Value::Bool(*b),
            Self::Number(v) => serde_json::Number::from_f64(*v)
                .map(Value::Number)
                .unwrap_or(Value::Null),
            Self::Text(s) => Value::String(s.clone()),
            Self::Custom(v) => v.clone(),
        }
    }
}

/// Cost classification of a reactive state transition for fast-path rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum UpdateTier {
    /// Only 2D `xlim`/`ylim` or 3D `Camera3D` changed: uniform-only GPU render, zero `solve_layout`.
    UniformViewOnly = 0,
    /// Only series visibility (alpha mask) changed: skip `solve_layout`, O(1) toggle.
    VisibilityOnly = 1,
    /// Series data / title / colors updated with fixed bounds: skip `solve_layout` when cached.
    DataOnlyLayoutInvariant = 2,
    /// Structural change (scale switch, grid change, unbound data): full `solve_layout` + rebuild.
    FullLayoutAndRebuild = 3,
}

impl UpdateTier {
    /// Combine two tiers, returning the higher-cost requirement.
    #[inline]
    pub fn combine(self, other: Self) -> Self {
        if self >= other { self } else { other }
    }
}

/// Backend-agnostic effect emitted by [`ReactiveRuntime`] (`DisplayList`-ready seam).
#[derive(Debug, Clone)]
pub struct ReactiveEffect {
    pub spec: FigureSpec,
    pub tier: UpdateTier,
    pub touched_axes: Vec<usize>,
}

/// Plugin extension hook allowing custom controls to evaluate bindings without modifying core enums.
pub trait BindingEvaluator: Send + Sync {
    fn evaluate(
        &self,
        plugin_kind: &str,
        value: &ParamValue,
        spec: &mut FigureSpec,
    ) -> Result<Option<UpdateTier>, CoreError>;
}

/// Single-source-of-truth declarative reactive evaluator shared by native window and WASM.
#[derive(Debug, Clone)]
pub struct ReactiveRuntime {
    base_spec: FigureSpec,
    values: BTreeMap<String, ParamValue>,
    saved_alphas: HashMap<(usize, usize), f32>,
}

impl ReactiveRuntime {
    /// Construct a validated [`ReactiveRuntime`] from a [`FigureSpec`], snapshotting
    /// initial control values and per-series base opacities.
    pub fn new(spec: FigureSpec) -> Result<Self, CoreError> {
        spec.validate()?;
        let mut values = BTreeMap::new();
        if let Some(ref inter) = spec.interactive {
            for ctrl in &inter.controls {
                values.insert(ctrl.id().to_string(), initial_control_value(ctrl));
            }
        }
        let mut saved_alphas = HashMap::new();
        fn snapshot_alphas(ax: &AxesSpec, out: &mut HashMap<(usize, usize), f32>) {
            for (idx, series) in ax.series.iter().enumerate() {
                out.insert((ax.id, idx), series_alpha(series));
            }
            if let Some(ref tx) = ax.twin_x {
                snapshot_alphas(tx, out);
            }
            if let Some(ref ty) = ax.twin_y {
                snapshot_alphas(ty, out);
            }
            for twin in &ax.extra_twins {
                snapshot_alphas(twin, out);
            }
            for panel in &ax.panels {
                snapshot_alphas(&panel.axes, out);
            }
            for inset in &ax.insets {
                snapshot_alphas(&inset.axes, out);
            }
        }
        for ax in &spec.axes {
            snapshot_alphas(ax, &mut saved_alphas);
        }

        Ok(Self {
            base_spec: spec,
            values,
            saved_alphas,
        })
    }

    /// Borrow the immutable base [`FigureSpec`].
    pub fn base_spec(&self) -> &FigureSpec {
        &self.base_spec
    }

    /// Borrow the current control parameter values keyed by control ID.
    pub fn values(&self) -> &BTreeMap<String, ParamValue> {
        &self.values
    }

    /// Return the current parameter value for `control_id`, if registered.
    pub fn get_param(&self, control_id: &str) -> Option<&ParamValue> {
        self.values.get(control_id)
    }

    /// Update a control value and evaluate all declarative bindings deterministically.
    pub fn set_param(
        &mut self,
        control_id: &str,
        value: ParamValue,
    ) -> Result<ReactiveEffect, CoreError> {
        self.set_param_with_plugins(control_id, value, &[])
    }

    /// Update a control value and evaluate both built-in bindings and optional plugin evaluators.
    pub fn set_param_with_plugins(
        &mut self,
        control_id: &str,
        value: ParamValue,
        evaluators: &[&dyn BindingEvaluator],
    ) -> Result<ReactiveEffect, CoreError> {
        let coerced = self.coerce_param(control_id, value)?;
        let prev = self.values.insert(control_id.to_string(), coerced);
        match self.evaluate_all(Some(control_id), evaluators) {
            Ok(effect) => Ok(effect),
            Err(err) => {
                // Roll back control value on evaluation failure.
                if let Some(old) = prev {
                    self.values.insert(control_id.to_string(), old);
                } else {
                    self.values.remove(control_id);
                }
                Err(err)
            }
        }
    }

    /// Evaluate the current parameter map without mutating any parameter.
    pub fn evaluate_current(&self) -> Result<ReactiveEffect, CoreError> {
        self.evaluate_all(None, &[])
    }

    /// Reset all control parameters back to their initial defaults and re-evaluate.
    pub fn reset(&mut self) -> Result<ReactiveEffect, CoreError> {
        self.values.clear();
        if let Some(ref inter) = self.base_spec.interactive {
            for ctrl in &inter.controls {
                self.values
                    .insert(ctrl.id().to_string(), initial_control_value(ctrl));
            }
        }
        self.evaluate_all(None, &[])
    }

    /// Return linked `(peer_axes_id, link_x, link_y)` peers for `axes_id`.
    pub fn resolve_axis_link_peers(&self, axes_id: usize) -> Vec<(usize, bool, bool)> {
        resolve_axis_link_peers(&self.base_spec, axes_id)
    }

    /// Return linked `(peer_axes_id, sync_distance, sync_fov)` peers for 3D `axes_id`.
    pub fn resolve_camera_link_peers(&self, axes_id: usize) -> Vec<(usize, bool, bool)> {
        resolve_camera_link_peers(&self.base_spec, axes_id)
    }

    fn coerce_param(&self, control_id: &str, value: ParamValue) -> Result<ParamValue, CoreError> {
        let inter = self.base_spec.interactive.as_ref().ok_or_else(|| {
            CoreError::InvalidSpec("figure has no interactive specification".to_string())
        })?;
        let ctrl = inter.control(control_id).ok_or_else(|| {
            CoreError::InvalidSpec(format!("unknown interactive control {control_id:?}"))
        })?;

        match ctrl {
            ControlSpec::Slider { min, max, .. } => {
                let raw = value.as_f64().ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "slider {control_id:?} expects a numeric value, got {value:?}"
                    ))
                })?;
                if !raw.is_finite() {
                    return Err(CoreError::InvalidSpec(format!(
                        "slider {control_id:?} requires a finite number, got {raw}"
                    )));
                }
                Ok(ParamValue::Number(raw.clamp(*min, *max)))
            }
            ControlSpec::Toggle { .. } => {
                let b = value.as_bool().ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "toggle {control_id:?} expects a boolean value, got {value:?}"
                    ))
                })?;
                Ok(ParamValue::Bool(b))
            }
            ControlSpec::Dropdown { options, .. } => {
                let key = value.to_key_string();
                if !options.iter().any(|o| o.value == key) {
                    return Err(CoreError::InvalidSpec(format!(
                        "dropdown {control_id:?} value {key:?} is not a valid option"
                    )));
                }
                Ok(ParamValue::Text(key))
            }
            ControlSpec::Custom { .. } => Ok(value),
        }
    }

    fn evaluate_all(
        &self,
        changed_control_id: Option<&str>,
        evaluators: &[&dyn BindingEvaluator],
    ) -> Result<ReactiveEffect, CoreError> {
        let mut spec = self.base_spec.clone();
        let Some(inter) = self.base_spec.interactive.as_ref() else {
            return Ok(ReactiveEffect {
                spec,
                tier: UpdateTier::UniformViewOnly,
                touched_axes: Vec::new(),
            });
        };

        let mut tier = UpdateTier::UniformViewOnly;
        let mut changed_tier: Option<UpdateTier> = None;
        let mut touched = BTreeSet::new();

        for ctrl in &inter.controls {
            let cid = ctrl.id();
            let val = self
                .values
                .get(cid)
                .cloned()
                .unwrap_or_else(|| initial_control_value(ctrl));

            let is_changed = changed_control_id == Some(cid);
            let mut ctrl_tier: Option<UpdateTier> = None;

            for binding in ctrl.bindings() {
                let b_tier = eval::evaluate_binding(
                    binding,
                    &val,
                    inter,
                    &self.saved_alphas,
                    &mut spec,
                    &mut touched,
                )?;
                ctrl_tier = Some(match ctrl_tier {
                    Some(cur) => cur.combine(b_tier),
                    None => b_tier,
                });
            }

            if let ControlSpec::Custom { plugin_kind, .. } = ctrl {
                for evaluator in evaluators {
                    if let Some(p_tier) = evaluator.evaluate(plugin_kind, &val, &mut spec)? {
                        ctrl_tier = Some(match ctrl_tier {
                            Some(cur) => cur.combine(p_tier),
                            None => p_tier,
                        });
                    }
                }
            }

            if let Some(ct) = ctrl_tier {
                tier = tier.combine(ct);
                if is_changed {
                    changed_tier = Some(match changed_tier {
                        Some(cur) => cur.combine(ct),
                        None => ct,
                    });
                }
            }
        }

        // Sync current control values into the emitted spec's interactive metadata so
        // snapshots/HTML exports preserve the user's active widget state.
        if let Some(ref mut spec_inter) = spec.interactive {
            for ctrl in &mut spec_inter.controls {
                if let Some(val) = self.values.get(ctrl.id()) {
                    apply_value_to_control_spec(ctrl, val);
                }
            }
        }

        let effective_tier = changed_tier.unwrap_or(tier);
        Ok(ReactiveEffect {
            spec,
            tier: effective_tier,
            touched_axes: touched.into_iter().collect(),
        })
    }
}

fn initial_control_value(ctrl: &ControlSpec) -> ParamValue {
    match ctrl {
        ControlSpec::Slider { value, .. } => ParamValue::Number(*value),
        ControlSpec::Toggle { value, .. } => ParamValue::Bool(*value),
        ControlSpec::Dropdown { selected, .. } => ParamValue::Text(selected.clone()),
        ControlSpec::Custom { value, .. } => ParamValue::Custom(value.clone()),
    }
}

fn apply_value_to_control_spec(ctrl: &mut ControlSpec, val: &ParamValue) {
    match ctrl {
        ControlSpec::Slider { value, .. } => {
            if let Some(v) = val.as_f64() {
                *value = v;
            }
        }
        ControlSpec::Toggle { value, .. } => {
            if let Some(b) = val.as_bool() {
                *value = b;
            }
        }
        ControlSpec::Dropdown { selected, .. } => {
            *selected = val.to_key_string();
        }
        ControlSpec::Custom { value, .. } => {
            *value = val.to_json_value();
        }
    }
}
