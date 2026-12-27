//! Deterministic evaluation of [`ControlBinding`] variants, easing curves, and keyframe interpolation.

use std::collections::{BTreeSet, HashMap};

use serde_json::{Map, Value};

use crate::CoreError;
use crate::camera::Camera3D;
use crate::patch::apply_json_patch_spec;
use crate::spec::{
    AxesProjection, AxisChannel, ControlBinding, FigureSpec, InteractiveSpec, KeyframeAxesDelta,
    KeyframeEasing, KeyframeSeriesDelta, KeyframeStop, KeyframeTrackSpec, PatchTemplateOp,
    PatchTemplateValue, SeriesSpec,
};

use super::{ParamValue, UpdateTier};

/// Evaluate a normalized easing curve `t in [0.0, 1.0]`.
pub fn eval_easing(t: f64, easing: KeyframeEasing) -> f64 {
    let t = t.clamp(0.0, 1.0);
    match easing {
        KeyframeEasing::Linear => t,
        KeyframeEasing::QuadOut => 1.0 - (1.0 - t) * (1.0 - t),
        KeyframeEasing::CubicInOut => {
            if t < 0.5 {
                4.0 * t * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
            }
        }
        KeyframeEasing::ExpOut => {
            if t >= 1.0 {
                1.0
            } else {
                1.0 - 2.0_f64.powf(-10.0 * t)
            }
        }
        KeyframeEasing::Spring => {
            if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                1.0 - (-6.0 * t).exp() * (std::f64::consts::TAU * 2.0 * t).cos()
            }
        }
    }
}

/// Read the `alpha` opacity of any [`SeriesSpec`] variant.
pub fn series_alpha(series: &SeriesSpec) -> f32 {
    match series {
        SeriesSpec::Line { alpha, .. }
        | SeriesSpec::Scatter { alpha, .. }
        | SeriesSpec::Bar { alpha, .. }
        | SeriesSpec::Histogram { alpha, .. }
        | SeriesSpec::BoxPlot { alpha, .. }
        | SeriesSpec::ViolinPlot { alpha, .. }
        | SeriesSpec::FillBetween { alpha, .. }
        | SeriesSpec::ErrorBar { alpha, .. }
        | SeriesSpec::Image { alpha, .. }
        | SeriesSpec::GeoRaster { alpha, .. }
        | SeriesSpec::QuadMesh { alpha, .. }
        | SeriesSpec::GeoMesh { alpha, .. }
        | SeriesSpec::Contour { alpha, .. }
        | SeriesSpec::Quiver { alpha, .. }
        | SeriesSpec::Surface3D { alpha, .. }
        | SeriesSpec::Scatter3D { alpha, .. }
        | SeriesSpec::Line3D { alpha, .. }
        | SeriesSpec::Mesh3D { alpha, .. }
        | SeriesSpec::HexBin { alpha, .. }
        | SeriesSpec::Stem { alpha, .. }
        | SeriesSpec::Pie { alpha, .. }
        | SeriesSpec::StreamPlot { alpha, .. }
        | SeriesSpec::Barbs { alpha, .. }
        | SeriesSpec::TriColor { alpha, .. }
        | SeriesSpec::TriContour { alpha, .. } => *alpha,
        SeriesSpec::DisplayList { .. } => 1.0,
        SeriesSpec::Layer(l) => l.alpha(),
    }
}

/// Update the `alpha` opacity of any [`SeriesSpec`] variant in place.
pub fn set_series_alpha(series: &mut SeriesSpec, new_alpha: f32) {
    let clamped = new_alpha.clamp(0.0, 1.0);
    match series {
        SeriesSpec::Line { alpha, .. }
        | SeriesSpec::Scatter { alpha, .. }
        | SeriesSpec::Bar { alpha, .. }
        | SeriesSpec::Histogram { alpha, .. }
        | SeriesSpec::BoxPlot { alpha, .. }
        | SeriesSpec::ViolinPlot { alpha, .. }
        | SeriesSpec::FillBetween { alpha, .. }
        | SeriesSpec::ErrorBar { alpha, .. }
        | SeriesSpec::Image { alpha, .. }
        | SeriesSpec::GeoRaster { alpha, .. }
        | SeriesSpec::QuadMesh { alpha, .. }
        | SeriesSpec::GeoMesh { alpha, .. }
        | SeriesSpec::Contour { alpha, .. }
        | SeriesSpec::Quiver { alpha, .. }
        | SeriesSpec::Surface3D { alpha, .. }
        | SeriesSpec::Scatter3D { alpha, .. }
        | SeriesSpec::Line3D { alpha, .. }
        | SeriesSpec::Mesh3D { alpha, .. }
        | SeriesSpec::HexBin { alpha, .. }
        | SeriesSpec::Stem { alpha, .. }
        | SeriesSpec::Pie { alpha, .. }
        | SeriesSpec::StreamPlot { alpha, .. }
        | SeriesSpec::Barbs { alpha, .. }
        | SeriesSpec::TriColor { alpha, .. }
        | SeriesSpec::TriContour { alpha, .. } => *alpha = clamped,
        SeriesSpec::DisplayList { .. } => {}
        SeriesSpec::Layer(l) => l.set_alpha(clamped),
    }
}

pub(super) fn evaluate_binding(
    binding: &ControlBinding,
    value: &ParamValue,
    inter: &InteractiveSpec,
    saved_alphas: &HashMap<(usize, usize), f32>,
    spec: &mut FigureSpec,
    touched: &mut BTreeSet<usize>,
) -> Result<UpdateTier, CoreError> {
    match binding {
        ControlBinding::SeriesVisibility {
            axes_id,
            series_indices,
            invert,
        } => {
            let mut visible = value.as_bool().unwrap_or(true);
            if *invert {
                visible = !visible;
            }
            let ax = spec.axes_mut(*axes_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!("series_visibility unknown axes id {axes_id}"))
            })?;
            for &si in series_indices {
                if let Some(series) = ax.series.get_mut(si) {
                    let target = if visible {
                        saved_alphas.get(&(*axes_id, si)).copied().unwrap_or(1.0)
                    } else {
                        0.0
                    };
                    set_series_alpha(series, target);
                }
            }
            touched.insert(*axes_id);
            Ok(UpdateTier::VisibilityOnly)
        }
        ControlBinding::AxisScale {
            axes_id,
            axis,
            when_true,
            when_false,
        } => {
            let active = value.as_bool().unwrap_or(false);
            let scale = if active {
                when_true.clone()
            } else {
                when_false.clone()
            };
            let ax = spec.axes_mut(*axes_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!("axis_scale unknown axes id {axes_id}"))
            })?;
            match axis {
                AxisChannel::X => ax.config.xscale = scale,
                AxisChannel::Y => ax.config.yscale = scale,
                AxisChannel::Z => ax.config.zscale = scale,
            }
            touched.insert(*axes_id);
            Ok(UpdateTier::FullLayoutAndRebuild)
        }
        ControlBinding::GridVisibility { axes_ids } => {
            let enabled = value.as_bool().unwrap_or(true);
            for &aid in axes_ids {
                let ax = spec.axes_mut(aid).ok_or_else(|| {
                    CoreError::InvalidSpec(format!("grid_visibility unknown axes id {aid}"))
                })?;
                ax.config.grid_x = Some(enabled);
                ax.config.grid_y = Some(enabled);
                touched.insert(aid);
            }
            Ok(UpdateTier::FullLayoutAndRebuild)
        }
        ControlBinding::CameraPreset { axes_id, presets } => {
            let key = value.to_key_string();
            let cam = presets.get(&key).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "camera_preset has no preset matching {key:?} for axes {axes_id}"
                ))
            })?;
            let ax = spec.axes_mut(*axes_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!("camera_preset unknown axes id {axes_id}"))
            })?;
            match &mut ax.projection {
                AxesProjection::ThreeD(c) => *c = cam.clone(),
                AxesProjection::Globe3D { camera, .. } => *camera = cam.clone(),
                _ => {
                    return Err(CoreError::InvalidSpec(format!(
                        "camera_preset cannot apply to non-3D axes {axes_id}"
                    )));
                }
            }
            touched.insert(*axes_id);
            Ok(UpdateTier::UniformViewOnly)
        }
        ControlBinding::SliceIndex {
            axes_id,
            series_index,
            pointer,
        } => {
            let slice_idx = value
                .as_f64()
                .ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "slice_index expects numeric value, got {value:?}"
                    ))
                })?
                .round()
                .max(0.0) as u64;
            let axes_pos = spec
                .axes
                .iter()
                .position(|a| a.id == *axes_id)
                .ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "slice_index top-level axes id {axes_id} not found"
                    ))
                })?;
            let full_path = format!("/axes/{axes_pos}/series/{series_index}{pointer}");
            let patch = Value::Array(vec![serde_json::json!({
                "op": "replace",
                "path": full_path,
                "value": slice_idx,
            })]);
            apply_json_patch_spec(spec, &patch)?;
            touched.insert(*axes_id);
            Ok(UpdateTier::DataOnlyLayoutInvariant)
        }
        ControlBinding::JsonPatchTemplate {
            ops,
            layout_invariant,
        } => {
            apply_patch_template(ops, value, spec)?;
            for ax in &spec.axes {
                touched.insert(ax.id);
            }
            if *layout_invariant {
                Ok(UpdateTier::DataOnlyLayoutInvariant)
            } else {
                Ok(UpdateTier::FullLayoutAndRebuild)
            }
        }
        ControlBinding::KeyframeTrack {
            track_id,
            interpolate,
        } => {
            let track = inter.keyframe_track(track_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!("unknown keyframe track {track_id:?}"))
            })?;
            apply_keyframe_track(track, value, *interpolate, spec, touched)
        }
    }
}

fn apply_patch_template(
    ops: &[PatchTemplateOp],
    value: &ParamValue,
    spec: &mut FigureSpec,
) -> Result<(), CoreError> {
    let idx_token = value
        .as_f64()
        .map(|v| (v.round().max(0.0) as u64).to_string())
        .unwrap_or_else(|| "0".to_string());
    let mut rendered_ops = Vec::with_capacity(ops.len());

    for op in ops {
        let path = op.path.replace("{index}", &idx_token);
        let mut obj = Map::new();
        obj.insert("op".to_string(), Value::String(op.op.clone()));
        obj.insert("path".to_string(), Value::String(path));
        if let Some(ref val_tpl) = op.value {
            let resolved = resolve_template_value(val_tpl, value)?;
            obj.insert("value".to_string(), resolved);
        }
        rendered_ops.push(Value::Object(obj));
    }

    apply_json_patch_spec(spec, &Value::Array(rendered_ops))
}

fn resolve_template_value(
    tpl: &PatchTemplateValue,
    value: &ParamValue,
) -> Result<Value, CoreError> {
    match tpl {
        PatchTemplateValue::Literal { value: lit } => Ok(lit.clone()),
        PatchTemplateValue::ControlValue => Ok(value.to_json_value()),
        PatchTemplateValue::Affine {
            scale,
            offset,
            clamp_min,
            clamp_max,
        } => {
            let raw = value.as_f64().ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "affine patch template requires numeric control value, got {value:?}"
                ))
            })?;
            let mut out = scale * raw + offset;
            if let Some(lo) = clamp_min {
                out = out.max(*lo);
            }
            if let Some(hi) = clamp_max {
                out = out.min(*hi);
            }
            let num = serde_json::Number::from_f64(out).ok_or_else(|| {
                CoreError::InvalidSpec(format!("affine patch result is non-finite: {out}"))
            })?;
            Ok(Value::Number(num))
        }
        PatchTemplateValue::Map { cases, default } => {
            let key = value.to_key_string();
            if let Some(mapped) = cases.get(&key) {
                Ok(mapped.clone())
            } else if let Some(def) = default {
                Ok(def.clone())
            } else {
                Err(CoreError::InvalidSpec(format!(
                    "map patch template has no case for {key:?} and no default"
                )))
            }
        }
        PatchTemplateValue::FormatString {
            template,
            precision,
        } => {
            let formatted = match (value, precision) {
                (ParamValue::Number(v), Some(prec)) => format!("{v:.prec$}"),
                (ParamValue::Number(v), None) => format!("{v}"),
                _ => value.to_key_string(),
            };
            Ok(Value::String(template.replace("{value}", &formatted)))
        }
    }
}

fn apply_keyframe_track(
    track: &KeyframeTrackSpec,
    value: &ParamValue,
    interpolate: bool,
    spec: &mut FigureSpec,
    touched: &mut BTreeSet<usize>,
) -> Result<UpdateTier, CoreError> {
    if track.frames.is_empty() {
        return Ok(UpdateTier::UniformViewOnly);
    }

    // Check discrete key match first (used by Dropdown controls).
    if let ParamValue::Text(key) = value
        && let Some(stop) = track
            .frames
            .iter()
            .find(|f| f.key.as_deref() == Some(key.as_str()))
    {
        return apply_single_stop(stop, track.lock_bounds, spec, touched);
    }

    let param = value.as_f64().unwrap_or(track.frames[0].at);
    let n = track.frames.len();
    if n == 1 || param <= track.frames[0].at {
        return apply_single_stop(&track.frames[0], track.lock_bounds, spec, touched);
    }
    if param >= track.frames[n - 1].at {
        return apply_single_stop(&track.frames[n - 1], track.lock_bounds, spec, touched);
    }

    // Binary search for bracketing stops frames[lo].at <= param < frames[lo + 1].at.
    let idx = track.frames.partition_point(|f| f.at <= param);
    let lo = idx.saturating_sub(1);
    let hi = (lo + 1).min(n - 1);
    let f0 = &track.frames[lo];
    let f1 = &track.frames[hi];

    let span = f1.at - f0.at;
    let raw_t = if span > 0.0 {
        ((param - f0.at) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };

    if !interpolate {
        let nearest = if raw_t < 0.5 { f0 } else { f1 };
        return apply_single_stop(nearest, track.lock_bounds, spec, touched);
    }

    let u = eval_easing(raw_t, track.easing);
    apply_interpolated_stops(f0, f1, u, track.lock_bounds, spec, touched)
}

fn apply_single_stop(
    stop: &KeyframeStop,
    lock_bounds: bool,
    spec: &mut FigureSpec,
    touched: &mut BTreeSet<usize>,
) -> Result<UpdateTier, CoreError> {
    let mut tier = UpdateTier::UniformViewOnly;

    for sd in &stop.series_deltas {
        apply_series_delta_interp(sd, None, 0.0, spec, touched)?;
        let sd_tier = if is_alpha_only_delta(sd) {
            UpdateTier::VisibilityOnly
        } else if lock_bounds {
            UpdateTier::DataOnlyLayoutInvariant
        } else {
            UpdateTier::FullLayoutAndRebuild
        };
        tier = tier.combine(sd_tier);
    }

    for ad in &stop.axes_deltas {
        let ad_tier = apply_axes_delta_interp(ad, None, 0.0, spec, touched)?;
        tier = tier.combine(ad_tier);
    }

    if !stop.patch.is_empty() {
        apply_json_patch_spec(spec, &Value::Array(stop.patch.clone()))?;
        tier = tier.combine(if lock_bounds {
            UpdateTier::DataOnlyLayoutInvariant
        } else {
            UpdateTier::FullLayoutAndRebuild
        });
    }

    Ok(tier)
}

fn apply_interpolated_stops(
    f0: &KeyframeStop,
    f1: &KeyframeStop,
    u: f64,
    lock_bounds: bool,
    spec: &mut FigureSpec,
    touched: &mut BTreeSet<usize>,
) -> Result<UpdateTier, CoreError> {
    let mut tier = UpdateTier::UniformViewOnly;

    for sd0 in &f0.series_deltas {
        let sd1 = f1
            .series_deltas
            .iter()
            .find(|d| d.axes_id == sd0.axes_id && d.series_index == sd0.series_index);
        apply_series_delta_interp(sd0, sd1, u, spec, touched)?;
        let alpha_only = is_alpha_only_delta(sd0) && sd1.is_none_or(is_alpha_only_delta);
        let sd_tier = if alpha_only {
            UpdateTier::VisibilityOnly
        } else if lock_bounds {
            UpdateTier::DataOnlyLayoutInvariant
        } else {
            UpdateTier::FullLayoutAndRebuild
        };
        tier = tier.combine(sd_tier);
    }

    for ad0 in &f0.axes_deltas {
        let ad1 = f1.axes_deltas.iter().find(|d| d.axes_id == ad0.axes_id);
        let ad_tier = apply_axes_delta_interp(ad0, ad1, u, spec, touched)?;
        tier = tier.combine(ad_tier);
    }

    let patch_src = if u < 0.5 { &f0.patch } else { &f1.patch };
    if !patch_src.is_empty() {
        apply_json_patch_spec(spec, &Value::Array(patch_src.clone()))?;
        tier = tier.combine(if lock_bounds {
            UpdateTier::DataOnlyLayoutInvariant
        } else {
            UpdateTier::FullLayoutAndRebuild
        });
    }

    Ok(tier)
}

fn is_alpha_only_delta(sd: &KeyframeSeriesDelta) -> bool {
    sd.x.is_none()
        && sd.y.is_none()
        && sd.z.is_none()
        && sd.sizes.is_none()
        && sd.c_values.is_none()
        && sd.heights.is_none()
        && sd.alpha.is_some()
}

fn lerp_f64(a: f64, b: f64, u: f64) -> f64 {
    a + (b - a) * u
}

fn lerp_vec(a: &[f64], b: Option<&[f64]>, u: f64) -> Vec<f64> {
    match b {
        Some(bv) if bv.len() == a.len() => a
            .iter()
            .zip(bv.iter())
            .map(|(&x0, &x1)| lerp_f64(x0, x1, u))
            .collect(),
        Some(bv) if u >= 0.5 => bv.to_vec(),
        _ => a.to_vec(),
    }
}

fn apply_series_delta_interp(
    sd0: &KeyframeSeriesDelta,
    sd1: Option<&KeyframeSeriesDelta>,
    u: f64,
    spec: &mut FigureSpec,
    touched: &mut BTreeSet<usize>,
) -> Result<(), CoreError> {
    let ax = spec.axes_mut(sd0.axes_id).ok_or_else(|| {
        CoreError::InvalidSpec(format!("keyframe unknown axes id {}", sd0.axes_id))
    })?;
    let series = ax.series.get_mut(sd0.series_index).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "keyframe series_index {} out of range for axes {}",
            sd0.series_index, sd0.axes_id
        ))
    })?;

    let next_x = sd0
        .x
        .as_deref()
        .map(|a| lerp_vec(a, sd1.and_then(|d| d.x.as_deref()), u));
    let next_y = sd0
        .y
        .as_deref()
        .map(|a| lerp_vec(a, sd1.and_then(|d| d.y.as_deref()), u));
    let next_z = sd0
        .z
        .as_deref()
        .map(|a| lerp_vec(a, sd1.and_then(|d| d.z.as_deref()), u));
    let next_sizes = sd0
        .sizes
        .as_deref()
        .map(|a| lerp_vec(a, sd1.and_then(|d| d.sizes.as_deref()), u));
    let next_c = sd0
        .c_values
        .as_deref()
        .map(|a| lerp_vec(a, sd1.and_then(|d| d.c_values.as_deref()), u));
    let next_heights = sd0
        .heights
        .as_deref()
        .map(|a| lerp_vec(a, sd1.and_then(|d| d.heights.as_deref()), u));

    match series {
        SeriesSpec::Line { x, y, .. }
        | SeriesSpec::ErrorBar { x, y, .. }
        | SeriesSpec::Stem { x, y, .. } => {
            if let Some(nx) = next_x {
                *x = nx;
            }
            if let Some(ny) = next_y {
                *y = ny;
            }
        }
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            c_values,
            ..
        } => {
            if let Some(nx) = next_x {
                *x = nx;
            }
            if let Some(ny) = next_y {
                *y = ny;
            }
            if let Some(ns) = next_sizes {
                *sizes = ns;
            }
            if let Some(nc) = next_c {
                *c_values = Some(nc);
            }
        }
        SeriesSpec::Bar {
            positions, heights, ..
        } => {
            if let Some(nx) = next_x {
                *positions = nx;
            }
            if let Some(nh) = next_heights.or(next_y) {
                *heights = nh;
            }
        }
        SeriesSpec::FillBetween { x, y1, .. } => {
            if let Some(nx) = next_x {
                *x = nx;
            }
            if let Some(ny) = next_y {
                *y1 = ny;
            }
        }
        SeriesSpec::Line3D { x, y, z, .. } | SeriesSpec::Surface3D { x, y, z, .. } => {
            if let Some(nx) = next_x {
                *x = nx;
            }
            if let Some(ny) = next_y {
                *y = ny;
            }
            if let Some(nz) = next_z {
                *z = nz;
            }
        }
        SeriesSpec::Scatter3D {
            x,
            y,
            z,
            sizes,
            c_values,
            ..
        } => {
            if let Some(nx) = next_x {
                *x = nx;
            }
            if let Some(ny) = next_y {
                *y = ny;
            }
            if let Some(nz) = next_z {
                *z = nz;
            }
            if let Some(ns) = next_sizes {
                *sizes = ns;
            }
            if let Some(nc) = next_c {
                *c_values = Some(nc);
            }
        }
        _ => {}
    }

    if let Some(a0) = sd0.alpha {
        let a = match sd1.and_then(|d| d.alpha) {
            Some(a1) => (a0 as f64 + (a1 as f64 - a0 as f64) * u) as f32,
            None => a0,
        };
        set_series_alpha(series, a);
    }

    touched.insert(sd0.axes_id);
    Ok(())
}

fn apply_axes_delta_interp(
    ad0: &KeyframeAxesDelta,
    ad1: Option<&KeyframeAxesDelta>,
    u: f64,
    spec: &mut FigureSpec,
    touched: &mut BTreeSet<usize>,
) -> Result<UpdateTier, CoreError> {
    let ax = spec.axes_mut(ad0.axes_id).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "keyframe axes_delta unknown axes id {}",
            ad0.axes_id
        ))
    })?;
    let mut tier = UpdateTier::UniformViewOnly;

    if let Some((lo0, hi0)) = ad0.xlim {
        let lim = match ad1.and_then(|d| d.xlim) {
            Some((lo1, hi1)) => (lerp_f64(lo0, lo1, u), lerp_f64(hi0, hi1, u)),
            None => (lo0, hi0),
        };
        ax.config.xlim = Some(lim);
    }
    if let Some((lo0, hi0)) = ad0.ylim {
        let lim = match ad1.and_then(|d| d.ylim) {
            Some((lo1, hi1)) => (lerp_f64(lo0, lo1, u), lerp_f64(hi0, hi1, u)),
            None => (lo0, hi0),
        };
        ax.config.ylim = Some(lim);
    }
    if let Some(ref c0) = ad0.camera {
        let cam = match ad1.and_then(|d| d.camera.as_ref()) {
            Some(c1) => Camera3D {
                elev_deg: lerp_f64(c0.elev_deg, c1.elev_deg, u),
                azim_deg: lerp_f64(c0.azim_deg, c1.azim_deg, u),
                distance: lerp_f64(c0.distance, c1.distance, u),
                fov_deg: lerp_f64(c0.fov_deg, c1.fov_deg, u),
                orthographic: if u < 0.5 {
                    c0.orthographic
                } else {
                    c1.orthographic
                },
            },
            None => c0.clone(),
        };
        match &mut ax.projection {
            AxesProjection::ThreeD(c) => *c = cam,
            AxesProjection::Globe3D { camera, .. } => *camera = cam,
            _ => {}
        }
    }
    if let Some(ref t0) = ad0.title {
        let title = if u < 0.5 {
            t0.clone()
        } else {
            ad1.and_then(|d| d.title.clone())
                .unwrap_or_else(|| t0.clone())
        };
        ax.config.title = Some(title);
        tier = tier.combine(UpdateTier::DataOnlyLayoutInvariant);
    }

    touched.insert(ad0.axes_id);
    Ok(tier)
}
